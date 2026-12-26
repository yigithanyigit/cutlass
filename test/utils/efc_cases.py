# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Yigithan Yigit. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Epilogues for the EFC tests, and the launch that checks them against fp64.

A case is an epilogue and its arguments, tensors as (batch, M, N), (M, N) or vectors.  Each
builder takes the output's shape and type, the ``scale`` that brings the accumulator to
magnitude ``level``, and ``level`` itself for the other terms of a sum.
"""

import dataclasses
import inspect
import random

import cuda.bindings.driver as cuda
import torch

import cutlass
import efc_reference as ref
from cutlass.cute.runtime import from_dlpack
from helpers.efc import create_named_epilogue


@dataclasses.dataclass
class Raw:
    """A tensor whose modes the epilogue gives with ``remap_modes``, with any strides."""

    x: torch.Tensor


def normal(shape, seed, dtype=torch.float32):
    shape = (shape,) if isinstance(shape, int) else shape
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype).cuda()


def output(shape, dtype):
    # NaN, so an element the kernel does not write is wrong whatever its expected value.
    return torch.full(shape, torch.nan, dtype=dtype, device="cuda")


def scaled_output(shape, fmt):
    """An empty NVFP4 or MXFP8 matrix: its codes and its scale factors."""
    (batch, m, n), (block, scale_type) = shape, ref.BLOCKS[fmt]
    codes = torch.zeros(batch, m, n // 2 if fmt == "nvfp4" else n, dtype=torch.uint8).cuda()
    scales = ref.empty_scales(batch, m, n // block, scale_type)
    return [codes.view(ref.FP4 if fmt == "nvfp4" else ref.E4M3), scales]


def store(shape, dtype, scale, level):
    def epilogue(efc_config, D):
        D.store(efc_config.accum())

    return epilogue, [output(shape, dtype)]


def vectors(shape, dtype, scale, level, **transport):
    def epilogue(efc_config, D, row_scale, col_scale, col_bias):
        x = efc_config.accum() * row_scale.remap_modes[0, :, :].load(**transport)
        x = x * col_scale.remap_modes[:, 0, :].load(**transport)
        D.store(x + col_bias.remap_modes[:, 0, :].load(**transport))

    _, m, n = shape
    bias = (normal(n, 13) * level).bfloat16()
    return epilogue, [output(shape, dtype), normal(m, 11) * scale, normal(n, 12), bias]


def mixed(shape, dtype, scale, level):
    """A matrix that is input and output, vectors of two types, one of them read twice, a
    scalar in GMEM, and two kinds of stores."""

    def epilogue(efc_config, C, Aux, alpha, row, col):
        x = efc_config.accum() * alpha.remap_modes[:, :, :].load()
        C.store(x * row.remap_modes[0, :, :].load() + C.load())
        x = x + row.remap_modes[0, :, :].load() * col.remap_modes[:, 0, :].load()
        Aux.store(x, via=efc_config.SYNC_GMEM_STORE)

    _, m, n = shape
    c, alpha = (normal(shape, 14) * level).to(dtype), torch.tensor([scale]).float().cuda()
    row, col = normal(m, 11), normal(n, 12, torch.float8_e4m3fn)
    return epilogue, [c, output(shape, torch.float32), alpha, row, col]


def swiglu(shape, dtype, scale, level):
    def epilogue(efc_config, D, alpha, col_scale):
        x = efc_config.accum() * alpha * col_scale.remap_modes[:, 0, :].load()
        gate, up = efc_config.accum_split(2, x)
        D.store(up * efc_config.silu(gate))

    batch, m, n = shape
    return epilogue, [output((batch, m, n // 2), dtype), scale, normal(n, 12)]


def rotation(shape, dtype, scale, level, period=128, scales=100, table_type=torch.float32):
    """Turns pairs of columns by angles from a table that repeats, after a scale per column
    that repeats at another period."""

    def epilogue(efc_config, D, alpha, table, col_scale):
        x = efc_config.accum() * alpha * col_scale.remap_modes[:, 0, :].load(repeat=True)
        a, b = efc_config.accum_split(2, x)
        cos, sin = efc_config.accum_split(2, table.load(repeat=True))
        D.store(efc_config.accum_join(a * cos - b * sin, a * sin + b * cos))

    angle = normal((*shape[:2], period // 2), 15) * 3
    table = torch.stack((angle.cos(), angle.sin()), 3).flatten(2).to(table_type)
    return epilogue, [output(shape, dtype), scale, table, normal(scales, 14)]


def piecewise(shape, dtype, scale, level):
    def epilogue(efc_config, D, alpha, C, bias):
        x = efc_config.accum() * alpha
        plus = lambda: x + C.load()  # noqa: E731
        x = efc_config.piecewise((768, 1536), plus, lambda: x * 0.5, plus)
        D.store(x + bias.remap_modes[:, 0, :].load() * efc_config.column_index())

    c, bias = normal(shape, 16) * level, normal(shape[2], 13) * level
    return epilogue, [output(shape, dtype), scale, c, bias]


def reductions(shape, dtype, scale, level):
    """Every operator, into a scalar twice, and along each axis."""

    def epilogue(efc_config, D, total, low, high, col_sum, row_max, alpha, offset):
        x = efc_config.accum() * alpha + offset
        D.store(x)
        total.remap_modes[:, :, :].reduce(x, op=efc_config.ADD)
        total.remap_modes[:, :, :].reduce(x * 0 + 1, op=efc_config.ADD)
        low.remap_modes[:, :, :].reduce(x, op=efc_config.MIN)
        high.remap_modes[:, :, :].reduce(x, op=efc_config.MAX)
        col_sum.remap_modes[:, 0, :].reduce(x, op=efc_config.ADD)
        row_max.remap_modes[0, :, :].reduce(x, op=efc_config.MAX)

    _, m, n = shape
    starts = ((1, 0.0), (1, torch.inf), (1, -torch.inf), (n, 0.0), (m, -torch.inf))
    targets = [torch.full((size,), start, device="cuda") for size, start in starts]
    return epilogue, [output(shape, dtype), *targets, scale, -7.0 * level]


def quantized(shape, fmt, scale, level, norm=None):
    def epilogue(efc_config, D, scales, alpha, norm, bias):
        x = efc_config.accum() * alpha + bias.remap_modes[:, 0, :].load()
        D.store(x, scales=scales, norm_constant=norm)

    norm = 3.0 / level if norm is None else norm
    return epilogue, [*scaled_output(shape, fmt), scale, norm, normal(shape[2], 13) * level]


def quantized_twice(shape, fmt, scale, level, transposed=False):
    """Both formats at once, next to every other kind of output."""

    def epilogue(efc_config, D, scales, Other, other_scales, Aux, Direct, total, alpha):
        x = efc_config.accum() * alpha
        Aux.store(x)
        D.store(efc_config.relu(x), scales=scales)
        Other.store(x * x, scales=other_scales)
        Direct.store(x, via=efc_config.SYNC_GMEM_STORE)
        total.remap_modes[:, :, :].reduce(x * 0 + 1, op=efc_config.ADD)

    batch, m, n = shape
    other = scaled_output(shape, "mxfp8" if fmt == "nvfp4" else "nvfp4")
    aux = output((batch, n, m), torch.float32).mT if transposed else output(shape, torch.float32)
    others = [aux, output(shape, torch.bfloat16), torch.zeros(1, device="cuda"), scale]
    return epilogue, [*scaled_output(shape, fmt), *other, *others]


def quantized_and_transposed(shape, fmt, scale, level):
    """Not for one row, which has no contiguous columns; M is a multiple of 4."""
    return quantized_twice(shape, fmt, scale, level, transposed=True)


def quantized_swiglu(shape, fmt, scale, level):
    def epilogue(efc_config, D, scales, alpha):
        gate, up = efc_config.accum_split(2, efc_config.accum() * alpha)
        D.store(up * efc_config.silu(gate), scales=scales)

    batch, m, n = shape
    return epilogue, [*scaled_output((batch, m, n // 2), fmt), scale]


def normalize(shape, dtype, scale, level, group=128, eps=2.0**-20):
    """Three statistics of each group, one of which scales the group to a mean square of 1.
    Every second 256 columns are positive, the others negative."""

    def epilogue(efc_config, D, low, high, alpha, eps, sign):
        sign = sign.remap_modes[:, 0, :].load()
        x = efc_config.accum() * alpha
        x = efc_config.where(x < 0.0, -x, x) * sign
        mean = efc_config.group_reduce(x * x, group) / float(group)
        D.store(x * efc_config.rsqrt(mean + eps))
        low.store(efc_config.group_reduce(x, group, efc_config.MIN))
        high.store(efc_config.group_reduce(x, group, op=efc_config.MAX))

    outputs = [output(shape, t) for t in (dtype, torch.bfloat16, torch.bfloat16)]
    sign = 1.0 - 2 * (torch.arange(shape[2], device="cuda") // 256 % 2)
    return epilogue, [*outputs, scale, eps, sign]


CASES = {f.__name__: f for f in (store, vectors, mixed, swiglu, rotation, piecewise, reductions)}
QUANTIZED = {f.__name__: f for f in (quantized, quantized_twice, quantized_and_transposed)}


def random_case(shape, dtype, scale, seed, tile_n, pieces, groups):
    """A chain of random steps, that differ between ranges of columns with ``pieces``."""
    rng, tensors, steps = random.Random(seed), [], []
    (_, m, n), state = shape, {"tables": 0, "group": None}

    def tensor(shape):
        tensors.append(normal(shape, rng.randrange(1000)))
        return len(tensors) - 1

    def vector():
        kind = rng.choice("mnp")
        i = tensor({"m": m, "n": n}.get(kind) or rng.randint(2, 600))
        if kind == "m":
            return lambda t: t[i].remap_modes[0, :, :].load()
        return lambda t: t[i].remap_modes[:, 0, :].load(repeat=kind == "p")

    def table():
        state["tables"] += 1
        return tensor((m, rng.choice([128, 256, 384, 1152])))

    def scale_by():
        load = vector()
        return lambda c, x, t: x * load(t)

    def add():
        load = vector()
        return lambda c, x, t: x + load(t)

    def activation():
        name = rng.choice(["relu", "tanh", "leaky_relu"])
        return lambda c, x, t: getattr(c, name)(x)

    def swap():
        return lambda c, x, t: c.accum_join(*reversed(c.accum_split(2, x)))

    def condition():
        low, high = (float(rng.randint(0, n)) for _ in range(2))

        def step(c, x, t):
            i = c.column_index()
            return c.where((i < low) & (x > 0.0) | (i >= high) | (i == 7.0), x, x * 0.5)

        return step

    def table_scale():
        i = table()
        return lambda c, x, t: x * t[i].load(repeat=True)

    def rotate():
        i = table()

        def step(c, x, t):
            (a, b), (cos, sin) = c.accum_split(2, x), c.accum_split(2, t[i].load(repeat=True))
            return c.accum_join(a * cos - b * sin, a * sin + b * cos)

        return step

    def norm():
        # Only a group inside a subtile, at least 16 columns, may use a table or another group.
        sizes = [16] if state["tables"] else [g for g in (32, 64, 128) if tile_n % g == 0]
        if state["group"] not in (None, 16):
            return lambda c, x, t: x
        group = state["group"] = state["group"] or rng.choice(sizes)
        return lambda c, x, t: x * c.rsqrt(c.group_reduce(x * x, group) / float(group) + 2.0**-10)

    def draw(count):
        """At most four tables: five do not fit the shared memory of every GPU."""
        kinds = [
            scale_by,
            add,
            activation,
            swap,
            rotate,
            table_scale,
            condition,
            *[norm] * 3 * groups,
        ]
        chosen = rng.choices(kinds, k=count)
        return [f() for f in chosen if state["tables"] < 4 or f not in (table_scale, rotate)]

    steps, limits = draw(rng.randint(3, 6)), ()
    if pieces:
        starts = range(tile_n, n, tile_n)
        limits = tuple(sorted(rng.sample(starts, rng.randint(1, min(3, len(starts))))))
    parts = [draw(rng.randint(0, 2)) for _ in range(len(limits) + 1)]

    def body(efc_config, D, alpha, *t):
        def run(steps, x):
            for step in steps:
                x = step(efc_config, x, t)
            return x

        x = run(steps, efc_config.accum() * alpha)
        if limits:
            x = efc_config.piecewise(limits, *[lambda part=part: run(part, x) for part in parts])
        if seed % 2:
            a, b = efc_config.accum_split(2, x)
            x = a * b
        D.store(x)

    names = ["efc_config", "D", "alpha", *(f"t{i}" for i in range(len(tensors)))]
    d = output((*shape[:2], n // 2 if seed % 2 else n), dtype)
    return create_named_epilogue(names, body), [d, scale, *tensors]


def _kernel_order(x):
    """As the kernel takes a tensor: a matrix is (M, N, batch)."""
    if isinstance(x, Raw):
        return x.x
    if not isinstance(x, torch.Tensor) or x.dim() == 1:
        return x
    return (x if x.dim() == 3 else x[None]).permute(1, 2, 0)


def to_cute(x):
    if not isinstance(x, (Raw, torch.Tensor)):
        return x
    tensor = from_dlpack(_kernel_order(x), assumed_align=4 if isinstance(x, Raw) else 16)
    return (
        tensor if isinstance(x, torch.Tensor) and x.shape == (1,) else tensor.mark_layout_dynamic()
    )


class Kernel:
    """A GEMM with an epilogue, compiled at its first launch, that takes any later sizes."""

    def __init__(self, gpu, fmt, tile=None, epi_dtype=cutlass.Float32):
        tile_mn, use_2cta, cluster = tile or gpu.BASE_TILE
        self.epi_dtype, self.compiled = epi_dtype, None
        self.options = {
            "acc_dtype": cutlass.Float32,
            "epi_dtype": epi_dtype,
            "use_2cta_instrs": use_2cta,
            "mma_tiler_mn": tile_mn,
            "cluster_shape_mn": cluster,
        }
        self.operation = gpu.OPERATIONS[fmt]

    def launch(self, a, b, case):
        epilogue, arguments = case
        operands = [to_cute(x.data) for x in (a, b)]
        if a.scales is not None:
            operands += [from_dlpack(x.scales, assumed_align=16) for x in (a, b)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        arguments = [to_cute(x) for x in arguments]
        if self.compiled is None:
            gemm = self.operation(**self.options, epilogue_function_configuration=epilogue)
            m, n = self.options["cluster_shape_mn"]
            clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(m * n)
            self.compiled = gemm.compile(*operands, clusters, stream, *arguments)
        self.compiled(*operands, stream, *arguments)
        torch.cuda.synchronize()

    def check(self, a, b, case, product=None):
        """Launch, and compare every tensor that the epilogue writes with its fp64 run."""
        epilogue, arguments = case
        names = list(inspect.signature(epilogue).parameters)[1:]
        unit = 2.0**-24 if self.epi_dtype is cutlass.Float32 else 2.0**-8
        views = [_kernel_order(x) for x in arguments]
        check = ref.evaluate(epilogue, views, names, *(product or ref.matmul(a, b)), unit)
        self.launch(a, b, case)
        check()
