# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""EFC epilogues shared by the per-architecture tests, each with an fp64 twin.

A case builds its supplemental arguments and knows how to check them after the
launch.  The epilogue never names a GPU, so every architecture runs the same cases.
"""

import dataclasses
import typing

import cuda.bindings.driver as cuda
import torch

import cutlass
import efc_reference as ref
from cutlass.cute.runtime import from_dlpack


@dataclasses.dataclass
class Case:
    """``arguments`` follow the parameters of ``epilogue``; ``check`` gets (product, bound)."""

    epilogue: typing.Callable
    arguments: list
    check: typing.Callable


_ACTIVATIONS = {
    "identity": lambda x: x,
    "relu": torch.relu,
    "leaky_relu": torch.nn.functional.leaky_relu,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "silu": torch.nn.functional.silu,
    "hardswish": torch.nn.functional.hardswish,
    "gelu": torch.nn.functional.gelu,
}


def _normal(shape, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype).cuda()


def _output(m, n, dtype):
    # NaN, so an element the kernel does not write is wrong whatever its expected value.
    return torch.full((m, n), torch.nan, dtype=dtype, device="cuda")


def _as_fp32(x):
    """The value of a Python scalar once the kernel receives it."""
    return torch.tensor(x, dtype=torch.float32).item()


# Every case takes the output shape and type, the ``scale`` that brings the accumulator
# to magnitude ``level``, and ``level`` itself for the other terms of a sum.


def store(m, n, dtype, scale, level):
    """Catches a wrong MMA, scale-factor or store layout."""

    def epilogue(efc_config, D):
        D.store(efc_config.accum())

    d = _output(m, n, dtype)
    return Case(epilogue, [d], lambda p, e: ref.check(d, lambda x: (x, x.abs()), p, e))


def scalar(m, n, dtype, scale, level):
    """Catches a dropped or doubled scalar."""

    def epilogue(efc_config, D, alpha):
        D.store(efc_config.accum() * alpha)

    d, alpha = _output(m, n, dtype), _as_fp32(scale)
    return Case(
        epilogue,
        [d, alpha],
        lambda p, e: ref.check(d, lambda x: (x * alpha, (x * alpha).abs()), p, e),
    )


def vectors(m, n, dtype, scale, level, **transport):
    """Catches swapped rows and columns, a vector of the wrong tile, a dropped input."""

    def epilogue(efc_config, D, row_scale, col_scale, col_bias):
        value = efc_config.accum() * row_scale.remap_modes[0, :, :].load(**transport)
        value = value * col_scale.remap_modes[:, 0, :].load(**transport)
        D.store(value + col_bias.remap_modes[:, 0, :].load(**transport))

    d = _output(m, n, dtype)
    r, c = _normal(m, 11) * scale, _normal(n, 12)
    b = (_normal(n, 13) * level).bfloat16()

    def reference(x):
        scaled = x * r.double()[:, None] * c.double()[None, :]
        return scaled + b.double()[None, :], scaled.abs() + b.double().abs()[None, :]

    return Case(epilogue, [d, r, c, b], lambda p, e: ref.check(d, reference, p, e))


def residual(m, n, dtype, scale, level):
    """Catches a full-size input read from the wrong subtile, and a lost second output."""

    def epilogue(efc_config, C, D, Aux, alpha):
        value = efc_config.accum() * alpha
        Aux.store(value)
        D.store(efc_config.relu(value) + C.load())

    c = (_normal((m, n), 14) * level).to(dtype)
    d, aux, alpha = _output(m, n, dtype), _output(m, n, dtype), _as_fp32(scale)

    def reference(x):
        value = x * alpha
        return value.clamp(min=0) + c.double(), value.abs() + c.double().abs()

    def check(p, e):
        ref.check(aux, lambda x: (x * alpha, (x * alpha).abs()), p, e)
        ref.check(d, reference, p, e)

    return Case(epilogue, [c, d, aux, alpha], check)


def mixed(m, n, dtype, scale, level):
    """Catches inputs that disturb each other: a matrix staged by TMA, vectors of two
    types, one of them read twice, and a scalar in GMEM, with two kinds of stores."""

    def epilogue(efc_config, C, D, Aux, alpha, row, col):
        value = efc_config.accum() * alpha.remap_modes[:, :, :].load()
        D.store(value * row.remap_modes[0, :, :].load() + C.load())
        value = value + row.remap_modes[0, :, :].load() * col.remap_modes[:, 0, :].load()
        Aux.store(value, via=efc_config.SYNC_GMEM_STORE)

    c = (_normal((m, n), 14) * level).to(dtype)
    d, aux = _output(m, n, dtype), _output(m, n, torch.float32)
    alpha, row = torch.tensor([scale], dtype=torch.float32, device="cuda"), _normal(m, 11)
    col = _normal(n, 12, torch.float8_e4m3fn)
    outer = row.double()[:, None] * col.double()[None, :]

    def check(p, e):
        def reference(x):
            value = x * alpha.double() * row.double()[:, None]
            return value + c.double(), value.abs() + c.double().abs()

        def aux_reference(x):
            return x * alpha.double() + outer, (x * alpha.double()).abs() + outer.abs()

        ref.check(d, reference, p, e)
        ref.check(aux, aux_reference, p, e)

    return Case(epilogue, [c, d, aux, alpha, row, col], check)


def swiglu(m, n, dtype, scale, level):
    """Catches a gate paired with the wrong column."""

    def epilogue(efc_config, D, alpha):
        gate, up = efc_config.accum_split(2)
        D.store(up * alpha * efc_config.silu(gate * alpha))

    d, alpha = _output(m, n // 2, dtype), _as_fp32(scale)

    def reference(x):
        return _swiglu(x[:, 0::2] * alpha, x[:, 1::2] * alpha)

    return Case(epilogue, [d, alpha], lambda p, e: ref.check(d, reference, p, e))


def activation(name):
    """A builder like the cases above, for one built-in activation and FP32 output."""

    def build(m, n, scale, level):
        def epilogue(efc_config, D, alpha):
            D.store(getattr(efc_config, name)(efc_config.accum() * alpha))

        def reference(x):
            # The activations add constants up to 6 to an argument of size |x|.
            return _ACTIVATIONS[name](x * alpha), (x * alpha).abs() + 1

        d, alpha = _output(m, n, torch.float32), _as_fp32(scale)
        return Case(epilogue, [d, alpha], lambda p, e: ref.check(d, reference, p, e))

    return build


def complex_multiply(m, n, dtype, scale, level):
    """Catches parts joined in the wrong order, or a joined value that is not full width:
    a scale per column comes before the split, a bias per column after the join."""

    def epilogue(efc_config, D, col_scale, real, imaginary, col_bias):
        value = efc_config.accum() * col_scale.remap_modes[:, 0, :].load()
        a, b = efc_config.accum_split(2, value)
        value = efc_config.accum_join(a * real - b * imaginary, a * imaginary + b * real)
        D.store(value + col_bias.remap_modes[:, 0, :].load())

    d, scales, bias = _output(m, n, dtype), _normal(n, 12) * scale, _normal(n, 13) * level
    real, imaginary = _as_fp32(0.6), _as_fp32(-0.8)

    def reference(x):
        a, b = x[:, 0::2] * scales[0::2].double(), x[:, 1::2] * scales[1::2].double()
        value = torch.stack((a * real - b * imaginary, a * imaginary + b * real), 2).flatten(1)
        largest = (a.abs() + b.abs()).repeat_interleave(2, 1) + bias.double().abs()
        return value + bias.double(), largest

    arguments = [d, scales, real, imaginary, bias]
    return Case(epilogue, arguments, lambda p, e: ref.check(d, reference, p, e))


def _repeated(table, n):
    """What ``load(repeat=True)`` means: column ``i`` of the table for ``i % period``."""
    return table[..., torch.arange(n, device="cuda") % table.shape[-1]]


def scale_per_position(m, n, dtype, scale, level, period=100):
    """Catches a repeating vector that does not start again at its period, in the middle
    of a tile, or that starts again at each tile."""

    def epilogue(efc_config, D, alpha, scales, bias):
        value = efc_config.accum() * alpha * scales.remap_modes[:, 0, :].load(repeat=True)
        D.store(value + bias.remap_modes[:, 0, :].load())

    d, alpha, bias = _output(m, n, dtype), _as_fp32(scale), _normal(n, 13) * level
    scales = _normal(period, 14)

    def reference(x):
        value = x * alpha * _repeated(scales, n).double()
        return value + bias.double(), value.abs() + bias.double().abs()

    return Case(epilogue, [d, alpha, scales, bias], lambda p, e: ref.check(d, reference, p, e))


def rotation(m, n, dtype, scale, level, period=128):
    """Catches a table read at another row or column: each pair of columns is turned by an
    angle that depends on the row and on the pair's position in its period."""

    def epilogue(efc_config, D, alpha, table):
        a, b = efc_config.accum_split(2, efc_config.accum() * alpha)
        cos, sin = efc_config.accum_split(2, table.load(repeat=True))
        D.store(efc_config.accum_join(a * cos - b * sin, a * sin + b * cos))

    angle = _normal((m, period // 2), 15) * 3
    table = torch.stack((angle.cos(), angle.sin()), 2).flatten(1)
    d, alpha = _output(m, n, dtype), _as_fp32(scale)

    def reference(x):
        x, every = x * alpha, _repeated(table, n).double()
        a, b, cos, sin = x[:, 0::2], x[:, 1::2], every[:, 0::2], every[:, 1::2]
        value = torch.stack((a * cos - b * sin, a * sin + b * cos), 2).flatten(1)
        return value, (a.abs() + b.abs()).repeat_interleave(2, 1)

    arguments = [d, alpha, table]
    return Case(epilogue, arguments, lambda p, e: ref.check(d, reference, p, e))


def piecewise(m, n, dtype, scale, level):
    """Catches a tile that computes the other piece, loads that belong to another tile after
    tiles without loads, or an output that one of the pieces leaves out."""
    limits = (768, 1536)

    def epilogue(efc_config, D, alpha, C, bias):
        value = efc_config.accum() * alpha
        plus = lambda: value + C.load()  # noqa: E731
        value = efc_config.piecewise(limits, plus, lambda: value * 0.5, plus)
        D.store(value + bias.remap_modes[:, 0, :].load())

    d, alpha = _output(m, n, dtype), _as_fp32(scale)
    c, bias = _normal((m, n), 16) * level, _normal(n, 13) * level

    def reference(x):
        column = torch.arange(n, device="cuda")
        is_middle = (column >= limits[0]) & (column < limits[1])
        value = torch.where(is_middle, x * alpha * 0.5, x * alpha + c.double())
        largest = (x * alpha).abs() + c.double().abs() + bias.double().abs()
        return value + bias.double(), largest

    return Case(epilogue, [d, alpha, c, bias], lambda p, e: ref.check(d, reference, p, e))


def _swiglu(gate, up):
    sigmoid = torch.sigmoid(gate)
    value = up * gate * sigmoid
    # An error of one unit in exp's argument moves the sigmoid by |gate| (1 - sigmoid)
    # units, and fp32 flushes a sigmoid below 2^-126 to zero.
    error = value.abs() * (1 + (1 - sigmoid) * gate.abs())
    return value, torch.where(sigmoid < 2.0**-126, value.abs() * 2.0**24, error)


def swiglu_of_columns(m, n, dtype, scale, level):
    """Catches a gate scaled as another column, or a split that drops what was done before."""

    def epilogue(efc_config, D, alpha, col_scale):
        value = efc_config.accum() * alpha * col_scale.remap_modes[:, 0, :].load()
        gate, up = efc_config.accum_split(2, value)
        D.store(up * efc_config.silu(gate))

    d, alpha, scales = _output(m, n // 2, dtype), _as_fp32(scale), _normal(n, 12)

    def reference(x):
        value = x * alpha * scales.double()
        return _swiglu(value[:, 0::2], value[:, 1::2])

    return Case(epilogue, [d, alpha, scales], lambda p, e: ref.check(d, reference, p, e))


_GUARD = 256  # one tile edge: what a kernel that ignores the output bounds would touch


def _reduction_target(size, start):
    """A destination holding ``start``, followed by elements the kernel must not touch."""
    buffer = torch.full((size + _GUARD,), 123.0, device="cuda")
    buffer[:size] = start
    return buffer, buffer[:size]


def reductions(m, n, dtype, scale, level):
    """Catches a partial tile whose elements past the output are folded in or written."""

    def epilogue(efc_config, D, total, low, high, col_sum, row_max, alpha, offset):
        value = efc_config.accum() * alpha + offset
        D.store(value)
        total.remap_modes[:, :, :].reduce(value, op=efc_config.ADD)
        low.remap_modes[:, :, :].reduce(value, op=efc_config.MIN)
        high.remap_modes[:, :, :].reduce(value, op=efc_config.MAX)
        col_sum.remap_modes[:, 0, :].reduce(value, op=efc_config.ADD)
        row_max.remap_modes[0, :, :].reduce(value, op=efc_config.MAX)

    d, alpha, offset = _output(m, n, dtype), _as_fp32(scale), _as_fp32(-7.0 * level)
    targets = [
        _reduction_target(size, start)
        for size, start in ((1, 0.0), (1, torch.inf), (1, -torch.inf), (n, 0.0), (m, -torch.inf))
    ]

    def check(p, e):
        def reference(x):
            return x * alpha + offset, (x * alpha).abs() + abs(offset)

        ref.check(d, reference, p, e)
        value, largest = reference(p)
        bound = e * abs(alpha) + 4 * 2.0**-24 * largest
        total, low, high, col_sum, row_max = (view for _, view in targets)
        # A CTA folds a subtile of at least 64x16 elements before its atomic.
        depth = 128 + m * n / (64 * 16)
        ref.check_reduction(total, value, "add", (0, 1), bound, depth)
        ref.check_reduction(low, value, "min", (0, 1), bound, 0)
        ref.check_reduction(high, value, "max", (0, 1), bound, 0)
        ref.check_reduction(col_sum, value, "add", (0,), bound, m)
        ref.check_reduction(row_max, value, "max", (1,), bound, 0)
        for buffer, view in targets:
            assert (buffer[view.numel() :] == 123.0).all(), "wrote past a reduction target"

    return Case(epilogue, [d, *(view for _, view in targets), alpha, offset], check)


CASES = {
    f.__name__: f
    for f in (
        store,
        scalar,
        vectors,
        residual,
        mixed,
        swiglu,
        swiglu_of_columns,
        complex_multiply,
        scale_per_position,
        rotation,
        piecewise,
        reductions,
    )
}


def block_scaled_output(m, n, fmt):
    """An empty NVFP4 or MXFP8 matrix: its codes and its scale buffer.  The bytes start as
    NaN scales, so a missing one is found."""
    block, columns = (16, n // 2) if fmt == "nvfp4" else (32, n)
    dtypes = {
        "nvfp4": (torch.float4_e2m1fn_x2, torch.float8_e4m3fn),
        "mxfp8": (torch.float8_e4m3fn, torch.float8_e8m0fnu),
    }[fmt]
    sizes = (m, columns), (ref.scale_factor_bytes(m, n // block),)
    return [
        torch.full(size, 0xFF, dtype=torch.uint8, device="cuda").view(dtype)
        for size, dtype in zip(sizes, dtypes)
    ]


def quantized(m, n, fmt, scale, level, norm=None):
    """Catches a scale of the wrong block or row, a maximum that misses elements, codes
    scaled by another block's scale, and a dropped norm constant."""

    def epilogue(efc_config, D, scales, alpha, norm, col_bias):
        value = efc_config.accum() * alpha + col_bias.remap_modes[:, 0, :].load()
        D.store(value, scales=scales, norm_constant=norm)

    d, scales = block_scaled_output(m, n, fmt)
    alpha, norm = _as_fp32(scale), _as_fp32(3.0 / level if norm is None else norm)
    bias = _normal(n, 13) * level

    def reference(x):
        value = x * alpha
        return value + bias.double(), value.abs() + bias.double().abs()

    def check(p, e):
        ref.check_block_scaled(d, scales, norm, reference, p, e)

    return Case(epilogue, [d, scales, alpha, norm, bias], check)


def quantized_and_plain(m, n, fmt, scale, level):
    """Catches a second output, of a type that spreads a row over lanes, or a reduction
    that disturbs the block maxima."""

    def epilogue(efc_config, D, scales, Aux, total, alpha):
        value = efc_config.accum() * alpha
        Aux.store(value)
        D.store(efc_config.relu(value), scales=scales)
        total.remap_modes[:, :, :].reduce(value * 0 + 1, op=efc_config.ADD)

    d, scales = block_scaled_output(m, n, fmt)
    aux, alpha = _output(m, n, torch.bfloat16), _as_fp32(scale)
    total = torch.zeros(1, device="cuda")

    def check(p, e):
        def reference(x):
            return (x * alpha).clamp(min=0), (x * alpha).abs()

        ref.check_block_scaled(d, scales, 1.0, reference, p, e)
        ref.check(aux, lambda x: (x * alpha, (x * alpha).abs()), p, e)
        assert total.item() == m * n

    return Case(epilogue, [d, scales, aux, total, alpha], check)


def quantized_twice(m, n, fmt, scale, level):
    """Catches an output that uses the block layout or the scratch memory of another one."""

    def epilogue(efc_config, D, scales, Other, other_scales, Aux, alpha):
        value = efc_config.accum() * alpha
        D.store(value, scales=scales)
        Other.store(value * value, scales=other_scales)
        Aux.store(value)

    d, scales = block_scaled_output(m, n, fmt)
    other, other_scales = block_scaled_output(m, n, "mxfp8" if fmt == "nvfp4" else "nvfp4")
    aux, alpha = _output(m, n, torch.float32), _as_fp32(scale)

    def check(p, e):
        def reference(x):
            return x * alpha, (x * alpha).abs()

        ref.check_block_scaled(d, scales, 1.0, reference, p, e)
        ref.check_block_scaled(
            other, other_scales, 1.0, lambda x: ((x * alpha) ** 2, (x * alpha) ** 2), p, e
        )
        ref.check(aux, reference, p, e)

    return Case(epilogue, [d, scales, other, other_scales, aux, alpha], check)


def quantized_and_transposed(m, n, fmt, scale, level):
    """Catches an output that is written with the axis order, the type or the transport of
    another one.  Not for one row, which has no contiguous columns; m a multiple of 4."""

    def epilogue(efc_config, D, scales, Aux, Direct, alpha):
        value = efc_config.accum() * alpha
        D.store(value, scales=scales)
        Aux.store(value)
        Direct.store(value, via=efc_config.SYNC_GMEM_STORE)

    d, scales = block_scaled_output(m, n, fmt)
    aux, direct = _output(n, m, torch.float32).mT, _output(m, n, torch.bfloat16)
    alpha = _as_fp32(scale)

    def check(p, e):
        def reference(x):
            return x * alpha, (x * alpha).abs()

        ref.check_block_scaled(d, scales, 1.0, reference, p, e)
        ref.check(aux, reference, p, e)
        ref.check(direct, reference, p, e)

    return Case(epilogue, [d, scales, aux, direct, alpha], check)


def quantized_swiglu(m, n, fmt, scale, level):
    """Catches scales of the accumulator's columns instead of the output's, which has half
    of them, and a block that a subtile cuts."""

    def epilogue(efc_config, D, scales, alpha):
        gate, up = efc_config.accum_split(2, efc_config.accum() * alpha)
        D.store(up * efc_config.silu(gate), scales=scales)

    d, scales = block_scaled_output(m, n // 2, fmt)
    alpha = _as_fp32(scale)

    def reference(x):
        return _swiglu(x[:, 0::2] * alpha, x[:, 1::2] * alpha)

    def check(p, e):
        ref.check_block_scaled(d, scales, 1.0, reference, p, e)

    return Case(epilogue, [d, scales, alpha], check)


# Epilogues with a block-scaled output; ``dtype`` is the name of its format.
QUANTIZED_CASES = {
    f.__name__: f
    for f in (quantized, quantized_and_plain, quantized_twice, quantized_and_transposed)
}


def matrix(t):
    """(rows, columns) or (batch, rows, columns) as the (M, N, L) tensor EFC takes.

    Rows or columns may be contiguous; the layout is dynamic."""
    t = (t if t.dim() == 3 else t.unsqueeze(0)).permute(1, 2, 0)
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic()


def _argument(x):
    if not isinstance(x, torch.Tensor):
        return x
    if x.dim() > 1:
        return matrix(x)
    vector = from_dlpack(x, assumed_align=16)
    return vector if x.numel() == 1 else vector.mark_layout_dynamic()


def _mainloop_arguments(a: ref.Operand, b: ref.Operand):
    arguments = [matrix(a.data.cuda()), matrix(b.data.cuda())]
    if a.scales is not None:
        arguments += [from_dlpack(x.scales.cuda(), assumed_align=16) for x in (a, b)]
    return arguments


def compile_gemm(gemm, a, b, case):
    """Compile ``gemm`` for the layouts of these arguments; ``run`` takes any sizes."""
    clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(
        gemm.cluster_shape_mn[0] * gemm.cluster_shape_mn[1]
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    kernel = gemm.compile(
        *_mainloop_arguments(a, b), clusters, stream, *map(_argument, case.arguments)
    )

    def run(a, b, case):
        kernel(*_mainloop_arguments(a, b), stream, *map(_argument, case.arguments))
        torch.cuda.synchronize()

    return run
