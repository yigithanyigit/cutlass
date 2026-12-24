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

ALPHA = 0.37


@dataclasses.dataclass
class Case:
    """``arguments`` follow the parameters of ``epilogue``; ``check`` gets (product, bound)."""

    epilogue: typing.Callable
    arguments: list
    check: typing.Callable


def _normal(shape, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype).cuda()


def _wide(x):
    return x.double()


def _output(m, n, dtype):
    # NaN, so an element the kernel does not write is wrong whatever its expected value.
    return torch.full((m, n), torch.nan, dtype=dtype, device="cuda")


def store(m, n, dtype, scale):
    """Catches a wrong MMA, scale-factor or store layout."""

    def epilogue(efc_config, D):
        D.store(efc_config.accum())

    d = _output(m, n, dtype)
    return Case(epilogue, [d], lambda p, e: ref.check(d, lambda x: (x, x.abs()), p, e))


def scalar(m, n, dtype, scale):
    """Catches a dropped or doubled scalar."""

    def epilogue(efc_config, D, alpha):
        D.store(efc_config.accum() * alpha)

    d, alpha = _output(m, n, dtype), ALPHA * scale
    # The kernel receives alpha as fp32.
    a = torch.tensor(alpha, dtype=torch.float32).double()
    return Case(
        epilogue, [d, alpha], lambda p, e: ref.check(d, lambda x: (x * a, (x * a).abs()), p, e)
    )


def vectors(m, n, dtype, scale, **transport):
    """Catches swapped rows and columns, a vector of the wrong tile, a dropped input."""

    def epilogue(efc_config, D, row_scale, col_scale, col_bias):
        value = efc_config.accum() * row_scale.remap_modes[0, :, :].load(**transport)
        value = value * col_scale.remap_modes[:, 0, :].load(**transport)
        D.store(value + col_bias.remap_modes[:, 0, :].load(**transport))

    d = _output(m, n, dtype)
    r, c = _normal(m, 11) * scale, _normal(n, 12)
    b = _normal(n, 13, torch.bfloat16)

    def reference(x):
        scaled = x * _wide(r)[:, None] * _wide(c)[None, :]
        return scaled + _wide(b)[None, :], scaled.abs() + _wide(b).abs()[None, :]

    return Case(epilogue, [d, r, c, b], lambda p, e: ref.check(d, reference, p, e))


def residual(m, n, dtype, scale):
    """Catches a full-size input read from the wrong subtile, and a lost second output."""

    def epilogue(efc_config, C, D, Aux, alpha):
        value = efc_config.accum() * alpha
        Aux.store(value)
        D.store(efc_config.relu(value) + C.load())

    c = _normal((m, n), 14, dtype)
    d, aux = _output(m, n, dtype), _output(m, n, dtype)
    alpha = ALPHA * scale
    a = torch.tensor(alpha, dtype=torch.float32).double()

    def check(p, e):
        ref.check(aux, lambda x: (x * a, (x * a).abs()), p, e)
        ref.check(
            d,
            lambda x: ((x * a).clamp(min=0) + _wide(c), (x * a).abs() + _wide(c).abs()),
            p,
            e,
        )

    return Case(epilogue, [c, d, aux, alpha], check)


def swiglu(m, n, dtype, scale):
    """Catches a gate paired with the wrong column."""

    def epilogue(efc_config, D, alpha):
        gate, up = efc_config.accum_split(2)
        D.store(up * alpha * efc_config.silu(gate * alpha))

    d, alpha = _output(m, n // 2, dtype), ALPHA * scale
    a = torch.tensor(alpha, dtype=torch.float32).double()

    def reference(x):
        gate, up = x[:, 0::2] * a, x[:, 1::2] * a
        # exp's relative error grows with its argument, |gate| units in the last place.
        return up * gate * torch.sigmoid(gate), (up * gate).abs() * (1 + gate.abs())

    return Case(epilogue, [d, alpha], lambda p, e: ref.check(d, reference, p, e))


CASES = {f.__name__: f for f in (store, scalar, vectors, residual, swiglu)}


def matrix(t):
    """(rows, columns) as the (M, N, L) tensor EFC takes, row-major with a dynamic layout."""
    t = t.unsqueeze(0).permute(1, 2, 0)
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=1)


def _argument(x):
    if not isinstance(x, torch.Tensor):
        return x
    return matrix(x) if x.dim() == 2 else from_dlpack(x, assumed_align=16)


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
