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

"""The speed of fused epilogues, relative to a plain GEMM of the same run.

A time in microseconds changes with the power limit and the clock of the GPU; the ratio of two
kernels that take turns does not.  Each GPU's module lists its cases and their largest ratio in
``SPEED_LIMITS``: the worst one measured over two jobs, plus 5 percent.  Run alone on the GPU::

    pytest -m bench -s test/examples/CuTeDSL/sm_100a/test_efc_dense_gemm.py
"""

import dataclasses
import statistics

import cuda.bindings.driver as cuda
import pytest
import torch
from torch.profiler import ProfilerActivity, profile

import cutlass
import cutlass.cute as cute
import efc_cases
import efc_reference as ref
from efc_suite import make_gemm

M, N, K = 4096, 6144, 2048
ROUNDS = 25


def _matrix(columns=N, dtype=torch.bfloat16):
    return torch.zeros(M, columns, dtype=dtype, device="cuda")


def _ones(length):
    return torch.ones(length, device="cuda")


def _plain(efc_config, D, alpha):
    D.store(efc_config.accum() * alpha)


def _vectors():
    def epilogue(efc_config, D, alpha, row_scale, col_scale, bias):
        x = efc_config.accum() * alpha * row_scale.remap_modes[0, :, :].load()
        D.store(x * col_scale.remap_modes[:, 0, :].load() + bias.remap_modes[:, 0, :].load())

    return epilogue, [_matrix(), 1.0, _ones(M), _ones(N), _ones(N)]


def _silu():
    def epilogue(efc_config, D, alpha):
        D.store(efc_config.silu(efc_config.accum() * alpha))

    return epilogue, [_matrix(), 1.0]


def _rotation():
    def epilogue(efc_config, D, alpha, table):
        a, b = efc_config.accum_split(2, efc_config.accum() * alpha)
        cos, sin = efc_config.accum_split(2, table.load(repeat=True))
        D.store(efc_config.accum_join(a * cos - b * sin, a * sin + b * cos))

    return epilogue, [_matrix(), 1.0, _matrix(128, torch.float16)]


def _normalized_rotation():
    def epilogue(efc_config, D, alpha, table):
        x = efc_config.accum() * alpha

        def rotated():
            mean = efc_config.group_reduce(x * x, 128) / 128.0
            a, b = efc_config.accum_split(2, x * efc_config.rsqrt(mean + 1e-6))
            cos, sin = efc_config.accum_split(2, table.load(repeat=True))
            return efc_config.accum_join(a * cos - b * sin, a * sin + b * cos)

        D.store(efc_config.piecewise((4096,), rotated, lambda: x))

    return epilogue, [_matrix(), 1.0, _matrix(128, torch.float16)]


def _quantized_output():
    def epilogue(efc_config, D, scales, alpha):
        D.store(efc_config.accum() * alpha, scales=scales)

    return epilogue, [*efc_cases.block_scaled_output(M, N, "nvfp4"), 1.0]


CASES = {
    "vectors": ("fp8", _vectors),
    "silu": ("fp8", _silu),
    "rotation": ("nvfp4", _rotation),
    "normalized rotation": ("nvfp4", _normalized_rotation),
    "quantized output": ("nvfp4", _quantized_output),
}


def _compile_efc(gpu, fmt, a, b, epilogue, arguments):
    case = efc_cases.Case(epilogue, arguments, None)
    run = efc_cases.compile_gemm(make_gemm(gpu, fmt, epilogue), a, b, case)
    return lambda: run(a, b, case)


def _compile_standalone(gpu, a, b):
    """The GEMM example of this GPU that does not use EFC."""
    arguments = [efc_cases.matrix(x) for x in (a.data, b.data, _matrix())]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    kernel = cute.compile(gpu.make_standalone_gemm(), *arguments, clusters, stream)

    def run():
        kernel(*arguments, stream)
        torch.cuda.synchronize()

    return run


def _median_times(first, second):
    """Microseconds on the GPU of two kernels that take turns, in the order 1 2 2 1."""
    for run in (first, second) * 5:
        run()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(ROUNDS):
            for run in (first, second) if i % 2 == 0 else (second, first):
                run()
    events = prof.profiler.kineto_results.events()
    launches = sorted((e.start_ns(), e.duration_ns()) for e in events if "kernel" in e.name())
    assert len(launches) == 2 * ROUNDS, f"the profiler saw {len(launches)} launches"
    times = [[], []]
    for i, (_, duration) in enumerate(launches):
        times[(i + i // 2) % 2].append(duration / 1000)
    return map(statistics.median, times)


@pytest.mark.bench
def test_efc_speed(gpu, speed_case, request, capsys):
    """Catches an epilogue, or with "standalone" the whole GEMM, that got slower."""
    if "bench" not in request.config.option.markexpr or hasattr(request.config, "workerinput"):
        pytest.skip("needs the GPU for itself; run with: pytest -m bench")
    fmt, make = CASES.get(speed_case, ("bf16", None))
    a, b = (ref.make_operand(fmt, rows, K, seed=rows) for rows in (M, N))
    a, b = (dataclasses.replace(x, data=x.data.cuda(), value=None) for x in (a, b))
    plain = _compile_efc(gpu, fmt, a, b, _plain, [_matrix(), 1.0])
    if make:
        base, tested = plain, _compile_efc(gpu, fmt, a, b, *make())
    else:
        base, tested = _compile_standalone(gpu, a, b), plain
    base_us, tested_us = _median_times(base, tested)
    ratio, limit = tested_us / base_us, gpu.SPEED_LIMITS[speed_case]
    with capsys.disabled():
        print(
            f"\n[BENCH] {fmt} {speed_case:<20} {tested_us:7.1f} us, base {base_us:7.1f} us, "
            f"ratio {ratio:.3f}, limit {limit:.2f}, {2e-6 * M * N * K / tested_us:7.1f} TFLOPS"
        )
    assert ratio <= limit
