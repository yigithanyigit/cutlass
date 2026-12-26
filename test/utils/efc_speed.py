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

"""The speed of fused epilogues, relative to a plain GEMM of the same run.

A time in microseconds changes with the power limit and the clock of the GPU; the ratio of two
kernels that take turns does not.  ``SPEED_LIMITS`` of a GPU's module are the worst ratios
measured over two jobs, plus 5 percent.  Run alone on the GPU::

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
import efc_cases as cases
import efc_reference as ref

SHAPE, K = (1, 4096, 6144), 2048
ROUNDS = 25


def _plain(shape, dtype=torch.bfloat16, activation="identity"):
    def epilogue(efc_config, D, alpha):
        D.store(getattr(efc_config, activation)(efc_config.accum() * alpha))

    return epilogue, [cases.output(shape, dtype), 1.0]


def _normalized_rotation(shape):
    def epilogue(efc_config, D, alpha, table):
        x = efc_config.accum() * alpha

        def rotated():
            mean = efc_config.group_reduce(x * x, 128) / 128.0
            a, b = efc_config.accum_split(2, x * efc_config.rsqrt(mean + 1e-6))
            cos, sin = efc_config.accum_split(2, table.load(repeat=True))
            return efc_config.accum_join(a * cos - b * sin, a * sin + b * cos)

        D.store(efc_config.piecewise((4096,), rotated, lambda: x))

    table = cases.normal((*shape[:2], 128), 1, torch.float16)
    return epilogue, [cases.output(shape, torch.bfloat16), 1.0, table]


SPEED_CASES = {
    "vectors": ("fp8", lambda s: cases.vectors(s, torch.bfloat16, 1.0, 1.0)),
    "silu": ("fp8", lambda s: _plain(s, activation="silu")),
    "rotation": (
        "nvfp4",
        lambda s: cases.rotation(s, torch.bfloat16, 1.0, 1.0, table_type=torch.float16),
    ),
    "normalized rotation": ("nvfp4", _normalized_rotation),
    "quantized output": ("nvfp4", lambda s: cases.quantized(s, "nvfp4", 1.0, 1.0)),
}


def _standalone(gpu, a, b):
    """The GEMM example of this GPU that does not use EFC."""
    arguments = [cases.to_cute(x) for x in (a.data, b.data, cases.output(SHAPE, torch.bfloat16))]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    kernel = cute.compile(gpu.make_standalone_gemm(), *arguments, clusters, stream)
    return lambda: (kernel(*arguments, stream), torch.cuda.synchronize())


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
    fmt, make = SPEED_CASES.get(speed_case, ("bf16", None))
    a, b = (ref.make_operand(fmt, rows, K, seed=rows) for rows in SHAPE[1:])
    a, b = (dataclasses.replace(x, value=None) for x in (a, b))

    def efc(case):
        kernel = cases.Kernel(gpu, fmt)
        return lambda: kernel.launch(a, b, case)

    plain = efc(_plain(SHAPE))
    base, tested = (plain, efc(make(SHAPE))) if make else (_standalone(gpu, a, b), plain)
    base_us, tested_us = _median_times(base, tested)
    ratio, limit = tested_us / base_us, gpu.SPEED_LIMITS[speed_case]
    with capsys.disabled():
        print(
            f"\n[BENCH] {fmt} {speed_case:<20} {tested_us:7.1f} us, base {base_us:7.1f} us, "
            f"ratio {ratio:.3f}, limit {limit:.2f}, {2e-6 * SHAPE[1] * SHAPE[2] * K / tested_us:7.1f} TFLOPS"
        )
    assert ratio <= limit
