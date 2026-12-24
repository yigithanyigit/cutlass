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

import pytest
import torch

import cutlass
import efc_cases
import efc_reference as ref
from helpers.efc.dense_gemm.sm100 import DenseGemmEFC, DenseGemmEFCBlockScaled

OPERATIONS = {
    "bf16": DenseGemmEFC,
    "fp8": DenseGemmEFC,
    "mxfp8": DenseGemmEFCBlockScaled,
}
# One row, one short of and one past each tile edge, unequal M, N and K, a narrow
# output, and a size with many tiles per CTA.  TMA needs 16-byte rows, so N is a multiple
# of 16: a gated bf16 output has N / 2 columns.
SIZES = [(1, 128, 128), (127, 112, 144), (129, 144, 256), (257, 1040, 96), (2048, 1536, 512)]


@pytest.fixture(autouse=True)
def _requires_sm100():
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("This test requires an SM100 GPU")


def _gemm(fmt, epilogue, tile_mn=(128, 128), use_2cta=False, cluster=(1, 1)):
    return OPERATIONS[fmt](
        acc_dtype=cutlass.Float32,
        epi_dtype=cutlass.Float32,
        use_2cta_instrs=use_2cta,
        mma_tiler_mn=tile_mn,
        cluster_shape_mn=cluster,
        epilogue_function_configuration=epilogue,
    )


def _k(fmt, k):
    # A row of K elements is a multiple of 16 bytes.
    return k if fmt != "nvfp4" else (k + 31) // 32 * 32


def _run_and_check(fmt, name, dtype, mnk, run=None, magnitude=1.0, **gemm_options):
    """Launch one case, compile it first unless ``run`` is given, and check it in fp64."""
    m, n, k = mnk
    k = _k(fmt, k)
    a = ref.make_operand(fmt, m, k, seed=1, magnitude=magnitude)
    b = ref.make_operand(fmt, n, k, seed=2, magnitude=magnitude)
    product, bound = ref.matmul(a, b)
    # Bring the scaled accumulator near one, where the activations bend.
    scale = float(1 / product.square().mean().sqrt()) if magnitude else 1.0
    case = efc_cases.CASES[name](m, n, dtype, scale)
    if run is None:
        run = efc_cases.compile_gemm(_gemm(fmt, case.epilogue, **gemm_options), a, b, case)
    run(a, b, case)
    case.check(product, bound)
    return run


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("name", efc_cases.CASES)
@pytest.mark.parametrize("fmt", OPERATIONS)
def test_efc_matches_fp64(fmt, name, dtype):
    """One compiled kernel gives the fp64 result, rounded once, at every size."""
    run = None
    for mnk in SIZES:
        run = _run_and_check(fmt, name, dtype, mnk, run)


@pytest.mark.parametrize("magnitude", [0.0, 2.0**-40, 2.0**40])
@pytest.mark.parametrize("name", efc_cases.CASES)
@pytest.mark.parametrize("fmt", OPERATIONS)
def test_efc_extreme_values(fmt, name, magnitude):
    """Catches an intermediate that overflows, underflows or turns a zero into noise."""
    if fmt == "fp8" and magnitude:
        pytest.skip("Plain fp8 has no scale to move its range")
    _run_and_check(fmt, name, torch.bfloat16, (129, 144, 256), magnitude=magnitude)
