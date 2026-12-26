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

import dataclasses

import pytest
import torch

import cutlass
import efc_cases as cases
import efc_reference as ref
from blackwell_geforce.kernel.dense_gemm.dense_gemm import Sm120GemmKernel
from cutlass.cute.runtime import from_dlpack
from efc_cases import Kernel
from efc_speed import *  # noqa: F403
from efc_suite import *  # noqa: F403 -- the suite's tests run in this module
from helpers.efc.dense_gemm.sm120 import DenseGemmEFCBlockScaledSm120, DenseGemmEFCSm120

OPERATIONS = {
    "fp8": DenseGemmEFCSm120,
    "bf16": DenseGemmEFCSm120,
    "mxfp8": DenseGemmEFCBlockScaledSm120,
    "nvfp4": DenseGemmEFCBlockScaledSm120,
}
BASE_TILE = ((128, 128), False, (1, 1))
TILES = [((128, 64), False, (1, 1))]
HALF_TILES, WHOLE_ROWS = [], False
REFUSED = [
    ("group", "whole rows", lambda c, D, X: c.group_reduce(c.accum(), 32)),
    (
        "scales of parts",
        "less than a block with one scale",
        lambda c, D, X: D.store(c.accum_split(2)[0], scales=X),
    ),
    # A tile, a two-CTA MMA or a cluster that the kernel would ignore.
    *(
        (f"shape {i}", "SM120", lambda c, D, X: c.accum(), "nvfp4", tile)
        for i, tile in enumerate(
            [
                ((256, 128), False, (1, 1)),
                ((64, 128), False, (1, 1)),
                ((128, 128), True, (1, 1)),
                ((128, 128), False, (2, 1)),
            ]
        )
    ),
]
SPEED_LIMITS = {
    "standalone": 1.03,
    "vectors": 1.07,
    "silu": 1.08,
    "rotation": 1.09,
    "quantized output": 1.13,
}


def make_standalone_gemm():
    return Sm120GemmKernel(cutlass.Float32, (128, 128, 64))


@pytest.mark.parametrize("operand", ["fp8", "mxfp8"])
@pytest.mark.parametrize(
    "of, message",
    [
        (lambda x: x.view(torch.float8_e5m2), "one dtype"),
        (lambda x: x.mT.contiguous().mT, "contiguous along K"),
    ],
)
def test_efc_refuses_unsupported_operands(gpu, operand, of, message):
    """Catches a B whose dtype or major the MMA would misread."""
    a, b = (ref.make_operand(operand, 128, 128, seed) for seed in (1, 2))
    b = dataclasses.replace(b, data=of(b.data))
    with pytest.raises(ValueError, match=message):
        Kernel(gpu, operand).launch(a, b, cases.store((1, 128, 128), torch.bfloat16, 1, 1))


def test_efc_refuses_32_bit_operands_and_other_accumulators(gpu):
    """Catches a TF32 operand that would reach the fp8 MMA, and an accumulator that the
    kernel would take for fp32."""
    epilogue, (d,) = cases.store((1, 128, 128), torch.bfloat16, 1, 1)
    gemm = Kernel(gpu, "fp8")
    gemm = gemm.operation(**gemm.options, epilogue_function_configuration=epilogue)
    tf32 = from_dlpack(torch.ones(128, 128, 1, device="cuda"), assumed_align=16, force_tf32=True)
    with pytest.raises(cutlass.testing.CantImplementError, match="at most 16 bits"):
        gemm.check_implementable(tf32, tf32, cases.to_cute(d))
    a = cases.to_cute(torch.ones(128, 128, dtype=torch.float16, device="cuda"))
    gemm.acc_dtype = cutlass.Float16
    with pytest.raises(cutlass.testing.CantImplementError, match="fp32 accumulator"):
        gemm.check_implementable(a, a, cases.to_cute(d))
