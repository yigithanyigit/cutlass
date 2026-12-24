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

import dataclasses

import pytest
import torch

import efc_cases
import efc_reference as ref
from efc_suite import *  # noqa: F403 -- the suite's tests run in this module
from efc_suite import make_gemm
from helpers.efc.dense_gemm.sm120 import DenseGemmEFCBlockScaledSm120

OPERATIONS = {
    "mxfp8": DenseGemmEFCBlockScaledSm120,
    "nvfp4": DenseGemmEFCBlockScaledSm120,
}
BASE_TILE = ((128, 128), False, (1, 1))
TILES = []


@pytest.mark.parametrize(
    "refused",
    [((256, 128), False, (1, 1)), ((128, 128), True, (1, 1)), ((128, 128), False, (2, 1))],
)
def test_efc_refuses_shapes_of_other_gpus(gpu, refused):
    """Catches a tile, a two-CTA MMA or a cluster that the kernel would ignore."""
    a, b = ref.make_operand("nvfp4", 256, 128, seed=1), ref.make_operand("nvfp4", 128, 128, seed=2)
    case = efc_cases.store(256, 128, torch.bfloat16, 1.0, 1.0)
    with pytest.raises(ValueError, match="SM120"):
        efc_cases.compile_gemm(make_gemm(gpu, "nvfp4", case.epilogue, refused), a, b, case)


@pytest.mark.parametrize(
    "of, message",
    [
        (lambda x: x.view(torch.float8_e5m2), "one dtype"),
        (lambda x: x[:128].mT.contiguous().mT, "contiguous along K"),
    ],
)
def test_efc_refuses_unsupported_mxfp8_operands(gpu, of, message):
    """Catches a B whose dtype or major the MMA would misread."""
    a, b = ref.make_operand("mxfp8", 128, 128, seed=1), ref.make_operand("mxfp8", 128, 128, seed=2)
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    b = dataclasses.replace(b, data=of(b.data))
    with pytest.raises(ValueError, match=message):
        efc_cases.compile_gemm(make_gemm(gpu, "mxfp8", case.epilogue), a, b, case)
