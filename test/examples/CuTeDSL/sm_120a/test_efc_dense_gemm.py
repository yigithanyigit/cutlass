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
import types

import pytest
import torch

import cutlass
import efc_cases
import efc_memcheck
import efc_reference as ref
import efc_suite
from blackwell_geforce.kernel.dense_gemm.dense_gemm import Sm120GemmKernel
from cutlass.cute.runtime import from_dlpack
from efc_ptx import *  # noqa: F403
from efc_speed import *  # noqa: F403
from efc_suite import *  # noqa: F403 -- the suite's tests run in this module
from efc_suite import make_gemm
from helpers.efc.dense_gemm.sm120 import DenseGemmEFCBlockScaledSm120, DenseGemmEFCSm120

OPERATIONS = {
    "fp8": DenseGemmEFCSm120,
    "bf16": DenseGemmEFCSm120,
    "mxfp8": DenseGemmEFCBlockScaledSm120,
    "nvfp4": DenseGemmEFCBlockScaledSm120,
}
BASE_TILE = ((128, 128), False, (1, 1))
TILES = [((128, 64), False, (1, 1))]
SPEED_LIMITS = {
    "standalone": 1.03,
    "vectors": 1.07,
    "silu": 1.08,
    "rotation": 1.09,
    "quantized output": 1.13,
}


def make_standalone_gemm():
    return Sm120GemmKernel(cutlass.Float32, (128, 128, 64))


HALF_TILE = types.SimpleNamespace(OPERATIONS=OPERATIONS, BASE_TILE=TILES[0], TILES=[])


@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
def test_efc_block_scales_of_parts(gpu, simple, output, tile):  # in place of the suite's
    """Catches a gate whose blocks are cut: the subtile here is always 32 columns wide."""
    a, b = (ref.make_operand(simple, 128, 128, seed=seed) for seed in (1, 2))
    case = efc_cases.quantized_swiglu(128, 128, output, 1.0, 1.0)
    with pytest.raises(ValueError, match="less than a block with one scale"):
        efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue, tile), a, b, case)


@pytest.mark.parametrize("operands", OPERATIONS)
def test_efc_half_tile(operands):
    """Catches a race that changes some launches with K inside a tile, and scale factors that
    are wrong at the ends of their range.  ``test_efc_tiles`` checks this tile at every size."""
    efc_suite.test_efc_repeats(HALF_TILE, operands, "residual")
    for dtype in (torch.float32, torch.float8_e4m3fn):
        efc_suite.test_efc_extreme_values(HALF_TILE, operands, "residual", dtype)


@pytest.mark.parametrize("kernel", efc_memcheck.KERNELS)
def test_efc_half_tile_stays_inside_tensors(kernel):
    efc_suite.test_efc_stays_inside_tensors(HALF_TILE, kernel)


@pytest.mark.parametrize(
    "refused",
    [
        ((256, 128), False, (1, 1)),
        ((64, 128), False, (1, 1)),
        ((128, 128), True, (1, 1)),
        ((128, 128), False, (2, 1)),
    ],
)
def test_efc_refuses_shapes_of_other_gpus(gpu, refused):
    """Catches a tile, a two-CTA MMA or a cluster that the kernel would ignore."""
    a, b = ref.make_operand("nvfp4", 256, 128, seed=1), ref.make_operand("nvfp4", 128, 128, seed=2)
    case = efc_cases.store(256, 128, torch.bfloat16, 1.0, 1.0)
    with pytest.raises(ValueError, match="SM120"):
        efc_cases.compile_gemm(make_gemm(gpu, "nvfp4", case.epilogue, refused), a, b, case)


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
    a, b = ref.make_operand(operand, 128, 128, seed=1), ref.make_operand(operand, 128, 128, seed=2)
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    b = dataclasses.replace(b, data=of(b.data))
    gemm = make_gemm(gpu, operand, case.epilogue)
    with pytest.raises(ValueError, match=message):
        efc_cases.compile_gemm(gemm, a, b, case)
    with pytest.raises(cutlass.testing.CantImplementError, match=message):
        gemm.check_implementable(*map(efc_cases.matrix, (a.data, b.data, case.arguments[0])))


def test_efc_refuses_32_bit_operands_and_other_accumulators(gpu):
    """Catches a TF32 operand that would reach the fp8 MMA, and an accumulator that the
    kernel would take for fp32."""
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    d = efc_cases.matrix(case.arguments[0])
    tf32 = from_dlpack(torch.ones(128, 128, 1, device="cuda"), assumed_align=16, force_tf32=True)
    gemm = make_gemm(gpu, "fp8", case.epilogue)
    with pytest.raises(cutlass.testing.CantImplementError, match="at most 16 bits"):
        gemm.check_implementable(tf32, tf32, d)
    a = efc_cases.matrix(torch.ones(128, 128, dtype=torch.float16, device="cuda"))
    gemm.acc_dtype = cutlass.Float16
    with pytest.raises(cutlass.testing.CantImplementError, match="fp32 accumulator"):
        gemm.check_implementable(a, a, d)


def test_efc_refuses_groups(gpu, simple):
    """Catches a fold over registers that hold parts of several rows: this GPU's threads do
    not hold whole rows of a subtile."""

    def epilogue(efc_config, D):
        D.store(efc_config.group_reduce(efc_config.accum(), 32))

    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    case = efc_cases.Case(epilogue, [torch.empty(128, 128, device="cuda")], None)
    with pytest.raises(ValueError, match="whole rows"):
        efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)
