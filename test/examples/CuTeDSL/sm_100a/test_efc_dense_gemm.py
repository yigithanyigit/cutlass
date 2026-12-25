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

import re

import pytest
import torch

import cutlass
import efc_cases
import efc_reference as ref
from blackwell.kernel.dense_gemm.dense_gemm_persistent import PersistentDenseGemmKernel
from cutlass.cutlass_dsl import CuTeDSL
from efc_groups import *  # noqa: F403
from efc_ptx import *  # noqa: F403
from efc_speed import *  # noqa: F403
from efc_suite import *  # noqa: F403 -- the suite's tests run in this module
from efc_suite import (
    make_case,
    make_gemm,
    run_and_check,
    test_efc_batches_of_tables,
    test_efc_column_index,
)
from helpers.efc.dense_gemm.sm100 import DenseGemmEFC, DenseGemmEFCBlockScaled
from helpers.efc.dense_gemm.sm103 import DenseGemmEFCBlockScaledSm103

OPERATIONS = {
    "fp8": DenseGemmEFC,
    "bf16": DenseGemmEFC,
    "mxfp8": DenseGemmEFCBlockScaled,
    "nvfp4": DenseGemmEFCBlockScaled,
}
BASE_TILE = ((128, 128), False, (1, 1))
TILES = [
    ((128, 64), False, (1, 1)),
    ((128, 192), False, (1, 2)),
    ((256, 128), True, (2, 1)),
    ((256, 192), True, (2, 1)),
    ((256, 256), True, (2, 2)),
]
SPEED_LIMITS = {
    "standalone": 1.05,
    "vectors": 1.06,
    "silu": 1.23,
    "rotation": 1.15,
    "normalized rotation": 1.12,
    "quantized output": 0.91,
}


def make_standalone_gemm():
    return PersistentDenseGemmKernel(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=False,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        use_tma_store=True,
    )


@pytest.mark.parametrize("half", [((64, 128), False, (1, 1)), ((128, 128), True, (2, 1))])
@pytest.mark.parametrize("name", [*efc_cases.CASES, *efc_cases.QUANTIZED_CASES])
def test_efc_half_tiles(gpu, simple, half, name):
    """Catches a layout that only 64 rows per CTA have: rows spread over lanes, or an
    epilogue tile of separate columns."""
    if name not in efc_cases.QUANTIZED_CASES:
        outputs = [torch.bfloat16, torch.float32]
    elif half[1] or name == "quantized_and_transposed":
        outputs = ["nvfp4", "mxfp8"]
    else:
        # Four lanes share the columns of a row, and no lane has the two of an fp4 byte.
        # A wide output with contiguous columns makes the lanes load whole rows.
        outputs = ["mxfp8"] if name != "quantized_twice" else []
        with pytest.raises(ValueError, match="two elements per byte"):
            run_and_check(gpu, simple, make_case(name, "nvfp4"), (128, 128, 128), half)
    for output in outputs:
        run = None
        for mnk in [(4, 128, 128), (260, 1056, 160), (4096, 4096, 256)]:
            run = run_and_check(gpu, simple, make_case(name, output), mnk, half, run)


@pytest.mark.parametrize("half", [((64, 128), False, (1, 1)), ((128, 128), True, (2, 1))])
def test_efc_half_tiles_with_tables(gpu, simple, half):
    """Catches a split of BF16 values that lanes exchange as 32 bits."""
    test_efc_batches_of_tables(gpu, simple, half, "n", cutlass.BFloat16)
    test_efc_column_index(gpu, simple, half, 700)


def test_efc_refuses_to_reduce_a_split_part_of_other_lanes(gpu):
    """Catches a part counted twice: with an MMA tile M of 64, two lanes hold each part."""

    def epilogue(efc_config, D, total):
        gate, up = efc_config.accum_split(2)
        D.store(gate)
        total.remap_modes[:, :, :].reduce(up, op=efc_config.ADD)

    a, b = ref.make_operand("fp8", 128, 128, seed=1), ref.make_operand("fp8", 128, 128, seed=2)
    d = torch.empty(128, 64, dtype=torch.bfloat16, device="cuda")
    case = efc_cases.Case(epilogue, [d, torch.zeros(1, device="cuda")], None)
    with pytest.raises(ValueError, match="several lanes"):
        efc_cases.compile_gemm(
            make_gemm(gpu, "fp8", epilogue, ((64, 64), False, (1, 1))), a, b, case
        )


def test_efc_refuses_wide_clusters_of_block_scaled_operands(gpu):
    """Catches a scale-factor atom split over 8 CTAs, which faults on the GPU."""
    a, b = ref.make_operand("mxfp8", 128, 128, seed=1), ref.make_operand("mxfp8", 128, 128, seed=2)
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    with pytest.raises(ValueError, match="at most 4"):
        efc_cases.compile_gemm(
            make_gemm(gpu, "mxfp8", case.epilogue, ((128, 128), False, (8, 1))), a, b, case
        )


@pytest.mark.parametrize(
    "operand, paired",
    [
        ("fp8", ((256, 128), True, (2, 1))),
        ("nvfp4", ((256, 256), True, (2, 2))),  # one accumulator stage
    ],
)
def test_efc_signals_between_ctas_have_cluster_scope(gpu, operand, paired, tmp_path, monkeypatch):
    """Catches a signal between the CTAs of a paired MMA, or its wait, that PTX scopes to
    one CTA: the MMA could then overwrite TMEM that the other CTA still reads.  No launch
    shows this, because today's hardware orders the two anyway."""
    settings = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(settings, "keep_ptx", True)
    monkeypatch.setattr(settings, "dump_dir", str(tmp_path))
    a, b = ref.make_operand(operand, 256, 128, seed=1), ref.make_operand(operand, 256, 128, seed=2)
    case = efc_cases.store(256, 256, torch.bfloat16, 1.0, 1.0)
    efc_cases.compile_gemm(make_gemm(gpu, operand, case.epilogue, paired), a, b, case)
    (path,) = tmp_path.glob("*.ptx")
    ptx = path.read_text()
    arrives = re.findall(r"mbarrier\.arrive(\S*)\.shared::cluster\.b64", ptx)
    assert len(arrives) >= 2 and all(".cluster" in scope for scope in arrives), arrives
    # The waits for a free accumulator stage, for the last one, and before TMEM is freed.
    # Each has a fence after it, as has the wait for a full stage, and each kind of arrive
    # has one before it.
    assert len(re.findall(r"mbarrier\.try_wait\S*\.cluster\.shared", ptx)) >= 3
    assert ptx.count("tcgen05.fence::after_thread_sync") >= 4
    assert ptx.count("tcgen05.fence::before_thread_sync") >= 2


def test_efc_refuses_the_sm103_instruction(gpu, monkeypatch):
    """Catches the K=96 MMA in a kernel for a GPU that would trap on it."""
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "arch", "sm_100a")
    a, b = ref.make_operand("nvfp4", 128, 256, seed=1), ref.make_operand("nvfp4", 128, 256, seed=2)
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    gemm = DenseGemmEFCBlockScaledSm103(
        acc_dtype=cutlass.Float32,
        epi_dtype=cutlass.Float32,
        use_2cta_instrs=False,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        epilogue_function_configuration=case.epilogue,
    )
    with pytest.raises(ValueError, match="cannot run on"):
        efc_cases.compile_gemm(gemm, a, b, case)
    d = efc_cases.matrix(case.arguments[0])
    with pytest.raises(cutlass.testing.CantImplementError, match="cannot run on"):
        gemm.check_implementable(efc_cases.matrix(a.data), efc_cases.matrix(b.data), d)
