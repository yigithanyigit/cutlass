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

import re
import types

import pytest
import torch

import cutlass
import efc_cases as cases
import efc_reference as ref
from blackwell.kernel.dense_gemm.dense_gemm_persistent import PersistentDenseGemmKernel
from cutlass.cutlass_dsl import CuTeDSL
from efc_cases import Kernel
from efc_speed import *  # noqa: F403
from efc_suite import *  # noqa: F403 -- the suite's tests run in this module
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
HALF_TILES = [((64, 128), False, (1, 1)), ((128, 128), True, (2, 1))]
WHOLE_ROWS = True
_FOUR_LANES = "fp8", HALF_TILES[0]
REFUSED = [
    (
        "split part of two lanes into a scalar",
        "several lanes",
        lambda c, D, X: (
            D.store(c.accum()),
            X.remap_modes[:, :, :].reduce(c.accum_split(2)[1], op=c.ADD),
        ),
        "fp8",
        ((64, 64), False, (1, 1)),
    ),
    # A scale-factor atom split over 8 CTAs faults on the GPU.
    ("wide cluster", "at most 4", lambda c, D, X: c.accum(), "mxfp8", ((128, 128), False, (8, 1))),
    (
        "scales of lanes",
        "two elements per byte",
        lambda c, D, X: D.store(c.accum(), scales=X),
        *_FOUR_LANES,
    ),
    ("group over lanes", "whole rows", lambda c, D, X: c.group_reduce(c.accum(), 64), *_FOUR_LANES),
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
    a, b = (ref.make_operand(operand, 256, 128, seed) for seed in (1, 2))
    case = cases.store((1, 256, 256), torch.bfloat16, 1, 1)
    Kernel(gpu, operand, paired).launch(a, b, case)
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


def test_efc_refuses_the_sm103_instruction(monkeypatch):
    """Catches the K=96 MMA in a kernel for a GPU that would trap on it."""
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "arch", "sm_100a")
    a, b = (ref.make_operand("nvfp4", 128, 256, seed) for seed in (1, 2))
    case = cases.store((1, 128, 128), torch.bfloat16, 1, 1)
    sm103 = types.SimpleNamespace(OPERATIONS={"nvfp4": DenseGemmEFCBlockScaledSm103})
    with pytest.raises(ValueError, match="cannot run on"):
        Kernel(sm103, "nvfp4", BASE_TILE).launch(a, b, case)
