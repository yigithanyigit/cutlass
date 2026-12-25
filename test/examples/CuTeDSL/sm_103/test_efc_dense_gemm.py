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

"""The EFC suite (``test/utils/efc_suite.py``) on SM103, which runs the SM100 operations
and has a block-scaled one of its own."""

import re

import cutlass
import efc_cases
import efc_reference as ref
import torch
from blackwell.kernel.dense_gemm.dense_gemm_persistent import PersistentDenseGemmKernel
from cutlass.cutlass_dsl import CuTeDSL
from efc_groups import *  # noqa: F403
from efc_ptx import *  # noqa: F403
from efc_speed import *  # noqa: F403
from efc_suite import *  # noqa: F403 -- the suite's tests run in this module
from efc_suite import make_gemm
from helpers.efc.dense_gemm.sm100 import DenseGemmEFC
from helpers.efc.dense_gemm.sm103 import DenseGemmEFCBlockScaledSm103

OPERATIONS = {
    "fp8": DenseGemmEFC,
    "bf16": DenseGemmEFC,
    "mxfp8": DenseGemmEFCBlockScaledSm103,
    "nvfp4": DenseGemmEFCBlockScaledSm103,
}
BASE_TILE = ((128, 128), False, (1, 1))
TILES = [
    ((128, 64), False, (1, 1)),
    ((128, 192), False, (1, 2)),
    ((128, 256), False, (1, 1)),
    ((256, 64), True, (2, 1)),
    ((256, 128), True, (2, 1)),
    ((256, 192), True, (2, 1)),
    ((256, 256), True, (2, 2)),
]
SPEED_LIMITS = {
    "standalone": 1.06,
    "vectors": 1.05,
    "silu": 1.24,
    "rotation": 1.14,
    "normalized rotation": 1.15,
    "quantized output": 0.89,
}


def make_standalone_gemm():
    return PersistentDenseGemmKernel(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=False,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        use_tma_store=True,
    )


def test_efc_nvfp4_takes_three_instructions_per_k_tile(gpu, tmp_path, monkeypatch):
    """Catches a silent fall back to the four K=64 instructions of SM100."""
    settings = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(settings, "keep_ptx", True)
    monkeypatch.setattr(settings, "dump_dir", str(tmp_path))
    a, b = ref.make_operand("nvfp4", 128, 256, seed=1), ref.make_operand("nvfp4", 128, 256, seed=2)
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    efc_cases.compile_gemm(make_gemm(gpu, "nvfp4", case.epilogue), a, b, case)
    (path,) = tmp_path.glob("*.ptx")
    assert len(re.findall(r"\btcgen05\.mma\.", path.read_text())) == 3
