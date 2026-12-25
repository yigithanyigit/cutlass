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

"""The generated code of EFC kernels, against the recorded one.

A change that no kernel should notice must leave every hash in ``efc_ptx.json`` as it is.  After an
intended change, or for a new version of the DSL, record them again and review which ones moved::

    EFC_RECORD_PTX=1 pytest -k ptx_is_as_recorded test/examples/CuTeDSL/sm_100a/test_efc_dense_gemm.py
"""

import hashlib
import json
import os
import pathlib
import re

import pytest
import torch

import cutlass
import efc_cases
import efc_reference as ref
from cutlass.cutlass_dsl import CuTeDSL
from efc_suite import make_gemm

RECORDED = pathlib.Path(__file__).with_name("efc_ptx.json")


def _compile(gpu, fmt, name, tile, folder):
    """The target and a hash of the PTX, without the symbols: they hold the names of files."""
    a, b = (ref.make_operand(fmt, 256, 256, seed=seed) for seed in (1, 2))
    case = efc_cases.CASES[name](256, 256, torch.bfloat16, 1.0, 1.0)
    efc_cases.compile_gemm(make_gemm(gpu, fmt, case.epilogue, tile), a, b, case)
    (path,) = folder.glob("*.ptx")
    ptx = re.sub(r"[\w$]*(helpersefc|cutlass_kernel)[\w$]*", "SYMBOL", path.read_text())
    path.unlink()
    return re.search(r"\.target (\w+)", ptx)[1], hashlib.sha256(ptx.encode()).hexdigest()[:16]


def test_efc_ptx_is_as_recorded(gpu, fmt, tmp_path, monkeypatch):
    """Catches a change for one feature that reaches the kernels without it."""
    recorded = json.loads(RECORDED.read_text())
    version, record = cutlass.__version__, "EFC_RECORD_PTX" in os.environ
    if version not in recorded and not record:
        pytest.skip(f"no PTX recorded for version {version} of the DSL")
    settings = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(settings, "keep_ptx", True)
    monkeypatch.setattr(settings, "dump_dir", str(tmp_path))
    kernels = [(name, gpu.BASE_TILE) for name in efc_cases.CASES]
    kernels += [(name, gpu.TILES[-1]) for name in ("store", "vectors", "mixed")]
    hashes = {}
    for name, tile in kernels:
        target, digest = _compile(gpu, fmt, name, tile, tmp_path)
        hashes[f"{fmt} {name} {tile[0][0]}x{tile[0][1]}"] = digest
    if record:
        recorded.setdefault(version, {}).setdefault(target, {}).update(hashes)
        RECORDED.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")
        return
    known = recorded[version].get(target, {})
    changed = [label for label, digest in hashes.items() if known.get(label) != digest]
    assert not changed, f"the generated code changed, see efc_ptx.py: {changed}"
