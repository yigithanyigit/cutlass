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
from helpers.efc import Transport
from helpers.efc.dense_gemm.sm100 import DenseGemmEFC, DenseGemmEFCBlockScaled

OPERATIONS = {
    "bf16": DenseGemmEFC,
    "fp8": DenseGemmEFC,
    "mxfp8": DenseGemmEFCBlockScaled,
}
# One row, one short of and one past each tile edge, unequal M, N and K, outputs
# narrower than a subtile, and many tiles per CTA.  TMA needs 16-byte rows, so N is a
# multiple of 16: a gated bf16 output has N / 2 columns.
SIZES = [
    (1, 128, 128),
    (127, 112, 160),
    (129, 144, 256),
    (129, 16, 128),
    (257, 1040, 96),
    (4096, 4096, 1024),
]
# (MMA tile M and N, two-CTA MMA, cluster)
TILES = [
    ((128, 64), False, (1, 1)),
    ((128, 192), False, (1, 2)),
    ((256, 128), True, (2, 1)),
    ((256, 256), True, (2, 2)),
]
BASE_TILE = ((128, 128), False, (1, 1))


def _run_and_check(fmt, case_of, mnk, tile=BASE_TILE, run=None, magnitude=1.0, epilogue_scale=None):
    """Launch one case, compile it first unless ``run`` is given, and check it in fp64."""
    m, n, k = mnk
    a = ref.make_operand(fmt, m, k, seed=1, magnitude=magnitude)
    b = ref.make_operand(fmt, n, k, seed=2, magnitude=magnitude)
    product, bound = ref.matmul(a, b)
    if epilogue_scale is None:
        # Bring the scaled accumulator near one, where the activations bend.
        epilogue_scale = float(1 / product.square().mean().sqrt()) if magnitude else 1.0
    case = case_of(m, n, epilogue_scale)
    if run is None:
        tile_mn, use_2cta, cluster = tile
        gemm = OPERATIONS[fmt](
            acc_dtype=cutlass.Float32,
            epi_dtype=cutlass.Float32,
            use_2cta_instrs=use_2cta,
            mma_tiler_mn=tile_mn,
            cluster_shape_mn=cluster,
            epilogue_function_configuration=case.epilogue,
        )
        run = efc_cases.compile_gemm(gemm, a, b, case)
    run(a, b, case)
    case.check(product, bound)
    return run


def _case(name, dtype, **options):
    return lambda m, n, scale: efc_cases.CASES[name](m, n, dtype, scale, **options)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("name", efc_cases.CASES)
@pytest.mark.parametrize("fmt", OPERATIONS)
def test_efc_matches_fp64(fmt, name, dtype):
    """One compiled kernel gives the fp64 result, rounded once, at every size."""
    run = None
    for mnk in SIZES:
        run = _run_and_check(fmt, _case(name, dtype), mnk, run=run)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("name", efc_cases.CASES)
@pytest.mark.parametrize("fmt", OPERATIONS)
def test_efc_tiles(fmt, name, tile):
    """Catches a subtile, CTA or cluster offset that only another tile shape uses."""
    run = None
    for mnk in [(1, 128, 128), (257, 1040, 160), (1023, 784, 256)]:
        run = _run_and_check(fmt, _case(name, torch.bfloat16), mnk, tile, run)


@pytest.mark.parametrize("via", [Transport.TMA, Transport.SYNC_GMEM_LOAD, Transport.ASYNC_GMEM_LOAD])
def test_efc_vector_transports(via):
    """Catches a transport that reads a vector of the wrong tile or past its end."""
    run = None
    for mnk in SIZES:
        run = _run_and_check("fp8", _case("vectors", torch.bfloat16, via=via), mnk, run=run)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("name", efc_cases.CASES)
@pytest.mark.parametrize("fmt", OPERATIONS)
def test_efc_extreme_values(fmt, name, dtype):
    """Catches an intermediate that overflows, underflows or turns a zero into noise."""
    run = _run_and_check(fmt, _case(name, dtype), (129, 144, 256), magnitude=0.0)
    if fmt != "fp8":  # plain fp8 has no scale to move its range
        for magnitude in (2.0**-40, 2.0**40):
            _run_and_check(fmt, _case(name, dtype), (129, 144, 256), run=run, magnitude=magnitude)
    for epilogue_scale in (2.0**-100, 2.0**100):
        _run_and_check(
            fmt, _case(name, dtype), (129, 144, 256), run=run, epilogue_scale=epilogue_scale
        )
