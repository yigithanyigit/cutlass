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

"""Launches at the edges of a tile, to find accesses outside of a tensor.

    PYTHONPATH=test/utils:examples/python/CuTeDSL python test/utils/efc_memcheck.py MODULE CLASS

A fault ends the CUDA context of the process, so tests run this file as a child.
"""

import importlib
import sys

import cuda.bindings.driver as cuda
import cutlass
import efc_cases
import efc_reference as ref
import torch
from helpers.efc import Transport


def _checked(result):
    error, *values = result
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(str(error))
    return values[0] if values else None


def guarded(value):
    """A copy of ``value`` whose last byte is the last byte of mapped memory, so that the
    first access past its end faults.  The memory lives until the process ends."""
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = 0
    access = cuda.CUmemAccessDesc()
    access.location = prop.location
    access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    page = 2 << 20
    mapped = -(-value.nbytes // page) * page
    pointer = int(_checked(cuda.cuMemAddressReserve(mapped + page, 0, 0, 0)))
    _checked(cuda.cuMemMap(pointer, mapped, 0, _checked(cuda.cuMemCreate(mapped, prop, 0)), 0))
    _checked(cuda.cuMemSetAccess(pointer, mapped, [access], 1))
    storage = torch._C._construct_storage_from_data_pointer(pointer, torch.device("cuda:0"), mapped)
    first = (mapped - value.nbytes) // value.element_size()
    return (
        torch.empty(0, dtype=value.dtype, device="cuda")
        .set_(storage, first, value.shape)
        .copy_(value)
    )


def async_loads(m, n):
    """``Transport.ASYNC_GMEM_LOAD`` has no bounds check in hardware, unlike TMA."""

    def epilogue(efc_config, D, C):
        D.store(efc_config.accum() + C.load(via=Transport.ASYNC_GMEM_LOAD))

    c = torch.randint(-9, 9, (1, m, n), device="cuda").float()
    return epilogue, [torch.zeros_like(c), c], lambda x: [x + c]


def main(module, name):
    tile_m, tile_n = 128, 128
    run = None
    for m, n in [(1, 368), (tile_m - 1, 368), (tile_m + 1, 368), (tile_m, 400), (tile_m, 32)]:
        generator = torch.Generator().manual_seed(1)
        a, b = (torch.randint(-1, 2, (1, x, 32), generator=generator).double() for x in (m, n))
        epilogue, arguments, expected = async_loads(m, n)
        case = efc_cases.Case(epilogue, [guarded(x) for x in arguments], None)
        operands = [ref.make_exact("fp8", x) for x in (a, b)]
        if run is None:
            gemm = getattr(importlib.import_module(module), name)(
                acc_dtype=cutlass.Float32,
                epi_dtype=cutlass.Float32,
                use_2cta_instrs=False,
                mma_tiler_mn=(tile_m, tile_n),
                cluster_shape_mn=(1, 1),
                epilogue_function_configuration=epilogue,
            )
            run = efc_cases.compile_gemm(gemm, *operands, case)
        run(*operands, case)
        for got, want in zip(case.arguments, expected((a @ b.mT).cuda())):
            assert torch.equal(got.double(), want.double()), (m, n)
        print("PASS", m, n, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
