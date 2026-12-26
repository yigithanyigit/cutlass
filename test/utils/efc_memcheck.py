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

"""Launches at the edges of a tile, to find accesses outside of a tensor.

    PYTHONPATH=... python test/utils/efc_memcheck.py TEST_MODULE CASE "((128, 128), False, (1, 1))"

Every tensor ends at unmapped memory, or up to 15 bytes before it, and a fault ends the CUDA
context of the process: tests run this file as a child.  Not found: an access before the start of
a tensor, or in another one.  With ``--sanitizer`` the tensors are PyTorch's, for a run under
``compute-sanitizer --tool memcheck`` with PYTORCH_NO_CUDA_MEMORY_CACHING=1, which does find the
first kind, but does not see TMA.
"""

import ast
import dataclasses
import importlib.util
import sys

import cuda.bindings.driver as cuda
import torch

import efc_cases as cases
import efc_reference as ref
from efc_cases import normal, output
from helpers.efc import Transport


def _checked(result):
    error, *values = result
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(str(error))
    return values[0] if values else None


def guarded(value):
    """A copy of ``value`` that ends where the mapped memory ends, and starts at a multiple of
    the 16 bytes that a load may assume.  The memory lives until the process ends."""
    if not isinstance(value, torch.Tensor):
        return value
    prop, access = cuda.CUmemAllocationProp(), cuda.CUmemAccessDesc()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location = prop.location
    access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    page = 2 << 20
    mapped = -(-value.nbytes // page) * page
    pointer = int(_checked(cuda.cuMemAddressReserve(mapped + page, 0, 0, 0)))
    _checked(cuda.cuMemMap(pointer, mapped, 0, _checked(cuda.cuMemCreate(mapped, prop, 0)), 0))
    _checked(cuda.cuMemSetAccess(pointer, mapped, [access], 1))
    storage = torch._C._construct_storage_from_data_pointer(pointer, torch.device("cuda:0"), mapped)
    first = (mapped - value.nbytes) // 16 * 16 // value.element_size()
    empty = torch.empty(0, dtype=value.dtype, device="cuda")
    return empty.set_(storage, first, value.shape).copy_(value)


def every_load(shape, scale, tile_n, groups):
    """A matrix per transport, a vector per axis and transport, an output per transport."""

    def epilogue(efc_config, D, Aux, alpha, by_tma, by_async, by_sync, row, col):
        x = efc_config.accum() * alpha
        Aux.store(x, via=Transport.SYNC_GMEM_STORE)
        x = x + by_tma.load() + by_async.load(via=Transport.ASYNC_GMEM_LOAD)
        x = x + by_sync.load(via=Transport.SYNC_GMEM_LOAD)
        for vector in (row.remap_modes[0, :, :], col.remap_modes[:, 0, :]):
            x = x + vector.load()
        D.store(x)

    outputs = [output(shape, torch.bfloat16) for _ in range(2)]
    matrices = [normal(shape, 1), normal(shape, 2, torch.bfloat16), normal(shape, 3)]
    return epilogue, [*outputs, scale, *matrices, normal(shape[1], 4), normal(shape[2], 5)]


def pieces(shape, scale, tile_n, groups):
    """The first MMA tile along N repeats a table, and has a statistic of its groups on GPUs
    with ``group_reduce``; the others load a matrix.  All add a vector that repeats."""

    def epilogue(efc_config, D, alpha, table, C, bias):
        x = efc_config.accum() * alpha

        def first():
            low = efc_config.group_reduce(x, tile_n, op=efc_config.MIN) if groups else x
            return table.load(repeat=True) - low

        x = efc_config.piecewise((tile_n,), first, lambda: x + C.load())
        D.store(x + bias.remap_modes[:, 0, :].load(repeat=True))

    table = normal((*shape[:2], tile_n), 1)
    return epilogue, [output(shape, torch.float32), scale, table, normal(shape, 2), normal(100, 3)]


CASES = {
    "every_load": every_load,
    "async_vectors": lambda shape, scale, *_: cases.vectors(
        shape, torch.bfloat16, scale, 1.0, via=Transport.ASYNC_GMEM_LOAD
    ),
    "reductions": lambda shape, scale, *_: cases.reductions(shape, torch.bfloat16, scale, 1.0),
    "quantized": lambda shape, scale, *_: cases.quantized_twice(shape, "nvfp4", scale, 1.0),
    "pieces": pieces,
}


def main(path, name, tile, place=guarded):
    spec = importlib.util.spec_from_file_location("gpu", path)
    gpu, tile = importlib.util.module_from_spec(spec), ast.literal_eval(tile)
    spec.loader.exec_module(gpu)
    fmt = "nvfp4" if name in ("quantized", "pieces") else "fp8"
    kernel, (tile_m, tile_n) = cases.Kernel(gpu, fmt, tile), tile[0]
    long = 3 * tile_n - 32  # three tiles along N, the last one not complete
    for m, n in [*((m, long) for m in (1, tile_m // 2 + 1, tile_m - 1, tile_m + 1)), (tile_m, 32)]:
        a, b = (ref.make_operand(fmt, x, 160, x) for x in (m, n))
        product = ref.matmul(a, b)
        scale = 1 / product[0].square().mean().sqrt().item()
        epilogue, arguments = CASES[name]((1, m, n), scale, tile_n, gpu.WHOLE_ROWS)
        a, b = (dataclasses.replace(x, data=place(x.data), scales=place(x.scales)) for x in (a, b))
        kernel.check(a, b, (epilogue, [place(x) for x in arguments]), product)


if __name__ == "__main__":
    if sys.argv[-1] == "--sanitizer":
        main(*sys.argv[1:-1], place=lambda x: x)
    else:
        main(*sys.argv[1:])
