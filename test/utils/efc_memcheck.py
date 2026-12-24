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

    PYTHONPATH=test/utils:examples/python/CuTeDSL python test/utils/efc_memcheck.py \\
        MODULE CLASS FORMAT KERNEL TILE_M TILE_N CLUSTER_M [--sanitizer]

Every tensor ends at unmapped memory, or up to 15 bytes before it, and a fault ends the CUDA
context of the process: tests run this file as a child.  An access before the start of a tensor
or up to 15 bytes past its end shows only with the sanitizer.  ``--sanitizer`` takes PyTorch's memory instead, for a run under
``compute-sanitizer --tool memcheck`` with PYTORCH_NO_CUDA_MEMORY_CACHING=1, and prints the
addresses of the tensors.  The sanitizer does not see TMA, which cuts its copies at the bounds of
the tensor in hardware.  Neither way sees an access that lands in another tensor.
"""

import dataclasses
import importlib
import inspect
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
    """A copy of ``value`` that ends where the mapped memory ends, so that an access past its
    end faults.  Its start keeps the alignment of 16 bytes that a load may assume.  The
    memory lives until the process ends."""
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
    first = (mapped - value.nbytes) // 16 * 16 // value.element_size()
    return (
        torch.empty(0, dtype=value.dtype, device="cuda")
        .set_(storage, first, value.shape)
        .copy_(value)
    )


def every_load(m, n, scale):
    """A matrix per transport, a vector per axis and transport, an output per transport."""

    def epilogue(efc_config, D, Aux, alpha, by_tma, by_async, by_sync, row, col, r_async, c_async):
        value = efc_config.accum() * alpha
        Aux.store(value, via=Transport.SYNC_GMEM_STORE)
        value = value + by_tma.load() + by_async.load(via=Transport.ASYNC_GMEM_LOAD)
        value = value + by_sync.load(via=Transport.SYNC_GMEM_LOAD)
        value = value + r_async.remap_modes[0, :, :].load(via=Transport.ASYNC_GMEM_LOAD)
        value = value + c_async.remap_modes[:, 0, :].load(via=Transport.ASYNC_GMEM_LOAD)
        D.store(value + row.remap_modes[0, :, :].load() + col.remap_modes[:, 0, :].load())

    d, aux = (efc_cases._output(m, n, torch.bfloat16) for _ in range(2))
    terms = [efc_cases._normal((m, n), seed) for seed in (21, 22, 23)]
    terms[1] = terms[1].bfloat16()
    terms += [efc_cases._normal(x, seed) for x, seed in ((m, 24), (n, 25), (m, 26), (n, 27))]
    alpha = efc_cases._as_fp32(scale)
    others = [*terms[:3], terms[3][:, None], terms[4], terms[5][:, None], terms[6]]

    def reference(x):
        value = x * alpha + sum(t.double() for t in others)
        return value, (x * alpha).abs() + sum(t.double().abs() for t in others)

    def check(p, e):
        ref.check(aux, lambda x: (x * alpha, (x * alpha).abs()), p, e)
        ref.check(d, reference, p, e)

    return efc_cases.Case(epilogue, [d, aux, alpha, *terms], check)


def pieces(m, n, scale, limit, groups):
    """The first MMA tile along N repeats a table, and has a statistic of its groups on GPUs
    with ``group_reduce``; the others load a matrix.  All add a vector that repeats."""

    def epilogue(efc_config, D, alpha, table, C, bias):
        x = efc_config.accum() * alpha

        def first():
            low = efc_config.group_reduce(x, limit, op=efc_config.MIN) if groups else x
            return table.load(repeat=True) - low

        value = efc_config.piecewise((limit,), first, lambda: x + C.load())
        D.store(value + bias.remap_modes[:, 0, :].load(repeat=True))

    d, alpha = efc_cases._output(m, n, torch.float32), efc_cases._as_fp32(scale)
    table, c = efc_cases._normal((m, limit), 26), efc_cases._normal((m, n), 27)
    bias = efc_cases._normal(100, 28)

    def reference(x):
        value = x * alpha
        low = value[:, :limit].amin(1, keepdim=True) if groups else value[:, :limit]
        first = table.double()[:, : min(n, limit)] - low
        size = value.abs().amax() + 8  # above every term of a sum
        value = torch.cat([first, (value + c.double())[:, limit:]], 1)
        return value + efc_cases._repeated(bias.double(), n), size.expand(m, n)

    return efc_cases.Case(
        epilogue, [d, alpha, table, c, bias], lambda p, e: ref.check(d, reference, p, e)
    )


def _of_suite(name, *args):
    return lambda m, n, scale: getattr(efc_cases, name)(m, n, *args, scale, 1.0)


KERNELS = {
    "every_load": every_load,
    "reductions": _of_suite("reductions", torch.bfloat16),
    "block_scaled": _of_suite("quantized_twice", "nvfp4"),
    "pieces": None,  # depends on the tile and the GPU
}


def main(module, name, fmt, kernel, tile_m, tile_n, cluster_m, guard=guarded):
    tile_m, tile_n, cluster_m = int(tile_m), int(tile_n), int(cluster_m)
    make_case = KERNELS[kernel] or (
        lambda m, n, scale: pieces(m, n, scale, tile_n, groups="sm120" not in module)
    )
    run, long = None, 3 * tile_n - 32  # three tiles along N, the last one not complete
    sizes = [(1, long), (tile_m // 2 + 1, long), (tile_m - 1, long), (tile_m + 1, long)]
    for m, n in [*sizes, (tile_m, 32)]:
        operands = [ref.make_operand(fmt, x, 160, seed) for x, seed in ((m, 1), (n, 2))]
        product, bound = ref.matmul(*operands)
        case = make_case(m, n, 1 / product.square().mean().sqrt().item())

        def place(value):
            return guard(value) if isinstance(value, torch.Tensor) else value

        operands = [
            dataclasses.replace(
                x,
                **{
                    f.name: place(getattr(x, f.name))
                    for f in dataclasses.fields(x)
                    if f.name in ("data", "scales")
                },
            )
            for x in operands
        ]
        placed = dataclasses.replace(case, arguments=[place(x) for x in case.arguments])
        names = list(inspect.signature(case.epilogue).parameters)[1:]
        tensors = dict(zip(names, placed.arguments))
        tensors |= {
            f"operand {x}.{part}": getattr(o, part)
            for x, o in zip("AB", operands)
            for part in ("data", "scales")
        }
        for tensor_name, x in tensors.items():
            if isinstance(x, torch.Tensor) and guard is not guarded:
                print("TENSOR", tensor_name, x.data_ptr(), x.nbytes, flush=True)
        print("LAUNCH", m, n, flush=True)
        if run is None:
            gemm = getattr(importlib.import_module(module), name)(
                acc_dtype=cutlass.Float32,
                epi_dtype=cutlass.Float32,
                use_2cta_instrs=tile_m == 256,
                mma_tiler_mn=(tile_m, tile_n),
                cluster_shape_mn=(cluster_m, 1),
                epilogue_function_configuration=case.epilogue,
            )
            run = efc_cases.compile_gemm(gemm, *operands, placed)
        run(*operands, placed)
        for original, used in zip(case.arguments, placed.arguments):
            if original is not used:
                original.copy_(used)
        case.check(product, bound)
    print("PASS", flush=True)


if __name__ == "__main__":
    if sys.argv[-1] == "--sanitizer":
        main(*sys.argv[1:-1], guard=torch.clone)
    else:
        main(*sys.argv[1:])
