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

"""An FP8 GEMM that computes the queries, keys and values of attention heads side by side,
with everything up to the attention in its epilogue: the operands' scales, the root mean
square normalization of each head of the queries and keys, and their rotary embedding.

The epilogue uses general blocks only: a statistic over groups of columns, a table that
repeats along N, a split and join of column pairs, and a function per range of columns.

The rotation table is Float16: the same bytes and speed as BF16, with an error of the output
close to that of a Float32 table. Its values lie between -1 and 1, where Float16 has three more
bits than BF16 and enough range.

.. code-block:: bash

    python normalize_rotate_dense_gemm.py --mnk 4656,9216,3072 --head 128
"""

import argparse
import os
import sys

import cuda.bindings.driver as cuda
import torch

import cutlass
from cutlass.cute.runtime import from_dlpack

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
from helpers.efc.dense_gemm.sm100 import DenseGemmEFC


def make_epilogue(head, limit):
    def epilogue(efc_config, D, row_scale, col_scale, weight, rotation, eps):
        x = efc_config.accum() * row_scale.remap_modes[0, :, :].load()
        x = x * col_scale.remap_modes[:, 0, :].load()

        def queries_and_keys():
            # Every head of every row gets a mean square of one, then its learned weight.
            mean = efc_config.group_reduce(x * x, head) / float(head)
            y = x * efc_config.rsqrt(mean + eps)
            y = y * weight.remap_modes[:, 0, :].load(repeat=True)
            # The pairs (2 i, 2 i + 1) turn by an angle per row and position in the head.
            a, b = efc_config.accum_split(2, y)
            cos, sin = efc_config.accum_split(2, rotation.load(repeat=True))
            return efc_config.accum_join(a * cos - b * sin, a * sin + b * cos)

        # The values, from column ``limit`` on, are only scaled.
        D.store(efc_config.piecewise((limit,), queries_and_keys, lambda: x))

    return epilogue


def matrix(tensor):
    """A PyTorch matrix with contiguous rows as the ``(M, N, L)`` tensor EFC takes."""
    tensor = from_dlpack(tensor.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
    return tensor.mark_layout_dynamic()


def vector(tensor):
    return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic()


def quantize(tensor):
    """FP8 codes, and the scale of each row."""
    scale = tensor.abs().amax(1, keepdim=True) / 448
    return (tensor / scale).to(torch.float8_e4m3fn), scale


def reference(product, head, weight, cos, sin, eps, limit):
    heads = product[:, :limit].unflatten(1, (-1, head))
    y = heads * (heads.square().mean(2, keepdim=True) + eps).rsqrt() * weight
    a, b = y[..., 0::2], y[..., 1::2]
    cos, sin = cos[:, None], sin[:, None]
    y = torch.stack((a * cos - b * sin, a * sin + b * cos), 3).flatten(1)
    return torch.cat((y, product[:, limit:]), 1)


def main(m, n, k, head):
    limit, eps, tile = n // 3 * 2, 1e-6, (256, 128)
    if n % (3 * head) != 0 or limit % tile[1] != 0:
        raise ValueError(
            f"N must be a multiple of three heads of {head} columns, and two thirds of N a "
            f"multiple of {tile[1]}."
        )
    torch.manual_seed(0)
    a, row_scale = quantize(torch.randn(m, k, device="cuda"))
    b, col_scale = quantize(torch.randn(n, k, device="cuda") / k**0.5)
    weight = 1 + 0.1 * torch.randn(head, device="cuda")
    position = torch.arange(m, device="cuda")[:, None]
    angle = position / 10000 ** (torch.arange(0, head, 2, device="cuda") / head)
    cos, sin = angle.cos(), angle.sin()
    d = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

    gemm = DenseGemmEFC(
        acc_dtype=cutlass.Float32,
        epi_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=tile,
        cluster_shape_mn=(2, 1),
        epilogue_function_configuration=make_epilogue(head, limit),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
    arguments = [
        matrix(d),
        vector(row_scale.flatten()),
        vector(col_scale.flatten()),
        vector(weight),
        matrix(torch.stack((cos, sin), 2).flatten(1).half()),  # cos and sin in turn
        eps,
    ]
    operands = matrix(a), matrix(b)
    kernel = gemm.compile(*operands, max_active_clusters, stream, *arguments)
    kernel(*operands, stream, *arguments)
    torch.cuda.synchronize()

    product = (a.double() * row_scale) @ (b.double() * col_scale).T
    expected = reference(
        product, head, *(x.double() for x in (weight, cos, sin)), eps, limit
    )
    error = (d.double() - expected).abs().max().item() / expected.abs().max().item()
    print(f"largest error: {error:.2e} of the largest element")
    # The BF16 output rounds to 2^-9 of an element; the bound is twice that.
    if not error <= 2**-8:
        raise RuntimeError("The output does not match PyTorch.")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mnk",
        type=lambda text: tuple(int(x) for x in text.split(",")),
        default=(1024, 1536, 768),
        help="M, N and K of the GEMM; N a multiple of three heads",
    )
    parser.add_argument("--head", type=int, default=128, help="columns of one head")
    args = parser.parse_args()
    main(*args.mnk, args.head)
