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

"""Two NVFP4 GEMMs in a row, the first one with an NVFP4 output that its epilogue makes.

The same epilogues run on Blackwell data center GPUs (B200, B300) and on Blackwell RTX
(RTX PRO 6000).  The second GEMM multiplies the first one's output by the identity, so
its BF16 output is the first output decoded, which is compared with PyTorch.

.. code-block:: bash

    python nvfp4_dense_gemm.py --mnk 1024,512,768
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
from helpers.efc import num_scale_elements

FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
BLOCK = 16  # NVFP4: consecutive elements that share one E4M3 scale


def quantize(efc_config, D, scales, alpha, norm):
    D.store(efc_config.accum() * alpha, scales=scales, norm_constant=norm)


def decode(efc_config, D, norm):
    D.store(efc_config.accum() / norm)


def make_gemm(epilogue):
    """The NVFP4 operation of this GPU, with one configuration that all of them take."""
    capability = torch.cuda.get_device_capability()
    if capability[0] == 12:
        from helpers.efc.dense_gemm.sm120 import DenseGemmEFCBlockScaledSm120 as Gemm
    elif capability == (10, 3):
        from helpers.efc.dense_gemm.sm103 import DenseGemmEFCBlockScaledSm103 as Gemm
    else:
        from helpers.efc.dense_gemm.sm100 import DenseGemmEFCBlockScaled as Gemm
    return Gemm(
        acc_dtype=cutlass.Float32,
        epi_dtype=cutlass.Float32,
        use_2cta_instrs=False,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        epilogue_function_configuration=epilogue,
    )


def matrix(tensor):
    """A PyTorch matrix with contiguous rows as the ``(M, N, L)`` tensor EFC takes."""
    tensor = from_dlpack(tensor.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
    return tensor.mark_layout_dynamic()


def flat(tensor):
    return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic()


def pack(codes):
    """Two fp4 codes per byte, with a scale of 1 for every block."""
    rows, columns = codes.shape
    data = codes[:, 0::2] | codes[:, 1::2] << 4
    num_scales = num_scale_elements(rows, columns, 1, BLOCK)
    scales = torch.ones(num_scales, device="cuda").to(torch.float8_e4m3fn)
    return data.view(torch.float4_e2m1fn_x2), scales


def run(epilogue, a, b, *arguments):
    """Compile and launch ``epilogue(A x B')``; ``a`` and ``b`` are (codes, scales)."""
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    operands = (matrix(a[0]), matrix(b[0]), flat(a[1]), flat(b[1]))
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    kernel = make_gemm(epilogue).compile(
        *operands, max_active_clusters, stream, *arguments
    )
    kernel(*operands, stream, *arguments)
    torch.cuda.synchronize()


def main(m, n, k):
    torch.manual_seed(0)
    a_codes, b_codes = (
        torch.randint(0, 16, (rows, k), dtype=torch.uint8, device="cuda")
        for rows in (m, n)
    )
    values = torch.tensor(FP4_VALUES + [-x for x in FP4_VALUES], device="cuda").double()
    product = values[a_codes.long()] @ values[b_codes.long()].T
    alpha, norm = 1 / product.square().mean().sqrt().item(), 16.0

    # First GEMM: NVFP4 in, NVFP4 out.  Its scales are 16 times larger than needed,
    # which keeps small blocks away from the low end of E4M3.
    d_data = torch.empty(m, n // 2, dtype=torch.uint8, device="cuda")
    d_data = d_data.view(torch.float4_e2m1fn_x2)
    d_scales = torch.empty(
        num_scale_elements(m, n, 1, BLOCK), dtype=torch.float8_e4m3fn, device="cuda"
    )
    a, b = pack(a_codes), pack(b_codes)
    run(quantize, a, b, matrix(d_data), flat(d_scales), alpha, norm)

    # Second GEMM: the output above is its A.
    one = FP4_VALUES.index(1.0)
    identity = pack(one * torch.eye(n, dtype=torch.uint8, device="cuda"))
    decoded = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    run(decode, (d_data, d_scales), identity, matrix(decoded), norm)

    # Codes 4 and 6 are the furthest apart, so an element is off by 1 scale at most,
    # and a scale is a sixth of its block's largest magnitude, rounded to E4M3 (1/16).
    expected = product * alpha
    peak = expected.abs().unflatten(1, (-1, BLOCK)).amax(2).repeat_interleave(BLOCK, 1)
    error = ((decoded.double() - expected).abs() / (peak / 6)).max().item()
    print(f"largest error: {error:.3f} of a sixth of the block's largest magnitude")
    if not error <= 1 + 1 / 16 + 1 / 32:
        raise RuntimeError("The decoded output does not match PyTorch.")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mnk",
        type=lambda text: tuple(int(x) for x in text.split(",")),
        default=(1024, 512, 768),
        help="M, N and K of the first GEMM; N and K multiples of 32",
    )
    main(*parser.parse_args().mnk)
