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

"""Block-scaled dense GEMM EFC operation for SM103 (Blackwell Ultra).

SM103 has an fp4 ``tcgen05.mma`` with K=96 that takes as long as the K=64 one of SM100.
The 256-element K tile is cut as 96 + 96 + 64, so three instructions replace four and
none reads two stages.  The rest of the kernel is the SM100 one.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.base_dsl.enums import Arch
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import CuTeDSL

from ..sm100 import DenseGemmEFCBlockScaled

# A descriptor addresses SMEM in chunks of 16 bytes: 32 fp4 elements with 2 scales.
_CHUNK_K = 32
_CHUNK_SCALES = 2
# The first chunk of each of the three instructions of a K tile: K = 0, 96 and 192.
_FIRST_CHUNKS = (0, 3, 6)


class DenseGemmEFCBlockScaledSm103(DenseGemmEFCBlockScaled):
    """``DenseGemmEFCBlockScaled`` with the SM103 instruction for NVFP4 operands."""

    arch = "sm_103"

    @property
    def _is_nvfp4(self):
        return self.a_dtype is cutlass.Float4E2M1FN

    def check_valid_dtypes(self, a_dtype, b_dtype):
        """See ``DenseGemmEFC.check_valid_dtypes``; K=96 needs SM103."""
        super().check_valid_dtypes(a_dtype, b_dtype)
        target = CuTeDSL._get_dsl().get_arch_enum()
        if a_dtype is cutlass.Float4E2M1FN and target is not Arch.sm_103a:
            raise ValueError(f"The SM103 operation for fp4 cannot run on {target}.")

    def make_operand_fragments(self, tiled_mma, sA, sB):
        """See ``DenseGemmEFC.make_operand_fragments``: for NVFP4 views of the buffers,
        cut along K into the chunks that a descriptor can start at."""
        if not self._is_nvfp4:
            return super().make_operand_fragments(tiled_mma, sA, sB)

        def cut(buffer, tile_extent):
            # The CTAs of a pair hold half of the tile's rows of A, and of its columns.
            rows = tile_extent // (2 if self.use_2cta_instrs else 1)
            # A row of a stage is the K tile, one 128-byte swizzle block.
            tile_k = self.mma_tiler[2]
            layout = cute.make_layout(
                ((rows, _CHUNK_K), 1, tile_k // _CHUNK_K, self.num_ab_stage),
                stride=((tile_k, 1), 0, _CHUNK_K, rows * tile_k),
            )
            return cute.make_tensor(buffer.iterator, layout)

        return cut(sA, self.mma_tiler[0]), cut(sB, self.mma_tiler[1])

    def issue_k_tile_gemm(
        self, tiled_mma, tCtAcc, tCrA_blk, tCrB_blk, k_tile, sf_views=None
    ):
        """See ``DenseGemmEFC.issue_k_tile_gemm``."""
        if not self._is_nvfp4:
            return super().issue_k_tile_gemm(
                tiled_mma, tCtAcc, tCrA_blk, tCrB_blk, k_tile, sf_views
            )
        k96_mma = utils.sm100.sm103_make_blockscaled_trivial_tiled_mma(
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_tiler[:2]
        )
        accumulator = tCtAcc[(None, 0, 0)]
        for mma, first in zip((k96_mma, k96_mma, tiled_mma), _FIRST_CHUNKS):
            mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0 if first == 0 else True)
            atom, scale = divmod(
                first * _CHUNK_SCALES, 4
            )  # 4 scales per K atom of a TMEM view
            for field, view in zip((tcgen05.Field.SFA, tcgen05.Field.SFB), sf_views):
                mma.set(field, view[(None, None, atom)].iterator + scale)
            operands = []
            for view in (tCrA_blk, tCrB_blk):
                block = view[(None, 0, first)]
                # The K=96 instruction could go on in a next stage; here it never does.
                after = view[(None, 0, 0)].iterator if mma is k96_mma else None
                descriptor = tcgen05.make_umma_smem_desc(
                    block.iterator, block.layout, "k", next_src=after
                )
                operands.append(
                    cute.make_tensor(descriptor, cute.make_layout(1, stride=0))
                )
            cute.mma_atom_call(mma, accumulator, *operands, accumulator)
        return tiled_mma
