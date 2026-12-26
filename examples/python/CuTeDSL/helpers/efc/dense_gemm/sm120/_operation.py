#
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

"""Dense GEMM EFC operations for SM120 (RTX PRO Blackwell).

SM120 has no tensor memory: a warp-level ``mma.sync`` accumulates in the
registers of the threads that issue it, so those threads also run the epilogue.
Two warp groups take turns on the output tiles.  While one multiplies, the other
runs the epilogue of the tile before::

    group 0: multiply t0 | epilogue t0 | multiply t2 | epilogue t2
    group 1:     wait    | multiply t1 | epilogue t1 | multiply t3

An order barrier hands over the two turns.  One group at most is in the epilogue,
so the groups share every epilogue buffer in SMEM.

The epilogue itself is the SM100 one.  What it needs from the GEMM comes from
the thread layout of the warp-level MMA: the elements a thread holds in a
subtile, and their accumulators.  The kernel follows
``cute_ext/blackwell/dense_gemm/sm120_dense_block_scaled_gemm_persistent_pingpong.py``.
"""

import math

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, warp
from helpers.static_persistent_tile_scheduler import (
    PersistentTileSchedulerParams,
    StaticPersistentTileScheduler,
)

from ..._block_scales import SCALE_ATOM_ROWS, SCALE_ATOM_SCALES
from ..sm100 import DenseGemmEFC, DenseGemmEFCBlockScaled

_NUM_GROUPS = 2
_WARPS_PER_GROUP = 4
_THREADS_PER_GROUP = 32 * _WARPS_PER_GROUP
# Registers per thread of the loading and of the multiplying warps.
_LOAD_REGISTERS = 40
_MMA_REGISTERS = 232
# M and N of the MMA tile.  Tiles of half the size keep more SMs busy when a GEMM has fewer
# tiles than the GPU has SMs.
_TILERS = ((128, 128), (128, 64))
# The epilogue's unit of work, as C++ EVT chooses it for warp-level MMAs.
_EPI_TILE = (64, 32)


class _Kernel(DenseGemmEFC.Kernel):
    """The epilogue's device side when one CTA computes the whole output tile."""

    def partition_output_tile(self, tiled):
        """See the base class: the tile is not divided between CTAs or MMAs."""
        layout = tiled.layout
        shape, stride = layout.shape, layout.stride
        return cute.make_tensor(
            tiled.iterator,
            cute.make_layout(
                ((shape[0], 1), (shape[1], 1), *shape[2:]),
                stride=((stride[0], 0), (stride[1], 0), *stride[2:]),
            ),
        )


class _PingpongMixin:
    """The SM120 main loop, for operands with and without scale factors.  Tuples of
    operands are ``(A, B)`` or ``(A, B, SFA, SFB)``."""

    Kernel = _Kernel
    # Both warp groups count the load stages of every tile, so every tile has all.
    skips_loads = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tma_warp_id = _NUM_GROUPS * _WARPS_PER_GROUP
        self.epilogue_load_warp_id = self.tma_warp_id + 1
        # The loading warps' threads come in multiples of 128, so that the block
        # fits its register budget.
        self.threads_per_cta = (_NUM_GROUPS + 1) * _THREADS_PER_GROUP
        # The groups' epilogues are not concurrent, but their barriers are: a
        # group zeroes scale factors while the other one computes.
        self.group_sync_bar_ids = (1, 2)

    def _launch_shape(self):
        return dict(
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            # Compile for the average register budget, which the warps then
            # redistribute (setmaxregister).
            max_number_threads=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=1,
        )

    def check_valid_mma_tiler_and_cluster_shape(
        self, a_dtype, b_dtype, *, mma_tiler_mn=None
    ):
        self._check_tiler_and_cluster(mma_tiler_mn or self.mma_tiler_mn)

    def _check_tiler_and_cluster(self, mma_tiler_mn):
        if self.use_2cta_instrs or tuple(self.cluster_shape_mn) != (1, 1):
            raise ValueError("SM120 has no two-CTA MMA and no clusters.")
        if tuple(mma_tiler_mn) not in _TILERS:
            raise ValueError(
                f"The SM120 MMA tiler is one of {_TILERS}; got {mma_tiler_mn}."
            )

    def check_valid_dtypes(self, a_dtype, b_dtype):
        """See the base class; the warp-level MMA has one operand dtype of at most
        16 bits, and this loop an fp32 accumulator."""
        super().check_valid_dtypes(a_dtype, b_dtype)
        if (
            a_dtype is not b_dtype
            or a_dtype.width > 16
            or self.acc_dtype is not cutlass.Float32
        ):
            raise ValueError(
                f"SM120 needs A and B of one dtype of at most 16 bits and an fp32 "
                f"accumulator; got {a_dtype}, {b_dtype}, {self.acc_dtype}."
            )

    @staticmethod
    def _check_operand_majors(a, b):
        """The registers are loaded with 8x8 blocks that are contiguous along K."""
        for name, operand in (("A", a), ("B", b)):
            if operand.stride[1] != 1:
                raise ValueError(f"The operand {name} must be contiguous along K.")

    def _create_tiled_mma(self):
        """The warp-level MMA, tiled over the four warps of a group."""
        self.check_valid_dtypes(self.a_dtype, self.b_dtype)
        self._check_tiler_and_cluster(self.mma_tiler[:2])
        mma_op = self._make_mma_op()
        # Each warp has 16 adjacent columns, a block of NVFP4 scales, for every type.
        perm_m, perm_n, _ = sm120_utils.get_permutation_mnk(self.mma_tiler, 16, False)
        return cute.make_tiled_mma(
            mma_op,
            cute.make_layout((2, 2, 1)),
            permutation_mnk=(perm_m, perm_n, mma_op.shape_mnk[2]),
        )

    def _setup_attributes(self):
        # With scale factors, the K extent of their atom.  Without them half of it:
        # more and shorter stages keep the multiplying warps fed.
        tile_k = 128 if self.has_scale_factors else 64
        self.mma_tiler = (*self.mma_tiler[:2], tile_k)
        self.cta_tile_shape_mnk = self.mma_tiler
        self.epi_tile = tuple(map(cute.make_layout, _EPI_TILE))
        self._tiled_mma = self._create_tiled_mma()
        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes()
        self.compute_stages()
        self.ab_smem_layouts = self._make_ab_smem_layouts(self.num_ab_stage)
        self.efc.jit.smem_layout()

    @property
    def _tiles_per_scale_block(self):
        """The tiles along N that share an indivisible block of B's scale factors, which has
        128 columns.  Each of them loads the whole block."""
        return max(1, SCALE_ATOM_ROWS // self.mma_tiler[1])

    def _load_tiles(self):
        """The ``(MN, K)`` tile that TMA loads of A, B and their scale factors."""
        tile_m, tile_n, tile_k = self.mma_tiler
        scale_n = tile_n * self._tiles_per_scale_block
        return tuple((mn, tile_k) for mn in (tile_m, tile_n, tile_m, scale_n))

    def _make_sfb_layout(self, tile_n, num_stages):
        return blockscaled_utils.sm120_make_smem_layout_sfb(
            self._tiled_mma,
            (self.mma_tiler[0], tile_n, self.mma_tiler[2]),
            self.sf_vec_size,
            num_stages,
        )

    def _make_ab_smem_layouts(self, num_stages):
        """The staged ``(MN, K, STAGE)`` SMEM layout of each operand."""
        tile_m, tile_n, tile_k = self.mma_tiler
        kinds = cute.nvgpu.warpgroup.SmemLayoutAtomKind
        # A swizzle spans a row of the tile.
        row_bytes = tile_k * self.a_dtype.width // 8
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            {64: kinds.K_SW64, 128: kinds.K_SW128}[row_bytes], self.a_dtype
        )
        layouts = tuple(
            cute.tile_to_shape(atom, (tile_mn, tile_k, num_stages), order=(0, 1, 2))
            for tile_mn in (tile_m, tile_n)
        )
        if not self.has_scale_factors:
            return layouts
        return (
            *layouts,
            blockscaled_utils.sm120_make_smem_layout_sfa(
                self._tiled_mma, self.mma_tiler, self.sf_vec_size, num_stages
            ),
            self._make_sfb_layout(self._load_tiles()[3][0], num_stages),
        )

    def _operand_dtypes(self):
        scales = (self.sf_dtype,) * 2 if self.has_scale_factors else ()
        return self.a_dtype, self.b_dtype, *scales

    def _ab_bytes_per_stage(self):
        layouts = self._make_ab_smem_layouts(1)
        return sum(map(cute.size_in_bytes, self._operand_dtypes(), layouts))

    def _fit_acc_stages_to_tmem(self):
        """The accumulator lives in registers."""

    def _create_mainloop_arguments(self, a, b, sfa, sfb):
        """The tiled MMA, then a TMA atom, tensor and staged SMEM layout for each
        operand.  ``sfa`` and ``sfb`` are None without scale factors."""
        tma_atoms, tma_tensors = [], []
        operands = (a, b, sfa, sfb) if self.has_scale_factors else (a, b)
        for i, (operand, layout, tile) in enumerate(
            zip(operands, self.ab_smem_layouts, self._load_tiles())
        ):
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                operand,
                cute.slice_(layout, (None, None, 0)),
                tile,
                internal_type=cutlass.Int16 if i >= 2 else None,
            )
            tma_atoms.append(tma_atom)
            tma_tensors.append(tma_tensor)
        self.num_tma_load_bytes = self._ab_bytes_per_stage()
        return (
            self._tiled_mma,
            tuple(tma_atoms),
            tuple(tma_tensors),
            self.ab_smem_layouts,
        )

    def wait_for_accumulator(self):
        """The MMAs are synchronous."""

    def _partition_tma(self, tma_atoms, tma_tensors, smem):
        """The SMEM and GMEM sides of the TMA load of each operand:
        ``((ATOM_V, REST_V), STAGE)`` and
        ``((ATOM_V, REST_V), loopMN, loopK, loopL)``."""
        views = []
        for i in range(len(tma_atoms)):
            tiles = cute.local_tile(
                tma_tensors[i], self._load_tiles()[i], (None, None, None)
            )
            tSG_s, tSG_g = cpasync.tma_partition(
                tma_atoms[i],
                0,
                cute.make_layout(1),
                cute.group_modes(smem[i], 0, 2),
                cute.group_modes(tiles, 0, 2),
            )
            if i >= 2:
                # The scale layouts have stride 0 along replicated modes.
                tSG_s, tSG_g = cute.filter_zeros(tSG_s), cute.filter_zeros(tSG_g)
            views.append((tSG_s, tSG_g))
        return views

    def _partition_operands(self, tiled_mma, thr_mma, group_tidx, smem):
        """This thread's part of each operand: a ``(tiled copy, SMEM view, register
        view)``, and the registers in the MMA's order."""
        ldmatrix = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.a_dtype
        )
        copies = [
            cute.make_tiled_copy_A(ldmatrix, tiled_mma),
            cute.make_tiled_copy_B(ldmatrix, tiled_mma),
        ]
        registers = [
            tiled_mma.make_fragment_A(
                thr_mma.partition_A(smem[0])[(None, None, None, 0)]
            ),
            tiled_mma.make_fragment_B(
                thr_mma.partition_B(smem[1])[(None, None, None, 0)]
            ),
        ]
        if self.has_scale_factors:
            # The columns of the first tile in a block of B's scale factors.
            sfb_layout = self._make_sfb_layout(self.mma_tiler[1], self.num_ab_stage)
            smem = (*smem[:3], cute.make_tensor(smem[3].iterator, sfb_layout))
            copy_sf = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.sf_dtype)
            perm_m, perm_n, perm_k = map(cute.size, tiled_mma.permutation_mnk)
            copies += [
                cute.make_tiled_copy(
                    copy_sf, sm120_utils.get_layoutSFA_TV(tiled_mma), (perm_m, perm_k)
                ),
                cute.make_tiled_copy(
                    copy_sf, sm120_utils.get_layoutSFB_TV(tiled_mma), (perm_n, perm_k)
                ),
            ]
            registers += [
                sm120_utils.partition_fragment_SFA(
                    smem[2][(None, None, 0)], thr_mma, group_tidx
                ),
                sm120_utils.partition_fragment_SFB(
                    smem[3][(None, None, 0)], thr_mma, group_tidx
                ),
            ]
        operands = []
        for i, tiled_copy in enumerate(copies):
            thr_copy = tiled_copy.get_slice(group_tidx)
            source = thr_copy.partition_S(smem[i])
            destination = thr_copy.retile(registers[i])
            if i >= 2:
                # The scale layouts have stride 0 along replicated modes.
                source = cute.filter_zeros(source)
                destination = cute.filter_zeros(destination)
            operands.append((tiled_copy, source, destination))
        return operands, registers

    def _load_k_block(self, operands, stage, k_block, tile_index_n):
        """Load one K block of each operand from SMEM to registers."""
        for i, (tiled_copy, source, destination) in enumerate(operands):
            if i == 3 and self._tiles_per_scale_block > 1:
                # Four scales of columns 0 to 31 are followed by those of columns 32 to 63.
                position = tile_index_n % self._tiles_per_scale_block
                offset = position * (self.mma_tiler[1] // 32 * SCALE_ATOM_SCALES)
                source = cute.make_tensor(source.iterator + offset, source.layout)
            cute.copy(
                tiled_copy,
                source[(None, None, k_block, stage)],
                destination[(None, None, k_block)],
            )

    def _multiply(self, tiled_mma, accumulators, registers, k_block):
        """Multiply one K block and add it to the accumulators."""
        a, b, *scales = [x[(None, None, k_block)] for x in registers]
        if scales:
            a, b = [a, scales[0]], [b, scales[1]]
        cute.gemm(tiled_mma, accumulators, a, b, accumulators)

    @cute.jit
    def _wait_ab_stage(self, ab_pipeline, state, is_last, size_k, scales, barrier):
        """Wait for a stage of A and B.  In the last K tile, zero the scale slots
        past K, which hold the padding of the caller's buffer."""
        ab_pipeline.consumer_wait(state)
        if cutlass.const_expr(self.has_scale_factors):
            sf_valid_slots = cute.ceil_div(size_k % self.mma_tiler[2], self.sf_vec_size)
            if is_last and sf_valid_slots % 4 != 0:
                if cute.arch.warp_idx() % _WARPS_PER_GROUP == 0:
                    for sSF in scales:
                        self._zero_sf_padding(
                            cute.recast_ptr(sSF.iterator, dtype=cutlass.Uint8),
                            cute.cosize(sSF.layout) // self.num_ab_stage,
                            state.index,
                            sf_valid_slots,
                            cute.arch.lane_idx(),
                        )
                barrier.arrive_and_wait()

    def _partition_accumulator(self, tiled_mma, group_tidx, accumulators):
        """The counterpart of the TMEM load's partition: a tiled copy with the
        MMA's thread layout for one subtile, all accumulators in its order, and
        the register fragment and coordinates of one subtile."""
        store_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(self.d_layout.is_m_major_c(), 2), cutlass.Float16
        )
        store_copy = cute.make_tiled_copy_C_atom(store_atom, tiled_mma)
        # The registers' side of the store: its values are elements of the MMA's
        # fragment, in an order from which ``stmatrix`` can store them.
        tiled_copy = cute.make_tiled_copy(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.acc_dtype),
            store_copy.layout_src_tv_tiled,
            store_copy.tiler_mn,
        )
        tTR_cAcc = tiled_copy.get_slice(group_tidx).partition_D(
            cute.make_identity_tensor(_EPI_TILE)
        )
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, self.acc_dtype)
        return tiled_copy, tiled_copy.retile(accumulators), tTR_rAcc, tTR_cAcc

    def _select_subtile(self, tTR_rAcc_tile, tTR_rAcc, subtile_idx):
        """Copy one subtile's accumulators, a register move with static indices."""
        _, num_m, num_n = tTR_rAcc.shape
        epi_n, epi_m = divmod(subtile_idx, self.mma_tiler[0] // _EPI_TILE[0])
        for n in range(num_n):
            for m in range(num_m):
                source = tTR_rAcc_tile[(None, epi_m * num_m + m, epi_n * num_n + n)]
                destination = tTR_rAcc[(None, m, n)]
                for i in range(cute.size(destination)):
                    destination[i] = source[i]

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atoms: tuple,
        tma_tensors: tuple,
        ab_smem_layouts: tuple,
        epi_tile: cute.Tile,
        tile_sched_params: PersistentTileSchedulerParams,
        supplemental_parameters: tuple,
    ):
        self.efc.kernel.unpack_parameters(supplemental_parameters)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        group = cute.arch.make_warp_uniform(warp_idx // _WARPS_PER_GROUP)
        group_tidx = tidx % _THREADS_PER_GROUP
        # The warps that run the epilogue of this thread's group: device values, set
        # for the framework before it emits any epilogue code.
        first_warp = group * _WARPS_PER_GROUP
        self.epilogue_warp_id = tuple(first_warp + i for i in range(_WARPS_PER_GROUP))

        if warp_idx == self.tma_warp_id:
            for tma_atom in tma_atoms:
                cpasync.prefetch_descriptor(tma_atom)
            self.efc.kernel.prefetch_tma_descriptors()

        #
        # Shared memory: barriers, operands, epilogue buffers
        #
        self.smem = cutlass.memory.SmemAllocator()

        @cute.struct
        class Barriers:
            ab: cute.struct.MemRange[cutlass.Int64, 2 * self.num_ab_stage]
            c: cute.struct.MemRange[cutlass.Int64, 2 * self.num_c_stage]
            order: cute.struct.MemRange[cutlass.Int64, 2 * _NUM_GROUPS]

        barriers = self.smem.allocate(Barriers)
        smem = tuple(
            self.smem.allocate_tensor(
                element_type=dtype,
                layout=getattr(layout, "outer", layout),
                byte_alignment=align_bytes,
                swizzle=getattr(layout, "inner", None),
            )
            for dtype, layout, align_bytes in zip(
                self._operand_dtypes(),
                ab_smem_layouts,
                (self.buffer_align_bytes,) * 2 + (self.sf_align_bytes,) * 2,
            )
        )
        self.efc.kernel.allocate_smem()

        ab_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=barriers.ab.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            # One lane per warp of the group that computes the tile.
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, _WARPS_PER_GROUP
            ),
            tx_count=self.num_tma_load_bytes,
            defer_sync=True,
        )
        c_pipeline = self._make_load_pipeline(barriers.c.data_ptr())
        # Two turns per tile, multiply and epilogue, passed between the groups.
        order_barrier = pipeline.PipelineOrder.create(
            barrier_storage=barriers.order.data_ptr(),
            depth=2,
            length=_NUM_GROUPS,
            group_id=group,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, _THREADS_PER_GROUP
            ),
            defer_sync=True,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        #
        # Tiles of the operands, the output and the supplemental tensors
        #
        tile_m, tile_n, tile_k = self.mma_tiler
        tma_views = self._partition_tma(tma_atoms, tma_tensors, smem)
        size_k = cute.size(tma_tensors[0], mode=[1])
        k_tile_cnt = cute.ceil_div(size_k, tile_k)

        thr_mma = tiled_mma.get_slice(group_tidx)
        self.efc.kernel.partition_global_tensors_for_tiled_mma()
        mA, mB = tma_tensors[:2]
        self.efc.kernel.partition_output_coordinates(
            (mA.shape[0], mB.shape[0], mA.shape[2])
        )

        pipeline.pipeline_init_wait(cluster_shape_mn=(1, 1))

        tile_sched = StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        if warp_idx >= self.tma_warp_id:
            cute.arch.setmaxregister_decrease(_LOAD_REGISTERS)

        #
        # Specialized warp that loads A, B and their scale factors
        #
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            while work_tile.is_valid_tile:
                coord_m, coord_n, coord_l = work_tile.tile_idx
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state)
                    for i in cutlass.range_constexpr(len(tma_atoms)):
                        smem_view, gmem_view = tma_views[i]
                        coord_mn = coord_m if i % 2 == 0 else coord_n
                        if cutlass.const_expr(
                            i == 3 and self._tiles_per_scale_block > 1
                        ):
                            coord_mn = coord_n // self._tiles_per_scale_block
                        cute.copy(
                            tma_atoms[i],
                            gmem_view[(None, coord_mn, k_tile, coord_l)],
                            smem_view[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state
                            ),
                        )
                    ab_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized warp that loads the staged supplemental tensors
        #
        if warp_idx == self.epilogue_load_warp_id:
            self._load_supplemental_tensors(
                tile_sched, work_tile, c_pipeline, tidx, epi_tile
            )

        #
        # The two groups that multiply and run the epilogue
        #
        if warp_idx < self.tma_warp_id:
            cute.arch.setmaxregister_increase(_MMA_REGISTERS)
            group_barrier = pipeline.NamedBarrier(
                self.group_sync_bar_ids[0] + group, _THREADS_PER_GROUP
            )

            operands, registers = self._partition_operands(
                tiled_mma, thr_mma, group_tidx, smem
            )
            num_k_blocks = cute.size(registers[0], mode=[2])

            # (MMA, MMA_M, MMA_N)
            accumulators = cute.make_rmem_tensor(
                thr_mma.partition_C(cute.make_identity_tensor((tile_m, tile_n))).shape,
                self.acc_dtype,
            )
            tiled_copy_t2r, tTR_rAcc_tile, tTR_rAcc, tTR_cAcc = (
                self._partition_accumulator(tiled_mma, group_tidx, accumulators)
            )
            self.efc.kernel.copy_and_partition_supplemental_rmem_tensors(
                tiled_copy_t2r, tTR_rAcc, group_tidx, epi_tile, tTR_cAcc
            )
            subtile_cnt = tile_m * tile_n // math.prod(_EPI_TILE)

            d_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_d_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, _THREADS_PER_GROUP
                ),
            )
            ab_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            c_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_c_stage
            )
            order_state = order_barrier.state

            # Group 1 starts with the second tile.
            if group == 1:
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                ab_state.advance(k_tile_cnt)
                c_state.advance(subtile_cnt)

            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                accumulators.fill(0.0)

                #
                # Multiply.  Each K block is loaded while the block before it is
                # multiplied, also across a stage boundary.
                #
                order_barrier.wait(order_state)
                self._wait_ab_stage(
                    ab_pipeline,
                    ab_state,
                    k_tile_cnt == 1,
                    size_k,
                    smem[2:],
                    group_barrier,
                )
                self._load_k_block(operands, ab_state.index, 0, tile_coord_mnl[1])
                for k_tile in cutlass.range(0, k_tile_cnt - 1, 1, unroll=1):
                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        if k_block == num_k_blocks - 1:
                            # One lane releases the stage for its warp.  A sync alone
                            # does not wait for ``ldmatrix``: the stage could be filled
                            # again while another lane still reads it.
                            cute.arch.fence_acq_rel_cta()
                            cute.arch.sync_warp()
                            ab_pipeline.consumer_release(ab_state)
                            ab_state.advance()
                            self._wait_ab_stage(
                                ab_pipeline,
                                ab_state,
                                k_tile + 2 == k_tile_cnt,
                                size_k,
                                smem[2:],
                                group_barrier,
                            )
                        self._load_k_block(
                            operands,
                            ab_state.index,
                            (k_block + 1) % num_k_blocks,
                            tile_coord_mnl[1],
                        )
                        self._multiply(tiled_mma, accumulators, registers, k_block)
                for k_block in cutlass.range_constexpr(num_k_blocks):
                    if k_block == num_k_blocks - 1:
                        cute.arch.fence_acq_rel_cta()
                        cute.arch.sync_warp()
                        ab_pipeline.consumer_release(ab_state)
                        ab_state.advance()
                    else:
                        self._load_k_block(
                            operands, ab_state.index, k_block + 1, tile_coord_mnl[1]
                        )
                    self._multiply(tiled_mma, accumulators, registers, k_block)
                ab_state.advance(k_tile_cnt)

                # The other group may multiply; wait for its epilogue to end.
                order_state = order_barrier.arrive(order_state)
                order_barrier.wait(order_state)

                #
                # Epilogue
                #
                self.efc.kernel.slice_written_tensors_per_mma_tile_index(tile_coord_mnl)
                self.efc.kernel.load_tile_vectors(group_barrier, tile_coord_mnl)
                self.efc.kernel.reduce_smem_init(group_barrier)
                num_pieces = len(self.efc.pieces.limits) + 1
                for piece in cutlass.range_constexpr(num_pieces):
                    is_this_piece = self._is_piece(piece, tile_coord_mnl)
                    if is_this_piece:
                        for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                            self._select_subtile(tTR_rAcc_tile, tTR_rAcc, subtile_idx)
                            self._epilogue_subtile(
                                warp_idx,
                                subtile_idx,
                                tile_coord_mnl,
                                tTR_rAcc,
                                subtile_idx % self.num_d_stage,
                                c_pipeline,
                                c_state,
                                d_pipeline,
                                group_barrier,
                                piece=piece,
                            )
                            c_state.advance()
                self.efc.kernel.reduce_smem_flush(group_barrier, tile_coord_mnl)
                c_state.advance(subtile_cnt)
                # The other group reuses the buffers, so no store may be pending.
                d_pipeline.producer_tail()
                order_state = order_barrier.arrive(order_state)

                tile_sched.advance_to_next_work()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()


class DenseGemmEFCSm120(_PingpongMixin, DenseGemmEFC):
    """SM120 dense GEMM with EFC epilogue fusion, for BF16, F16 and FP8 operands.

    Same interface as ``DenseGemmEFC``.  There is no two-CTA MMA, the cluster is one
    CTA, the MMA tiler is (128, 128) or (128, 64), the accumulator is fp32, and A and B have one
    dtype and are contiguous along K.
    """

    def _make_mma_op(self):
        if self.a_dtype.width == 16:
            return warp.MmaF16BF16Op(self.a_dtype, self.acc_dtype, (16, 8, 16))
        return warp.MmaFP8Op(self.a_dtype, self.acc_dtype, (16, 8, 32))


class DenseGemmEFCBlockScaledSm120(_PingpongMixin, DenseGemmEFCBlockScaled):
    """SM120 block-scaled (MXFP8, NVFP4) dense GEMM with EFC epilogue fusion.

    Same interface as ``DenseGemmEFCBlockScaled``, with the limits of
    ``DenseGemmEFCSm120``.
    """

    def _make_mma_op(self):
        is_fp4 = self.a_dtype is cutlass.Float4E2M1FN
        mma_op = warp.MmaMXF4NVF4Op if is_fp4 else warp.MmaMXF8Op
        return mma_op(self.a_dtype, self.acc_dtype, self.sf_dtype)
