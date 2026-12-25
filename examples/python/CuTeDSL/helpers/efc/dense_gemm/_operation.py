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

"""Arch-neutral parts of the dense-GEMM EFC operation.

This module holds the device-side (Kernel-companion) methods that
are shaped by the GEMM pipeline (tiled MMA + read/write tensor
iteration) but do not depend on any specific GPU architecture's
intrinsics — they use only generic CuTe DSL primitives.

Arch-specific subpackages (e.g. ``dense_gemm.sm100``) provide the
concrete operation class with a ``Kernel`` subclass that inherits
from ``_DenseGemmEFCKernelBase`` and adds the arch-specific
methods (TMA descriptor management, sm100 SMEM allocator usage,
tcgen05 epilogue copy/partition helpers, ...).
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute  # noqa: F401 — used inside method bodies.
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

import helpers.efc as common_efc
from helpers.efc import log, trace_in_mlir


def check_strides(name, tensor, tile_modes=(0, 1), transport="TMA", unit=16):
    """Check that TMA, or cp.async with copies of ``unit`` bytes, can address every element
    of ``tensor``.

    TMA moves runs of adjacent elements and takes the other strides in units of
    16 bytes, silently dropping the remainder, so any other layout would be read
    or written at the wrong addresses.  cp.async needs aligned addresses.

    :param tile_modes: The modes of ``tensor`` that the output tile spans, so
        along which TMA can move runs.
    :raises ValueError: If the tensor is not contiguous along exactly one of
        them, or its address or another stride is not a multiple of ``unit`` bytes.
    """
    shape, bits = tuple(tensor.shape), tensor.element_type.width
    contiguous = [mode for mode in tile_modes if tensor.stride[mode] == 1]
    # With stride 1 along both, one has extent 1.  The kernel's layout tells which one is
    # contiguous, and it may be the wrong one.
    if not contiguous or len(contiguous) > 1 and max(shape[m] for m in contiguous) > 1:
        raise ValueError(
            f"{transport} needs tensor '{name}' to be contiguous along one mode of the tile, "
            f"but its shape is {shape} and its strides are {tuple(tensor.stride)}."
        )
    if tensor.data_ptr % unit != 0:
        raise ValueError(
            f"{transport} needs tensor '{name}' to start at a multiple of {unit} bytes."
        )
    for mode, (extent, stride) in enumerate(zip(shape, tensor.stride)):
        # The stride of a mode of extent 1 is never used.
        if mode != contiguous[0] and extent > 1 and stride * bits % (8 * unit) != 0:
            raise ValueError(
                f"{transport} needs strides of a multiple of {unit} bytes, but tensor '{name}' "
                f"of shape {shape} has one of {stride * bits / 8:g} bytes."
            )


def check_scale_buffer(name, scales):
    """Check that a buffer of scale factors has no gaps and an address TMA can use.  The
    kernel ignores its shape.

    :raises ValueError: If it does not.
    """
    size = 1
    modes = [(s, e) for e, s in zip(scales.shape, scales.stride) if e > 1]
    for stride, extent in sorted(modes):
        if stride != size:
            raise ValueError(f"The scale buffer '{name}' must be contiguous.")
        size *= extent
    if scales.data_ptr % 16 != 0:
        raise ValueError(
            f"The scale buffer '{name}' must start at a multiple of 16 bytes."
        )


def check_shapes(parameter_attributes, supplemental, shape_mnl):
    """Check that every tensor of the epilogue has the extents that it is accessed with.

    :param supplemental: The epilogue's arguments by name.
    :param shape_mnl: The shape of the GEMM's output.
    :raises ValueError: If an extent of a tensor differs.
    """
    for name, attributes in parameter_attributes.items():
        source_name = attributes.mapped_source or name
        is_accessed = attributes.is_read or attributes.is_written
        if not is_accessed or attributes.scales_of is not None:
            continue
        shape = tuple(supplemental[source_name].shape)
        if attributes.degenerate_to_scalar:
            if math.prod(shape) != 1:
                raise ValueError(f"{source_name!r} of shape {shape} needs one element.")
            continue
        rows, columns, batches = shape_mnl
        extents = (rows, columns // (attributes.accum_split_parts or 1), batches)
        modes = attributes.source_mode_map or (0, 1, 2)
        if len(shape) <= max(mode for mode in modes if mode is not True):
            raise ValueError(f"{source_name!r} of shape {shape} needs more modes.")
        for output_mode, mode in enumerate(modes):
            if mode is True or (output_mode == 1 and attributes.repeat):
                continue
            if shape[mode] != extents[output_mode]:
                raise ValueError(
                    f"Tensor {source_name!r} of shape {shape} needs the extent "
                    f"{extents[output_mode]} in mode {mode}, for an output "
                    f"{shape_mnl}."
                )


def check_block_scales(name, scales, output_name, output, shape_mnl):
    """Check that the epilogue can write the block scales of ``output`` to ``scales``.

    :param shape_mnl: The shape of the output.
    :raises ValueError: If the output's type or N cannot have block scales, or
        the buffer has another type or size.
    """
    if output.element_type not in common_efc.BLOCK_SCALED_OUTPUTS:
        raise ValueError(
            f"{output_name} has block scales, so it must be fp4 (NVFP4) or fp8 e4m3 "
            f"(MXFP8); got {output.element_type}."
        )
    dtype, block_size, _ = common_efc.BLOCK_SCALED_OUTPUTS[output.element_type]
    rows, columns, batch = shape_mnl
    if output.stride[1] != 1 or columns % block_size != 0:
        raise ValueError(
            f"{output_name} has one scale per {block_size} columns: its rows must be "
            f"contiguous and N a multiple of {block_size}; got N = {columns}."
        )
    expected = common_efc.num_scale_elements(rows, columns, batch, block_size)
    actual = math.prod(scales.shape)
    if scales.element_type is not dtype or actual != expected:
        raise ValueError(
            f"{name} must hold {expected} scales of type {dtype} for the output "
            f"{shape_mnl}; got {actual} of {scales.element_type}."
        )
    check_scale_buffer(name, scales)


class CompiledGemm:
    """A compiled EFC kernel that checks its arguments on every call, since one
    kernel serves many sizes.  Everything else is the compiled kernel's own."""

    def __init__(self, kernel, check_arguments):
        self._kernel = kernel
        self._check_arguments = check_arguments

    def __call__(self, *args):
        self._check_arguments(*args)
        return self._kernel(*args)

    def __getattr__(self, name):
        return getattr(self._kernel, name)


class _DenseGemmEFCKernelBase(common_efc.EFC.Kernel):
    """Arch-neutral methods shared across all dense-GEMM EFC kernel
    companions.

    Pulls together the GEMM-pipeline-shaped methods that use only
    generic CuTe DSL primitives (``cute.local_tile``, ``cute.copy``,
    etc.).  Concrete arch-specific subclasses (e.g. the sm100 kernel
    in ``dense_gemm.sm100._operation``) inherit from this and add
    arch-specific methods.
    """

    def partition_output_tile(self, tiled):
        """This CTA's part of an ``(bM, bN, ...)`` MMA tile of an output-shaped
        tensor, as ``((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)``."""
        return transform_partitioned_tensor_layout(
            self.operation.thr_mma.partition_C(tiled)
        )

    def partition_global_tensor(self, tensor_name, source):
        """Tile one supplemental tensor by the MMA tiler, per CTA tile.

        Returns the ``((ATOM_M, MMA_M), (ATOM_N, MMA_N), loopM, loopN,
        loopL)`` form the epilogue partition helpers consume: the tiled
        MMA's partition with each atom mode folded with its MMA count.
        ``MMA_M`` and ``MMA_N`` both have extent 1, since the tiled MMA is
        a single tcgen05 atom spanning the whole CTA tile
        (``make_trivial_tiled_mma``), one atom along M and one along N.

        A tensor written from ``accum_split`` parts spans ``1 / num_parts``
        of the output's N.  It is re-viewed at full width
        (``extend_split_n``) so the accumulator's CTA tiler and
        ``partition_C`` apply to it unchanged -- ``partition_C`` halves M
        under a 2-CTA MMA and adds that CTA's M offset, which nothing else
        should re-derive -- and the stride-0 sub-mode is sliced away right
        after.  The tile's N mode is then the flat pair
        ``(num_parts, bN // num_parts)``: slicing it at 0 leaves the narrow
        columns, and ``group_modes`` restores the profile the slice
        flattened.  The result is at narrow width,
        ``((bM, bN // num_parts), 1, 1, loopM, loopN, loopL)``, and tiles
        with ``JIT.epi_tile_of`` from there on, like the SMEM stage it is
        stored from.

        :param tensor_name: Name of the epilogue parameter.
        :param source: The tensor's global ``(M, N, L)`` view.
        :return: The tiled tensor.
        """
        tiler = cutlass.cute.slice_(self.operation.mma_tiler, (None, None, 0))
        num_parts = self.efc.parameter_attributes[tensor_name].accum_split_parts
        if num_parts is not None:
            # Full-width interleaved view, so the accumulator's own tiler
            # and MMA partition apply to the narrowed tensor unchanged.
            source = common_efc.extend_split_n(source, num_parts)
        # (bM, bN, loopM, loopN, loopL)
        g_mnl = cutlass.cute.local_tile(source, tiler, (None, None, None))
        log(f"Kernel.partition_global_tensor: g_mnl[{tensor_name}] = {g_mnl!s}")
        # ((ATOM_M, MMA_M), (ATOM_N, MMA_N), loopM, loopN, loopL)
        tiled = self.partition_output_tile(g_mnl)
        if num_parts is not None:
            # ((bM, 1), ((num_parts, bN // num_parts), 1), loopM, loopN, loopL):
            # slice the stride-0 leaf at 0, which flattens the two tile
            # modes into (bM, 1, bN // num_parts, 1), then regroup them.
            # ((bM, 1), (bN // num_parts, 1), loopM, loopN, loopL)
            sliced = tiled[((None, None), ((0, None), None), None, None, None)]
            tiled = cutlass.cute.group_modes(
                cutlass.cute.group_modes(sliced, 0, 2), 1, 3
            )
        return tiled

    @trace_in_mlir
    def partition_global_tensors_for_tiled_mma(self):
        """Partition the global supplemental tensors for TiledMMA_C/D.

        Every epilogue-side ``partition_C`` result is MMA-folded here, to
        ``((ATOM_M, MMA_M), (ATOM_N, MMA_N), loopM, loopN, loopL)``, so the
        subtile divisions downstream span every accumulator when the tiler
        exceeds the instruction (Bkeep-Breuse: MMA_M == 2).  Consumers take
        the folded shape as is; re-slicing the MMA modes fails at trace time.
        """
        self.tCgC_read = {}
        self.tCgD_written = {}

        def f(tensor_name, attributes):
            # TMA tensors read through the ``_tma_tensor_*`` parameter
            # (the GMEM tensor wrapped with descriptor metadata); all
            # other modes (sync/async direct GMEM) read through the raw
            # ``_gmem_tensor_*`` parameter.  Both forms are
            # partitionable the same way by ``thr_mma.partition_C``.
            is_tma = attributes.transport is common_efc.Transport.TMA
            if attributes.is_read:
                read_source_arg = (
                    f"{tensor_name}_tma_tensor_read"
                    if is_tma
                    else f"{tensor_name}_gmem_tensor_read"
                )
                # ((ATOM_M, MMA_M), (ATOM_N, MMA_N), loopM, loopN, loopL)
                self.tCgC_read[tensor_name] = self.partition_global_tensor(
                    tensor_name, self.parameter[read_source_arg]
                )
                log(
                    f"Kernel.partition_global_tensors_for_tiled_mma: self.tCgC_read[{tensor_name}] = {self.tCgC_read[tensor_name]!s}"
                )

            if attributes.is_written:
                written_source_arg = (
                    f"{tensor_name}_tma_tensor_written"
                    if is_tma
                    else f"{tensor_name}_gmem_tensor_written"
                )
                # ((ATOM_M, MMA_M), (ATOM_N, MMA_N), loopM, loopN, loopL)
                self.tCgD_written[tensor_name] = self.partition_global_tensor(
                    tensor_name, self.parameter[written_source_arg]
                )
                log(
                    f"Kernel.partition_global_tensors_for_tiled_mma: self.tCgD_written[{tensor_name}] = {self.tCgD_written[tensor_name]!s}"
                )

        self.foreach_tensor(f)

    @trace_in_mlir
    def partition_output_coordinates(self, output_shape_mnl):
        """Partition an identity tensor of the output shape for TiledMMA_C,
        congruent to the supplemental tensors, so direct GMEM accesses can be
        predicated against the output bounds on partial tiles."""
        self.output_shape_mnl = output_shape_mnl
        idC = cutlass.cute.make_identity_tensor(output_shape_mnl)
        # (bM, bN, loopM, loopN, loopL)
        cC_mnl = cutlass.cute.local_tile(
            idC,
            cutlass.cute.slice_(self.operation.mma_tiler, (None, None, 0)),
            (None, None, None),
        )
        # ((ATOM_M, MMA_M), (ATOM_N, MMA_N), loopM, loopN, loopL), MMA-folded
        # like the supplemental tensors (see partition_global_tensors_for_tiled_mma).
        self.tCcC = self.partition_output_tile(cC_mnl)

    def partition_tile_buffer(self, smem_buffer, axis, thr_copy_t2r, epi_tile):
        """Partition a per-CTA SMEM buffer that holds one element per
        coordinate of ``axis`` of the output tile like the accumulator.

        The buffer is viewed as the whole tile, with stride 0 along the other
        axis, so every fragment position that shares a coordinate of ``axis``
        aliases one element.

        :param smem_buffer: The buffer, ``mma_tiler[axis]`` elements.
        :param axis: The output mode it varies along, 0 for M or 1 for N.
        :return: The ``(T2R, T2R_M, T2R_N, (EPI_M, EPI_N))`` partition.
        """
        tile_mn = self.operation.mma_tiler[:2]
        view = cutlass.cute.make_tensor(
            smem_buffer.iterator,
            cutlass.cute.make_layout(tile_mn, stride=(1, 0) if axis == 0 else (0, 1)),
        )
        tiled = self.partition_output_tile(view)
        partition = thr_copy_t2r.partition_D(cutlass.cute.flat_divide(tiled, epi_tile))
        return cutlass.cute.group_modes(partition, 3, cutlass.cute.rank(partition))

    def tile_vector(self, view, axis, mma_tile_coord_mnl):
        """The current output tile's part of a vector along ``axis``.

        :param view: The vector's zero-stride ``(M, N, L)`` view.
        :return: The ``mma_tiler[axis]`` elements of this tile, and how many of
            them lie inside the output (more than the tile holds when it is full).
        """
        tile = cutlass.cute.local_tile(
            view, self.operation.mma_tiler[:2], mma_tile_coord_mnl
        )
        extent = self.operation.mma_tiler[axis]
        valid = self.output_shape_mnl[axis] - mma_tile_coord_mnl[axis] * extent
        return tile[(None, 0) if axis == 0 else (0, None)], valid

    # The following functions are executed by the specialized warps for
    # epilogue computation.

    @trace_in_mlir
    def slice_written_tensors_per_mma_tile_index(self, mma_tile_coord_mnl):
        """Slice the supplemental written tensors per MMA tile index."""
        self.bSG_gD = {}  # ((ATOM_V, REST_V), (EPI_M, EPI_N))

        def f(tensor_name, attributes):
            if attributes.is_direct:
                # No staged-store machinery to slice for direct tensors.
                return
            # ((ATOM_V, REST_V), EPI_M, EPI_N)
            bSG_gD = self.bSG_gD_partitioned[tensor_name][
                (
                    None,
                    None,
                    None,
                    *mma_tile_coord_mnl,
                )
            ]
            log(
                f"Kernel.slice_written_tensors_per_mma_tile_index: bSG_gD[{tensor_name}] = {bSG_gD!s}"
            )
            # Group the 2 last modes so the subtile_idx loop can iterate
            # through it using 1-D indexing.
            # ((ATOM_V, REST_V), (EPI_M, EPI_N))
            self.bSG_gD[tensor_name] = cutlass.cute.group_modes(
                bSG_gD, 1, cutlass.cute.rank(bSG_gD)
            )
            log(
                f"Kernel.slice_written_tensors_per_mma_tile_index: self.bSG_gD[{tensor_name}] = {self.bSG_gD[tensor_name]!s}"
            )

        self.foreach_written_tensor(f)

    @trace_in_mlir
    def load_tensors_from_smem_to_register(self, index):
        """Load supplemental tensors from shared memory to register."""

        def f(tensor_name, attributes):
            if attributes.is_direct:
                # Direct-read tensors are not staged in SMEM, so there
                # is no SMEM-to-register copy to perform here.
                return
            cutlass.cute.copy(
                self.tiled_copy_s2r[tensor_name],
                self.tSR_sC[tensor_name][
                    (
                        None,
                        None,
                        None,
                        index,
                    )
                ],
                self.tSR_rC[tensor_name],
            )
            log(
                f"Kernel.load_tensors_from_smem_to_register cutlass.cute.copy: self.tiled_copy_s2r[{tensor_name}] = {self.tiled_copy_s2r[tensor_name]!s}"
            )
            log(
                f"Kernel.load_tensors_from_smem_to_register cutlass.cute.copy: self.tSR_sC[{tensor_name}] = {self.tSR_sC[tensor_name]!s}"
            )
            log(
                f"Kernel.load_tensors_from_smem_to_register cutlass.cute.copy: self.tSR_rC[{tensor_name}] = {self.tSR_rC[tensor_name]!s}"
            )

        self.foreach_read_tensor(f)

    @trace_in_mlir
    def epilogue_computation(self, epilogue_context):
        """Execute the EFC epilogue."""

        epilogue_context.load = {}
        epilogue_context.store = {}
        # Destination cute.Tensor objects for reduce targets, keyed
        # by the remapped tensor name (e.g.
        # ``amax__remapped__True__True__True``).  Populated below
        # for every degenerate-scalar destination with a non-``None``
        # ``reduce_op``; consumed by ``Tensor.reduce`` in the
        # ``ThreadOperation`` phase to emit the cross-CTA atomic.
        epilogue_context.reduce = {}
        # Per-reduce-destination SMEM scratch (one slot per epi
        # warp, in the epi dtype), allocated up-front by the
        # kernel-side ``allocate_smem`` step.  Used by
        # ``Tensor.reduce`` for the cross-warp fold step before
        # one warp emits the global atomic.
        epilogue_context.reduce_smem = {}
        # This thread's view, per subtile, of the SMEM buffer that a
        # kept-axis reduction folds in; ``reduce_smem_flush`` moves the
        # result to GMEM.
        epilogue_context.reduce_smem_frag = {}
        # Per-target SMEM-staging selector (computed before the subtile
        # loop in ``copy_and_partition``); the dispatch reads it to choose
        # the SMEM fold vs the direct scatter.
        epilogue_context.reduce_use_smem = {}

        def reduce_destination_setup(tensor_name, attributes):
            """Expose each reduce destination so ``Tensor.reduce`` can
            emit its atomic in the ``ThreadOperation`` phase.

            Scalar (all-``:``) destinations expose the single-element
            buffer (atomic into ``tensor.iterator``) plus the SMEM
            scratch for the warpgroup fold.  Non-scalar (kept-axis)
            destinations expose *both* per-subtile fragments the dispatch
            selector chooses between: the GMEM fragment (direct scatter,
            ``_emit_axis_reduce``) and the SMEM mirror fragment
            (SMEM-staged fold, ``_emit_axis_reduce_smem_fold``).  Skips
            non-reduce tensors.
            """
            if attributes.reduce_op is None:
                return
            if attributes.degenerate_to_scalar:
                epilogue_context.reduce[tensor_name] = self.parameter[tensor_name]
                epilogue_context.reduce_smem[tensor_name] = self.smem_tile[tensor_name]
                log(
                    f"Kernel.epilogue_computation reduce_destination_setup scalar: "
                    f"{tensor_name} = {self.parameter[tensor_name]!s}"
                )
            else:
                # Both non-scalar emit paths need their per-subtile
                # fragment; the dispatch selector picks one.  Direct GMEM
                # scatter (``_emit_axis_reduce``) uses the GMEM fragment;
                # the SMEM-staged fold (``_emit_axis_reduce_smem``) uses
                # the SMEM mirror fragment plus the flush handles.
                #
                # GMEM fragment: slice this CTA's (RestM,RestN,RestL) tile
                # then group EPI_M/EPI_N for ``subtile_idx``.
                part = self.tTR_gReduce_partitioned[tensor_name]
                part = part[
                    (None, None, None, None, None, *epilogue_context.mma_tile_coord_mnl)
                ]
                part = cutlass.cute.group_modes(part, 3, cutlass.cute.rank(part))
                epilogue_context.reduce[tensor_name] = part[
                    (None, None, None, epilogue_context.subtile_idx)
                ]
                # SMEM mirror fragment + flush handles.
                epilogue_context.reduce_smem_frag[tensor_name] = (
                    self.tTR_sReduce_partitioned[tensor_name][
                        (None, None, None, epilogue_context.subtile_idx)
                    ]
                )
                epilogue_context.reduce_use_smem[tensor_name] = self.reduce_use_smem[
                    tensor_name
                ]
                log(
                    f"Kernel.epilogue_computation reduce_destination_setup "
                    f"non-scalar SMEM: {tensor_name} = "
                    f"{epilogue_context.reduce_smem_frag[tensor_name]!s}, "
                    f"use_smem={epilogue_context.reduce_use_smem[tensor_name]}"
                )

        self.efc.foreach_remapped_tensor(reduce_destination_setup)
        # Scalar reductions already emitted for this subtile, by destination.
        epilogue_context.reduced = set()
        if epilogue_context.reduce:
            epilogue_context.in_bounds = self.direct_subtile_predicate(
                epilogue_context.mma_tile_coord_mnl, epilogue_context.subtile_idx, 1
            )

        def broadcast_degenerate_tensor_load(tensor_name, attributes):
            """Create the SSA Tensor for the degenerate tensor broadcast
            read.  A degenerate-scalar tensor used as a reduce
            destination (``reduce_op is not None``) is write-only and
            must not be materialized as a read fragment here -- its
            data flow is the dual: a cross-CTA atomic emitted by
            ``Tensor.reduce`` in the user epilogue, not a broadcast
            ``full_like``.
            """
            if attributes.degenerate_to_scalar and attributes.reduce_op is None:
                log(
                    f"Kernel.epilogue_computation broadcast_degenerate_tensor_load: broadcast scalar from {tensor_name} = {self.parameter[tensor_name]!s}"
                )
                # If the broadcast tensor degenerates to a scalar, just
                # dereference the scalar at index 0 and broadcast it to a
                # TensorSSA similar to the accumulator.
                epilogue_context.load[tensor_name] = cutlass.cute.full_like(
                    epilogue_context.acc_vec,
                    self.parameter[tensor_name][0],
                    self.efc.operation.epi_dtype,
                )

        self.efc.foreach_remapped_tensor(broadcast_degenerate_tensor_load)

        def load_setup(tensor_name, attributes):
            # ``retile_t2r_fragment`` (set in
            # ``copy_and_partition_supplemental_rmem_tensors``) brings a
            # T2R-partitioned register fragment into the per-subtile
            # register layout the store path expects -- R2S when there is
            # a TMA D, T2R (identity) otherwise.
            if attributes.is_direct:
                # The per-subtile direct load already fired in
                # ``load_direct_read_tensors_per_subtile``;
                # ``tTR_rC_direct[name]`` holds the loaded data in the
                # T2R layout.
                epilogue_context.load[tensor_name] = self.retile_t2r_fragment(
                    self.tTR_rC_direct[tensor_name]
                ).load()
                return
            # TMA-loaded read.  The S2R copy filled ``tSR_rC``, an S2R-shaped
            # view of the T2R register ``tTR_rC``; the body reads that
            # register through the same conversion as the accumulator.
            epilogue_context.load[tensor_name] = self.retile_t2r_fragment(
                self.tTR_rC[tensor_name]
            ).load()
            log(
                f"Kernel.epilogue_computation load_setup: {self.retile_t2r_fragment = !s}"
            )
            log(
                f"Kernel.epilogue_computation load_setup: self.tSR_rC[{tensor_name}] = {self.tSR_rC[tensor_name]!s}"
            )
            log(
                f"Kernel.epilogue_computation load_setup: self.retile_t2r_fragment(self.tTR_rC[{tensor_name}]) = {self.retile_t2r_fragment(self.tTR_rC[tensor_name])!s}"
            )
            log(
                f"Kernel.epilogue_computation load_setup: epilogue_context.load[{tensor_name}] = {epilogue_context.load[tensor_name]!s}"
            )

        self.foreach_read_tensor(load_setup)

        def store_setup(tensor_name, attributes):
            if attributes.is_direct:
                # Symmetric to ``load_setup``: expose a subtile-layout
                # view of the T2R-shape ``tTR_rD_direct[name]`` so the
                # body's ``tRS_rD.store(value)`` finds matching shapes.
                # The later ``cute.copy(direct_store_atom, tTR_rD_direct, gmem)``
                # in ``store_direct_written_tensors_per_subtile`` reads
                # back through the T2R-shape name and writes the same
                # underlying registers straight to global memory.
                epilogue_context.store[tensor_name] = self.retile_t2r_fragment(
                    self.tTR_rD_direct[tensor_name]
                )
                return
            # The body sees the registers in the order it has the accumulator in.
            epilogue_context.store[tensor_name] = (
                self.retile_t2r_fragment(self.tTR_rD[tensor_name])
                if attributes.accum_split_parts is None
                else self.tRS_rD[tensor_name]
            )
            log(
                f"Kernel.epilogue_computation store_setup: epilogue_context.store[{tensor_name}] = {epilogue_context.store[tensor_name]!s}"
            )

        self.foreach_written_tensor(store_setup)

        self.efc.specialized_epilogue(
            common_efc.EFC.Phase.ThreadOperation, epilogue_context
        )()

    @trace_in_mlir
    def load_tile_vectors(self, barrier, mma_tile_coord_mnl):
        """Copy this output tile's part of every ``TILE_GMEM_LOAD`` vector to
        SMEM, while the MMA still computes the tile.

        The last barrier of the subtile loop already joined every reader of
        the previous tile's values.
        """
        copies = []
        for tensor_name in self.tTR_sC_tile:
            attributes = self.efc.parameter_attributes[tensor_name]
            view = self.parameter[f"{tensor_name}_gmem_tensor_read"]
            extent = self.operation.tile_buffer_extent(attributes)
            if attributes.repeat:
                _, tile_n, batch = mma_tile_coord_mnl
                vector, valid = view[(0, None, batch)], view.shape[1]
                first = tile_n * extent
            else:
                first = None
                vector, valid = self.tile_vector(
                    view, attributes.kept_tile_axis, mma_tile_coord_mnl
                )
            copies.append((self.smem_tile[tensor_name], vector, valid, extent, first))
        if copies:
            epi_warp_id = self.operation.epilogue_warp_id
            common_efc._tensor._emit_tile_vector_copies(
                copies, len(epi_warp_id), epi_warp_id[0]
            )
            barrier.arrive_and_wait()

    @trace_in_mlir
    def reduce_smem_init(self, barrier):
        """Before the subtile loop: zero each SMEM-staged kept-axis reduce
        target's per-CTA fold buffer to the op identity.

        Paired with ``reduce_smem_flush`` after the loop, this lets the
        per-subtile folds (emitted from ``Tensor.reduce``) accumulate in
        one buffer and flush once -- cutting both the global-atomic count
        and the warpgroup barriers by ``subtile_cnt`` versus folding and
        flushing per subtile.  Only targets the selector marked
        ``reduce_use_smem`` (column-style); row-style folds use the direct
        per-subtile scatter and need no buffer.
        """
        epi_warp_id = self.operation.epilogue_warp_id

        def f(tensor_name, attributes):
            if attributes.reduce_op is None or attributes.degenerate_to_scalar:
                return
            if not self.reduce_use_smem[tensor_name]:
                return
            common_efc._tensor._emit_axis_reduce_smem_init(
                attributes.reduce_op,
                # The fold buffer and its identity live in the
                # destination's dtype (see ``Tensor.reduce``).
                self.parameter[tensor_name].element_type,
                self.smem_tile[tensor_name],
                self.operation.tile_buffer_extent(attributes),
                barrier,
                len(epi_warp_id),
                epi_warp_id[0],
            )

        self.efc.foreach_remapped_tensor(f)

    @trace_in_mlir
    def reduce_smem_flush(self, barrier, mma_tile_coord_mnl):
        """After the subtile loop: flush each SMEM-staged reduce target's
        accumulated fold buffer to global memory -- one global atomic per
        kept coordinate, combined onto the destination -- fenced before
        (all folds done) and after (a persistent CTA can re-init for its
        next tile).

        ``mma_tile_coord_mnl`` selects this CTA's current output tile, and so
        the slice of the destination vector it flushes to.
        """
        epi_warp_id = self.operation.epilogue_warp_id

        def f(tensor_name, attributes):
            if attributes.reduce_op is None or attributes.degenerate_to_scalar:
                return
            if not self.reduce_use_smem[tensor_name]:
                return
            vector, valid = self.tile_vector(
                self.parameter[tensor_name],
                attributes.kept_tile_axis,
                mma_tile_coord_mnl,
            )
            common_efc._tensor._emit_axis_reduce_smem_flush(
                attributes.reduce_op,
                # Destination dtype, matching the fold buffer and the
                # global atomic (see ``Tensor.reduce``).
                self.parameter[tensor_name].element_type,
                self.smem_tile[tensor_name],
                vector,
                valid,
                self.operation.tile_buffer_extent(attributes),
                barrier,
                len(epi_warp_id),
                epi_warp_id[0],
            )

        self.efc.foreach_remapped_tensor(f)

    @trace_in_mlir
    def store_written_tensors_to_smem(self, d_buffer):
        """Store the EFC written tensors to shared memory."""

        def f(tensor_name, attributes):
            if attributes.is_direct:
                # Direct-write tensors do not stage through SMEM; the
                # consumer warp drains them in
                # ``store_direct_written_tensors_per_subtile`` instead.
                return
            cutlass.cute.copy(
                self.tiled_copy_r2s[tensor_name],
                self.tRS_rD[tensor_name],
                self.tRS_sD[tensor_name][(None, None, None, d_buffer)],
            )
            log(
                f"Kernel.store_written_tensors_to_smem cutlass.cute.copy: self.tiled_copy_r2s[{tensor_name}] = {self.tiled_copy_r2s[tensor_name]!s}"
            )
            log(
                f"Kernel.store_written_tensors_to_smem cutlass.cute.copy: self.tRS_rD[{tensor_name}] = {self.tRS_rD[tensor_name]!s}"
            )
            log(
                f"Kernel.store_written_tensors_to_smem cutlass.cute.copy: self.tRS_sD[{tensor_name}] = {self.tRS_sD[tensor_name]!s}"
            )
            log(
                f"Kernel.store_written_tensors_to_smem cutlass.cute.copy: self.tRS_sD[{tensor_name}][(None, None, None, d_buffer)] = {self.tRS_sD[tensor_name][(None, None, None, d_buffer)]!s}"
            )

        self.foreach_written_tensor(f)

    @trace_in_mlir
    def load_direct_read_tensors_per_subtile(
        self, mma_tile_coord_mnl, subtile_idx, piece
    ):
        """Fire one synchronous direct global-memory load per direct-read
        tensor for the current subtile, filling the per-thread register
        fragment that ``epilogue_computation``'s ``load_setup`` will hand
        to the body via ``epilogue_context.load[name]``.

        Called from the kernel main loop on every epilogue warp -- each
        thread reads its own slice; no warp gating, no pipeline.
        """
        # Cache of in-bounds predicates of the subtile, one per copy vector
        # width, shared by the direct tensors of that width.
        preds = {}

        def f(tensor_name, attributes):
            if not {None, piece} & attributes.pieces:
                return
            if not attributes.is_direct or not attributes.is_read:
                return
            if attributes.transport is common_efc.Transport.TILE_GMEM_LOAD:
                common_efc._tensor._load_tile_vector(
                    self.tTR_sC_tile[tensor_name][(None, None, None, subtile_idx)],
                    self.tTR_rC_direct[tensor_name],
                )
                return
            vector_elements = self.direct_load_vector_elements[tensor_name]
            if vector_elements not in preds:
                # Add the access predicate to the cache if not there already.
                preds[vector_elements] = self.direct_subtile_predicate(
                    mma_tile_coord_mnl, subtile_idx, vector_elements
                )
            # tTR_gC_direct_partitioned shape:
            # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL).
            # First slice (RestM, RestN, RestL) by the current MMA tile,
            # then group the (EPI_M, EPI_N) modes for 1-D subtile
            # indexing, then slice for the current subtile.
            tTR_gC = self.tTR_gC_direct_partitioned[tensor_name][
                (None, None, None, None, None, *mma_tile_coord_mnl)
            ]
            tTR_gC = cutlass.cute.group_modes(tTR_gC, 3, cutlass.cute.rank(tTR_gC))
            tTR_gC_subtile = tTR_gC[(None, None, None, subtile_idx)]
            cutlass.cute.copy(
                self.direct_load_atom[tensor_name],
                self.split_vectors(tTR_gC_subtile, vector_elements),
                self.split_vectors(self.tTR_rC_direct[tensor_name], vector_elements),
                pred=preds[vector_elements],
            )

        self.foreach_read_tensor(f)

    @trace_in_mlir
    def store_direct_written_tensors_per_subtile(self, mma_tile_coord_mnl, subtile_idx):
        """Symmetric direct global-memory store for direct-write tensors:
        drain the per-thread register fragment the body just wrote into,
        straight to global memory.

        Called from the kernel main loop on every epilogue warp -- each
        thread writes its own slice, independently of the TMA-store
        warp gate that handles the staged-store path.
        """
        # In-bounds predicates of the subtile, one per copy vector width,
        # shared by the direct tensors of that width.
        preds = {}

        def f(tensor_name, attributes):
            if not attributes.is_direct or not attributes.is_written:
                return
            vector_elements = self.direct_store_vector_elements[tensor_name]
            if vector_elements not in preds:
                preds[vector_elements] = self.direct_subtile_predicate(
                    mma_tile_coord_mnl, subtile_idx, vector_elements
                )
            tTR_gD = self.tTR_gD_direct_partitioned[tensor_name][
                (None, None, None, None, None, *mma_tile_coord_mnl)
            ]
            tTR_gD = cutlass.cute.group_modes(tTR_gD, 3, cutlass.cute.rank(tTR_gD))
            tTR_gD_subtile = tTR_gD[(None, None, None, subtile_idx)]
            cutlass.cute.copy(
                self.direct_store_atom[tensor_name],
                self.split_vectors(self.tTR_rD_direct[tensor_name], vector_elements),
                self.split_vectors(tTR_gD_subtile, vector_elements),
                pred=preds[vector_elements],
            )

        self.foreach_written_tensor(f)

    def subtile_coordinates(self, epilogue_context):
        """The output coordinates of the elements of a thread, in the order in which
        the epilogue has its values."""
        coordinates = self.tTR_cC_direct_partitioned[
            (None, None, None, None, None, *epilogue_context.mma_tile_coord_mnl)
        ]
        coordinates = cutlass.cute.group_modes(
            coordinates, 3, cutlass.cute.rank(coordinates)
        )[(None, None, None, epilogue_context.subtile_idx)]
        coordinates = self.retile_t2r_fragment(coordinates)
        return cutlass.cute.group_modes(coordinates, 0, cutlass.cute.rank(coordinates))

    def store_block_scales(
        self, epilogue_context, tensor_name, value, scales_name, norm_constant
    ):
        """Write the block scales of ``value``, which the epilogue stores to
        ``tensor_name``, and return ``value`` divided by them."""
        partition = self.block_partitions[tensor_name]
        rows, columns, batches = self.output_shape_mnl
        # This subtile's output stage is free until the codes are stored to it.
        stage = self.smem_written[tensor_name][(None, None, epilogue_context.d_buffer)]
        scratch = cutlass.cute.make_tensor(
            cutlass.cute.recast_ptr(stage.iterator, dtype=cutlass.Float32),
            cutlass.cute.make_layout(
                cutlass.cute.size_in_bytes(stage.element_type, stage.layout) // 4
            ),
        )
        return common_efc.store_scales(
            value,
            self.parameter[scales_name],
            norm_constant,
            self.efc.jit.tensor_dtype[tensor_name],
            partition,
            self.subtile_coordinates(epilogue_context),
            (rows, columns // partition.num_parts, batches),
            self.epi_tidx,
            32 * len(self.operation.epilogue_warp_id),
            scratch,
            epilogue_context.reduce_barrier,
        )

    @staticmethod
    def split_vectors(fragment, vector_elements):
        """Divide the value mode of a per-thread fragment
        ``(T2R, T2R_M, T2R_N)`` into ``((vector_elements, VECTORS), T2R_M,
        T2R_N)``.

        ``cute.copy`` takes a value mode of the form ``(ATOM_V, ATOM_REST)``
        and one predicate flag per ``ATOM_REST`` entry, so a copy whose atom
        moves ``vector_elements`` elements is predicated per vector once the
        fragment is divided this way."""
        if cutlass.cute.size(fragment, mode=[0]) % vector_elements != 0:
            raise ValueError(
                f"The value mode of {fragment.shape} is not a multiple of the "
                f"{vector_elements}-element copy vector."
            )
        return cutlass.cute.logical_divide(fragment, (vector_elements,))

    def direct_subtile_predicate(
        self, mma_tile_coord_mnl, subtile_idx, vector_elements
    ):
        """Return the in-bounds predicate of the current subtile for the
        direct tensors copied ``vector_elements`` elements at a time: one
        flag per copy vector of the per-thread fragment, true when the
        vector's first coordinate lies inside the output shape.  The first
        coordinate decides for the whole vector because a vector never
        straddles the output boundary: ``epilogue_gmem_copy_and_partition_non_tma``
        bounds the copy width by the tensor alignment, of which the
        contiguous extent is a multiple."""
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N)
        tTR_cC = self.tTR_cC_direct_partitioned[
            (None, None, None, None, None, *mma_tile_coord_mnl)
        ]
        tTR_cC = cutlass.cute.group_modes(tTR_cC, 3, cutlass.cute.rank(tTR_cC))
        # ((vector_elements, VECTORS), T2R_M, T2R_N)
        tTR_cC_subtile = self.split_vectors(
            tTR_cC[(None, None, None, subtile_idx)], vector_elements
        )
        num_vectors = cutlass.cute.size(tTR_cC_subtile.shape[0][1])
        pred = cutlass.cute.make_rmem_tensor(
            (num_vectors, *tTR_cC_subtile.shape[1:]), cutlass.Boolean
        )
        for v_idx in range(num_vectors):
            for m_idx in range(tTR_cC_subtile.shape[1]):
                for n_idx in range(tTR_cC_subtile.shape[2]):
                    pred[(v_idx, m_idx, n_idx)] = cutlass.cute.elem_less(
                        tTR_cC_subtile[((0, v_idx), m_idx, n_idx)],
                        self.output_shape_mnl,
                    )
        return pred

    @trace_in_mlir
    def prepare_tensor_load_for_subtiles(
        self,
        mma_tile_coord_mnl,
    ):
        """Prepare the EFC tensors to be loaded by the subtiles and return the number of subtiles to compute."""
        self.bGS_gC = {}
        # In the case there is no supplemental tensor to load in the
        # epilogue:
        self._subtile_cnt = 0
        self.load_tile_coord_mnl = mma_tile_coord_mnl

        def f(tensor_name, attributes):
            if attributes.is_direct:
                # Direct reads bypass the staged-load pipeline; they
                # are emitted per-subtile by the consumer warp in
                # ``load_direct_read_tensors_per_subtile``.
                # ``self._subtile_cnt`` here counts only TMA-loaded
                # reads, so when every read is direct (or no read
                # tensor is declared) it stays 0 and the epilogue load
                # warp's subtile loop becomes a no-op -- the consumer
                # warp's loop is driven by the accumulator's subtile
                # shape and runs independently.
                return
            self.bGS_gC[tensor_name] = self.bGS_gC_partitioned[tensor_name][
                (
                    None,
                    None,
                    None,
                    *mma_tile_coord_mnl,
                )
            ]
            self.bGS_gC[tensor_name] = cutlass.cute.group_modes(
                self.bGS_gC[tensor_name],
                1,
                cutlass.cute.rank(self.bGS_gC[tensor_name]),
            )
            st_cnt = cutlass.cute.size(self.bGS_gC[tensor_name].shape, mode=[1])
            if self._subtile_cnt == 0:
                # Keep the first loaded tensor as a reference.
                self._subtile_cnt = st_cnt
            if st_cnt != self._subtile_cnt:
                raise NotImplementedError(
                    f"Subtile count mismatch: tensor '{self.efc.read_tensor_names[0]}' has {self._subtile_cnt} subtiles, "
                    f"but tensor '{tensor_name}' has {st_cnt} subtiles. All tensors must have the same subtile count."
                )

        self.foreach_read_tensor(f)

        return self._subtile_cnt
