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

"""Block-scaled epilogue outputs (NVFP4, MXFP8): ``Tensor.store(value, scales=...)``.

Every block of adjacent columns of a row gets one scale, from its largest magnitude.
"""

import dataclasses
import math

import cutlass
import cutlass.cute as cute
import cutlass.utils.blockscaled_layout as blockscaled_utils

# Output dtype: (scale dtype, columns per scale, largest value of the output dtype)
BLOCK_SCALED_OUTPUTS = {
    cutlass.Float4E2M1FN: (cutlass.Float8E4M3FN, 16, 6.0),
    cutlass.Float8E4M3FN: (cutlass.Float8E8M0FNU, 32, 448.0),
}
# The scale-factor atom: 128 rows by 4 scales.
SCALE_ATOM_ROWS = 128
SCALE_ATOM_SCALES = 4
_FP32_MAX = 3.40282346638528859812e38


def num_scale_elements(rows: int, columns: int, batch: int, block_size: int) -> int:
    """Element count of the scale buffer of a ``(rows, columns, batch)`` matrix, in
    whole atoms."""
    rows = cute.round_up(rows, SCALE_ATOM_ROWS)
    num_scales = cute.round_up(cute.ceil_div(columns, block_size), SCALE_ATOM_SCALES)
    return batch * rows * num_scales


@dataclasses.dataclass(frozen=True)
class BlockPartition:
    """Where the elements of the blocks of one subtile are, known at trace time."""

    blocks: tuple  # for each block of a thread, the indices of its registers
    lane_bits: tuple  # thread index bits that select a part of a block, in a warp
    warp_bits: tuple  # the same, between warps
    scales_per_store: int  # scales of consecutive blocks that are written as one word
    num_parts: int  # accumulator columns per column of the output


def partition_blocks(
    coordinates_of, num_threads: int, step_n: int, block_size: int, num_parts: int
):
    """Find the registers and threads that share a block.

    A thread's coordinates are thread 0's plus one offset per bit of its index,
    because a CuTe layout is linear in its digits.

    :param coordinates_of: Maps a thread index to the static ``(m, n)`` of each of
        its registers.
    :param step_n: Divides the distance along N between any two subtiles.
    :param num_parts: The output is an ``accum_split`` part: accumulator column ``n``
        gives its column ``n // num_parts``.
    :raises ValueError: If the threads do not hold whole blocks.
    """

    def output_coordinates_of(thread):
        coordinates = coordinates_of(thread)
        return [(m, n // num_parts) for m, n in coordinates if n % num_parts == 0]

    own = output_coordinates_of(0)
    if len(own) * num_parts != len(coordinates_of(0)):
        raise ValueError(
            f"With this MMA tile a thread does not hold whole groups of {num_parts} "
            f"columns, which block scales of accum_split parts need."
        )
    step_n //= num_parts
    blocks = {}
    for register, (m, n) in enumerate(own):
        blocks.setdefault((m, n // block_size), []).append(register)
    offsets = {}
    for bit in (1 << i for i in range((num_threads - 1).bit_length())):
        m, n = output_coordinates_of(bit)[0]
        offsets[bit] = (m - own[0][0], n - own[0][1])
    shared = {
        bit: n for bit, (m, n) in offsets.items() if m == 0 and abs(n) < block_size
    }
    for bit in offsets.keys() - shared.keys():
        step_n = math.gcd(step_n, offsets[bit][1])

    for (_, block), registers in blocks.items():
        columns = [own[register][1] for register in registers]
        for n in shared.values():
            columns += [column + n for column in columns]
        first = block * block_size
        if sorted(columns) != list(range(first, first + block_size)):
            raise ValueError(
                f"The epilogue of this MMA tile and these outputs works on parts of "
                f"blocks: columns {sorted(columns)}, a block has {block_size}.  Use "
                f"another MMA tile, or remove the output with the widest type."
            )
    if step_n % block_size != 0:
        raise ValueError(f"Subtiles {step_n} columns apart cut blocks of {block_size}.")
    keys = sorted(blocks)

    def fits(width):
        """Whether every ``width`` scales form one aligned word, in every thread."""
        runs = [keys[i : i + width] for i in range(0, len(keys), width)]
        return step_n % (width * block_size) == 0 and all(
            run == [(run[0][0], run[0][1] + i) for i in range(width)]
            and run[0][1] % width == 0
            for run in runs
        )

    warp_size = cute.arch.WARP_SIZE
    return BlockPartition(
        tuple(blocks[key] for key in keys),
        tuple(bit for bit in shared if bit < warp_size),
        tuple(bit for bit in shared if bit >= warp_size),
        next(width for width in (SCALE_ATOM_SCALES, 2, 1) if fits(width)),
        num_parts,
    )


@cute.jit
def _fold_across_warps(peaks, partition, scratch, thread, barrier):
    """Fold every block's largest magnitude over the warps that share it.  The lanes
    that share it have equal peaks, so one of them writes."""
    num_blocks = cute.size(peaks)
    lane_mask, warp_mask = sum(partition.lane_bits), sum(partition.warp_bits)
    writer = thread & ~lane_mask
    if thread & lane_mask == 0:
        for i in cutlass.range_constexpr(num_blocks):
            scratch[writer * num_blocks + i] = peaks[i]
    barrier.arrive_and_wait()
    for mask in cutlass.range_constexpr(1, warp_mask + 1):
        if cutlass.const_expr(mask & ~warp_mask == 0):
            for i in cutlass.range_constexpr(num_blocks):
                other = scratch[(writer ^ mask) * num_blocks + i]
                peaks[i] = cute.arch.fmax(peaks[i], other, nan=True)
    barrier.arrive_and_wait()


@cute.jit
def _write_scales(scales, codes, coordinates, partition, thread, shape_mnl):
    """Write the scales of the blocks that start in this thread's registers.  A word
    whose first block is inside the output is written whole: the rest of it can be
    padding of the atom."""
    width = partition.scales_per_store
    word_dtype = {1: cutlass.Uint8, 2: cutlass.Uint16, 4: cutlass.Uint32}[width]
    if thread & (sum(partition.lane_bits) + sum(partition.warp_bits)) == 0:
        for start in cutlass.range_constexpr(0, len(partition.blocks), width):
            m, n, batch = coordinates[partition.num_parts * partition.blocks[start][0]]
            coordinate = (m, n // partition.num_parts, batch)
            if cute.elem_less(coordinate, shape_mnl):
                word = cutlass.Uint32(codes[start])
                for i in cutlass.range_constexpr(1, width):
                    word = word | cutlass.Uint32(codes[start + i]) << 8 * i
                address = scales.iterator + cute.crd2idx(coordinate, scales.layout)
                cute.recast_ptr(address, dtype=word_dtype).store(word_dtype(word))


def store_scales(kernel, context, name, value, scales_name, norm_constant):
    """Write the block scales of ``value``, which the epilogue stores to the parameter
    ``name``, to the parameter ``scales_name``, and return ``value`` divided by them.

    With the steps and the order of C++ EVT's ``BlockScaleFactorRowStore``, so the
    bits agree: ``scale = peak * (norm / largest)`` rounded to the scale dtype, then
    ``value * (norm / scale)``.
    """
    dtype = kernel.efc.jit.tensor_dtype[name]
    scale_dtype, block_size, largest = BLOCK_SCALED_OUTPUTS[dtype]
    partition, thread = kernel.block_partitions[name], kernel.epi_tidx
    rows, columns, batches = kernel.output_shape_mnl
    # This subtile's output stage is free until the codes are stored to it.
    stage = kernel.smem_written[name][(None, None, context.d_buffer)]
    scratch = cute.make_tensor(
        cute.recast_ptr(stage.iterator, dtype=cutlass.Float32),
        cute.make_layout(cute.size_in_bytes(stage.element_type, stage.layout) // 4),
    )
    coordinates = kernel.subtile_coordinates(context)
    shape_mnl = rows, columns // partition.num_parts, batches

    fragment = cute.make_rmem_tensor(value.shape, cutlass.Float32)
    fragment.store(value.to(cutlass.Float32))
    flat = cute.group_modes(fragment, 0, cute.rank(fragment))

    num_blocks = len(partition.blocks)
    peaks = cute.make_rmem_tensor(num_blocks, cutlass.Float32)
    for i, registers in enumerate(partition.blocks):
        peak = flat[registers[0]]
        for register in registers[1:]:
            # The largest magnitude, with a sign that the next step ignores.
            peak = cute.arch.fmax(peak, flat[register], abs=True, nan=True)
        peak = cute.arch.fmax(peak, -peak, nan=True)
        for bit in partition.lane_bits:
            other = cute.arch.shuffle_sync_bfly(peak, offset=bit)
            peak = cute.arch.fmax(peak, other, nan=True)
        peaks[i] = peak
    if partition.warp_bits:
        num_maxima = 32 * len(kernel.operation.epilogue_warp_id) * num_blocks
        if cute.size(scratch) < num_maxima:
            raise ValueError(
                f"An output stage of {cute.size(scratch) * 4} bytes cannot hold "
                f"{num_maxima} block maxima."
            )
        _fold_across_warps(peaks, partition, scratch, thread, context.reduce_barrier)

    norm_constant = cutlass.Float32(norm_constant)
    norm_down = norm_constant * cute.arch.rcp_approx(cutlass.Float32(largest))
    for i in range(num_blocks):
        peaks[i] = peaks[i] * norm_down
    factors = cute.make_rmem_tensor(num_blocks, scale_dtype)
    factors.store(peaks.load().to(scale_dtype))
    view = cute.make_tensor(
        kernel.parameter[scales_name].iterator,
        blockscaled_utils.tile_atom_to_shape_SF(shape_mnl, block_size),
    )
    codes = factors.load().bitcast(cutlass.Uint8)
    _write_scales(view, codes, coordinates, partition, thread, shape_mnl)

    if scale_dtype is cutlass.Float8E8M0FNU:
        # The inverse of 2^e is 2^-e: exact, and not flushed at the ends of the range.
        inverse = (cutlass.Uint8(254) - codes).bitcast(scale_dtype)
    else:
        inverse = factors.load()
    inverse = inverse.to(cutlass.Float32)
    for i, registers in enumerate(partition.blocks):
        factor = inverse[i]
        if scale_dtype is not cutlass.Float8E8M0FNU:
            factor = cute.arch.rcp_approx(factor)
        # A scale of 0 has no inverse.
        factor = cute.arch.fmin(norm_constant * factor, _FP32_MAX, nan=True)
        for register in registers:
            flat[register] = flat[register] * factor
    return fragment.load()
