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

"""Tables that repeat along N: ``Tensor.load(repeat=True)`` reads ``table[m, n % P, l]``,
with ``P`` the table's own extent along N."""

from __future__ import annotations

import cutlass


def mode_along_n(attributes) -> int:
    """The mode of the user's tensor that maps to N of the output."""
    return 1 if attributes.source_mode_map is None else attributes.source_mode_map[1]


def view_shape(output_shape, source, attributes) -> tuple:
    """The shape of the ``(M, N, L)`` view of ``source``: a table that repeats keeps its
    own extent along N."""
    if not attributes.repeat:
        return output_shape
    m, _, batches = output_shape
    return m, source.shape[mode_along_n(attributes)], batches


def check_load(name, attributes, via, default_via):
    """Check a ``load(repeat=True)`` while the epilogue is analyzed.

    :raises ValueError: If the tensor does not vary along N, or another transport
        than the default is asked for.
    """
    if mode_along_n(attributes) is True:
        raise ValueError(f"Tensor {name!r} does not vary along N: it cannot repeat.")
    if via is not default_via:
        raise ValueError(f"load(repeat=True) of {name!r} needs the default transport.")


def find_tables(parameter_attributes) -> list:
    """Every ``load(repeat=True)``: the user's tensor, its mode along N and whether it is
    a matrix.

    :raises ValueError: If one is also written, or also loaded without ``repeat``.
    """
    tables = []
    for name, attributes in parameter_attributes.items():
        if attributes.repeat:
            is_matrix = attributes.kept_tile_axis is None
            source = attributes.mapped_source or name
            tables.append((source, mode_along_n(attributes), is_matrix))
    sources = {source for source, _, _ in tables}
    for name, attributes in parameter_attributes.items():
        source, used = attributes.mapped_source or name, attributes.is_read
        if source in sources and (
            attributes.is_written or used and not attributes.repeat
        ):
            raise ValueError(
                f"Tensor {source!r} is loaded with repeat=True, so every access to it "
                f"must be such a load."
            )
    return tables


def check_table(name, table, mode, columns):
    """Check the extent of one table at a call of the kernel.

    :param columns: The table's extent must be a multiple of this.
    :raises ValueError: If it is not.
    """
    period = table.shape[mode]
    if period < 1 or period % columns != 0:
        raise ValueError(
            f"Table {name!r} repeats every {period} columns, but this tile loads "
            f"{columns} columns at a time: the period must be a multiple of that."
        )


def rebase(table, column):
    """``table`` moved by whole periods, so that ``column`` of the result is the column
    ``column % P`` of ``table`` and the rest of its period follows."""
    period = table.shape[1]
    start = column - column % period
    return cutlass.cute.domain_offset((0, -start, 0), table)
