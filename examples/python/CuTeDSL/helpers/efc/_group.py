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

"""Statistics over groups of adjacent columns, ``Configuration.group_reduce``, and an
epilogue in pieces along N, ``Configuration.piecewise``.

A thread holds the columns that one subtile has of a row, and folds a group that is not
larger in its registers.  A larger group takes two passes over its subtiles: the first
runs the epilogue up to the statistic and stores nothing, the second uses the result.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute

from ._helpers import SplitPart, analysis_result_of
from ._tensor import _op_combine, _op_identity


class Pieces:
    """What the analysis finds about the pieces of an epilogue.

    :ivar limits: The columns at which a new piece starts, empty for a single piece.
    :ivar current: The piece whose function runs, None outside of all of them.
    """

    def __init__(self):
        self.limits, self.current = (), None
        self.num_statistics = [0]

    def __iter__(self):
        return iter(range(len(self.limits) + 1))

    def analyze(self, limits, functions, group_ops):
        """Run every function over dummies and return their common dummy."""
        limits = tuple(limits)
        if not all(isinstance(limit, int) for limit in limits) or any(
            low >= high for low, high in zip((0, *limits), limits)
        ):
            raise ValueError(
                f"piecewise() needs ascending, positive integer columns, got {limits}."
            )
        if not limits or len(functions) != len(limits) + 1:
            raise ValueError(
                f"piecewise() needs at least one column and one function more than "
                f"columns; got {len(limits)} and {len(functions)}."
            )
        if self.limits:
            raise ValueError("An epilogue may use piecewise() once.")
        self.limits, self.num_statistics = limits, []
        values = []
        for self.current, function in enumerate(functions):
            before = len(group_ops)
            values.append(function())
            self.num_statistics.append(len(group_ops) - before)
        self.current = None
        if not all(isinstance(value, SplitPart) for value in values):
            raise ValueError(
                "Every function of piecewise() must return a value per column."
            )
        return analysis_result_of(*values)

    def run(self, piece, functions, group_reduce):
        """Run the function of ``piece``.  The registers of the other pieces' statistics
        come before and after its own."""
        if group_reduce is None:
            return functions[piece]()
        group_reduce.num_calls += sum(self.num_statistics[:piece])
        value = functions[piece]()
        group_reduce.num_calls += sum(self.num_statistics[piece + 1 :])
        return value

    def has_column(self, piece, column):
        """Whether ``column``, the first one of an MMA tile, belongs to ``piece``."""
        bounds = []
        if piece > 0:
            bounds.append(column >= self.limits[piece - 1])
        if piece < len(self.limits):
            bounds.append(column < self.limits[piece])
        return bounds[0] & bounds[1] if len(bounds) == 2 else (*bounds, True)[0]

    def has_statistics(self, piece, group_ops) -> bool:
        """Whether a tile of ``piece`` needs the statistics of its groups."""
        others = sum(self.num_statistics) - self.num_statistics[piece]
        return len(group_ops) > others

    def refuse_inside(self, what):
        if self.current is not None:
            raise ValueError(f"{what} cannot run in a function of piecewise().")


class GroupReducer:
    """``Configuration.group_reduce`` in one pass of one subtile's epilogue.

    :param statistics: One register per statistic of a group that several subtiles
        hold, else None.
    :param is_first_pass: Whether this pass folds into ``statistics``.
    :param column: The output column of the thread's first element.
    :param num_columns: The output's N: columns from there on do not count.
    """

    def __init__(self, group, statistics, is_first_pass, column, num_columns):
        self.group, self.statistics = group, statistics
        self.is_first_pass = is_first_pass
        self.column, self.num_columns = column, num_columns
        self.num_calls = 0

    def __call__(self, value, op):
        index = self.num_calls
        self.num_calls += 1
        if self.statistics is None or self.is_first_pass:
            results = _fold(value, op, self.group, self.column, self.num_columns)
        if self.is_first_pass:
            self.statistics[index] = _op_combine(
                op, cutlass.Float32, self.statistics[index], results[0]
            )
            return value  # no statistic and no store uses it
        if self.statistics is not None:
            results = [self.statistics[index]]
        return _spread(results, value, self.group)

    @staticmethod
    def reset(statistics, ops):
        for index, op in enumerate(ops):
            statistics[index] = _op_identity(op, cutlass.Float32)


def check_group(group, tile_columns, subtile_columns, subtiles_m, coordinates):
    """Check, once per kernel, that groups of ``group`` columns can be folded.

    :param subtiles_m: The subtiles of a tile along M, over which they run first.
    :param coordinates: The coordinate fragment of one subtile.
    :return: How many subtiles hold one group, 1 if a subtile holds whole groups.
    :raises ValueError: If a group crosses an MMA tile or a subtile, or a thread does
        not hold all the subtile's columns of one row.
    """
    layout = coordinates.layout
    sizes, steps = cute.flatten(layout.shape), cute.flatten(layout.stride)
    modes = [(size, step) for size, step in zip(sizes, steps) if size != 1]
    is_one_row = (
        len(modes) == 1
        and modes[0][0] == subtile_columns
        and list(modes[0][1].mode) == [1]
        and modes[0][1].value == 1
    )
    if subtiles_m != 1 or not is_one_row:
        raise ValueError(
            "group_reduce() needs threads that hold whole rows of a subtile: a data "
            "center GPU, an MMA tile with 128 rows per CTA, and outputs with "
            "contiguous rows."
        )
    if tile_columns % group != 0:
        raise ValueError(
            f"group_reduce() needs an MMA tile with a multiple of {group} columns; "
            f"got {tile_columns}."
        )
    if group % subtile_columns != 0 and subtile_columns % group != 0:
        raise ValueError(
            f"group_reduce() over {group} columns does not fit the subtile's "
            f"{subtile_columns} columns."
        )
    return max(1, group // subtile_columns)


@cute.jit
def _mask_columns(flat, column, num_columns, identity):
    """Replace the elements from the output's last column on."""
    size = cute.size(flat)
    if column + size > num_columns:
        for i in cutlass.range_constexpr(size):
            if column + i >= num_columns:
                flat[i] = identity


def _fold(value, op, group, column, num_columns):
    """The reduction of each group's part in this thread, in ``Float32``: one number per
    group, or the only one of a larger group."""
    value = value.to(cutlass.Float32)
    fragment = cute.make_rmem_tensor(value.shape, cutlass.Float32)
    fragment.store(value)
    flat = cute.group_modes(fragment, 0, cute.rank(fragment))
    size = cute.size(flat)
    _mask_columns(flat, column, num_columns, _op_identity(op, cutlass.Float32))
    results = []
    for first in range(0, size, group):
        terms = [flat[i] for i in range(first, min(first + group, size))]
        # As a tree, so that the operations overlap.  A subtile has 2^i columns.
        while len(terms) > 1:
            pairs = zip(terms[0::2], terms[1::2], strict=True)
            terms = [_op_combine(op, cutlass.Float32, a, b) for a, b in pairs]
        results.append(terms[0])
    return results


def _spread(results, like, group):
    """A value shaped as ``like`` whose element ``i`` is ``results[i // group]``."""
    fragment = cute.make_rmem_tensor(like.shape, cutlass.Float32)
    flat = cute.group_modes(fragment, 0, cute.rank(fragment))
    for i in range(cute.size(flat)):
        flat[i] = results[i // group]
    return fragment.load().to(like.dtype)
