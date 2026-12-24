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

"""An epilogue in pieces along N: ``Configuration.piecewise``."""

from __future__ import annotations

from ._helpers import SplitPart, analysis_result_of


class Pieces:
    """What the analysis finds about the pieces of an epilogue.  Piece ``p`` has the columns
    from ``limits[p - 1]`` to ``limits[p]``, without the last one.

    :ivar limits: The columns at which a new piece starts, empty for an epilogue in one
        piece.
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
        before, after = self.num_statistics[:piece], self.num_statistics[piece + 1 :]
        if group_reduce is not None:
            group_reduce.num_calls += sum(before)
        value = functions[piece]()
        if group_reduce is not None:
            group_reduce.num_calls += sum(after)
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
