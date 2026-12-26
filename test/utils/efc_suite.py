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

"""The EFC test suite of every GPU.

A GPU's test module imports everything from here and defines ``OPERATIONS`` (input format: EFC
operation, simplest format first), ``BASE_TILE``, ``TILES`` and ``HALF_TILES`` (64 rows per CTA)
as (MMA tile M and N, two-CTA MMA, cluster), ``WHOLE_ROWS`` (a thread holds whole rows of a
subtile: ``group_reduce`` and scaled parts work), and what else it refuses in ``REFUSED``.
"""

import dataclasses
import itertools
import os
import subprocess
import sys

import pytest
import torch

import cutlass
import efc_cases as cases
import efc_memcheck
import efc_reference as ref
from efc_cases import Kernel, Raw, normal, output
from helpers.efc import ACTIVATION_FUNCTIONS, Transport

# Batches, M, N and K: one row, one short of and one past each tile edge, K inside a K tile,
# outputs narrower than a subtile, and many tiles per CTA.  TMA needs 16-byte rows, so N is a
# multiple of 32: a gated fp8 output has N / 2 columns.
SIZES = [
    (1, 1, 128, 128),
    (1, 127, 96, 160),
    (2, 129, 32, 32),
    (3, 257, 1056, 96),
    (1, 4096, 4064, 480),
]
DTYPES = [torch.bfloat16, torch.float32, torch.float8_e4m3fn]


def _kernels(gpu):
    """The simplest format runs on every tile with every output, the others with fewer."""
    simple = next(iter(gpu.OPERATIONS))
    for fmt, tile in itertools.product(
        gpu.OPERATIONS, [gpu.BASE_TILE, *gpu.TILES, *gpu.HALF_TILES]
    ):
        if tile in gpu.HALF_TILES and fmt != simple:
            continue
        dtypes = DTYPES if tile == gpu.BASE_TILE else DTYPES[:1]
        yield from itertools.product([fmt], [tile], cases.CASES, dtypes)
        for name, dtype in itertools.product(cases.QUANTIZED, ref.BLOCKS):
            # Four lanes share a row, and none has both elements of an fp4 byte, unless an
            # output with contiguous columns makes them load whole rows.
            four_lanes = tile[0] == (64, 128)
            if (
                not four_lanes
                or name == "quantized_and_transposed"
                or (name, dtype) == ("quantized", "mxfp8")
            ):
                yield fmt, tile, name, dtype


def pytest_generate_tests(metafunc):
    gpu = metafunc.module
    tiles = [gpu.BASE_TILE, *gpu.TILES]
    values = {
        "fmt, tile, name, dtype": list(_kernels(gpu)),
        "simple": list(gpu.OPERATIONS)[:1],
        "any_tile": [*tiles, *gpu.HALF_TILES],
        "group, group_tile": [
            (group, tile)
            for group, tile in itertools.product((1, 4, 32, 64, 128, 256), tiles)
            if gpu.WHOLE_ROWS and tile[0][1] % group == 0
        ],
        "whole_rows_tile": tiles if gpu.WHOLE_ROWS else [],
        "refused": [x for x in REFUSED if gpu.WHOLE_ROWS or "group_reduce" not in x[0]]
        + gpu.REFUSED,
        "speed_case": list(gpu.SPEED_LIMITS),
    }
    for names, choices in values.items():
        if names.split(", ")[0] in metafunc.fixturenames:
            metafunc.parametrize(names, choices)


@pytest.fixture
def gpu(request):
    return request.module


def check(kernel, fmt, build, size, magnitude=1.0, level=1.0):
    """Launch ``build``'s case.  ``magnitude`` moves the operands, ``level`` is the size of the
    scaled accumulator."""
    batch, m, n, k = size
    a = ref.make_operand(fmt, m, k, 1, magnitude, batch)
    b = ref.make_operand(fmt, n, k, 2, magnitude, batch)
    product, bound = ref.matmul(a, b)
    scale = level / product.square().mean().sqrt().item() if magnitude else level
    case = build((batch, m, n), scale, level)
    kernel.check(a, b, case, (product, bound))
    return a, b, case


def builder(name, dtype, **options):
    build = (cases.CASES | cases.QUANTIZED)[name]
    return lambda shape, *scales: build(shape, dtype, *scales, **options)


def test_efc_matches_fp64(gpu, fmt, tile, name, dtype):
    """One compiled kernel gives the fp64 result, rounded once, at every size, and at values
    that overflow or underflow if an intermediate is in the wrong place."""
    kernel, build = Kernel(gpu, fmt, tile), builder(name, dtype)
    for batch, m, n, k in SIZES:
        m = -(-m // 4) * 4 if name == "quantized_and_transposed" else m
        check(kernel, fmt, build, (batch, m, n, k))
    size = (1, 132, 160, 256)
    check(kernel, fmt, build, size, magnitude=0.0)
    if fmt != "fp8":  # plain fp8 has no scale to move its range
        largest = 2.0**5 if fmt == "nvfp4" else 2.0**40  # E4M3 scales have a small range
        for magnitude in (1 / largest, largest):
            check(kernel, fmt, build, size, magnitude)
    if name in cases.CASES:
        for level in (2.0**-100, 2.0**100):
            check(kernel, fmt, build, size, level=level)
    if name == "quantized":  # a norm constant of 1 takes the scales to the ends of their type
        for level, norm in itertools.product((2.0**-120, 2.0**-100, 2.0**100), (None, 1.0)):
            check(kernel, fmt, builder(name, dtype, norm=norm), size, level=level)


REPEATED = [name for name in cases.CASES if name not in ("store", "reductions")]


@pytest.mark.parametrize("name", [*REPEATED, *cases.QUANTIZED, "normalize"])
@pytest.mark.parametrize("scaled", [False, True])
def test_efc_repeats(gpu, simple, scaled, name, any_tile):
    """Catches a race that changes some launches: 50 launches must give identical bits.

    Not for reductions: fp32 sums across CTAs depend on the order of the atomics."""
    if (
        any_tile in gpu.HALF_TILES
        and (scaled or name in (*cases.QUANTIZED, "normalize"))
        or (name == "normalize" and not gpu.WHOLE_ROWS)
    ):
        pytest.skip("refused, or covered on the other tiles")
    fmt = "nvfp4" if scaled else simple
    build = {"normalize": lambda *x: cases.normalize(x[0], torch.float32, *x[1:], group=64)}.get(
        name
    ) or builder(name, "nvfp4" if name.startswith("quant") else torch.bfloat16)
    kernel = Kernel(gpu, fmt, any_tile)
    size = (1, 4096, 4064, 480)  # K ends inside a tile: the scale-factor padding runs
    batch, m, n, k = size
    a, b = ref.make_operand(fmt, m, k, 1), ref.make_operand(fmt, n, k, 2)
    epilogue, arguments = build((batch, m, n), 2.0**-6, 1.0)
    start, first = [x.clone() if isinstance(x, torch.Tensor) else x for x in arguments], None
    for _ in range(50):
        now = [x.clone() if isinstance(x, torch.Tensor) else x for x in start]
        kernel.launch(a, b, (epilogue, now))
        now = [x.contiguous().view(torch.uint8) for x in now if isinstance(x, torch.Tensor)]
        first = first or now
        assert all(map(torch.equal, now, first))


@pytest.mark.parametrize(
    "via", [Transport.TMA, Transport.SYNC_GMEM_LOAD, Transport.ASYNC_GMEM_LOAD]
)
def test_efc_vector_transports(gpu, simple, via, any_tile):
    """Catches a transport that reads a vector of the wrong tile; the default is another one."""
    kernel = Kernel(gpu, simple, any_tile)
    for size in SIZES:
        check(kernel, simple, builder("vectors", torch.bfloat16, via=via), size)


@pytest.mark.parametrize("name", efc_memcheck.CASES)
def test_efc_stays_inside_tensors(gpu, name):
    """Catches an access past the end of a tensor, in the last tile of M or N: cp.async and
    direct accesses have no bounds check in hardware, unlike TMA."""
    for tile in [gpu.BASE_TILE] if gpu.WHOLE_ROWS else [gpu.BASE_TILE, *gpu.TILES]:
        child = subprocess.run(
            [sys.executable, efc_memcheck.__file__, gpu.__file__, name, str(tile)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert child.returncode == 0, child.stdout + child.stderr[-2000:]


@pytest.mark.parametrize("major", ["m", "n"])
@pytest.mark.parametrize("via", [Transport.TMA, Transport.SYNC_GMEM_STORE])
def test_efc_majors(gpu, simple, any_tile, major, via):
    """Catches a mixed-up axis, batch or stride: outputs with contiguous columns, a matrix with
    the batch first, vectors whose elements are not adjacent, and a part that is reduced with
    the wrong columns or twice."""

    def epilogue(efc_config, D, C, sign, row_max, col_sum, total):
        x = efc_config.accum() * sign.remap_modes[0, :, 1].load() + C.remap_modes[1, 2, 0].load()
        D.store(x, via=via)
        row_max.remap_modes[0, :, 1].reduce(x, op=efc_config.MAX)
        col_sum.remap_modes[:, 0, 1].reduce(x, op=efc_config.ADD)
        if any_tile[0][0] != 64:  # refused: two lanes hold a part
            total.remap_modes[:, :, :].reduce(efc_config.accum_split(2, x)[1], op=efc_config.ADD)

    batch, m, n, k = 3, 1544, 1440, 128  # more than two tiles per CTA
    d = output((batch, n, m) if major == "m" else (batch, m, n), torch.bfloat16)
    row_max, col_sum = torch.full((m, batch), -torch.inf).cuda(), torch.zeros(n, batch).cuda()
    vectors = [normal((batch, m, n), 1), normal((m, batch), 2), row_max, col_sum]
    arguments = [d.mT if major == "m" else d, *map(Raw, vectors), torch.zeros(1, device="cuda")]
    a, b = (ref.make_operand(simple, x, k, x, batch=batch) for x in (m, n))
    Kernel(gpu, simple, any_tile).check(a, b, (epilogue, arguments))


def test_efc_bf16_epilogue(gpu, simple, any_tile):
    """Catches a table read as another type, and BF16 values that lanes exchange as 32 bits."""
    kernel = Kernel(gpu, simple, any_tile, cutlass.BFloat16)
    build = builder("rotation", torch.bfloat16, period=768, table_type=torch.bfloat16)
    check(kernel, simple, build, (3, 520, 1440, 32))


@pytest.mark.parametrize("output_format", ref.BLOCKS)
def test_efc_scales_of_parts(gpu, simple, output_format, whole_rows_tile):
    """Catches scales of the accumulator's columns instead of the output's, which has half of
    them, and a block that a subtile cuts."""
    kernel = Kernel(gpu, simple, whole_rows_tile)
    for size in [(1, 1, 64, 256), (2, 127, 192, 96), (1, 257, 448, 384), (1, 1024, 2048, 512)]:
        check(kernel, simple, lambda *x: cases.quantized_swiglu(x[0], output_format, *x[1:]), size)


def test_efc_groups(gpu, simple, group, group_tile):
    """Catches a group that starts at the wrong column, a subtile folded twice or not at all,
    statistics that share a register, columns past the output that count, as the last group is
    short, and a hidden epsilon: a group of zeros gives NaN without one."""
    kernel = Kernel(gpu, simple, group_tile)
    for eps, size in zip(
        (1e-6, 1e-6, 0.0), [(1, 1, 32, 32), (2, 129, 128, 32), (1, 515, 1448, 32)]
    ):

        def build(shape, scale, level):
            case = cases.normalize(shape, torch.float32, scale, level, group, eps)
            case[1][-1][512:768] = 0
            return case

        check(kernel, simple, build, size)


@pytest.mark.parametrize("seed", range(240))
def test_efc_random_epilogues(gpu, simple, seed):
    """Catches blocks that are right alone and wrong together."""
    tiles = [gpu.BASE_TILE, *gpu.TILES]
    tile, options = (
        tiles[seed // 4 % len(tiles)],
        {"pieces": seed % 4 > 1, "groups": gpu.WHOLE_ROWS},
    )

    def build(shape, scale, level):
        return cases.random_case(shape, DTYPES[seed % 3], scale, seed, tile[0][1], **options)

    check(Kernel(gpu, simple, tile), simple, build, (1, 515, 1312, 128))


@pytest.mark.parametrize("output_format", ref.BLOCKS)
def test_efc_everything_at_once(gpu, simple, any_tile, output_format):
    """Catches scales of a block that another piece computed, a first pass over a group that
    writes or misses, and a reduction or a store that takes one piece for all columns."""
    if any_tile in gpu.HALF_TILES:
        pytest.skip("test_efc_matches_fp64 has these tiles")
    columns = any_tile[0][1]

    def epilogue(efc_config, D, scales, E, C, total, peak, alpha):
        x = efc_config.accum() * alpha.remap_modes[:, :, :].load()

        def statistic(value, op):
            return efc_config.group_reduce(value, columns, op=op) if gpu.WHOLE_ROWS else value

        def last():
            y = x + C.load(via=Transport.SYNC_GMEM_LOAD)
            return statistic(y, efc_config.MAX) - y * 2

        pieces = [lambda: statistic(x, efc_config.MIN) + 1, lambda: x * 2, last]
        everywhere = efc_config.piecewise((columns, 3 * columns), *pieces)
        x = everywhere + statistic(x * x, efc_config.ADD) * 0.01
        D.store(x, scales=scales)
        E.store(x, via=Transport.SYNC_GMEM_STORE)
        total.remap_modes[:, :, :].reduce(x, op=efc_config.ADD)
        peak.remap_modes[:, 0, :].reduce(x, op=efc_config.MAX)

    def build(shape, scale, level):
        others = [output(shape, torch.bfloat16), normal(shape, 1, torch.bfloat16)]
        others += [torch.zeros(1).cuda(), torch.full(shape[2:], -torch.inf).cuda()]
        alpha = torch.tensor([scale]).float().cuda()
        return epilogue, [*cases.scaled_output(shape, output_format), *others, alpha]

    check(Kernel(gpu, simple, any_tile), simple, build, (2, 515, 1056, 32))


@pytest.mark.parametrize(
    "via", [Transport.TMA, Transport.ASYNC_GMEM_LOAD, Transport.SYNC_GMEM_LOAD]
)
@pytest.mark.parametrize("loads", [(), (0,), (1,), (0, 2), (1, 3), (0, 1, 2, 3)])
def test_efc_loads_of_pieces(gpu, simple, any_tile, loads, via):
    """Catches a tile that waits for a load that nobody starts, or takes the load of another
    tile: some pieces load C, the last one E.  They begin after the first MMA tile and before
    the last one, and a launch of one tile has only the first."""
    if any_tile in gpu.HALF_TILES:
        pytest.skip("test_efc_matches_fp64 has these tiles")
    columns = any_tile[0][1]

    def epilogue(efc_config, D, C, E):
        def piece(p):
            x = efc_config.accum() * (p + 2) + (C.load(via=via) if p in loads else 0.0)
            return x - E.load(via=via) if p == 3 and loads else x

        limits = [columns * i for i in (1, 4, 10)]
        D.store(efc_config.piecewise(limits, *[lambda p=p: piece(p) for p in range(4)]))

    def build(shape, scale, level):
        return epilogue, [output(shape, torch.float32), normal(shape, 1), normal(shape, 2)]

    kernel = Kernel(gpu, simple, any_tile)
    for n in (columns * 11, columns * 11 - 32, columns, 32) * 2:
        check(kernel, simple, build, (2, 515, n, 32))


def test_efc_repeats_any_legal_period(gpu, simple, any_tile):
    """Catches a table read past its end or from another period: one kernel takes periods
    below, at and above the MMA tile, and refuses one that a subtile would cross."""
    kernel, periods = Kernel(gpu, simple, any_tile), []
    for period, scales in zip(
        (1536, 768, 384, 256, 192, 128, 96, 32, 100), (384, 2, 7, 1056, 2000) * 2
    ):
        build = builder("rotation", torch.float32, period=period, scales=scales)
        try:
            check(kernel, simple, build, (1, 257, 1056, 128))
            periods.append(period)
        except ValueError as error:
            assert "must be a multiple" in str(error)
    assert {1536, 768, 384, 256, 128} <= set(periods) and 100 not in periods


@pytest.mark.parametrize("name", ACTIVATION_FUNCTIONS)
def test_efc_activations(gpu, simple, name):
    """Catches a wrong formula, sign or constant, and a reciprocal that turns an infinity or a
    tiny result into something else."""
    special = [0.0, -0.0, 17.0, -17.0, 87.0, -87.0, 100.0, -100.0]
    special += [torch.inf, -torch.inf, torch.nan] if name in ("sigmoid", "silu") else []

    def epilogue(efc_config, D, col_scale, bias):
        x = efc_config.accum() * col_scale.remap_modes[:, 0, :].load()
        D.store(getattr(efc_config, name)(x + bias.remap_modes[:, 0, :].load()))

    def build(shape, scale, level):
        scales, bias = torch.full(shape[2:], scale).cuda(), torch.zeros(shape[2:]).cuda()
        scales[: len(special)], bias[: len(special)] = 0, torch.tensor(special)
        return epilogue, [output(shape, torch.float32), scales, bias]

    kernel = Kernel(gpu, simple)
    for level in (1.0, 30.0):  # 30: past the ends of tanh, sigmoid and hardswish
        check(kernel, simple, build, (1, 1543, 1056, 160), level=level)


@pytest.mark.parametrize(
    "operand, dtype",
    [("bf16", torch.float16), ("fp8", torch.float8_e5m2), ("mxfp8", torch.float8_e5m2)],
)
def test_efc_operand_types(gpu, operand, dtype):
    """Catches an operand type read as another one."""
    a, b = (ref.make_operand(operand, x, 160, x, dtype=dtype) for x in (1544, 1440))
    Kernel(gpu, operand).check(a, b, cases.store((1, 1544, 1440), torch.float32, 1, 1))


def test_efc_one_row_of_any_pitch(gpu, simple):
    """Catches a refusal, or a use, of the 120-byte stride of the only row."""
    check(Kernel(gpu, simple), simple, builder("swiglu", torch.bfloat16), (1, 1, 120, 128))


@pytest.mark.parametrize("output_format", ref.BLOCKS)
def test_efc_scales_of_nan(gpu, simple, output_format):
    """Catches a NaN that the maximum of a block hides."""

    def build(*x):
        case = cases.quantized(x[0], output_format, *x[1:])
        case[1][-1][37] = torch.nan
        return case

    check(Kernel(gpu, simple), simple, build, (1, 129, 160, 128))


def _statistic_of_statistic(c, x):
    return c.group_reduce(x - c.group_reduce(x, 128), 128)


def _split(c, value=None):
    return c.accum_split(2, value)[0]


TILE = Transport.TILE_GMEM_LOAD
# What an epilogue must not do: the start of a name, a part of the message, and a function of the
# configuration, D and X, whose value is stored in D.  X is a matrix like D, or, where the name
# starts with "scales", the scale factors of D.
REFUSED = [
    (
        "join of too many",
        "one value for each part",
        lambda c, D, X: c.accum_join(_split(c), 1.0, 1.0),
    ),
    ("join of scalars", "needs accum_split", lambda c, D, X: _split(c) and c.accum_join(1.0, 2.0)),
    ("join of full width", "1/2 and 1/1", lambda c, D, X: c.accum_join(_split(c), c.accum())),
    ("part and full width", "1/2 and 1/1", lambda c, D, X: _split(c) * c.accum()),
    (
        "mixed condition",
        "1/2 and 1/1",
        lambda c, D, X: c.where(_split(c) == c.accum(), 1.0, _split(c)),
    ),
    ("split of a scalar", "cannot split a scalar", lambda c, D, X: _split(c, 3.0)),
    ("split of a part", "cannot split a part", lambda c, D, X: _split(c, _split(c))),
    ("repeat and not", "with and without", lambda c, D, X: X.load(repeat=True) + X.load()),
    (
        "repeat one way",
        "every access",
        lambda c, D, X: X.load(repeat=True) + X.remap_modes[0, 1, :].load(),
    ),
    ("repeat of an output", "every access", lambda c, D, X: X.store(X.load(repeat=True))),
    ("repeat along M", "along N", lambda c, D, X: X.remap_modes[0, :, :].load(repeat=True)),
    (
        "repeat directly",
        "default",
        lambda c, D, X: X.load(repeat=True, via=Transport.SYNC_GMEM_LOAD),
    ),
    ("piece in a tile", "needs multiples", lambda c, D, X: c.piecewise((100,), c.accum, c.accum)),
    (
        "piece of nothing",
        "ascending, positive",
        lambda c, D, X: c.piecewise((0,), c.accum, c.accum),
    ),
    ("piece backwards", "ascending", lambda c, D, X: c.piecewise((512, 256), *[c.accum] * 3)),
    ("piece missing", "one function more", lambda c, D, X: c.piecewise((256, 512), *[c.accum] * 2)),
    ("piece alone", "at least one column", lambda c, D, X: c.piecewise((), c.accum)),
    ("piece scalar", "value per column", lambda c, D, X: c.piecewise((256,), c.accum, lambda: 1.0)),
    ("piece width", "1/1 and 1/2", lambda c, D, X: c.piecewise((256,), c.accum, lambda: _split(c))),
    (
        "piece store",
        "cannot run in",
        lambda c, D, X: c.piecewise((256,), lambda: D.store(c.accum()), c.accum),
    ),
    (
        "piece reduce",
        "cannot run in",
        lambda c, D, X: c.piecewise(
            (256,), lambda: X.remap_modes[:, 0, :].reduce(c.accum(), op=c.ADD), c.accum
        ),
    ),
    (
        "piece in piece",
        "once",
        lambda c, D, X: c.piecewise((256,), c.accum, lambda: c.piecewise((512,), None, None)),
    ),
    ("group_reduce 48", "multiple of 48", lambda c, D, X: c.group_reduce(c.accum(), 48)),
    ("group_reduce 512", "multiple of 512", lambda c, D, X: c.group_reduce(c.accum(), 512)),
    ("group_reduce 0", "at least 1", lambda c, D, X: c.group_reduce(c.accum(), 0)),
    ("group_reduce 64.0", "at least 1", lambda c, D, X: c.group_reduce(c.accum(), 64.0)),
    ("group_reduce scalar", "full width", lambda c, D, X: c.group_reduce(1.0, 64)),
    ("group_reduce part", "full width", lambda c, D, X: c.group_reduce(_split(c), 64)),
    (
        "group_reduce op",
        "cannot reduce with",
        lambda c, D, X: c.group_reduce(c.accum(), 64, op="sum"),
    ),
    ("group_reduce load", "per subtile", lambda c, D, X: c.group_reduce(c.accum() + X.load(), 128)),
    (
        "group_reduce twice",
        "another statistic",
        lambda c, D, X: _statistic_of_statistic(c, c.accum()),
    ),
    (
        "group_reduce two sizes",
        "one group",
        lambda c, D, X: c.group_reduce(c.accum(), 64) + c.group_reduce(c.accum(), 32),
    ),
    ("tile load of a matrix", "TILE_GMEM_LOAD", lambda c, D, X: X.load(via=TILE)),
    (
        "tile load of a scalar",
        "TILE_GMEM_LOAD",
        lambda c, D, X: X.remap_modes[:, :, :].load(via=TILE),
    ),
    (
        "tile load of a vector with a width",
        "TILE_GMEM_LOAD",
        lambda c, D, X: X.remap_modes[0, :, :].load(via=TILE, num_bits_per_copy=128),
    ),
    (
        "one total per batch",
        "keep exactly one",
        lambda c, D, X: X.remap_modes[:, :, 0].reduce(c.accum(), op=c.ADD),
    ),
    (
        "scales directly",
        "with TMA",
        lambda c, D, X: D.store(c.accum(), scales=X, via=Transport.SYNC_GMEM_STORE),
    ),
    (
        "scales stored",
        "anything else",
        lambda c, D, X: (D.store(c.accum(), scales=X), X.store(c.accum())),
    ),
    ("scales loaded", "anything else", lambda c, D, X: D.store(c.accum() + X.load(), scales=X)),
    (
        "scales reduced",
        "anything else",
        lambda c, D, X: (
            D.store(c.accum(), scales=X),
            X.remap_modes[:, :, :].reduce(c.accum(), op=c.ADD),
        ),
    ),
    ("scales twice", "twice", lambda c, D, X: [D.store(c.accum(), scales=X) for _ in range(2)]),
    (
        "scales of a view",
        "remap",
        lambda c, D, X: D.remap_modes[0, 1, 2].store(c.accum(), scales=X),
    ),
    (
        "scales as a view",
        "remap",
        lambda c, D, X: D.store(c.accum(), scales=X.remap_modes[0, 1, 2]),
    ),
]


def test_efc_refuses(gpu, simple, refused):
    """Catches an epilogue, or with a format and a tile a kernel, that would give wrong values."""
    name, message, body, fmt, tile = (*refused, simple, None)[:5]

    def epilogue(efc_config, D, X):
        value = body(efc_config, D, X)
        if value is not None and not isinstance(value, (tuple, list)):
            D.store(value)

    shape = (1, 128, 1024)
    d, x = output(shape, torch.float32), normal(shape, 1)
    if name.startswith("scales"):
        d, x = cases.scaled_output((1, 128, 512 if "parts" in name else 1024), "nvfp4")
    x = x[0, 0, :1] if "a scalar" in name else x[0, 0, :128] if "a vector" in name else x
    a, b = (ref.make_operand(fmt, rows, 128, 1) for rows in shape[1:])
    with pytest.raises(ValueError, match=message):
        Kernel(gpu, fmt, tile).launch(a, b, (epilogue, [d, x]))


def _views(name, message_of_start="start at a multiple of 16 bytes"):
    """Views that TMA, or the copies of an asynchronous load, cannot address."""

    def cut(columns, pick):
        return lambda x: pick(torch.zeros(*x.shape[:2], columns(x.shape[2])).to(x.dtype).cuda())

    return [
        (message_of_start, name, cut(lambda n: 2 * n, lambda x: x[..., 1 : x.shape[2] // 2 + 1])),
        ("contiguous", name, cut(lambda n: 2 * n, lambda x: x[..., ::2])),
        ("16 bytes", name, cut(lambda n: n + 1, lambda x: x[..., :-1])),
    ]


def _zeros(*shape):
    return lambda x: torch.zeros(shape, device="cuda")


# Arguments that an epilogue must refuse at the first launch, and after a good one: a part of
# the message, which arguments, "A" and "B" are the operands, and their change.
WRONG_ARGUMENTS = [
    ("'D' of shape", "D", lambda x: x[..., :128]),
    ("'half' of shape", "half", _zeros(2, 132, 256)),
    ("'C' of shape", "C", lambda x: x[:, :128]),
    ("'row' of shape", "row", _zeros(256)),
    ("'total' of shape", "total", _zeros(132)),
    ("'bias' of shape", "bias", _zeros(2)),
    ("contiguous along one mode", "each", lambda x: Raw(x.x.contiguous())),
    ("contiguous along one mode", "AB", lambda x: x[..., :1].contiguous()),
    ("must not be empty", "AB", lambda x: x[..., :0]),
    ("must not be empty", "B", lambda x: x[:, :0]),
    *_views("A"),
    *_views("D"),
    *_views("C"),
]
WRONG_SCALED_ARGUMENTS = [
    ("must be fp4", "D", _zeros(1, 128, 128)),
    ("needs the extent", "D", lambda x: x[:, :64]),
    ("must hold 1024 scales", "scales", lambda x: x[:-512]),
    ("of type", "scales", lambda x: x.view(ref.E8M0)),
    ("multiple of 16 bytes", "scales", lambda x: x.repeat(2)[1:1025]),
    ("contiguous", "scales", lambda x: x.repeat(2)[::2]),
    ("contiguous", "scales", lambda x: x[:16].expand(64, 16)),
]
WRONG_OPERANDS = [
    ("scale factors", lambda a, b: (dataclasses.replace(a, scales=a.scales.view(ref.E8M0)), b)),
    ("elements", lambda a, b: (dataclasses.replace(a, scales=a.scales[:-512]), b)),
    (
        "contiguous",
        lambda a, b: (dataclasses.replace(a, scales=a.scales[:16].expand(256, 16)), b),
    ),
    ("NVFP4", lambda a, b: (a, ref.make_operand("mxfp8", 128, 256, 2))),
    ("16 bytes", lambda a, b: [ref.make_operand("nvfp4", x, 48, 1) for x in (256, 128)]),
]


@pytest.mark.parametrize("first", [False, True])
def test_efc_refuses_wrong_arguments(gpu, simple, first):
    """Catches a tensor read or written past its end, and one whose strides TMA would ignore."""

    def plain(efc_config, D, half, C, row, total, bias, each):
        x = efc_config.accum() + C.load(via=Transport.ASYNC_GMEM_LOAD)
        x = x + bias.remap_modes[:, :, :].load()
        x = x + each.remap_modes[:, 0, 1].load(via=Transport.TMA)
        half.store(_split(efc_config, x))
        D.store(x * row.remap_modes[0, :, :].load())
        total.remap_modes[:, 0, :].reduce(efc_config.accum(), op=efc_config.ADD)

    def scaled(efc_config, D, scales):
        D.store(efc_config.accum(), scales=scales)

    shapes = {"D": (2, 132, 256), "half": (2, 132, 128), "C": (2, 132, 256), "row": 132}
    right = {name: normal(x, 1, torch.bfloat16) for name, x in shapes.items()}
    right |= {"total": normal(256, 1), "bias": normal(1, 1)}
    right["each"] = Raw(normal((2, 256), 1).mT)
    right_scaled = dict(zip(("D", "scales"), cases.scaled_output((1, 128, 128), "nvfp4")))
    for epilogue, right, wrong, (batch, m, n) in [
        (plain, right, WRONG_ARGUMENTS, (2, 132, 256)),
        (scaled, right_scaled, WRONG_SCALED_ARGUMENTS, (1, 128, 128)),
    ]:
        a, b = (ref.make_operand(simple, x, 128, 1, batch=batch) for x in (m, n))
        kernel = Kernel(gpu, simple)
        if not first:
            kernel.launch(a, b, (epilogue, list(right.values())))
        for message, names, change in wrong:
            x, y = (
                ref.Operand(change(o.data), None)
                if o_name in names and names in ("A", "B", "AB")
                else o
                for o_name, o in (("A", a), ("B", b))
            )
            arguments = [change(v) if k == names else v for k, v in right.items()]
            with pytest.raises(ValueError, match=message):
                kernel.launch(x, y, (epilogue, arguments))
                print(f"accepted: {names}, {message}")


@pytest.mark.parametrize("message, change", WRONG_OPERANDS, ids=[x[0] for x in WRONG_OPERANDS])
def test_efc_refuses_wrong_nvfp4_operands(gpu, message, change):
    """Catches scale factors or rows that the kernel would read as something else."""
    a, b = change(ref.make_operand("nvfp4", 256, 256, 1), ref.make_operand("nvfp4", 128, 256, 2))
    with pytest.raises(ValueError, match=message):
        Kernel(gpu, "nvfp4").launch(a, b, cases.store((1, 256, 128), torch.bfloat16, 1, 1))


@pytest.mark.parametrize("n, major", [(80, "n"), (128, "m")])
def test_efc_refuses_partial_blocks(gpu, simple, n, major):
    """Catches a last block that would count columns past N, or scales along columns."""
    epilogue, (d, *others) = cases.quantized((1, 128, 128), "mxfp8", 1.0, 1.0)
    a, b = (ref.make_operand(simple, x, 128, 1) for x in (128, n))
    with pytest.raises(ValueError, match="contiguous and N a multiple of 32"):
        d = d.mT if major == "m" else d[..., :n]
        others[-1] = others[-1][:n]
        Kernel(gpu, simple).launch(a, b, (epilogue, [d, *others]))
