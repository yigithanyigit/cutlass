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

"""Tests of ``group_reduce``, for the GPUs whose threads hold whole rows.

The operands are small integers, so the products and the sums of their squares are exact in
fp32: what is left are the roundings after the statistic."""

import cutlass
import efc_cases
import efc_random
import efc_reference as ref
import pytest
import torch
from efc_suite import make_gemm
from helpers.efc import Transport


def integer_product(simple, m, n, k=32):
    generator = torch.Generator().manual_seed(1)
    a, b = (torch.randint(-1, 2, (1, x, k), generator=generator).double() for x in (m, n))
    product = (a @ b.mT)[0]
    return ref.make_exact(simple, a), ref.make_exact(simple, b), product


def of_groups(x, group, reduce):
    """``reduce`` over the columns of each group, the last one may be short, in full width."""
    return torch.cat([reduce(g).expand_as(g) for g in x.split(group, 1)], 1)


def mean_square(x, group):
    """As the epilogues below: the sum over the columns that exist, by the group's size."""
    return of_groups(x * x, group, lambda g: g.sum(1, keepdim=True)) / group


def normalize(efc_config, x, group, eps):
    mean = efc_config.group_reduce(x * x, group) / float(group)
    return x * efc_config.rsqrt(mean + eps)


def launch(gpu, simple, epilogue, mn, tensors, tile=None):
    a, b, product = integer_product(simple, *mn)
    case = efc_cases.Case(epilogue, tensors, None)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue, tile), a, b, case)
    run(a, b, case)
    return product, lambda: run(a, b, case)


GROUPS = [1, 4, 32, 64, 128]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group", [*GROUPS, 256])
def test_efc_groups_match_fp64(gpu, simple, tile, group, dtype):
    """Catches a group that starts at the wrong column, a subtile folded twice or not at
    all, and columns past the output that count: the last group is short."""
    if tile[0][1] % group != 0:
        pytest.skip("refused, see test_efc_refuses_wrong_groups")

    def epilogue(efc_config, D, scales, eps):
        x = efc_config.accum() * scales.remap_modes[:, 0, :].load()
        D.store(normalize(efc_config, x, group, eps))

    for m, n in [(1, 32), (129, 128), (257, 1032), (515, 1448)]:
        d = efc_cases._output(m, n, dtype)
        scales = 2.0 ** (torch.arange(n, device="cuda") % 7 - 3)  # exact
        eps = 2.0**-20
        product, _ = launch(gpu, simple, epilogue, (m, n), [d, scales, eps], tile)

        def reference(x):
            x = x * scales.double()
            value = x * (mean_square(x, group) + eps).rsqrt()
            return value, value.abs()

        ref.check(d, reference, product.cuda(), torch.zeros_like(product).cuda())


@pytest.mark.parametrize("group", GROUPS)
def test_efc_three_statistics_of_a_group(gpu, simple, group):
    """Catches statistics that share a register, a wrong start value of an operator, and a
    bias that counts for columns past the output."""

    def epilogue(efc_config, D, low, high, bias):
        x = efc_config.accum() + bias.remap_modes[:, 0, :].load()
        D.store(efc_config.group_reduce(x, group))
        low.store(efc_config.group_reduce(x, group, efc_config.MIN))
        high.store(efc_config.group_reduce(x, group, op=efc_config.MAX))

    m, n = 257, 1048
    d, low, high = (efc_cases._output(m, n, torch.float32) for _ in range(3))
    # Some groups are all positive, others all negative.
    bias = torch.randint(100, 200, (n,)).float().cuda()
    bias *= 1 - 2 * (torch.arange(n, device="cuda") // 128 % 2)
    product, _ = launch(gpu, simple, epilogue, (m, n), [d, low, high, bias])
    x = product.cuda() + bias.double()
    assert torch.equal(d.double(), of_groups(x, group, lambda g: g.sum(1, keepdim=True)))
    assert torch.equal(low.double(), of_groups(x, group, lambda g: g.amin(1, keepdim=True)))
    assert torch.equal(high.double(), of_groups(x, group, lambda g: g.amax(1, keepdim=True)))


@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_efc_groups_of_zeros(gpu, simple, group, eps):
    """Catches a hidden epsilon: a group of zeros gives NaN without one, as the formula says,
    and zeros with one.  The groups next to it do not change."""

    def epilogue(efc_config, D, keep, eps):
        x = efc_config.accum() * keep.remap_modes[:, 0, :].load()
        D.store(normalize(efc_config, x, group, eps))

    m, n = 130, 512
    d = efc_cases._output(m, n, torch.float32)
    keep = (torch.arange(n, device="cuda") // group != 1).float()
    launch(gpu, simple, epilogue, (m, n), [d, keep, eps])
    zeros = d[:, group : 2 * group]
    assert (zeros == 0).all() if eps else zeros.isnan().all()
    assert d[:, :group].isfinite().all() and d[:, 2 * group :].isfinite().all()


@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
def test_efc_groups_with_every_other_output(gpu, simple, group, output):
    """Catches a first pass that writes: a reduction counted twice, scales of values that do
    not exist yet, or a direct load that it does not have."""

    def epilogue(efc_config, D, scales, E, C, total, peak, factor):
        c = C.load(via=Transport.SYNC_GMEM_LOAD) * factor.remap_modes[:, :, :].load()
        x = normalize(efc_config, efc_config.accum() + c, group, 1e-6)
        D.store(x, scales=scales)
        E.store(x, via=Transport.SYNC_GMEM_STORE)
        total.remap_modes[:, :, :].reduce(x * 0 + 1, op=efc_config.ADD)
        peak.remap_modes[:, 0, :].reduce(x, op=efc_config.MAX)

    m, n = 515, 1056
    d, scales = efc_cases.block_scaled_output(m, n, output)
    # BF16, so that a subtile has whole blocks.
    e, c = efc_cases._output(m, n, torch.bfloat16), torch.randint(-9, 9, (m, n)).bfloat16().cuda()
    total, factor = torch.zeros(1, device="cuda"), torch.full((1,), 2.0, device="cuda")
    peak = torch.full((n,), -torch.inf, device="cuda")
    tensors = [d, scales, e, c, total, peak, factor]
    product, _ = launch(gpu, simple, epilogue, (m, n), tensors)

    def reference(x):
        x = x + 2 * c.double()
        value = x * (mean_square(x, group) + 1e-6).rsqrt()
        return value, value.abs()

    exact = product.cuda(), torch.zeros_like(product).cuda()
    ref.check(e, reference, *exact)
    ref.check_block_scaled(d, scales, 1.0, reference, *exact)
    assert total.item() == m * n and (peak - e.amax(0)).abs().max() <= 2.0**-8 * peak.max()


@pytest.mark.parametrize("group", [32, 128])
def test_efc_groups_in_batches_and_bf16(gpu, simple, tile, group):
    """Catches a statistic of another batch, and an epilogue type that the fold's Float32
    does not match.  All tensors here take the direct paths, so the registers have the order
    of the tensor-memory load.  N is smaller than a group in the last tile."""
    if tile[0][1] % group != 0:
        pytest.skip("refused, see test_efc_refuses_wrong_groups")

    def epilogue(efc_config, D, C):
        x = efc_config.accum() + C.load(via=Transport.SYNC_GMEM_LOAD)
        low = efc_config.group_reduce(x, group, op=efc_config.MIN)
        D.store(low - efc_config.accum(), via=Transport.SYNC_GMEM_STORE)

    batch, m, n = 3, 257, 1032
    generator = torch.Generator().manual_seed(1)
    a, b = (torch.randint(-1, 2, (batch, x, 32), generator=generator).double() for x in (m, n))
    c = torch.randint(20, 60, (batch, m, n), generator=generator).double()
    product = a @ b.mT  # integers below 256: exact in BF16
    d = torch.empty(batch, m, n, dtype=torch.bfloat16, device="cuda")
    case = efc_cases.Case(epilogue, [d, c.bfloat16().cuda()], None)
    operands = [ref.make_exact(simple, x) for x in (a, b)]
    gemm = make_gemm(gpu, simple, epilogue, tile, cutlass.BFloat16)
    efc_cases.compile_gemm(gemm, *operands, case)(*operands, case)
    for got, p, x in zip(d.cpu().double(), product, product + c):
        assert torch.equal(got, of_groups(x, group, lambda g: g.amin(1, keepdim=True)) - p)


def test_efc_groups_in_pieces(gpu, simple, tile):
    """Catches a statistic that one piece reads from the register of the other one, and a
    first pass that is missing or runs for the wrong tiles."""
    if tile[0][1] % 128 != 0:
        pytest.skip("refused, see test_efc_refuses_wrong_groups")
    limit, group = 768, 128

    def epilogue(efc_config, D, table):
        x = efc_config.accum()
        total = efc_config.group_reduce(x, group)

        def below():
            high = efc_config.group_reduce(x, group, efc_config.MAX)
            return (high + total) * table.load(repeat=True)

        def above():
            return x - efc_config.group_reduce(x, group, efc_config.MIN) + total

        low = efc_config.piecewise((limit,), below, above)
        D.store(low + efc_config.group_reduce(x + 1, group, efc_config.MAX))

    m, n = 515, 2080
    d = efc_cases._output(m, n, torch.float32)
    table = torch.randint(-3, 4, (m, 256)).float().cuda()
    product, _ = launch(gpu, simple, epilogue, (m, n), [d, table], tile)
    x = product.cuda()
    total = of_groups(x, group, lambda g: g.sum(1, keepdim=True))
    high, low = (of_groups(x, group, lambda g: f(g, 1, True)) for f in (torch.amax, torch.amin))
    below = (high + total) * table.double()[:, torch.arange(n) % 256]
    expected = torch.cat((below[:, :limit], (x - low + total)[:, limit:]), 1) + high + 1
    assert torch.equal(d.double(), expected)


@pytest.mark.parametrize("statistic_in", [0, 1, 2])
def test_efc_groups_in_one_piece(gpu, simple, tile, statistic_in):
    """Catches a tile that takes the first pass of another piece, or misses its own: only one
    piece has a statistic, and it alone loads a table and joins parts."""
    if tile[0][1] % 128 != 0:
        pytest.skip("refused, see test_efc_refuses_wrong_groups")
    limits = (256, 1536)

    def epilogue(efc_config, D, table):
        x = efc_config.accum()

        def statistic():
            a, b = efc_config.accum_split(2, efc_config.group_reduce(x, 128) - x)
            c, _ = efc_config.accum_split(2, table.load(repeat=True))
            return efc_config.accum_join(b * c, a)

        functions = [lambda: x * 3, lambda: x + 1, lambda: -x]
        functions[statistic_in] = statistic
        D.store(efc_config.piecewise(limits, *functions))

    m, n = 515, 2080
    d = efc_cases._output(m, n, torch.float32)
    table = torch.randint(-3, 4, (m, 256)).float().cuda()
    product, _ = launch(gpu, simple, epilogue, (m, n), [d, table], tile)
    x = product.cuda()
    pieces = [x * 3, x + 1, -x]
    y = of_groups(x, 128, lambda g: g.sum(1, keepdim=True)) - x
    c = table.double()[:, torch.arange(n) % 256][:, 0::2]
    pieces[statistic_in] = torch.stack((y[:, 1::2] * c, y[:, 0::2]), 2).flatten(1)
    bounds = (0, *limits, n)
    expected = torch.cat([p[:, i:j] for p, i, j in zip(pieces, bounds, bounds[1:])], 1)
    assert torch.equal(d.double(), expected)


def test_efc_groups_repeat(gpu, simple, tile):
    """Catches a race between the two passes over a group: 50 launches, identical bits."""

    def epilogue(efc_config, D, C):
        D.store(normalize(efc_config, efc_config.accum(), 64, 1e-6) + C.load())

    m, n = 2048, 4096
    d, c = efc_cases._output(m, n, torch.float32), efc_cases._normal((m, n), 3)
    _, run = launch(gpu, simple, epilogue, (m, n), [d, c], tile)
    first = d.clone()
    for _ in range(49):
        d.fill_(torch.nan)
        run()
        assert torch.equal(d, first)


@pytest.mark.parametrize("with_pieces", [False, True])
@pytest.mark.parametrize("seed", range(60))
def test_efc_random_epilogues_with_groups(gpu, simple, seed, with_pieces):
    """Catches a statistic that is right alone and wrong next to the other blocks."""
    tiles = [tile for tile in (gpu.BASE_TILE, *gpu.TILES) if tile[0][1] % 128 == 0]
    dtype = [torch.bfloat16, torch.float32, torch.float8_e4m3fn][seed % 3]
    a, b, product = integer_product(simple, 515, 1312)
    tile = tiles[seed % len(tiles)]
    pieces = {"tile_n": tile[0][1]} if with_pieces else {}
    case = efc_random.make_case(seed, 515, 1312, dtype, 0.25, with_groups=True, **pieces)
    gemm = make_gemm(gpu, simple, case.epilogue, tile)
    efc_cases.compile_gemm(gemm, a, b, case)(a, b, case)
    case.check(product.cuda(), torch.zeros_like(product).cuda())


def _nested(c, t):
    x = c.accum()
    return c.group_reduce(x - c.group_reduce(x, 128), 128)


@pytest.mark.parametrize(
    "body, message",
    [
        (lambda c, t: c.group_reduce(c.accum(), 48), "a multiple of 48 columns"),
        (lambda c, t: c.group_reduce(c.accum(), 512), "a multiple of 512 columns"),
        (lambda c, t: c.group_reduce(c.accum(), 0), "at least 1"),
        (lambda c, t: c.group_reduce(c.accum(), 64.0), "at least 1"),
        (lambda c, t: c.group_reduce(1.0, 64), "full width"),
        (lambda c, t: c.group_reduce(c.accum(), 64, op="sum"), "cannot reduce with"),
        (lambda c, t: c.accum_join(*[c.group_reduce(c.accum_split(2)[0], 64)] * 2), "full width"),
        (lambda c, t: c.group_reduce(c.accum() + t.load(), 128), "loaded per subtile"),
        (_nested, "cannot use another statistic"),
        (lambda c, t: c.group_reduce(c.accum(), 64) + c.group_reduce(c.accum(), 32), "one group"),
    ],
)
def test_efc_refuses_wrong_groups(gpu, simple, body, message):
    """Catches a group over the edge of a tile, and a first pass without its tensors."""

    def epilogue(efc_config, D, t):
        D.store(body(efc_config, t))

    d, t = (torch.empty(128, 512, device="cuda") for _ in range(2))
    with pytest.raises(ValueError, match=message):
        launch(gpu, simple, epilogue, (128, 512), [d, t])


@pytest.mark.parametrize("tile_mn, major", [((128, 128), "n"), ((256, 128), "m")])
def test_efc_refuses_groups_across_lanes(gpu, simple, tile_mn, major):
    """Catches a fold over the registers of a thread that does not hold the whole row."""

    def epilogue(efc_config, D):
        D.store(efc_config.group_reduce(efc_config.accum(), 64), via=via)

    d = torch.empty(128, 512, device="cuda")
    via = Transport.TMA
    if major == "m":
        d = torch.empty(512, 128, dtype=torch.bfloat16, device="cuda").mT
    try:
        product, _ = launch(gpu, simple, epilogue, (128, 512), [d], (tile_mn, True, (2, 1)))
    except ValueError as error:
        assert "whole rows" in str(error)
    else:
        assert major == "m"
        expected = of_groups(product, 64, lambda g: g.sum(1, keepdim=True))
        assert torch.equal(d.cpu().double(), expected)
