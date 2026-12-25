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

"""The EFC test suite of every GPU.

A GPU's test module imports everything from here and defines ``OPERATIONS`` (input format:
EFC operation, simplest format first), ``BASE_TILE`` and ``TILES`` as (MMA tile M and N,
two-CTA MMA, cluster), and ``SPEED_LIMITS`` for ``efc_speed``.
"""

import dataclasses
import itertools
import os
import subprocess
import sys

import pytest
import torch

import cutlass
import efc_cases
import efc_memcheck
import efc_random
import efc_reference as ref
from cutlass.cute.runtime import from_dlpack
from helpers.efc import ACTIVATION_FUNCTIONS, Transport

# One row, one short of and one past each tile edge, unequal M, N and K, outputs
# narrower than a subtile, and many tiles per CTA.  TMA needs 16-byte rows, so N is a
# multiple of 32: a gated fp8 output has N / 2 columns.
SIZES = [
    (1, 128, 128),
    (127, 96, 160),
    (129, 160, 256),
    (129, 32, 128),
    (257, 1056, 96),
    (4096, 4096, 1024),
]
DTYPES = [torch.bfloat16, torch.float32, torch.float8_e4m3fn]


def pytest_generate_tests(metafunc):
    """``fmt`` and ``tile`` come from the GPU's test module, ``scaled`` is a format with
    scale factors, ``plain`` one without, ``simple`` the GPU's simplest one, for tests of
    anything else."""
    gpu = metafunc.module
    values = {
        "fmt": list(gpu.OPERATIONS),
        "scaled": [fmt for fmt in gpu.OPERATIONS if fmt in ("mxfp8", "nvfp4")],
        "plain": [fmt for fmt in gpu.OPERATIONS if fmt in ("fp8", "bf16")],
        "simple": list(gpu.OPERATIONS)[:1],
        "tile": [gpu.BASE_TILE, *gpu.TILES],
        "other_tile": gpu.TILES,
        "speed_case": list(gpu.SPEED_LIMITS),
    }
    for name, choices in values.items():
        if name in metafunc.fixturenames:
            metafunc.parametrize(name, choices)


@pytest.fixture
def gpu(request):
    return request.module


def make_gemm(gpu, fmt, epilogue, tile=None, epi_dtype=cutlass.Float32):
    tile_mn, use_2cta, cluster = tile or gpu.BASE_TILE
    return gpu.OPERATIONS[fmt](
        acc_dtype=cutlass.Float32,
        epi_dtype=epi_dtype,
        use_2cta_instrs=use_2cta,
        mma_tiler_mn=tile_mn,
        cluster_shape_mn=cluster,
        epilogue_function_configuration=epilogue,
    )


def run_and_check(gpu, fmt, case_of, mnk, tile=None, run=None, magnitude=1.0, level=1.0):
    """Launch one case, compile it first unless ``run`` is given, and check it in fp64.

    ``magnitude`` moves the operands, ``level`` is the size of the scaled accumulator."""
    m, n, k = mnk
    a = ref.make_operand(fmt, m, k, seed=1, magnitude=magnitude)
    b = ref.make_operand(fmt, n, k, seed=2, magnitude=magnitude)
    product, bound = ref.matmul(a, b)
    scale = level / product.square().mean().sqrt().item() if magnitude else level
    case = case_of(m, n, scale, level)
    if run is None:
        run = efc_cases.compile_gemm(make_gemm(gpu, fmt, case.epilogue, tile), a, b, case)
    run(a, b, case)
    case.check(product, bound)
    return run


def make_case(name, dtype, **options):
    cases = efc_cases.CASES | efc_cases.QUANTIZED_CASES
    return lambda m, n, *scales: cases[name](m, n, dtype, *scales, **options)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", efc_cases.CASES)
def test_efc_matches_fp64(gpu, fmt, name, dtype):
    """One compiled kernel gives the fp64 result, rounded once, at every size."""
    run = None
    for mnk in SIZES:
        run = run_and_check(gpu, fmt, make_case(name, dtype), mnk, run=run)


@pytest.mark.parametrize("name", efc_cases.CASES)
def test_efc_tiles(gpu, fmt, name, other_tile):
    """Catches a subtile, CTA or cluster offset, or a buffer reused too early, that only
    another tile shape has.  The last size gives each CTA at least three tiles."""
    run = None
    for mnk in [(1, 128, 128), (257, 1056, 160), (4095, 4064, 480)]:
        run = run_and_check(gpu, fmt, make_case(name, torch.bfloat16), mnk, other_tile, run)


@pytest.mark.parametrize(
    "via", [Transport.TMA, Transport.SYNC_GMEM_LOAD, Transport.ASYNC_GMEM_LOAD]
)
def test_efc_vector_transports(gpu, simple, via, tile):
    """Catches a transport that reads a vector of the wrong tile or past its end.

    The other tests load vectors with the default, TILE_GMEM_LOAD."""
    run = None
    for mnk in SIZES:
        run = run_and_check(
            gpu, simple, make_case("vectors", torch.bfloat16, via=via), mnk, tile, run
        )


@pytest.mark.parametrize("kernel", efc_memcheck.KERNELS)
def test_efc_stays_inside_tensors(gpu, kernel):
    """Catches an access past the end of a tensor, in the last tile of M or N: cp.async and
    direct accesses have no bounds check in hardware, unlike TMA."""
    fmt = "nvfp4" if kernel in ("block_scaled", "pieces") else "fp8"
    (tile_m, tile_n), _, (cluster_m, _) = gpu.BASE_TILE
    operation = gpu.OPERATIONS[fmt]
    child = subprocess.run(
        [sys.executable, efc_memcheck.__file__, operation.__module__, operation.__name__]
        + [fmt, kernel, str(tile_m), str(tile_n), str(cluster_m)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert child.returncode == 0, child.stdout + child.stderr[-2000:]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", efc_cases.CASES)
def test_efc_extreme_values(gpu, fmt, name, dtype):
    """Catches an intermediate that overflows, underflows or turns a zero into noise."""
    run = run_and_check(gpu, fmt, make_case(name, dtype), (129, 160, 256), magnitude=0.0)
    if fmt != "fp8":  # plain fp8 has no scale to move its range
        largest = 2.0**5 if fmt == "nvfp4" else 2.0**40  # E4M3 scales have a small range
        for magnitude in (1 / largest, largest):
            run_and_check(
                gpu, fmt, make_case(name, dtype), (129, 160, 256), run=run, magnitude=magnitude
            )
    for level in (2.0**-100, 2.0**100):
        run_and_check(gpu, fmt, make_case(name, dtype), (129, 160, 256), run=run, level=level)


@pytest.mark.parametrize("name", [name for name in efc_cases.CASES if name != "reductions"])
def test_efc_repeats(gpu, fmt, name):
    """Catches a race that changes some launches: 50 launches must give identical bits.

    Reductions are left out: fp32 sums across CTAs depend on the order of the atomics."""
    m, n, k = 2048, 4096, 288  # K ends inside a tile: the scale-factor padding runs
    a, b = ref.make_operand(fmt, m, k, seed=1), ref.make_operand(fmt, n, k, seed=2)
    scale = 1 / ref.matmul(a, b)[0].square().mean().sqrt().item()
    case = efc_cases.CASES[name](m, n, torch.bfloat16, scale, 1.0)
    run = efc_cases.compile_gemm(make_gemm(gpu, fmt, case.epilogue), a, b, case)
    tensors = [x for x in case.arguments if isinstance(x, torch.Tensor)]
    outputs = [x for x in tensors if x.isnan().all()]
    first = None
    for _ in range(50):
        for output in outputs:
            output.fill_(torch.nan)
        run(a, b, case)
        first = [output.clone() for output in outputs] if first is None else first
        assert all(map(torch.equal, outputs, first))


@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("name", efc_cases.QUANTIZED_CASES)
def test_efc_block_scaled_outputs(gpu, fmt, name, output, tile):
    """Catches wrong scales or codes at every size, and at values that need the whole range."""
    run = None
    transposed = name == "quantized_and_transposed"
    for mnk in [(132, 160, 256), (4096, 4096, 1024)] if transposed else SIZES:
        run = run_and_check(gpu, fmt, make_case(name, output), mnk, tile, run)
    run_and_check(gpu, fmt, make_case(name, output), (132, 160, 256), tile, run, magnitude=0.0)
    if name == "quantized":  # its norm constant follows the level
        # A norm constant of 1 takes the scales to both ends of their type.
        for level, norm in itertools.product((2.0**-120, 2.0**-100, 2.0**100), (None, 1.0)):
            case = make_case(name, output, norm=norm)
            run_and_check(gpu, fmt, case, (129, 160, 256), tile, run, level=level)


@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
def test_efc_block_scales_of_parts(gpu, fmt, output, tile):
    """Catches wrong scales or codes of a gate, whose output has half of the columns."""
    run, swiglu = None, efc_cases.quantized_swiglu
    for mnk in [(1, 64, 256), (127, 192, 256), (129, 320, 256), (257, 448, 384), (1024, 2048, 512)]:
        run = run_and_check(gpu, fmt, lambda m, n, *s: swiglu(m, n, output, *s), mnk, tile, run)


@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
def test_efc_block_scales_of_nan(gpu, simple, output):
    """Catches a NaN that the maximum of a block hides."""
    m, n, k = 129, 160, 128
    a, b = ref.make_operand(simple, m, k, seed=1), ref.make_operand(simple, n, k, seed=2)
    scale = 1 / ref.matmul(a, b)[0].square().mean().sqrt().item()
    case = efc_cases.quantized(m, n, output, scale, 1.0)
    case.arguments[-1][37] = torch.nan  # the vector that the epilogue adds to every row
    case.arguments[1].view(torch.uint8).zero_()
    efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue), a, b, case)(a, b, case)
    _, _, factors = ref.unpack_block_scaled(*case.arguments[:2])
    block = 37 // (16 if output == "nvfp4" else 32)
    assert factors[:, block].isnan().all()
    assert not torch.cat([factors[:, :block], factors[:, block + 1 :]], 1).isnan().any()


@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
def test_efc_block_scaled_output_repeats(gpu, simple, output):
    """Catches a race between threads that share a block: 50 launches, identical bytes."""
    m, n, k = 2048, 4096, 288
    a, b = ref.make_operand(simple, m, k, seed=1), ref.make_operand(simple, n, k, seed=2)
    scale = 1 / ref.matmul(a, b)[0].square().mean().sqrt().item()
    case = efc_cases.quantized(m, n, output, scale, 1.0)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue), a, b, case)
    outputs = [x.view(torch.uint8) for x in case.arguments[:2]]
    first = None
    for _ in range(50):
        for x in outputs:
            x.fill_(0xFF)
        run(a, b, case)
        first = [x.clone() for x in outputs] if first is None else first
        assert all(map(torch.equal, outputs, first))


@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
def test_efc_batches_of_block_scaled_outputs(gpu, scaled, output, tile):
    """Catches the scales of a batch written over those of another one."""
    batch, m, n, k = 3, 1537, 1440, 128
    a = [ref.make_operand(scaled, m, k, seed=i) for i in range(batch)]
    b = [ref.make_operand(scaled, n, k, seed=9 + i) for i in range(batch)]
    stacked = [
        ref.Operand(torch.stack([x.data for x in t]), None, torch.cat([x.scales for x in t]))
        for t in (a, b)
    ]
    outputs = [efc_cases.block_scaled_output(m, n, output) for _ in range(batch)]
    d, scales = torch.stack([d for d, _ in outputs]), torch.cat([s for _, s in outputs])

    def epilogue(efc_config, D, scales):
        D.store(efc_config.accum(), scales=scales, norm_constant=0.25)

    case = efc_cases.Case(epilogue, [d, scales], None)
    efc_cases.compile_gemm(make_gemm(gpu, scaled, epilogue, tile), *stacked, case)(*stacked, case)
    for i, part in enumerate(scales.chunk(batch)):
        product, bound = ref.matmul(a[i], b[i])
        ref.check_block_scaled(d[i], part, 0.25, lambda x: (x, x.abs()), product, bound)


def test_efc_output_feeds_the_next_gemm(gpu, scaled):
    """Catches an output whose layout is not the one the next GEMM reads its A from."""
    m, n, k, columns = 300, 416, 288, 200
    a, b = ref.make_operand(scaled, m, k, seed=1), ref.make_operand(scaled, n, k, seed=2)
    product, bound = ref.matmul(a, b)
    scale = 1 / product.square().mean().sqrt().item()
    first = efc_cases.quantized(m, n, scaled, scale, 1.0)
    efc_cases.compile_gemm(make_gemm(gpu, scaled, first.epilogue), a, b, first)(a, b, first)
    first.check(product, bound)

    a, *_ = ref.unpack_block_scaled(*first.arguments[:2])
    b = ref.make_operand(scaled, columns, n, seed=3)
    product, bound = ref.matmul(a, b)
    second = efc_cases.store(m, columns, torch.float32, 1.0, 1.0)
    efc_cases.compile_gemm(make_gemm(gpu, scaled, second.epilogue), a, b, second)(a, b, second)
    second.check(product, bound)


@pytest.mark.parametrize("k", [32, 64, 160])
@pytest.mark.parametrize(
    "operand, dtype",
    [
        ("bf16", torch.float16),
        ("bf16", torch.bfloat16),
        ("fp8", torch.float8_e5m2),
        ("fp8", torch.float8_e4m3fn),
        ("mxfp8", torch.float8_e5m2),
    ],
)
def test_efc_operand_types_and_short_k(gpu, operand, dtype, k):
    """Catches an operand type read as another one, and a loop that needs two K tiles."""
    m, n = 1544, 1440
    generator = torch.Generator().manual_seed(1)
    # Every type here holds the multiples of 1/4 up to 7/4, so the products are exact.
    a, b = (torch.randint(-7, 8, (1, x, k), generator=generator) / 4 for x in (m, n))
    a, b = a.double(), b.double()
    d = torch.empty(1, m, n, device="cuda")
    case = efc_cases.Case(lambda efc_config, D: D.store(efc_config.accum()), [d], None)
    operands = [ref.make_exact(operand, x, dtype) for x in (a, b)]
    efc_cases.compile_gemm(make_gemm(gpu, operand, case.epilogue), *operands, case)(*operands, case)
    assert torch.equal(d.cpu().double(), a @ b.mT)


def test_efc_two_reductions_of_one_target(gpu, simple):
    """Catches a second reduction that overwrites the scratch the first still reads."""

    def epilogue(efc_config, D, total):
        value = efc_config.accum()
        D.store(value)
        total.remap_modes[:, :, :].reduce(value * 0 + 1, op=efc_config.ADD)
        total.remap_modes[:, :, :].reduce(value * 0 + 2, op=efc_config.ADD)

    m, n, k = 2048, 2048, 128
    a, b = ref.make_operand(simple, m, k, seed=1), ref.make_operand(simple, n, k, seed=2)
    d = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    total = torch.zeros(1, device="cuda")
    case = efc_cases.Case(epilogue, [d, total], None)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)
    for _ in range(20):
        total.zero_()
        run(a, b, case)
        assert total.item() == 3 * m * n


@pytest.mark.parametrize("dtype", DTYPES)
def test_efc_updates_its_output(gpu, simple, tile, dtype):
    """Catches an output that is also an input: a stage read after it is overwritten, or a
    second buffer that does not fit."""

    def epilogue(efc_config, D, alpha):
        D.store(efc_config.accum() * alpha + D.load())

    m, n, k = 2049, 2592, 128
    a, b = ref.make_operand(simple, m, k, seed=1), ref.make_operand(simple, n, k, seed=2)
    product, bound = ref.matmul(a, b)
    alpha = 1 / product.square().mean().sqrt().item()
    d = torch.randn(m, n, device="cuda").to(dtype)
    old = d.double()
    case = efc_cases.Case(epilogue, [d, cutlass.Float32(alpha)], None)
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue, tile), a, b, case)(a, b, case)
    alpha = torch.tensor(alpha, dtype=torch.float32).item()
    ref.check(d, lambda x: (x * alpha + old, (x * alpha).abs() + old.abs()), product, bound)


@pytest.mark.parametrize("major", ["m", "n"])
def test_efc_reduces_a_split_part(gpu, simple, tile, major):
    """Catches a part counted with the wrong columns, past the output, or twice."""

    def epilogue(efc_config, D, total):
        gate, up = efc_config.accum_split(2)
        D.store(gate)
        total.remap_modes[:, :, :].reduce(up * 0 + 1, op=efc_config.ADD)

    m, n, k = 2696, 2592, 128  # more than two tiles per CTA
    a, b = ref.make_operand(simple, m, k, seed=1), ref.make_operand(simple, n, k, seed=2)
    shape = (n // 2, m) if major == "m" else (m, n // 2)
    d = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    d = d.mT if major == "m" else d
    total = torch.zeros(1, device="cuda")
    case = efc_cases.Case(epilogue, [d, total], None)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue, tile), a, b, case)
    run(a, b, case)
    assert total.item() == m * n // 2
    with pytest.raises(ValueError, match="multiple of 2"):
        run(a, ref.make_operand(simple, n + 1, k, seed=2), case)


@pytest.mark.parametrize("k", [128, 192, 288])
def test_efc_batches_of_block_scaled_operands(gpu, scaled, k, tile):
    """Catches a batch that is read with the scale factors of another one, also in the
    part of its last K tile that lies past K."""
    batch, m, n = 3, 1537, 1440  # more than two tiles per CTA
    a = [ref.make_operand(scaled, m, k, seed=i) for i in range(batch)]
    b = [ref.make_operand(scaled, n, k, seed=9 + i) for i in range(batch)]
    d = torch.empty(batch, m, n, device="cuda")
    case = efc_cases.Case(lambda efc_config, D: D.store(efc_config.accum()), [d], None)
    stacked = [
        ref.Operand(torch.stack([x.data for x in t]), None, torch.cat([x.scales for x in t]))
        for t in (a, b)
    ]
    efc_cases.compile_gemm(make_gemm(gpu, scaled, case.epilogue, tile), *stacked, case)(
        *stacked, case
    )
    for i in range(batch):
        ref.check(d[i], lambda x: (x, x.abs()), *ref.matmul(a[i], b[i]))


@pytest.mark.parametrize("via", [Transport.TMA, Transport.SYNC_GMEM_STORE])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("major", ["m", "n"])
def test_efc_majors_and_batches(gpu, plain, major, dtype, tile, via):
    """Catches a mixed-up axis, batch or stride: outputs with contiguous columns or rows,
    three batches, and vectors read and reduced whose elements are not adjacent."""

    def epilogue(efc_config, D, sign, bias, row_max, col_sum):
        value = efc_config.accum() * sign.remap_modes[0, :, 1].load()
        value = value + bias.remap_modes[:, 0, 1].load()
        D.store(value, via=via)
        row_max.remap_modes[0, :, 1].reduce(value, op=efc_config.MAX)
        col_sum.remap_modes[:, 0, 1].reduce(value, op=efc_config.ADD)

    batch, m, n, k = 3, 1544, 1440, 128  # more than two tiles per CTA
    generator = torch.Generator().manual_seed(1)
    a, b = (torch.randint(-1, 2, (batch, x, k), generator=generator).double() for x in (m, n))
    sign = torch.randint(-1, 2, (m, batch), generator=generator).double()
    bias = torch.randint(-9, 9, (n, batch), generator=generator).double()
    product = (a @ b.mT) * sign.mT[:, :, None] + bias.mT[:, None]  # small integers: exact
    operand_type = torch.bfloat16 if plain == "bf16" else torch.float8_e4m3fn
    a, b = (ref.make_exact(plain, x, operand_type) for x in (a, b))

    if major == "m":
        d = torch.empty(batch, n, m, dtype=dtype, device="cuda").mT
    else:
        d = torch.empty(batch, m, n, dtype=dtype, device="cuda")
    row_max = torch.full((m, batch), -torch.inf, device="cuda")
    col_sum = torch.zeros(n, batch, device="cuda")
    vectors = [
        from_dlpack(x, assumed_align=4).mark_layout_dynamic()
        for x in (sign.float().cuda(), bias.float().cuda(), row_max, col_sum)
    ]
    case = efc_cases.Case(epilogue, [d, *vectors], None)
    efc_cases.compile_gemm(make_gemm(gpu, plain, epilogue, tile), a, b, case)(a, b, case)
    assert torch.equal(d.cpu().double(), product)
    assert torch.equal(row_max.cpu().double(), product.amax(2).mT)
    assert torch.equal(col_sum.cpu().double(), product.sum(1).mT)


@pytest.mark.parametrize("first_n", [120, 128])
def test_efc_refuses_misaligned_rows(gpu, first_n, fmt):
    """Catches a row that TMA cannot address, at compile time and at a later size.

    A gated bf16 output of N = 120 has rows of 120 bytes, not a multiple of 16."""

    def tensors(n):
        a, b = ref.make_operand(fmt, 256, 128, seed=1), ref.make_operand(fmt, n, 128, seed=2)
        return a, b, efc_cases.swiglu(256, n, torch.bfloat16, 1.0, 1.0)

    a, b, case = tensors(first_n)
    with pytest.raises(ValueError, match="16 bytes"):
        run = efc_cases.compile_gemm(make_gemm(gpu, fmt, case.epilogue), a, b, case)
        run(*tensors(120))


def _with(index, change):
    return lambda arguments: [change(x) if i == index else x for i, x in enumerate(arguments)]


@pytest.mark.parametrize(
    "of, message",
    [
        (_with(0, lambda d: torch.zeros(128, 128, device="cuda")), "must be fp4"),
        (_with(0, lambda d: d[:64]), "needs the extent"),
        (_with(1, lambda s: s[:-512]), "must hold 1024 scales"),
        (_with(1, lambda s: s.view(torch.float8_e8m0fnu)), "of type"),
        (_with(1, lambda s: s.repeat(2)[1:1025]), "multiple of 16 bytes"),
        (_with(1, lambda s: s.repeat(2)[::2]), "contiguous"),
        (_with(1, lambda s: s[:16].expand(64, 16)), "contiguous"),
        (_with(1, lambda s: s.repeat(2).view(32, 64)[:, :32]), "contiguous"),
    ],
)
@pytest.mark.parametrize("compiled", [False, True])
def test_efc_refuses_wrong_block_scaled_outputs(gpu, simple, of, message, compiled):
    """Catches scales written past a short buffer, or a D that cannot have scales, at
    compile time and in a later call."""
    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    outputs = efc_cases.block_scaled_output(128, 128, "nvfp4")

    def epilogue(efc_config, D, scales):
        D.store(efc_config.accum(), scales=scales)

    case = efc_cases.Case(epilogue, outputs, None)
    wrong = efc_cases.Case(epilogue, of(outputs), None)
    gemm = make_gemm(gpu, simple, epilogue)
    if compiled:
        run = efc_cases.compile_gemm(gemm, a, b, case)
        with pytest.raises(ValueError, match=message):
            run(a, b, wrong)
    else:
        with pytest.raises(ValueError, match=message):
            efc_cases.compile_gemm(gemm, a, b, wrong)


@pytest.mark.parametrize("n, major", [(80, "n"), (128, "m")])
def test_efc_refuses_partial_blocks(gpu, simple, n, major):
    """Catches a last block that would count columns past N, or scales along columns."""
    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, n, 128, seed=2)
    d, scales = efc_cases.block_scaled_output(128, 128, "mxfp8")
    d = d[:, :n] if major == "n" else d.mT
    case = efc_cases.Case(
        lambda efc_config, D, s: D.store(efc_config.accum(), scales=s), [d, scales], None
    )
    with pytest.raises(ValueError, match="contiguous and N a multiple of 32"):
        efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue), a, b, case)


@pytest.mark.parametrize(
    "body, message",
    [
        (
            lambda c, D, s: D.store(c.accum(), scales=s, via=Transport.SYNC_GMEM_STORE),
            "stored with TMA",
        ),
        (lambda c, D, s: (s.store(c.accum()), D.store(c.accum(), scales=s)), "anything else"),
        (lambda c, D, s: (D.store(c.accum(), scales=s), s.store(c.accum())), "anything else"),
        (
            lambda c, D, s: (
                D.store(c.accum(), scales=s),
                s.remap_modes[:, :, :].reduce(c.accum(), op=c.ADD),
            ),
            "anything else",
        ),
        (lambda c, D, s: D.store(c.accum() + s.load(), scales=s), "anything else"),
        (lambda c, D, s: (D.store(c.accum(), scales=s), D.store(c.accum(), scales=s)), "twice"),
        (lambda c, D, s: D.remap_modes[0, 1, 2].store(c.accum(), scales=s), "remap"),
        (lambda c, D, s: D.store(c.accum(), scales=s.remap_modes[0, 1, 2]), "remap"),
    ],
)
def test_efc_refuses_wrong_uses_of_block_scales(gpu, simple, body, message):
    """Catches an epilogue whose scales would be missing or overwritten."""
    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)

    def epilogue(efc_config, D, scales):
        body(efc_config, D, scales)

    case = efc_cases.Case(epilogue, efc_cases.block_scaled_output(128, 128, "nvfp4"), None)
    with pytest.raises(ValueError, match=message):
        efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)


def test_efc_refuses_one_total_per_batch(gpu, simple):
    """Catches a reduction that keeps neither M nor N but is not a scalar: no path folds it."""

    def epilogue(efc_config, D, total):
        value = efc_config.accum()
        D.store(value)
        total.remap_modes[:, :, 0].reduce(value, op=efc_config.ADD)

    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    d = torch.empty(128, 128, dtype=torch.bfloat16, device="cuda")
    case = efc_cases.Case(epilogue, [d, torch.zeros(1, device="cuda")], None)
    with pytest.raises(ValueError, match="keep exactly one"):
        efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)


@pytest.mark.parametrize(
    "of, message",
    [
        (lambda t: t[:, 1:129], "start at a multiple of 16 bytes"),
        (lambda t: t[:, ::2], "contiguous"),
        (lambda t: t.reshape(-1)[: 256 * 129].view(256, 129)[:, :128], "16 bytes"),
    ],
)
@pytest.mark.parametrize("which", ["A", "D", "C"])
def test_efc_refuses_what_tma_cannot_address(gpu, simple, which, of, message):
    """Catches a view whose address or strides the TMA descriptor cannot hold, or whose
    rows (C) are not aligned for the copies of an asynchronous load."""

    def epilogue(efc_config, D, C):
        D.store(efc_config.accum() + C.load(via=Transport.ASYNC_GMEM_LOAD))

    a, b = ref.make_operand(simple, 256, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    d, c = (torch.zeros(256, 128, dtype=torch.bfloat16, device="cuda") for _ in "dc")
    case = efc_cases.Case(epilogue, [d, c], None)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue), a, b, case)
    dtype = a.data.dtype if which == "A" else torch.bfloat16
    view = of(torch.zeros(256, 256, dtype=dtype, device="cuda"))
    if which == "A":
        a = dataclasses.replace(a, data=view)
    else:
        case.arguments["DC".index(which)] = view
    with pytest.raises(ValueError, match=message):
        run(a, b, case)


@pytest.mark.parametrize("which", ["K", "N"])
def test_efc_refuses_empty_operands(gpu, fmt, which):
    """Catches a launch without a K tile, whose multiplying warps would wait forever."""
    a, b = ref.make_operand(fmt, 128, 128, seed=1), ref.make_operand(fmt, 128, 128, seed=2)
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    run = efc_cases.compile_gemm(make_gemm(gpu, fmt, case.epilogue), a, b, case)

    def cut(x, rows, k):
        scales = None if x.scales is None else x.scales[:0]
        return ref.Operand(x.data[:rows, :k], None, scales)

    if which == "K":
        a, b = cut(a, 128, 0), cut(b, 128, 0)
    else:
        b = cut(b, 0, 128)
    with pytest.raises(ValueError, match="must not be empty"):
        run(a, b, case)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_efc_join_keeps_the_column_order(gpu, simple, tile, dtype):
    """Catches a join that puts a column anywhere but next to its neighbour: every column
    has its own value, the pairs change places, and a second output keeps the order."""

    def epilogue(efc_config, swapped, same, number):
        value = efc_config.accum() * 0 + number.remap_modes[:, 0, :].load()
        a, b = efc_config.accum_split(2, value)
        swapped.store(efc_config.accum_join(b, a))
        same.store(efc_config.accum_join(a, b))

    m, n, k = 257, 1056, 128
    a, b = ref.make_operand(simple, m, k, seed=1), ref.make_operand(simple, n, k, seed=2)
    number = torch.arange(n, device="cuda").float() % 256  # BF16 holds these
    swapped, same = (torch.empty(m, n, dtype=dtype, device="cuda") for _ in range(2))
    case = efc_cases.Case(epilogue, [swapped, same, number], None)
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue, tile), a, b, case)(a, b, case)
    assert torch.equal(same.float(), number.expand(m, n))
    assert torch.equal(swapped.float(), number.view(-1, 2).flip(1).view(-1).expand(m, n))


@pytest.mark.parametrize(
    "join, message",
    [
        (lambda c, a, b: c.accum_join(a, b, a), "one value for each part"),
        (lambda c, a, b: c.accum_join(1.0, 2.0), "needs accum_split parts"),
        (lambda c, a, b: c.accum_join(a, c.accum()), "1/2 and 1/1"),
        (lambda c, a, b: c.accum_join(c.accum_join(a, b), b), "1/1 and 1/2"),
        (lambda c, a, b: a * c.accum(), "1/2 and 1/1"),
        (lambda c, a, b: c.where((b > 0) & (a == c.accum()), a, b), "1/2 and 1/1"),
        (lambda c, a, b: c.accum_split(2, 3.0)[0], "cannot split a scalar"),
        (lambda c, a, b: c.accum_split(2, a)[0], "cannot split a part again"),
    ],
)
def test_efc_refuses_mixed_widths(gpu, simple, join, message):
    """Catches a part next to another column's value.  Where each lane holds one part, both
    have the same number of elements and only this check tells them apart."""

    def epilogue(efc_config, D):
        D.store(join(efc_config, *efc_config.accum_split(2)))

    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    case = efc_cases.Case(epilogue, [torch.empty(128, 128, device="cuda")], None)
    with pytest.raises(ValueError, match=message):
        efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)


@pytest.mark.parametrize("with_pieces", [False, True])
@pytest.mark.parametrize("seed", range(60))
def test_efc_random_epilogues(gpu, simple, seed, with_pieces):
    """Catches blocks that are right alone and wrong together."""
    tiles = [gpu.BASE_TILE, *gpu.TILES]
    dtype, tile = DTYPES[seed % 3], tiles[seed % len(tiles)]
    pieces = {"tile_n": tile[0][1]} if with_pieces else {}

    def case(m, n, scale, _):
        return efc_random.make_case(seed, m, n, dtype, scale, **pieces)

    run_and_check(gpu, simple, case, (515, 1312, 128), tile)


def test_efc_repeats_any_legal_period(gpu, simple, tile):
    """Catches a table read past its end or from another period: one kernel takes a period
    below, at and above the MMA tile, and refuses one that a subtile would cross."""
    mnk, run = (257, 1056, 128), None
    for period in (384, 2, 7, 1056, 2000):
        case = make_case("scale_per_position", torch.float32, period=period)
        run = run_and_check(gpu, simple, case, mnk, tile, run)
    run, periods = None, []
    for period in (1536, 768, 384, 256, 192, 128, 96, 64, 32, 16, 100):
        case = make_case("rotation", torch.float32, period=period)
        try:
            run = run_and_check(gpu, simple, case, mnk, tile, run)
            periods.append(period)
        except ValueError as error:
            assert "must be a multiple" in str(error)
    assert {1536, 768, 384, 256, 128} <= set(periods) and 100 not in periods


@pytest.mark.parametrize(
    "use, message",
    [
        (lambda t, d: t.load(repeat=True) + t.load(), "with and without repeat"),
        (lambda t, d: t.load(repeat=True) + t.remap_modes[0, 1, :].load(), "every access"),
        (lambda t, d: t.store(t.load(repeat=True)), "every access"),
        (lambda t, d: t.remap_modes[0, :, :].load(repeat=True), "along N"),
        (lambda t, d: t.load(repeat=True, via=Transport.SYNC_GMEM_LOAD), "default"),
    ],
)
def test_efc_refuses_wrong_repeats(gpu, simple, use, message):
    """Catches a table that is read in full width, where it does not exist."""

    def epilogue(efc_config, D, table):
        value = use(table, D)
        D.store(efc_config.accum() if value is None else value)

    d, table = (torch.empty(128, n, device="cuda") for n in (256, 128))
    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 256, 128, seed=2)
    with pytest.raises(ValueError, match=message):
        case = efc_cases.Case(epilogue, [d, table], None)
        efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)


def test_efc_refuses_rows_shorter_than_a_tma_copy(gpu, simple):
    """Catches a failure without a message: a quarter of a subtile's fp8 columns is less
    than the 16 bytes that a copy takes at least."""

    def epilogue(efc_config, D, C):
        a, b, c, d = efc_config.accum_split(4, efc_config.accum() + C.load())
        D.store(a * b + c * d)

    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    d = torch.empty(128, 32, dtype=torch.float8_e4m3fn, device="cuda")
    c = torch.zeros(128, 128, device="cuda")
    gemm = make_gemm(gpu, simple, epilogue)
    with pytest.raises(ValueError, match="16 bytes"):
        efc_cases.compile_gemm(gemm, a, b, efc_cases.Case(epilogue, [d, c], None))


@pytest.mark.parametrize(
    "via", [Transport.TMA, Transport.ASYNC_GMEM_LOAD, Transport.SYNC_GMEM_LOAD]
)
@pytest.mark.parametrize("loads", [(), (0,), (1,), (0, 2), (1, 3), (0, 1, 2, 3)])
def test_efc_loads_of_pieces(gpu, simple, tile, loads, via):
    """Catches a tile that waits for a load that nobody starts, or takes the load of another
    tile: some pieces load C, the last one E, the others nothing.  The pieces begin
    after the first MMA tile and before the last one, and a launch of one tile has only
    the first piece."""
    columns, m = tile[0][1], 515
    tiles = 11
    limits = tuple(columns * i for i in (1, 4, tiles - 1))
    factors = (2, 3, 4, 5)

    def epilogue(efc_config, D, half, C, E):
        x = efc_config.accum()

        def piece(p):
            y = x * factors[p] + (C.load(via=via) if p in loads else 0)
            return y - E.load(via=via) if p == 3 and loads else y

        functions = [lambda p=p: piece(p) for p in range(4)]
        value = efc_config.piecewise(limits, *functions)
        D.store(value)
        half.store(efc_config.accum_split(2, value)[1])

    run, batch = None, 2
    for n in (columns * tiles, columns * tiles - 32, columns, 32):
        generator = torch.Generator().manual_seed(1)
        a, b = (torch.randint(-1, 2, (batch, x, 32), generator=generator).double() for x in (m, n))
        c = torch.randint(-9, 9, (batch, m, n), generator=generator).double()
        piece = (torch.arange(n)[:, None] >= torch.tensor(limits)).sum(1)
        expected = (a @ b.mT) * torch.tensor(factors)[piece]
        expected += c * torch.isin(piece, torch.tensor(loads, dtype=piece.dtype))
        e = torch.randint(-9, 9, (batch, m, n), generator=generator).double()
        expected -= e * (piece == 3) * bool(loads)
        d, half = (torch.empty(batch, m, x, device="cuda") for x in (n, n // 2))
        operands = [ref.make_exact(simple, x) for x in (a, b)]
        case = efc_cases.Case(epilogue, [d, half, c.float().cuda(), e.float().cuda()], None)
        if run is None:
            gemm = make_gemm(gpu, simple, epilogue, tile)
            run = efc_cases.compile_gemm(gemm, *operands, case)
        for _ in range(3):
            d.fill_(torch.nan)
            run(*operands, case)
            assert torch.equal(d.cpu().double(), expected)
            assert torch.equal(half.cpu().double(), expected[..., 1::2])


@pytest.mark.parametrize("output", ["nvfp4", "mxfp8"])
def test_efc_pieces_with_every_other_output(gpu, simple, tile, output):
    """Catches scales of a block that another piece computed, and a reduction or a direct
    store that takes the value of one piece for all columns."""
    m, n, limits = 515, 1056, (tile[0][1], 3 * tile[0][1])

    def epilogue(efc_config, D, scales, E, C, total, peak):
        x = efc_config.accum()
        functions = [lambda: x + C.load(), lambda: x * 2, lambda: x - C.load()]
        value = efc_config.piecewise(limits, *functions)
        D.store(value, scales=scales)
        E.store(value, via=Transport.SYNC_GMEM_STORE)
        total.remap_modes[:, :, :].reduce(value, op=efc_config.ADD)
        peak.remap_modes[:, 0, :].reduce(value, op=efc_config.MAX)

    generator = torch.Generator().manual_seed(1)
    a, b = (torch.randint(-1, 2, (1, x, 32), generator=generator).double() for x in (m, n))
    product = (a @ b.mT)[0].cuda()
    c = torch.randint(-9, 9, (m, n), generator=generator).bfloat16().cuda()
    d, scales = efc_cases.block_scaled_output(m, n, output)
    e = efc_cases._output(m, n, torch.bfloat16)
    total, peak = torch.zeros(1, device="cuda"), torch.full((n,), -torch.inf, device="cuda")
    case = efc_cases.Case(epilogue, [d, scales, e, c, total, peak], None)
    operands = [ref.make_exact(simple, x) for x in (a, b)]
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue, tile), *operands, case)(*operands, case)

    def reference(x):
        parts = [x + c.double(), x * 2, x - c.double()]
        bounds = (0, *limits, n)
        value = torch.cat([v[:, i:j] for v, i, j in zip(parts, bounds, bounds[1:])], 1)
        return value, value.abs()

    # Small integers: everything but the block-scaled output is exact.
    expected = reference(product)[0]
    assert torch.equal(e.double(), expected)
    assert total.item() == expected.sum().item()
    assert torch.equal(peak.double(), expected.amax(0))
    ref.check_block_scaled(d, scales, 1.0, reference, product, torch.zeros_like(product))


@pytest.mark.parametrize(
    "body, message",
    [
        (lambda c, D, x: c.piecewise((100,), lambda: x, lambda: -x), "needs multiples"),
        (lambda c, D, x: c.piecewise((0,), lambda: x, lambda: -x), "ascending, positive"),
        (lambda c, D, x: c.piecewise((512, 256), *[lambda: x] * 3), "ascending, positive"),
        (lambda c, D, x: c.piecewise((256, 512), *[lambda: x] * 2), "one function more"),
        (lambda c, D, x: c.piecewise((), lambda: x), "at least one column"),
        (lambda c, D, x: c.piecewise((256,), lambda: x, lambda: 1.0), "a value per column"),
        (
            lambda c, D, x: c.piecewise((256,), lambda: x, lambda: c.accum_split(2)[0]),
            "1/1 and 1/2",
        ),
        (lambda c, D, x: c.piecewise((256,), lambda: D.store(x), lambda: x), "cannot run in"),
        (
            lambda c, D, x: c.piecewise(
                (256,), lambda: D.remap_modes[:, 0, :].reduce(x, op=c.ADD), lambda: x
            ),
            "cannot run in",
        ),
        (
            lambda c, D, x: c.piecewise((256,), lambda: x, lambda: c.piecewise((512,), None, None)),
            "once",
        ),
    ],
)
def test_efc_refuses_wrong_pieces(gpu, simple, body, message):
    """Catches a tile with columns of two pieces, and a store that some tiles skip."""

    def epilogue(efc_config, D):
        D.store(body(efc_config, D, efc_config.accum()))

    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 1024, 128, seed=2)
    case = efc_cases.Case(epilogue, [torch.empty(128, 1024, device="cuda")], None)
    with pytest.raises(ValueError, match=message):
        efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)


@pytest.mark.parametrize("limit", [0, 1, 700, 1056])
def test_efc_column_index(gpu, simple, tile, limit):
    """Catches a column counted from the subtile, the tile or another lane's column."""

    def epilogue(efc_config, D, E, limit):
        n = efc_config.column_index()
        D.store(efc_config.where(n < limit, n, efc_config.accum() * 0 - 1))
        E.store(efc_config.accum_split(2, n)[1])

    m, n = 257, 1056
    a, b = ref.make_operand(simple, m, 128, seed=1), ref.make_operand(simple, n, 128, seed=2)
    d, e = torch.empty(m, n, device="cuda"), torch.empty(m, n // 2, device="cuda")
    case = efc_cases.Case(epilogue, [d, e, float(limit)], None)
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue, tile), a, b, case)(a, b, case)
    column = torch.arange(n, device="cuda").float()
    assert torch.equal(d, torch.where(column < limit, column, -1).expand(m, n))
    assert torch.equal(e, column[1::2].expand(m, n // 2))
    with pytest.raises(ValueError, match="Float32"):
        gemm = make_gemm(gpu, simple, epilogue, tile, cutlass.BFloat16)
        efc_cases.compile_gemm(gemm, a, b, case)


def test_efc_conditions(gpu, simple):
    """Catches an operator that the analysis does not know: comparisons joined with ``&``
    and ``|``, on values and on parts."""

    def epilogue(efc_config, D):
        x = efc_config.accum()
        x = efc_config.where((x > 1) & (x <= 3.0) | (x == -2), x, efc_config.full_like(x, 0))
        a, b = efc_config.accum_split(2, x)
        D.store(efc_config.accum_join(efc_config.where(a >= b, a, b), a))

    generator = torch.Generator().manual_seed(1)
    a, b = (torch.randint(-1, 2, (1, n, 32), generator=generator).double() for n in (132, 256))
    x = (a @ b.mT)[0]
    x = torch.where((x > 1) & (x <= 3) | (x == -2), x, 0)
    expected = torch.stack((torch.maximum(x[:, 0::2], x[:, 1::2]), x[:, 0::2]), 2).flatten(1)
    d = torch.empty(132, 256, device="cuda")
    operands = [ref.make_exact(simple, x) for x in (a, b)]
    case = efc_cases.Case(epilogue, [d], None)
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), *operands, case)(*operands, case)
    assert torch.equal(d.cpu().double(), expected)


@pytest.mark.parametrize("major", ["m", "n"])
@pytest.mark.parametrize("epi_dtype", [cutlass.Float32, cutlass.BFloat16])
def test_efc_batches_of_tables(gpu, simple, tile, major, epi_dtype):
    """Catches a table read from another batch, with its axes swapped, or in the wrong type,
    and an epilogue in BF16 that joins parts."""

    def epilogue(efc_config, D, table, sign):
        value = efc_config.accum() * sign.remap_modes[:, 0, 1].load(repeat=True)
        a, b = efc_config.accum_split(2, value)
        cos, sin = efc_config.accum_split(2, table.load(repeat=True))
        D.store(efc_config.accum_join(a * cos - b * sin, a * sin + b * cos))

    batch, m, n, k, period = 3, 520, 1440, 32, 768
    generator = torch.Generator().manual_seed(1)
    a, b = (torch.randint(-1, 2, (batch, x, k), generator=generator).double() for x in (m, n))
    turns = torch.randint(0, 4, (batch, m, period // 2), generator=generator)  # right angles
    cos, sin = (torch.tensor(x).double()[turns] for x in ([1, 0, -1, 0], [0, 1, 0, -1]))
    sign = torch.randint(0, 2, (100, batch), generator=generator).double() * 2 - 1
    value = (a @ b.mT) * sign[torch.arange(n) % 100].mT[:, None]
    x, y = value[..., 0::2], value[..., 1::2]
    cos_n, sin_n = (t[..., torch.arange(n // 2) % (period // 2)] for t in (cos, sin))
    expected = torch.stack((x * cos_n - y * sin_n, x * sin_n + y * cos_n), 3).flatten(2)

    table = torch.stack((cos, sin), 3).flatten(2).bfloat16().cuda()
    if major == "m":
        table = table.mT.contiguous().mT
    signs = from_dlpack(sign.float().cuda(), assumed_align=4).mark_layout_dynamic()
    d = torch.empty(batch, m, n, dtype=torch.bfloat16, device="cuda")
    operands = [ref.make_exact(simple, x) for x in (a, b)]
    case = efc_cases.Case(epilogue, [d, table, signs], None)
    gemm = make_gemm(gpu, simple, epilogue, tile, epi_dtype)
    efc_cases.compile_gemm(gemm, *operands, case)(*operands, case)
    assert torch.equal(d.cpu().double(), expected)


def test_efc_refuses_wrong_shapes(gpu, simple):
    """Catches a tensor read or written past its end, or an output that is only half done."""

    def epilogue(efc_config, D, half, C, row, total, bias):
        value = efc_config.accum() + C.load() + bias.remap_modes[:, :, :].load()
        a, b = efc_config.accum_split(2, value)
        half.store(a)
        D.store(efc_config.accum_join(b, a) * row.remap_modes[0, :, :].load())
        total.remap_modes[:, 0, :].reduce(efc_config.accum(), op=efc_config.ADD)

    a, b = ref.make_operand(simple, 132, 128, seed=1), ref.make_operand(simple, 256, 128, seed=2)
    right = {"D": (132, 256), "half": (132, 128), "C": (132, 256), "row": (132,), "total": (256,)}
    right["bias"] = (1,)

    def case(**wrong):
        tensors = [torch.zeros(shape, device="cuda") for shape in (right | wrong).values()]
        return efc_cases.Case(epilogue, tensors, None)

    run = efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case())
    run(a, b, case())
    for name, shape in [
        ("D", (132, 128)),
        ("half", (132, 256)),
        ("C", (128, 256)),
        ("row", (256,)),
        ("total", (132,)),
        ("bias", (2,)),
    ]:
        with pytest.raises(ValueError, match=f"'{name}' of shape"):
            run(a, b, case(**{name: shape}))


@pytest.mark.parametrize("name", ACTIVATION_FUNCTIONS)
def test_efc_activations(gpu, simple, name):
    """Catches a wrong formula, sign or constant in a built-in activation."""
    for level in (1.0, 30.0):  # 30: past the ends of tanh, sigmoid and hardswish
        run_and_check(gpu, simple, efc_cases.activation(name), (1543, 1056, 160), level=level)


@pytest.mark.parametrize("name", ["sigmoid", "silu"])
def test_efc_sigmoid_of_special_values(gpu, simple, name):
    """Catches a reciprocal that turns an infinity or a tiny result into something else."""
    special = [0.0, -0.0, 17.0, -17.0, 87.0, -87.0, 100.0, -100.0, torch.inf, -torch.inf, torch.nan]
    values = torch.tensor(special * 3)[:32].cuda()

    def epilogue(efc_config, D, bias):
        value = efc_config.accum() * 0.0 + bias.remap_modes[:, 0, :].load()
        D.store(getattr(efc_config, name)(value))

    a, b = (ref.make_operand(simple, x, 32, seed=1) for x in (8, 32))
    d = torch.empty(8, 32, device="cuda")
    case = efc_cases.Case(epilogue, [d, values], None)
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)(a, b, case)
    x = values.double()
    expected = torch.sigmoid(x) * (x if name == "silu" else 1)
    torch.testing.assert_close(
        d.double(), expected.expand(8, 32), rtol=2e-5, atol=2.0**-126 * 128, equal_nan=True
    )


def test_efc_refuses_adjacent_batches(gpu, simple):
    """Catches batches of 1x1 whose elements TMA would write 16 bytes apart."""
    a, b = (ref.make_exact(simple, torch.ones(2, 1, 128).double()) for _ in "ab")
    d = torch.empty(2, 1, 1, device="cuda")
    case = efc_cases.Case(lambda efc_config, D: D.store(efc_config.accum()), [d], None)
    with pytest.raises(ValueError, match="16 bytes"):
        efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue), a, b, case)


@pytest.mark.parametrize("batch_first", [False, True])
def test_efc_refuses_adjacent_batches_of_a_vector(gpu, simple, batch_first):
    """Catches a vector per batch whose batches, not elements, are adjacent."""

    def epilogue(efc_config, D, bias):
        columns, batches = (1, 0) if batch_first else (0, 1)
        value = bias.remap_modes[:, columns, batches].load(via=Transport.TMA)
        D.store(efc_config.accum() + value)

    batch, n = 4, 128
    a, b = (ref.make_exact(simple, torch.ones(batch, n, 128).double()) for _ in "ab")
    d = torch.empty(batch, n, n, device="cuda")
    bias = torch.zeros(batch, n, device="cuda") if batch_first else torch.zeros(n, batch).cuda()
    good, bad = (
        from_dlpack(x, assumed_align=16).mark_layout_dynamic()
        for x in (bias, bias.mT.contiguous().mT)
    )
    if not batch_first:
        good, bad = bad, good
    case = efc_cases.Case(epilogue, [d, good], None)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)
    run(a, b, case)
    with pytest.raises(ValueError, match="contiguous along one mode"):
        run(a, b, efc_cases.Case(epilogue, [d, bad], None))


def test_efc_batch_first_matrices(gpu, simple):
    """Catches a check that takes the wrong modes of a remapped (L, M, N) tensor."""

    def epilogue(efc_config, C, D):
        D.remap_modes[1, 2, 0].store(efc_config.accum() + C.remap_modes[1, 2, 0].load())

    batch, m, n, k = 3, 257, 160, 128
    generator = torch.Generator().manual_seed(1)
    a, b = (torch.randint(-1, 2, (batch, x, k), generator=generator).double() for x in (m, n))
    c = torch.randint(-9, 9, (batch, m, n), generator=generator).double()
    d = torch.empty(batch, m, n, device="cuda")
    operands = [ref.make_exact(simple, x) for x in (a, b)]
    tensors = [
        from_dlpack(x, assumed_align=16).mark_layout_dynamic() for x in (c.float().cuda(), d)
    ]
    case = efc_cases.Case(epilogue, tensors, None)
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), *operands, case)(*operands, case)
    assert torch.equal(d.cpu().double(), a @ b.mT + c)


def test_efc_refuses_adjacent_rows(gpu, simple):
    """Catches K = 1 with rows 1 element apart, which TMA would read 16 bytes apart."""
    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    case = efc_cases.store(128, 128, torch.bfloat16, 1.0, 1.0)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue), a, b, case)
    a, b = (ref.Operand(x.data[:, :1].contiguous(), None) for x in (a, b))
    with pytest.raises(ValueError, match="contiguous along one mode"):
        run(a, b, case)


def test_efc_one_row_of_any_pitch(gpu, simple):
    """Catches a refusal, or a use, of the 120-byte stride of the only row."""
    run_and_check(gpu, simple, make_case("swiglu", torch.bfloat16), (1, 120, 128))


@pytest.mark.parametrize(
    "of, shape, arguments",
    [
        (lambda t: t, (128, 128), {}),
        (lambda t: t.remap_modes[:, :, :], (1,), {}),
        (lambda t: t.remap_modes[0, :, :], (128,), {"num_bits_per_copy": 128}),
    ],
)
def test_efc_refuses_tile_loads_of_other_tensors(gpu, simple, of, shape, arguments):
    """Catches a matrix or a scalar taken for a vector, and an ignored copy width."""

    def epilogue(efc_config, D, x):
        D.store(efc_config.accum() + of(x).load(via=Transport.TILE_GMEM_LOAD, **arguments))

    a, b = ref.make_operand(simple, 128, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    d, x = torch.zeros(128, 128, device="cuda"), torch.zeros(shape, device="cuda")
    case = efc_cases.Case(epilogue, [d, x], None)
    with pytest.raises(ValueError, match="TILE_GMEM_LOAD"):
        efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue), a, b, case)


def _swap_scales(a, b):
    other = ref.make_operand("mxfp8", *a.value.shape, seed=1).scales
    return dataclasses.replace(a, scales=other.repeat(a.scales.numel() // other.numel())), b


@pytest.mark.parametrize(
    "of, message",
    [
        (_swap_scales, "scale factors"),
        (
            lambda a, b: (dataclasses.replace(a, scales=a.scales[: a.scales.numel() // 2]), b),
            "elements",
        ),
        (
            lambda a, b: (
                dataclasses.replace(
                    a, scales=a.scales.cuda()[:16].expand(a.scales.numel() // 16, 16)
                ),
                b,
            ),
            "contiguous",
        ),
        (lambda a, b: (a, ref.make_operand("mxfp8", 128, 256, seed=2)), "NVFP4"),
        (
            lambda a, b: (
                ref.make_operand("nvfp4", 256, 48, seed=1),
                ref.make_operand("nvfp4", 128, 48, seed=2),
            ),
            "16 bytes",
        ),
    ],
    ids=["scale_type", "scale_size", "scale_gaps", "mixed", "ragged_rows"],
)
def test_efc_refuses_wrong_nvfp4_operands(gpu, of, message):
    """Catches scale factors or rows that the kernel would read as something else."""
    a, b = of(
        ref.make_operand("nvfp4", 256, 256, seed=1), ref.make_operand("nvfp4", 128, 256, seed=2)
    )
    case = efc_cases.store(256, 128, torch.bfloat16, 1.0, 1.0)
    with pytest.raises(ValueError, match=message):
        efc_cases.compile_gemm(make_gemm(gpu, "nvfp4", case.epilogue), a, b, case)
