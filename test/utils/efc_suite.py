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
two-CTA MMA, cluster).
"""

import dataclasses

import pytest
import torch

import cutlass
import efc_cases
import efc_reference as ref
from cutlass.cute.runtime import from_dlpack
from helpers.efc import Transport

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
    """``fmt`` and ``tile`` come from the GPU's test module, ``scaled`` is a format
    with scale factors, ``simple`` the GPU's simplest one, for tests of anything else."""
    gpu = metafunc.module
    values = {
        "fmt": list(gpu.OPERATIONS),
        "scaled": [fmt for fmt in gpu.OPERATIONS if fmt in ("mxfp8", "nvfp4")],
        "simple": list(gpu.OPERATIONS)[:1],
        "tile": [gpu.BASE_TILE, *gpu.TILES],
        "other_tile": gpu.TILES,
    }
    for name, choices in values.items():
        if name in metafunc.fixturenames:
            metafunc.parametrize(name, choices)


@pytest.fixture
def gpu(request):
    return request.module


def make_gemm(gpu, fmt, epilogue, tile=None):
    tile_mn, use_2cta, cluster = tile or gpu.BASE_TILE
    return gpu.OPERATIONS[fmt](
        acc_dtype=cutlass.Float32,
        epi_dtype=cutlass.Float32,
        use_2cta_instrs=use_2cta,
        mma_tiler_mn=tile_mn,
        cluster_shape_mn=cluster,
        epilogue_function_configuration=epilogue,
    )


def _run_and_check(gpu, fmt, case_of, mnk, tile=None, run=None, magnitude=1.0, level=1.0):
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


def _case(name, dtype, **options):
    return lambda m, n, *scales: efc_cases.CASES[name](m, n, dtype, *scales, **options)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", efc_cases.CASES)
def test_efc_matches_fp64(gpu, fmt, name, dtype):
    """One compiled kernel gives the fp64 result, rounded once, at every size."""
    run = None
    for mnk in SIZES:
        run = _run_and_check(gpu, fmt, _case(name, dtype), mnk, run=run)


@pytest.mark.parametrize("name", efc_cases.CASES)
def test_efc_tiles(gpu, fmt, name, other_tile):
    """Catches a subtile, CTA or cluster offset, or a buffer reused too early, that only
    another tile shape has.  The last size gives each CTA at least three tiles."""
    run = None
    for mnk in [(1, 128, 128), (257, 1056, 160), (4095, 4064, 480)]:
        run = _run_and_check(gpu, fmt, _case(name, torch.bfloat16), mnk, other_tile, run)


@pytest.mark.parametrize(
    "via", [Transport.TMA, Transport.SYNC_GMEM_LOAD, Transport.ASYNC_GMEM_LOAD]
)
def test_efc_vector_transports(gpu, simple, via, tile):
    """Catches a transport that reads a vector of the wrong tile or past its end.

    The other tests load vectors with the default, TILE_GMEM_LOAD."""
    run = None
    for mnk in SIZES:
        run = _run_and_check(gpu, simple, _case("vectors", torch.bfloat16, via=via), mnk, tile, run)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", efc_cases.CASES)
def test_efc_extreme_values(gpu, fmt, name, dtype):
    """Catches an intermediate that overflows, underflows or turns a zero into noise."""
    run = _run_and_check(gpu, fmt, _case(name, dtype), (129, 160, 256), magnitude=0.0)
    if fmt != "fp8":  # plain fp8 has no scale to move its range
        largest = 2.0**5 if fmt == "nvfp4" else 2.0**40  # E4M3 scales have a small range
        for magnitude in (1 / largest, largest):
            _run_and_check(
                gpu, fmt, _case(name, dtype), (129, 160, 256), run=run, magnitude=magnitude
            )
    for level in (2.0**-100, 2.0**100):
        _run_and_check(gpu, fmt, _case(name, dtype), (129, 160, 256), run=run, level=level)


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
def test_efc_majors_and_batches(gpu, simple, major, dtype, tile, via):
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
    a, b = (ref.make_integers(simple, x) for x in (a, b))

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
    efc_cases.compile_gemm(make_gemm(gpu, simple, epilogue, tile), a, b, case)(a, b, case)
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
@pytest.mark.parametrize("which", ["A", "D"])
def test_efc_refuses_what_tma_cannot_address(gpu, simple, which, of, message):
    """Catches a view whose address or strides the TMA descriptor cannot hold."""
    a, b = ref.make_operand(simple, 256, 128, seed=1), ref.make_operand(simple, 128, 128, seed=2)
    case = efc_cases.store(256, 128, torch.bfloat16, 1.0, 1.0)
    run = efc_cases.compile_gemm(make_gemm(gpu, simple, case.epilogue), a, b, case)
    dtype = a.data.dtype if which == "A" else torch.bfloat16
    view = of(torch.zeros(256, 256, dtype=dtype, device="cuda"))
    if which == "A":
        a = dataclasses.replace(a, data=view)
    else:
        case.arguments[0] = view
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


def test_efc_one_row_of_any_pitch(gpu, simple):
    """Catches a refusal, or a use, of the 120-byte stride of the only row."""
    _run_and_check(gpu, simple, _case("swiglu", torch.bfloat16), (1, 120, 128))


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
        (lambda a, b: (a, ref.make_operand("mxfp8", 128, 256, seed=2)), "NVFP4"),
        (
            lambda a, b: (
                ref.make_operand("nvfp4", 256, 48, seed=1),
                ref.make_operand("nvfp4", 128, 48, seed=2),
            ),
            "16 bytes",
        ),
    ],
    ids=["scale_type", "scale_size", "mixed", "ragged_rows"],
)
def test_efc_refuses_wrong_nvfp4_operands(gpu, of, message):
    """Catches scale factors or rows that the kernel would read as something else."""
    a, b = of(
        ref.make_operand("nvfp4", 256, 256, seed=1), ref.make_operand("nvfp4", 128, 256, seed=2)
    )
    case = efc_cases.store(256, 128, torch.bfloat16, 1.0, 1.0)
    with pytest.raises(ValueError, match=message):
        efc_cases.compile_gemm(make_gemm(gpu, "nvfp4", case.epilogue), a, b, case)
