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

"""Independent fp64 reference for the EFC dense GEMM tests.

Nothing here calls EFC or CuTe to compute an expected value.  Inputs are drawn
as codes, decoded to fp64 by the format definitions below, multiplied and passed
through a separately written fp64 epilogue, and rounded once to the output type.
"""

import dataclasses
import itertools
import math

import torch

_FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Unit roundoff of the fp32 accumulator and epilogue arithmetic.
_U32 = 2.0**-24
# Rows of a scale-factor atom, and scales along K it holds.
_SF_ATOM_MN = 128
_SF_ATOM_K = 4


@dataclasses.dataclass(frozen=True)
class Operand:
    """One quantized matrix of shape (rows, k): what the kernel reads, and its fp64 value."""

    data: torch.Tensor
    value: torch.Tensor
    scales: torch.Tensor | None = None


def scale_factor_offsets(rows: int, num_scales: int) -> torch.Tensor:
    """Byte offset of scale ``s`` of row ``r`` in the tcgen05 / SM120 scale-factor buffer.

    A 512-byte atom holds 128 rows by 4 scales, ``byte = 16 * (r % 32) + 4 * (r // 32) + s``.
    The atoms of one 128-row block are consecutive along K.
    """
    r = torch.arange(rows)[:, None]
    s = torch.arange(num_scales)[None, :]
    atoms_k = -(-num_scales // _SF_ATOM_K)
    atom = r // _SF_ATOM_MN * atoms_k + s // _SF_ATOM_K
    row = r % _SF_ATOM_MN
    return atom * 512 + 16 * (row % 32) + 4 * (row // 32) + s % _SF_ATOM_K


def scale_factor_bytes(rows: int, num_scales: int) -> int:
    return -(-rows // _SF_ATOM_MN) * -(-num_scales // _SF_ATOM_K) * 512


def pack_scales(codes: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Place (rows, scales) bytes in buffer order.  The padding holds NaN, so a kernel
    that applies padding gives a wrong result."""
    rows, num_scales = codes.shape
    nan = {torch.float8_e8m0fnu: 0xFF, torch.float8_e4m3fn: 0x7F}[dtype]
    packed = torch.full((scale_factor_bytes(rows, num_scales),), nan, dtype=torch.uint8)
    packed[scale_factor_offsets(rows, num_scales)] = codes
    return packed.view(dtype)


def pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    """Two codes per byte along the last axis, the even column in the low half."""
    return codes[..., 0::2] | codes[..., 1::2] << 4


def decode_fp4(codes: torch.Tensor) -> torch.Tensor:
    magnitude = torch.tensor(_FP4_MAGNITUDES, dtype=torch.float64)[(codes & 7).long()]
    return torch.where(codes >= 8, -magnitude, magnitude)


def decode_e4m3(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.long()
    exponent, mantissa = codes >> 3 & 15, codes & 7
    magnitude = torch.where(
        exponent == 0,
        mantissa.double() * 2.0**-9,
        (8 + mantissa).double() * torch.exp2(exponent.double() - 10),
    )
    magnitude[codes & 127 == 127] = torch.nan
    return torch.where(codes >= 128, -magnitude, magnitude)


def decode_e8m0(codes: torch.Tensor) -> torch.Tensor:
    return torch.where(codes == 255, torch.nan, torch.exp2(codes.double() - 127))


def _integers(low, high, shape, generator):
    return torch.randint(low, high, shape, generator=generator, dtype=torch.uint8)


def make_operand(fmt: str, rows: int, k: int, seed: int, magnitude: float = 1.0) -> Operand:
    """Random codes of one input format.  ``magnitude`` moves the scales, or the bf16
    values, by a power of two; plain fp8 has a fixed range and takes only 0 or 1."""
    if magnitude == 0:
        ones = make_operand(fmt, rows, k, seed)
        return dataclasses.replace(
            ones, data=torch.zeros_like(ones.data), value=torch.zeros_like(ones.value)
        )
    g = torch.Generator().manual_seed(seed)
    if fmt == "bf16":
        data = (torch.randn(rows, k, generator=g) * magnitude).bfloat16()
        return Operand(data, data.double())
    if fmt == "fp8":
        assert magnitude == 1
        # Exponent fields 4 to 10: a wide range without one element deciding the sum.
        codes = _integers(4 << 3, 11 << 3, (rows, k), g) | _integers(0, 2, (rows, k), g) << 7
        return Operand(codes.view(torch.float8_e4m3fn), decode_e4m3(codes))
    if fmt == "mxfp8":
        codes = _integers(4 << 3, 11 << 3, (rows, k), g) | _integers(0, 2, (rows, k), g) << 7
        shift = int(math.log2(magnitude))
        scales = _integers(124 + shift, 131 + shift, (rows, -(-k // 32)), g)
        value = decode_e4m3(codes) * decode_e8m0(scales).repeat_interleave(32, 1)[:, :k]
        return Operand(
            codes.view(torch.float8_e4m3fn),
            value,
            pack_scales(scales, torch.float8_e8m0fnu),
        )
    if fmt == "nvfp4":
        codes = _integers(0, 16, (rows, k), g)
        shift = int(math.log2(magnitude))
        assert -5 <= shift <= 5, "an E4M3 scale has 4 exponent bits"
        scales = _integers(5 + shift << 3, 10 + shift << 3, (rows, -(-k // 16)), g)
        value = decode_fp4(codes) * decode_e4m3(scales).repeat_interleave(16, 1)[:, :k]
        return Operand(
            pack_fp4(codes).view(torch.float4_e2m1fn_x2),
            value,
            pack_scales(scales, torch.float8_e4m3fn),
        )
    raise ValueError(f"unknown input format {fmt!r}")


def make_exact(fmt: str, value: torch.Tensor, dtype=torch.float8_e4m3fn) -> Operand:
    """Values that ``dtype`` holds, shape (batch, rows, k), as exact operands with
    scales of 1 if the format has scales."""
    batch, rows, k = value.shape
    ones = torch.full((rows, -(-k // 32)), 127, dtype=torch.uint8)  # E8M0 for 2^0
    scales = pack_scales(ones, torch.float8_e8m0fnu).repeat(batch) if fmt == "mxfp8" else None
    return Operand(value.to(dtype), value, scales)


def matmul(a: Operand, b: Operand):
    """``A x B'`` in fp64, and a bound on the error of the kernel's fp32 accumulator.

    The MMA adds K in instruction-sized pieces (at least 16 elements) to an fp32
    accumulator, so an element sees at most K / 16 roundings, each of relative size
    ``_U32`` of a partial sum that ``|A| x |B|'`` bounds.  One more covers the final read.
    """
    a_value, b_value = a.value.cuda(), b.value.cuda()
    k = a_value.shape[1]
    product = a_value @ b_value.T
    bound = (k / 16 + 1) * _U32 * (a_value.abs() @ b_value.abs().T)
    return product, bound


def round_to(value: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Round fp64 once to ``dtype``, ties to even, and return it as fp64."""
    if dtype == torch.float32:
        return value.float().double()
    if dtype == torch.bfloat16:
        return _round_binary(value, 8, -126, torch.finfo(torch.bfloat16).max)
    if dtype == torch.float8_e4m3fn:
        return _round_binary(value, 4, -6, 448.0).clamp(-448, 448)
    raise ValueError(f"unknown output type {dtype}")


def _ulp(value: torch.Tensor, precision: int, min_exponent: int) -> torch.Tensor:
    _, exponent = torch.frexp(value)  # value = m * 2**exponent, 0.5 <= |m| < 1
    exponent = torch.where(value == 0, min_exponent, exponent - 1).clamp(min=min_exponent)
    return torch.exp2(exponent.double() - (precision - 1))


def _round_binary(value, precision, min_exponent, largest):
    ulp = _ulp(value, precision, min_exponent)
    rounded = torch.round(value / ulp) * ulp  # torch.round is ties-to-even
    return torch.where(rounded.abs() > largest, torch.inf * value.sign(), rounded)


_PRECISION = {torch.float32: (24, -126), torch.bfloat16: (8, -126), torch.float8_e4m3fn: (4, -6)}


def _with_error(epilogue, product, bound, ops):
    """``epilogue(product)`` and the first two parts of the error of ``check``."""
    value, largest = epilogue(product)
    carried = torch.zeros_like(value)
    for even, odd in itertools.product((-1, 1), repeat=2):
        shifted = product.clone()
        shifted[:, 0::2] += even * bound[:, 0::2]
        shifted[:, 1::2] += odd * bound[:, 1::2]
        carried = torch.maximum(carried, (value - epilogue(shifted)[0]).abs())
    return value, carried + ops * 2 * _U32 * largest


def unpack_block_scaled(data, scales):
    """An NVFP4 or MXFP8 matrix (rows, columns) that a kernel wrote, as an operand for the
    next GEMM, with its codes and its scales (rows, blocks) decoded to fp64."""
    codes = data.cpu().view(torch.uint8)
    if data.dtype == torch.float4_e2m1fn_x2:
        value = decode_fp4(torch.stack([codes & 15, codes >> 4], -1).flatten(-2))
        block, decode = 16, decode_e4m3
    else:
        value, block, decode = decode_e4m3(codes), 32, decode_e8m0
    offsets = scale_factor_offsets(value.shape[0], value.shape[1] // block)
    factors = decode(scales.cpu().view(torch.uint8)[offsets])
    return Operand(data, value * factors.repeat_interleave(block, 1), scales), value, factors


def check_block_scaled(data, scales, norm, epilogue, product, bound, ops: int = 8):
    """Assert a block-scaled output against ``epilogue(product)`` in fp64.

    Every block of a row has one scale, ``largest magnitude * norm / largest code``,
    rounded to the nearest E4M3 value (NVFP4) or up to a power of two (MXFP8).  The codes
    are ``value * norm / scale`` for the scale that was stored, rounded to the nearest."""
    value, error = _with_error(epilogue, product, bound, ops)
    value, error = value.cpu() * norm, error.cpu() * norm
    _, codes, factors = unpack_block_scaled(data, scales)
    fp4 = data.dtype == torch.float4_e2m1fn_x2
    block, largest, precision = (16, 6.0, (2, 0)) if fp4 else (32, 448.0, (4, -6))

    def blocks(x):
        return x.unflatten(1, (-1, block)).amax(2)

    peak, slack = blocks(value.abs()) / largest, blocks(error) / largest
    if fp4:
        slack = slack + 0.5 * _ulp(peak + slack, *_PRECISION[torch.float8_e4m3fn])
        right = (factors - peak.clamp(max=448.0)).abs() <= slack
    else:
        low, high = (
            torch.exp2(torch.log2(x.clamp(2.0**-127, 2.0**127)).ceil())
            for x in (peak - slack, peak + slack)
        )
        right = (factors >= low) & (factors <= high)
    assert right.all(), (
        f"{int((~right).sum())} scales are wrong; first at {tuple((~right).nonzero()[0].tolist())}: "
        f"got {factors[~right][0].item()}, expected {peak[~right][0].item()} +- {slack[~right][0].item()}"
    )
    factors = factors.repeat_interleave(block, 1)
    # A scale that rounds to 0 has no inverse: the largest fp32 value stands for it.
    inverse = torch.where(factors == 0, torch.finfo(torch.float32).max / norm, 1 / factors)
    exact, error = value * inverse, error * inverse
    allowed = error + 0.5 * _ulp(exact.abs() + error, *precision)
    right = (codes - exact.clamp(-largest, largest)).abs() <= allowed
    assert right.all(), (
        f"{int((~right).sum())} codes are wrong; first at {tuple((~right).nonzero()[0].tolist())}: "
        f"got {codes[~right][0].item()}, expected {exact[~right][0].item()}"
    )


def check(got, epilogue, product, bound, ops: int = 8):
    """Assert one kernel output against ``epilogue(product)`` in fp64.

    ``epilogue`` returns the expected value and the largest magnitude an
    intermediate of its fp32 evaluation takes.  The allowed error has three parts,
    each with a cause:

    * the accumulator error ``bound``, carried through the epilogue by evaluating it
      at the ends of the interval, for even and odd columns apart because a gated
      epilogue pairs them;
    * ``ops`` fp32 operations in the epilogue, each within one unit in the last place
      (``2 * _U32``) of that largest intermediate;
    * one rounding to the output type, half a unit in its last place.
    """
    saturated = 448.0 if got.dtype == torch.float8_e4m3fn else torch.inf

    def expect(accumulator):
        value, largest = epilogue(accumulator)
        return value.clamp(-saturated, saturated), largest

    value, carried = _with_error(expect, product, bound, ops)
    allowed = carried + 0.5 * _ulp(value.abs() + carried, *_PRECISION[got.dtype])
    expected = round_to(value, got.dtype)
    got = got.double().view_as(value)
    wrong = torch.where(expected.isfinite(), ~((got - value).abs() <= allowed), got != expected)
    if wrong.any():
        first = tuple(wrong.nonzero()[0].tolist())
        raise AssertionError(
            f"{int(wrong.sum())} of {wrong.numel()} elements are wrong; first at {first}: "
            f"got {got[first].item()}, expected {value[first].item()} "
            f"+- {allowed[first].item()}"
        )


def check_reduction(got, value, fold, dims, bound, roundings):
    """Assert a reduction of ``value`` over ``dims``.

    ``bound`` is the error of one reduced element.  A sum also rounds after every
    addition, so it adds ``roundings`` units of the sum of magnitudes, where
    ``roundings`` is the longest chain of additions an element goes through.
    """
    if fold == "add":
        expected = value.sum(dims)
        allowed = bound.sum(dims) + roundings * _U32 * value.abs().sum(dims)
    else:
        expected = value.amax(dims) if fold == "max" else value.amin(dims)
        allowed = bound.amax(dims)
    error = (got.double().view_as(expected) - expected).abs()
    assert (error <= allowed).all(), (
        f"{fold} over {dims}: error {error.max().item()}, allowed {allowed.min().item()}"
    )
