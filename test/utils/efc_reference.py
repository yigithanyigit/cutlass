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

"""What a dense GEMM with an EFC epilogue must give, in fp64 and without EFC or CuTe.

``evaluate`` runs the epilogue function itself on fp64 tensors.  Every value carries a bound
on the error of the kernel's fp32 one, and each output is rounded once more to its type.
"""

import dataclasses
import functools
import math

import torch

FP4 = torch.float4_e2m1fn_x2
E4M3, E8M0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
# Codes with one scale factor, and the type of the scale factors.
BLOCKS = {"nvfp4": (16, E4M3), "mxfp8": (32, E8M0)}
# Precision, smallest exponent and largest value of the output types.
_TYPES = {
    torch.float32: (24, -126, torch.finfo(torch.float32).max),
    torch.bfloat16: (8, -126, torch.finfo(torch.bfloat16).max),
    E4M3: (4, -6, 448.0),
    FP4: (2, 0, 6.0),
}


@dataclasses.dataclass(frozen=True)
class Operand:
    """One matrix of shape (batch, rows, k): what the kernel reads, and its fp64 value."""

    data: torch.Tensor
    value: torch.Tensor
    scales: torch.Tensor | None = None


def _scale_offsets(rows, num_scales):
    """Byte of scale ``s`` of row ``r``: a 512-byte atom holds 128 rows by 4 scales, and the
    atoms of one 128-row block are consecutive along K."""
    r, s = (torch.arange(x, device="cuda") for x in (rows, num_scales))
    r = r[:, None]
    atom = r // 128 * -(-num_scales // 4) + s // 4
    return atom * 512 + 16 * (r % 32) + 4 * (r % 128 // 32) + s % 4


def empty_scales(batch, rows, num_scales, dtype):
    """A scale-factor buffer of NaN, so that a missing or a padding scale is found."""
    size = batch * -(-rows // 128) * -(-num_scales // 4) * 512
    return torch.full((size,), 0xFF, dtype=torch.uint8, device="cuda").view(dtype)


def _pack_scales(codes, dtype):
    packed = empty_scales(*codes.shape, dtype)
    packed.view(torch.uint8).view(len(codes), -1)[:, _scale_offsets(*codes.shape[1:])] = codes
    return packed


def _decode(codes, dtype):
    codes = codes.long()
    if dtype == E8M0:
        return torch.where(codes == 255, torch.nan, torch.exp2(codes.double() - 127))
    if dtype == FP4:
        magnitude = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6]).double().cuda()[codes & 7]
        return torch.where(codes >= 8, -magnitude, magnitude)
    exponent, mantissa = codes >> 3 & 15, (codes & 7).double()
    normal = (8 + mantissa) * torch.exp2(exponent.double() - 10)
    magnitude = torch.where(exponent == 0, mantissa * 2.0**-9, normal)
    magnitude[codes & 127 == 127] = torch.nan
    return torch.where(codes >= 128, -magnitude, magnitude)


@functools.lru_cache(64)
def make_operand(fmt, rows, k, seed, magnitude=1.0, batch=1, dtype=None):
    """Random codes.  ``magnitude``, a power of two or 0, moves the scales or the bf16 values;
    plain fp8 takes only 0 and 1.  ``dtype``: small multiples of 1/4, that every type holds."""
    shape, g = (batch, rows, k), torch.Generator().manual_seed(seed)

    def integers(low, high, shape=shape):
        return torch.randint(low, high, shape, generator=g, dtype=torch.uint8).cuda()

    block, scale_type = BLOCKS.get(fmt, (k, None))
    blocks = (batch, rows, -(-k // block))
    if dtype is not None:
        value = (integers(0, 15).double() - 7) / 4
        ones = torch.full(blocks, 127, dtype=torch.uint8, device="cuda")
        return Operand(value.to(dtype), value, _pack_scales(ones, E8M0) if scale_type else None)
    if fmt == "bf16":
        data = (torch.randn(shape, generator=g) * magnitude).bfloat16().cuda()
        return Operand(data, data.double())
    if fmt == "nvfp4":
        codes = integers(0, 16) * (magnitude != 0)
        data, value = (codes[..., 0::2] | codes[..., 1::2] << 4).view(FP4), _decode(codes, FP4)
    else:  # exponent fields 4 to 10: a wide range without one element deciding the sum
        codes = (integers(4 << 3, 11 << 3) | integers(0, 2) << 7) * (magnitude != 0)
        data, value = codes.view(E4M3), _decode(codes, E4M3)
    if scale_type is None:
        return Operand(data, value)
    shift = int(math.log2(magnitude or 1))
    limits = (5 + shift << 3, 10 + shift << 3) if fmt == "nvfp4" else (124 + shift, 131 + shift)
    scales = integers(*limits, blocks)
    factors = _decode(scales, scale_type).repeat_interleave(block, 2)[..., :k]
    return Operand(data, value * factors, _pack_scales(scales, scale_type))


def matmul(a, b):
    """``A x B'``, and a bound on the error of the kernel's fp32 accumulator: the MMA adds at
    least 16 elements of K at a time, each time with one rounding of a partial sum that
    ``|A| x |B|'`` bounds."""
    a, b = a.value, b.value
    return a @ b.mT, (a.shape[2] / 16 + 1) * 2.0**-24 * (a.abs() @ b.abs().mT)


class Value:
    """An fp64 tensor and a bound on the error of the kernel's.  An operation carries the
    error on, and adds one unit in the last place and what a flush to zero loses."""

    def __init__(self, x, error, unit):
        self.x, self.unit = x, unit
        self.error = torch.where(x.isfinite(), error, 0.0)

    def _result(self, x, error, size=None):
        size = x.abs() if size is None else size
        return Value(x, error + 2 * self.unit * size + 2.0**-126, self.unit)

    def lift(self, other):
        if isinstance(other, Value):
            return other
        other = torch.tensor(other, dtype=torch.float32, device="cuda").double()
        return Value(other, torch.zeros_like(other), self.unit)

    def __add__(self, other):
        other = self.lift(other)
        return self._result(self.x + other.x, self.error + other.error)

    def __mul__(self, other):
        a, b = self, self.lift(other)
        error = a.error * b.x.abs() + a.x.abs() * b.error + a.error * b.error
        return self._result(a.x * b.x, error)

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return Value(-self.x, self.error, self.unit)

    def __sub__(self, other):
        return self + -self.lift(other)

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        return self * (1 / other)

    def __lt__(self, other):
        return self.x < self.lift(other).x

    def __le__(self, other):
        return self.x <= self.lift(other).x

    def __gt__(self, other):
        return self.x > self.lift(other).x

    def __ge__(self, other):
        return self.x >= self.lift(other).x

    def __eq__(self, other):
        return self.x == self.lift(other).x

    def map(self, function, size):
        """``size(x, y)`` is the largest magnitude in the kernel's evaluation of ``function``."""
        y, near = function(self.x), (self.x - self.error, self.x + self.error)
        carried = torch.stack([(function(x) - y).abs() for x in near]).amax(0)
        return self._result(y, carried, 8 * size(self.x, y).nan_to_num())

    def columns(self, function, shape):
        """``function`` of the value with every column in ``shape``."""
        x, error = (function(t.broadcast_to(shape)) for t in (self.x, self.error))
        return Value(x, error, self.unit)


def _sigmoid_size(x, y):
    # A unit of exp's argument moves the sigmoid by |x| (1 - sigmoid); under 2^-126 it is 0.
    return y.abs() * (1 + x.abs() * torch.sigmoid(-x)) + 2.0**-105 * (1 + x.abs())


_nn = torch.nn.functional
FUNCTIONS = {  # and the size of their terms: that of the result, or constants up to 6
    "identity": (lambda x: x, lambda x, y: y.abs()),
    "relu": (_nn.relu, lambda x, y: y.abs()),
    "leaky_relu": (_nn.leaky_relu, lambda x, y: y.abs()),
    "tanh": (torch.tanh, lambda x, y: x.abs() + 1),
    "hardswish": (_nn.hardswish, lambda x, y: x.abs() + 1),
    "gelu": (_nn.gelu, lambda x, y: x.abs() + 1),
    "sigmoid": (torch.sigmoid, _sigmoid_size),
    "silu": (lambda x: x * torch.sigmoid(x), _sigmoid_size),
    "rsqrt": (lambda x: x.clamp(min=0) ** -0.5, lambda x, y: y.abs()),
}


class _Config:
    """The ``efc_config`` of an epilogue that runs in fp64."""

    ADD, MIN, MAX, SYNC_GMEM_STORE = "sum", "amin", "amax", None

    def __init__(self, product, bound, unit):
        self.product, self.shape = Value(product, bound, unit), product.shape

    def accum(self):
        return self.product

    def accum_split(self, parts, value=None):
        value = self.product if value is None else value
        return tuple(value.columns(lambda x: x[..., i::parts], self.shape) for i in range(parts))

    def accum_join(self, *parts):
        def join(tensors):
            return torch.stack(torch.broadcast_tensors(*tensors), -1).flatten(-2)

        return Value(join([p.x for p in parts]), join([p.error for p in parts]), parts[0].unit)

    def column_index(self):
        columns = torch.arange(self.shape[2], device="cuda").double()
        return Value(columns, 0 * columns, self.product.unit)

    def where(self, condition, a, b):
        a, b = self.product.lift(a), self.product.lift(b)
        error = torch.where(condition, a.error, b.error)
        return Value(torch.where(condition, a.x, b.x), error, a.unit)

    def full_like(self, value, number):
        return value.lift(number)

    def piecewise(self, limits, *functions):
        """Compute every piece in all columns and keep its range of them."""
        ranges = [slice(*x) for x in zip((0, *limits), (*limits, self.shape[2]))]
        pieces = [
            f().columns(lambda x, r=r: x[..., r], self.shape) for f, r in zip(functions, ranges)
        ]
        x, error = (torch.cat([getattr(p, t) for p in pieces], -1) for t in ("x", "error"))
        return Value(x, error, self.product.unit)

    def group_reduce(self, value, group, op="sum"):
        n = self.shape[2]

        def fold(x, op):
            fill = {"sum": 0.0, "amin": torch.inf, "amax": -torch.inf}[op]
            groups = _nn.pad(x, (0, -n % group), value=fill).unflatten(2, (-1, group))
            groups = getattr(groups, op)(3, keepdim=True).expand(-1, -1, -1, group)
            return groups.flatten(2)[..., :n]

        def error(e):
            return fold(e, "sum") + group * 2.0**-24 * fold(value.x.abs().broadcast_to(e.shape), op)

        x = value.columns(lambda x: fold(x, op), self.shape).x
        if op == "sum":
            return Value(x, value.columns(error, self.shape).error, value.unit)
        return Value(x, value.columns(lambda e: fold(e, "amax"), self.shape).error, value.unit)

    def __getattr__(self, name):
        return lambda value: value.map(*FUNCTIONS[name])


class _Tensor:
    """A tensor argument.  ``x`` has the kernel's order of modes, ``modes`` say which one of
    them is M, N and L; ``expected`` is what the epilogue writes to it."""

    def __init__(self, config, x, modes=(0, 1, 2)):
        self.config, self.x, self.modes = config, x, modes
        self.expected, self.scales, self.remapped = None, None, {}
        # Of (L, M, N), the dimensions that the tensor does not have.
        self.dims = [i for i, j in enumerate((2, 0, 1)) if not isinstance(modes[j], int)]

    @property
    def view(self):
        kept = [i for i in (self.modes[j] for j in (2, 0, 1)) if isinstance(i, int)]
        x = self.x.permute(kept) if kept else self.x.reshape(())
        for i in self.dims:
            x = x.unsqueeze(i)
        return x

    @property
    def remap_modes(self):
        return self

    def __getitem__(self, modes):
        key = str(modes)
        return self.remapped.setdefault(key, _Tensor(self.config, self.x, modes))

    def load(self, repeat=False, **transport):
        x = self.view.double()
        if repeat:
            x = x[..., torch.arange(self.config.shape[2], device="cuda") % x.shape[2]]
        return Value(x, torch.zeros_like(x), self.config.product.unit)

    def store(self, value, via=None, scales=None, norm_constant=1.0):
        self.expected, self.scales, self.norm = value, scales, norm_constant

    def reduce(self, value, op):
        old = self.load() if self.expected is None else self.expected
        columns = max(value.x.shape[2:], default=1)  # half of N for a part
        shape = (*self.config.shape[:2], self.config.shape[2] if columns == 1 else columns)
        x, error = value.x.broadcast_to(shape), value.error.broadcast_to(shape)
        if op == "sum":  # a CTA folds at least 1024 elements before its atomic
            roundings = 256 + math.prod(x.shape[i] for i in self.dims) / 1024
            error = error.sum(self.dims, True) + roundings * 2.0**-24 * x.abs().sum(self.dims, True)
            self.expected = Value(old.x + x.sum(self.dims, True), old.error + error, value.unit)
        else:
            pick = torch.minimum if op == "amin" else torch.maximum
            x = pick(old.x, getattr(x, op)(self.dims, True))
            self.expected = Value(x, error.amax(self.dims, True), value.unit)

    def check(self, name):
        for tensor in (self, *self.remapped.values()):
            if tensor.scales is not None:
                _check_scaled(name, tensor.view, tensor.scales.x, tensor.norm, tensor.expected)
            elif tensor.expected is not None:
                expected = tensor.expected.columns(lambda x: x, tensor.view.shape)
                _check(name, tensor.view.double(), expected.x, expected.error, tensor.view.dtype)


def evaluate(epilogue, arguments, names, product, bound, unit=2.0**-24):
    """Run ``epilogue`` in fp64 on what its arguments hold now.  The result is a function that
    asserts what they hold after the launch."""
    config = _Config(product, bound, unit)
    tensors = [_Tensor(config, x) if isinstance(x, torch.Tensor) else x for x in arguments]
    epilogue(config, *tensors)

    def check():
        for name, tensor in zip(names, tensors):
            if isinstance(tensor, _Tensor):
                tensor.check(name)

    return check


def _ulp(value, dtype):
    precision, min_exponent, _ = _TYPES[dtype]
    _, exponent = torch.frexp(value)  # value = m * 2**exponent, 0.5 <= |m| < 1
    exponent = torch.where(value == 0, min_exponent, exponent - 1).clamp(min=min_exponent)
    return torch.exp2(exponent.double() - (precision - 1))


def _assert_all(name, right, got, expected, allowed):
    if not right.all():
        wrong = ~right
        got, expected, allowed = (
            x.broadcast_to(right.shape)[wrong][0].item() for x in (got, expected, allowed)
        )
        raise AssertionError(
            f"{name}: {int(wrong.sum())} of {wrong.numel()} elements are wrong; first at "
            f"{wrong.nonzero()[0].tolist()}: got {got}, expected {expected} +- {allowed}"
        )


def _check(name, got, value, error, dtype, ignored=False):
    """``error``, and half a unit in the last place for the rounding to ``dtype``."""
    largest = _TYPES[dtype][2]
    if largest < 1000:  # these types have no infinity
        value = value.clamp(-largest, largest)
    allowed = error + 0.5 * _ulp(value.abs() + error, dtype)
    overflow = got.isinf() & (got.sign() == value.sign()) & (value.abs() + allowed > largest)
    right = ((got - value).abs() <= allowed) & got.isfinite() | overflow
    right = torch.where(value.isfinite(), right, (got == value) | got.isnan() & value.isnan())
    _assert_all(name, right | ignored, got, value, allowed)


def _check_scaled(name, data, scales, norm, expected):
    """Every block of a row has one scale, ``largest magnitude * norm / largest code``, rounded
    to the nearest E4M3 value (NVFP4) or up to a power of two (MXFP8).  The codes are ``value *
    norm / scale`` for the scale that was stored, rounded to the nearest."""
    codes = data.contiguous().view(torch.uint8)
    if data.dtype == FP4:
        codes = torch.stack([codes & 15, codes >> 4], -1).flatten(-2)
    block, scale_type = BLOCKS["nvfp4" if data.dtype == FP4 else "mxfp8"]
    largest, offsets = (
        _TYPES[data.dtype][2],
        _scale_offsets(codes.shape[1], codes.shape[2] // block),
    )
    factors = scales.view(torch.uint8).view(len(codes), -1)[:, offsets]
    codes, factors = _decode(codes, data.dtype), _decode(factors, scale_type)
    expected = expected.columns(lambda x: x * norm, codes.shape)
    value, error = expected.x, expected.error
    peak, slack = (x.unflatten(2, (-1, block)).amax(3) / largest for x in (value.abs(), error))
    if data.dtype == FP4:
        _check(f"{name}'s scales", factors, peak, slack, E4M3)
    else:
        low, high = (
            torch.exp2(torch.log2(x.clamp(2.0**-127, 2.0**127)).ceil())
            for x in (peak - slack, peak + slack)
        )
        right = (factors >= low) & (factors <= high) | factors.isnan() & peak.isnan()
        _assert_all(f"{name}'s scales", right, factors, peak, slack)
    factors = factors.repeat_interleave(block, 2)
    # A scale that rounds to 0 has no inverse: the largest fp32 value stands for it.
    inverse = torch.where(factors == 0, torch.finfo(torch.float32).max / norm, 1 / factors)
    _check(name, codes, value * inverse, error * inverse, data.dtype, ignored=factors.isnan())
