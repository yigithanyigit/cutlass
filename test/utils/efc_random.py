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

"""Random epilogues: a seed draws a chain of steps, and every step exists twice, for the
kernel and in fp64."""

import random

import torch

import efc_cases
import efc_reference as ref
from efc_cases import _normal, _repeated
from helpers.efc import create_named_epilogue

_ACTIVATIONS = {
    "relu": torch.relu,
    "tanh": torch.tanh,
    "leaky_relu": lambda x: torch.nn.functional.leaky_relu(x, 0.01),
}


def _pairs(x):
    return x[:, 0::2], x[:, 1::2]


def _joined(a, b):
    return torch.stack((a, b), 2).flatten(1)


class _Program:
    """``kernel`` steps act on the epilogue's value; ``fp64`` steps on the value and on the
    largest magnitude that an operation so far had."""

    def __init__(self, seed, m, n):
        self.random, self.m, self.n = random.Random(seed), m, n
        self.tensors, self.kernel, self.fp64, self.steps = [], [], [], []
        kinds = [self.scale, self.bias, self.activation, self.swap, self.rotate, self.table]
        for kind in self.random.choices(kinds, k=self.random.randint(3, 6)):
            kind()

    def _add(self, step, kernel, fp64, tensor=None):
        if tensor is not None:
            self.tensors.append(tensor)
        self.steps.append(step)
        self.kernel.append((kernel, None if tensor is None else len(self.tensors) - 1))
        self.fp64.append(fp64)

    def _vector(self):
        """A vector along M, along N, or along N with a period; its load and its view."""
        kind, seed = self.random.choice("mnp"), self.random.randrange(1000)
        if kind == "m":
            x = _normal(self.m, seed)
            return "m", x, lambda t: t.remap_modes[0, :, :].load(), x[:, None].double()
        size = self.n if kind == "n" else self.random.randint(2, 600)
        x, repeat = _normal(size, seed), kind == "p"
        view = _repeated(x, self.n).double()
        return size, x, lambda t: t.remap_modes[:, 0, :].load(repeat=repeat), view

    def scale(self):
        name, x, load, view = self._vector()
        self._add(
            f"scale {name}",
            lambda c, v, t: v * load(t),
            lambda v, top: (v * view, top * view.abs()),
            x,
        )

    def bias(self):
        name, x, load, view = self._vector()
        self._add(
            f"bias {name}",
            lambda c, v, t: v + load(t),
            lambda v, top: (v + view, top + view.abs()),
            x,
        )

    def activation(self):
        name = self.random.choice(list(_ACTIVATIONS))
        self._add(
            name,
            lambda c, v, t: getattr(c, name)(v),
            lambda v, top: (_ACTIVATIONS[name](v), top),
        )

    def swap(self):
        def kernel(c, v, t):
            a, b = c.accum_split(2, v)
            return c.accum_join(b, a)

        def fp64(v, top):
            return _joined(*reversed(_pairs(v))), _joined(*reversed(_pairs(top)))

        self._add("swap", kernel, fp64)

    def _table(self):
        period = self.random.choice([128, 256, 384, 1152])
        x = _normal((self.m, period), self.random.randrange(1000))
        return period, x, _repeated(x, self.n).double()

    def table(self):
        period, x, view = self._table()
        self._add(
            f"table {period}",
            lambda c, v, t: v * t.load(repeat=True),
            lambda v, top: (v * view, top * view.abs()),
            x,
        )

    def rotate(self):
        period, x, view = self._table()

        def kernel(c, v, t):
            (a, b), (cos, sin) = c.accum_split(2, v), c.accum_split(2, t.load(repeat=True))
            return c.accum_join(a * cos - b * sin, a * sin + b * cos)

        def fp64(v, top):
            (a, b), (cos, sin) = _pairs(v), _pairs(view)
            (x, y), (c, s) = _pairs(top), _pairs(view.abs())
            return (
                _joined(a * cos - b * sin, a * sin + b * cos),
                _joined(x * c + y * s, x * s + y * c),
            )

        self._add(f"rotate {period}", kernel, fp64, x)


def make_case(seed, m, n, dtype, scale):
    """The case of one seed.  Every second one ends with a product of the two parts."""
    program = _Program(seed, m, n)
    is_split = seed % 2 == 1

    def body(efc_config, D, alpha, *tensors):
        value = efc_config.accum() * alpha
        for step, index in program.kernel:
            value = step(efc_config, value, None if index is None else tensors[index])
        if is_split:
            a, b = efc_config.accum_split(2, value)
            value = a * b
        D.store(value)

    def reference(x):
        value, largest = x * alpha, (x * alpha).abs()
        for step in program.fp64:
            value, largest = step(value, largest)
        if is_split:
            (a, b), (p, q) = _pairs(value), _pairs(largest)
            value, largest = a * b, p * b.abs() + a.abs() * q
        return value, largest

    names = ["D", "alpha", *(f"t{i}" for i in range(len(program.tensors)))]
    epilogue = create_named_epilogue(["efc_config", *names], body)
    d = efc_cases._output(m, n // 2 if is_split else n, dtype)
    alpha, ops = efc_cases._as_fp32(scale), 4 * len(program.steps) + 4
    print(f"seed {seed}: {program.steps}, split {is_split}, {dtype}")
    return efc_cases.Case(
        epilogue,
        [d, alpha, *program.tensors],
        lambda product, bound: ref.check(d, reference, product, bound, ops),
    )
