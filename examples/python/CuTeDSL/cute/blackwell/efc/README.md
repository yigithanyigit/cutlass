# Epilogue Fusion Configuration (EFC) examples

Epilogue Fusion Configuration (EFC) examples showing how to fuse post-GEMM
operations into the epilogue. The reusable EFC framework and its dense GEMM
kernel are the [`../../../helpers/efc/`](../../../helpers/efc/) package, which
the examples below import as `helpers.efc.*`; its
[`DESIGN.md`](../../../helpers/efc/DESIGN.md) describes the framework.

The epilogue is a plain Python function whose first parameter is
`efc_config`: it reads supplemental tensors with `.load()`, writes them with
`.store()`, broadcasts or transposes them with `.remap_modes[...]`, folds
them into scalar or per-row / per-column reductions with `.reduce()`, and
pairs the halves of a gate/up projection with `efc_config.accum_split()` or
the `swiglu()` / `geglu()` / `reglu()` shorthands. Each tensor can choose its
data transport: TMA through shared memory by default, a synchronous copy
straight between global memory and registers, or a `cp.async` load staged
through shared memory. The examples instantiate
`DenseGemmEFC` from `helpers.efc.dense_gemm.sm100`; each
`helpers.efc.dense_gemm.<arch>` subpackage also provides a block-scaled
(MXFP8, NVFP4) operation: `sm103` has a faster NVFP4 one for Blackwell Ultra
(B300), which runs all the `sm100` operations too, and `sm120` runs the same
epilogues on Blackwell RTX.

- **`custom_epilogue_dense_gemm.py`** -- Two read tensors, two written tensors
  and three scalars in one epilogue: `Y = acc` and
  `D = relu(acc * alpha + C * beta) + X * x_factor`
- **`activation_custom_epilogue_dense_gemm.py`** -- Ada-FP8-style epilogue
  `Aux = (alpha * scale_a * scale_b) * acc + (beta * scale_c) * C + bias`,
  `D = activation(Aux)`, the activation chosen by name among the eight
  built-ins (identity, relu, leaky_relu, tanh, sigmoid, silu, hardswish, gelu)
- **`broadcast_custom_epilogue_dense_gemm.py`** -- `remap_modes`: an `(N, L)`
  input broadcast along M, an `(M, L)` input broadcast along N, a 0-d scalar
  broadcast to the whole output, and a transposed `(N, M, L)` output
  read-modify-written in place
- **`scalar_reduction_dense_gemm.py`** -- `Tensor.reduce`:
  `sum_sq += sum(acc * acc)` folded across tiles and CTAs with atomics, on top
  of whatever the destination held before the launch
- **`normalize_rotate_dense_gemm.py`** -- An FP8 GEMM with queries, keys and values
  side by side, on B200 and B300: scales, the normalization of each head and the
  rotary embedding in the epilogue
- **`nvfp4_dense_gemm.py`** -- Two NVFP4 GEMMs in a row, on B200, B300 and RTX
  PRO 6000: the first epilogue writes NVFP4 with block scales that it computes, and
  the second GEMM reads that output
- **`synthetic_custom_epilogue_dense_gemm.py`** -- Stress test generating an
  epilogue over a configurable number of read and written tensors with
  `create_named_epilogue`

Each example runs directly, for instance:

```bash
python custom_epilogue_dense_gemm.py --mnkl 256,256,512,1 --alpha 2.0 --beta 1.0 --x_factor 3.0
```

The user guide is the "Epilogue Fusion Configuration (EFC)" page of the CuTe
DSL documentation, `media/docs/pythonDSL/guides/epilogue_fusion_configuration.rst`.
