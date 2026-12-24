.. _epilogue_fusion_configuration:
.. |DSL| replace:: CuTe DSL

Epilogue Fusion Configuration (EFC)
===================================

Epilogue Fusion Configuration (EFC) fuses post-GEMM work into the epilogue of a
persistent, warp-specialized dense GEMM written in |DSL|. The epilogue is a
plain Python function: it reads the accumulator and any number of extra
tensors and scalars, computes with the usual arithmetic operators and a set of
built-in activations, and writes, broadcasts into or reduces into any number
of output tensors. EFC analyses that function once to learn how each argument
is used, generates its device code inside the kernel, and can evaluate the same
function with PyTorch to produce a reference result.

EFC is reachable in two ways:

- **Through the CUTLASS Operator API.** Pass an ordinary Python function to
  :class:`~cutlass.operators.EpilogueArguments`; operator discovery then picks
  a GEMM operator that fuses it. The function has no EFC-specific parameter,
  and the Operator API lowers it onto EFC. See the tutorial
  :doc:`/media/docs/operators/tutorials/001_gemm_with_fused_epilogue` and the
  :ref:`arguments reference <operators_api_reference_arguments>`.
- **Directly from** |DSL|. Write an EFC epilogue function, whose first
  parameter is ``efc_config``, and instantiate the EFC dense GEMM operation
  yourself. This exposes the whole EFC surface, mode remapping, explicit data
  transports and accumulator splitting, together with the kernel's design
  parameters. This guide covers that path.

Getting the Package
-------------------

The EFC framework and its dense GEMM operations form the ``helpers/efc``
package of the |DSL| examples, next to the ``efc/`` examples under
``cute/blackwell/``. It is imported as ``helpers.efc`` once the examples root
is on the module search path, either from the environment:

.. code-block:: bash

   export PYTHONPATH=<path to examples/python/CuTeDSL>:$PYTHONPATH

or from the program itself, as the examples do for direct ``python <file>.py``
runs:

.. code-block:: python

   import sys

   sys.path.insert(0, "<path to examples/python/CuTeDSL>")
   from helpers.efc.dense_gemm.sm100 import DenseGemmEFC

The package needs ``nvidia-cutlass-dsl`` only.

One subpackage per architecture provides the operations:

.. list-table::
   :header-rows: 1

   * - Subpackage
     - Dense operation
     - Block-scaled operation
   * - ``helpers.efc.dense_gemm.sm100`` (Blackwell)
     - ``DenseGemmEFC``
     - ``DenseGemmEFCBlockScaled`` (MXFP8, NVFP4)
   * - ``helpers.efc.dense_gemm.sm103`` (Blackwell Ultra)
     - the ``sm100`` one
     - ``DenseGemmEFCBlockScaledSm103`` (MXFP8, and NVFP4 with the faster
       Blackwell Ultra instruction); the ``sm100`` one runs too
   * - ``helpers.efc.dense_gemm.sm120`` (Blackwell RTX)
     - ``DenseGemmEFCSm120``
     - ``DenseGemmEFCBlockScaledSm120`` (MXFP8, NVFP4)
   * - ``helpers.efc.dense_gemm.sm107`` (Rubin)
     - ``DenseGemmEFCSm107``
     - ``DenseGemmEFCBlockScaledSm107`` (MXFP8)

The block-scaled operations take ``A`` and ``B`` with their scale factors as
extra mainloop inputs, passed right after ``A`` and ``B``: fp8 with one E8M0
scale per 32 K elements (MXFP8), or fp4 with one E4M3 scale per 16 K elements
(NVFP4; multiply by its global scales in the epilogue).  The epilogue sees the
dequantized accumulator, so everything below applies to them unchanged.

An epilogue can also write NVFP4 and MXFP8, with scale factors that it computes:

.. code-block:: python

   def epilogue(efc_config, D, SFD, alpha, norm):
       D.store(efc_config.accum() * alpha, scales=SFD, norm_constant=norm)

``D`` is an fp4 or fp8 (E4M3) tensor with contiguous rows, and ``SFD`` a flat buffer in
the layout of the operands' scale factors, so the pair can be an operand of the
next GEMM. An element's value is ``code * scale / norm``. ``N`` must be a multiple
of 16 (NVFP4) or 32 (MXFP8).

Writing an Epilogue Function
----------------------------

An EFC epilogue is a Python function whose first parameter is named
``efc_config``. Every other parameter is a *supplemental* argument: a tensor
the epilogue reads or writes, or a scalar. The parameter names identify the
arguments throughout compilation and execution, and the arguments are later
passed to ``compile`` and to the compiled kernel in the same order.

.. code-block:: python

   def epilogue(efc_config, C, D, alpha, beta, X, x_factor, Y):
       # Store the accumulator A x B as is to Y.
       Y.store(efc_config.accum())
       # D = relu(acc * alpha + C * beta) + X * x_factor
       result = (
           efc_config.relu(efc_config.accum() * alpha + C.load() * beta)
           + X.load() * x_factor
       )
       D.store(result)

Inside the function:

- ``efc_config.accum()`` is the accumulator tile, the result of ``A x B``.
- ``tensor.load()`` reads a supplemental tensor and ``tensor.store(value)``
  writes one. Whether a tensor is an input, an output or both follows from
  these calls; nothing is declared up front.
- Scalars, Python numbers or ``cutlass.Numeric`` values, are used as they are.
- The operators ``+``, ``-``, ``*`` and ``/`` act element-wise, and
  ``efc_config`` provides the built-in activations ``identity``, ``relu``,
  ``leaky_relu(x, slope)``, ``tanh``, ``sigmoid``, ``silu``, ``hardswish`` and
  ``gelu``.

The function is invoked several times with different implementations of
``efc_config``: at compile time to discover how each parameter is used, while
the device code of the kernel is generated, and optionally on CPU tensors to
compute a PyTorch reference. It therefore has to be pure: no side effects and
no branching on element values. An epilogue that writes nothing, through
neither ``store`` nor ``reduce``, is rejected.

Wiring the Epilogue into a GEMM
-------------------------------

The operation takes the MMA settings of the kernel and the epilogue function,
and compiles against the actual tensors:

.. code-block:: python

   import cutlass
   from helpers.efc.dense_gemm.sm100 import DenseGemmEFC

   cluster_shape_mn = (2, 1)
   gemm = DenseGemmEFC(
       acc_dtype=cutlass.Float32,
       epi_dtype=cutlass.Float32,
       use_2cta_instrs=True,
       mma_tiler_mn=(128, 128),
       cluster_shape_mn=cluster_shape_mn,
       epilogue_function_configuration=epilogue,
   )

   # Raises ValueError when the tensors do not fit this configuration.
   gemm.check_implementable(a_tensor, b_tensor, d_tensor)

   max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(
       cluster_shape_mn[0] * cluster_shape_mn[1]
   )

   # The supplemental arguments follow the order of the epilogue parameters.
   compiled_gemm = gemm.compile(
       a_tensor, b_tensor, max_active_clusters, stream,
       c_tensor, d_tensor, alpha, beta, x_tensor, x_factor, y_tensor,
       options="--opt-level=3",
   )
   compiled_gemm(
       a_tensor, b_tensor, stream,
       c_tensor, d_tensor, alpha, beta, x_tensor, x_factor, y_tensor,
   )

``compile`` runs the parameter analysis of the epilogue and then
``cute.compile``, to which it forwards the ``options`` string; the result is
called with the same arguments minus ``max_active_clusters``. ``epi_dtype`` is
the type the epilogue computes in; each written tensor converts to its own
type on store.

``A`` is ``(M, K, L)``, ``B`` is ``(N, K, L)`` and the supplemental tensors
are ``(M, N, L)`` unless remapped as described below, with ``L`` the batch
mode; they share the output's major mode and their contiguous mode is 16-byte
aligned. They are ordinary ``cute.Tensor`` objects, for instance built from
PyTorch tensors with ``cute.runtime.from_dlpack`` (see
:doc:`framework_integration`) or, as the examples do, with
``cutlass.torch.cute_tensor_like(t, dtype, is_dynamic_layout=True, assumed_align=16)``.
A 0-d tensor keeps a static layout (``is_dynamic_layout=False``). ``stream``
is a ``cuda.CUstream``.

The same epilogue evaluates on CPU with PyTorch, which gives a reference to
compare the kernel's outputs against:

.. code-block:: python

   gemm.evaluate_on_cpu(
       a_torch, b_torch, epi_dtype,
       c_torch, d_torch, alpha, beta, x_torch, x_factor, y_torch,
   )

Broadcasting and Transposing with ``remap_modes``
-------------------------------------------------

A supplemental tensor need not be ``(M, N, L)``. ``tensor.remap_modes[...]``
gives, for each mode of the output, the mode of the source tensor that
supplies it: an integer selects a source mode and ``:`` broadcasts along that
output mode.

.. code-block:: python

   def epilogue(efc_config, C, D, alpha, beta, X, x_factor, Y):
       # Y is (N, M, L), transposed relative to the output: read-modify-write.
       Y.remap_modes[1, 0, 2].store(
           efc_config.accum() + Y.remap_modes[1, 0, 2].load()
       )
       # C is (N, L): broadcast along M.  X is (M, L): broadcast along N.
       # x_factor is a 0-d tensor: broadcast to the whole output.
       result = (
           efc_config.relu(
               efc_config.accum() * alpha
               + C.remap_modes[:, 0, 1].load() * beta
           )
           + X.remap_modes[0, :, 1].load()
           * x_factor.remap_modes[:, :, :].load()
       )
       D.store(result)

The subscript has one entry per output mode and at most as many integers as
the source has modes, so a size-1 source mode can be left out. The same
``remap_modes[...]`` view may be both loaded and stored, and repeating the
subscript returns the same view. An all-``:`` subscript on a 0-d tensor passes
the value to the kernel as a scalar.

Reductions
----------

``reduce(value, op=...)`` on a remapped view folds ``value`` along the ``:``
modes of the subscript and combines the result into the destination with
atomic operations. An all-``:`` subscript yields a single element; keeping one
mode yields a vector with one entry per kept index.

.. code-block:: python

   def epilogue(efc_config, D, sum_sq, col_sum):
       acc = efc_config.accum()
       D.store(acc)
       # sum_sq += sum(acc * acc) over the whole output.
       sum_sq.remap_modes[:, :, :].reduce(acc * acc, op=efc_config.ADD)
       # col_sum[n] += sum over m and l of acc[m, n, l].
       col_sum.remap_modes[:, 0, :].reduce(acc, op=efc_config.ADD)

``efc_config.ADD``, ``MAX`` and ``MIN`` are the supported operators, aliases
of the ``cute.ReductionOp`` members. The destination has a 32-bit type, and
the kernel combines on top of its existing content rather than clearing it:
the caller fills it with the operator's identity for a fresh reduction, or
leaves a running total in place to accumulate across launches.

Gated Activations on a Single GEMM
----------------------------------

A gated linear unit (SwiGLU, GeGLU, ReGLU) multiplies an *up* projection by
the activation of a *gate* projection. With the two projections interleaved
along N in ``B``, column ``2j`` being the gate and column ``2j + 1`` the up
projection of output column ``j``, one GEMM computes both and the epilogue
pairs them:

.. code-block:: python

   def swiglu_epilogue(efc_config, D):
       D.store(efc_config.swiglu())

   def scaled_swiglu_epilogue(efc_config, D, alpha):
       gate, up = efc_config.accum_split(2)
       D.store(up * efc_config.silu(gate) * alpha)

``efc_config.accum_split(n)`` returns ``n`` parts, part ``i`` holding the
accumulator columns whose index is ``i`` modulo ``n``; a tensor written from a
part is ``n`` times narrower along N than the GEMM. ``swiglu()``, ``geglu()``,
``reglu()`` and ``gated(name)``, for any built-in activation, are the two-way
shorthands for ``up * activation(gate)``. A part combines with another part or
with a scalar, not with a loaded full-width tensor.

``accum_split(n, value)`` splits ``value`` instead, for example the accumulator
times a scale per column.

``accum_join(*parts)`` puts the parts next to each other again: the result has
the full width and combines with every other full-width value.

Tables That Repeat Along N
--------------------------

``load(repeat=True)`` reads column ``n % P`` of a tensor whose own extent along N
is ``P``. The table exists once in memory, whatever the output's N is. With the
split and the join, this multiplies each pair of columns, as a complex number, by
a factor that depends on the row and on the position in a period:

.. code-block:: python

   def rotate_pairs(efc_config, D, table):    # table: (M, P), cos and sin in turn
       a, b = efc_config.accum_split(2)
       cos, sin = efc_config.accum_split(2, table.load(repeat=True))
       D.store(efc_config.accum_join(a * cos - b * sin, a * sin + b * cos))

A vector repeats after any number of columns:
``scales.remap_modes[:, 0, :].load(repeat=True)``. The period of a matrix must be a
multiple of the columns that the kernel loads at a time, between 16 and 128
depending on the tile and on the types of the tensors; an MMA tile with 128 rows on two CTAs
needs a multiple of the tile's N. A call with another period raises an error.

Statistics of Groups of Columns
-------------------------------

``group_reduce(value, group)`` gives every element the sum of ``value`` over its
group: ``group`` adjacent columns of one row, the first group starting at column 0.
``op=efc_config.MAX`` and ``MIN`` are the other operators. Columns that the output does
not have do not count, so a last, shorter group has fewer terms. This scales every
group of 128 columns to a mean square of one:

.. code-block:: python

   def normalize(efc_config, D, eps):
       x = efc_config.accum()
       mean = efc_config.group_reduce(x * x, 128) / 128.0
       D.store(x * efc_config.rsqrt(mean + eps))

A group must divide the N of the MMA tile, and it either fits the columns that the
kernel computes at a time or is a multiple of them. In the second case the kernel
runs the epilogue up to the statistic twice, and the reduced value must not depend
on another statistic or on a tensor loaded through ``TMA`` or ``ASYNC_GMEM_LOAD``,
the default for matrices. Every CTA needs 128 rows of the MMA tile, and
the outputs contiguous rows. Statistics run on Blackwell data center GPUs only.

``column_index()`` is the output column of each element, for a condition or a
schedule along N. It needs ``epi_dtype=cutlass.Float32``:

.. code-block:: python

   is_left = efc_config.column_index() < limit
   D.store(efc_config.where(is_left, y, x))

``where`` computes both values for every column. ``piecewise(limits, *functions)``
runs one function per range of columns, and an MMA tile does the work and the
loads of its own range only:

.. code-block:: python

   # silu before column 4096, C added from column 6144, nothing in between
   D.store(
       efc_config.piecewise(
           (4096, 6144),
           lambda: efc_config.silu(x),
           lambda: x,
           lambda: x + C.load(),
       )
   )

The limits are constants and multiples of the MMA tile's N. The functions
return a value each, and must not store, reduce, or change anything outside.

Per-Tensor Data Transport
-------------------------

By default each supplemental tensor moves between global memory and the
kernel through TMA, staged in shared memory. TMA imposes alignment, vector
width and layout constraints that some tensors cannot meet, so ``load`` and
``store`` accept ``via=`` to pick another path per tensor:

.. list-table::
   :header-rows: 1

   * - ``Transport`` member
     - Direction
     - Path
   * - ``TMA`` (default)
     - read and write
     - TMA bulk-tensor copy through shared memory
   * - ``TILE_GMEM_LOAD`` (default for vectors)
     - read
     - copy of a vector broadcast along M or N, once per output tile, to
       shared memory; every subtile reads it from there
   * - ``SYNC_GMEM_LOAD``
     - read
     - per-thread copy from global memory straight into registers
   * - ``SYNC_GMEM_STORE``
     - write
     - per-thread copy from registers straight to global memory
   * - ``ASYNC_GMEM_LOAD``
     - read
     - per-thread ``cp.async`` copy through shared memory

.. code-block:: python

   from helpers.efc import Transport

   def epilogue(efc_config, bias, D):
       v = efc_config.accum() + bias.load(via=Transport.SYNC_GMEM_LOAD)
       D.store(v, via=Transport.SYNC_GMEM_STORE)

The members are also reachable as ``efc_config.SYNC_GMEM_LOAD`` and so on. An
optional ``num_bits_per_copy=`` sets the width of each copy; by default the
widest width the fragment's alignment allows is used, up to 256 bits. ``TMA``
and ``TILE_GMEM_LOAD`` do not take it. A tensor uses the same ``via`` on every access.

Constraints
-----------

- ``A`` and ``B`` share a type among ``Float16``, ``BFloat16``, ``TFloat32``,
  ``Int8``, ``Uint8``, ``Float8E4M3FN`` and ``Float8E5M2``. ``Float32``
  accumulates any of the floating-point types, ``Float16`` accumulates
  ``Float16`` and the fp8 types, and ``Int32`` accumulates the integer types.
  The block-scaled operations take the fp8 types, or on Blackwell
  ``Float4E2M1FN`` contiguous along K, and accumulate in ``Float32``.
- The MMA tiler M is 64 or 128 with one-CTA instructions and 128 or 256 with
  two-CTA instructions (``use_2cta_instrs``); the tiler N is a multiple of 32
  up to 256; the cluster shape has power-of-two sides, at most 16 CTAs, and an
  even M side with two-CTA instructions. The block-scaled operations use the
  block-scaled instruction's M, a tiler N of 64, 128, 192 or 256, and cluster
  sides of at most 4.
- The Blackwell RTX operations take the 16-bit and 8-bit floating-point types
  and ``Float4E2M1FN``, one for both operands, contiguous along K, and accumulate
  in ``Float32``. The MMA tiler is (128, 128) or (128, 64), with one-CTA
  instructions and no cluster. Take (128, 64) when the output has fewer tiles of
  (128, 128) than the GPU has SMs: more SMs work. Otherwise it is slower.
- ``accum_split(n)`` needs an output N that is a multiple of ``n``, and splits a
  value once. Where several lanes hold one part (an MMA tiler M of 64 per CTA),
  that part cannot be reduced.
- ``group_reduce`` takes one group size per epilogue, and needs an MMA tile with 128
  rows per CTA and contiguous output rows.
- ``piecewise`` is used once per epilogue. If every range loads a matrix, each
  tile loads the matrices of all ranges.
- A tensor loaded with ``repeat=True`` uses the default transport and is not
  accessed in another way in the same epilogue.
- A block-scaled output uses TMA and is not remapped or written from
  ``accum_split`` parts. On Blackwell data center GPUs an fp4 output needs an
  MMA tiler M of 128 or 256.
- ``check_implementable`` reports a configuration the tensors cannot use
  before any compilation.

Debugging
---------

Setting ``CUTE_DSL_EFC_LOG_LEVEL`` to ``INFO`` or ``DEBUG`` logs the parameter
analysis, the tensor layouts and the shared-memory budget of every step:

.. code-block:: bash

   CUTE_DSL_EFC_LOG_LEVEL=DEBUG python custom_epilogue_dense_gemm.py --mnkl 256,256,512,1

Examples and Further Reading
----------------------------

The ``efc/`` directory of the Blackwell |DSL| examples holds complete programs,
each with a CPU reference check:

- `custom_epilogue_dense_gemm.py <https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/efc/custom_epilogue_dense_gemm.py>`__:
  two read tensors, two written tensors and three scalars in one epilogue.
- `activation_custom_epilogue_dense_gemm.py <https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/efc/activation_custom_epilogue_dense_gemm.py>`__:
  a scaled residual epilogue with the activation chosen by name among the
  eight built-ins.
- `broadcast_custom_epilogue_dense_gemm.py <https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/efc/broadcast_custom_epilogue_dense_gemm.py>`__:
  broadcasts along M, along N and to the whole output, and a transposed output
  read-modify-written in place.
- `scalar_reduction_dense_gemm.py <https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/efc/scalar_reduction_dense_gemm.py>`__:
  a sum of squares folded across all tiles with ``reduce``.
- `normalize_rotate_dense_gemm.py <https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/efc/normalize_rotate_dense_gemm.py>`__:
  an FP8 GEMM whose epilogue normalizes each attention head and applies the rotary
  embedding, from general blocks.
- `nvfp4_dense_gemm.py <https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/efc/nvfp4_dense_gemm.py>`__:
  two NVFP4 GEMMs in a row on B200, B300 or Blackwell RTX, the first one with an
  NVFP4 output.
- `synthetic_custom_epilogue_dense_gemm.py <https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/efc/synthetic_custom_epilogue_dense_gemm.py>`__:
  an epilogue generated over a configurable number of tensors with
  ``create_named_epilogue``.

The framework's design notes,
`DESIGN.md <https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/helpers/efc/DESIGN.md>`__,
describe the three-phase execution model, the warp-specialized pipeline the
epilogue plugs into, and the device mechanisms behind ``remap_modes``,
``reduce`` and ``accum_split``.
