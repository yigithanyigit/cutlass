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

"""Signals between the two CTAs of a paired MMA that guard their tensor memory.

PTX gives an mbarrier arrive and its wait the scope of one CTA unless told otherwise, so
the pipeline's own calls do not order the TMEM accesses of one CTA with those of the
other.  Here both have cluster scope.  They are relaxed because they guard no other
memory: ``tcgen05.fence`` orders the TMEM accesses around them.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as prims


def fence_tmem_reads():
    """Order the TMEM reads of this lane before a barrier among lanes that follows."""
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)


def fence_tmem_after_wait():
    """Order the wait before this against the TMEM accesses of this lane that follow."""
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)


def signal_cta(barrier, cta_rank):
    """Arrive on ``barrier`` in the shared memory of any CTA of the cluster."""
    prims.mbarrier_arrive(
        prims.mapa(barrier, cta_rank),
        count=1,
        scope=prims.MemScope.CLUSTER,
        relaxed=True,
    )


@cute.jit
def wait_for_ctas(barrier, phase):
    """Wait until the CTAs that signal ``barrier`` have read their TMEM."""
    while not prims.mbarrier_try_wait_parity(
        barrier,
        phase,
        scope=prims.MBarrierScope.CLUSTER,
        order=prims.MemOrder.RELAXED,
    ):
        pass
    fence_tmem_after_wait()


@cute.jit
def drain(pipeline, state):
    """The pipeline's ``producer_tail`` for the CTA that waits: it must not exit while the
    other one can still signal its shared memory."""
    for _ in cutlass.range_constexpr(pipeline.num_stages - 1):
        state.advance()
    wait_for_ctas(
        pipeline.sync_object_empty.get_barrier(state.index),
        state.phase,
    )


def free_tmem(tmem_ptr, num_columns, barrier, cta_rank, arch):
    """Free the TMEM of both CTAs once both have read it.  Every lane of one warp of
    each CTA calls this."""
    signal_cta(barrier, cta_rank ^ 1)
    wait_for_ctas(barrier, 0)
    cute.arch.dealloc_tmem(tmem_ptr, num_columns, is_two_cta=True, arch=arch)
