# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Synchronous (Lustre-style) length-preserving Psyre node primitives.

Implements the 5 timing-specific `Absent`-propagating synchronous kernels
(`when`, `whennot`, `merge`, `buffer`, `shift_reg`) and re-exports the 19
timing-independent kernels from `psyre.common_primitives` (Halbwachs et al.,
*Proc. IEEE* 1991; Caspi & Pouzet, *ICFP* 1996; Hamon & Pouzet, *PPDP* 2000;
Potop-Butucaru, Cohen, Plotkin & Pompougnac, 2023, arXiv:2311.16977).
"""

import collections
from collections.abc import AsyncGenerator
import sys
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    Absent,
    Timing,
    prepare_buffer,
    prepare_merge,
    prepare_shift_reg,
    prepare_when,
    prepare_whennot,
    psyre_loop,
    pull,
    register_primitives,
)
# Re-export timing-independent primitives so `register_primitives(Timing.SYNC,
# ...)` exposes them alongside the 5 SYNC-specific kernels.
from psyre.common_primitives import (  # pylint: disable=unused-import
    buffer_step,
    counter,
    current,
    fby,
    fby_step,
    fby_step_1,
    ifthenelse,
    is_,
    is_not,
    morph,
    pack_stream,
    post,
    pre,
    prefix_sum,
    scan,
    switch,
    to_bool,
    to_float,
    to_int,
    unpack_stream,
)
from psyre.stream import StreamPort

# pylint: enable=g-importing-member,g-multiple-import

__all__ = (
    'buffer',
    'counter',
    'current',
    'fby',
    'fby_step',
    'fby_step_1',
    'ifthenelse',
    'is_',
    'is_not',
    'merge',
    'morph',
    'pack_stream',
    'post',
    'pre',
    'prefix_sum',
    'scan',
    'shift_reg',
    'switch',
    'to_bool',
    'to_float',
    'to_int',
    'unpack_stream',
    'when',
    'whennot',
)


@psyre_loop(prepare=prepare_when)
async def when(o_stream, c_stream, i_stream, *, selector=None):
  """Downsamples an input stream, emitting Absent when condition fails."""
  cond = await pull(c_stream)
  if cond is Absent:
    o_stream.push(Absent)
    i_stream.skip_absent()
  elif bool(cond) if selector is None else selector(cond):
    o_stream.push(await pull(i_stream))
  else:
    o_stream.push(Absent)
    i_stream.skip()


@psyre_loop(prepare=prepare_whennot)
async def whennot(o_stream, c_stream, i_stream):
  """Downsamples an input stream, emitting Absent when condition is true."""
  cond = await pull(c_stream)
  if cond is Absent:
    o_stream.push(Absent)
    i_stream.skip_absent()
  elif not cond:
    o_stream.push(await pull(i_stream))
  else:
    o_stream.push(Absent)
    i_stream.skip()


@psyre_loop(prepare=prepare_merge)
async def merge(o_stream, s_stream, *arm_streams, lookup):
  """Merges synchronous streams according to a selector stream."""
  tag = await pull(s_stream)
  sel = None if tag is Absent else lookup(tag)
  o_stream.push(Absent if sel is None else await pull(arm_streams[sel]))
  for idx, arm_stream in enumerate(arm_streams):
    if idx != sel:
      arm_stream.skip_absent()


@psyre_loop(prepare=prepare_buffer, stateful=True)
def buffer(
    o_stream, i_stream, i_p_stream, o_p_stream, *, size=1, ordering='legacy'
):
  """Length-preserving bounded FIFO buffer emitting `Absent` when not reading.

  Stage-1 code calls `psyre.buffer(i_stream, i_p_stream, o_p_stream, size=1)`
  returning `o_stream`; like all `@psyre_loop` Stage-2 kernels, `o_stream` is
  passed first by `Scheduler`.

  Ordering modes:
    * `'legacy'` (default): enqueues before dequeuing (raises `BufferError` on
      simultaneous write+read when full; instantaneous pass-through when empty).
    * `'moore'`: dequeues before enqueuing so simultaneous write+read on a full
      `size`-slot buffer succeeds cleanly and output never depends
      instantaneously on input (strictly causal).
    * `'mealy'`: bypasses instantaneously when empty (`count == 0`), and
      dequeues before enqueuing when non-empty so peak occupancy `L` fits in
      `size = L` even on simultaneous write+read.
  """
  return buffer_step(
      o_stream, i_stream, i_p_stream, o_p_stream, size=size, ordering=ordering
  )


@psyre_loop(prepare=prepare_shift_reg)
async def shift_reg(
    o_stream: StreamPort,
    i_stream: StreamPort,
    *,
    stages: int = 1,
) -> AsyncGenerator[None, Any]:
  """Cycle-breaking `stages`-slot shift register preserving `Absent` slots.

  On its active execution clock (typically `base`), shifts raw
  `(value | Absent)` slots through a `stages`-deep FIFO initialized to `Absent`
  and flushed back to `Absent` on reset.
  """
  if stages == 0:
    while True:
      start = yield
      if start is Absent:
        i_stream.skip_absent()
        o_stream.push(Absent)
        continue
      o_stream.push(await pull(i_stream))
  buf: collections.deque[Any] = collections.deque((Absent,) * stages)
  while True:
    start = yield
    if start is Absent:
      o_stream.push(Absent)
      i_stream.skip_absent()
      continue
    if start:
      buf = collections.deque((Absent,) * stages)
    o_stream.push(buf.popleft())
    buf.append(await pull(i_stream))


register_primitives(Timing.SYNC, sys.modules[__name__])
