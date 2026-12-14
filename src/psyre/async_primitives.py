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
"""Asynchronous (Kahn-style) Psyre node primitives.

Implements deterministic asynchronous Kahn Process Network (KPN) node kernels
without `Absent` tokens (Kahn, *IFIP* 1974; Kahn & MacQueen, *IFIP* 1977). On
well-clocked lowered graphs (`psyre.clock` + `builder.lower_resets`), outputs
agree with `psyre.sync_primitives` after eliding `Absent`/`Bottom` sentinels.
"""

import collections
import sys

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    Absent,
    RingBuffer,
    Timing,
    prepare_buffer,
    prepare_merge,
    prepare_shift_reg,
    prepare_when,
    prepare_whennot,
    psyre_loop,
    pull,
    pull_all,
    register_primitives,
)
from psyre.common_primitives import (
    ifthenelse,
    is_,
    is_not,
    pack_stream,
    to_bool,
    to_float,
    to_int,
    unpack_stream,
)
# Re-export stateful/switch kernels shared with synchronous semantics: `ASYNC`
# streams never emit `Absent`, so every `is Absent` check in these
# `sync_primitives` kernels is a never-taken pointer-identity compare. Under
# `ASYNC`, `lower_resets` lifts any strictly slower `current` data input via
# nested `merge` + presence gating before Stage-2 execution.
from psyre.sync_primitives import (
    counter,
    current,
    fby,
    fby_step,
    fby_step_1,
    morph,
    post,
    pre,
    prefix_sum,
    scan,
    switch,
)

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
  """Downsamples an input stream when the condition stream matches."""
  cond = await pull(c_stream)
  if bool(cond) if selector is None else selector(cond):
    o_stream.push(await pull(i_stream))
  else:
    i_stream.skip()


@psyre_loop(prepare=prepare_whennot)
async def whennot(o_stream, c_stream, i_stream):
  """Downsamples an input stream when the condition stream is false."""
  cond = await pull(c_stream)
  if not cond:
    o_stream.push(await pull(i_stream))
  else:
    i_stream.skip()


@psyre_loop(prepare=prepare_merge)
async def merge(o_stream, s_stream, *arm_streams, lookup):
  """Merges complementary streams according to a selector stream."""
  tag = await pull(s_stream)
  o_stream.push(await pull(arm_streams[lookup(tag)]))


@psyre_loop(prepare=prepare_buffer)
async def buffer(
    o_stream, i_stream, i_p_stream, o_p_stream, *, size=1, ordering='legacy'
):
  """Bounded lossless FIFO buffer supporting `legacy`, `moore`, and `mealy`."""
  buf = RingBuffer(size)
  while True:
    if (yield):
      buf = RingBuffer(size)
    write_p, read_p = await pull_all(i_p_stream, o_p_stream)
    do_write, do_read = bool(write_p), bool(read_p)
    if ordering == 'mealy' and do_write and do_read and buf.is_empty:
      o_stream.push(await pull(i_stream))
    elif ordering in ('moore', 'mealy'):
      if do_read:
        o_stream.push(buf.dequeue())
      if do_write:
        buf.enqueue(await pull(i_stream))
    else:
      if do_write:
        buf.enqueue(await pull(i_stream))
      if do_read:
        o_stream.push(buf.dequeue())


@psyre_loop(prepare=prepare_shift_reg)
async def shift_reg(
    o_stream, i_stream, present_stream=None, *, stages: int = 1
):
  """`stages`-slot shift register under `Timing.ASYNC` (flushes on reset).

  Static clock checking (`psyre.clock`) enforces `delay(stages) >> clk(i)` on
  the output and requires activation/reset scopes on subclocked consumers, so
  eliding leading `Absent` slots preserves exact finite-horizon parity with
  `Timing.SYNC`. When `present_stream` is provided (inserted by
  `lower_resets()` for a base-clock `shift_reg` consuming a strictly subclocked
  input under `Timing.ASYNC`), pulls `(val, present)` each base tick and shifts
  `val` when `present` is truthy or `Absent` otherwise.
  """
  if stages == 0:
    while True:
      yield
      o_stream.push(await pull(i_stream))
  buf = collections.deque((Absent,) * stages)
  if present_stream is None:
    while True:
      if (yield):
        buf = collections.deque((Absent,) * stages)
      out = buf.popleft()
      if out is not Absent:
        o_stream.push(out)
      buf.append(await pull(i_stream))
  while True:
    if (yield):
      buf = collections.deque((Absent,) * stages)
    out = buf.popleft()
    if out is not Absent:
      o_stream.push(out)
    val, pres = await pull_all(i_stream, present_stream)
    buf.append(val if pres else Absent)


register_primitives(Timing.ASYNC, sys.modules[__name__])
