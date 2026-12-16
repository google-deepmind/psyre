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
    Timing,
    UNREADY,
    prepare_buffer,
    prepare_merge,
    prepare_shift_reg,
    prepare_when,
    prepare_whennot,
    psyre_loop,
    pull,
    pull_all,
    pull_unready,
    register_primitives,
)
from psyre.common_primitives import (  # pylint: disable=unused-import
    auto,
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

# pylint: enable=g-importing-member,g-multiple-import

__all__ = (
    'auto',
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
  if (cond := c_stream.try_pull_ready()) is UNREADY:
    cond = await pull_unready(c_stream, 'when()')
  if cond if selector is None else selector(cond):
    if (val := i_stream.try_pull_ready()) is UNREADY:
      val = await pull_unready(i_stream, 'when()')
    o_stream.push(val)
  else:
    i_stream.skip()


@psyre_loop(prepare=prepare_whennot)
async def whennot(o_stream, c_stream, i_stream):
  """Downsamples an input stream when the condition stream is false."""
  if (cond := c_stream.try_pull_ready()) is UNREADY:
    cond = await pull_unready(c_stream, 'whennot()')
  if not cond:
    if (val := i_stream.try_pull_ready()) is UNREADY:
      val = await pull_unready(i_stream, 'whennot()')
    o_stream.push(val)
  else:
    i_stream.skip()


@psyre_loop(prepare=prepare_merge)
async def merge(o_stream, s_stream, *arm_streams, lookup):
  """Merges complementary streams according to a selector stream."""
  if (tag := s_stream.try_pull_ready()) is UNREADY:
    tag = await pull_unready(s_stream, 'merge()')
  arm = arm_streams[(0 if tag else 1) if lookup.is_boolean else lookup(tag)]
  if (val := arm.try_pull_ready()) is UNREADY:
    val = await pull_unready(arm, 'merge()')
  o_stream.push(val)


@psyre_loop(prepare=prepare_buffer, stateful=True)
def buffer(
    o_stream, i_stream, i_p_stream, o_p_stream, *, size=1, ordering='legacy'
):
  """Bounded lossless FIFO buffer supporting `legacy`, `moore`, and `mealy`."""
  return buffer_step(
      o_stream,
      i_stream,
      i_p_stream,
      o_p_stream,
      size=size,
      ordering=ordering,
      emit_absent=False,
  )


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
  while True:
    if (yield):
      buf = collections.deque((Absent,) * stages)
    out = buf.popleft()
    if out is not Absent:
      o_stream.push(out)
    if present_stream is None:
      buf.append(await pull(i_stream))
    else:
      val, pres = await pull_all(i_stream, present_stream)
      buf.append(val if pres else Absent)


register_primitives(Timing.ASYNC, sys.modules[__name__])
