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
"""Synchronous primitives whose step function differs under `Domain.SCOTT`.

Registered for `Timing.SYNC` in `Domain.SCOTT` only: a primitive defined here
replaces the one of `psyre.sync_primitives` in that domain, and every other
primitive is taken from `psyre.sync_primitives`. Under `Domain.KAHN` nothing
here is used.
"""

import sys

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    Absent,
    Domain,
    Timing,
    nth_active_tick,
    prepare_post,
    psyre_loop,
    pull,
    register_domain_primitives,
)

# pylint: enable=g-importing-member,g-multiple-import

__all__ = ('post',)


@psyre_loop(prepare=prepare_post, any_order=True)
async def post(o_stream, i_stream, *, n: int = 1):
  """Post node computing each tick on its own.

  At an active tick k, emits the value of `i_stream` at the `n`-th tick after
  k at which the node is active, given by `nth_active_tick`; at an inactive
  tick, `Absent`. The node is active where its input is present, so the value
  is the `n`-th present value of the input after k, as under `Domain.KAHN`.
  It reads the input at that one tick only, never at k nor at the ticks it
  skips. A tick at or past the horizon is never known, so the node has no
  value at a tick whose `n`-th next active tick lies there.

  It calls `nth_active_tick`, and is registered for `Domain.SCOTT` only.
  """
  if (yield) is Absent:
    o_stream.push(Absent)
    return
  i_stream.index = await nth_active_tick(o_stream, n)
  o_stream.push(await pull(i_stream))


register_domain_primitives(Timing.SYNC, Domain.SCOTT, sys.modules[__name__])
