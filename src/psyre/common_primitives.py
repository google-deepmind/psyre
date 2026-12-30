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
"""Timing-independent Psyre stream primitives shared by SYNC and ASYNC.

Defines all stateless `@psyre_comb` / PyTree-packing primitives, `RingBuffer`,
`buffer_step`, the stateful / same-clock kernels (`auto`, `switch`, `fby`,
`pre`, `morph`, `current`, `counter`, `prefix_sum`, `scan`, `post`) shared
verbatim across `Timing.SYNC` (`psyre.sync_primitives`) and `Timing.ASYNC`
(`psyre.async_primitives`), and Stage-1 PyTree/structural combinators
(`fby_pytree`, `mux_pytree`, `tree_reduce`). Under `Timing.ASYNC`, streams
never emit `Absent`, so every `is Absent` check in the shared stateful kernels
is a never-taken pointer-identity check.
"""

import collections
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    Absent,
    Bottom,
    Thunk,
    UNREADY,
    UNSET,
    emit_comb_node,
    fby as _dispatch_fby,
    force_thunk,
    is_thunk,
    make_comb_step_func,
    mark_builtin_scalar_op,
    prepare_auto,
    prepare_counter,
    prepare_current,
    prepare_fby,
    prepare_iterated_n,
    prepare_morph,
    prepare_post,
    prepare_pre,
    prepare_prefix_sum,
    prepare_scan,
    prepare_switch,
    psyre_comb,
    psyre_loop,
    psyre_sequ,
    pull,
    pull_all,
    pull_unready,
    reject_sentinel,
    require_builder,
    wait_horizon,
)
from psyre.payload import (
    DynamicSlot,
    PyTreeSpec,
    compile_pytree_spec,
    is_int_ge,
    is_stream_obj,
    validate_positive_int,
)
from psyre.stream import Stream, StreamPort, resolve_stream, wrap_const_literals

# pylint: enable=g-importing-member,g-multiple-import

__all__ = (
    'RingBuffer',
    'auto',
    'buffer_step',
    'counter',
    'current',
    'fby',
    'fby_step',
    'fby_step_1',
    'ifthenelse',
    'is_',
    'is_not',
    'make_when_kernel',
    'morph',
    'pack_stream',
    'post',
    'pre',
    'prefix_sum',
    'scan',
    'shift_step',
    'switch',
    'to_bool',
    'to_float',
    'to_int',
    'unpack_stream',
)


@psyre_loop(prepare=prepare_auto, stateful=True)
def auto(o_stream, i_stream, **kwargs):
  """Stage-1 clock-adapting buffer authorization site (lowered before Stage 2)."""
  del o_stream, i_stream, kwargs
  raise RuntimeError(
      'auto() nodes must be lowered via lower_buffers() before Stage-2 '
      'execution.'
  )


@psyre_comb(prepare=wrap_const_literals, static_literals=False)
def ifthenelse(c, t, f):
  """Length-preserving strictly scalar multiplexer (`t if c else f`).

  Evaluates `c` as a Python scalar truth value. For elementwise selection over
  NumPy or JAX boolean arrays, use `np.where`, `jnp.where`, or `jax.lax.select`
  instead.
  """
  return t if c else f


@psyre_comb(prepare=wrap_const_literals, static_literals=False)
def is_(a, b):
  """Pointwise object-identity test (`a is b`)."""
  return a is b


@psyre_comb(prepare=wrap_const_literals, static_literals=False)
def is_not(a, b):
  """Pointwise negated object-identity test (`a is not b`)."""
  return a is not b


@psyre_comb(prepare=wrap_const_literals, static_literals=False)
def to_float(x):
  """Pointwise scalar conversion to Python `float` (`float(x)`)."""
  return float(x)


@psyre_comb(prepare=wrap_const_literals, static_literals=False)
def to_int(x):
  """Pointwise scalar conversion to Python `int` (`int(x)`)."""
  return int(x)


@psyre_comb(prepare=wrap_const_literals, static_literals=False)
def to_bool(x):
  """Pointwise scalar conversion to Python `bool` (`bool(x)`)."""
  return bool(x)


mark_builtin_scalar_op(is_)
mark_builtin_scalar_op(is_not)
mark_builtin_scalar_op(to_float)
mark_builtin_scalar_op(to_int)
mark_builtin_scalar_op(to_bool)


@psyre_comb(static_literals=True)
def pack_stream(tree):
  """Packs a tuple or PyTree of `Stream`s into a single `Stream`."""
  return tree


def _flatten_pytree(val: Any, *, tree_spec: PyTreeSpec) -> Any:
  leaves = tree_spec.flatten_up_to(val)
  return leaves[0] if len(leaves) == 1 else tuple(leaves)


_UNPACK_STEP_FUNC = make_comb_step_func(_flatten_pytree, name='unpack_stream')


def unpack_stream(stream: Any, spec: Any, *, name: str = '') -> Any:
  """Unpacks a `Stream` carrying a tuple or PyTree into projected `Stream`s."""
  if isinstance(spec, int):
    validate_positive_int(spec, 'unpack_stream spec')
    target = stream if is_thunk(stream) else resolve_stream(stream)
    return tuple(
        Stream.__getitem__(target, i, name=f'{name}[{i}]')
        if name
        else Stream.__getitem__(target, i)
        for i in range(spec)
    )
  tree_spec = (
      spec if isinstance(spec, PyTreeSpec) else compile_pytree_spec(spec)
  )
  if tree_spec.num_leaves == 0:
    resolve_stream(stream)
    return tree_spec.unflatten(())
  if isinstance(tree_spec.template, DynamicSlot):
    return resolve_stream(stream)
  target = stream if is_thunk(stream) else resolve_stream(stream)
  emitted = emit_comb_node(
      _UNPACK_STEP_FUNC,
      (target,),
      {'tree_spec': tree_spec},
      name=name or 'unpack_stream',
      nout=tree_spec.num_leaves,
  )
  leaves = (emitted,) if tree_spec.num_leaves == 1 else emitted
  return tree_spec.unflatten(leaves)


class RingBuffer:
  """Strict fixed-capacity ring buffer for `buffer_step`.

  Circular-slice invariant: live buffered items (`slot is not Bottom`) always
  occupy the contiguous modular range `[push_idx, pull_idx) mod size`, where
  `pull_idx` is the write (enqueue) cursor and `push_idx` is the read (dequeue)
  cursor. Storing `Bottom` in empty/drained slots separates an empty slot from a
  valid buffered `None` payload *and* distinguishes empty
  (`slots[push_idx] is Bottom`) from full (`slots[pull_idx] is not Bottom`) when
  `pull_idx == push_idx` without a separate occupancy counter.

  Under `ordering='legacy'` (the default for concrete 3-arg `buffer`),
  `buffer_step` writes (`enqueue`) from `i_stream` *before* reading (`dequeue`)
  to `o_stream` on each active tick, so simultaneous write and read passes
  through on a non-full buffer and raises `BufferError` on a full buffer. Under
  `ordering='moore'`, `dequeue` precedes `enqueue` (strictly delayed;
  simultaneous read/write on a full buffer succeeds, while simultaneous
  read/write on an empty buffer underflows). Under `ordering='mealy'`,
  simultaneous read/write bypasses directly when empty and otherwise dequeues
  before enqueuing (full-buffer simultaneous read/write succeeds). `enqueue()`
  rejects `Absent`/`Bottom` and raises `BufferError` on overflow; `dequeue()`
  resets the popped slot to `Bottom` and raises `BufferError` on underflow so
  `Bottom` never escapes the buffer. `pull`/`push` are compatibility aliases
  matching the stream-port perspective (pull from `i_stream` into the buffer;
  push from the buffer to `o_stream`).
  """

  __slots__ = ('size', 'slots', 'pull_idx', 'push_idx')

  def __init__(self, size: int = 1):
    if not is_int_ge(size, 1):
      raise ValueError(f'RingBuffer size must be >= 1, got {size!r}.')
    self.size: int = size
    self.slots: list[Any] = [Bottom] * size
    self.pull_idx: int = 0
    self.push_idx: int = 0

  def clear(self) -> None:
    """Resets all slots to `Bottom` and rewinds read/write cursors in place."""
    if not self.is_empty:
      for i in range(self.size):
        self.slots[i] = Bottom
    self.pull_idx = 0
    self.push_idx = 0

  @property
  def is_empty(self) -> bool:
    """Returns True when the ring buffer holds zero elements."""
    return self.slots[self.push_idx] is Bottom

  def enqueue(self, val: Any) -> None:
    """Writes `val` at `pull_idx` and advances `pull_idx`."""
    reject_sentinel(val, label='RingBuffer value')
    if self.slots[self.pull_idx] is not Bottom:
      raise BufferError(
          f'RingBuffer overflow: enqueue into occupied slot {self.pull_idx} '
          f'(size={self.size}).'
      )
    self.slots[self.pull_idx] = val
    self.pull_idx = (self.pull_idx + 1) % self.size

  def dequeue(self) -> Any:
    """Reads `push_idx`, resets it to `Bottom`, and advances `push_idx`."""
    val = self.slots[self.push_idx]
    if val is Bottom:
      raise BufferError(
          f'RingBuffer underflow: dequeue from empty slot {self.push_idx} '
          'before matching enqueue.'
      )
    self.slots[self.push_idx] = Bottom
    self.push_idx = (self.push_idx + 1) % self.size
    return val

  pull = enqueue
  push = dequeue


@psyre_loop(prepare=prepare_switch)
async def switch(o_stream, s_stream, *arm_streams, lookup):
  """Selects among same-clock streams using a selector stream."""
  vals = await pull_all(s_stream, *arm_streams)
  o_stream.push(
      Absent
      if any(val is Absent for val in vals)
      else vals[1 + lookup(vals[0])]
  )


async def buffer_step(
    o_stream: StreamPort,
    i_stream: StreamPort,
    i_p_stream: StreamPort,
    o_p_stream: StreamPort,
    *,
    size: int = 1,
    ordering: str = 'legacy',
    emit_absent: bool = True,
) -> AsyncGenerator[None, Any]:
  """Shared bounded FIFO kernel for `Timing.SYNC` and `Timing.ASYNC`."""
  buf = RingBuffer(size)
  while True:
    start = yield
    if emit_absent and start is Absent:
      i_stream.skip_absent()
      i_p_stream.skip_absent()
      o_p_stream.skip_absent()
      o_stream.push(Absent)
      continue
    write_p, read_p = await pull_all(i_p_stream, o_p_stream)
    if start:
      buf.clear()
    do_write = write_p is not Absent and bool(write_p)
    do_read = read_p is not Absent and bool(read_p)
    if ordering == 'mealy' and do_write and do_read and buf.is_empty:
      o_stream.push(await pull(i_stream))
    elif ordering in ('moore', 'mealy'):
      if do_read:
        o_stream.push(buf.dequeue())
      elif emit_absent:
        o_stream.push(Absent)
      if do_write:
        buf.enqueue(await pull(i_stream))
      elif emit_absent:
        i_stream.skip_absent()
    else:
      if do_write:
        buf.enqueue(await pull(i_stream))
      elif emit_absent:
        i_stream.skip_absent()
      if do_read:
        o_stream.push(buf.dequeue())
      elif emit_absent:
        o_stream.push(Absent)


def make_when_kernel(
    *,
    emit_absent: bool,
    invert: bool,
    name: str,
    doc: str,
    module: str = '',
) -> Callable[..., Any]:
  """Builds a direct `when` / `whennot` Stage-2 coroutine with no wrapper."""
  caller = f'{name}()'

  if invert:

    async def _step(o_stream, c_stream, i_stream):
      if (cond := c_stream.try_pull_ready()) is UNREADY:
        cond = await pull_unready(c_stream, caller)
      if emit_absent and cond is Absent:
        o_stream.push(Absent)
        i_stream.skip_absent()
        return
      if not cond:
        if (val := i_stream.try_pull_ready()) is UNREADY:
          val = await pull_unready(i_stream, caller)
        o_stream.push(val)
      else:
        if emit_absent:
          o_stream.push(Absent)
        i_stream.skip()

  else:

    async def _step(o_stream, c_stream, i_stream, *, selector=None):
      if (cond := c_stream.try_pull_ready()) is UNREADY:
        cond = await pull_unready(c_stream, caller)
      if emit_absent and cond is Absent:
        o_stream.push(Absent)
        i_stream.skip_absent()
        return
      if cond if selector is None else selector(cond):
        if (val := i_stream.try_pull_ready()) is UNREADY:
          val = await pull_unready(i_stream, caller)
        o_stream.push(val)
      else:
        if emit_absent:
          o_stream.push(Absent)
        i_stream.skip()

  _step.__name__ = name
  _step.__qualname__ = name
  _step.__doc__ = doc
  if module:
    _step.__module__ = module
  return _step


async def shift_step(
    o_stream: StreamPort,
    i_stream: StreamPort,
    present_stream: StreamPort | None = None,
    *,
    stages: int = 1,
    emit_absent: bool = True,
) -> AsyncGenerator[None, Any]:
  """Shared `stages`-slot shift-register kernel for `SYNC` and `ASYNC`."""
  if stages == 0:
    while True:
      start = yield
      if emit_absent and start is Absent:
        i_stream.skip_absent()
        o_stream.push(Absent)
        continue
      o_stream.push(await pull(i_stream))
  empty = (Absent,) * stages
  buf: collections.deque[Any] = collections.deque(empty)
  while True:
    start = yield
    if emit_absent and start is Absent:
      o_stream.push(Absent)
      i_stream.skip_absent()
      continue
    if start:
      buf.clear()
      buf.extend(empty)
    out = buf.popleft()
    if emit_absent or out is not Absent:
      o_stream.push(out)
    if present_stream is None:
      buf.append(await pull(i_stream))
    else:
      val, pres = await pull_all(i_stream, present_stream)
      buf.append(val if pres else Absent)


async def fby_step_1(
    o_stream: StreamPort,
    i_stream: StreamPort | None,
    j_stream: StreamPort,
) -> AsyncGenerator[None, Any]:
  """Delays `j_stream` by 1 active tick, initialized from `i_stream`.

  When the start/reset signal is `Absent`, skips `i_stream` (if present),
  pushes `Absent` to `o_stream`, and skips `j_stream` without updating state.
  Otherwise, loads `i_stream` (or `None` for `pre`) on start/reset, pushes the
  held state to `o_stream`, and updates state from `j_stream`.

  Args:
    o_stream: Output stream receiving the delayed values (or `Absent`).
    i_stream: Initial value stream sampled on start/reset, or `None` for `pre`.
    j_stream: Input stream delayed by 1 active tick.

  Yields:
    None at each tick while receiving the start/reset flag (`bool` or `Absent`).
  """
  state: Any = Bottom
  while True:
    start = yield
    if start is Absent:
      if i_stream is not None:
        i_stream.skip_absent()
      o_stream.push(Absent)
      j_stream.skip_absent()
      continue
    if start:
      if i_stream is None:
        state = None
      elif (state := i_stream.try_pull_ready()) is UNREADY:
        state = await pull_unready(i_stream, 'fby()')
    elif i_stream is not None:
      i_stream.skip()
    o_stream.push(state)
    if (state := j_stream.try_pull_ready()) is UNREADY:
      state = await pull_unready(j_stream, 'fby()')


async def fby_step(
    o_stream: StreamPort,
    i_stream: StreamPort | None,
    j_stream: StreamPort,
    *,
    n: int = 1,
) -> AsyncGenerator[None, Any]:
  """Delays `j_stream` by `n` active ticks, initialized from `i_stream`.

  Equivalent to `n` chained synchronous 1-stage `fby`/`pre` delays sharing the
  same `i_stream` (or `None` for `pre`) and reset signal, preserving `Absent`
  ticks without corrupting stage state and deferring the first `n - 1` pulls of
  `j_stream`.

  Args:
    o_stream: Output stream receiving the delayed values (or `Absent`).
    i_stream: Initial value stream sampled on start/reset, or `None` for `pre`.
    j_stream: Input stream delayed by `n` active ticks.
    n: Number of delay stages (`n >= 1`).

  Yields:
    None at each tick while receiving the start/reset flag (`bool` or `Absent`).
  """
  # O(1)-per-tick and O(n)-space equivalent of `n` chained `fby_step_1` stages:
  # - `absent_after`: run-length-encoded deque storing the count of contiguous
  #   deferred `Absent` ticks following each queued active tick (`len <= n`),
  #   keeping `j_stream.skip_absent()` behind the `n - 1` active-tick lag.
  # - `init_held`/`rem`: active reset fill counter emitting `init_held` for `n`
  #   active ticks after start or any reset before releasing `state`.
  # - `state`: tail register emitted once `rem == 0`.
  absent_after: collections.deque[int] = collections.deque()
  init_held: Any = Bottom
  state: Any = Bottom
  rem = 0

  while True:
    start = yield
    if start is Absent:
      if i_stream is not None:
        i_stream.skip_absent()
      o_stream.push(Absent)
      if absent_after:
        # Defer the `Absent` skip until buffered active ticks drain past `j`.
        absent_after[-1] += 1
      else:
        j_stream.skip_absent()
      continue
    if start:
      init_held = None if i_stream is None else await pull(i_stream)
      rem = n
    elif i_stream is not None:
      i_stream.skip()
    if rem > 0:
      rem -= 1
      o_stream.push(init_held)
    else:
      o_stream.push(state)
    absent_after.append(0)
    if len(absent_after) == n:
      # Lag of `n - 1` active ticks is full: advance `state` by one `j` tick
      # and drain any contiguous deferred `Absent` ticks immediately behind it.
      deferred_absents = absent_after.popleft()
      state = await pull(j_stream)
      for _ in range(deferred_absents):
        j_stream.skip_absent()


@psyre_loop(prepare=prepare_fby, stateful=True)
def fby(o_stream, i_stream, j_stream, *, n: int = 1):
  """Followed-by delay node equivalent to n chained `fby` stages."""
  if n == 1:
    return fby_step_1(o_stream, i_stream, j_stream)
  return fby_step(o_stream, i_stream, j_stream, n=n)


@psyre_loop(prepare=prepare_pre, stateful=True)
def pre(o_stream, i_stream, *, n: int = 1):
  """Stateful delay node equivalent to n chained `pre` stages."""
  if n == 1:
    return fby_step_1(o_stream, None, i_stream)
  return fby_step(o_stream, None, i_stream, n=n)


@psyre_loop(prepare=prepare_morph)
async def morph(
    o_stream: StreamPort,
    i_stream: StreamPort,
    j_stream: StreamPort,
    *,
    n: int = 1,
) -> AsyncGenerator[None, Any]:
  """Emits `i_stream` for `n` active ticks after start/reset, then `j_stream`."""
  rem = n
  while True:
    start = yield
    if start is Absent:
      o_stream.push(Absent)
      i_stream.skip_absent()
      j_stream.skip_absent()
      continue
    if start:
      rem = n
    if rem > 0:
      rem -= 1
      o_stream.push(await pull(i_stream))
      j_stream.skip()
    else:
      o_stream.push(await pull(j_stream))
      i_stream.skip()


@psyre_loop(prepare=prepare_current)
async def current(o_stream, b_stream, i_stream, default_stream):
  """Sample-and-hold latch projecting `i_stream` onto `b_stream`'s clock.

  Enforced statically by mandatory `psyre.clock.check_clocks`:
  `clk(b_stream) == clk(default_stream) == clk(o_stream)` and
  `clk(b_stream).is_prefix_of(clk(i_stream))`. Under `Timing.ASYNC`,
  `lower_resets` lifts any strictly slower `i_stream` via nested `merge` +
  presence gating before Stage-2 execution.
  """
  memory: Any = Bottom
  while True:
    start = yield
    if start is Absent:
      b_stream.skip_absent()
      i_stream.skip_absent()
      default_stream.skip_absent()
      o_stream.push(Absent)
      continue
    b_val = await pull(b_stream)
    if start:
      memory = await pull(default_stream)
    else:
      default_stream.skip()
    if b_val:
      i_val = await pull(i_stream)
      if i_val is not Absent:
        memory = i_val
      o_stream.push(memory)
    else:
      o_stream.push(memory)
      i_stream.skip()


@psyre_sequ(prepare=prepare_counter, static_literals=False)
def counter(init_val, tick_val=True, max_val=UNSET, mod_val=UNSET):
  """Resettable integer counter enabled by `tick_val` from `init_val`."""
  has_max = max_val is not UNSET
  has_mod = mod_val is not UNSET
  if has_mod:
    if has_max and max_val is not None:
      raise ValueError('counter cannot specify both max_val and mod_val.')
    if init_val < 0:
      raise ValueError(
          'counter start must be non-negative when mod_val is set, '
          f'got {init_val!r}.'
      )
  cur = init_val
  while True:
    if has_mod and mod_val is not None:
      if isinstance(mod_val, bool) or mod_val <= 0:
        raise ValueError(f'counter mod_val must be positive, got {mod_val!r}.')
      cur = cur % mod_val
    elif has_max and max_val is not None:
      cur = min(cur, max_val)
    out = cur
    if tick_val:
      cur = cur + 1
    sent = yield out
    if has_mod:
      _, tick_val, _, mod_val = sent
    elif has_max:
      _, tick_val, max_val = sent
    else:
      _, tick_val = sent


@psyre_sequ(prepare=prepare_prefix_sum, static_literals=False)
def prefix_sum(data_val, init_val=UNSET):
  """Resettable running sum of `data_val`, optionally seeded by `init_val`."""
  has_init = init_val is not UNSET
  acc = init_val + data_val if has_init else data_val
  while True:
    sent = yield acc
    data_val = sent[0] if has_init else sent
    acc = acc + data_val


@psyre_sequ(
    prepare=prepare_scan, static_argnames=('bin_op',), static_literals=False
)
def scan(data_val, *, bin_op):
  """Applies binary stream operator bin_op cumulatively across data_val."""
  acc = data_val
  while True:
    data_val = yield acc
    acc = bin_op(acc, data_val)


@psyre_loop(prepare=prepare_post)
async def post(o_stream, i_stream, *, n: int = 1):
  """Post node equivalent to n chained `post` stages."""
  # `post` stays stateful (`async def` generator) so `lower_resets` delivers
  # `start is Absent` on inactive `SYNC` ticks and `primed` persists across
  # ticks. Lookahead crosses reset boundaries without rewinding `i_stream`
  # (rewinding to `o_stream.index` and re-skipping `n` active ticks lands on
  # the exact slot `i_stream` already occupies under both `SYNC` and `ASYNC`).
  is_static = i_stream.stream.static
  primed = False
  while True:
    start = yield
    if start is Absent:
      o_stream.push(Absent)
      continue
    if is_static:
      if not primed:
        primed = True
        i_stream.index += n
      await wait_horizon(i_stream.index)
      o_stream.push(await pull(i_stream))
      continue
    if not primed:
      primed = True
      for _ in range(n):
        while (await pull(i_stream)) is Absent:
          pass
    while (i_val := await pull(i_stream)) is Absent:
      pass
    o_stream.push(i_val)


def _flatten_matching_pytree(
    spec: PyTreeSpec, value: Any, mismatch_prefix: str
) -> list[Any]:
  """Flattens `value` to `spec`, matching `Mapping` keys order-independently."""
  try:
    return spec.flatten_up_to(value, exact=True)
  except ValueError as err:
    raise ValueError(
        f'{mismatch_prefix}: {spec!r} vs {compile_pytree_spec(value)!r}.'
    ) from err


def _as_literal_stream_arg(value: Any, *, allow_thunk: bool = True) -> Any:
  """Routes non-Stream values through `resolve_stream` via a literal thunk."""
  if is_stream_obj(value) or (allow_thunk and is_thunk(value)):
    return value
  return Thunk(lambda: value)


def _shared_stream_arg(value: Any) -> Any:
  """Resolves `value` once so multi-leaf PyTree ops share one `Stream`."""
  if is_stream_obj(value):
    return value
  if not is_thunk(value):
    return resolve_stream(value)
  return Thunk(lambda: resolve_stream(value), allow_literal=False)


def fby_pytree(
    init: Any,
    next_val: Any,
    *,
    enable: Any = None,
    n: int = 1,
    name: str = 'fby',
) -> Any:
  """Applies `fby` leaf-wise across a PyTree (container or registered type)."""
  require_builder()
  n = prepare_iterated_n(n, 'fby')
  if enable is not None and n != 1:
    raise ValueError(
        f'fby_pytree does not support combining enable with n={n} '
        '(expected n=1).'
    )
  spec = compile_pytree_spec(init)
  init_leaves = spec.flatten_up_to(init)
  is_deferred = is_thunk(next_val)
  cache: list[list[Any] | None] = [None]

  def _resolve_next() -> list[Any]:
    if cache[0] is None:
      raw = force_thunk(next_val) if is_deferred else next_val
      cache[0] = _flatten_matching_pytree(
          spec, raw, 'fby_pytree init and next_val structures do not match'
      )
    return cache[0]

  if not init_leaves:
    if is_deferred:
      raise ValueError(
          'fby_pytree does not support deferred next_val on empty PyTrees.'
      )
    _resolve_next()
    return spec.unflatten([])

  get_leaf = (
      (lambda i: _resolve_next()[i])
      if is_deferred
      else _resolve_next().__getitem__
  )
  cur_leaves: list[Any] = []
  multi = spec.num_leaves > 1
  en_arg = None if enable is None else _shared_stream_arg(enable)

  def _next_arg(index: int) -> Any:
    if en_arg is None:
      return Thunk(lambda: get_leaf(index)) if is_deferred else get_leaf(index)
    return lambda: ifthenelse(
        en_arg,
        _as_literal_stream_arg(get_leaf(index), allow_thunk=not is_deferred),
        cur_leaves[index],
    )

  for idx, init_leaf in enumerate(init_leaves):
    leaf_name = f'{name}_{idx}' if name and multi else name
    cur_leaves.append(
        _dispatch_fby(init_leaf, _next_arg(idx), n=n, name=leaf_name)
    )
  return spec.unflatten(cur_leaves)


def mux_pytree(
    cond: Any,
    on_true: Any,
    on_false: Any,
    *,
    name: str = 'ifthenelse',
) -> Any:
  """Applies `ifthenelse(cond, ...)` leaf-wise across matching PyTrees."""
  require_builder()
  t_spec = compile_pytree_spec(on_true)
  t_leaves = t_spec.flatten_up_to(on_true)
  f_leaves = _flatten_matching_pytree(
      t_spec, on_false, 'mux_pytree branch structures do not match'
  )
  multi = t_spec.num_leaves > 1
  cond_arg = _shared_stream_arg(cond) if t_leaves else cond
  return t_spec.unflatten([
      ifthenelse(
          cond_arg,
          tl,
          fl,
          name=f'{name}_{idx}' if name and multi else name,
      )
      for idx, (tl, fl) in enumerate(zip(t_leaves, f_leaves, strict=True))
  ])


def tree_reduce(
    items: Sequence[Any], op: Callable[[Any, Any], Any]
) -> Any:
  """Balanced binary tree reduction over a non-empty sequence of streams."""
  if isinstance(items, (str, bytes, bytearray, Mapping)):
    raise TypeError(
        'tree_reduce expects a sequence of streams, got '
        f'{type(items).__name__}.'
    )
  cur = list(items)
  if not cur:
    raise ValueError('tree_reduce requires a non-empty sequence.')
  while len(cur) > 1:
    nxt = [op(cur[i], cur[i + 1]) for i in range(0, len(cur) - 1, 2)]
    if len(cur) % 2:
      nxt.append(cur[-1])
    cur = nxt
  return cur[0]
