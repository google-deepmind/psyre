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
"""Psyre Stream channel, Stage-2 StreamPort cursor, and pointwise operators.

A `Stream` is either:

* **Dynamic** (`Stream()`): an empty single-assignment channel populated at
  Stage-2 runtime by a single producer `Node` (pushing `Absent` on inactive
  ticks under `Timing.SYNC`). Dynamic streams carry a concrete monomorphic
  synchronous clock (`base` or `clock(...)`).
* **Static** (`Stream(v)`, `Stream([v0, ...])`, `Stream(word)`,
  `Stream(prefix, period=p)`, or `Stream.periodic(prefix, period)`): an
  eventually periodic infinite sequence consisting of a finite `prefix` followed
  by a repeating non-empty `period` (`u(v)*`), both backed by
  symbolic `psyre.static_stream.StaticWord` expressions. Neither `prefix` nor
  `period` may contain `Absent` or `Bottom`.

All static streams — both 1-periodic constants (`Stream(v)`) and general
multi-element sequences (`Stream([v0, v1, ...])` / `Stream.periodic(...)`) —
are **uniformly clock-polymorphic** (`∀ ?a. ?a`): they belong to no single
fixed clock and are *never* implicitly downsampled by `match`/`automaton`.
See `psyre.clock` for full details on polymorphic clock instantiation.
"""

import asyncio
from collections.abc import Callable, Iterator
import functools
import logging
import operator
import types
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_expr import (
    BaseClockExpr,
    ClockExpr,
    PeriodicClockExpr,
    as_clock_expr,
    with_clock,
)
from psyre.common import (
    Absent,
    Bottom,
    LazyThunk,
    UNREADY,
    UNSET,
    active_builder,
    active_scheduler,
    emit_comb_node,
    force_thunk,
    format_tag,
    is_thunk,
    logger,
    make_comb_step_func,
    make_sequ_step_func,
    psyre_comb,
    psyre_sequ,
    reject_sentinel,
    reset_stack,
    validate_non_negative_int,
    when,
)
from psyre.math import random_stream
from psyre.payload import (
    BUILTIN_SCALAR_TYPES,
    NUMPY_UFUNC_METHODS,
    contains_stream_or_thunk,
    is_pure_numpy_func,
    partition_comb_args,
    reject_callable,
    reject_numpy_inplace_ufunc,
    reject_numpy_mutating_func,
    strip_null_out,
    ufunc_nout,
)
from psyre.periodic_clock import (
    ALWAYS_TRUE,
    PeriodicWord,
)
from psyre.static_stream import (
    EMPTY_WORD,
    StaticSequence,
    StaticWord,
)

# pylint: enable=g-importing-member,g-multiple-import


_DEBUG = logging.DEBUG


def _is_const_false_reset(rst: Any) -> bool:
  """Returns True when `rst` is statically the constant boolean `False`."""
  val = (
      rst.const_value
      if isinstance(rst, Stream) and rst.is_one_periodic
      else rst
  )
  return isinstance(val, bool) and not val


def _lift_numpy_op(
    step_func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    nout: int = 1,
) -> Any:
  """Instantiates a Stage-1 lifted node for NEP-13/NEP-18 dispatch."""
  dyn_inputs, node_kwargs = partition_comb_args(
      args, strip_null_out(kwargs), static_literals=True
  )
  return emit_comb_node(
      step_func, dyn_inputs, node_kwargs, name=step_func.__name__, nout=nout
  )


def wrap_const_literals(
    *args: Any, **kwargs: Any
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Wraps pure literal positional args as 1-periodic `Stream.constant`s."""

  def _wrap(arg: Any) -> Any:
    if (
        isinstance(arg, Stream)
        or is_thunk(arg)
        or contains_stream_or_thunk(arg, include_zero_arg_fn=True)
    ):
      return arg
    return Stream.constant(arg)

  return tuple(_wrap(arg) for arg in args), kwargs


def _make_stream_binop(
    name: str,
    op_fn: Callable[[Any, Any], Any],
    *,
    reflected: bool = False,
) -> Callable[[Any, Any], Any]:
  """Builds a `@psyre_comb` binary dunder wrapping `op_fn`."""

  def method(self, other):
    return op_fn(other, self) if reflected else op_fn(self, other)

  method.__name__ = name
  method.__qualname__ = f'Stream.{name}'
  return psyre_comb(
      method, prepare=wrap_const_literals, static_literals=False
  )


def _make_stream_unaryop(
    name: str, op_fn: Callable[[Any], Any]
) -> Callable[[Any], Any]:
  """Builds a `@psyre_comb` unary dunder wrapping `op_fn`."""

  def method(self):
    return op_fn(self)

  method.__name__ = name
  method.__qualname__ = f'Stream.{name}'
  return psyre_comb(method)


@psyre_sequ(static_literals=True)
def _stream_setitem(target: Any, key: Any, value: Any):
  """Mutates `target[key] = value` in place at each active stream tick."""
  while True:
    if value is Absent or value is Bottom:
      reject_sentinel(value, label='Stream.__setitem__ value')
    if type(value) not in BUILTIN_SCALAR_TYPES:
      reject_callable(
          value, label='Stream.__setitem__ value', reject_streams=True
      )
    target[key] = value
    target, key, value = yield target


_stream_setitem._psyre_step_func.__name__ = '__setitem__'  # pylint: disable=protected-access
setattr(_stream_setitem._psyre_step_func, '_psyre_side_effect', True)  # pylint: disable=protected-access


class Stream:
  """Single-assignment stream channel with pointwise operators.

  Note: Psyre stores references to stream values without defensively copying
  them. Mutable PyTree payloads may be updated via `__setitem__`
  (`@psyre_sequ`), with ordering determined by the dataflow schedule.

  Static streams (`static == True`) represent infinite, eventually periodic
  sequences of present values (`u(v)*`) with no `Absent` or
  `Bottom` sentinels. In `psyre.clock`, every unpinned static stream is
  **clock-polymorphic** (`?a`, `?b`, ...): it is instantiated independently at
  each consumer port's clock (`input_clock`) and each `with reset(r):` scope's
  enclosing arm clock (`reset_clock`), always starting from index `0` of its
  dense sequence `u(v)*`:

  * In `Timing.SYNC`, a subclocked consumer reads the static stream as a
    gated emitter that produces `prefix`/`period` values on active ticks of
    that consumer's clock and `Absent` on inactive ticks.
  * In `Timing.ASYNC`, each consumer owns an independent `StreamPort` cursor
    that pulls from the static stream only on its own active ticks.
  * Unlike a dynamic stream produced by a `Node`, sharing one static `Stream`
    across multiple clocks (e.g. both `s + 1` on `base` and `merge(c, s, s)`) is
    valid: each distinct `(stream, clock)` site gets its own independent dense
    sequence starting from index `0`. When a single global base-clock timed
    waveform must be *sampled* across `match`/`automaton` arms (skipping values
    while an arm is inactive), anchor it onto the base clock as a dynamic node
    via `when(Stream(True), seq)`; `match`/`automaton` lowering inserts the
    per-arm `when` gates against that dynamic node before `optimize_graph`
    eliminates the outer `when(Stream(True), ...)` wrapper.
  """

  _id: int = 0
  _psyre_is_stream: bool = True
  __array_priority__: int = 1000
  __hash__ = None  # type: ignore[assignment]

  id: int
  name: str
  static: bool
  static_sequence: StaticSequence | None
  _is_const: bool
  _const_value: Any
  seq: list[Any]
  _seq_base: int
  _head: int
  _evict_enabled: bool
  _readers: list[Any] | None
  _single_reader: Any
  _evict_stride: int
  _evict_countdown: int
  _waiters: dict[
      int, list[tuple[asyncio.Future[Any], asyncio.Task[Any] | None]]
  ]

  def __new__(
      cls,
      value: Any = UNSET,
      *,
      name: str = '',
      period: Any = UNSET,
      clock: Any = UNSET,
  ):
    del name, clock
    if isinstance(value, Stream) and period is UNSET:
      return value
    return super().__new__(cls)

  def __init__(
      self,
      value: Any = UNSET,
      *,
      name: str = '',
      period: Any = UNSET,
      clock: Any = UNSET,
  ):
    """Initializes a Stream channel and registers it if Stage 1 is active.

    With no positional arguments and no `period`, creates a dynamic stream
    (`static=False`). Otherwise, creates a **static** stream backed by a
    `StaticSequence` (`u(v)*`):

    * `Stream(v)` → 1-periodic constant `prefix=EMPTY_WORD`, `period=[v]`.
    * `Stream([v0, ..., vk])` → finite list stuttering `vk` forever.
    * `Stream(word)` → symbolic `StaticWord` stuttering its final value forever
      (without expanding `S * k` repetitions).
    * `Stream(seq)` → wraps an existing `StaticSequence` directly.
    * `Stream(prefix, period=p)` / `Stream.periodic(prefix, p)` → finite
      `prefix` word expression followed by cyclic `period` (`StaticWord`,
      `list`, or scalar).
    * `Stream(P('...'))` → boolean static periodic stream from a `PeriodicWord`
      or `PeriodicClockExpr`.

    Multi-argument `Stream(a1, ..., an)` construction is intentionally rejected;
    pass an explicit list `Stream([a1, ..., an])` or a `StaticWord` expression.

    Neither `prefix` nor `period` may contain `Absent` or `Bottom`. Static
    streams created outside an active `with reset(r):` scope (and all
    1-periodic constants, which are reset-invariant) are uniformly
    **clock-polymorphic** (`∀ ?a. ?a`): interpreted at each consumer's clock
    and activation scope, advancing from index `0` only on active ticks of that
    clock (inserting `Absent` on inactive ticks under `Timing.SYNC`). A
    non-1-periodic static stream instantiated *inside* an active
    `with reset(r):` or `automaton` `state(...)` scope is emitted by a stateful
    resettable `static_stream` node whose cursor rewinds to index `0` whenever
    an enclosing reset fires (`Stream(existing)` preserves an
    already-constructed outer `Stream` without resetting it).

    Args:
      value: Omitted for a dynamic channel, an existing `Stream` to return
        as-is, a `StaticSequence`, a `StaticWord`, a `PeriodicWord`, a `list`
        of values, or a scalar constant/prefix value.
      name: Optional human-readable stream name (or alias when wrapping an
        existing `Stream`).
      period: Optional repeating cycle (`StaticWord`, `list`, or scalar) of a
        static periodic stream.
      clock: Optional Stage-1 `ClockExpr` / `PeriodicWord` annotation attached
        via `with_clock(self, clock)`.

    Raises:
      TypeError: On extra positional arguments, unexpected keyword arguments,
        `Absent`/`Bottom` sentinels, or unresolved `LazyThunk` arguments.
      ValueError: When a static stream has an empty value sequence or an empty
        `period`.
      RuntimeError: When `clock=` is passed outside an active Stage-1
        `GraphBuilder`.
    """
    if clock is not UNSET and not is_thunk(clock):
      clock = as_clock_expr(clock)
    if isinstance(value, Stream) and period is UNSET:
      builder = active_builder.get()
      if builder is not None:
        builder.add_stream(self)
        if name and name != self.name:
          builder.graph.add_stream_name(self, name)
      elif name and not self.name:
        self.name = name
      if clock is not UNSET:
        with_clock(self, clock)
      return
    spec: StaticSequence | None
    is_periodic_clock = False
    if value is UNSET and period is UNSET:
      spec = None
    elif period is not UNSET:
      spec = StaticSequence.from_parts(value, period)
    elif isinstance(value, PeriodicWord):
      spec = value.to_static_sequence()
      is_periodic_clock = True
    elif isinstance(value, PeriodicClockExpr):
      spec = value.word.to_static_sequence()
      is_periodic_clock = True
    elif isinstance(value, BaseClockExpr):
      spec = ALWAYS_TRUE.to_static_sequence()
    elif isinstance(value, ClockExpr):
      raise TypeError(
          f'Cannot wrap non-periodic {type(value).__name__} as a Stream value; '
          'pass it via clock=... instead.'
      )
    else:
      spec = StaticSequence.from_value(value)
    if clock is not UNSET and active_builder.get() is None:
      raise RuntimeError(
          'Stream(clock=...) requires an active Stage-1 GraphBuilder.'
      )
    self._init_fields(name=name, spec=spec)
    self._register_in_builder(clock_polymorphic=is_periodic_clock)
    if clock is not UNSET:
      with_clock(self, clock)

  def _init_fields(
      self, *, name: str, spec: StaticSequence | None
  ) -> None:
    """Initializes core Stream identity and backing static/dynamic storage."""
    self.id = Stream._id
    Stream._id += 1
    self.name = name
    self.static_sequence = spec
    self.static = spec is not None
    self._is_const = spec is not None and spec.is_one_periodic
    self._const_value = spec.const_value if self._is_const else UNSET
    self.seq = []
    self._seq_base = 0
    self._head = 0
    self._evict_enabled = False
    self._readers = None
    self._single_reader = None
    self._evict_stride = 1
    self._evict_countdown = 0
    self._waiters = {}

  def _register_in_builder(self, *, clock_polymorphic: bool = False) -> None:
    """Registers `self` with any active Stage-1 GraphBuilder."""
    builder = active_builder.get()
    if builder is None:
      return
    spec = self.static_sequence
    if (
        spec is not None
        and not spec.is_one_periodic
        and any(not _is_const_false_reset(r) for r in reset_stack.get())
    ):
      source = Stream._from_static_sequence(spec, name=self.name)
      self.static = False
      self.static_sequence = None
      builder.add_static_stream_node(
          self, source, name=self.name, clock_polymorphic=clock_polymorphic
      )
    else:
      builder.add_stream(self, created_here=True)

  @classmethod
  def _new_detached(cls, *, name: str = '') -> 'Stream':
    """Creates an unregistered dynamic `Stream` without touching active builder."""
    stream = super().__new__(cls)
    stream._init_fields(name=name, spec=None)
    return stream

  @classmethod
  def _from_static_sequence(
      cls, spec: StaticSequence, *, name: str = ''
  ) -> 'Stream':
    """Creates an unregistered backing static `Stream` from `spec`."""
    stream = super().__new__(cls)
    stream._init_fields(name=name, spec=spec)
    return stream

  @property
  def prefix(self) -> StaticWord:
    """Symbolic finite prefix `StaticWord` (empty for dynamic streams)."""
    spec = self.static_sequence
    return EMPTY_WORD if spec is None else spec.prefix

  @property
  def period(self) -> StaticWord:
    """Symbolic periodic `StaticWord` (empty for dynamic streams)."""
    spec = self.static_sequence
    return EMPTY_WORD if spec is None else spec.period

  def _debug_tag(self) -> str:
    """Returns a compact `S<name>_<id>` label without touching payload repr."""
    return f'S{self.name}_{self.id}'

  def __str__(self) -> str:
    tag = self._debug_tag()
    if self.static_sequence is not None:
      return f'{tag}{self.static_sequence}'
    items = ', '.join(format_tag(v) for v in self.seq[self._head :])
    if self._seq_base or self._head:
      return f'{tag}[@{self._seq_base + self._head}:][{items}]'
    return f'{tag}[{items}]'

  @property
  def pushed_count(self) -> int:
    """Total logical slots pushed onto this dynamic `Stream`."""
    return self._seq_base + len(self.seq)

  @property
  def is_one_periodic(self) -> bool:
    """True when this static stream repeats a single constant value (`[v]*`).

    Used for Stage-1 constant checks and avoiding redundant `static_stream`
    nodes; clock inference treats all unpinned static streams uniformly as
    clock-polymorphic regardless of `is_one_periodic`.
    """
    return self._is_const

  @property
  def const_value(self) -> Any:
    """Returns the unique repeated value of a 1-periodic static `Stream`."""
    if not self._is_const:
      raise RuntimeError('const_value requires a 1-periodic static Stream.')
    return self._const_value

  def static_value_at(self, index: int) -> Any:
    """Returns the static periodic stream value at non-negative index."""
    if self.static_sequence is None:
      raise RuntimeError('static_value_at() requires a static Stream.')
    return self.static_sequence.value_at(index)

  def trace(self, horizon: int, *, pad_bottom: bool = False) -> list[Any]:
    """Returns dynamic values or the unclocked dense static sequence."""
    validate_non_negative_int(horizon, 'horizon')
    if pad_bottom:
      sched = active_scheduler.get()
      if active_builder.get() is not None or (
          sched is not None and sched.is_executing_tasks()
      ):
        raise RuntimeError(
            'Stream.trace(pad_bottom=True) can only be used after a Scheduler '
            'run completes.'
        )
    if self.static_sequence is not None:
      return self.static_sequence.trace(horizon)
    if self._seq_base or self._head:
      raise RuntimeError(
          'Full trace unavailable for evicted intermediate stream.'
      )
    if pad_bottom:
      if horizon < len(self.seq):
        raise ValueError(
            f'Cannot pad trace to horizon {horizon} < pushed count '
            f'{len(self.seq)}.'
        )
      if len(self.seq) < horizon:
        return [*self.seq, *([Bottom] * (horizon - len(self.seq)))]
    return list(self.seq)

  def _sync_eviction_mode(self, readers: list[Any]) -> None:
    """Updates cached single-reader pointer and sweep stride for `readers`."""
    self._single_reader = readers[0] if len(readers) == 1 else None
    self._evict_stride = min(max(8, len(readers) * 2), 64)

  def configure_eviction(self, readers: list[Any]) -> None:
    """Enables sliding-window slot eviction for an unprobed dynamic stream.

    Live dynamic entries map `logical_index == _seq_base + pos` over the window
    `[_seq_base + _head, _seq_base + len(seq))`. Cleared prefix slots in
    `seq[:_head]` hold `None` until amortized compaction removes them. Each
    entry in `readers` is a monotonic consumer `StreamPort`.

    Args:
      readers: Active consumer port registrations reading this stream.
    """
    if self.static:
      return
    self._evict_enabled = True
    self._readers = list(readers)
    self._sync_eviction_mode(self._readers)
    self._evict_countdown = self._evict_stride

  def _evict_before(self, target: int) -> None:
    """Reclaims stored dynamic stream slots with logical index `< target`."""
    rel = target - self._seq_base
    head = self._head
    if rel <= head:
      return
    seq = self.seq
    seq_len = len(seq)
    if rel >= seq_len:
      seq.clear()
      self._seq_base += seq_len
      self._head = 0
      return
    for pos in range(head, rel):
      seq[pos] = None
    self._head = rel
    # Hysteresis compaction avoids O(n) `list.pop(0)` / prefix shifts per tick.
    if rel >= 64 and rel * 2 >= seq_len:
      del seq[:rel]
      self._seq_base += rel
      self._head = 0

  def evict_ready(self) -> None:
    """Evicts dynamic stream slots already passed by every active reader."""
    if not self._evict_enabled:
      return
    readers = self._readers
    if not readers:
      if not self._waiters and self.seq:
        self._evict_before(self._seq_base + len(self.seq))
      return
    self._evict_before(min(entry.index for entry in readers))

  def remove_reader(self, entry: Any) -> None:
    """Detaches a completed reader registration and reclaims passed slots."""
    readers = self._readers
    if not self._evict_enabled or readers is None:
      return
    for pos, candidate in enumerate(readers):
      if candidate is entry:
        readers.pop(pos)
        break
    self._sync_eviction_mode(readers)
    self.evict_ready()

  def reset(self) -> None:
    """Clears dynamic stream buffers and pending waiters for a fresh run."""
    if not self.static:
      self.seq.clear()
      self._seq_base = 0
      self._head = 0
      self._evict_enabled = False
      self._readers = None
      self._single_reader = None
      self._evict_stride = 1
      self._evict_countdown = 0
      self._waiters.clear()

  async def pull(self, index: int) -> Any:
    """Returns the value at the given stream index, waiting if not yet pushed."""
    if self.static:
      return self.static_value_at(index)
    if index < 0:
      raise ValueError(f'Stream index must be non-negative, got {index}.')
    base = self._seq_base
    if index < base + self._head:
      raise RuntimeError(f'Stream slot {index} was already evicted.')
    seq = self.seq
    if index < base + len(seq):
      value = seq[index - base]
    else:
      fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
      waiter = (fut, asyncio.current_task())
      self._waiters.setdefault(index, []).append(waiter)
      try:
        value = await fut
      finally:
        waiters = self._waiters.get(index)
        if waiters is not None:
          try:
            waiters.remove(waiter)
          except ValueError:
            pass
          if not waiters:
            self._waiters.pop(index, None)
    if value is Bottom:
      raise RuntimeError('pull() must never observe Bottom.')
    return value

  def push(self, value: Any, index: int) -> None:
    """Stores a value at the stream index and resolves any pending waiters."""
    if self.static:
      raise RuntimeError('Cannot push to a static stream.')
    if value is Bottom:
      raise TypeError(
          'Bottom cannot be pushed; only used to pad traces to horizon.'
      )
    if value is not Absent and type(value) not in BUILTIN_SCALAR_TYPES:
      reject_callable(value, label='Stream value', reject_streams=True)
    # Note: stream payload immutability is intentionally not checked or
    # enforced at runtime; the behavior of mutating values on streams is
    # unspecified.
    seq = self.seq
    pushed = self._seq_base + len(seq)
    if index != pushed:
      raise RuntimeError(
          f'Out-of-order push at slot {index}; expected {pushed}.'
      )
    waiters = self._waiters.pop(index, None) if self._waiters else None
    if self._evict_enabled:
      single = self._single_reader
      if not waiters and (
          single.index > pushed if single is not None else not self._readers
      ):
        if seq:
          seq.clear()
          self._head = 0
        self._seq_base = pushed + 1
        return
      seq.append(value)
      if single is None:
        self._evict_countdown -= 1
        if self._evict_countdown <= 0:
          self._evict_countdown = self._evict_stride
          self.evict_ready()
    else:
      seq.append(value)
    if waiters:
      sched = active_scheduler.get()
      for fut, task in waiters:
        if not fut.done():
          fut.set_result(value)
          # Eagerly clear `task` from `_blocked` before it resumes on the next
          # event-loop turn so `_check_deadlock` stays O(1) and cannot mistake
          # woken waiters for a deadlock.
          if sched is not None and task is not None:
            sched.unblock_task(task, self)

  @classmethod
  def constant(cls, value: Any, *, name: str = '') -> 'Stream':
    """Returns a 1-periodic constant `Stream` repeating `value` verbatim.

    Unlike `Stream([v0, v1])` (which constructs a temporal sequence), this wraps
    any first-order Python object verbatim—including a `list`, `StaticWord`,
    `StaticSequence`, `np.ndarray`, or `jax.Array`—as a single constant payload
    repeated at every active tick (`[value]*`).

    Args:
      value: First-order constant payload (must not be a `Stream`, `LazyThunk`,
        `Absent`/`Bottom` sentinel, or callable).
      name: Optional human-readable stream name.

    Returns:
      A 1-periodic, clock-polymorphic static `Stream`.

    Raises:
      TypeError: If `value` is a `Stream`, `LazyThunk`, sentinel, or callable.
    """
    if isinstance(value, Stream):
      raise TypeError(
          'Stream.constant() cannot wrap a Stream instance; use Stream(s) to '
          'alias an existing Stream.'
      )
    return cls(StaticSequence.constant(value), name=name)

  @classmethod
  def periodic(
      cls,
      prefix: Any,
      period: Any,
      name: str = '',
  ) -> 'Stream':
    """Returns a static periodic stream with the given prefix and period."""
    return cls(StaticSequence.from_parts(prefix, period), name=name)

  @classmethod
  def once(cls, k: int, *, name: str = '') -> 'Stream':
    """Returns an `O(1)` static impulse stream emitting `True` once at `k`.

    Symbolically represented as `StaticWord(False) * k + True` followed by
    `[False]*` (independent of `k` in both memory and construction time).
    Outside any `with reset(...)` / `automaton` state scope this yields a
    clock-polymorphic static `Stream`; inside a reset scope it yields a
    resettable `static_stream` node that rewinds to index `0` on reset.

    Args:
      k: Non-negative integer index of the single `True` tick (booleans are
        rejected).
      name: Optional human-readable stream/node name.

    Returns:
      A `Stream` yielding `True` at index `k` and `False` elsewhere.

    Raises:
      ValueError: If `k` is negative, a `bool`, or not an `int`.
    """
    return cls(StaticSequence.once(k), name=name)

  @classmethod
  def on_base(cls, value: Any, *, name: str = '') -> 'Stream':
    """Anchors a static waveform or literal onto the global base clock `.`.

    Shorthand for `when(Stream(True), value, name=name)`. Unlike unpinned
    `Stream([...])` (which is clock-polymorphic `∀ ?a. ?a` and advances only on
    each consumer arm's active ticks), `Stream.on_base([...])` advances once per
    global base-clock tick.

    Args:
      value: Static `Stream`, `StaticWord`, `StaticSequence`, `list`, or scalar
        literal to anchor on `BASE_CLOCK`.
      name: Optional Stage-1 node/stream name.

    Returns:
      A dynamic `Stream` pinned to `BASE_CLOCK`.
    """
    return when(cls(True), value, name=name)

  @classmethod
  def random(cls, **kwargs: Any) -> 'Stream':
    """Returns a stream of random floats in [0.0, 1.0)."""
    return random_stream(**kwargs)

  def __bool__(self) -> bool:
    raise TypeError(
        'Truth value of a Stream is ambiguous; use bitwise operators '
        '(`&`, `|`, `~`, parenthesizing comparisons such as '
        '`(a == 1) & (b == 2)`) or Psyre combinators '
        '(e.g. ifthenelse, merge, when, Stream.max, or Stream.min).'
    )

  def __iter__(self) -> Iterator[Any]:
    raise TypeError(
        'Stream is not iterable in Stage 1; index elements explicitly via '
        'stream[i] or unpack multi-output ops defined with nout=...'
    )

  def __setitem__(self, key: Any, value: Any) -> None:
    """Mutates `self[key] = value` in place at each active tick via `@psyre_sequ`.

    Supports all Psyre mutable PyTree payloads (`list`, `dict`, `OrderedDict`,
    `bytearray`, writable `np.ndarray`, and custom mutable PyTrees implementing
    `__setitem__`), including dynamic `Stream`/thunk keys, slices, and values.
    Semantics are determined by the dataflow schedule (synchronized at cycle
    boundaries under `Timing.SYNC`) and are undefined when multiple
    `__setitem__` nodes race within a single clock cycle.

    Args:
      key: Index, key, slice, or `Stream`/PyTree of indices for assignment.
      value: Replacement value, `Stream`, thunk, or PyTree of values.
    """
    reject_sentinel(key, label='Stream.__setitem__ key')
    reject_sentinel(value, label='Stream.__setitem__ value')
    if not contains_stream_or_thunk(key, include_zero_arg_fn=True):
      reject_callable(key, label='Stream.__setitem__ key', reject_streams=True)
    if not contains_stream_or_thunk(value, include_zero_arg_fn=True):
      reject_callable(
          value, label='Stream.__setitem__ value', reject_streams=True
      )
    _stream_setitem(self, key, value)

  @psyre_comb(static_literals=True)
  def __getitem__(self, key: Any) -> Any:
    """Returns a pointwise element/slice/key projection of each stream tick."""
    return self[key]

  def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
    del dtype, copy
    raise TypeError(
        'Cannot convert a Psyre Stream to a NumPy array; use lifted NumPy '
        'operations during Stage 1, or run Scheduler.run() to obtain traces.'
    )

  def __array_ufunc__(
      self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
  ) -> Any:
    """Auto-lifts NumPy ufunc calls (NEP-13) to `@psyre_comb`."""
    reject_numpy_inplace_ufunc(ufunc, method, kwargs)
    if method not in NUMPY_UFUNC_METHODS:
      return NotImplemented
    if any(
        isinstance(arg, LazyThunk)
        and getattr(type(arg), '__array_ufunc__', None) is not None
        for arg in (*inputs, *kwargs.values())
    ):
      return NotImplemented
    uname = getattr(ufunc, '__name__', 'ufunc')
    target = ufunc if method == '__call__' else getattr(ufunc, method)
    op_name = uname if method == '__call__' else f'{uname}.{method}'
    return _lift_numpy_op(
        make_comb_step_func(target, name=op_name),
        inputs,
        kwargs,
        nout=ufunc_nout(ufunc, method),
    )

  def __array_function__(
      self,
      func: Any,
      types_arg: Any,
      args: tuple[Any, ...],
      kwargs: dict[str, Any],
  ) -> Any:
    """Auto-lifts NumPy array functions (NEP-18) to pure comb or impure sequ."""
    reject_numpy_mutating_func(func, kwargs)
    if any(
        issubclass(t, LazyThunk)
        and getattr(t, '__array_function__', None) is not None
        for t in types_arg
    ):
      return NotImplemented
    fname = getattr(func, '__name__', 'numpy_func')
    step_func = (
        make_comb_step_func(func, name=fname)
        if is_pure_numpy_func(func)
        else make_sequ_step_func(func, name=fname)
    )
    return _lift_numpy_op(step_func, args, kwargs)

  __add__ = _make_stream_binop('__add__', operator.add)
  __radd__ = _make_stream_binop('__radd__', operator.add, reflected=True)
  __sub__ = _make_stream_binop('__sub__', operator.sub)
  __rsub__ = _make_stream_binop('__rsub__', operator.sub, reflected=True)
  __mul__ = _make_stream_binop('__mul__', operator.mul)
  __rmul__ = _make_stream_binop('__rmul__', operator.mul, reflected=True)
  __matmul__ = _make_stream_binop('__matmul__', operator.matmul)
  __rmatmul__ = _make_stream_binop(
      '__rmatmul__', operator.matmul, reflected=True
  )
  __truediv__ = _make_stream_binop('__truediv__', operator.truediv)
  __rtruediv__ = _make_stream_binop(
      '__rtruediv__', operator.truediv, reflected=True
  )
  __floordiv__ = _make_stream_binop('__floordiv__', operator.floordiv)
  __rfloordiv__ = _make_stream_binop(
      '__rfloordiv__', operator.floordiv, reflected=True
  )
  __mod__ = _make_stream_binop('__mod__', operator.mod)
  __rmod__ = _make_stream_binop('__rmod__', operator.mod, reflected=True)
  __pow__ = _make_stream_binop('__pow__', operator.pow)
  __rpow__ = _make_stream_binop('__rpow__', operator.pow, reflected=True)
  __lshift__ = _make_stream_binop('__lshift__', operator.lshift)
  __rlshift__ = _make_stream_binop(
      '__rlshift__', operator.lshift, reflected=True
  )
  __rshift__ = _make_stream_binop('__rshift__', operator.rshift)
  __rrshift__ = _make_stream_binop(
      '__rrshift__', operator.rshift, reflected=True
  )
  __and__ = _make_stream_binop('__and__', operator.and_)
  __rand__ = _make_stream_binop('__rand__', operator.and_, reflected=True)
  __or__ = _make_stream_binop('__or__', operator.or_)
  __ror__ = _make_stream_binop('__ror__', operator.or_, reflected=True)
  __xor__ = _make_stream_binop('__xor__', operator.xor)
  __rxor__ = _make_stream_binop('__rxor__', operator.xor, reflected=True)
  __lt__ = _make_stream_binop('__lt__', operator.lt)
  __le__ = _make_stream_binop('__le__', operator.le)
  __eq__ = _make_stream_binop('__eq__', operator.eq)  # type: ignore[assignment]
  __ne__ = _make_stream_binop('__ne__', operator.ne)  # type: ignore[assignment]
  __gt__ = _make_stream_binop('__gt__', operator.gt)
  __ge__ = _make_stream_binop('__ge__', operator.ge)
  __pos__ = _make_stream_unaryop('__pos__', operator.pos)
  __neg__ = _make_stream_unaryop('__neg__', operator.neg)
  __abs__ = _make_stream_unaryop('__abs__', operator.abs)

  @psyre_comb
  def __invert__(self):
    # Python's `~bool` returns a signed int (`~True == -2`, `~False == -1`),
    # so map unary `~` on booleans to logical negation `not`.
    return (not self) if isinstance(self, bool) else ~self

  @psyre_comb
  def max(self, stream, *rest):
    """Returns the pointwise scalar maximum across two or more inputs."""
    return max(self, stream, *rest)

  @psyre_comb
  def min(self, stream, *rest):
    """Returns the pointwise scalar minimum across two or more inputs."""
    return min(self, stream, *rest)

  @psyre_comb
  def sum(self, *rest):
    """Returns the pointwise sum across inputs without a `0` seed."""
    return functools.reduce(operator.add, rest, self)


# Expose `Stream[T]` generic aliasing at runtime without forcing downstream
# bare `Stream` type annotations to be flagged as unparameterized generics.
setattr(Stream, '__class_getitem__', classmethod(types.GenericAlias))


class StreamPort:
  """Lightweight Stage-2 per-port read/write cursor over a Stream."""

  __slots__ = ('stream', 'index')

  stream: Stream
  index: int

  def __init__(self, stream: Stream):
    self.stream = stream
    self.index = 0

  def __str__(self) -> str:
    return f'{self.stream}@{self.index}'

  def try_pull_ready(self) -> Any:
    """Synchronously reads next slot if already available, else `UNREADY`."""
    stream = self.stream
    idx = self.index
    if stream.static:
      if stream._is_const:  # pylint: disable=protected-access
        result = stream._const_value  # pylint: disable=protected-access
      else:
        spec = stream.static_sequence
        assert spec is not None
        result = spec.value_at(idx)
      if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
        logger.debug(
            'pull %s, %s -> %s',
            stream._debug_tag(),  # pylint: disable=protected-access
            idx,
            format_tag(result),
        )
      self.index = idx + 1
      return result
    if idx < 0:
      raise ValueError(f'Stream index must be non-negative, got {idx}.')
    base = stream._seq_base  # pylint: disable=protected-access
    head = stream._head  # pylint: disable=protected-access
    if idx < base + head:
      raise RuntimeError(f'Stream slot {idx} was already evicted.')
    seq = stream.seq
    pos = idx - base
    seq_len = len(seq)
    if pos >= seq_len:
      return UNREADY
    result = seq[pos]
    if result is Bottom:
      raise RuntimeError('pull() must never observe Bottom.')
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'pull %s, %s -> %s',
          stream._debug_tag(),  # pylint: disable=protected-access
          idx,
          format_tag(result),
      )
    next_idx = idx + 1
    self.index = next_idx
    # Intentional hot-loop inline mirror of `Stream._evict_before` avoiding a
    # method call per single-reader pull.
    if stream._single_reader is self:  # pylint: disable=protected-access
      next_pos = pos + 1
      if next_pos == seq_len:
        seq.clear()
        stream._seq_base = next_idx  # pylint: disable=protected-access
        stream._head = 0  # pylint: disable=protected-access
      elif pos == head:
        seq[pos] = None
        stream._head = next_pos  # pylint: disable=protected-access
        if next_pos >= 64 and next_pos * 2 >= seq_len:
          del seq[:next_pos]
          stream._seq_base = base + next_pos  # pylint: disable=protected-access
          stream._head = 0  # pylint: disable=protected-access
      else:
        stream._evict_before(next_idx)  # pylint: disable=protected-access
    return result

  async def pull(self) -> Any:
    """Pulls the next value from the stream and advances the cursor."""
    idx = self.index
    stream = self.stream
    result = await stream.pull(idx)
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'pull %s, %s -> %s',
          stream._debug_tag(),  # pylint: disable=protected-access
          idx,
          format_tag(result),
      )
    self.index = idx + 1
    if stream._single_reader is self:  # pylint: disable=protected-access
      stream._evict_before(idx + 1)  # pylint: disable=protected-access
    return result

  def push(self, value: Any) -> None:
    """Pushes a value into the stream and advances the cursor."""
    idx = self.index
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'push %s, %s <- %s',
          self.stream._debug_tag(),  # pylint: disable=protected-access
          idx,
          format_tag(value),
      )
    self.stream.push(value, idx)
    self.index = idx + 1

  def skip(self) -> None:
    """Advances the read cursor past an active-tick discarded slot."""
    stream = self.stream
    idx = self.index
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'skip %s, %s',
          stream._debug_tag(),  # pylint: disable=protected-access
          idx,
      )
    self.index = idx + 1
    if stream._single_reader is self:  # pylint: disable=protected-access
      stream._evict_before(idx + 1)  # pylint: disable=protected-access

  def skip_absent(self) -> None:
    """Advances past an inactive (`Absent`) dynamic slot, preserving statics."""
    if not self.stream.static:
      self.skip()


def same_stream_or_const(a: Stream, b: Stream) -> bool:
  """Returns True when `a` and `b` are identical streams or equal constants."""
  if a is b:
    return True
  return (
      a.static_sequence is not None
      and b.static_sequence is not None
      and a.static_sequence.same_constant(b.static_sequence)
  )


def resolve_stream(stream_or_thunk: Any) -> Stream:
  """Resolves a deferred Stage-1 thunk or wraps a literal into a Stream.

  Stage-1 thunks (zero-argument functions and `LazyThunk` proxies) must resolve
  directly to a `Stream` instance (never to a callable, nested thunk, or bare
  non-`Stream` value). Non-thunk arguments are wrapped via `Stream(...)`.

  Args:
    stream_or_thunk: A `Stream`, a Stage-1 thunk evaluating to a `Stream`, or a
      literal/sequence wrapped via `Stream(...)`.

  Returns:
    The resolved `Stream` instance.

  Raises:
    TypeError: If a Stage-1 thunk resolves to a callable or non-`Stream` value.
  """
  if is_thunk(stream_or_thunk):
    resolved = force_thunk(stream_or_thunk)
    if not isinstance(resolved, Stream):
      if getattr(stream_or_thunk, '_psyre_allow_literal_stream', False):
        return Stream(resolved)
      raise TypeError(
          'Stage-1 thunk must resolve to a Stream instance, got '
          f'{type(resolved).__name__}.'
      )
    return resolved
  return Stream(stream_or_thunk)
