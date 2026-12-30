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
"""Psyre Stream handles, per-session SlotChannel buffers, and StreamPort cursors.

A `Stream` is either:

* **Dynamic** (`Stream()`): a Stage-1 handle populated at Stage-2 runtime via a
  per-session `SlotChannel` by a single producer `Node` (pushing `Absent` on
  inactive ticks under `Timing.SYNC`). Dynamic streams carry a concrete
  monomorphic synchronous clock (`base` or `clock(...)`).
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

from collections.abc import Callable, Iterator
import functools
import logging
import operator
import types
from typing import Any, TYPE_CHECKING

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
    Thunk,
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
    if isinstance(arg, Stream) or contains_stream_or_thunk(
        arg, include_zero_arg_fn=True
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


STREAM_BINARY_OPS: tuple[tuple[str, Callable[[Any, Any], Any]], ...] = (
    ('add', operator.add),
    ('sub', operator.sub),
    ('mul', operator.mul),
    ('matmul', operator.matmul),
    ('truediv', operator.truediv),
    ('floordiv', operator.floordiv),
    ('mod', operator.mod),
    ('pow', operator.pow),
    ('lshift', operator.lshift),
    ('rshift', operator.rshift),
    ('and', operator.and_),
    ('or', operator.or_),
    ('xor', operator.xor),
)
STREAM_COMPARISON_OPS: tuple[tuple[str, Callable[[Any, Any], Any]], ...] = (
    ('lt', operator.lt),
    ('le', operator.le),
    ('eq', operator.eq),
    ('ne', operator.ne),
    ('gt', operator.gt),
    ('ge', operator.ge),
)
STREAM_UNARY_OPS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ('pos', operator.pos),
    ('neg', operator.neg),
    ('abs', operator.abs),
)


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
  """Pure Stage-1 stream handle with pointwise operators.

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

  __slots__ = (
      'id',
      'name',
      'static',
      'static_sequence',
      '_is_const',
      '_const_value',
      '__weakref__',
  )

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
    """Initializes a Stream handle and registers it if Stage 1 is active.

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
        `Absent`/`Bottom` sentinels, or unresolved `Thunk` arguments.
      ValueError: When a static stream has an empty value sequence or an empty
        `period`.
      RuntimeError: When `clock=` is passed outside an active Stage-1
        `GraphBuilder`.
    """
    if clock is not UNSET and not is_thunk(clock):
      clock = as_clock_expr(clock)
    builder = active_builder.get()
    if isinstance(value, Stream) and period is UNSET:
      if clock is not UNSET and builder is None:
        raise RuntimeError(
            'Stream(clock=...) requires an active Stage-1 GraphBuilder.'
        )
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
    if clock is not UNSET and builder is None:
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
    """Initializes core Stage-1 Stream identity and static sequence spec."""
    self.id = Stream._id
    Stream._id += 1
    self.name = name
    self.static_sequence = spec
    self.static = spec is not None
    self._is_const = spec is not None and spec.is_one_periodic
    self._const_value = spec.const_value if self._is_const else UNSET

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
      source = Stream._new_detached(name=self.name, spec=spec)
      self.static = False
      self.static_sequence = None
      builder.add_static_stream_node(
          self, source, name=self.name, clock_polymorphic=clock_polymorphic
      )
    else:
      builder.add_stream(self, created_here=True)

  @classmethod
  def _new_detached(
      cls, *, name: str = '', spec: StaticSequence | None = None
  ) -> 'Stream':
    """Creates an unregistered `Stream` without touching the active builder."""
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
    return tag

  @property
  def is_one_periodic(self) -> bool:
    """True when this static stream repeats a single constant value (`[v]*`)."""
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
    """Returns `horizon` elements of a static `Stream`."""
    del pad_bottom
    if self.static_sequence is None:
      validate_non_negative_int(horizon, 'horizon')
      raise RuntimeError(
          'Dynamic Stream carries no runtime values outside a Scheduler '
          'session; use Scheduler.run() or SlotChannel.trace().'
      )
    return self.static_sequence.trace(horizon)

  @classmethod
  def constant(cls, value: Any, *, name: str = '') -> 'Stream':
    """Returns a 1-periodic constant `Stream` repeating `value` verbatim."""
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
    """Returns an `O(1)` static impulse stream emitting `True` once at `k`."""
    return cls(StaticSequence.once(k), name=name)

  @classmethod
  def on_base(cls, value: Any, *, name: str = '') -> 'Stream':
    """Anchors a static waveform or literal onto the global base clock `.`."""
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
    """Mutates `self[key] = value` in place at each active tick via `@psyre_sequ`."""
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
        isinstance(arg, Thunk)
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
        issubclass(t, Thunk)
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

  if TYPE_CHECKING:
    # Populated dynamically below from `STREAM_*_OPS`; declared here so
    # downstream static type checkers see every `Stream` operator dunder.
    # pylint: disable=multiple-statements
    def __add__(self, other: Any) -> 'Stream': ...
    def __radd__(self, other: Any) -> 'Stream': ...
    def __sub__(self, other: Any) -> 'Stream': ...
    def __rsub__(self, other: Any) -> 'Stream': ...
    def __mul__(self, other: Any) -> 'Stream': ...
    def __rmul__(self, other: Any) -> 'Stream': ...
    def __matmul__(self, other: Any) -> 'Stream': ...
    def __rmatmul__(self, other: Any) -> 'Stream': ...
    def __truediv__(self, other: Any) -> 'Stream': ...
    def __rtruediv__(self, other: Any) -> 'Stream': ...
    def __floordiv__(self, other: Any) -> 'Stream': ...
    def __rfloordiv__(self, other: Any) -> 'Stream': ...
    def __mod__(self, other: Any) -> 'Stream': ...
    def __rmod__(self, other: Any) -> 'Stream': ...
    def __pow__(self, other: Any) -> 'Stream': ...
    def __rpow__(self, other: Any) -> 'Stream': ...
    def __lshift__(self, other: Any) -> 'Stream': ...
    def __rlshift__(self, other: Any) -> 'Stream': ...
    def __rshift__(self, other: Any) -> 'Stream': ...
    def __rrshift__(self, other: Any) -> 'Stream': ...
    def __and__(self, other: Any) -> 'Stream': ...
    def __rand__(self, other: Any) -> 'Stream': ...
    def __or__(self, other: Any) -> 'Stream': ...
    def __ror__(self, other: Any) -> 'Stream': ...
    def __xor__(self, other: Any) -> 'Stream': ...
    def __rxor__(self, other: Any) -> 'Stream': ...
    def __lt__(self, other: Any) -> 'Stream': ...
    def __le__(self, other: Any) -> 'Stream': ...
    def __eq__(self, other: Any) -> 'Stream': ...  # type: ignore[override]
    def __ne__(self, other: Any) -> 'Stream': ...  # type: ignore[override]
    def __gt__(self, other: Any) -> 'Stream': ...
    def __ge__(self, other: Any) -> 'Stream': ...
    def __pos__(self) -> 'Stream': ...
    def __neg__(self) -> 'Stream': ...
    def __abs__(self) -> 'Stream': ...
    # pylint: enable=multiple-statements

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


class SlotChannel:
  """Per-session Stage-2 slot buffer backing one dynamic `Stream`.

  Supports two storage layouts so Stage-1 `Stream` stays immutable across
  concurrent or repeated `Scheduler` sessions:

  * **Dense mode** (`sparse=False`, default for `Domain.KAHN`): contiguous
    sliding-window list `[_seq_base + _head, _seq_base + len(_seq))` with
    in-order writes and optional Tier-2 sliding-window eviction across
    monotonic readers.
  * **Sparse mode** (`sparse=True`, used by `Domain.SCOTT`): arbitrary
    out-of-order single-assignment `dict[int, Any]` keyed by slot index.
  """

  __slots__ = (
      'stream',
      '_sparse',
      '_on_fill',
      '_slots',
      '_filled_prefix',
      '_seq',
      '_seq_base',
      '_head',
      '_evict_enabled',
      '_readers',
      '_single_reader',
      '_evict_stride',
      '_evict_countdown',
  )

  stream: Stream
  _sparse: bool
  _on_fill: Callable[[Stream, int, Any], None] | None
  _slots: dict[int, Any] | None
  _filled_prefix: int
  _seq: list[Any] | None
  _seq_base: int
  _head: int
  _evict_enabled: bool
  _readers: list[Any] | None
  _single_reader: Any
  _evict_stride: int
  _evict_countdown: int

  def __init__(
      self,
      stream: Stream,
      *,
      sparse: bool = False,
      on_fill: Callable[[Stream, int, Any], None] | None = None,
  ):
    if stream.static:
      raise RuntimeError('Cannot create a SlotChannel for a static stream.')
    self.stream = stream
    self._sparse = sparse
    self._on_fill = on_fill
    self._slots = {} if sparse else None
    self._filled_prefix = 0
    self._seq = None if sparse else []
    self._seq_base = 0
    self._head = 0
    self._evict_enabled = False
    self._readers = None
    self._single_reader = None
    self._evict_stride = 1
    self._evict_countdown = 0

  @property
  def slots(self) -> dict[int, Any]:
    """Returns the sparse slot mapping (sparse mode only)."""
    if self._slots is None:
      raise RuntimeError('SlotChannel.slots is only available in sparse mode.')
    return self._slots

  @property
  def pushed_count(self) -> int:
    """Total logical slots pushed onto a dense `SlotChannel`."""
    if self._seq is None:
      raise RuntimeError(
          'SlotChannel.pushed_count is only available in dense mode.'
      )
    return self._seq_base + len(self._seq)

  @property
  def buffered_len(self) -> int:
    """Number of currently live buffered slots retained in memory."""
    if self._sparse:
      assert self._slots is not None
      return len(self._slots)
    assert self._seq is not None
    return len(self._seq) - self._head

  @property
  def filled_prefix(self) -> int:
    """Length of the contiguous filled prefix `[0, k)` on this channel."""
    return self._filled_prefix if self._sparse else self.pushed_count

  def configure_eviction(self, readers: list[Any]) -> None:
    """Enables sliding-window slot eviction for an unprobed dense channel."""
    if self._sparse:
      return
    self._evict_enabled = True
    self._readers = list(readers)
    self._single_reader = self._readers[0] if len(self._readers) == 1 else None
    self._evict_stride = min(max(8, len(self._readers) * 2), 64)
    self._evict_countdown = self._evict_stride

  def _evict_before(self, target: int) -> None:
    """Reclaims stored dynamic slots with logical index `< target`."""
    rel = target - self._seq_base
    head = self._head
    if rel <= head:
      return
    seq = self._seq
    assert seq is not None
    seq_len = len(seq)
    if rel >= seq_len:
      seq.clear()
      self._seq_base += seq_len
      self._head = 0
      return
    # Hysteresis compaction avoids O(n) `list.pop(0)` / prefix shifts per tick.
    if rel >= 64 and rel * 2 >= seq_len:
      del seq[:rel]
      self._seq_base += rel
      self._head = 0
      return
    for pos in range(head, rel):
      seq[pos] = None
    self._head = rel

  def slot_at(self, index: int) -> Any:
    """Returns the value stored at `index`, or `Bottom` if not yet filled."""
    if self._sparse:
      assert self._slots is not None
      return self._slots.get(index, Bottom)
    assert self._seq is not None
    pos = index - self._seq_base
    if index >= 0 and pos < self._head:
      raise RuntimeError(
          f'Cannot read evicted slot {index} on channel '
          f'(earliest retained slot is {self._seq_base + self._head}).'
      )
    if pos < 0 or pos >= len(self._seq):
      return Bottom
    return self._seq[pos]

  def trace(
      self,
      horizon: int,
      *,
      pad_bottom: bool = False,
      elide_trailing: bool = False,
  ) -> list[Any]:
    """Materializes a trace list up to `horizon` from this channel."""
    validate_non_negative_int(horizon, 'horizon')
    if pad_bottom or self._sparse:
      sched = active_scheduler.get()
      if active_builder.get() is not None or (
          sched is not None and sched.is_active_run()
      ):
        raise RuntimeError(
            'SlotChannel.trace(pad_bottom=True) can only be used after a '
            'Scheduler run completes.'
        )
    if self._sparse:
      assert self._slots is not None
      if elide_trailing:
        end = max((k for k in self._slots if k < horizon), default=-1) + 1
      else:
        end = horizon
      return [self._slots.get(k, Bottom) for k in range(end)]
    if self._seq_base or self._head:
      raise RuntimeError(
          'Full trace unavailable for evicted intermediate stream.'
      )
    seq = self._seq
    assert seq is not None
    if pad_bottom and not elide_trailing:
      if horizon < len(seq):
        raise ValueError(
            f'Cannot pad trace to horizon {horizon} < pushed count {len(seq)}.'
        )
      if len(seq) < horizon:
        return [*seq, *([Bottom] * (horizon - len(seq)))]
    return list(seq)

  def push(self, value: Any, index: int) -> None:
    """Stores a single-assignment value at `index` and notifies listeners."""
    if type(value) not in BUILTIN_SCALAR_TYPES:
      if value is Bottom:
        raise TypeError(
            'Bottom cannot be pushed; only used to pad traces to horizon.'
        )
      if value is not Absent:
        reject_callable(value, label='Stream value', reject_streams=True)
    # Reject bool (subclass of int) without two isinstance calls.
    if type(index) is not int or index < 0:  # pylint: disable=unidiomatic-typecheck
      validate_non_negative_int(index, 'Stream index')
    if self._sparse:
      slots = self._slots
      assert slots is not None
      if index in slots:
        tag = self.stream._debug_tag()  # pylint: disable=protected-access
        raise RuntimeError(f'Slot {index} of {tag} filled twice.')
      slots[index] = value
      if index == self._filled_prefix:
        prefix = index + 1
        while prefix in slots:
          prefix += 1
        self._filled_prefix = prefix
    else:
      seq = self._seq
      assert seq is not None
      pushed = self._seq_base + len(seq)
      if index != pushed:
        raise RuntimeError(
            f'Out-of-order push at slot {index}; expected {pushed}.'
        )
      if self._evict_enabled:
        single = self._single_reader
        if single.index > pushed if single is not None else not self._readers:
          if seq:
            seq.clear()
            self._head = 0
          self._seq_base = pushed + 1
        else:
          seq.append(value)
          if single is None:
            self._evict_countdown -= 1
            if self._evict_countdown <= 0:
              self._evict_countdown = self._evict_stride
              assert self._readers is not None
              self._evict_before(min(r.index for r in self._readers))
      else:
        seq.append(value)
    if self._on_fill is not None:
      self._on_fill(self.stream, index, value)


class StreamPort:
  """Unified Stage-2 per-port cursor over a static `Stream` or `SlotChannel`."""

  __slots__ = ('stream', '_channel', 'index')

  stream: Stream
  _channel: SlotChannel | None
  index: int

  def __init__(
      self,
      stream: Stream,
      channel: SlotChannel | None = None,
      index: int = 0,
  ):
    if stream.static:
      self._channel = None
    else:
      if channel is None:
        raise RuntimeError('Dynamic StreamPort requires a SlotChannel.')
      self._channel = channel
    self.stream = stream
    self.index = index

  def __str__(self) -> str:
    return f'{self.stream._debug_tag()}@{self.index}'  # pylint: disable=protected-access

  def try_pull_ready(self) -> Any:
    """Synchronously reads next slot if already available, else `UNREADY`."""
    idx = self.index
    # Reject bool (subclass of int) without two isinstance calls.
    if type(idx) is not int or idx < 0:  # pylint: disable=unidiomatic-typecheck
      validate_non_negative_int(idx, 'Stream index')
    ch = self._channel
    if ch is not None:
      if ch._sparse:  # pylint: disable=protected-access
        slots = ch._slots  # pylint: disable=protected-access
        assert slots is not None
        result = slots.get(idx, UNREADY)
        if result is UNREADY:
          return UNREADY
        if result is Bottom:
          raise RuntimeError('pull() must never observe Bottom.')
        if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
          logger.debug(
              'pull %s, %s -> %s',
              self.stream._debug_tag(),  # pylint: disable=protected-access
              idx,
              format_tag(result),
          )
        self.index = idx + 1
        return result
      base = ch._seq_base  # pylint: disable=protected-access
      head = ch._head  # pylint: disable=protected-access
      pos = idx - base
      if pos < head:
        raise RuntimeError(f'Stream slot {idx} was already evicted.')
      seq = ch._seq  # pylint: disable=protected-access
      assert seq is not None
      seq_len = len(seq)
      if pos >= seq_len:
        return UNREADY
      result = seq[pos]
      if result is Bottom:
        raise RuntimeError('pull() must never observe Bottom.')
      if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
        logger.debug(
            'pull %s, %s -> %s',
            self.stream._debug_tag(),  # pylint: disable=protected-access
            idx,
            format_tag(result),
        )
      next_idx = idx + 1
      self.index = next_idx
      # O(1) non-compacting single-reader fast path; compaction delegates to
      # `SlotChannel._evict_before` so hysteresis lives in one place.
      if ch._single_reader is self:  # pylint: disable=protected-access
        next_pos = pos + 1
        if next_pos == seq_len:
          seq.clear()
          ch._seq_base = next_idx  # pylint: disable=protected-access
          ch._head = 0  # pylint: disable=protected-access
        elif pos == head and next_pos < 64:
          seq[pos] = None
          ch._head = next_pos  # pylint: disable=protected-access
        else:
          ch._evict_before(next_idx)  # pylint: disable=protected-access
      return result
    stream = self.stream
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

  def push(self, value: Any) -> None:
    """Pushes a value into the backing `SlotChannel` and advances the cursor."""
    ch = self._channel
    if ch is None:
      raise RuntimeError('Cannot push to a static stream.')
    idx = self.index
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'push %s, %s <- %s',
          self.stream._debug_tag(),  # pylint: disable=protected-access
          idx,
          format_tag(value),
      )
    ch.push(value, idx)
    self.index = idx + 1

  def skip(self) -> None:
    """Advances the read cursor past an active-tick discarded slot."""
    idx = self.index
    if type(idx) is not int or idx < 0:  # pylint: disable=unidiomatic-typecheck
      validate_non_negative_int(idx, 'Stream index')
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'skip %s, %s',
          self.stream._debug_tag(),  # pylint: disable=protected-access
          idx,
      )
    self.index = idx + 1
    ch = self._channel
    if ch is not None and ch._single_reader is self:  # pylint: disable=protected-access
      ch._evict_before(idx + 1)  # pylint: disable=protected-access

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
  """Resolves a deferred Stage-1 thunk or wraps a literal into a Stream."""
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


for _op_name, _op_fn in STREAM_BINARY_OPS:
  _dunder = f'__{_op_name}__'
  _rdunder = f'__r{_op_name}__'
  setattr(Stream, _dunder, _make_stream_binop(_dunder, _op_fn))
  setattr(
      Stream, _rdunder, _make_stream_binop(_rdunder, _op_fn, reflected=True)
  )
for _op_name, _op_fn in STREAM_COMPARISON_OPS:
  _dunder = f'__{_op_name}__'
  setattr(Stream, _dunder, _make_stream_binop(_dunder, _op_fn))
for _op_name, _op_fn in STREAM_UNARY_OPS:
  _dunder = f'__{_op_name}__'
  setattr(Stream, _dunder, _make_stream_unaryop(_dunder, _op_fn))
