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
"""Value-erased clock references, relational predicates, and inline directives.

Provides flat value-erased `ClockRef` values (`BASE_CLOCK_REF`, `on(b)`,
`clock(s)`, `>>`, `~`) and the `assume.<rel>` / `check.<rel>` DSL:

  * `eq(c1, c2)` — pointwise clock coincidence (`∀t. c1(t) <=> c2(t)`).
  * `exclusive(c1, ..., ck)` — pairwise mutual exclusion.
  * `synchronizable(c1, c2, bound=None, strict=False)` — precedence
    (`#_t(c1) >= #_t(c2)`, or strict `#_{t-1}(c1) >= #_t(c2)` when
    `strict=True`) with optional bounded backlog
    (`#_t(c1) - #_t(c2) <= bound`).
  * `periodic(c, word, within=BASE_CLOCK_REF)` — static periodic activation.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Iterator
import dataclasses
from typing import Any, Literal

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    ArmScope,
    WhenSelector,
    active_builder,
    arm_stack,
    force_thunk,
    is_thunk,
    reset_stack,
)
from psyre.payload import (
    is_dynamic_leaf,
    is_int_axis,
    is_stream_obj,
    validate_non_negative_int,
)
from psyre.periodic_clock import PeriodicWord

# pylint: enable=g-importing-member,g-multiple-import


class ClockContractError(RuntimeError):
  """Raised when a Stage-2 synchronous observer catches a violated `assume`."""

  def __init__(
      self,
      message: str,
      *,
      predicate: ClockPredicate | None = None,
      tick: int | None = None,
  ) -> None:
    super().__init__(message)
    self.predicate = predicate
    self.tick = tick


class ClockContradictionError(ValueError):
  """Raised when assumed/derived clock facts are mutually contradictory."""


def _format_stream_ref(stream: Any) -> str:
  if is_stream_obj(stream):
    return stream.name or f's{stream.id}'
  return '<thunk>'


def _stream_ref_key(obj: Any, caller: str) -> int:
  """Validates `obj` as a `Stream` or Stage-1 thunk and returns its hash key."""
  if not is_dynamic_leaf(obj):
    raise TypeError(
        f'{caller} expects a Stream or Stage-1 thunk, got {type(obj).__name__}.'
    )
  return obj.id if is_stream_obj(obj) else id(obj)


def _force_if_thunk(val: Any, force_fn: Callable[[Any], Any]) -> Any:
  """Forces `val` via `force_fn` when it is a Stage-1 thunk."""
  return force_fn(val) if is_thunk(val) else val


# ---------------------------------------------------------------------------
# Flat Value-Erased Clock References (`on`, `clock`, `>>`, `~`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class ClockRefStep:
  """Atomic `ClockRef` step: `clock(stream)` (`selector=None`) or `on(stream)`."""

  stream: Any = dataclasses.field(compare=False)
  selector: WhenSelector | None = None
  _stream_key: int = dataclasses.field(init=False, repr=False)

  def __post_init__(self) -> None:
    caller = 'clock()' if self.selector is None else 'on()'
    object.__setattr__(
        self, '_stream_key', _stream_ref_key(self.stream, caller)
    )

  @property
  def is_presence(self) -> bool:
    return self.selector is None

  def __invert__(self) -> ClockRefStep:
    if self.selector is None:
      raise TypeError(f'Cannot negate clock reference {self}.')
    return ClockRefStep(self.stream, self.selector.negate())

  def __str__(self) -> str:
    label = _format_stream_ref(self.stream)
    if self.selector is None:
      return f'clock({label})'
    return self.selector.format(label, prefix='on')


@dataclasses.dataclass(frozen=True, slots=True)
class ClockRef:
  """Flat source-level value-erased clock reference (`base` when empty)."""

  parts: tuple[ClockRefStep, ...] = ()

  @property
  def is_base(self) -> bool:
    return not self.parts

  def __rshift__(self, other: Any) -> ClockRef:
    if isinstance(other, ClockRef):
      if not self.parts:
        return other
      if not other.parts:
        return self
      return ClockRef(self.parts + other.parts)
    return NotImplemented

  def __invert__(self) -> ClockRef:
    if not self.parts:
      raise TypeError('Cannot negate BASE_CLOCK_REF.')
    return ClockRef((*self.parts[:-1], ~self.parts[-1]))

  def __str__(self) -> str:
    return 'base' if not self.parts else ' >> '.join(str(p) for p in self.parts)

  def __repr__(self) -> str:
    return 'BASE_CLOCK_REF' if not self.parts else str(self)


BASE_CLOCK_REF = ClockRef()


def chain_clock_refs(*parts: ClockRef) -> ClockRef:
  """Flattens and chains `ClockRef` objects via `>>`."""
  flat: list[ClockRefStep] = []
  for part in parts:
    flat.extend(as_clock_ref(part).parts)
  return ClockRef(tuple(flat)) if flat else BASE_CLOCK_REF


def on(cond: Any) -> ClockRef:
  """Defines the boolean subclock `on(cond)` where `cond` is True."""
  return ClockRef((ClockRefStep(cond, WhenSelector(is_boolean=True)),))


def when_selector_to_clock_ref(stream: Any, selector: WhenSelector) -> ClockRef:
  """Converts `(stream, WhenSelector)` into a single-step `ClockRef`."""
  return ClockRef((ClockRefStep(stream, selector),))


def clock(stream: Any) -> ClockRef:
  """Returns a `ClockRef` for the activation clock of `stream`."""
  return ClockRef((ClockRefStep(stream, None),))


def as_clock_ref(obj: Any) -> ClockRef:
  """Validates `obj` as a `ClockRef` (rejects bare `Stream` for clarity)."""
  if isinstance(obj, ClockRef):
    return obj
  if is_stream_obj(obj):
    raise TypeError(
        'Clock predicates require an explicit ClockRef: use on(b) for the '
        'subclock where boolean stream b is True, or clock(s) for the '
        'activation clock of stream s (got bare Stream '
        f'{_format_stream_ref(obj)!r}).'
    )
  raise TypeError(
      'Expected a ClockRef (on(...), clock(...), or BASE_CLOCK_REF), '
      f'got {type(obj).__name__}.'
  )


def iter_clock_ref_streams(ref: ClockRef) -> Iterator[Any]:
  """Yields every `Stream` or thunk referenced inside `ref`."""
  for part in ref.parts:
    yield part.stream


def remap_clock_ref(
    ref: ClockRef,
    resolve_stream_fn: Callable[[Any], Any],
    *,
    force_fn: Callable[[Any], Any] = force_thunk,
) -> ClockRef:
  """Forces Stage-1 thunks and remaps streams inside `ref`."""
  if not ref.parts:
    return ref
  return ClockRef(
      tuple(
          ClockRefStep(
              resolve_stream_fn(_force_if_thunk(part.stream, force_fn)),
              part.selector,
          )
          for part in ref.parts
      )
  )


# ---------------------------------------------------------------------------
# Relational Clock Predicate AST (Internal Dataclasses)
# ---------------------------------------------------------------------------


class ClockPredicate(abc.ABC):
  """Base class for relational clock predicates."""

  @abc.abstractmethod
  def refs(self) -> Iterator[ClockRef]:
    """Yields every `ClockRef` carried by this predicate."""

  @abc.abstractmethod
  def map_refs(self, fn: Callable[[ClockRef], ClockRef]) -> ClockPredicate:
    """Returns a copy with every `ClockRef` transformed by `fn`."""


@dataclasses.dataclass(frozen=True, slots=True)
class EqPredicate(ClockPredicate):
  """Pointwise clock equality `∀t. lhs(t) <=> rhs(t)`."""

  lhs: ClockRef
  rhs: ClockRef

  def __post_init__(self) -> None:
    as_clock_ref(self.lhs)
    as_clock_ref(self.rhs)

  def refs(self) -> Iterator[ClockRef]:
    yield self.lhs
    yield self.rhs

  def map_refs(self, fn: Callable[[ClockRef], ClockRef]) -> EqPredicate:
    return EqPredicate(fn(self.lhs), fn(self.rhs))

  def __str__(self) -> str:
    return f'eq({self.lhs}, {self.rhs})'


@dataclasses.dataclass(frozen=True, slots=True)
class ExclusivePredicate(ClockPredicate):
  """Pairwise mutual exclusion among 2 or more clock references."""

  clocks: tuple[ClockRef, ...]

  def __post_init__(self) -> None:
    clocks = tuple(as_clock_ref(c) for c in self.clocks)
    if len(clocks) < 2:
      raise ValueError('exclusive() requires at least 2 clock references.')
    object.__setattr__(self, 'clocks', clocks)

  def refs(self) -> Iterator[ClockRef]:
    yield from self.clocks

  def map_refs(self, fn: Callable[[ClockRef], ClockRef]) -> ExclusivePredicate:
    return ExclusivePredicate(tuple(fn(c) for c in self.clocks))

  def __str__(self) -> str:
    return f'exclusive({", ".join(str(c) for c in self.clocks)})'


@dataclasses.dataclass(frozen=True, slots=True)
class SynchronizablePredicate(ClockPredicate):
  """Cumulative precedence and optional bounded backlog (`bound >= 0`)."""

  producer: ClockRef
  consumer: ClockRef
  bound: int | None = None
  strict: bool = False

  def __post_init__(self) -> None:
    as_clock_ref(self.producer)
    as_clock_ref(self.consumer)
    if self.bound is not None:
      validate_non_negative_int(self.bound, 'synchronizable bound')
    object.__setattr__(self, 'strict', bool(self.strict))

  def refs(self) -> Iterator[ClockRef]:
    yield self.producer
    yield self.consumer

  def map_refs(
      self, fn: Callable[[ClockRef], ClockRef]
  ) -> SynchronizablePredicate:
    return SynchronizablePredicate(
        fn(self.producer),
        fn(self.consumer),
        bound=self.bound,
        strict=self.strict,
    )

  def __str__(self) -> str:
    parts = [str(self.producer), str(self.consumer)]
    if self.bound is not None:
      parts.append(f'bound={self.bound}')
    if self.strict:
      parts.append('strict=True')
    return f'synchronizable({", ".join(parts)})'


@dataclasses.dataclass(frozen=True, slots=True)
class PeriodicPredicate(ClockPredicate):
  """Static periodicity `word` of `target` relative to `within`."""

  target: ClockRef
  word: PeriodicWord
  within: ClockRef = BASE_CLOCK_REF

  def __post_init__(self) -> None:
    as_clock_ref(self.target)
    if not isinstance(self.word, PeriodicWord):
      raise TypeError(
          'periodic() word must be a PeriodicWord, got '
          f'{type(self.word).__name__}.'
      )
    as_clock_ref(self.within)

  def refs(self) -> Iterator[ClockRef]:
    yield self.target
    if not self.within.is_base:
      yield self.within

  def map_refs(self, fn: Callable[[ClockRef], ClockRef]) -> PeriodicPredicate:
    return PeriodicPredicate(fn(self.target), self.word, within=fn(self.within))

  def __str__(self) -> str:
    if not self.within.is_base:
      return f'periodic({self.target}, {self.word}, within={self.within})'
    return f'periodic({self.target}, {self.word})'


def make_synchronizable(
    c1: ClockRef,
    c2: ClockRef,
    *,
    bound: int | None = None,
    strict: bool = False,
) -> EqPredicate | SynchronizablePredicate:
  """Constructs a synchronizability predicate, folding `bound=0` to `eq`."""
  if is_int_axis(bound) and bound == 0 and not strict:
    return EqPredicate(c1, c2)
  return SynchronizablePredicate(c1, c2, bound=bound, strict=strict)


def make_periodic(
    c: ClockRef,
    word: PeriodicWord,
    *,
    within: ClockRef = BASE_CLOCK_REF,
) -> EqPredicate | PeriodicPredicate:
  """Constructs a periodic predicate, folding `(t)*` to `eq(c, within)`."""
  if isinstance(word, PeriodicWord) and word.is_all_true:
    return EqPredicate(c, within)
  return PeriodicPredicate(c, word, within=within)


def iter_predicate_streams(pred: ClockPredicate) -> Iterator[Any]:
  """Yields every `Stream` or thunk referenced anywhere inside `pred`."""
  for ref in pred.refs():
    yield from iter_clock_ref_streams(ref)


# ---------------------------------------------------------------------------
# Inline Directives: `assume.<rel>(...)` and `check.<rel>(...)`
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class PredicateDirective:
  """Scoped `assume` or `check` directive recorded on a `Graph`."""

  kind: Literal['assume', 'check']
  predicate: ClockPredicate
  arms: tuple[ArmScope, ...] = ()
  resets: tuple[Any, ...] = ()
  label: str = ''

  def __str__(self) -> str:
    tag = f' [{self.label}]' if self.label else ''
    return f'{self.kind}({self.predicate}){tag}'


def record_directive(
    kind: Literal['assume', 'check'],
    predicate: ClockPredicate,
    *,
    label: str = '',
) -> PredicateDirective:
  """Captures scope stacks and records a directive on the active builder."""
  if not isinstance(predicate, ClockPredicate):
    raise TypeError(
        f'{kind}() expects a ClockPredicate, got {type(predicate).__name__}.'
    )
  builder = active_builder.get()
  directive = PredicateDirective(
      kind=kind,
      predicate=predicate,
      arms=arm_stack.get() if builder is not None else (),
      resets=reset_stack.get() if builder is not None else (),
      label=label,
  )
  if builder is not None and hasattr(builder, 'record_clock_predicate'):
    builder.record_clock_predicate(directive)
  return directive


def remap_predicate_directive(
    directive: PredicateDirective,
    resolve_stream_fn: Callable[[Any], Any],
    *,
    is_live: Callable[[Any], bool] | None = None,
    resolve_reset_fn: Callable[[int, Any], Any] | None = None,
    force_fn: Callable[[Any], Any] = force_thunk,
    arm_cache: dict[int, ArmScope] | None = None,
) -> PredicateDirective | None:
  """Forces thunks and remaps streams in `directive`, returning None if pruned."""
  remapped_pred = directive.predicate.map_refs(
      lambda ref: remap_clock_ref(ref, resolve_stream_fn, force_fn=force_fn)
  )
  if is_live is not None:
    if isinstance(remapped_pred, ExclusivePredicate):
      live_clocks = tuple(
          ref
          for ref in remapped_pred.clocks
          if all(
              not is_stream_obj(s) or is_live(s)
              for s in iter_clock_ref_streams(ref)
          )
      )
      if len(live_clocks) < 2:
        return None
      remapped_pred = ExclusivePredicate(live_clocks)
    else:
      for s in iter_predicate_streams(remapped_pred):
        if is_stream_obj(s) and not is_live(s):
          return None
  resets: list[Any] = []
  for r_idx, raw_r in enumerate(directive.resets):
    if resolve_reset_fn is not None:
      r_s = resolve_reset_fn(r_idx, raw_r)
    else:
      forced_r = _force_if_thunk(raw_r, force_fn)
      r_s = resolve_stream_fn(forced_r) if is_stream_obj(forced_r) else forced_r
    if is_live is not None and is_stream_obj(r_s) and not is_live(r_s):
      return None
    resets.append(r_s)
  remapped_arms: list[ArmScope] = []
  for a in directive.arms:
    raw_c = _force_if_thunk(a.cond, force_fn)
    c_s = resolve_stream_fn(raw_c) if is_stream_obj(raw_c) else raw_c
    if is_live is not None and is_stream_obj(c_s) and not is_live(c_s):
      return None
    cached = arm_cache.get(id(a)) if arm_cache is not None else None
    if cached is not None and cached.cond is c_s:
      remapped_arms.append(cached)
    else:
      new_scope = dataclasses.replace(a, cond=c_s) if c_s is not a.cond else a
      if arm_cache is not None and new_scope is not a:
        arm_cache[id(a)] = new_scope
      remapped_arms.append(new_scope)
  return PredicateDirective(
      kind=directive.kind,
      predicate=remapped_pred,
      arms=tuple(remapped_arms),
      resets=tuple(resets),
      label=directive.label,
  )


def iter_directive_streams(directive: PredicateDirective) -> Iterator[Any]:
  """Yields every `Stream` or thunk referenced by `directive`, arms, and resets."""
  yield from iter_predicate_streams(directive.predicate)
  for a in directive.arms:
    if is_dynamic_leaf(a.cond):
      yield a.cond
  for r in directive.resets:
    if is_dynamic_leaf(r):
      yield r


class _DirectiveNamespace:
  """User-facing namespace exposing clock relation helpers for `assume`/`check`."""

  __slots__ = ('_kind',)

  def __init__(self, kind: Literal['assume', 'check']) -> None:
    self._kind = kind

  def eq(
      self, c1: ClockRef, c2: ClockRef, *, label: str = ''
  ) -> PredicateDirective:
    """Records `eq(c1, c2)` (`∀t. c1(t) <=> c2(t)`)."""
    return record_directive(self._kind, EqPredicate(c1, c2), label=label)

  def exclusive(
      self, *clocks: ClockRef, label: str = ''
  ) -> PredicateDirective:
    """Records pairwise mutual exclusion among `clocks`."""
    return record_directive(
        self._kind, ExclusivePredicate(clocks), label=label
    )

  def synchronizable(
      self,
      c1: ClockRef,
      c2: ClockRef,
      *,
      bound: int | None = None,
      strict: bool = False,
      label: str = '',
  ) -> PredicateDirective:
    """Records `synchronizable(c1, c2, bound=None, strict=False)`."""
    return record_directive(
        self._kind,
        make_synchronizable(c1, c2, bound=bound, strict=strict),
        label=label,
    )

  def periodic(
      self,
      c: ClockRef,
      word: PeriodicWord,
      *,
      within: ClockRef = BASE_CLOCK_REF,
      label: str = '',
  ) -> PredicateDirective:
    """Records `periodic(c, word, within=BASE_CLOCK_REF)`."""
    return record_directive(
        self._kind, make_periodic(c, word, within=within), label=label
    )


assume = _DirectiveNamespace('assume')
check = _DirectiveNamespace('check')


def clock_spec_to_predicate(
    stream: Any,
    spec: Any,
    *,
    allow_stream: bool = False,
    label: str = 'Stream(clock=...)',
) -> ClockPredicate:
  """Converts a `ClockRef`, `PeriodicWord`, or optional `Stream` clock spec."""
  if isinstance(spec, PeriodicWord):
    return make_periodic(clock(stream), spec)
  if isinstance(spec, ClockRef):
    return EqPredicate(clock(stream), spec)
  if allow_stream and is_stream_obj(spec):
    return EqPredicate(clock(stream), clock(spec))
  expected = (
      'a ClockRef, PeriodicWord, or Stream'
      if allow_stream
      else 'a ClockRef or PeriodicWord'
  )
  raise TypeError(f'{label} expects {expected}, got {type(spec).__name__}.')
