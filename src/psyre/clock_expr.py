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
"""Source-level dependent and polymorphic periodic clock expression AST.

Provides the direct Python `ClockExpr` combinators matching Psyre's unified
printed clock syntax (`base`, `clock(c)`, `clock(~c)`, `clock(s == v)`,
`clock(s in {...})`, `?b`, `>>`, and `PeriodicWord` `u(v)*`), plus optional
Stage-1 stream clock annotations (`with_clock`, `check_clock`) and clock
constraints (`clock_eq`, `assume_exclusive`, `check_exclusive`,
`check_partition`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import dataclasses
import itertools
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    TagKey,
    UNSET,
    active_builder,
    force_thunk,
    format_tag,
    is_thunk,
    node_scope_stack,
    reject_sentinel,
    reset_stack,
    tag_key,
    tag_sort_key,
)
from psyre.payload import (
    is_stream_obj,
    reject_callable,
)
from psyre.periodic_clock import (
    ALWAYS_FALSE,
    ALWAYS_TRUE,
    PeriodicWord,
    flatten,
)

# pylint: enable=g-importing-member,g-multiple-import

_VAR_COUNTER = itertools.count(1)
_SYM_COUNTER = itertools.count(1)


def _format_stream_ref(stream: Any) -> str:
  if is_stream_obj(stream):
    return stream.name or f'S_{stream.id}'
  return repr(stream)


class ClockExpr:
  """Base class for immutable Stage-1 source-level clock expressions."""

  __slots__ = ()
  _psyre_is_clock_expr: bool = True

  def format_expr(self) -> str:
    """Formats this clock expression in unified Psyre clock syntax."""
    raise NotImplementedError

  def __rshift__(self, other: Any) -> ClockExpr:
    if isinstance(other, (ClockExpr, PeriodicWord)):
      return chain_clocks(self, as_clock_expr(other))
    return NotImplemented

  def __rrshift__(self, other: Any) -> ClockExpr:
    if isinstance(other, (ClockExpr, PeriodicWord)):
      return chain_clocks(as_clock_expr(other), self)
    return NotImplemented

  def __invert__(self) -> ClockExpr:
    raise TypeError(
        f'Cannot negate clock expression {self.format_expr()!r} '
        f'({type(self).__name__}).'
    )

  def __str__(self) -> str:
    return self.format_expr()


class BaseClockExpr(ClockExpr):
  """Singleton representing the global base clock `base`."""

  __slots__ = ()

  def format_expr(self) -> str:
    return 'base'

  def __invert__(self) -> ClockExpr:
    return PeriodicClockExpr(ALWAYS_FALSE)

  def __eq__(self, other: Any) -> bool:
    if isinstance(other, BaseClockExpr):
      return True
    if isinstance(other, PeriodicClockExpr):
      return other.word.is_all_true
    if isinstance(other, PeriodicWord):
      return other.is_all_true
    return NotImplemented

  def __hash__(self) -> int:
    return hash(ALWAYS_TRUE)

  def __repr__(self) -> str:
    return 'BASE_CLOCK_EXPR'


BASE_CLOCK_EXPR = BaseClockExpr()


class ClockVar(ClockExpr):
  """Polymorphic clock variable (`?b`) with unique per-instance identity."""

  __slots__ = ('name', 'uid')

  name: str
  uid: int

  def __init__(self, name: str = ''):
    """Initializes a fresh polymorphic clock variable.

    Each call produces a distinct variable identity so separate helper calls
    using the same human-readable label (e.g. `ClockVar('b')`) never capture
    one another.

    Args:
      name: Optional human-readable variable name (leading `?` stripped).
    """
    if not isinstance(name, str):
      raise TypeError(
          f'ClockVar name must be str, got {type(name).__name__}.'
      )
    cleaned = name.strip().lstrip("?'").strip()
    uid = next(_VAR_COUNTER)
    self.name = cleaned or f'v{uid}'
    self.uid = uid

  def format_expr(self) -> str:
    return f'?{self.name}'

  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ClockVar):
      return NotImplemented
    return self.uid == other.uid

  def __hash__(self) -> int:
    return hash(('ClockVar', self.uid))

  def __repr__(self) -> str:
    return f'ClockVar({self.name!r})'


class ClockSym(ClockExpr):
  """Value-erased abstract dependent clock symbol (`clock(sym)` / `~sym`)."""

  __slots__ = ('name', 'negated', 'uid')

  name: str
  negated: bool
  uid: int

  def __init__(
      self, name: str, *, negated: bool = False, _uid: int | None = None
  ):
    """Initializes a fresh value-erased dependent clock symbol.

    Negating a symbol via `~sym` preserves `uid` while toggling `negated`, so
    the prover recognizes `sym` and `~sym` as complementary partitions.

    Args:
      name: Non-empty symbol label.
      negated: Whether this symbol represents the negated branch `~name`.
      _uid: Internal shared identity used by `__invert__`.
    """
    if not isinstance(name, str):
      raise TypeError(
          f'ClockSym name must be str, got {type(name).__name__}.'
      )
    if not name.strip():
      raise ValueError(f'ClockSym name must be a non-empty str, got {name!r}.')
    self.name = name.strip()
    self.negated = bool(negated)
    self.uid = next(_SYM_COUNTER) if _uid is None else _uid

  def __invert__(self) -> ClockSym:
    return ClockSym(self.name, negated=not self.negated, _uid=self.uid)

  def format_expr(self) -> str:
    return f'clock(~{self.name})' if self.negated else f'clock({self.name})'

  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ClockSym):
      return NotImplemented
    return self.uid == other.uid and self.negated == other.negated

  def __hash__(self) -> int:
    return hash(('ClockSym', self.uid, self.negated))

  def __repr__(self) -> str:
    prefix = '~' if self.negated else ''
    return f'{prefix}ClockSym({self.name!r})'


class StreamClockRef(ClockExpr):
  """Reference to the inferred clock of a live (or thunked) `Stream`."""

  __slots__ = ('stream',)

  stream: Any

  def __init__(self, stream: Any):
    """Initializes a clock reference targeting `stream` (or a thunk)."""
    if not is_stream_obj(stream) and not is_thunk(stream):
      raise TypeError(
          'clk() expects a Stream or Stage-1 thunk, got '
          f'{type(stream).__name__}.'
      )
    self.stream = stream

  def format_expr(self) -> str:
    return f'clk({_format_stream_ref(self.stream)})'

  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, StreamClockRef):
      return NotImplemented
    return self.stream is other.stream

  def __hash__(self) -> int:
    key = self.stream.id if is_stream_obj(self.stream) else id(self.stream)
    return hash(('StreamClockRef', key))

  def __repr__(self) -> str:
    return f'clk({_format_stream_ref(self.stream)})'


def normalize_bool_step(
    values: frozenset[TagKey], *, is_boolean: bool, negated: bool
) -> tuple[frozenset[TagKey], bool]:
  """Folds negated single-bool `(True, truth)` steps into positive form."""
  if is_boolean and negated and len(values) == 1:
    ((is_b, truth),) = tuple(values)
    if is_b and isinstance(truth, bool):
      return frozenset({(True, not truth)}), False
  return values, bool(negated)


def format_stream_step(
    sel_label: str,
    values: frozenset[TagKey],
    *,
    is_boolean: bool,
    negated: bool,
) -> str:
  """Formats a dependent stream sampling step in unified Psyre clock syntax."""
  if not values:
    return 'base' if negated else 'f*'
  if is_boolean and not negated and len(values) == 1:
    ((_, truth),) = tuple(values)
    return f'clock({sel_label})' if truth else f'clock(~{sel_label})'
  formatted = [format_tag(val) for _, val in sorted(values, key=tag_sort_key)]
  if len(formatted) == 1:
    op = '!=' if negated else '=='
    return f'clock({sel_label} {op} {formatted[0]})'
  vals = ', '.join(formatted)
  op = 'not in' if negated else 'in'
  return f'clock({sel_label} {op} {{{vals}}})'


class StreamStepExpr(ClockExpr):
  """Concrete dependent sampling step (`clock(c)`, `clock(s == v)`, ...)."""

  __slots__ = (
      'selector',
      'values',
      'negated',
      'is_boolean',
      'delay_offset',
      'absolute_offset',
  )

  selector: Any
  values: frozenset[TagKey]
  negated: bool
  is_boolean: bool
  delay_offset: int
  absolute_offset: bool

  def __init__(
      self,
      selector: Any,
      values: frozenset[TagKey],
      *,
      negated: bool = False,
      is_boolean: bool = True,
      delay_offset: int = 0,
      absolute_offset: bool = False,
  ):
    """Initializes a concrete stream sampling step."""
    if not is_stream_obj(selector) and not is_thunk(selector):
      raise TypeError(
          'clock() selector must be a Stream, ClockSym, PeriodicWord, or '
          f'Stage-1 thunk, got {type(selector).__name__}.'
      )
    if (
        not isinstance(delay_offset, int)
        or isinstance(delay_offset, bool)
        or delay_offset < 0
    ):
      raise ValueError(
          f'StreamStepExpr delay_offset must be >= 0, got {delay_offset!r}.'
      )
    self.selector = selector
    self.values, self.negated = normalize_bool_step(
        values, is_boolean=is_boolean, negated=negated
    )
    self.is_boolean = bool(is_boolean)
    self.delay_offset = delay_offset
    self.absolute_offset = bool(absolute_offset)

  def __invert__(self) -> StreamStepExpr:
    return StreamStepExpr(
        self.selector,
        self.values,
        negated=not self.negated,
        is_boolean=self.is_boolean,
        delay_offset=self.delay_offset,
        absolute_offset=self.absolute_offset,
    )

  def format_expr(self) -> str:
    sel = _format_stream_ref(self.selector)
    if self.delay_offset > 0:
      sel = f'shift_reg({sel}, {self.delay_offset})'
    return format_stream_step(
        sel,
        self.values,
        is_boolean=self.is_boolean,
        negated=self.negated,
    )

  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, StreamStepExpr):
      return NotImplemented
    return (
        self.selector is other.selector
        and self.values == other.values
        and self.negated == other.negated
        and self.is_boolean == other.is_boolean
        and self.delay_offset == other.delay_offset
        and self.absolute_offset == other.absolute_offset
    )

  def __hash__(self) -> int:
    sel_key = (
        self.selector.id if is_stream_obj(self.selector) else id(self.selector)
    )
    return hash((
        'StreamStepExpr',
        sel_key,
        self.values,
        self.negated,
        self.is_boolean,
        self.delay_offset,
        self.absolute_offset,
    ))

  def __repr__(self) -> str:
    return self.format_expr()


class PeriodicClockExpr(ClockExpr):
  """Periodic boolean clock word lifted into `ClockExpr`."""

  __slots__ = ('word',)

  word: PeriodicWord

  def __init__(self, word: PeriodicWord):
    """Initializes a `PeriodicClockExpr` wrapping canonical `word`."""
    if not isinstance(word, PeriodicWord):
      raise TypeError(
          f'PeriodicClockExpr expects PeriodicWord, got {type(word).__name__}.'
      )
    self.word = word

  def __invert__(self) -> ClockExpr:
    neg = ~self.word
    return BASE_CLOCK_EXPR if neg.is_all_true else PeriodicClockExpr(neg)

  def format_expr(self) -> str:
    return self.word.format_expr()

  def __eq__(self, other: Any) -> bool:
    if isinstance(other, PeriodicClockExpr):
      return self.word == other.word
    if isinstance(other, PeriodicWord):
      return self.word == other
    if isinstance(other, BaseClockExpr):
      return self.word.is_all_true
    return NotImplemented

  def __hash__(self) -> int:
    return hash(self.word)

  def __repr__(self) -> str:
    return repr(self.word)


class ChainClockExpr(ClockExpr):
  """Associative right-chaining spine `p1 >> p2 >> ...`."""

  __slots__ = ('parts',)

  parts: tuple[ClockExpr, ...]

  def __init__(self, parts: tuple[ClockExpr, ...]):
    """Initializes a normalized multi-element clock chain (`len >= 2`)."""
    self.parts = parts

  def format_expr(self) -> str:
    return ' >> '.join(p.format_expr() for p in self.parts)

  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ChainClockExpr):
      return NotImplemented
    return self.parts == other.parts

  def __hash__(self) -> int:
    return hash(('ChainClockExpr', self.parts))

  def __repr__(self) -> str:
    return f'ChainClockExpr({self.parts!r})'


def is_clock_expr_like(value: Any) -> bool:
  """True when `value` can be coerced by `as_clock_expr`."""
  return isinstance(value, (ClockExpr, PeriodicWord)) or (
      not isinstance(value, type)
      and callable(getattr(value, '_to_clock_expr', None))
  )


def as_clock_expr(value: Any) -> ClockExpr:
  """Coerces a `ClockExpr`, `PeriodicWord`, or `Clock` into a `ClockExpr`."""
  if isinstance(value, ClockExpr):
    if isinstance(value, PeriodicClockExpr) and value.word.is_all_true:
      return BASE_CLOCK_EXPR
    return value
  if isinstance(value, PeriodicWord):
    return BASE_CLOCK_EXPR if value.is_all_true else PeriodicClockExpr(value)
  if not isinstance(value, type):
    to_expr = getattr(value, '_to_clock_expr', None)
    if callable(to_expr):
      return to_expr()
  raise TypeError(
      f'Expected ClockExpr or PeriodicWord, got {type(value).__name__}.'
  )


def chain_clocks(*items: Any) -> ClockExpr:
  """Composes clock expressions left-to-right with `base`/f* normalization."""
  flat: list[ClockExpr] = []
  for raw in items:
    expr = as_clock_expr(raw)
    subparts = expr.parts if isinstance(expr, ChainClockExpr) else (expr,)
    for part in subparts:
      if isinstance(part, BaseClockExpr):
        continue
      if isinstance(part, StreamStepExpr) and not part.values:
        if part.negated:
          continue
        return PeriodicClockExpr(ALWAYS_FALSE)
      if isinstance(part, PeriodicClockExpr):
        if part.word.is_all_true:
          continue
        if part.word.is_all_false:
          return PeriodicClockExpr(ALWAYS_FALSE)
        if flat and isinstance(flat[-1], PeriodicClockExpr):
          fused = flatten(flat[-1].word, part.word)
          if fused.is_all_false:
            return PeriodicClockExpr(ALWAYS_FALSE)
          flat[-1] = PeriodicClockExpr(fused)
          continue
      flat.append(part)
  if not flat:
    return BASE_CLOCK_EXPR
  if len(flat) == 1:
    return flat[0]
  return ChainClockExpr(tuple(flat))


def clk(stream: Any) -> StreamClockRef:
  """Returns a `ClockExpr` referencing `stream`'s inferred clock."""
  return StreamClockRef(stream)


def clock(
    selector: Any,
    value: Any = UNSET,
    *,
    values: Any = UNSET,
    negated: bool = False,
) -> ClockExpr:
  """Constructs a dependent or periodic clock step `clock(...)`.

  Examples:
    * `clock(c)` / `~clock(c)`: boolean subclock on stream `c`.
    * `clock(mode, Mode.LOAD)`: tagged subclock `clock(mode == Mode.LOAD)`.
    * `clock(tag, values=(1, 2), negated=True)`: `clock(tag not in {1, 2})`.
    * `clock(sym)`: passes through `ClockSym` (negating when `negated=True`).
    * `clock(P('(tf)*'))`: wraps `PeriodicWord` (negating if `negated=True`).

  Args:
    selector: Selector `Stream`, Stage-1 thunk, `ClockSym`, `PeriodicWord`,
      `PeriodicClockExpr`, or `BaseClockExpr`.
    value: Optional single tag value for equality matching (`s == value`).
    values: Optional tag value or iterable of tag values (`s in {...}`).
    negated: When True, negates the step predicate.

  Returns:
    Normalized `ClockExpr` for the sampling step.
  """
  if value is not UNSET and values is not UNSET:
    raise ValueError(
        'clock() accepts either positional value or values=, not both.'
    )
  if isinstance(selector, ClockSym):
    if value is not UNSET or values is not UNSET:
      raise ValueError('clock(ClockSym) does not accept value/values=.')
    return ~selector if negated else selector
  if isinstance(selector, BaseClockExpr):
    if value is not UNSET or values is not UNSET:
      raise ValueError('clock(base) does not accept value/values=.')
    return PeriodicClockExpr(ALWAYS_FALSE) if negated else BASE_CLOCK_EXPR
  if isinstance(selector, PeriodicClockExpr):
    selector = selector.word
  if isinstance(selector, PeriodicWord):
    if value is not UNSET or values is not UNSET:
      raise ValueError('clock(PeriodicWord) does not accept value/values=.')
    w = ~selector if negated else selector
    return BASE_CLOCK_EXPR if w.is_all_true else PeriodicClockExpr(w)
  if value is UNSET and values is UNSET:
    return StreamStepExpr(
        selector,
        frozenset({(True, not negated)}),
        negated=False,
        is_boolean=True,
    )
  if not is_stream_obj(selector) and not is_thunk(selector):
    raise TypeError(
        'clock() selector must be a Stream, ClockSym, PeriodicWord, or '
        f'Stage-1 thunk, got {type(selector).__name__}.'
    )
  if value is not UNSET:
    raw_tags: tuple[Any, ...] = (value,)
  elif isinstance(values, (str, bytes, bytearray)) or not isinstance(
      values, Iterable
  ):
    raw_tags = (values,)
  else:
    raw_tags = tuple(values)
  if not raw_tags:
    return BASE_CLOCK_EXPR if negated else PeriodicClockExpr(ALWAYS_FALSE)
  for tag in raw_tags:
    reject_sentinel(tag, label='clock() selector value')
    reject_callable(tag, label='clock() selector value')
  return StreamStepExpr(
      selector,
      frozenset(tag_key(v) for v in raw_tags),
      negated=bool(negated),
      is_boolean=False,
  )


# Non-shadowing alias re-exported from top-level `psyre` (keeping `psyre.clock`
# a submodule, matching `psyre.match` and `psyre.automaton`).
clock_on = clock


def iter_clock_expr_streams(expr: Any) -> Iterator[Any]:
  """Yields every `Stream` object referenced anywhere inside `expr`."""
  if isinstance(expr, StreamClockRef):
    if is_stream_obj(expr.stream):
      yield expr.stream
  elif isinstance(expr, StreamStepExpr):
    if is_stream_obj(expr.selector):
      yield expr.selector
  elif isinstance(expr, ChainClockExpr):
    for part in expr.parts:
      yield from iter_clock_expr_streams(part)


def resolve_clock_expr(
    expr_or_thunk: Any,
    resolve_stream_fn: Callable[[Any], Any],
    *,
    force_fn: Callable[[Any], Any] = force_thunk,
    allow_stream: bool = False,
) -> ClockExpr:
  """Forces any Stage-1 thunks inside `expr_or_thunk` and normalizes it."""
  raw = force_fn(expr_or_thunk) if is_thunk(expr_or_thunk) else expr_or_thunk
  if allow_stream and is_stream_obj(raw):
    return StreamClockRef(resolve_stream_fn(raw))
  expr = as_clock_expr(raw)
  if isinstance(expr, StreamClockRef):
    return StreamClockRef(resolve_stream_fn(expr.stream))
  if isinstance(expr, StreamStepExpr):
    resolved_sel = (
        force_fn(expr.selector) if is_thunk(expr.selector) else expr.selector
    )
    if isinstance(
        resolved_sel,
        (ClockSym, PeriodicWord, PeriodicClockExpr, BaseClockExpr),
    ):
      if expr.is_boolean and len(expr.values) == 1:
        ((_, truth),) = tuple(expr.values)
        return clock(resolved_sel, negated=not truth)
      raise ValueError(
          f'Tagged clock() selector cannot bind {type(resolved_sel).__name__}.'
      )
    return StreamStepExpr(
        resolve_stream_fn(resolved_sel),
        expr.values,
        negated=expr.negated,
        is_boolean=expr.is_boolean,
        delay_offset=expr.delay_offset,
        absolute_offset=expr.absolute_offset,
    )
  if isinstance(expr, ChainClockExpr):
    return chain_clocks(
        *(
            resolve_clock_expr(p, resolve_stream_fn, force_fn=force_fn)
            for p in expr.parts
        )
    )
  return expr


@dataclasses.dataclass(frozen=True, slots=True)
class ClockAnnotation:
  """Stream-level clock annotation recorded on a `Graph`."""

  stream: Any
  expr: Any
  check_only: bool = False
  scope_depth: int = 0
  resets: tuple[Any, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class ClockEqConstraint:
  """Clock equality constraint `lhs == rhs` recorded on a `Graph`."""

  lhs: Any
  rhs: Any
  scope_depth: int = 0
  resets: tuple[Any, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class ExclusiveConstraint:
  """Pairwise exclusivity assumption or obligation on two or more clocks."""

  clocks: tuple[Any, ...]
  assumed: bool = False
  scope_depth: int = 0
  resets: tuple[Any, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class PartitionConstraint:
  """Exact partition obligation `branches[0] (+) ... == parent`."""

  parent: Any
  branches: tuple[Any, ...]
  scope_depth: int = 0
  resets: tuple[Any, ...] = ()


ClockConstraint = (
    ClockEqConstraint | ExclusiveConstraint | PartitionConstraint
)


def iter_constraint_exprs(con: ClockConstraint) -> Iterator[ClockExpr]:
  """Yields every `ClockExpr` operand carried by `con`."""
  if isinstance(con, ClockEqConstraint):
    yield con.lhs
    yield con.rhs
  elif isinstance(con, ExclusiveConstraint):
    yield from con.clocks
  else:
    assert isinstance(con, PartitionConstraint)
    yield con.parent
    yield from con.branches


def _remap_resets(
    raw_resets: tuple[Any, ...],
    resolve_stream_fn: Callable[[Any], Any],
    *,
    is_live: Callable[[Any], bool] | None = None,
    resolve_reset_fn: Callable[[int, Any], Any] | None = None,
) -> tuple[Any, ...]:
  """Resolves and filters a tuple of reset streams."""
  resets: list[Any] = []
  for r_idx, raw_r in enumerate(raw_resets):
    r_s = (
        resolve_reset_fn(r_idx, raw_r)
        if resolve_reset_fn is not None
        else resolve_stream_fn(raw_r)
    )
    if is_live is None or is_live(r_s):
      resets.append(r_s)
  return tuple(resets)


def remap_clock_annotation(
    ann: ClockAnnotation,
    resolve_stream_fn: Callable[[Any], Any],
    *,
    is_live: Callable[[Any], bool] | None = None,
    resolve_reset_fn: Callable[[int, Any], Any] | None = None,
    force_fn: Callable[[Any], Any] = force_thunk,
) -> ClockAnnotation | None:
  """Remaps/resolves streams in `ann`, returning `None` if pruned."""
  stream = resolve_stream_fn(ann.stream)
  if is_live is not None and not is_live(stream):
    return None
  expr = resolve_clock_expr(ann.expr, resolve_stream_fn, force_fn=force_fn)
  if is_live is not None and any(
      not is_live(s) for s in iter_clock_expr_streams(expr)
  ):
    return None
  resets = _remap_resets(
      ann.resets,
      resolve_stream_fn,
      is_live=is_live,
      resolve_reset_fn=resolve_reset_fn,
  )
  return ClockAnnotation(
      stream=stream,
      expr=expr,
      check_only=ann.check_only,
      scope_depth=ann.scope_depth,
      resets=resets,
  )


def remap_clock_constraint(
    con: ClockConstraint,
    resolve_stream_fn: Callable[[Any], Any],
    *,
    is_live: Callable[[Any], bool] | None = None,
    resolve_reset_fn: Callable[[int, Any], Any] | None = None,
    force_fn: Callable[[Any], Any] = force_thunk,
) -> ClockConstraint | None:
  """Remaps/resolves streams in `con`, returning `None` if pruned."""
  def _expr_live(expr: ClockExpr) -> bool:
    return is_live is None or all(
        is_live(s) for s in iter_clock_expr_streams(expr)
    )

  def _res_expr(raw: Any) -> ClockExpr:
    return resolve_clock_expr(
        raw, resolve_stream_fn, force_fn=force_fn, allow_stream=True
    )

  resets_t = _remap_resets(
      con.resets,
      resolve_stream_fn,
      is_live=is_live,
      resolve_reset_fn=resolve_reset_fn,
  )

  if isinstance(con, ClockEqConstraint):
    lhs = _res_expr(con.lhs)
    rhs = _res_expr(con.rhs)
    if not (_expr_live(lhs) and _expr_live(rhs)):
      return None
    return ClockEqConstraint(
        lhs=lhs, rhs=rhs, scope_depth=con.scope_depth, resets=resets_t
    )
  if isinstance(con, ExclusiveConstraint):
    clocks = tuple(
        c for raw_c in con.clocks if _expr_live(c := _res_expr(raw_c))
    )
    if len(clocks) < 2:
      return None
    return ExclusiveConstraint(
        clocks=clocks,
        assumed=con.assumed,
        scope_depth=con.scope_depth,
        resets=resets_t,
    )
  assert isinstance(con, PartitionConstraint)
  parent = _res_expr(con.parent)
  branches = tuple(_res_expr(b) for b in con.branches)
  if not _expr_live(parent) or any(not _expr_live(b) for b in branches):
    return None
  return PartitionConstraint(
      parent=parent,
      branches=branches,
      scope_depth=con.scope_depth,
      resets=resets_t,
  )


def _require_stage1_builder(op_name: str) -> Any:
  builder = active_builder.get()
  if builder is None:
    raise RuntimeError(
        f'{op_name}() requires an active Stage-1 GraphBuilder '
        '(call inside build_graph(), Scheduler.run(), or psyre_equations()).'
    )
  return builder


def _coerce_constraint_clock(arg: Any) -> Any:
  """Accepts a `ClockExpr`, `PeriodicWord`, `Stream` (via `clk`), or thunk."""
  if is_stream_obj(arg):
    return StreamClockRef(arg)
  if is_thunk(arg):
    return arg
  return as_clock_expr(arg)


def _record_clock_annotation(
    op_name: str, stream: Any, expr: Any, *, check_only: bool
) -> Any:
  """Validates and queues a `with_clock` or `check_clock` annotation."""
  if not is_stream_obj(stream) and not is_thunk(stream):
    raise TypeError(
        f'{op_name}() expects a Stream or Stage-1 thunk, got '
        f'{type(stream).__name__}.'
    )
  if not is_thunk(expr):
    expr = as_clock_expr(expr)
  builder = _require_stage1_builder(op_name)
  builder.add_clock_annotation(
      ClockAnnotation(
          stream=stream,
          expr=expr,
          check_only=check_only,
          scope_depth=len(node_scope_stack.get()),
          resets=reset_stack.get(),
      )
  )
  return stream


def with_clock(stream: Any, expr: Any) -> Any:
  """Attaches a clock annotation `expr` to `stream` and returns `stream`."""
  return _record_clock_annotation('with_clock', stream, expr, check_only=False)


def check_clock(stream: Any, expr: Any) -> Any:
  """Records a verification-only clock assertion on `stream`."""
  return _record_clock_annotation('check_clock', stream, expr, check_only=True)


def clock_eq(lhs: Any, rhs: Any) -> None:
  """Records an equality constraint between two clocks (or streams)."""
  builder = _require_stage1_builder('clock_eq')
  builder.add_clock_constraint(
      ClockEqConstraint(
          lhs=_coerce_constraint_clock(lhs),
          rhs=_coerce_constraint_clock(rhs),
          scope_depth=len(node_scope_stack.get()),
          resets=reset_stack.get(),
      )
  )


def _record_exclusive(op_name: str, clocks: tuple[Any, ...], *, assumed: bool):
  if len(clocks) < 2:
    raise ValueError(f'{op_name}() requires at least 2 clocks.')
  builder = _require_stage1_builder(op_name)
  builder.add_clock_constraint(
      ExclusiveConstraint(
          clocks=tuple(_coerce_constraint_clock(c) for c in clocks),
          assumed=assumed,
          scope_depth=len(node_scope_stack.get()),
          resets=reset_stack.get(),
      )
  )


def assume_exclusive(*clocks: Any) -> None:
  """Records pairwise mutual-exclusivity hypotheses among `clocks`."""
  _record_exclusive('assume_exclusive', clocks, assumed=True)


def check_exclusive(*clocks: Any) -> None:
  """Records pairwise mutual-exclusivity proof obligations among `clocks`."""
  _record_exclusive('check_exclusive', clocks, assumed=False)


def check_partition(parent: Any, *branches: Any) -> None:
  """Records a partition proof obligation `branches[0] (+) ... == parent`."""
  if not branches:
    raise ValueError('check_partition() requires at least 1 branch clock.')
  builder = _require_stage1_builder('check_partition')
  builder.add_clock_constraint(
      PartitionConstraint(
          parent=_coerce_constraint_clock(parent),
          branches=tuple(_coerce_constraint_clock(b) for b in branches),
          scope_depth=len(node_scope_stack.get()),
          resets=reset_stack.get(),
      )
  )
