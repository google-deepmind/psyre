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
"""Synchronous Lustre-style clock representation, inference, and checking.

Every stream in a finalized Psyre `Graph` is assigned a synchronous clock:

* **Base clock (`base` / `BASE_CLOCK`)**: ticks once on every global
  activation.
* **Subclock (`clock(<pred>)` / `<ck1> >> <ck2>`)**: ticks strictly on the
  subset of parent ticks where the selector stream satisfies `<pred>` (boolean
  `clock(c)` / `clock(~c)`, tagged `clock(s == v)` / `clock(s in {...})` /
  negated forms, or anonymous periodic boolean words `u(v)*`), chained with
  `>>` with leading `base >>` omitted.
* **Polymorphic clock (`?a`, `?b`, ...)**: a universally quantified clock
  variable (`∀ ?a. ?a`) attached to **all** unpinned static `Stream`s — both
  1-periodic constants such as `Stream(5)` and finite/periodic sequences such
  as `Stream([10, 20, 30])` or `Stream.periodic(prefix, period)`.

Polymorphism means a static `Stream` is **not** bound to a single fixed clock
(and `match`/`automaton` lowering never inserts `when(...)` downsampling nodes
around it). Instead, every consumer port (and every `with reset(r):` scope)
instantiates the static stream independently on its own local clock:

* A single static stream `s = Stream([10, 20, 30])` may be consumed both on
  the base clock `base` (e.g. `s + 1`) and on subclocks (e.g. inside `match(c)`
  or `merge(c, s, s)`). Each distinct `(stream, target_clock)` instantiation
  consumes `s`'s dense values `s[0], s[1], s[2], ...` starting from index `0`
  on *its own* active ticks.
* Under `Timing.SYNC`, `builder.lower_resets` realizes every subclocked
  polymorphic static stream instantiation with a gated `static_stream` node
  that emits `s[0], s[1], ...` on active ticks and `Absent` on inactive ticks.
* Under `Timing.ASYNC`, each consumer port's `StreamPort` cursor advances
  only on that consumer's active ticks (so no `Absent` insertion is needed),
  and `builder.lower_resets` inserts `static_stream` emitters where required
  to bound finite-horizon token counts (subclocked `merge`/`when`/`whennot`/
  `post` port 0, all-static stateless nodes, and all-static stateful resets).
* When a non-1-periodic static `Stream` is instantiated *inside* an active
  `with reset(r):` or `automaton` `state(...)` scope, Stage 1 emits it directly
  as a resettable stateful `static_stream` node (monomorphic to that scope's
  clock) whose index resets to `0` whenever an enclosing reset fires.
* For a static reset stream `r` in `with reset(r):`, its instantiation clock is
  determined by the enclosing `match`/`automaton` arms visible where `reset(r)`
  was entered (`reset_depth <= reset_index`). If `with reset(r):` wraps outside
  a `match`/`automaton`, `r` runs on that outer clock and is latched across the
  intervening `ClockStep`s down to the inner stateful node's clock.
* By contrast, *dynamic* streams (produced by a `Node` or unbound dynamic
  `Stream()`) and internal base-clock-pinned anchors (`Graph.pin_base_clock`)
  have concrete monomorphic clocks and *must* match their consumers' clocks
  (via explicit `when`/`whennot` or `match`/`automaton` lowering). To feed a
  global base-clock timed waveform into a `match`/`automaton` so inactive arms
  skip ticks (as in testbenches like ABRO or cruise control), anchor it with
  `when(Stream(True), seq)`: `match`/`automaton` inserts the per-arm `when`
  gates against that base-clock dynamic node before `optimize_graph` eliminates
  the outer `when(Stream(True), ...)` wrapper.

References:
  * Halbwachs et al., *The synchronous data flow programming language LUSTRE*,
    Proc. IEEE 79(9), 1991 (`when`/`current` hierarchical clocks).
  * Caspi & Pouzet, *Synchronous Kahn networks*, ICFP 1996.
  * Colaço & Pouzet, *Clocks as first class abstract types*, EMSOFT 2003
    (polymorphic clock calculus `∀ 'a. 'a` and `on` sampling).
  * Gaudelier, Cohen & Potop-Butucaru, *Relaxed activation analysis of dataflow
    networks — A clock calculus for machine learning and real-time scheduling*,
    FDL 2026 (arXiv:2607.21797).
"""

import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import dataclasses
import functools
import itertools
import math
import types
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import (
    causal_node_order,
)
from psyre.clock_expr import (
    BASE_CLOCK_EXPR,
    BaseClockExpr,
    ChainClockExpr,
    ClockEqConstraint,
    ClockExpr,
    ClockSym,
    ClockVar,
    ExclusiveConstraint,
    PartitionConstraint,
    PeriodicClockExpr,
    StreamClockRef,
    StreamStepExpr,
    as_clock_expr,
    chain_clocks,
    format_stream_step,
    iter_clock_expr_streams,
    iter_constraint_exprs,
    normalize_bool_step,
)
from psyre.clock_solver import (
    BASE_SPINE,
    BufferPlan,
    ClockContext,
    ClockSolverError,
    ClockSymStep,
    DepSpine,
    NEVER_SPINE,
    PeriodicStep,
    StreamUnifier,
    VarRef,
    analyze_dep_edge,
    lcp_len,
    leading_pure_shift,
    make_spine,
    periodic_subclock_quotient,
    shift_concrete_steps,
    shift_spine_steps,
    split_spine,
    strip_prefix_modulo_periodic,
    tarjan_scc,
    try_shift_concrete_steps,
    unshift_base_steps,
)
from psyre.common import (
    ArmScope,
    MergeSelector,
    TagKey,
    WhenSelector,
    format_tag,
    is_tautological_selector,
    tag_sort_key,
)
from psyre.graph import (
    Graph,
    Node,
    NodeScope,
    iter_output_leaves,
)
from psyre.periodic_clock import (
    ALWAYS_FALSE,
    ALWAYS_TRUE,
    PeriodicWord,
    delay,
    flatten,
    format_periodic_tokens,
    format_periodic_word_str,
    max_clock_delay,
    min_causal_shift,
    same_asymptotic_rate,
)
from psyre.static_stream import (
    ConcatWord,
    LiteralWord,
    RepeatWord,
    StaticSequence,
    StaticWord,
)
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


@dataclasses.dataclass(frozen=True, slots=True)
class ClockStep:
  """Single subclock sampling refinement (`clock(<pred>)`)."""

  selector: Stream = dataclasses.field(compare=False)
  values: frozenset[TagKey]
  negated: bool = False
  is_boolean: bool = False
  selector_label: str = dataclasses.field(default='', compare=False)
  delay_offset: int = 0
  shifted_selector: Stream | None = dataclasses.field(
      default=None, compare=False, repr=False
  )
  selector_id: int = dataclasses.field(init=False, repr=False)

  def __post_init__(self) -> None:
    object.__setattr__(self, 'selector_id', self.selector.id)
    values, negated = normalize_bool_step(
        self.values, is_boolean=self.is_boolean, negated=self.negated
    )
    if values is not self.values:
      object.__setattr__(self, 'values', values)
    if negated != self.negated:
      object.__setattr__(self, 'negated', negated)

  def _to_clock_expr(self, *, enclosing_shift: int = 0) -> ClockExpr:
    """Converts this `ClockStep` into a `StreamStepExpr`."""
    return StreamStepExpr(
        self.selector,
        self.values,
        negated=self.negated,
        is_boolean=self.is_boolean,
        delay_offset=self.delay_offset,
        absolute_offset=enclosing_shift > 0,
    )

  def __rshift__(self, other: object) -> ClockExpr:
    if isinstance(other, _CLOCK_CHAIN_TYPES):
      return chain_clocks(self._to_clock_expr(), as_clock_expr(other))
    return NotImplemented

  def __rrshift__(self, other: object) -> ClockExpr:
    if isinstance(other, _CLOCK_CHAIN_TYPES):
      return chain_clocks(as_clock_expr(other), self._to_clock_expr())
    return NotImplemented

  def format_with_shift(self, enclosing_shift: int = 0) -> str:
    """Formats this step, showing `shift_reg(..., k)` when offset differs."""
    sel = self.selector_label or f'S_{self.selector.id}'
    if self.delay_offset > 0 and self.delay_offset != enclosing_shift:
      sel = f'shift_reg({sel}, {self.delay_offset})'
    return format_stream_step(
        sel,
        self.values,
        is_boolean=self.is_boolean,
        negated=self.negated,
    )

  def __str__(self) -> str:
    return self.format_with_shift(0)

  def to_when_selector(self) -> WhenSelector:
    """Converts this `ClockStep` into the equivalent `WhenSelector`."""
    if self.is_boolean:
      if self.values == frozenset({(True, True)}):
        return WhenSelector(is_boolean=True, negated=self.negated)
      if self.values == frozenset({(True, False)}):
        return WhenSelector(is_boolean=True, negated=not self.negated)
    return WhenSelector(
        is_boolean=False,
        values=self.values,
        negated=self.negated,
    )


ClockStepLike = ClockStep | ClockSymStep | PeriodicStep | VarRef


def _normalize_clock_steps(
    steps: Sequence[ClockStepLike],
    *,
    fuse_selectors: bool = False,
) -> tuple[tuple[ClockStepLike, ...], bool]:
  """Normalizes `steps`, fusing adjacent pure `PeriodicStep`s with equal resets.

  Args:
    steps: Input refinement step sequence.
    fuse_selectors: When `False` (default for `Clock.__post_init__`), only fuses
      adjacent `PeriodicStep`s whose `selector is None`, preserving distinct
      graph-selector steps for reset lowering and prefix checks. When `True`
      (for periodic equivalence checks), fuses all adjacent `PeriodicStep`s with
      matching `reset_scope`.

  Returns:
    `(normalized_steps, is_never)`.
  """
  out: list[ClockStepLike] = []
  for step in steps:
    if isinstance(step, PeriodicStep):
      if step.word.is_all_true:
        continue
      if step.word.is_all_false:
        return (PeriodicStep(ALWAYS_FALSE),), True
      if (
          out
          and isinstance(out[-1], PeriodicStep)
          and out[-1].reset_scope == step.reset_scope
          and (
              fuse_selectors
              or not step.reset_scope
              or (out[-1].selector is None and step.selector is None)
          )
      ):
        fused = flatten(out[-1].word, step.word)
        if fused.is_all_false:
          return (PeriodicStep(ALWAYS_FALSE),), True
        if fused.is_all_true:
          out.pop()
        else:
          out[-1] = PeriodicStep(fused, reset_scope=step.reset_scope)
        continue
    out.append(step)
  return tuple(out), False


def _clocks_periodic_equal(c1: 'Clock', c2: 'Clock') -> bool:
  """Returns True when `c1` and `c2` denote identical fused periodic clocks."""
  if c1 == c2:
    return True
  if c1.is_never or c2.is_never:
    return c1.is_never and c2.is_never
  if c1.var != c2.var:
    return False
  if c1.var is None:
    s1 = c1._concrete_steps()  # pylint: disable=protected-access
    s2 = c2._concrete_steps()  # pylint: disable=protected-access
  else:
    if (
        c1.left_shift != c2.left_shift
        or c1.left_word != c2.left_word
        or c1.left_steps != c2.left_steps
    ):
      return False
    s1, s2 = c1.steps, c2.steps
  return _normalize_clock_steps(
      s1, fuse_selectors=True
  ) == _normalize_clock_steps(s2, fuse_selectors=True)


@dataclasses.dataclass(frozen=True, slots=True)
class Clock:
  """Synchronous stream or node clock (`base`, `?a`, or `left >> root >> ...`).

  A `Clock` is either:
  * Concrete (`var is None`): rooted at `BASE_CLOCK` (`base`), optionally
    shifted left (`fk(t)* >> ...`) and refined by zero or more sampling steps
    (`ClockStep`, `ClockSymStep`, or reset-scoped `PeriodicStep`).
  * Polymorphic (`var is not None`, e.g. `?a`, `?b`): rooted at a universally
    quantified clock variable, optionally left-shifted (`fk(t)* >> ?b` or
    `x(y)* >> ?b`) or left-prefixed (`left_steps >> ?b`) and right-refined
    (`?b >> ...`).
  """

  steps: tuple[ClockStepLike, ...] = ()
  var: str | None = None
  left_shift: int = 0
  left_word: PeriodicWord | None = None
  left_steps: tuple[ClockStepLike, ...] = ()

  def _set_never(self) -> None:
    object.__setattr__(self, 'steps', (PeriodicStep(ALWAYS_FALSE),))
    object.__setattr__(self, 'var', None)
    object.__setattr__(self, 'left_shift', 0)
    object.__setattr__(self, 'left_word', None)
    object.__setattr__(self, 'left_steps', ())

  def __post_init__(self) -> None:
    var = self.var
    if var is not None:
      raw = var.lstrip("?'")
      if not raw:
        raise ValueError(f'Invalid polymorphic clock variable {var!r}.')
      var = f'?{raw}'
    ls = self.left_shift
    if isinstance(ls, bool) or not isinstance(ls, int) or ls < 0:
      raise ValueError(f'Clock left_shift must be int >= 0, got {ls!r}.')
    lw = self.left_word
    if lw is not None:
      if not isinstance(lw, PeriodicWord):
        raise TypeError(
            f'Clock left_word must be PeriodicWord, got {type(lw).__name__}.'
        )
      if lw.is_all_false:
        self._set_never()
        return
      if lw.pure_left_shift is not None:
        ls += lw.pure_left_shift
        lw = None
      elif ls > 0:
        lw = flatten(delay(ls), lw)
        ls = 0

    norm_left, left_never = _normalize_clock_steps(self.left_steps)
    norm_steps, is_never = _normalize_clock_steps(self.steps)
    if left_never or is_never:
      self._set_never()
      return
    if var is None and norm_left:
      norm_steps, is_never = _normalize_clock_steps((*norm_left, *norm_steps))
      norm_left = ()
      if is_never:
        self._set_never()
        return

    # Fold leading unreset `PeriodicStep(delay(k))` before non-periodic steps
    # into `left_shift`, and collapse leading periodic words directly into
    # leading unreset `PeriodicStep`s on concrete or polymorphic spines.
    if var is None:
      if ls > 0 or lw is not None:
        eff_lw = lw if lw is not None else delay(ls)
        if not norm_steps:
          norm_steps = (PeriodicStep(eff_lw),)
          ls = 0
          lw = None
        elif (
            isinstance(norm_steps[0], PeriodicStep)
            and not norm_steps[0].reset_scope
        ):
          fused = flatten(eff_lw, norm_steps[0].word)
          if fused.is_all_false:
            norm_steps = (PeriodicStep(ALWAYS_FALSE),)
          elif fused.is_all_true:
            norm_steps = norm_steps[1:]
          else:
            norm_steps = (PeriodicStep(fused), *norm_steps[1:])
          ls = 0
          lw = None
      elif len(norm_steps) >= 2 and (pls := leading_pure_shift(norm_steps)) > 0:
        ls = pls
        norm_steps = norm_steps[1:]
    elif norm_left:
      if ls > 0 or lw is not None:
        eff_lw = lw if lw is not None else delay(ls)
        if (
            isinstance(norm_left[0], PeriodicStep)
            and not norm_left[0].reset_scope
        ):
          fused = flatten(eff_lw, norm_left[0].word)
          if fused.is_all_false:
            self._set_never()
            return
          if fused.is_all_true:
            norm_left = norm_left[1:]
          else:
            norm_left = (PeriodicStep(fused), *norm_left[1:])
          ls = 0
          lw = None
      elif (pls := leading_pure_shift(norm_left)) > 0:
        ls = pls
        norm_left = norm_left[1:]
      if (
          ls == 0
          and lw is None
          and len(norm_left) == 1
          and isinstance(norm_left[0], PeriodicStep)
          and not norm_left[0].reset_scope
      ):
        w0 = norm_left[0].word
        if w0.pure_left_shift is not None:
          ls = w0.pure_left_shift
        else:
          lw = w0
        norm_left = ()

    if var != self.var:
      object.__setattr__(self, 'var', var)
    if ls != self.left_shift:
      object.__setattr__(self, 'left_shift', ls)
    if lw is not self.left_word:
      object.__setattr__(self, 'left_word', lw)
    if norm_left != self.left_steps:
      object.__setattr__(self, 'left_steps', norm_left)
    if norm_steps != self.steps:
      object.__setattr__(self, 'steps', norm_steps)

  @classmethod
  def polymorphic(cls, var: int | str = 0) -> 'Clock':
    """Creates a polymorphic clock variable (e.g. `?a`, `?b`)."""
    if isinstance(var, int):
      if var < 0:
        raise ValueError(f'Clock variable index must be >= 0, got {var}.')
      name = _next_poly_var_name(var)
    else:
      name = var
    return cls(steps=(), var=name)

  @property
  def leading_periodic(self) -> PeriodicWord | None:
    """Returns leading `left_word` or `delay(left_shift)`, or `None`."""
    if self.left_word is not None:
      return self.left_word
    if self.left_shift > 0:
      return delay(self.left_shift)
    return None

  def _concrete_steps(self) -> tuple[ClockStepLike, ...]:
    """Expands `leading_periodic` onto `steps` for concrete clocks."""
    lp = self.leading_periodic
    return (PeriodicStep(lp), *self.steps) if lp is not None else self.steps

  @property
  def is_base(self) -> bool:
    """True when this clock is the root base clock `base`."""
    return (
        self.var is None
        and not self.steps
        and not self.left_steps
        and self.left_shift == 0
        and self.left_word is None
    )

  @property
  def is_never(self) -> bool:
    """True when this clock is the never-active empty clock `(f)*`."""
    return (
        len(self.steps) == 1
        and isinstance(self.steps[0], PeriodicStep)
        and self.steps[0].word.is_all_false
    )

  @property
  def is_polymorphic(self) -> bool:
    """True when rooted at a polymorphic clock variable such as `?a`."""
    return self.var is not None

  def shift_left(self, k: int) -> 'Clock':
    """Returns `fk(t)* >> self` (pure base-clock pipeline delay)."""
    if k == 0 or self.is_never:
      return self
    return Clock(
        steps=shift_concrete_steps(self.steps, k),
        var=self.var,
        left_shift=self.left_shift + k,
        left_word=self.left_word,
        left_steps=shift_concrete_steps(self.left_steps, k),
    )

  def on(self, step: ClockStepLike) -> 'Clock':
    """Returns a subclock refined by appending `step`."""
    return Clock(
        steps=self.steps + (step,),
        var=self.var,
        left_shift=self.left_shift,
        left_word=self.left_word,
        left_steps=self.left_steps,
    )

  def relative_steps(self, target: 'Clock') -> tuple[ClockStepLike, ...] | None:
    """Returns incremental steps from `self` to `target`, or `None`."""
    if self.is_never:
      return () if target.is_never else None
    if target.is_never:
      return (PeriodicStep(ALWAYS_FALSE),)
    if self.is_base:
      if target.var is not None:
        return None
      return target._concrete_steps()  # pylint: disable=protected-access
    if self.var is None and target.var is None:
      s1 = self._concrete_steps()
      s2 = target._concrete_steps()  # pylint: disable=protected-access
    else:
      if (
          self.left_shift != target.left_shift
          or self.left_word != target.left_word
          or self.left_steps != target.left_steps
          or self.var != target.var
      ):
        return None
      s1 = self.steps
      s2 = target.steps
    if len(s1) <= len(s2) and s2[: len(s1)] == s1:
      return s2[len(s1) :]
    n1, never1 = _normalize_clock_steps(s1, fuse_selectors=True)
    n2, never2 = _normalize_clock_steps(s2, fuse_selectors=True)
    if never1:
      return () if never2 else None
    if never2:
      return (PeriodicStep(ALWAYS_FALSE),)
    if len(n1) > len(n2):
      return None
    if n2[: len(n1)] == n1:
      return n2[len(n1) :]
    k = len(n1) - 1
    if (
        k >= 0
        and n1[:k] == n2[:k]
        and isinstance(n1[k], PeriodicStep)
        and isinstance(n2[k], PeriodicStep)
        and n1[k].reset_scope == n2[k].reset_scope
    ):
      q = periodic_subclock_quotient(n1[k].word, n2[k].word)
      if q is None:
        return None
      rem = n2[len(n1) :]
      if q.is_all_true:
        return rem
      return (PeriodicStep(q, reset_scope=n1[k].reset_scope), *rem)
    return None

  def is_prefix_of(self, target: 'Clock') -> bool:
    """Returns True when this clock is an ancestor or equal clock of target."""
    return self.relative_steps(target) is not None

  def __len__(self) -> int:
    return len(self.steps)

  def __iter__(self) -> Iterator[ClockStepLike]:
    return iter(self.steps)

  def __bool__(self) -> bool:
    # Keep BASE_CLOCK truthy even though len(BASE_CLOCK) == 0.
    return True

  def _to_clock_expr(self) -> ClockExpr:
    """Converts this concrete/polymorphic `Clock` into a `ClockExpr`."""
    if self.is_never:
      return as_clock_expr(ALWAYS_FALSE)
    parts: list[ClockExpr] = []
    enclosing_shift = 0
    if (lp := self.leading_periodic) is not None:
      parts.append(as_clock_expr(lp))
      if lp.pure_left_shift is not None:
        enclosing_shift = lp.pure_left_shift
    for step in self.left_steps:
      if isinstance(step, ClockStep):
        parts.append(step._to_clock_expr(enclosing_shift=enclosing_shift))  # pylint: disable=protected-access
      else:
        parts.append(step._to_clock_expr())  # pylint: disable=protected-access
    if self.var is not None:
      parts.append(ClockVar(self.var))
    for step in self.steps:
      if isinstance(step, ClockStep):
        parts.append(step._to_clock_expr(enclosing_shift=enclosing_shift))  # pylint: disable=protected-access
      else:
        parts.append(step._to_clock_expr())  # pylint: disable=protected-access
    return chain_clocks(*parts) if parts else BASE_CLOCK_EXPR

  def __rshift__(self, other: object) -> ClockExpr:
    if isinstance(other, _CLOCK_CHAIN_TYPES):
      return chain_clocks(self._to_clock_expr(), as_clock_expr(other))
    return NotImplemented

  def __rrshift__(self, other: object) -> ClockExpr:
    if isinstance(other, _CLOCK_CHAIN_TYPES):
      if isinstance(other, PeriodicWord) and other.pure_left_shift:
        return self.shift_left(other.pure_left_shift)._to_clock_expr()
      if isinstance(other, PeriodicClockExpr) and other.word.pure_left_shift:
        return self.shift_left(other.word.pure_left_shift)._to_clock_expr()
      return chain_clocks(as_clock_expr(other), self._to_clock_expr())
    return NotImplemented

  def __str__(self) -> str:
    return _format_clock_spine(
        self,
        lambda step: (
            step.format_with_shift(self.left_shift)
            if isinstance(step, ClockStep)
            else str(step)
        ),
    )


_CLOCK_CHAIN_TYPES = (
    ClockExpr,
    PeriodicWord,
    Clock,
    ClockStep,
    ClockSymStep,
    PeriodicStep,
)
BASE_CLOCK = Clock()
NEVER_CLOCK = Clock(steps=(PeriodicStep(ALWAYS_FALSE),))


def ground_polymorphic_clock(clk: Clock) -> Clock:
  """Grounds any free polymorphic clock variables (`?a`, `?b`) to `base`."""
  has_var_step = any(isinstance(st, VarRef) for st in clk.steps)
  if clk.var is None and not has_var_step:
    return clk
  lp = clk.leading_periodic
  prefix = (PeriodicStep(lp),) if lp is not None else ()
  concrete_right = tuple(
      st for st in clk.steps if not isinstance(st, VarRef)
  )
  return Clock(steps=(*prefix, *clk.left_steps, *concrete_right))


def ground_clock_var(var: ClockVar, clocks: 'ClockAnalysis') -> Clock:
  """Resolves `var` against `clocks` and grounds any remaining `ClockVar`."""
  ctx = clocks.clock_context
  if ctx is not None and var.uid in ctx.bindings:
    resolved = _spine_to_clock(ctx.apply(ctx.bindings[var.uid]), {})
    return ground_polymorphic_clock(resolved)
  return BASE_CLOCK


def _next_poly_var_name(index: int) -> str:
  """Formats zero-based polymorphic clock variable index as `?a`, `?b`, ..."""
  letter = chr(ord('a') + (index % 26))
  cycle = index // 26
  return f'?{letter}' if cycle == 0 else f'?{letter}{cycle}'


def _collect_bool_word_tokens(
    word: StaticWord,
    *,
    negated: bool,
    out: list[tuple[str, int]],
) -> None:
  """Appends run-length-compressed `(token, count)` entries for a bool word."""

  def emit(tok: str, count: int) -> None:
    if count <= 0:
      return
    if out and out[-1][0] == tok:
      out[-1] = (tok, out[-1][1] + count)
    else:
      out.append((tok, count))

  if isinstance(word, LiteralWord):
    for item in word.items:
      emit('t' if (bool(item) != negated) else 'f', 1)
  elif isinstance(word, RepeatWord):
    inner_tokens: list[tuple[str, int]] = []
    _collect_bool_word_tokens(word.inner, negated=negated, out=inner_tokens)
    if len(inner_tokens) == 1:
      tok, cnt = inner_tokens[0]
      emit(tok, cnt * word.count_n)
    else:
      inner_str = format_periodic_tokens(inner_tokens)
      emit(f'({inner_str})', word.count_n)
  elif isinstance(word, ConcatWord):
    for part in word.parts:
      _collect_bool_word_tokens(part, negated=negated, out=out)


def _has_multi_atom_repeat(word: StaticWord) -> bool:
  """Returns True iff `word` contains a non-uniform `RepeatWord` subtree."""
  stack: list[StaticWord] = [word]
  seen: set[int] = set()
  while stack:
    node = stack.pop()
    nid = id(node)
    if nid in seen:
      continue
    seen.add(nid)
    if isinstance(node, RepeatWord):
      if not node.inner.uniform_value()[0]:
        return True
    elif isinstance(node, ConcatWord):
      stack.extend(node.parts)
  return False


def _format_bool_static_sequence(
    seq: StaticSequence, *, negated: bool = False
) -> str:
  """Formats a boolean `StaticSequence` as `base`, `(f)*`, or `u(v)*`."""
  if seq.is_one_periodic:
    return 'base' if (bool(seq.const_value) != negated) else '(f)*'
  if not _has_multi_atom_repeat(seq.prefix) and not _has_multi_atom_repeat(
      seq.period
  ):
    try:
      word = PeriodicWord.from_static_sequence(seq)
    except ValueError:
      pass
    else:
      return (~word if negated else word).format_expr()
  u_ok, u_val = seq.period.uniform_value()
  if u_ok:
    per_str = 't' if (bool(u_val) != negated) else 'f'
  else:
    per_tokens: list[tuple[str, int]] = []
    _collect_bool_word_tokens(seq.period, negated=negated, out=per_tokens)
    per_str = format_periodic_tokens(per_tokens)
  if seq.prefix.length == 0:
    return format_periodic_word_str('', per_str)
  pfx_tokens: list[tuple[str, int]] = []
  _collect_bool_word_tokens(seq.prefix, negated=negated, out=pfx_tokens)
  pfx_str = format_periodic_tokens(pfx_tokens)
  return format_periodic_word_str(pfx_str, per_str)


def _selector_expr_label(
    step: ClockStep, graph: Graph | None = None
) -> str:
  """Returns a deterministic selector label for extended clock formatting."""
  raw_label = step.selector_label
  fallback_id_label = f'S_{step.selector.id}'
  if raw_label and raw_label != fallback_id_label:
    return raw_label
  if graph is not None:
    resolved = graph.resolve_stream(step.selector)
    if (exp_nm := graph.explicit_stream_name(resolved)) is not None:
      return exp_nm
    prod = graph.producer(resolved)
    if prod is not None:
      return f'{prod.name or prod.op}#{prod.id}'
  return raw_label or fallback_id_label


def format_clock_step_expr(
    step: ClockStepLike,
    *,
    graph: Graph | None = None,
    enclosing_shift: int = 0,
) -> str:
  """Formats a clock refinement step in dependent/n-synchronous clock syntax.

  Examples:
    * Positive boolean stream `c`: `'clock(c)'`
    * Negated boolean stream `c`: `'clock(~c)'`
    * Tagged selector `s == Mode.WS`: `'clock(s == Mode.WS)'`
    * Value-erased symbol `load`: `'clock(load)'` / `'clock(~load)'`
    * Periodic boolean word: `'f5(f4t)3(f)*'`, `'(tf)*'`, `'(f)*'`, `'base'`

  Args:
    step: `ClockStep`, `ClockSymStep`, or `PeriodicStep` refinement to format.
    graph: Optional finalized `Graph` used to recognize anonymous boolean
      `StaticSequence` selectors as periodic words and to resolve deterministic
      producer labels.
    enclosing_shift: Leading pure left-shift (`k` in `fk(t)* >> ...`) already
      printed on the enclosing `Clock`, suppressed when it matches
      `step.delay_offset`.

  Returns:
    Formatted clock step string.
  """
  if isinstance(step, (ClockSymStep, VarRef)):
    return str(step)
  if isinstance(step, PeriodicStep):
    if step.selector is not None and graph is not None:
      resolved = graph.resolve_stream(step.selector)
      static_src = graph.static_source(resolved)
      if (
          static_src is not None
          and static_src.static_sequence is not None
          and static_src.static_sequence.is_bool()
      ):
        return _format_bool_static_sequence(
            static_src.static_sequence, negated=step.negated
        )
    return step.word.format_expr()
  if not step.is_boolean and not step.values:
    return 'base' if step.negated else '(f)*'
  if step.is_boolean and not step.negated and len(step.values) == 1:
    ((_, truth),) = tuple(step.values)
    raw_lbl = step.selector_label
    if raw_lbl.startswith(('False (S_', 'True (S_')):
      return '(f)*'
    if graph is not None and (
        step.delay_offset == 0 or step.delay_offset == enclosing_shift
    ):
      resolved = graph.resolve_stream(step.selector)
      static_src = graph.static_source(resolved)
      if (
          static_src is not None
          and static_src.static_sequence is not None
          and static_src.static_sequence.is_bool()
          and not graph.has_explicit_name(resolved, include_forwarded=False)
      ):
        return _format_bool_static_sequence(
            static_src.static_sequence, negated=not truth
        )
  sel = _selector_expr_label(step, graph=graph)
  if step.delay_offset > 0 and step.delay_offset != enclosing_shift:
    sel = f'shift_reg({sel}, {step.delay_offset})'
  return format_stream_step(
      sel,
      step.values,
      is_boolean=step.is_boolean,
      negated=step.negated,
  )


def _map_poly_var(var_str: str, var_map: dict[str, str] | None) -> str:
  """Maps `var_str` through optional local renumbering `var_map`."""
  if var_map is None:
    return var_str
  mapped = var_map.get(var_str)
  if mapped is None:
    mapped = _next_poly_var_name(len(var_map))
    var_map[var_str] = mapped
  return mapped


def _format_clock_spine(
    clk: Clock,
    step_fn: Callable[[ClockStepLike], str],
    var_map: dict[str, str] | None = None,
) -> str:
  """Formats `clk` by joining leading periodic, left, var, and right steps."""
  if clk.is_never:
    return '(f)*'
  parts: list[str] = []
  if (lp := clk.leading_periodic) is not None:
    parts.append(lp.format_expr())
  for step in clk.left_steps:
    step_str = step_fn(step)
    if step_str == '(f)*':
      return '(f)*'
    if step_str != 'base':
      parts.append(step_str)
  if clk.var is not None:
    parts.append(_map_poly_var(clk.var, var_map))
  for step in clk.steps:
    step_str = (
        _map_poly_var(str(step), var_map)
        if isinstance(step, VarRef)
        else step_fn(step)
    )
    if step_str == '(f)*':
      return '(f)*'
    if step_str != 'base':
      parts.append(step_str)
  return ' >> '.join(parts) if parts else 'base'


def format_clock_expr(
    clk: Clock,
    *,
    graph: Graph | None = None,
    var_map: dict[str, str] | None = None,
) -> str:
  """Formats `clk` in dependent & polymorphic n-synchronous clock syntax.

  Follows the associative right-chaining spine notation:
    * Base clock `BASE_CLOCK` -> `'base'`
    * Empty / never-active clock -> `'(f)*'`
    * Polymorphic clock variable `?a` -> `'?a'` (locally renumbered via
      `var_map` when provided)
    * Chained refinements -> `'clock(c1)'`, `'clock(~c1)'`,
      `'clock(s == Mode.WS) >> clock(c1)'`, `'f5(f4t)3(f)*'`,
      `'?a >> clock(c1)'`

  Args:
    clk: `Clock` to format.
    graph: Optional finalized `Graph` for periodic boolean word formatting and
      deterministic unnamed selector labels.
    var_map: Optional mutable dict mapping source polymorphic variable names
      (e.g. `'?g'`) to normalized local names (`'?a'`, `'?b'`, ...).

  Returns:
    Clock expression string.
  """
  return _format_clock_spine(
      clk,
      lambda step: format_clock_step_expr(
          step, graph=graph, enclosing_shift=clk.left_shift
      ),
      var_map=var_map,
  )


@dataclasses.dataclass(frozen=True)
class PortClock:
  """Clocked boundary port of a `@psyre_node` signature.

  Attributes:
    name: Port parameter, field, or stream label.
    stream: Resolved `Stream` bound to this port.
    clock: Inferred `Clock` of `stream`, or `None` when pruned/absent from the
      finalized `Graph`.
    clock_expr: Clock expression string (e.g. `'base'`, `'clock(c1)'`, `'?a'`,
      or `'<pruned>'`).
    is_live: `True` when `stream` is live in the analyzed `Graph`.
    static_repr: Compact static sequence/constant representation when `stream`
      is static, else `''`.
  """

  name: str
  stream: Stream
  clock: Clock | None
  clock_expr: str
  is_live: bool = True
  static_repr: str = ''


@dataclasses.dataclass(frozen=True)
class SubgraphStreamInfo:
  """Stream entry in a `@psyre_node` or `Graph` subgraph dump.

  Attributes:
    label: Deterministic display label for the stream relative to the scope.
    stream: Resolved `Stream` instance.
    role: Role within the subgraph (`'input'`, `'reset'`, `'captured'`,
      `'internal'`, or `'output'`).
    clock: Inferred `Clock` of `stream`, or `None` if unavailable.
    clock_expr: Extended clock expression string.
    producer_id: `Node.id` of the producing node, or `None` for external/static
      streams.
    static_repr: Compact static value/periodic-word summary for static streams.
  """

  label: str
  stream: Stream
  role: str
  clock: Clock | None
  clock_expr: str
  producer_id: int | None = None
  static_repr: str = ''


@dataclasses.dataclass(frozen=True)
class SubgraphNodeInfo:
  """Primitive `Node` entry in a `@psyre_node` or `Graph` subgraph dump.

  Attributes:
    node: Stage-1 `Node` instance.
    label: Node name stripped of the enclosing scope prefix.
    op: Primitive or operator name.
    clock: Execution `Clock` of `node`.
    clock_expr: Extended execution clock expression of `node`.
    input_labels: Deterministic labels for `node.inputs`.
    input_clocks: Extended clock expressions for `node.inputs` (per-port
      expected clocks).
    output_label: Deterministic label for `node.output`.
    output_clock_expr: Extended clock expression of `node.output`.
    reset_labels: Deterministic labels for `node.resets`.
    reset_clocks: Extended clock expressions for `node.resets`.
    is_stateful: `True` for stateful nodes.
    detail: Optional concise op parameter annotation (e.g. `'size=4'`,
      `'n=2'`).
  """

  node: Node
  label: str
  op: str
  clock: Clock
  clock_expr: str
  input_labels: tuple[str, ...]
  input_clocks: tuple[str, ...]
  output_label: str
  output_clock_expr: str
  reset_labels: tuple[str, ...] = ()
  reset_clocks: tuple[str, ...] = ()
  is_stateful: bool = False
  detail: str = ''


@dataclasses.dataclass(frozen=True)
class NodeSignature:
  """Clocked I/O signature of a `@psyre_node` invocation in a `Graph`.

  Attributes:
    scope: Underlying Stage-1 `NodeScope`.
    inputs: Ordered formal stream input `PortClock`s.
    outputs: Ordered formal stream output `PortClock`s.
    resets: External enclosing reset `PortClock`s active on this scope.
    captured: External streams read inside the scope not passed as formal args.
    base_clock: Longest common execution `Clock` across member nodes, or `None`
      for node-less scopes.
    base_clock_expr: Clock expression for `base_clock` (default `'base'`).
    node_count: Total live primitive nodes inside `scope` (recursively).
    direct_node_count: Live primitive nodes owned directly by `scope`.
    child_scopes: Paths of direct child `@psyre_node` scopes nested in `scope`.
  """

  scope: NodeScope
  inputs: tuple[PortClock, ...]
  outputs: tuple[PortClock, ...]
  resets: tuple[PortClock, ...] = ()
  captured: tuple[PortClock, ...] = ()
  base_clock: Clock | None = None
  base_clock_expr: str = 'base'
  node_count: int = 0
  direct_node_count: int = 0
  child_scopes: tuple[str, ...] = ()

  def format_compact(self, *, include_header: bool = True) -> str:
    """Formats this signature on a single line in extended clock syntax."""
    in_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.inputs)
    out_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.outputs)
    clauses: list[str] = []
    if self.resets:
      rst_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.resets)
      clauses.append(f'[reset: {rst_str}]')
    if self.captured:
      cap_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.captured)
      clauses.append(f'[captured: {cap_str}]')
    extra = f" {' '.join(clauses)}" if clauses else ''
    body = f'({in_str}){extra} -> ({out_str})'
    if not include_header:
      return body
    fn_tag = (
        f' [{self.scope.func_name}]'
        if self.scope.func_name != self.scope.name
        else ''
    )
    return f'@psyre_node {self.scope.path}{fn_tag}{body}'


@dataclasses.dataclass(frozen=True)
class SubgraphInfo:
  """Complete clocked signature, streams, and nodes for a `@psyre_node` scope.

  Attributes:
    signature: Clocked `NodeSignature` for the scope.
    streams: Ordered `SubgraphStreamInfo` entries for boundary and internal
      streams.
    nodes: Ordered `SubgraphNodeInfo` entries for primitive nodes in the scope.
  """

  signature: NodeSignature
  streams: tuple[SubgraphStreamInfo, ...]
  nodes: tuple[SubgraphNodeInfo, ...]


class ClockError(RuntimeError):  # pylint: disable=g-bad-exception-name
  """Raised when a Psyre Graph violates static synchronous clock rules."""

  node: Node | None

  def __init__(self, message: str, *, node: Node | None = None):
    """Initializes ClockError with a diagnostic message and optional Node."""
    self.node = node
    prefix = f'Clock error at {node}: ' if node is not None else 'Clock error: '
    super().__init__(f'{prefix}{message}')


class ClockAnalysis:
  """Inferred node, stream, port, and reset clocks for a finalized `Graph`.

  Unpinned static `Stream`s appear as distinct polymorphic clock variables
  (`?a`, `?b`, ...) in `stream_clock(stream)`. Concrete instantiation clocks
  for each consumer port and reset scope are available via `input_clock` and
  `reset_clock`.
  """

  def __init__(
      self,
      graph: Graph,
      node_clocks: Mapping[int, Clock],
      stream_clocks: Mapping[int, Clock],
      *,
      port_clocks: Mapping[tuple[int, int], Clock] | None = None,
      reset_clocks: Mapping[tuple[int, int], Clock] | None = None,
      arm_prefix_clocks: Mapping[int, tuple[Clock, ...]] | None = None,
      arm_clocks: Mapping[int, Clock] | None = None,
      buffer_plans: Mapping[int, BufferPlan] | None = None,
      unifiers: Sequence[StreamUnifier] = (),
      clock_context: ClockContext | None = None,
  ):
    """Initializes ClockAnalysis from inferred clock tables."""
    self._graph = graph
    self._node_clocks = dict(node_clocks)
    self._stream_clocks = dict(stream_clocks)
    self._port_clocks = {} if port_clocks is None else dict(port_clocks)
    self._reset_clocks = {} if reset_clocks is None else dict(reset_clocks)
    self._arm_prefix_clocks = (
        {} if arm_prefix_clocks is None else dict(arm_prefix_clocks)
    )
    self._arm_clocks = {} if arm_clocks is None else dict(arm_clocks)
    self._buffer_plans = {} if buffer_plans is None else dict(buffer_plans)
    self._unifiers = tuple(unifiers)
    self._clock_context = clock_context

  @property
  def buffer_plans(self) -> Mapping[int, BufferPlan]:
    """Read-only map of `node.id -> BufferPlan` for `auto` nodes."""
    return types.MappingProxyType(self._buffer_plans)

  def buffer_plan(self, node: Node) -> BufferPlan | None:
    """Returns inferred `BufferPlan` for an `auto` node, or None."""
    self._graph.validate_node(node)
    return self._buffer_plans.get(node.id)

  @property
  def unifiers(self) -> tuple[StreamUnifier, ...]:
    """Synthesized priority-draining stream unifiers."""
    return self._unifiers

  @property
  def clock_context(self) -> ClockContext | None:
    """Underlying dependent `ClockContext` when extended inference ran."""
    return self._clock_context

  @property
  def graph(self) -> Graph:
    """Finalized Graph analyzed by this ClockAnalysis."""
    return self._graph

  def covers(self, graph: Graph) -> bool:
    """Returns True if this analysis belongs to `graph` and covers all IR."""
    return (
        self._graph is graph
        and all(n.id in self._node_clocks for n in graph.nodes)
        and all(
            graph.resolve_stream(s).id in self._stream_clocks
            for s in graph.streams
        )
    )

  def stream_clock(self, stream: Stream) -> Clock:
    """Returns the inferred `Clock` of `stream`.

    Unpinned static streams return polymorphic clocks (`?a`, `?b`, ...).
    Dynamic streams and base-clock-pinned synthetic anchors return concrete
    clocks rooted at `BASE_CLOCK` (`base`).

    Args:
      stream: `Stream` belonging to `self.graph` (aliases are resolved).

    Returns:
      The inferred `Clock` for `stream`.

    Raises:
      ValueError: If `stream` does not belong to `self.graph`.
    """
    self._graph.require_finalized()
    resolved = self._graph.resolve_stream(stream)
    if resolved.id not in self._stream_clocks:
      raise ValueError(f'Stream {resolved!r} does not belong to this Graph.')
    return self._stream_clocks[resolved.id]

  def node_clock(self, node: Node) -> Clock:
    """Returns `node`'s execution `Clock`."""
    self._graph.validate_node(node)
    return self._node_clocks[node.id]

  def input_clock(self, node: Node, port_index: int) -> Clock:
    """Returns the expected execution `Clock` at `node.inputs[port_index]`.

    For same-clock inputs this equals `node_clock(node)`. For `merge` arms,
    `buffer`'s data input (`0`) and strictly subclocked predicate ports
    (`1`/`2`), and `current`'s subclocked data input (`1`), this returns the
    concrete clock on which that port is consumed (and on which a polymorphic
    static input is instantiated).

    Args:
      node: `Node` belonging to `self.graph`.
      port_index: Zero-based index into `node.inputs`.

    Returns:
      The concrete `Clock` expected at input `port_index`.

    Raises:
      IndexError: If `port_index` is outside `[0, len(node.inputs))`.
    """
    self._graph.validate_node(node)
    if port_index < 0 or port_index >= len(node.inputs):
      raise IndexError(
          f'Input port index {port_index} out of range for {node} '
          f'({len(node.inputs)} inputs).'
      )
    return self._port_clocks.get(
        (node.id, port_index), self._node_clocks[node.id]
    )

  def reset_clock(self, node: Node, reset_index: int) -> Clock:
    """Returns the scope `Clock` of `node.resets[reset_index]`.

    For a polymorphic static reset stream, this is the clock implied by the
    enclosing `match`/`automaton` arm scopes visible when that `reset(...)`
    context was opened (`scope.reset_depth <= reset_index`). For a dynamic or
    pinned reset stream, this equals its `stream_clock`.

    Args:
      node: `Node` belonging to `self.graph`.
      reset_index: Zero-based index into `node.resets`.

    Returns:
      The concrete `Clock` of the reset scope at `reset_index`.

    Raises:
      IndexError: If `reset_index` is outside `[0, len(node.resets))`.
    """
    self._graph.validate_node(node)
    if reset_index < 0 or reset_index >= len(node.resets):
      raise IndexError(
          f'Reset index {reset_index} out of range for {node} '
          f'({len(node.resets)} resets).'
      )
    if (node.id, reset_index) in self._reset_clocks:
      return self._reset_clocks[(node.id, reset_index)]
    return self.stream_clock(node.resets[reset_index])

  def resolve_reset_stream_clock(
      self,
      reset_stream: Stream,
      *,
      owner_stream: Stream | None = None,
      enclosing_clock: Clock | None = None,
  ) -> Clock:
    """Returns concrete grounded `Clock` for a reset stream in `reset_scope`."""
    rs = self._graph.resolve_stream(reset_stream)
    if not self._graph.is_polymorphic_static(rs):
      return ground_polymorphic_clock(self.stream_clock(rs))
    if owner_stream is not None:
      owner_prod = self._graph.producer(owner_stream)
      if owner_prod is not None:
        for r_idx, nd_r in enumerate(owner_prod.resets):
          if nd_r.id == rs.id:
            return ground_polymorphic_clock(self.reset_clock(owner_prod, r_idx))
    g_enclosing = (
        ground_polymorphic_clock(enclosing_clock)
        if enclosing_clock is not None
        else None
    )
    fallback: Clock | None = None
    for nd in self._graph.nodes:
      if not nd.is_stateful:
        continue
      for r_idx, nd_r in enumerate(nd.resets):
        if nd_r.id == rs.id:
          cand = ground_polymorphic_clock(self.reset_clock(nd, r_idx))
          if g_enclosing is None or cand.is_prefix_of(g_enclosing):
            return cand
          if fallback is None:
            fallback = cand
    return fallback if fallback is not None else BASE_CLOCK

  def arm_prefix_clocks(self, node: Node) -> tuple[Clock, ...]:
    """Returns the selector evaluation clock for each `ArmScope` on `node`."""
    self._graph.validate_node(node)
    return self._arm_prefix_clocks.get(node.id, ())

  def arms_clock(self, node: Node) -> Clock | None:
    """Returns the combined subclock implied by `node.arms`, or `None`."""
    self._graph.validate_node(node)
    return self._arm_clocks.get(node.id)

  def node_activity_clocks(self, node: Node) -> tuple[Clock, ...]:
    """Returns prefix Clocks from base/root up to node's execution Clock."""
    self._graph.validate_node(node)
    node_clk = self._node_clocks[node.id]
    return tuple(
        Clock(
            steps=node_clk.steps[:i],
            var=node_clk.var,
            left_shift=node_clk.left_shift,
            left_word=node_clk.left_word,
            left_steps=node_clk.left_steps,
        )
        for i in range(len(node_clk.steps) + 1)
    )

  def stream_clocks(
      self, streams: Mapping[str, Stream] | None = None
  ) -> dict[str, Clock]:
    """Maps names in `streams` (default `graph.output`) to `stream_clock`."""
    self._graph.require_finalized()
    target = self._graph.output if streams is None else streams
    if not isinstance(target, Mapping):
      raise TypeError(
          'stream_clocks() requires a Mapping of streams, got '
          f'{type(target).__name__}.'
      )
    result: dict[str, Clock] = {}
    for name, stream_obj in target.items():
      if not isinstance(stream_obj, Stream):
        raise TypeError(
            f'stream_clocks() entry {name!r} must be a Stream, got '
            f'{type(stream_obj).__name__}.'
        )
      result[str(name)] = self.stream_clock(stream_obj)
    return result

  def format_clocks(
      self,
      streams: Mapping[str, Stream] | None = None,
      *,
      indent: str = '  ',
  ) -> str:
    """Formats aligned `name : clock` lines for `streams`."""
    resolved = self.stream_clocks(streams)
    if not resolved:
      return ''
    width = max(len(name) for name in resolved)
    return '\n'.join(
        f'{indent}{name:<{width}} : {self.format_clock(clk)}'
        for name, clk in resolved.items()
    )

  def format_clock(self, clk: Clock) -> str:
    """Formats `clk` in extended dependent/n-synchronous clock syntax."""
    return format_clock_expr(clk, graph=self._graph)

  def _static_repr(self, stream: Stream) -> str:
    """Returns compact static sequence/word representation, or `''`."""
    src = self._graph.static_source(stream)
    if src is None or src.static_sequence is None:
      return ''
    seq = src.static_sequence
    if seq.is_bool() and not seq.is_one_periodic:
      return _format_bool_static_sequence(seq)
    return seq.format_compact()

  def _deterministic_stream_label(
      self,
      stream: Stream,
      *,
      scope_prefix: str = '',
      explicit_names: Mapping[int, str] | None = None,
      input_indices: Mapping[int, int] | None = None,
  ) -> str:
    """Returns a deterministic, human-readable stream label within `graph`."""
    s = self._graph.resolve_stream(stream)
    nm = (
        self._graph.explicit_stream_name(s)
        if explicit_names is None
        else explicit_names.get(s.id)
    )
    if nm is not None:
      if scope_prefix and nm.startswith(f'{scope_prefix}/'):
        return nm[len(scope_prefix) + 1 :]
      return nm
    prod = self._graph.producer(s)
    if prod is not None:
      local = prod.name or prod.op
      if scope_prefix and local.startswith(f'{scope_prefix}/'):
        local = local[len(scope_prefix) + 1 :]
      return f'{local}#{prod.id}'
    if s.static:
      return self._static_repr(s) or f'S_{s.id}'
    idx_map = (
        {inp.id: i for i, inp in enumerate(self._graph.input_streams())}
        if input_indices is None
        else input_indices
    )
    if s.id in idx_map:
      return f'in#{idx_map[s.id]}'
    return f'S_{s.id}'

  def _node_detail(self, node: Node) -> str:
    """Returns concise op-specific metadata for subgraph node listings."""
    parts: list[str] = []
    if node.is_auto():
      if (plan := self._buffer_plans.get(node.id)) is not None:
        parts.append(plan.format_detail())
    elif node.is_primitive('buffer') and 'size' in node.kwargs:
      parts.append(f"size={node.kwargs['size']}")
    if node.is_primitive('shift_reg'):
      stages = node.kwargs.get('stages', 1)
      parts.append(f'stages={stages}')
    if node.is_primitive('fby', 'pre', 'post', 'morph'):
      n_val = node.kwargs.get('n', 1)
      if isinstance(n_val, int) and not isinstance(n_val, bool) and n_val > 1:
        parts.append(f'n={n_val}')
    if node.is_primitive('when'):
      sel = node.kwargs.get('selector')
      if isinstance(sel, WhenSelector) and not sel.is_boolean:
        tags = [
            format_tag(v) for _, v in sorted(sel.values, key=tag_sort_key)
        ]
        if not tags:
          parts.append('match=*' if sel.negated else 'match=∅')
        elif len(tags) == 1:
          parts.append(f"match={'!=' if sel.negated else '=='}{tags[0]}")
        else:
          op = 'not in' if sel.negated else 'in'
          parts.append(f"match {op} {{{', '.join(tags)}}}")
    if node.is_static_stream():
      src = node.kwargs.get('source')
      if isinstance(src, Stream):
        if s_repr := self._static_repr(src):
          parts.append(f'values={s_repr}')
    return ', '.join(parts)

  def _common_clock(self, nodes: Sequence[Node]) -> Clock | None:
    """Returns longest common concrete prefix `Clock` across `nodes`."""
    if not nodes:
      return None
    clocked = [n for n in nodes if n.inputs or n.resets] or list(nodes)
    first = self._node_clocks[clocked[0].id]
    steps = first.steps
    var = first.var
    ls = first.left_shift
    lw = first.left_word
    lsteps = first.left_steps
    for member in clocked[1:]:
      m_clk = self._node_clocks[member.id]
      if (
          m_clk.var != var
          or m_clk.left_shift != ls
          or m_clk.left_word != lw
          or m_clk.left_steps != lsteps
      ):
        return BASE_CLOCK
      steps = steps[: lcp_len(steps, m_clk.steps)]
    return Clock(
        steps=steps, var=var, left_shift=ls, left_word=lw, left_steps=lsteps
    )

  def format_node_op_signature(
      self,
      node: Node,
      *,
      include_op: bool = True,
      include_const_false_resets: bool = False,
  ) -> str:
    """Formats a primitive `Node`'s port-to-output extended clock signature."""
    self._graph.validate_node(node)
    in_clks = [
        format_clock_expr(self.input_clock(node, idx), graph=self._graph)
        for idx in range(len(node.inputs))
    ]
    out_clk = format_clock_expr(
        self.stream_clock(node.output), graph=self._graph
    )
    rst_clks: list[str] = []
    if node.is_stateful and node.resets:
      for r_idx, r_s in enumerate(node.resets):
        if (
            not include_const_false_resets
            and self._graph.is_const_false_reset(r_s)
        ):
          continue
        rst_clks.append(
            format_clock_expr(self.reset_clock(node, r_idx), graph=self._graph)
        )
    rst_part = f" [reset: {', '.join(rst_clks)}]" if rst_clks else ''
    plan = self._buffer_plans.get(node.id)
    plan_part = f' [{plan.format_detail()}]' if plan is not None else ''
    prefix = node.op if include_op else ''
    return f"{prefix}({', '.join(in_clks)}){rst_part}{plan_part} -> {out_clk}"

  def _make_port_clock(
      self,
      name: str,
      raw_stream: Stream,
      var_map: dict[str, str],
  ) -> PortClock:
    """Builds a `PortClock` entry for `raw_stream`, handling pruned ports."""
    resolved = self._graph.resolve_stream(raw_stream)
    is_live = self._graph.has_stream(resolved) and (
        resolved.id in self._stream_clocks
    )
    if is_live:
      clk = self._stream_clocks[resolved.id]
      clk_expr = format_clock_expr(clk, graph=self._graph, var_map=var_map)
    else:
      clk = None
      clk_expr = '<pruned>'
    return PortClock(
        name=name,
        stream=resolved,
        clock=clk,
        clock_expr=clk_expr,
        is_live=is_live,
        static_repr=self._static_repr(resolved) if resolved.static else '',
    )

  def _build_scope_index(
      self,
  ) -> tuple[
      dict[int, tuple[Node, ...]],
      dict[int, tuple[Node, ...]],
      dict[int, tuple[str, ...]],
      dict[int, int],
  ]:
    """Indexes per-scope nodes, child paths, and input positions in O(N + S)."""
    rec_lists: dict[int, list[Node]] = {}
    dir_lists: dict[int, list[Node]] = {}
    for node in self._graph.nodes:
      if not node.node_scopes:
        continue
      for sid, _ in node.node_scopes:
        rec_lists.setdefault(sid, []).append(node)
      dir_lists.setdefault(node.node_scopes[-1][0], []).append(node)
    child_lists: dict[int, list[str]] = {}
    for sc in self._graph.node_scopes:
      if sc.parent_id is not None:
        child_lists.setdefault(sc.parent_id, []).append(sc.path)
    input_idx = {s.id: i for i, s in enumerate(self._graph.input_streams())}
    return (
        {sid: tuple(ns) for sid, ns in rec_lists.items()},
        {sid: tuple(ns) for sid, ns in dir_lists.items()},
        {pid: tuple(ps) for pid, ps in child_lists.items()},
        input_idx,
    )

  def _node_signature_with_index(
      self,
      target: NodeScope,
      *,
      var_map: dict[str, str] | None = None,
      all_nodes: tuple[Node, ...] | None = None,
      direct_nodes: tuple[Node, ...] | None = None,
      children: tuple[str, ...] | None = None,
      input_idx: Mapping[int, int] | None = None,
  ) -> NodeSignature:
    """Computes `NodeSignature` reusing pre-indexed scope membership."""
    local_vars: dict[str, str] = {} if var_map is None else var_map
    if all_nodes is None:
      all_nodes = self._graph.scope_nodes(target, recursive=True)
    if direct_nodes is None:
      direct_nodes = tuple(
          n
          for n in all_nodes
          if n.node_scopes and n.node_scopes[-1][0] == target.id
      )
    member_ids = {n.id for n in all_nodes}
    # pylint: disable=protected-access
    raw_resets = self._graph._scope_resets_from_members(
        target, all_nodes, member_ids, include_const_false=False
    )
    raw_captured = self._graph._scope_captured_inputs_from_members(
        target, all_nodes, member_ids
    )
    # pylint: enable=protected-access
    if input_idx is None and (raw_resets or raw_captured):
      input_idx = {s.id: i for i, s in enumerate(self._graph.input_streams())}

    inputs = tuple(
        self._make_port_clock(p_name, s, local_vars)
        for p_name, s in target.inputs
    )
    resets = tuple(
        self._make_port_clock(
            self._deterministic_stream_label(r, input_indices=input_idx),
            r,
            local_vars,
        )
        for r in raw_resets
    )
    captured = tuple(
        self._make_port_clock(
            self._deterministic_stream_label(c, input_indices=input_idx),
            c,
            local_vars,
        )
        for c in raw_captured
    )
    outputs = tuple(
        self._make_port_clock(p_name, s, local_vars)
        for p_name, s in target.outputs
    )
    base_clk = self._common_clock(all_nodes)
    base_expr = (
        format_clock_expr(base_clk, graph=self._graph, var_map=local_vars)
        if base_clk is not None
        else 'base'
    )
    if children is None:
      children = tuple(
          s.path for s in self._graph.node_scopes if s.parent_id == target.id
      )
    return NodeSignature(
        scope=target,
        inputs=inputs,
        outputs=outputs,
        resets=resets,
        captured=captured,
        base_clock=base_clk,
        base_clock_expr=base_expr,
        node_count=len(all_nodes),
        direct_node_count=len(direct_nodes),
        child_scopes=children,
    )

  def node_signature(
      self,
      scope: NodeScope | str,
      *,
      var_map: dict[str, str] | None = None,
  ) -> NodeSignature:
    """Computes the clocked I/O `NodeSignature` of a `@psyre_node` scope.

    Args:
      scope: `NodeScope` instance or unique `@psyre_node` scope path/name.
      var_map: Optional shared polymorphic clock-variable renumbering map.

    Returns:
      A frozen `NodeSignature` describing formal inputs, resets, captured
      inputs, outputs, base clock, and nested scope summary.
    """
    target = self._graph.resolve_node_scope(scope)
    return self._node_signature_with_index(target, var_map=var_map)

  def node_signatures(
      self,
      scopes: Iterable[NodeScope | str] | None = None,
  ) -> tuple[NodeSignature, ...]:
    """Returns clocked `NodeSignature`s for all (or selected) `@psyre_node`s."""
    self._graph.require_finalized()
    targets = (
        self._graph.node_scopes
        if scopes is None
        else tuple(self._graph.resolve_node_scope(sc) for sc in scopes)
    )
    if not targets:
      return ()
    if len(targets) == 1:
      return (self._node_signature_with_index(targets[0]),)
    rec_by_sid, dir_by_sid, children_by_pid, input_idx = (
        self._build_scope_index()
    )
    return tuple(
        self._node_signature_with_index(
            sc,
            all_nodes=rec_by_sid.get(sc.id, ()),
            direct_nodes=dir_by_sid.get(sc.id, ()),
            children=children_by_pid.get(sc.id, ()),
            input_idx=input_idx,
        )
        for sc in targets
    )

  def _build_subgraph_entries(
      self,
      *,
      nodes: Sequence[Node],
      streams: Sequence[Stream],
      scope_prefix: str,
      input_ids: Mapping[int, str],
      reset_ids: frozenset[int],
      captured_ids: frozenset[int],
      output_ids: Mapping[int, str],
      var_map: dict[str, str],
  ) -> tuple[tuple[SubgraphStreamInfo, ...], tuple[SubgraphNodeInfo, ...]]:
    """Builds `SubgraphStreamInfo` and `SubgraphNodeInfo` tuples."""
    explicit = self._graph.explicit_stream_names()
    in_idx = {s.id: i for i, s in enumerate(self._graph.input_streams())}

    def label_for(stream: Stream) -> str:
      s = self._graph.resolve_stream(stream)
      if s.id in input_ids:
        return input_ids[s.id]
      if s.id in output_ids:
        return output_ids[s.id]
      return self._deterministic_stream_label(
          s,
          scope_prefix=scope_prefix,
          explicit_names=explicit,
          input_indices=in_idx,
      )

    stream_infos: list[SubgraphStreamInfo] = []
    for raw_s in streams:
      s = self._graph.resolve_stream(raw_s)
      if s.id in output_ids:
        role = 'output'
      elif s.id in input_ids:
        role = 'input'
      elif s.id in reset_ids:
        role = 'reset'
      elif s.id in captured_ids:
        role = 'captured'
      else:
        role = 'internal'
      clk = self._stream_clocks.get(s.id)
      clk_expr = (
          format_clock_expr(clk, graph=self._graph, var_map=var_map)
          if clk is not None
          else '<pruned>'
      )
      prod = self._graph.producer(s)
      stream_infos.append(
          SubgraphStreamInfo(
              label=label_for(s),
              stream=s,
              role=role,
              clock=clk,
              clock_expr=clk_expr,
              producer_id=prod.id if prod is not None else None,
              static_repr=self._static_repr(s) if s.static else '',
          )
      )

    node_infos: list[SubgraphNodeInfo] = []
    for node in nodes:
      n_clk = self._node_clocks[node.id]
      n_clk_expr = format_clock_expr(
          n_clk, graph=self._graph, var_map=var_map
      )
      n_lbl = node.name or node.op
      if scope_prefix and n_lbl.startswith(f'{scope_prefix}/'):
        n_lbl = n_lbl[len(scope_prefix) + 1 :]
      in_lbls = tuple(label_for(s) for s in node.inputs)
      in_clks = tuple(
          format_clock_expr(
              self.input_clock(node, idx), graph=self._graph, var_map=var_map
          )
          for idx in range(len(node.inputs))
      )
      out_lbl = label_for(node.output)
      out_clk_expr = format_clock_expr(
          self.stream_clock(node.output), graph=self._graph, var_map=var_map
      )
      rst_lbls = tuple(label_for(r) for r in node.resets)
      rst_clks = tuple(
          format_clock_expr(
              self.reset_clock(node, r_idx), graph=self._graph, var_map=var_map
          )
          for r_idx in range(len(node.resets))
      )
      node_infos.append(
          SubgraphNodeInfo(
              node=node,
              label=n_lbl,
              op=node.op,
              clock=n_clk,
              clock_expr=n_clk_expr,
              input_labels=in_lbls,
              input_clocks=in_clks,
              output_label=out_lbl,
              output_clock_expr=out_clk_expr,
              reset_labels=rst_lbls,
              reset_clocks=rst_clks,
              is_stateful=node.is_stateful,
              detail=self._node_detail(node),
          )
      )
    return tuple(stream_infos), tuple(node_infos)

  def scope_subgraph(
      self,
      scope: NodeScope | str,
      *,
      recursive: bool = True,
  ) -> SubgraphInfo:
    """Returns full clocked signature, streams, and nodes for `scope`."""
    target = self._graph.resolve_node_scope(scope)
    var_map: dict[str, str] = {}
    sig = self.node_signature(target, var_map=var_map)
    nodes = self._graph.scope_nodes(target, recursive=recursive)
    streams = self._graph.scope_streams(target, recursive=recursive)
    input_ids = {p.stream.id: p.name for p in sig.inputs if p.is_live}
    reset_ids = frozenset(p.stream.id for p in sig.resets if p.is_live)
    captured_ids = frozenset(p.stream.id for p in sig.captured if p.is_live)
    output_ids = {p.stream.id: p.name for p in sig.outputs if p.is_live}
    stream_infos, node_infos = self._build_subgraph_entries(
        nodes=nodes,
        streams=streams,
        scope_prefix=target.path,
        input_ids=input_ids,
        reset_ids=reset_ids,
        captured_ids=captured_ids,
        output_ids=output_ids,
        var_map=var_map,
    )
    return SubgraphInfo(
        signature=sig,
        streams=stream_infos,
        nodes=node_infos,
    )

  def _format_subgraph_body(
      self,
      stream_infos: Sequence[SubgraphStreamInfo],
      node_infos: Sequence[SubgraphNodeInfo],
      *,
      child_scopes: Sequence[str] = (),
      indent: str = '',
  ) -> list[str]:
    """Formats aligned `children:`, `streams:`, and `nodes:` sections."""
    lines: list[str] = []
    if child_scopes:
      lines.append(
          f"{indent}  children ({len(child_scopes)}): "
          f"{', '.join(child_scopes)}"
      )
    lines.append(f'{indent}  streams ({len(stream_infos)}):')
    if stream_infos:
      role_w = max(len(s.role) + 2 for s in stream_infos)
      lbl_w = max(len(s.label) for s in stream_infos)
      for s_info in stream_infos:
        role_tag = f'[{s_info.role}]'
        suffix_parts: list[str] = []
        if s_info.static_repr and s_info.static_repr != s_info.label:
          suffix_parts.append(f'={s_info.static_repr}')
        if s_info.producer_id is not None:
          suffix_parts.append(f'producer=#{s_info.producer_id}')
        suffix = f"  ({', '.join(suffix_parts)})" if suffix_parts else ''
        lines.append(
            f'{indent}    {role_tag:<{role_w}} {s_info.label:<{lbl_w}} : '
            f'{s_info.clock_expr}{suffix}'
        )
    lines.append(f'{indent}  nodes ({len(node_infos)}):')
    if node_infos:
      id_w = max(len(f'#{n.node.id}') for n in node_infos)
      for n_info in node_infos:
        id_tag = f'#{n_info.node.id}'
        kind = '[stateful]' if n_info.is_stateful else '[comb]    '
        args: list[str] = []
        for in_lbl, in_clk in zip(n_info.input_labels, n_info.input_clocks):
          if in_clk != n_info.clock_expr:
            args.append(f'{in_lbl} : {in_clk}')
          else:
            args.append(in_lbl)
        if n_info.detail:
          args.append(n_info.detail)
        rst_str = ''
        if n_info.reset_labels:
          rst_items = [
              f'{r_lbl} : {r_clk}'
              for r_lbl, r_clk in zip(
                  n_info.reset_labels, n_info.reset_clocks
              )
          ]
          rst_str = f" resets=[{', '.join(rst_items)}]"
        out_str = f'{n_info.output_label} : {n_info.output_clock_expr}'
        lines.append(
            f'{indent}    {id_tag:<{id_w}} {kind} {n_info.label} = '
            f"{n_info.op}({', '.join(args)}){rst_str} -> {out_str}  "
            f'at {n_info.clock_expr}'
        )
    return lines

  def format_node_signature(
      self,
      scope: NodeScope | str,
      *,
      include_subgraph: bool = False,
      recursive: bool = True,
      compact: bool = False,
      indent: str = '',
  ) -> str:
    """Formats the clocked signature (and optional subgraph) of a `@psyre_node`.

    Args:
      scope: `NodeScope` instance or unique `@psyre_node` scope path/name.
      include_subgraph: When `True`, appends aligned `streams:` and `nodes:`
        sections describing the subgraph inside `scope`.
      recursive: When `include_subgraph=True`, whether to include streams and
        nodes from nested child `@psyre_node` calls (`True` by default).
      compact: When `True`, forces a single-line signature header regardless of
        line length.
      indent: Leading indentation string prepended to every output line.

    Returns:
      Formatted signature (and optional subgraph) string.
    """
    if include_subgraph:
      sub = self.scope_subgraph(scope, recursive=recursive)
      sig = sub.signature
    else:
      sub = None
      sig = self.node_signature(scope)
    one_line = f'{indent}{sig.format_compact(include_header=True)}'
    if compact or len(one_line) <= 88:
      header_lines = [one_line]
    else:
      fn_tag = (
          f' [{sig.scope.func_name}]'
          if sig.scope.func_name != sig.scope.name
          else ''
      )
      header_lines = [f'{indent}@psyre_node {sig.scope.path}{fn_tag}(']
      for port in sig.inputs:
        header_lines.append(f'{indent}  {port.name}: {port.clock_expr},')
      clauses: list[str] = []
      if sig.resets:
        rst_s = ', '.join(f'{p.name}: {p.clock_expr}' for p in sig.resets)
        clauses.append(f'[reset: {rst_s}]')
      if sig.captured:
        cap_s = ', '.join(f'{p.name}: {p.clock_expr}' for p in sig.captured)
        clauses.append(f'[captured: {cap_s}]')
      extra = f" {' '.join(clauses)}" if clauses else ''
      if not sig.outputs:
        header_lines.append(f'{indent}){extra} -> ()')
      elif len(sig.outputs) == 1:
        only = sig.outputs[0]
        header_lines.append(
            f'{indent}){extra} -> ({only.name}: {only.clock_expr})'
        )
      else:
        header_lines.append(f'{indent}){extra} -> (')
        for port in sig.outputs:
          header_lines.append(f'{indent}  {port.name}: {port.clock_expr},')
        header_lines.append(f'{indent})')
    if sub is None:
      return '\n'.join(header_lines)
    body_lines = self._format_subgraph_body(
        sub.streams,
        sub.nodes,
        child_scopes=sig.child_scopes if not recursive else (),
        indent=indent,
    )
    return '\n'.join((*header_lines, *body_lines))

  def format_node_signatures(
      self,
      scopes: Iterable[NodeScope | str] | None = None,
      *,
      include_subgraphs: bool = False,
      recursive: bool = False,
      compact: bool = False,
      indent: str = '',
  ) -> str:
    """Formats signatures for all (or selected) `@psyre_node` scopes in Graph.

    Args:
      scopes: Optional iterable of `NodeScope`s or scope names/paths. Defaults
        to every `@psyre_node` scope in `self.graph.node_scopes`.
      include_subgraphs: When `True`, appends each scope's streams and nodes.
      recursive: When `include_subgraphs=True`, whether parent scopes repeat
        nodes owned by nested child `@psyre_node` scopes (`False` by default so
        each node appears once under its innermost `@psyre_node` scope).
      compact: When `True`, formats every signature header on a single line.
      indent: Leading indentation string prepended to every output line.

    Returns:
      Formatted multi-scope report (empty string when no scopes are present).
    """
    self._graph.require_finalized()
    targets = self._graph.node_scopes if scopes is None else tuple(scopes)
    if not targets:
      return ''
    blocks = [
        self.format_node_signature(
            sc,
            include_subgraph=include_subgraphs,
            recursive=recursive,
            compact=compact,
            indent=indent,
        )
        for sc in targets
    ]
    sep = '\n\n' if include_subgraphs else '\n'
    return sep.join(blocks)

  def format_subgraph(
      self,
      scope: NodeScope | str | None = None,
      *,
      recursive: bool = True,
      indent: str = '',
  ) -> str:
    """Formats a clocked subgraph dump for `scope`, or the full `Graph`."""
    if scope is not None:
      return self.format_node_signature(
          scope,
          include_subgraph=True,
          recursive=recursive,
          indent=indent,
      )
    self._graph.require_finalized()
    var_map: dict[str, str] = {}
    explicit = self._graph.explicit_stream_names()
    in_streams = self._graph.input_streams()
    in_idx = {s.id: i for i, s in enumerate(in_streams)}
    input_ids = {
        s.id: self._deterministic_stream_label(
            s, explicit_names=explicit, input_indices=in_idx
        )
        for s in in_streams
    }
    out_streams = tuple(iter_output_leaves(self._graph.output))
    output_ids = {
        self._graph.resolve_stream(s).id: self._deterministic_stream_label(
            s, explicit_names=explicit, input_indices=in_idx
        )
        for s in out_streams
    }
    live_streams = tuple(
        s
        for s in self._graph.streams
        if self._graph.resolve_stream(s) is s
    )
    stream_infos, node_infos = self._build_subgraph_entries(
        nodes=self._graph.nodes,
        streams=live_streams,
        scope_prefix='',
        input_ids=input_ids,
        reset_ids=frozenset(),
        captured_ids=frozenset(),
        output_ids=output_ids,
        var_map=var_map,
    )
    in_hdr = ', '.join(
        f'{input_ids[s.id]}: '
        f'{format_clock_expr(self.stream_clock(s), graph=self._graph, var_map=var_map)}'
        for s in in_streams
    )
    out_hdr = ', '.join(
        f'{output_ids[self._graph.resolve_stream(s).id]}: '
        f'{format_clock_expr(self.stream_clock(s), graph=self._graph, var_map=var_map)}'
        for s in out_streams
    )
    header = f'{indent}graph({in_hdr}) -> ({out_hdr})'
    top_scopes = tuple(
        s.path for s in self._graph.node_scopes if s.parent_id is None
    )
    body = self._format_subgraph_body(
        stream_infos,
        node_infos,
        child_scopes=top_scopes,
        indent=indent,
    )
    return '\n'.join((header, *body))


class _ClockVar:
  """Mutable union-find clock variable (`α`) for Colaço-Pouzet unification."""

  __slots__ = ('link',)

  def __init__(self):
    self.link: '_ClockTerm | None' = None


class _BaseTerm:
  """Singleton representing the global base clock (`base`)."""

  __slots__ = ()


_BASE_TERM = _BaseTerm()
_TRUE_SELECTOR = WhenSelector(is_boolean=True, negated=False)


class _OnTerm:
  """Lazy subclock refinement `base >> clock(cond, selector)`."""

  __slots__ = ('base', 'cond', 'selector', 'owner_id', 'delay_offset')

  def __init__(
      self,
      base: '_ClockTerm',
      cond: Stream,
      selector: WhenSelector | None,
      owner_id: int | None = None,
      delay_offset: int = 0,
  ):
    self.base = base
    self.cond = cond
    self.selector = selector
    self.owner_id = owner_id
    self.delay_offset = delay_offset


class _LeftShiftTerm:
  """Lazy base-clock pipeline delay `f<stages>(t)* >> inner`."""

  __slots__ = ('stages', 'inner', 'reset_scope')

  def __init__(
      self,
      stages: int,
      inner: '_ClockTerm',
      reset_scope: tuple[int, ...] = (),
  ):
    self.stages = stages
    self.inner = inner
    self.reset_scope = reset_scope


class _PeriodicTerm:
  """Lazy periodic sampling step `base >> PeriodicStep(word, reset_scope)`."""

  __slots__ = ('base', 'step')

  def __init__(self, base: '_ClockTerm', step: PeriodicStep):
    self.base = base
    self.step = step


_ClockTerm = _BaseTerm | _ClockVar | _OnTerm | _LeftShiftTerm | _PeriodicTerm
_RootTerm = _BaseTerm | _ClockVar | _LeftShiftTerm
_Decomposed = tuple[
    _RootTerm, tuple[ClockStepLike, ...], tuple[_ClockTerm, ...]
]


def _unwrap_reset_id(graph: Graph, stream: Stream) -> int:
  """Unwraps `lower_resets` synthetic origins to a canonical reset stream ID."""
  curr = graph.resolve_stream(stream)
  seen: set[int] = set()
  while curr.id not in seen:
    seen.add(curr.id)
    prod = graph.producer(curr)
    if prod is None or not prod.is_lowered_synth:
      return curr.id
    if prod.lowered_origin is None:
      return curr.id
    curr = graph.resolve_stream(prod.lowered_origin)
  return curr.id


def node_reset_scope(graph: Graph, node: Node) -> tuple[int, ...]:
  """Returns canonical tuple of non-const-false reset stream IDs on `node`."""
  if not node.is_stateful or not node.resets:
    return ()
  return tuple(
      _unwrap_reset_id(graph, r)
      for r in node.resets
      if not graph.is_const_false_reset(r)
  )


def _has_arm_scope(node: Node) -> bool:
  """True when `node`'s default clock inherits enclosing `ArmScope`s."""
  # Zero-input stateless nodes (e.g. `random_stream()`) have no input carrying
  # `Absent`, so they stay on `BASE_CLOCK` and are sampled by `when` later.
  return bool(node.arms and (node.is_stateful or node.inputs))


def _extract_static_bool_word(
    graph: Graph, stream: Stream, *, negated: bool = False
) -> tuple[PeriodicWord, tuple[int, ...]] | None:
  """Extracts `(PeriodicWord, reset_scope)` from a static boolean `stream`."""
  resolved = graph.resolve_stream(stream)
  if (
      resolved.static
      and graph.producer(resolved) is None
      and resolved.static_sequence is not None
      and resolved.static_sequence.is_bool()
  ):
    w = PeriodicWord.from_static_sequence(resolved.static_sequence)
    return (~w if negated else w), ()
  prod = graph.producer(resolved)
  if prod is not None and prod.is_static_stream():
    src = prod.kwargs.get('source')
    if (
        isinstance(src, Stream)
        and src.static_sequence is not None
        and src.static_sequence.is_bool()
    ):
      w = PeriodicWord.from_static_sequence(src.static_sequence)
      return (~w if negated else w), node_reset_scope(graph, prod)
  return None


def _unwrap_shift_reg_selector(
    graph: Graph, sel_stream: Stream, base_steps: Sequence[Any]
) -> tuple[Stream, int, Stream | None]:
  """Unwraps chained `shift_reg(c, k)` selectors against leading `fk(t)*`."""
  lead_delays: list[tuple[int, tuple[int, ...]]] = []
  for st in base_steps:
    if not isinstance(st, PeriodicStep):
      break
    k_st = st.word.pure_left_shift
    if k_st is None or k_st <= 0:
      break
    if lead_delays and lead_delays[-1][1] == st.reset_scope:
      lead_delays[-1] = (lead_delays[-1][0] + k_st, st.reset_scope)
    else:
      lead_delays.append((k_st, st.reset_scope))
  if not lead_delays:
    return sel_stream, 0, None
  orig = graph.resolve_stream(sel_stream)
  curr = orig
  total_k = 0
  seen: set[int] = set()
  slot_idx = 0
  slot_rem = lead_delays[0][0]
  while curr.id not in seen and slot_idx < len(lead_delays):
    seen.add(curr.id)
    prod = graph.producer(curr)
    if (
        prod is None
        or not prod.is_primitive('shift_reg')
        or prod.arms
        or not prod.inputs
    ):
      break
    k = int(prod.kwargs.get('stages', 1))
    if (
        k <= 0
        or node_reset_scope(graph, prod) != lead_delays[slot_idx][1]
        or k > slot_rem
    ):
      break
    total_k += k
    slot_rem -= k
    curr = graph.resolve_stream(prod.inputs[0])
    if slot_rem == 0:
      slot_idx += 1
      if slot_idx < len(lead_delays):
        slot_rem = lead_delays[slot_idx][0]
  if total_k > 0:
    return curr, total_k, orig
  return sel_stream, 0, None


def _promote_selector_step(
    graph: Graph,
    sel_stream: Stream,
    norm: tuple[bool, frozenset[TagKey], bool],
    is_const_false: bool,
    label_fn: Callable[[Stream], str],
    *,
    delay_offset: int = 0,
    shifted_selector: Stream | None = None,
) -> ClockStepLike | None:
  """Converts a resolved selector into `PeriodicStep` or `ClockStep`."""
  if is_tautological_selector(norm):
    return None
  is_bool, vals, neg = norm
  resolved_sel = graph.resolve_stream(sel_stream)
  if (
      is_bool
      and not neg
      and not is_const_false
      and delay_offset == 0
      and len(vals) == 1
      and not graph.has_explicit_name(resolved_sel, include_forwarded=False)
  ):
    ((_, truth),) = tuple(vals)
    extracted = _extract_static_bool_word(
        graph, resolved_sel, negated=not truth
    )
    if extracted is not None:
      word, rst_scope = extracted
      if word.is_all_true:
        return None
      return PeriodicStep(
          word,
          reset_scope=rst_scope,
          selector=resolved_sel,
          negated=not truth,
      )
  label: str | None = None
  if is_const_false:
    cur_label = label_fn(resolved_sel)
    if cur_label == f'S_{resolved_sel.id}':
      label = f'{graph.const_bool(resolved_sel)!r} (S_{resolved_sel.id})'
  return ClockStep(
      resolved_sel,
      vals,
      negated=neg,
      is_boolean=is_bool,
      selector_label=label_fn(resolved_sel) if label is None else label,
      delay_offset=delay_offset,
      shifted_selector=shifted_selector,
  )


def _static_step_word_info(
    graph: Graph, step: Any
) -> tuple[PeriodicWord, tuple[int, ...]] | None:
  """Extracts `(PeriodicWord, reset_scope)` from a named static bool step."""
  if (
      not isinstance(step, ClockStep)
      or not step.is_boolean
      or step.negated
      or len(step.values) != 1
  ):
    return None
  ((_, truth),) = tuple(step.values)
  return _extract_static_bool_word(graph, step.selector, negated=not truth)


def _validate_current_input(
    graph: Graph,
    node: Node,
    node_clk: Clock,
    stream_clocks: Mapping[int, Clock],
    port_clocks: dict[tuple[int, int], Clock],
    label_fn: Callable[[Stream], str],
    *,
    ctx: ClockContext | None = None,
    node_spine: DepSpine | None = None,
    stream_spines: Mapping[int, DepSpine] | None = None,
    var_display: dict[int, str] | None = None,
) -> None:
  """Validates `current` input clock hierarchy and records `port_clocks`."""
  if not node.is_primitive('current') or len(node.inputs) < 2:
    return
  i_stream = node.inputs[1]
  if graph.is_polymorphic_static(i_stream):
    return
  i_clk = stream_clocks[i_stream.id]
  if not node_clk.is_prefix_of(i_clk):
    if (
        ctx is not None
        and node_spine is not None
        and stream_spines is not None
        and var_display is not None
    ):
      rew = ctx.is_subclock_modulo_laws(stream_spines[i_stream.id], node_spine)
      if rew is not None:
        i_clk = _spine_to_clock(rew, var_display)
        if i_clk != node_clk:
          port_clocks[(node.id, 1)] = i_clk
        return
    raise ClockError(
        f'current input {label_fn(i_stream)} has clock {i_clk}, '
        f'expected {node_clk} or a subclock of it.',
        node=node,
    )
  if i_clk != node_clk:
    port_clocks[(node.id, 1)] = i_clk


def _validate_node_resets(
    graph: Graph,
    node: Node,
    node_clk: Clock,
    stream_clocks: Mapping[int, Clock],
    reset_clocks: dict[tuple[int, int], Clock],
    label_fn: Callable[[Stream], str],
    arms_clk_fn: Callable[[Sequence[ArmScope]], Clock],
    *,
    allow_poly_stateful: bool = False,
    ctx: ClockContext | None = None,
    node_spine: DepSpine | None = None,
    stream_spines: Mapping[int, DepSpine] | None = None,
) -> None:
  """Checks reset stream clocks and activation scopes for `node`."""
  for r_idx, r_stream in enumerate(node.resets):
    if graph.is_polymorphic_static(r_stream):
      r_arms = node.arms_at_reset(r_idx)
      if r_arms:
        r_clk = arms_clk_fn(r_arms)
        if node_clk.is_polymorphic and not r_clk.is_polymorphic:
          r_steps = r_clk._concrete_steps()  # pylint: disable=protected-access
          lp = node_clk.leading_periodic
          left_all = (
              ((PeriodicStep(lp),) if lp is not None else ())
              + node_clk.left_steps
          )
          if (
              len(r_steps) <= len(left_all)
              and left_all[: len(r_steps)] == r_steps
          ):
            poly_steps: tuple[ClockStepLike, ...] = ()
          else:
            poly_steps = r_steps
          r_clk = Clock(
              steps=poly_steps,
              var=node_clk.var,
              left_shift=node_clk.left_shift,
              left_word=node_clk.left_word,
              left_steps=node_clk.left_steps,
          )
      elif node_clk.is_polymorphic:
        r_clk = Clock(
            var=node_clk.var,
            left_shift=node_clk.left_shift,
            left_word=node_clk.left_word,
            left_steps=node_clk.left_steps,
        )
      else:
        r_clk = BASE_CLOCK
    else:
      r_clk = stream_clocks[r_stream.id]
    if not r_clk.is_prefix_of(node_clk):
      ok_modulo = (
          ctx is not None
          and node_spine is not None
          and stream_spines is not None
          and not graph.is_polymorphic_static(r_stream)
          and ctx.is_subclock_modulo_laws(
              node_spine, stream_spines[r_stream.id]
          )
          is not None
      )
      if not ok_modulo:
        raise ClockError(
            f'reset stream {label_fn(r_stream)} on clock {r_clk} is '
            f'incompatible with reset scope clock {node_clk}.',
            node=node,
        )
    reset_clocks[(node.id, r_idx)] = r_clk
  if (
      node.is_stateful
      and not node.is_auto()
      and node_clk != BASE_CLOCK
      and not (allow_poly_stateful and node_clk.is_polymorphic)
      and not node.resets
  ):
    raise ClockError(
        f'stateful node executes on subclock {node_clk} outside a matching '
        f'activation scope (expected {BASE_CLOCK}; wrap in '
        '`with reset(False):`, `match()`, or `automaton()`).',
        node=node,
    )


def validate_clock_analysis(graph: Graph, clocks: Any) -> ClockAnalysis:
  """Validates that `clocks` is a `ClockAnalysis` produced for `graph`."""
  if not isinstance(clocks, ClockAnalysis):
    raise TypeError(
        f'Expected ClockAnalysis from check_clocks(graph), got '
        f'{type(clocks).__name__}.'
    )
  if clocks.graph is not graph:
    raise ValueError(
        'ClockAnalysis belongs to a different Graph; run check_clocks(graph) '
        'first.'
    )
  return clocks


def resolve_clock_selector(
    graph: Graph,
    cond_s: Stream,
    selector: WhenSelector | None,
    label_fn: Callable[[Stream], str],
    *,
    op: str = 'when',
    can_unwrap_when: Callable[[Node], bool] | None = None,
    can_unwrap_node: Callable[[Node], bool] | None = None,
    can_unwrap_poly: Callable[[Stream, Node], bool] | None = None,
    base_steps: Sequence[Any] | None = None,
) -> ClockStepLike | None:
  """Resolves a selector stream via `graph`, `shift_reg` unwrap, and promo."""
  resolved = graph.resolve_clock_selector_step(
      cond_s,
      selector,
      op=op,
      can_unwrap_when=can_unwrap_when,
      can_unwrap_node=can_unwrap_node,
      can_unwrap_poly=can_unwrap_poly,
  )
  if resolved is None:
    return None
  sel_stream, norm, is_const_false = resolved
  d_off = 0
  shifted_sel: Stream | None = None
  if base_steps is not None:
    sel_stream, d_off, shifted_sel = _unwrap_shift_reg_selector(
        graph, sel_stream, base_steps
    )
  return _promote_selector_step(
      graph,
      sel_stream,
      norm,
      is_const_false,
      label_fn,
      delay_offset=d_off,
      shifted_selector=shifted_sel,
  )


def _match_lifted_bool_merge(
    graph: Graph,
    cond_s: Stream,
    selector: WhenSelector | None,
    inner_resolving: frozenset[int],
    check_prod_clock: Callable[[Node], tuple[bool, bool]],
) -> tuple[Node, Stream, WhenSelector, Stream] | None:
  """Matches a lifted boolean `merge(s, p, False)` eligible for expansion."""
  if selector is not None and (
      selector.negated
      or (
          not selector.is_boolean
          and selector.values != frozenset({(True, True)})
      )
  ):
    return None
  curr = graph.resolve_stream(cond_s)
  if not graph.is_lifted_bool_merge(curr):
    return None
  prod = graph.producer(curr)
  if (
      prod is None
      or prod.id in inner_resolving
      or not prod.is_primitive('merge')
      or len(prod.inputs) < 2
  ):
    return None
  lookup = prod.kwargs.get('lookup')
  if not isinstance(lookup, MergeSelector):
    return None
  prod_is_prefix, prod_is_equal = check_prod_clock(prod)
  if not prod_is_prefix:
    return None
  non_false: list[tuple[int, Stream]] = []
  all_const_bool = True
  for idx, arm_stream in enumerate(prod.inputs[1:]):
    cb = graph.const_bool(arm_stream)
    if cb is None:
      all_const_bool = False
      non_false.append((idx, arm_stream))
    elif cb:
      non_false.append((idx, arm_stream))
  if all_const_bool or len(non_false) != 1:
    return None
  active_idx, active_arm = non_false[0]
  sel_stream = prod.inputs[0]
  for candidate in (sel_stream, active_arm):
    if (
        graph.is_polymorphic_static(candidate)
        and not candidate.is_one_periodic
        and not prod_is_equal
    ):
      return None
  return prod, sel_stream, lookup.arm_selector(active_idx), active_arm


def _materialize_external_streams(
    graph: Graph,
    stream_clocks: dict[int, Clock],
    materialize_fn: Callable[[Stream], Clock],
) -> None:
  """Materializes clocks for all producer-free external/static streams."""
  poly_idx = 0
  for stream in graph.streams:
    if graph.producer(stream) is None:
      if graph.is_polymorphic_static(stream):
        stream_clocks[stream.id] = Clock.polymorphic(poly_idx)
        poly_idx += 1
      else:
        stream_clocks[stream.id] = materialize_fn(stream)


def _compute_selector_labels(graph: Graph) -> dict[int, str]:
  """Computes human-readable selector labels from explicit stream names."""
  explicit_by_id = graph.explicit_stream_names()
  name_counts = collections.Counter(explicit_by_id.values())
  labels: dict[int, str] = {}
  for stream in graph.streams:
    name = explicit_by_id.get(stream.id)
    if name is None:
      labels[stream.id] = f'S_{stream.id}'
    elif name_counts[name] > 1:
      labels[stream.id] = f'{name}_{stream.id}'
    else:
      labels[stream.id] = name
  return labels


def _append_decomposed_step(
    base_dec: _Decomposed, step: ClockStepLike, term: _ClockTerm
) -> _Decomposed:
  """Appends `step` to `base_dec`, keeping steps unfused for unification."""
  root, steps, prefixes = base_dec
  if isinstance(step, PeriodicStep):
    if step.word.is_all_true:
      return base_dec
    if step.word.is_all_false:
      return (_BASE_TERM, (PeriodicStep(ALWAYS_FALSE),), (_BASE_TERM, term))
  return (root, steps + (step,), prefixes + (term,))


def _same_root(r1: _ClockTerm, r2: _ClockTerm) -> bool:
  """Returns True when two decomposed clock roots are identical."""
  if r1 is r2:
    return True
  if isinstance(r1, _LeftShiftTerm) and isinstance(r2, _LeftShiftTerm):
    return (
        r1.stages == r2.stages
        and r1.reset_scope == r2.reset_scope
        and _same_root(r1.inner, r2.inner)
    )
  return False


def _leading_left_shift_steps(root: _RootTerm) -> tuple[PeriodicStep, ...]:
  """Extracts leading `PeriodicStep(delay(k))` steps from a `_LeftShiftTerm`."""
  if not isinstance(root, _LeftShiftTerm):
    return ()
  out: list[PeriodicStep] = []
  cur: _ClockTerm = root
  while isinstance(cur, _LeftShiftTerm):
    out.append(PeriodicStep(delay(cur.stages), reset_scope=cur.reset_scope))
    cur = cur.inner
  return tuple(out)


def _dec_is_prefix(a: _Decomposed, b: _Decomposed) -> bool:
  """Returns True when decomposed clock term `a` is a prefix of `b`."""
  r1, s1, _ = a
  r2, s2, _ = b
  if r1 is _BASE_TERM and not s1:
    # Every concrete clock is rooted at `.`, so `.` prefixes every clock term.
    return True
  return _same_root(r1, r2) and len(s1) <= len(s2) and s2[: len(s1)] == s1


def _dec_is_equal(a: _Decomposed, b: _Decomposed) -> bool:
  """Returns True when decomposed clock terms `a` and `b` are equal."""
  return _same_root(a[0], b[0]) and a[1] == b[1]


class _ClockAnalyzer:
  """Infers and validates Lustre-style clocks via Colaço-Pouzet unification."""

  def __init__(self, graph: Graph):
    self._graph = graph
    self._all_vars: list[_ClockVar] = []
    self._node_terms: dict[int, _ClockTerm] = {}
    self._stream_terms: dict[int, _ClockTerm] = {}
    self._buffer_pred_terms: dict[tuple[int, int], _ClockTerm] = {}
    self._node_clocks: dict[int, Clock] = {}
    self._stream_clocks: dict[int, Clock] = {}
    self._port_clocks: dict[tuple[int, int], Clock] = {}
    self._reset_clocks: dict[tuple[int, int], Clock] = {}
    self._arm_prefix_clocks: dict[int, tuple[Clock, ...]] = {}
    self._arm_clocks: dict[int, Clock] = {}
    self._deferred_left_shifts: list[
        tuple[_ClockTerm, _ClockTerm, Node, tuple[str, Stream] | None, bool]
    ] = []
    self._selector_labels: dict[int, str] = _compute_selector_labels(graph)

  def _fresh_var(self) -> _ClockVar:
    var = _ClockVar()
    self._all_vars.append(var)
    return var

  def _label(self, stream: Stream) -> str:
    """Returns the disambiguated human-readable label for stream."""
    return self._selector_labels.get(stream.id, f'S_{stream.id}')

  def _find(self, term: _ClockTerm) -> _ClockTerm:
    """Follows union-find links with path compression."""
    if isinstance(term, _ClockVar) and term.link is not None:
      root = self._find(term.link)
      term.link = root
      return root
    return term

  def _resolve_step(
      self,
      base_dec: _Decomposed,
      cond_s: Stream,
      selector: WhenSelector | None,
      owner_id: int | None,
      resolving: frozenset[int],
  ) -> ClockStepLike | None:
    """Canonicalizes `(cond_s, selector)` on `base_dec`, or None if trivial."""
    inner_resolving = (
        resolving | {owner_id} if owner_id is not None else resolving
    )

    def can_unwrap_when(prod: Node) -> bool:
      if prod.id in inner_resolving:
        return False
      curr_term = self._stream_terms.get(prod.output.id)
      if curr_term is None:
        return False
      payload = prod.inputs[1]
      if (
          self._graph.is_polymorphic_static(payload)
          and not payload.is_one_periodic
      ):
        return False
      curr_dec = self._decompose(curr_term, inner_resolving | {prod.id})
      return _dec_is_prefix(curr_dec, base_dec)

    def can_unwrap_node(prod: Node) -> bool:
      if prod.id in inner_resolving:
        return False
      prod_term = self._node_terms.get(prod.id)
      if prod_term is None:
        return False
      prod_dec = self._decompose(prod_term, inner_resolving | {prod.id})
      return _dec_is_prefix(prod_dec, base_dec)

    def can_unwrap_poly(sel_s: Stream, prod: Node) -> bool:
      # A non-1-periodic polymorphic static stream on a strict ancestor clock
      # `prod_clk < base` advances on `prod_clk`'s ticks, *not* on `base`'s
      # ticks; collapsing across `prod` onto `sel_s` would lose that rate.
      if (
          not self._graph.is_polymorphic_static(sel_s)
          or sel_s.is_one_periodic
      ):
        return True
      if prod.id in inner_resolving:
        return False
      prod_term = self._node_terms.get(prod.id)
      if prod_term is None:
        return False
      prod_dec = self._decompose(prod_term, inner_resolving | {prod.id})
      return _dec_is_equal(prod_dec, base_dec)

    return resolve_clock_selector(
        self._graph,
        cond_s,
        selector,
        self._label,
        can_unwrap_when=can_unwrap_when,
        can_unwrap_node=can_unwrap_node,
        can_unwrap_poly=can_unwrap_poly,
        base_steps=(*_leading_left_shift_steps(base_dec[0]), *base_dec[1]),
    )

  def _expand_lifted_bool_merge(
      self,
      term: _OnTerm,
      base_dec: _Decomposed,
      resolving: frozenset[int],
  ) -> _Decomposed | None:
    """Expands `base on merge(s, p, False)` into `base on (s == ...) on p`."""
    inner_resolving = (
        resolving | {term.owner_id} if term.owner_id is not None else resolving
    )

    def check_prod_clock(prod: Node) -> tuple[bool, bool]:
      prod_term = self._node_terms.get(prod.id)
      if prod_term is None:
        return False, False
      prod_dec = self._decompose(prod_term, inner_resolving | {prod.id})
      is_pfx = _dec_is_prefix(prod_dec, base_dec)
      is_eq = _dec_is_equal(prod_dec, base_dec)
      if not is_pfx and isinstance(prod_dec[0], _ClockVar):
        if (
            len(prod_dec[1]) <= len(base_dec[1])
            and prod_dec[1] == base_dec[1][: len(prod_dec[1])]
        ):
          is_pfx = True
          is_eq = len(prod_dec[1]) == len(base_dec[1])
      return is_pfx, is_eq

    matched = _match_lifted_bool_merge(
        self._graph,
        term.cond,
        term.selector,
        inner_resolving,
        check_prod_clock,
    )
    if matched is None:
      return None
    prod, sel_stream, arm_sel, active_arm = matched
    mid_term = _OnTerm(term.base, sel_stream, arm_sel, owner_id=term.owner_id)
    next_term = _OnTerm(
        mid_term, active_arm, _TRUE_SELECTOR, owner_id=term.owner_id
    )
    return self._decompose(next_term, inner_resolving | {prod.id})

  def _decompose(
      self,
      term: _ClockTerm,
      resolving: frozenset[int] = frozenset(),
  ) -> _Decomposed:
    """Reduces `term` lazily to `(root, steps, prefix_terms)`."""
    t = self._find(term)
    if isinstance(t, (_BaseTerm, _ClockVar)):
      return (t, (), (t,))
    if isinstance(t, _PeriodicTerm):
      base_dec = self._decompose(t.base, resolving)
      return _append_decomposed_step(base_dec, t.step, t)
    if isinstance(t, _LeftShiftTerm):
      in_root, in_steps, in_pfxs = self._decompose(t.inner, resolving)
      if in_steps and _normalize_clock_steps(in_steps, fuse_selectors=True)[1]:
        return (_BASE_TERM, (PeriodicStep(ALWAYS_FALSE),), (_BASE_TERM, t))
      shifted_steps = shift_concrete_steps(in_steps, t.stages)
      if isinstance(in_root, _BaseTerm):
        shift_step = PeriodicStep(delay(t.stages), reset_scope=t.reset_scope)
        shifted_pfxs = tuple(
            _LeftShiftTerm(t.stages, p, t.reset_scope) for p in in_pfxs[:-1]
        ) + (t,)
        return (
            in_root,
            (shift_step, *shifted_steps),
            (in_root, *shifted_pfxs),
        )
      if (
          isinstance(in_root, _LeftShiftTerm)
          and in_root.reset_scope == t.reset_scope
      ):
        new_root = _LeftShiftTerm(
            t.stages + in_root.stages, in_root.inner, t.reset_scope
        )
      else:
        new_root = _LeftShiftTerm(t.stages, in_root, t.reset_scope)
      shifted_pfxs = (
          (new_root,)
          + tuple(
              _LeftShiftTerm(t.stages, p, t.reset_scope) for p in in_pfxs[1:-1]
          )
          + ((t,) if shifted_steps else ())
      )
      return (new_root, shifted_steps, shifted_pfxs)
    base_dec = self._decompose(t.base, resolving)
    expanded = self._expand_lifted_bool_merge(t, base_dec, resolving)
    if expanded is not None:
      return expanded
    step = self._resolve_step(
        base_dec, t.cond, t.selector, t.owner_id, resolving
    )
    if step is None:
      return base_dec
    if t.delay_offset > 0 and isinstance(step, ClockStep):
      step = dataclasses.replace(
          step,
          delay_offset=step.delay_offset + t.delay_offset,
          shifted_selector=None,
      )
    return _append_decomposed_step(base_dec, step, t)

  def _materialize(self, term: _ClockTerm) -> Clock:
    """Converts a grounded `_ClockTerm` into a concrete `Clock`."""
    _, steps, _ = self._decompose(term)
    return Clock(steps=steps)

  def _occurs_in(self, var: _ClockVar, term: _ClockTerm) -> bool:
    """Returns True if `var` appears anywhere inside `term`."""
    cur = self._find(term)
    while not isinstance(cur, _BaseTerm):
      if cur is var:
        return True
      if isinstance(cur, _ClockVar):
        return False
      if isinstance(cur, _LeftShiftTerm):
        cur = self._find(cur.inner)
      else:
        cur = self._find(cur.base)
    return False

  def _root_to_clock(
      self,
      root: _ClockTerm | None,
      steps: tuple[ClockStepLike, ...],
      var_names: dict[int, str],
  ) -> Clock:
    """Formats a decomposed `(root, steps)` pair into a `Clock` for errors."""
    left_steps: list[ClockStepLike] = []
    cur = root
    while isinstance(cur, _LeftShiftTerm):
      left_steps.append(
          PeriodicStep(delay(cur.stages), reset_scope=cur.reset_scope)
      )
      cur = self._find(cur.inner)
    var: str | None = None
    if isinstance(cur, _ClockVar):
      key = id(cur)
      if key not in var_names:
        var_names[key] = Clock.polymorphic(len(var_names)).var or '?a'
      var = var_names[key]
    return Clock(steps=steps, var=var, left_steps=tuple(left_steps))

  def _raise_mismatch(
      self,
      s1: tuple[ClockStepLike, ...],
      s2: tuple[ClockStepLike, ...],
      node: Node,
      mismatch: tuple[str, Stream] | None,
      *,
      r1: _ClockTerm | None = None,
      r2: _ClockTerm | None = None,
  ) -> None:
    """Raises a descriptive `ClockError` for incompatible clock step chains."""
    var_names: dict[int, str] = {}
    c1 = self._root_to_clock(r1, s1, var_names)
    c2 = self._root_to_clock(r2, s2, var_names)
    c1_str = str(c1)
    c2_str = str(c2)
    if c1_str == c2_str:
      c1_str = ' >> '.join(str(st) for st in c1._concrete_steps()) or 'base'  # pylint: disable=protected-access
      c2_str = ' >> '.join(str(st) for st in c2._concrete_steps()) or 'base'  # pylint: disable=protected-access
    if mismatch is not None:
      desc, stream = mismatch
      raise ClockError(
          f'{desc} {self._label(stream)} has clock {c1_str}, '
          f'expected {c2_str}.',
          node=node,
      )
    if not node.arms or c1.is_prefix_of(c2) or c2.is_prefix_of(c1):
      suffix = ''
    else:
      suffix = ' (incompatible with enclosing activity clock)'
    raise ClockError(
        f'incompatible input clocks {c1_str} vs {c2_str}{suffix}.',
        node=node,
    )

  def _term_from_steps(
      self, root: _ClockTerm, steps: Sequence[ClockStepLike]
  ) -> _ClockTerm:
    """Rebuilds a `_ClockTerm` from a root and a sequence of resolved steps."""
    cur = root
    for step in steps:
      if isinstance(step, PeriodicStep):
        cur = _PeriodicTerm(cur, step)
      elif isinstance(step, ClockStep):
        if step.shifted_selector is not None:
          cur = _OnTerm(cur, step.shifted_selector, step.to_when_selector())
        else:
          cur = _OnTerm(
              cur,
              step.selector,
              step.to_when_selector(),
              delay_offset=step.delay_offset,
          )
      else:
        raise ClockError(f'Unsupported clock step {step!r}.')
    return cur

  def _unify_left_shift_root(
      self,
      ls_term: _LeftShiftTerm,
      other_root: _RootTerm,
      other_steps: tuple[ClockStepLike, ...],
      *,
      ls_steps: tuple[ClockStepLike, ...] = (),
      node: Node,
      mismatch: tuple[str, Stream] | None,
      is_output: bool,
      allow_defer: bool = True,
  ) -> bool:
    """Attempts to peel `ls_term` against `(other_root, other_steps)`."""
    if (
        isinstance(other_root, _LeftShiftTerm)
        and ls_term.reset_scope == other_root.reset_scope
    ):
      common = min(ls_term.stages, other_root.stages)
      lhs_tail = try_shift_concrete_steps(ls_steps, -common)
      rhs_tail = try_shift_concrete_steps(other_steps, -common)
      if lhs_tail is None or rhs_tail is None:
        return False
      if ls_term.stages == common:
        lhs_root: _ClockTerm = ls_term.inner
      else:
        lhs_root = _LeftShiftTerm(
            ls_term.stages - common, ls_term.inner, ls_term.reset_scope
        )
      if other_root.stages == common:
        rhs_root: _ClockTerm = other_root.inner
      else:
        rhs_root = _LeftShiftTerm(
            other_root.stages - common,
            other_root.inner,
            other_root.reset_scope,
        )
      self._unify(
          self._term_from_steps(lhs_root, lhs_tail),
          self._term_from_steps(rhs_root, rhs_tail),
          node=node,
          mismatch=mismatch,
          is_output=is_output,
          allow_defer=allow_defer,
      )
      return True
    if (
        isinstance(other_root, _BaseTerm)
        and other_steps
        and isinstance(other_steps[0], PeriodicStep)
        and other_steps[0].reset_scope == ls_term.reset_scope
    ):
      shift_word = delay(ls_term.stages)
      acc_word = other_steps[0].word
      consumed = 1
      q = periodic_subclock_quotient(shift_word, acc_word)
      while (
          q is None
          and consumed < len(other_steps)
          and isinstance(other_steps[consumed], PeriodicStep)
          and other_steps[consumed].reset_scope == ls_term.reset_scope
      ):
        acc_word = flatten(acc_word, other_steps[consumed].word)
        consumed += 1
        q = periodic_subclock_quotient(shift_word, acc_word)
      if q is not None:
        lhs_tail = try_shift_concrete_steps(ls_steps, -ls_term.stages)
        rem_tail = try_shift_concrete_steps(
            other_steps[consumed:], -ls_term.stages
        )
        if lhs_tail is not None and rem_tail is not None:
          rem_steps = (
              ()
              if q.is_all_true
              else (PeriodicStep(q, reset_scope=ls_term.reset_scope),)
          ) + rem_tail
          self._unify(
              self._term_from_steps(ls_term.inner, lhs_tail),
              self._term_from_steps(other_root, rem_steps),
              node=node,
              mismatch=mismatch,
              is_output=is_output,
              allow_defer=allow_defer,
          )
          return True
    return False

  def _unwrap_pure_delay(
      self, root: _RootTerm, steps: tuple[ClockStepLike, ...]
  ) -> tuple[_ClockTerm, int, set[tuple[int, ...]]] | None:
    """Extracts `(inner_root, total_delay, reset_scopes)` for pure delays."""
    total = 0
    rsts: set[tuple[int, ...]] = set()
    cur: _ClockTerm = root
    while isinstance(cur, _LeftShiftTerm):
      total += cur.stages
      rsts.add(cur.reset_scope)
      cur = self._find(cur.inner)
    for step in steps:
      if not isinstance(step, PeriodicStep):
        return None
      k = step.word.pure_left_shift
      if k is None:
        return None
      if k > 0:
        total += k
        rsts.add(step.reset_scope)
    return cur, total, rsts

  def _can_defer_pure_delay_shift(
      self,
      r1: _RootTerm,
      s1: tuple[ClockStepLike, ...],
      r2: _RootTerm,
      s2: tuple[ClockStepLike, ...],
  ) -> bool:
    """True if `(r1, s1) == (r2, s2)` is a deferrable var pure-delay shift."""
    if not (isinstance(r1, _LeftShiftTerm) or isinstance(r2, _LeftShiftTerm)):
      return False
    u1 = self._unwrap_pure_delay(r1, s1)
    u2 = self._unwrap_pure_delay(r2, s2)
    if u1 is None or u2 is None:
      return False
    inner1, d1, rsts1 = u1
    inner2, d2, rsts2 = u2
    if not (isinstance(inner1, _ClockVar) or isinstance(inner2, _ClockVar)):
      return False
    if len(rsts1 | rsts2) > 1:
      return False
    if inner1 is inner2 and d1 != d2:
      return False
    return True

  def _drain_deferred_left_shifts(self, *, final: bool) -> None:
    """Re-unifies deferred pure-delay left-shift equations."""
    while self._deferred_left_shifts:
      pending = self._deferred_left_shifts
      self._deferred_left_shifts = []
      for t1, t2, node, mismatch, is_output in pending:
        self._unify(
            t1,
            t2,
            node=node,
            mismatch=mismatch,
            is_output=is_output,
            allow_defer=not final,
        )
      if final or len(self._deferred_left_shifts) >= len(pending):
        break

  def _unify(
      self,
      t1: _ClockTerm,
      t2: _ClockTerm,
      *,
      node: Node,
      mismatch: tuple[str, Stream] | None = None,
      is_output: bool = False,
      allow_defer: bool = True,
  ) -> None:
    """Unifies two `_ClockTerm`s with lazy step reduction and occurs check."""
    t1 = self._find(t1)
    t2 = self._find(t2)
    while (
        isinstance(t1, _LeftShiftTerm)
        and isinstance(t2, _LeftShiftTerm)
        and t1.stages == t2.stages
        and t1.reset_scope == t2.reset_scope
    ):
      t1 = self._find(t1.inner)
      t2 = self._find(t2.inner)
    r1, s1, p1 = self._decompose(t1)
    r2, s2, p2 = self._decompose(t2)
    m, n = len(s1), len(s2)
    while m > 0 and n > 0:
      if s1[m - 1] != s2[n - 1]:
        norm1, never1 = _normalize_clock_steps(s1[:m], fuse_selectors=True)
        norm2, never2 = _normalize_clock_steps(s2[:n], fuse_selectors=True)
        if never1 and never2:
          return
        if norm1 == norm2:
          if _same_root(r1, r2):
            return
          if isinstance(r1, _ClockVar) and not self._occurs_in(r1, r2):
            r1.link = r2
            return
          if isinstance(r2, _ClockVar) and not self._occurs_in(r2, r1):
            r2.link = r1
            return
        # Peel matching leading `PeriodicStep(delay(k))` (from `shift_reg`) so
        # `_ClockVar`s nested under left shifts still unify with shifted steps.
        if (
            s1[0] == s2[0]
            and (lead_k := leading_pure_shift(s1, allow_reset=True)) > 0
        ):
          u1 = try_shift_concrete_steps(s1[1:m], -lead_k)
          u2 = try_shift_concrete_steps(s2[1:n], -lead_k)
          if u1 is not None and u2 is not None:
            self._unify(
                self._term_from_steps(r1, u1),
                self._term_from_steps(r2, u2),
                node=node,
                mismatch=mismatch,
                is_output=is_output,
                allow_defer=allow_defer,
            )
            return
        if isinstance(r1, _LeftShiftTerm) and self._unify_left_shift_root(
            r1,
            r2,
            s2[:n],
            ls_steps=s1[:m],
            node=node,
            mismatch=mismatch,
            is_output=is_output,
            allow_defer=allow_defer,
        ):
          return
        if isinstance(r2, _LeftShiftTerm) and self._unify_left_shift_root(
            r2,
            r1,
            s1[:m],
            ls_steps=s2[:n],
            node=node,
            mismatch=mismatch,
            is_output=is_output,
            allow_defer=allow_defer,
        ):
          return
        if allow_defer and self._can_defer_pure_delay_shift(
            r1, s1[:m], r2, s2[:n]
        ):
          self._deferred_left_shifts.append(
              (t1, t2, node, mismatch, is_output)
          )
          return
        self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)
      m -= 1
      n -= 1
    if m == 0 and n == 0:
      if _same_root(r1, r2):
        return
      if isinstance(r1, _LeftShiftTerm) and isinstance(r2, _LeftShiftTerm):
        if self._unify_left_shift_root(
            r1,
            r2,
            (),
            node=node,
            mismatch=mismatch,
            is_output=is_output,
            allow_defer=allow_defer,
        ):
          return
        self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)
      if isinstance(r1, _ClockVar):
        if self._occurs_in(r1, r2):
          raise ClockError(
              f'cyclic clock dependency did not converge '
              f'(cannot unify {self._root_to_clock(r1, (), {})} with '
              f'{self._root_to_clock(r2, (), {})}).',
              node=node,
          )
        r1.link = r2
        return
      if isinstance(r2, _ClockVar):
        if self._occurs_in(r2, r1):
          raise ClockError(
              f'cyclic clock dependency did not converge '
              f'(cannot unify {self._root_to_clock(r2, (), {})} with '
              f'{self._root_to_clock(r1, (), {})}).',
              node=node,
          )
        r2.link = r1
        return
      self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)
    root, target = (r1, p2[n]) if m == 0 else (r2, p1[m])
    if isinstance(root, _LeftShiftTerm):
      other_r, other_s = (r2, s2[:n]) if m == 0 else (r1, s1[:m])
      if self._unify_left_shift_root(
          root,
          other_r,
          other_s,
          node=node,
          mismatch=mismatch,
          is_output=is_output,
          allow_defer=allow_defer,
      ):
        return
    if _same_root(r1, r2) or (
        isinstance(root, _ClockVar) and self._occurs_in(root, target)
    ):
      if is_output or node.is_primitive('fby', 'pre'):
        c_root = Clock(var='?a') if isinstance(r1, _ClockVar) else BASE_CLOCK
        c_sub = Clock(steps=s2 if m == 0 else s1, var=c_root.var)
        raise ClockError(
            f'cyclic clock dependency did not converge '
            f'(cannot unify {c_root} with subclock {c_sub}).',
            node=node,
        )
      self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)
    if isinstance(root, _ClockVar):
      root.link = target
      return
    if allow_defer and self._can_defer_pure_delay_shift(
        r1, s1[:m], r2, s2[:n]
    ):
      self._deferred_left_shifts.append((t1, t2, node, mismatch, is_output))
      return
    self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)

  def _trace_arms_terms(
      self, arms: Sequence[ArmScope]
  ) -> tuple[_ClockTerm, tuple[_ClockTerm, ...]]:
    """Computes symbolic subclock and per-arm selector evaluation terms."""
    term: _ClockTerm = _BASE_TERM
    prefixes: list[_ClockTerm] = []
    for scope in arms:
      cond_s = self._graph.resolve_stream(scope.cond)
      if not self._graph.is_polymorphic_static(cond_s):
        cond_term = self._stream_terms[cond_s.id]
        if _dec_is_prefix(self._decompose(term), self._decompose(cond_term)):
          term = cond_term
      prefixes.append(term)
      term = _OnTerm(term, cond_s, scope.selector)
    return term, tuple(prefixes)

  def _default_node_term(self, node: Node) -> _ClockTerm:
    """Computes default scope clock term from enclosing `arms` / `resets`."""
    arms_term = (
        self._trace_arms_terms(node.arms)[0] if _has_arm_scope(node) else None
    )
    if node.is_stateful and node.resets:
      reset_items: list[tuple[_ClockTerm, _Decomposed]] = []
      arms_dec = (
          self._decompose(arms_term) if arms_term is not None else None
      )
      for r in node.resets:
        if self._graph.is_polymorphic_static(r):
          continue
        r_term = self._stream_terms[r.id]
        r_dec = self._decompose(r_term)
        if arms_dec is None or _dec_is_prefix(arms_dec, r_dec):
          reset_items.append((r_term, r_dec))
      if reset_items:
        return max(
            reset_items,
            key=lambda item: (
                len(item[1][1]),
                isinstance(item[1][0], _ClockVar),
            ),
        )[0]
    if arms_term is not None:
      return arms_term
    return _BASE_TERM

  def _has_free_scope_var(self, node: Node) -> bool:
    """True if `node`'s scope default depends on an unresolved `_ClockVar`."""
    streams: list[Stream] = []
    if node.is_stateful:
      streams.extend(node.resets)
    if len(node.arms) > 1:
      streams.extend(
          self._graph.resolve_stream(scope.cond) for scope in node.arms[1:]
      )
    return any(
        not self._graph.is_polymorphic_static(s)
        and isinstance(self._decompose(self._stream_terms[s.id])[0], _ClockVar)
        for s in streams
    )

  def _buffer_pred_term(self, node: Node, port_idx: int) -> _ClockTerm:
    """Returns the clock term governing `buffer` predicate port `1` or `2`."""
    pred = node.inputs[port_idx]
    if not self._graph.is_polymorphic_static(pred):
      return self._stream_terms[pred.id]
    key = (node.id, port_idx)
    term = self._buffer_pred_terms.get(key)
    if term is None:
      term = self._fresh_var()
      self._buffer_pred_terms[key] = term
    return term

  def _subclock_port_terms(
      self, node: Node, node_term: _ClockTerm
  ) -> list[tuple[int, Stream, _ClockTerm, str]]:
    """Returns `(port_idx, stream, expected_term, desc)` for subclock ports."""
    if node.is_primitive('merge'):
      s_stream = node.inputs[0]
      lookup: MergeSelector = node.kwargs['lookup']
      return [
          (
              1 + idx,
              arm_stream,
              _OnTerm(node_term, s_stream, lookup.arm_selector(idx)),
              f'merge arm {idx}',
          )
          for idx, arm_stream in enumerate(node.inputs[1:])
      ]
    if node.is_primitive('buffer'):
      return [(
          0,
          node.inputs[0],
          _OnTerm(
              self._buffer_pred_term(node, 1),
              node.inputs[1],
              _TRUE_SELECTOR,
          ),
          'buffer input',
      )]
    return []

  def run(self) -> ClockAnalysis:
    """Computes node and stream clocks across the finalized Graph."""
    order = causal_node_order(self._graph)
    causal_pos = {node.id: idx for idx, node in enumerate(order)}

    # Phase 0 (Elaboration): polymorphic static streams have no shared var
    # (each use instantiates a fresh variable), base-pinned streams get
    # `_BASE_TERM`, unbound dynamic `Stream()`s get a shared `_ClockVar`, and
    # every node gets a `_ClockVar` (plus an output var for clock-changing ops).
    for stream in self._graph.streams:
      if self._graph.producer(stream) is None:
        if self._graph.is_polymorphic_static(stream):
          continue
        self._stream_terms[stream.id] = (
            _BASE_TERM
            if self._graph.is_base_clock_pinned(stream)
            else self._fresh_var()
        )
    for node in order:
      node_var = self._fresh_var()
      self._node_terms[node.id] = node_var
      self._stream_terms[node.output.id] = (
          self._fresh_var()
          if node.is_primitive('when', 'whennot', 'buffer', 'shift_reg')
          else node_var
      )

    # Phase 1a: unify `rate_inputs()`, clock-changing outputs, and un-scoped
    # input-free nodes (anchored to `_BASE_TERM`).
    scoped_defaults: list[Node] = []
    buffer_nodes: list[Node] = []
    for node in order:
      node_term = self._node_terms[node.id]
      if node.is_primitive('shift_reg'):
        stages = int(node.kwargs.get('stages', 1))
        in_s = node.inputs[0]
        rst_scope = node_reset_scope(self._graph, node)
        if stages == 0:
          if not self._graph.is_polymorphic_static(in_s):
            self._unify(node_term, self._stream_terms[in_s.id], node=node)
          else:
            self._unify(node_term, _BASE_TERM, node=node)
          self._unify(
              self._stream_terms[node.output.id],
              node_term,
              node=node,
              is_output=True,
          )
        elif _has_arm_scope(node):
          if not self._graph.is_polymorphic_static(in_s):
            self._unify(node_term, self._stream_terms[in_s.id], node=node)
          else:
            scoped_defaults.append(node)
          self._unify(
              self._stream_terms[node.output.id],
              _PeriodicTerm(
                  node_term, PeriodicStep(delay(stages), reset_scope=rst_scope)
              ),
              node=node,
              is_output=True,
          )
        elif len(node.inputs) >= 2:
          self._unify(node_term, _BASE_TERM, node=node)
          for s in node.inputs[:2]:
            if not self._graph.is_polymorphic_static(s):
              self._unify(self._stream_terms[s.id], _BASE_TERM, node=node)
          pres_term = _OnTerm(
              _BASE_TERM, node.inputs[1], _TRUE_SELECTOR, owner_id=node.id
          )
          self._unify(
              self._stream_terms[node.output.id],
              _LeftShiftTerm(stages, pres_term, reset_scope=rst_scope),
              node=node,
              is_output=True,
          )
        else:
          self._unify(node_term, _BASE_TERM, node=node)
          in_term = (
              _BASE_TERM
              if self._graph.is_polymorphic_static(in_s)
              else self._stream_terms[in_s.id]
          )
          self._unify(
              self._stream_terms[node.output.id],
              _LeftShiftTerm(stages, in_term, reset_scope=rst_scope),
              node=node,
              is_output=True,
          )
        continue
      if node.is_auto():
        raise ClockError(
            'auto() clock adapter requires extended clock inference.',
            node=node,
        )
      if node.is_primitive('buffer'):
        buffer_nodes.append(node)
        self._buffer_pred_term(node, 1)
        op_term = self._buffer_pred_term(node, 2)
        self._unify(
            self._stream_terms[node.output.id],
            _OnTerm(
                op_term,
                node.inputs[2],
                _TRUE_SELECTOR,
                owner_id=node.id,
            ),
            node=node,
            is_output=True,
        )
        continue
      dyn_ins = [
          s
          for s in node.rate_inputs()
          if not self._graph.is_polymorphic_static(s)
      ]
      for s in dyn_ins:
        self._unify(node_term, self._stream_terms[s.id], node=node)
      if not dyn_ins:
        has_dyn_resets = node.is_stateful and any(
            not self._graph.is_polymorphic_static(r) for r in node.resets
        )
        if _has_arm_scope(node) or has_dyn_resets:
          scoped_defaults.append(node)
        elif not (
            node.is_static_stream() and node.kwargs.get('clock_polymorphic')
        ):
          self._unify(node_term, _BASE_TERM, node=node)
      if node.is_primitive('when', 'whennot'):
        sel = (
            WhenSelector(is_boolean=True, negated=True)
            if node.op == 'whennot'
            else node.kwargs.get('selector')
        )
        self._unify(
            self._stream_terms[node.output.id],
            _OnTerm(node_term, node.inputs[0], sel, owner_id=node.id),
            node=node,
            is_output=True,
        )

    # Phase 1b: anchor input-free scoped nodes whose scope terms are already
    # determined (ordered by arm nesting depth, then causal order).
    scoped_defaults.sort(key=lambda n: (len(n.arms), causal_pos[n.id]))
    deferred_scoped: list[Node] = []
    for node in scoped_defaults:
      if self._has_free_scope_var(node):
        deferred_scoped.append(node)
      else:
        self._unify(
            self._node_terms[node.id],
            self._default_node_term(node),
            node=node,
        )

    # Phase 1c: unify subclocked input ports (`merge` arms, `buffer` input 0).
    for node in order:
      node_term = self._node_terms[node.id]
      for _, port_stream, expected_term, desc in self._subclock_port_terms(
          node, node_term
      ):
        if not self._graph.is_polymorphic_static(port_stream):
          self._unify(
              self._stream_terms[port_stream.id],
              expected_term,
              node=node,
              mismatch=(desc, port_stream),
          )

    # Phase 1d: anchor input-free scoped nodes whose dynamic resets/nested arms
    # depended on constraints resolved in Phase 1c.
    for node in deferred_scoped:
      self._unify(
          self._node_terms[node.id],
          self._default_node_term(node),
          node=node,
      )

    # Phase 2 (Grounding): default any still-free clock variables to their
    # enclosing scope default, deepest `current` consumer, or `_BASE_TERM`,
    # then anchor `buffer` nodes to the longest common prefix of their
    # `i_p_stream` and `o_p_stream` clocks.
    buffer_node_ids = {n.id for n in buffer_nodes}
    scoped_nodes = [
        n
        for n in order
        if n.id not in buffer_node_ids
        and (_has_arm_scope(n) or (n.is_stateful and n.resets))
    ]
    scoped_nodes.sort(
        key=lambda n: (
            -len(self._decompose(self._default_node_term(n))[1]),
            -len(n.arms),
            causal_pos[n.id],
        )
    )
    for node in scoped_nodes:
      if isinstance(self._find(self._node_terms[node.id]), _ClockVar):
        default_term = self._default_node_term(node)
        default_root, default_steps, _ = self._decompose(default_term)
        if default_root is not _BASE_TERM or default_steps:
          self._unify(self._node_terms[node.id], default_term, node=node)
    current_nodes = [
        n
        for n in order
        if n.is_primitive('current')
        and len(n.inputs) >= 2
        and not self._graph.is_polymorphic_static(n.inputs[1])
    ]
    current_nodes.sort(
        key=lambda n: len(self._decompose(self._node_terms[n.id])[1]),
        reverse=True,
    )
    for node in current_nodes:
      node_term = self._node_terms[node.id]
      i_root, i_steps, _ = self._decompose(
          self._stream_terms[node.inputs[1].id]
      )
      n_root, n_steps, n_prefixes = self._decompose(node_term)
      if isinstance(i_root, _ClockVar) and i_root is not n_root:
        overlap = 0
        max_k = min(len(n_steps), len(i_steps))
        for k in range(max_k, 0, -1):
          if i_steps[:k] == n_steps[len(n_steps) - k :]:
            overlap = k
            break
        self._unify(i_root, n_prefixes[len(n_steps) - overlap], node=node)
    # Ground free polymorphic static `buffer` predicate vars: inherit from a
    # dynamic sibling predicate when present, otherwise from enclosing scope.
    for node in buffer_nodes:
      for poly_idx, dyn_idx in ((1, 2), (2, 1)):
        pred_var = self._buffer_pred_terms.get((node.id, poly_idx))
        if (
            pred_var is not None
            and isinstance(self._find(pred_var), _ClockVar)
            and not self._graph.is_polymorphic_static(node.inputs[dyn_idx])
        ):
          self._unify(
              pred_var,
              self._stream_terms[node.inputs[dyn_idx].id],
              node=node,
          )
    for node in buffer_nodes:
      if not (_has_arm_scope(node) or (node.is_stateful and node.resets)):
        continue
      default_term = self._default_node_term(node)
      default_root, default_steps, _ = self._decompose(default_term)
      if default_root is _BASE_TERM and not default_steps:
        continue
      for poly_idx in (1, 2):
        pred_var = self._buffer_pred_terms.get((node.id, poly_idx))
        if pred_var is not None and isinstance(self._find(pred_var), _ClockVar):
          self._unify(pred_var, default_term, node=node)
    self._drain_deferred_left_shifts(final=False)
    deferred_buf_vars = {id(self._node_terms[n.id]) for n in buffer_nodes}
    for var in self._all_vars:
      if id(var) in deferred_buf_vars:
        continue
      root = self._find(var)
      if isinstance(root, _ClockVar) and id(root) not in deferred_buf_vars:
        root.link = _BASE_TERM
    self._drain_deferred_left_shifts(final=True)
    for node in buffer_nodes:
      _, s1, p1 = self._decompose(self._buffer_pred_term(node, 1))
      _, s2, _ = self._decompose(self._buffer_pred_term(node, 2))
      common_len = lcp_len(s1, s2)
      self._unify(self._node_terms[node.id], p1[common_len], node=node)

    # Phase 3 (Materialization & Validation): convert grounded terms into
    # concrete `Clock`s and validate prefix/reset/scope constraints.
    _materialize_external_streams(
        self._graph,
        self._stream_clocks,
        lambda s: self._materialize(self._stream_terms[s.id]),
    )
    for node in order:
      self._node_clocks[node.id] = self._materialize(self._node_terms[node.id])
      self._stream_clocks[node.output.id] = self._materialize(
          self._stream_terms[node.output.id]
      )
    for node in order:
      self._validate_node_clocks(node)
    return ClockAnalysis(
        self._graph,
        self._node_clocks,
        self._stream_clocks,
        port_clocks=self._port_clocks,
        reset_clocks=self._reset_clocks,
        arm_prefix_clocks=self._arm_prefix_clocks,
        arm_clocks=self._arm_clocks,
    )

  def _validate_node_clocks(self, node: Node) -> None:
    """Validates all instantaneous, subclock, current, and reset clocks."""
    if node.arms:
      arms_term, prefix_terms = self._trace_arms_terms(node.arms)
      self._arm_clocks[node.id] = self._materialize(arms_term)
      self._arm_prefix_clocks[node.id] = tuple(
          self._materialize(t) for t in prefix_terms
      )
    node_clk = self._node_clocks[node.id]
    if node.is_primitive('buffer'):
      _validate_concrete_buffer_preds(
          self._graph,
          node,
          node_clk,
          self._stream_clocks,
          self._port_clocks,
          self._label,
          lambda idx: self._materialize(
              self._buffer_pred_terms[(node.id, idx)]
          ),
          on_poly_mismatch=self._raise_poly_buffer_mismatch,
      )
    elif node.is_primitive('shift_reg') and int(
        node.kwargs.get('stages', 1)
    ) >= 1 and not _has_arm_scope(node):
      in_s = node.inputs[0]
      if not self._graph.is_polymorphic_static(in_s):
        in_clk = self._stream_clocks[in_s.id]
        if in_clk != node_clk:
          self._port_clocks[(node.id, 0)] = in_clk
    else:
      for stream in node.rate_inputs():
        if self._graph.is_polymorphic_static(stream):
          continue
        eff_clk = self._stream_clocks[stream.id]
        if not _clocks_periodic_equal(eff_clk, node_clk):
          self._raise_mismatch(node_clk.steps, eff_clk.steps, node, None)
    for port_idx, port_stream, expected_term, desc in self._subclock_port_terms(
        node, self._node_terms[node.id]
    ):
      expected_clk = self._materialize(expected_term)
      if expected_clk != node_clk:
        self._port_clocks[(node.id, port_idx)] = expected_clk
      if not self._graph.is_polymorphic_static(port_stream):
        eff_clk = self._stream_clocks[port_stream.id]
        if not _clocks_periodic_equal(eff_clk, expected_clk):
          self._raise_mismatch(
              eff_clk.steps, expected_clk.steps, node, (desc, port_stream)
          )
    _validate_current_input(
        self._graph,
        node,
        node_clk,
        self._stream_clocks,
        self._port_clocks,
        self._label,
    )
    _validate_node_resets(
        self._graph,
        node,
        node_clk,
        self._stream_clocks,
        self._reset_clocks,
        self._label,
        lambda arms: self._materialize(self._trace_arms_terms(arms)[0]),
    )

  def _raise_poly_buffer_mismatch(
      self, node: Node, pred_idx: int, pred_s: Stream
  ) -> None:
    """Raises a descriptive `ClockError` for polymorphic buffer predicates."""
    if pred_idx == 1:
      expected_in = self._materialize(
          _OnTerm(self._node_terms[node.id], pred_s, _TRUE_SELECTOR)
      )
      in_s = node.inputs[0]
      in_clk = self._stream_clocks[in_s.id]
      self._raise_mismatch(
          in_clk.steps, expected_in.steps, node, ('buffer input', in_s)
      )
    expected_out = self._materialize(
        _OnTerm(
            self._node_terms[node.id],
            pred_s,
            _TRUE_SELECTOR,
            owner_id=node.id,
        )
    )
    out_clk = self._stream_clocks[node.output.id]
    self._raise_mismatch(
        out_clk.steps,
        expected_out.steps,
        node,
        ('buffer output', node.output),
    )


def _validate_concrete_buffer_preds(
    graph: Graph,
    node: Node,
    node_clk: Clock,
    stream_clocks: Mapping[int, Clock],
    port_clocks: dict[tuple[int, int], Clock],
    label_fn: Callable[[Stream], str],
    poly_pred_clk_fn: Callable[[int], Clock],
    *,
    on_poly_mismatch: Callable[[Node, int, Stream], None] | None = None,
) -> None:
  """Validates predicate clocks on a concrete 3-arg `buffer` node."""
  for pred_idx in (1, 2):
    if pred_idx >= len(node.inputs):
      continue
    pred_s = node.inputs[pred_idx]
    if graph.is_polymorphic_static(pred_s):
      pred_clk = poly_pred_clk_fn(pred_idx)
      if pred_clk != node_clk:
        if on_poly_mismatch is not None:
          on_poly_mismatch(node, pred_idx, pred_s)
        raise ClockError(
            f'buffer predicate {pred_idx} {label_fn(pred_s)} has clock '
            f'{pred_clk}, expected {node_clk}.',
            node=node,
        )
      continue
    pred_clk = stream_clocks[pred_s.id]
    if not node_clk.is_prefix_of(pred_clk):
      raise ClockError(
          f'buffer predicate {pred_idx} {label_fn(pred_s)} has clock '
          f'{pred_clk}, incompatible with {node_clk}.',
          node=node,
      )
    if pred_clk != node_clk:
      port_clocks[(node.id, pred_idx)] = pred_clk


@dataclasses.dataclass(frozen=True, slots=True)
class _BufEdge:
  """Metadata for an explicit clock-adapting `auto` node during solving."""

  node: Node
  in_stream: Stream
  out_stream: Stream
  req_delay: int | None
  max_size: int | None
  ordering: str


def _collect_expr_vars_and_syms(
    expr: ClockExpr,
    scope_depth: int,
    user_vars: dict[int, VarRef],
    ctx: ClockContext,
) -> None:
  """Pre-registers user `ClockVar`s and `ClockSym`s with lexical scope depth."""
  if isinstance(expr, ClockVar):
    ref = user_vars.get(expr.uid)
    if ref is None or scope_depth < ref.scope_depth:
      ref = VarRef(
          uid=expr.uid,
          name=expr.name,
          scope_depth=scope_depth,
          is_user=True,
      )
      user_vars[expr.uid] = ref
    ctx.register_var(ref)
  elif isinstance(expr, ClockSym):
    ctx.register_sym(
        ClockSymStep(expr.name, expr.uid, negated=expr.negated), scope_depth
    )
  elif isinstance(expr, ChainClockExpr):
    for part in expr.parts:
      _collect_expr_vars_and_syms(part, scope_depth, user_vars, ctx)


def _alloc_var_display_name(
    v_ref: VarRef, var_display: dict[int, str]
) -> str:
  """Returns collision-free display name (`?name`) for `v_ref`."""
  v_name = var_display.get(v_ref.uid)
  if v_name is not None:
    return v_name
  base_nm = f'?{v_ref.name}'
  used = set(var_display.values())
  if base_nm not in used:
    v_name = base_nm
  else:
    suffix = 1
    while f'{base_nm}{suffix}' in used:
      suffix += 1
    v_name = f'{base_nm}{suffix}'
  var_display[v_ref.uid] = v_name
  return v_name


def _spine_to_clock(
    spine: DepSpine, var_display: dict[int, str]
) -> Clock:
  """Materializes a solved `DepSpine` into a public `Clock`."""
  if spine.is_never:
    return NEVER_CLOCK
  if not spine.parts:
    return BASE_CLOCK
  var_indices = [
      i for i, p in enumerate(spine.parts) if isinstance(p, VarRef)
  ]
  if not var_indices:
    return Clock(steps=spine.parts)
  first_v_idx = var_indices[0]
  v_name = _alloc_var_display_name(spine.parts[first_v_idx], var_display)
  left_parts = spine.parts[:first_v_idx]
  ls = 0
  lw: PeriodicWord | None = None
  left_steps: tuple[ClockStepLike, ...] = ()
  if left_parts:
    first_l = left_parts[0]
    if (
        len(left_parts) == 1
        and isinstance(first_l, PeriodicStep)
        and not first_l.reset_scope
    ):
      w = first_l.word
      if w.pure_left_shift is not None:
        ls = w.pure_left_shift
      else:
        lw = w
    elif (pls := leading_pure_shift(left_parts)) > 0:
      ls = pls
      left_steps = tuple(left_parts[1:])
    else:
      left_steps = tuple(left_parts)
  right_steps: list[ClockStepLike] = []
  for part in spine.parts[first_v_idx + 1 :]:
    if isinstance(part, VarRef):
      sub_nm = _alloc_var_display_name(part, var_display).lstrip('?')
      right_steps.append(
          VarRef(uid=part.uid, name=sub_nm, is_user=part.is_user)
      )
    else:
      right_steps.append(part)
  return Clock(
      steps=tuple(right_steps),
      var=v_name,
      left_shift=ls,
      left_word=lw,
      left_steps=left_steps,
  )


class _ExtendedClockSolver:
  """Dependent & polymorphic periodic clock solver using Tarjan SCC + P1-P4."""

  def __init__(self, graph: Graph):
    self._graph = graph
    self._ctx = ClockContext()
    self._labels = _compute_selector_labels(graph)
    self._user_vars: dict[int, VarRef] = {}
    self._node_spines: dict[int, DepSpine] = {}
    self._stream_spines: dict[int, DepSpine] = {}
    self._buffer_pred_spines: dict[tuple[int, int], DepSpine] = {}
    self._buffer_plans: dict[int, BufferPlan] = {}
    self._node_clocks: dict[int, Clock] = {}
    self._stream_clocks: dict[int, Clock] = {}
    self._port_clocks: dict[tuple[int, int], Clock] = {}
    self._reset_clocks: dict[tuple[int, int], Clock] = {}
    self._arm_prefix_clocks: dict[int, tuple[Clock, ...]] = {}
    self._arm_clocks: dict[int, Clock] = {}
    self._var_display: dict[int, str] = {}
    self._exported_stream_depth: dict[int, int] = {}
    scope_depth: dict[int, int] = {}
    for scope in graph.node_scopes:
      caller_depth = (
          0 if scope.parent_id is None else scope_depth.get(scope.parent_id, 0)
      )
      scope_depth[scope.id] = caller_depth + 1
      for _, out_s in scope.outputs:
        sid = graph.resolve_stream(out_s).id
        prev = self._exported_stream_depth.get(sid)
        if prev is None or caller_depth < prev:
          self._exported_stream_depth[sid] = caller_depth

  def _label(self, stream: Stream) -> str:
    """Returns the disambiguated human-readable label for `stream`."""
    return self._labels.get(stream.id, f'S_{stream.id}')

  def _stream_scope_depth(self, stream: Stream) -> int:
    """Returns the lexical `@psyre_node` scope depth of `stream`."""
    s = self._graph.resolve_stream(stream)
    prod = self._graph.producer(s)
    depth = (
        len(prod.node_scopes)
        if prod is not None
        else len(self._graph._stream_node_scopes.get(s.id, ()))  # pylint: disable=protected-access
    )
    return min(depth, self._exported_stream_depth.get(s.id, depth))

  def _solve(self, eqs: Sequence[tuple[DepSpine, DepSpine, Any]]) -> None:
    """Runs `ClockContext.solve_equations`, wrapping errors as `ClockError`."""
    if not eqs:
      return
    try:
      self._ctx.solve_equations(eqs)
    except ClockSolverError as err:
      raise ClockError(str(err), node=err.node) from err

  def _expand_lifted_bool_merge(
      self,
      cond_s: Stream,
      selector: WhenSelector | None,
      base_spine: DepSpine,
      owner_id: int | None,
      resolving: frozenset[int],
  ) -> DepSpine | None:
    """Expands `base on merge(s, p, False)` into `base on (s == ...) on p`."""
    inner_res = resolving | {owner_id} if owner_id is not None else resolving
    cur_base = self._ctx.apply(base_spine)

    def check_prod_clock(prod: Node) -> tuple[bool, bool]:
      prod_sp = self._ctx.apply(self._node_spines[prod.id])
      return (
          strip_prefix_modulo_periodic(cur_base, prod_sp) is not None,
          prod_sp == cur_base,
      )

    matched = _match_lifted_bool_merge(
        self._graph, cond_s, selector, inner_res, check_prod_clock
    )
    if matched is None:
      return None
    prod, sel_stream, arm_sel, active_arm = matched
    next_res = inner_res | {prod.id}
    mid = self._apply_selector_on_spine(
        cur_base, sel_stream, arm_sel, owner_id=owner_id, resolving=next_res
    )
    return self._apply_selector_on_spine(
        mid, active_arm, _TRUE_SELECTOR, owner_id=owner_id, resolving=next_res
    )

  def _resolve_selector_step(
      self,
      cond_s: Stream,
      selector: WhenSelector | None,
      *,
      base_spine: DepSpine | None = None,
      resolving: frozenset[int] = frozenset(),
  ) -> ClockStepLike | None:
    """Resolves a selector stream into a `PeriodicStep` or `ClockStep`."""

    def can_unwrap_poly(sel_s: Stream, prod: Node) -> bool:
      if (
          not self._graph.is_polymorphic_static(sel_s)
          or sel_s.is_one_periodic
      ):
        return True
      if base_spine is None or prod.id in resolving:
        return False
      prod_sp = self._ctx.apply(self._node_spines[prod.id])
      return prod_sp == self._ctx.apply(base_spine)

    def can_unwrap_node(prod: Node) -> bool:
      if prod.id in resolving:
        return False
      if base_spine is None:
        return prod.is_stream_op('__invert__')
      prod_sp = self._ctx.apply(self._node_spines[prod.id])
      if self._is_free_internal_var(prod_sp):
        return prod.is_stream_op('__invert__')
      cur_base = self._ctx.apply(base_spine)
      return strip_prefix_modulo_periodic(cur_base, prod_sp) is not None

    def can_unwrap_when(prod: Node) -> bool:
      if base_spine is None or prod.id in resolving:
        return False
      payload = prod.inputs[1]
      if (
          self._graph.is_polymorphic_static(payload)
          and not payload.is_one_periodic
      ):
        return False
      out_sp = self._ctx.apply(self._stream_spines[prod.output.id])
      cur_base = self._ctx.apply(base_spine)
      return strip_prefix_modulo_periodic(cur_base, out_sp) is not None

    base_steps = (
        self._ctx.apply(base_spine).parts if base_spine is not None else None
    )
    return resolve_clock_selector(
        self._graph,
        cond_s,
        selector,
        self._label,
        can_unwrap_when=can_unwrap_when,
        can_unwrap_node=can_unwrap_node,
        can_unwrap_poly=can_unwrap_poly,
        base_steps=base_steps,
    )

  def _apply_selector_on_spine(
      self,
      base_spine: DepSpine,
      cond_s: Stream,
      selector: WhenSelector | None,
      *,
      owner_id: int | None = None,
      resolving: frozenset[int] = frozenset(),
  ) -> DepSpine:
    """Computes `base_spine >> step(cond_s, selector)` including merge lifts."""
    cur_base = self._ctx.apply(base_spine)
    expanded = self._expand_lifted_bool_merge(
        cond_s, selector, cur_base, owner_id, resolving
    )
    if expanded is not None:
      return expanded
    step = self._resolve_selector_step(
        cond_s, selector, base_spine=cur_base, resolving=resolving
    )
    return cur_base if step is None else make_spine((cur_base, step))

  def _eval_clock_expr(
      self,
      expr: ClockExpr,
      resets: Sequence[Stream] = (),
      *,
      base_spine: DepSpine = BASE_SPINE,
  ) -> DepSpine:
    """Evaluates a resolved Stage-1 `ClockExpr` into a `DepSpine`."""
    if isinstance(expr, BaseClockExpr):
      return BASE_SPINE
    if isinstance(expr, ClockVar):
      ref = self._user_vars.get(expr.uid)
      if ref is None:
        ref = VarRef(uid=expr.uid, name=expr.name, scope_depth=0, is_user=True)
        self._user_vars[expr.uid] = ref
        self._ctx.register_var(ref)
      return DepSpine((ref,))
    if isinstance(expr, ClockSym):
      step = ClockSymStep(expr.name, expr.uid, negated=expr.negated)
      return DepSpine((step,))
    if isinstance(expr, PeriodicClockExpr):
      w = expr.word
      if w.is_all_true:
        return BASE_SPINE
      if w.is_all_false:
        return NEVER_SPINE
      eff_rst = tuple(
          _unwrap_reset_id(self._graph, r)
          for r in resets
          if not self._graph.is_const_false_reset(r)
      )
      return DepSpine((PeriodicStep(w, reset_scope=eff_rst),))
    if isinstance(expr, StreamClockRef):
      s = self._graph.resolve_stream(expr.stream)
      if self._graph.is_polymorphic_static(s):
        return DepSpine((self._ctx.fresh_var(f'poly_{s.id}'),))
      return self._stream_spines[s.id]
    if isinstance(expr, StreamStepExpr):
      sel = self._graph.resolve_stream(expr.selector)
      if expr.is_boolean and len(expr.values) == 1:
        ws = WhenSelector(
            is_boolean=True,
            negated=((True, False) in expr.values and not expr.negated),
        )
      else:
        ws = WhenSelector(
            is_boolean=False, values=expr.values, negated=expr.negated
        )
      step = self._resolve_selector_step(sel, ws, base_spine=base_spine)
      if step is None:
        return BASE_SPINE
      if expr.delay_offset > 0 and isinstance(step, ClockStep):
        step = dataclasses.replace(
            step,
            delay_offset=step.delay_offset + expr.delay_offset,
            shifted_selector=None,
        )
      return make_spine((step,))
    if isinstance(expr, ChainClockExpr):
      # Leading `delay(k) >> E` shifts relative selector steps and `VarRef`s
      # in `E` by `+k`, while preserving `StreamStepExpr(absolute_offset=True)`
      # emitted by `Clock._to_clock_expr()`.
      if (
          len(expr.parts) >= 2
          and isinstance(expr.parts[0], PeriodicClockExpr)
          and (lead_k := expr.parts[0].word.pure_left_shift)
      ):
        lead_sp = self._eval_clock_expr(
            expr.parts[0], resets, base_spine=base_spine
        )
        cur_unshifted = BASE_SPINE
        tail_parts: list[Any] = []
        for sub_expr in expr.parts[1:]:
          if isinstance(sub_expr, StreamStepExpr) and sub_expr.absolute_offset:
            abs_base = make_spine((lead_sp, *tail_parts))
            sub = self._eval_clock_expr(sub_expr, resets, base_spine=abs_base)
            if sub.is_never:
              return NEVER_SPINE
            tail_parts.extend(sub.parts)
          else:
            sub = self._eval_clock_expr(
                sub_expr, resets, base_spine=cur_unshifted
            )
            if sub.is_never:
              return NEVER_SPINE
            cur_unshifted = make_spine((cur_unshifted, sub))
            tail_parts.extend(shift_spine_steps(sub.parts, lead_k))
        return make_spine((lead_sp, *tail_parts))
      cur_sp = base_spine
      out_parts: list[DepSpine] = []
      for part in expr.parts:
        sub = self._eval_clock_expr(part, resets, base_spine=cur_sp)
        if sub.is_never:
          return NEVER_SPINE
        out_parts.append(sub)
        cur_sp = make_spine((cur_sp, sub))
      return make_spine(out_parts)
    raise ClockError(f'Unsupported ClockExpr {type(expr).__name__}.')

  def _trace_arms_spine(
      self, arms: Sequence[ArmScope]
  ) -> tuple[DepSpine, tuple[DepSpine, ...]]:
    """Computes symbolic subclock and per-arm selector spines."""
    cur = BASE_SPINE
    prefixes: list[DepSpine] = []
    for scope in arms:
      cond_s = self._graph.resolve_stream(scope.cond)
      if not self._graph.is_polymorphic_static(cond_s):
        c_sp = self._ctx.apply(self._stream_spines[cond_s.id])
        cur_app = self._ctx.apply(cur)
        if strip_prefix_modulo_periodic(c_sp, cur_app) is not None:
          cur = c_sp
      prefixes.append(cur)
      cur = self._apply_selector_on_spine(cur, cond_s, scope.selector)
    return cur, tuple(prefixes)

  def _buffer_pred_spine(self, node: Node, port_idx: int) -> DepSpine:
    """Returns the clock spine governing concrete `buffer` predicate port."""
    pred = node.inputs[port_idx]
    if not self._graph.is_polymorphic_static(pred):
      return self._stream_spines[pred.id]
    key = (node.id, port_idx)
    sp = self._buffer_pred_spines.get(key)
    if sp is None:
      var = self._ctx.fresh_var(
          f'bp_{node.id}_{port_idx}', scope_depth=len(node.node_scopes)
      )
      sp = DepSpine((var,))
      self._buffer_pred_spines[key] = sp
    return sp

  def _topo_scc_order(self) -> tuple[list[Node], dict[int, int]]:
    """Computes Tarjan SCC topological node order and `scc_rank[node.id]`."""
    nodes = self._graph.nodes
    adj: list[list[int]] = [[] for _ in range(len(nodes))]
    for node in nodes:
      seen_preds: set[int] = set()
      for s in (*node.inputs, *node.resets):
        prod = self._graph.producer(self._graph.resolve_stream(s))
        if prod is not None and prod.id not in seen_preds:
          seen_preds.add(prod.id)
          adj[prod.id].append(node.id)
      for arm in node.arms:
        if isinstance(arm.cond, Stream):
          prod = self._graph.producer(self._graph.resolve_stream(arm.cond))
          if prod is not None and prod.id not in seen_preds:
            seen_preds.add(prod.id)
            adj[prod.id].append(node.id)
    sccs = tarjan_scc(len(nodes), adj)
    ordered: list[Node] = []
    scc_rank: dict[int, int] = {}
    for rank, comp in enumerate(sccs):
      for nid in comp:
        scc_rank[nid] = rank
        ordered.append(nodes[nid])
    return ordered, scc_rank

  def _materialize_plan(self, raw_plan: BufferPlan) -> BufferPlan:
    """Replaces internal `DepSpine` fields on `raw_plan` with `Clock`s."""
    return BufferPlan(
        kind=raw_plan.kind,
        size=raw_plan.size,
        stages=raw_plan.stages,
        ordering=raw_plan.ordering,
        in_clock=_spine_to_clock(raw_plan.in_clock, self._var_display),
        out_clock=_spine_to_clock(raw_plan.out_clock, self._var_display),
        in_word=raw_plan.in_word,
        out_word=raw_plan.out_word,
        in_left_shift=raw_plan.in_left_shift,
        out_left_shift=raw_plan.out_left_shift,
        base_clock=_spine_to_clock(raw_plan.base_clock, self._var_display),
        reset_scope=raw_plan.reset_scope,
    )

  def _run_phase2_shifts(
      self,
      buf_edges: Sequence[_BufEdge],
      scc_rank: Mapping[int, int],
      pinned_var_uids: set[int],
  ) -> None:
    """Runs Phase 2a (`e_R`) and Phase 2b (`e_L` Bellman-Ford) on clusters."""
    if not buf_edges:
      return

    _TargetEdge = tuple[_BufEdge, int, PeriodicWord, tuple[int, ...]]
    edges_by_target: dict[int, list[_TargetEdge]] = {}
    target_var_ref: dict[int, VarRef] = {}
    for edge in buf_edges:
      out_sp = self._ctx.apply(self._stream_spines[edge.out_stream.id])
      if out_sp.is_never:
        continue
      out_k, out_b, out_w, out_rst = split_spine(out_sp)
      if (
          len(out_b) == 1
          and isinstance(out_b[0], VarRef)
          and out_b[0].uid not in pinned_var_uids
          and out_b[0].delay_offset == out_k
      ):
        v = out_b[0].with_delay_offset(0)
        target_var_ref[v.uid] = v
        edges_by_target.setdefault(v.uid, []).append(
            (edge, out_k, out_w, out_rst)
        )

    if not edges_by_target:
      return

    def _compose_words(w1: PeriodicWord, w2: PeriodicWord) -> PeriodicWord:
      if w1.is_all_true:
        return w2
      if w2.is_all_true:
        return w1
      return flatten(w1, w2)

    def _prefix_len_for_ones(word: PeriodicWord, target_ones: int) -> int:
      """Returns minimal prefix length of `word` containing `target_ones` 1s."""
      rem = target_ones
      pos = 0
      for bit, count in word.prefix:
        if bit:
          if rem <= count:
            return pos + rem
          rem -= count
        pos += count
      full_periods = (rem - 1) // word.period_ones
      pos += full_periods * word.period_len
      rem -= full_periods * word.period_ones
      for bit, count in word.period:
        if bit:
          if rem <= count:
            return pos + rem
          rem -= count
        pos += count
      return pos

    def _infer_cluster_word(
        in_w: PeriodicWord, out_w: PeriodicWord, node: Node
    ) -> PeriodicWord:
      if out_w.is_all_true:
        return in_w
      if in_w.period_ones == 0:
        if in_w.is_all_false:
          return ALWAYS_FALSE
        n_ones = in_w.prefix_ones
        if out_w.period_ones == 0 and n_ones > out_w.prefix_ones:
          raise ClockError(
              'Incompatible finite tick counts across reconvergent buffers.',
              node=node,
          )
        m_len = _prefix_len_for_ones(out_w, n_ones)
        return PeriodicWord(((True, m_len),), ((False, 1),))
      in_p, in_q = in_w.rate
      out_p, out_q = out_w.rate
      num = in_p * out_q
      den = in_q * out_p
      if out_p == 0 or num > den:
        raise ClockError(
            'Incompatible asymptotic rates across reconvergent buffers.',
            node=node,
        )
      if num == 0:
        return ALWAYS_FALSE
      if num == den:
        return ALWAYS_TRUE
      g = math.gcd(num, den)
      num //= g
      den //= g
      return PeriodicWord((), ((True, num), (False, den - num)))

    cluster_uids = sorted(
        edges_by_target,
        key=lambda uid: min(
            scc_rank[e.node.id] for e, _, _, _ in edges_by_target[uid]
        ),
    )
    cluster_set = set(cluster_uids)

    cluster_base: dict[int, tuple[Any, ...]] = {}
    cluster_word: dict[int, PeriodicWord] = {}
    cluster_rst: dict[int, tuple[int, ...]] = {}
    cluster_k: dict[int, int] = {}

    def _edge_in_info(
        edge: _BufEdge, scc_set: set[int]
    ) -> tuple[int, tuple[Any, ...], PeriodicWord, tuple[int, ...], int | None]:
      in_s = edge.in_stream
      if self._graph.is_polymorphic_static(in_s):
        return (0, (), ALWAYS_TRUE, (), None)
      sp = self._ctx.apply(self._stream_spines[in_s.id])
      k, b_parts, w, rst = split_spine(sp)
      # Unshift concrete `delay_offset`s under peeled leading `fk(t)*` so
      # `cluster_base` stays at its unshifted origin without double-shifting.
      lead_rst = (
          sp.parts[0].reset_scope
          if sp.parts and isinstance(sp.parts[0], PeriodicStep)
          else rst
      )
      b_parts, rem_k = unshift_base_steps(b_parts, k, lead_rst)
      if rem_k > 0:
        k -= rem_k
      if (
          b_parts
          and isinstance(b_parts[0], VarRef)
          and b_parts[0].uid in scc_set
      ):
        src_uid = b_parts[0].uid
        if src_uid in cluster_k and len(b_parts) == 1:
          src_w = cluster_word[src_uid]
          src_rst = cluster_rst[src_uid]
          src_k = cluster_k[src_uid]
          if (
              not src_w.is_all_true
              and not w.is_all_true
              and src_rst != rst
          ):
            raise ClockError(
                'Cannot compose periodic clocks with different reset scopes.',
                node=edge.node,
            )
          comb_w = _compose_words(src_w, w)
          comb_rst = rst if src_w.is_all_true else src_rst
          return (k + src_k, cluster_base[src_uid], comb_w, comb_rst, src_uid)
        return (k, b_parts, w, rst, src_uid)
      return (k, b_parts, w, rst, None)

    # Solve each cluster SCC completely (Phase 2a -> Phase 2b -> `bind_var`)
    # in upstream-first topological order (`tarjan_scc`), so every downstream
    # SCC sees finalized upstream bindings via `self._ctx.apply(...)`.
    _ExtEntry = tuple[
        _BufEdge, int, tuple[Any, ...], PeriodicWord, tuple[int, ...]
    ]
    cluster_pos = {uid: idx for idx, uid in enumerate(cluster_uids)}
    cluster_adj: list[list[int]] = [[] for _ in cluster_uids]
    for dst_pos, c_uid in enumerate(cluster_uids):
      seen_deps: set[int] = set()
      for edge, _, _, _ in edges_by_target[c_uid]:
        if self._graph.is_polymorphic_static(edge.in_stream):
          continue
        sp = self._ctx.apply(self._stream_spines[edge.in_stream.id])
        for ref in sp.var_refs():
          if (
              ref.uid in cluster_set
              and ref.uid != c_uid
              and ref.uid not in seen_deps
          ):
            seen_deps.add(ref.uid)
            cluster_adj[cluster_pos[ref.uid]].append(dst_pos)

    cluster_sccs = [
        [cluster_uids[pos] for pos in comp]
        for comp in tarjan_scc(len(cluster_uids), cluster_adj)
    ]

    for scc in cluster_sccs:
      scc_set = set(scc)
      ext_edges: list[_ExtEntry] = []
      poly_wildcards: set[int] = set()
      internal_edges: list[tuple[_BufEdge, int, PeriodicWord, int]] = []
      for c_uid in scc:
        for edge, e_out_k, e_out_w, e_out_rst in edges_by_target[c_uid]:
          if (
              self._graph.is_polymorphic_static(edge.in_stream)
              and edge.req_delay is None
          ):
            poly_wildcards.add(edge.node.id)
            continue
          in_k, in_b, in_w, in_rst, src_uid = _edge_in_info(edge, scc_set)
          if src_uid in scc_set:
            internal_edges.append((edge, in_k, in_w, e_out_k))
          else:
            req_w = _infer_cluster_word(in_w, e_out_w, edge.node)
            if e_out_w.is_all_true or not req_w.is_all_true:
              req_rst = in_rst
            else:
              req_rst = e_out_rst
            ext_edges.append((edge, in_k, in_b, req_w, req_rst))
      use_wildcards = bool(ext_edges)
      if not ext_edges:
        for edge, in_k, in_w, e_out_k in internal_edges:
          if in_k > e_out_k or not in_w.is_all_true:
            raise ClockError(
                'Non-causal cyclic clock dependency: unseeded feedback loop '
                'requires unbounded delay.',
                node=edge.node,
            )
        b0: tuple[Any, ...] = ()
        best_w = ALWAYS_TRUE
        eff_rst: tuple[int, ...] = ()
      else:
        _, _, b0, w0, _ = ext_edges[0]
        found_rst: tuple[int, ...] | None = None
        for edge, ki, bi, wi, rsti in ext_edges:
          if bi != b0:
            raise ClockError(
                'Cannot join uncorrelated dependent clocks across unannotated '
                f'buffers ({DepSpine(b0)} vs {DepSpine(bi)}).',
                node=edge.node,
            )
          if not same_asymptotic_rate(w0, wi):
            raise ClockError(
                'Incompatible asymptotic rates across reconvergent buffers.',
                node=edge.node,
            )
          if ki > 0 or not wi.is_all_true:
            if found_rst is None:
              found_rst = rsti
            elif rsti != found_rst:
              raise ClockError(
                  'Cannot join periodic clocks with different reset scopes.',
                  node=edge.node,
              )
        # Edge-order-independent Phase 2a candidate choice: test each incoming
        # word shifted minimally to satisfy all inputs and keep the candidate
        # with minimal worst-case buffer depth (`max_clock_delay`).
        words = [wi for _, _, _, wi, _ in ext_edges]
        best_w = w0
        best_score: tuple[int, int] | None = None
        for cand_base in words:
          e_r = max(min_causal_shift(wi, cand_base) for wi in words)
          cand = cand_base.prepend_false(e_r) if e_r > 0 else cand_base
          worst_cap = max(max_clock_delay(wi, cand) for wi in words)
          score = (worst_cap, e_r)
          if best_score is None or score < best_score:
            best_score = score
            best_w = cand
        eff_rst = () if found_rst is None else found_rst

      for c_uid in scc:
        cluster_base[c_uid] = b0
        cluster_word[c_uid] = best_w
        cluster_rst[c_uid] = eff_rst
        cluster_k[c_uid] = 0

      # Phase 2b: Bellman-Ford left base-cycle shift `e_L` over this SCC.
      max_passes = len(scc) + 1
      for pass_idx in range(max_passes):
        changed = False
        last_bad_edge: _BufEdge | None = None
        for c_uid in scc:
          out_w = cluster_word[c_uid]
          out_k = cluster_k[c_uid]
          for edge, e_out_k, e_out_w, _ in edges_by_target[c_uid]:
            if use_wildcards and edge.node.id in poly_wildcards:
              continue
            in_k, _, in_w, _, _ = _edge_in_info(edge, scc_set)
            eff_out_w = _compose_words(out_w, e_out_w)
            if not same_asymptotic_rate(in_w, eff_out_w):
              continue
            req_in_k = in_k + (edge.req_delay or 0)
            eff_out_k = out_k + e_out_k
            common = min(req_in_k, eff_out_k)
            need = min_causal_shift(
                in_w.prepend_false(req_in_k - common),
                eff_out_w.prepend_false(eff_out_k - common),
            )
            if edge.ordering == 'moore':
              c_m = min(req_in_k + 1, eff_out_k + need)
              need_m = min_causal_shift(
                  in_w.prepend_false(req_in_k + 1 - c_m),
                  eff_out_w.prepend_false(eff_out_k + need - c_m),
              )
              need += need_m
            if need > 0:
              out_k += need
              cluster_k[c_uid] = out_k
              changed = True
              last_bad_edge = edge
        if not changed:
          break
        if pass_idx == max_passes - 1:
          bad_node = (
              last_bad_edge.node
              if last_bad_edge is not None
              else edges_by_target[scc[0]][0][0].node
          )
          raise ClockError(
              'Non-causal cyclic clock dependency: feedback loop delay '
              'diverged.',
              node=bad_node,
          )

      for c_uid in scc:
        k = cluster_k[c_uid]
        b_parts = shift_spine_steps(cluster_base[c_uid], k)
        w = cluster_word[c_uid]
        rst = cluster_rst[c_uid]
        parts: list[Any] = []
        if k > 0:
          lead_rst = rst
          if not lead_rst and w.is_all_true:
            c_edge_ids = {e.node.id for e, _, _, _ in edges_by_target[c_uid]}
            has_unreset_in_shift = any(
                ki > 0 and not rsti
                for e, ki, _, _, rsti in ext_edges
                if e.node.id in c_edge_ids
            )
            if not has_unreset_in_shift:
              edge_rsts = {
                  node_reset_scope(self._graph, e.node)
                  for e, _, _, _ in edges_by_target[c_uid]
              }
              if len(edge_rsts) == 1:
                (only_rst,) = tuple(edge_rsts)
                if only_rst:
                  lead_rst = only_rst
          parts.append(PeriodicStep(delay(k), reset_scope=lead_rst))
        parts.extend(b_parts)
        if not w.is_all_true:
          parts.append(PeriodicStep(w, reset_scope=rst))
        try:
          self._ctx.bind_var(target_var_ref[c_uid], make_spine(parts))
        except ClockSolverError as err:
          raise ClockError(str(err), node=err.node) from err

  def _register_scopes(self, order: Sequence[Node]) -> list[Stream]:
    """Registers stream, `ClockVar`, and `ClockSym` lexical scope depths."""
    for stream in self._graph.streams:
      self._ctx.register_stream_scope(
          stream.id, self._stream_scope_depth(stream)
      )
    for ann in self._graph.clock_annotations:
      _collect_expr_vars_and_syms(
          ann.expr, ann.scope_depth, self._user_vars, self._ctx
      )
    for con in self._graph.clock_constraints:
      for c_expr in iter_constraint_exprs(con):
        _collect_expr_vars_and_syms(
            c_expr, con.scope_depth, self._user_vars, self._ctx
        )
    for node in order:
      if node.is_auto() and 'to' in node.kwargs:
        _collect_expr_vars_and_syms(
            node.kwargs['to'], len(node.node_scopes), self._user_vars, self._ctx
        )

    external_streams: list[Stream] = []
    for stream in self._graph.streams:
      if self._graph.producer(stream) is None:
        if self._graph.is_polymorphic_static(stream):
          continue
        if self._graph.is_base_clock_pinned(stream):
          self._stream_spines[stream.id] = BASE_SPINE
        else:
          v = self._ctx.fresh_var(
              f's{stream.id}', scope_depth=self._stream_scope_depth(stream)
          )
          self._stream_spines[stream.id] = DepSpine((v,))
          external_streams.append(stream)
    for node in order:
      n_depth = len(node.node_scopes)
      nv = self._ctx.fresh_var(f'n{node.id}', scope_depth=n_depth)
      self._node_spines[node.id] = DepSpine((nv,))
      if node.is_primitive('when', 'whennot', 'auto', 'buffer', 'shift_reg'):
        ov = self._ctx.fresh_var(f'o{node.id}', scope_depth=n_depth)
        self._stream_spines[node.output.id] = DepSpine((ov,))
      else:
        self._stream_spines[node.output.id] = self._node_spines[node.id]
    return external_streams

  @staticmethod
  def _is_free_internal_var(sp: DepSpine) -> bool:
    return (
        len(sp.parts) == 1
        and isinstance(sp.parts[0], VarRef)
        and not sp.parts[0].is_user
    )

  def _resolve_deferred_ops(
      self,
      order: Sequence[Node],
      deferred_when_sr: Sequence[Node],
      concrete_buffers: Sequence[Node],
      merge_nodes: Sequence[Node],
      deferred_eqs: Sequence[tuple[DepSpine, DepSpine, Any]],
      scoped_defaults: Sequence[Node],
  ) -> None:
    """Resolves `when`, `shift_reg`, `auto(delay=)`, `merge`, and `eq`s."""
    # Pass 1: resolve `when`/`whennot`, already-determined `scoped_defaults`,
    # base-clock `shift_reg`, and `auto(..., delay=k)` in topological order.
    deferred_ids = {n.id for n in deferred_when_sr}
    scoped_ids = {n.id for n in scoped_defaults}
    remaining_scoped: list[Node] = []

    for node in order:
      if node.id in scoped_ids:
        cur = self._ctx.apply(self._node_spines[node.id])
        if self._is_free_internal_var(cur):
          default_sp = self._default_node_spine(node)
          if not default_sp.var_refs() and not default_sp.is_base:
            self._solve([(cur, default_sp, node)])
          else:
            remaining_scoped.append(node)
      if node.id not in deferred_ids:
        continue
      n_sp = self._ctx.apply(self._node_spines[node.id])
      if node.is_primitive('when', 'whennot'):
        sel = (
            WhenSelector(is_boolean=True, negated=True)
            if node.op == 'whennot'
            else node.kwargs.get('selector')
        )
        out_exp = self._apply_selector_on_spine(
            n_sp, node.inputs[0], sel, owner_id=node.id
        )
        self._solve([(self._stream_spines[node.output.id], out_exp, node)])
      elif node.is_primitive('shift_reg') or (
          node.is_auto() and 'delay' in node.kwargs
      ):
        stages = int(
            node.kwargs['delay']
            if node.is_auto()
            else node.kwargs.get('stages', 1)
        )
        if node.is_primitive('shift_reg') and len(node.inputs) >= 2:
          in_sp = self._apply_selector_on_spine(
              BASE_SPINE, node.inputs[1], _TRUE_SELECTOR, owner_id=node.id
          )
        else:
          in_s = node.inputs[0]
          in_sp = (
              BASE_SPINE
              if self._graph.is_polymorphic_static(in_s)
              else self._ctx.apply(self._stream_spines[in_s.id])
          )
        rst_scope = node_reset_scope(self._graph, node)
        shift_step = PeriodicStep(delay(stages), reset_scope=rst_scope)
        if in_sp.is_never:
          shifted_in = NEVER_SPINE
        else:
          shifted_in = make_spine(
              (shift_step, *shift_spine_steps(in_sp.parts, stages))
          )
        self._solve([(self._stream_spines[node.output.id], shifted_in, node)])

    # Pass 2: resolve concrete 3-arg `buffer`s, `merge` arms, and multi-var
    # `clock_eq` constraints together so P3 LCP sees all branches at once.
    batch_eqs: list[tuple[DepSpine, DepSpine, Any]] = []
    for node in concrete_buffers:
      ip_sp = self._ctx.apply(self._buffer_pred_spine(node, 1))
      op_sp = self._ctx.apply(self._buffer_pred_spine(node, 2))
      out_exp = self._apply_selector_on_spine(
          op_sp, node.inputs[2], _TRUE_SELECTOR, owner_id=node.id
      )
      batch_eqs.append((self._stream_spines[node.output.id], out_exp, node))
      if not self._graph.is_polymorphic_static(node.inputs[0]):
        in_exp = self._apply_selector_on_spine(
            ip_sp, node.inputs[1], _TRUE_SELECTOR
        )
        batch_eqs.append((self._stream_spines[node.inputs[0].id], in_exp, node))
    for node in merge_nodes:
      n_sp = self._ctx.apply(self._node_spines[node.id])
      s_stream = node.inputs[0]
      lookup: MergeSelector = node.kwargs['lookup']
      for idx, arm_s in enumerate(node.inputs[1:]):
        if self._graph.is_polymorphic_static(arm_s):
          continue
        arm_exp = self._apply_selector_on_spine(
            n_sp, s_stream, lookup.arm_selector(idx)
        )
        batch_eqs.append((self._stream_spines[arm_s.id], arm_exp, node))
    batch_eqs.extend(deferred_eqs)
    self._solve(batch_eqs)

    # Pass 3: anchor remaining input-free scoped nodes (arms / dynamic resets).
    scope_eqs: list[tuple[DepSpine, DepSpine, Any]] = []
    for node in remaining_scoped:
      cur = self._ctx.apply(self._node_spines[node.id])
      if self._is_free_internal_var(cur):
        default_sp = self._default_node_spine(node)
        scope_eqs.append((cur, default_sp, node))
    self._solve(scope_eqs)

  def _default_node_spine(self, node: Node) -> DepSpine:
    """Computes default scope spine from enclosing `arms` / `resets`."""
    arms_sp = (
        self._trace_arms_spine(node.arms)[0]
        if _has_arm_scope(node)
        else BASE_SPINE
    )
    if node.is_stateful and node.resets:
      r_cands = [
          r_sp
          for r in node.resets
          if not self._graph.is_polymorphic_static(r)
          and strip_prefix_modulo_periodic(
              (r_sp := self._ctx.apply(self._stream_spines[r.id])), arms_sp
          )
          is not None
      ]
      if r_cands:
        return max(r_cands, key=lambda sp: len(sp.parts))
    return arms_sp

  def _ground_free_vars(
      self,
      order: Sequence[Node],
      concrete_buffers: Sequence[Node],
      buf_edges: Sequence[_BufEdge],
  ) -> None:
    """Grounds free internal vars (matching `_ClockAnalyzer` semantics)."""
    skip_ids = {n.id for n in concrete_buffers} | {e.node.id for e in buf_edges}
    scoped_nodes = [
        n
        for n in order
        if n.id not in skip_ids
        and (_has_arm_scope(n) or (n.is_stateful and n.resets))
    ]
    scoped_nodes.sort(
        key=lambda n: (-len(self._default_node_spine(n).parts), -len(n.arms))
    )
    for node in scoped_nodes:
      cur = self._ctx.apply(self._node_spines[node.id])
      if self._is_free_internal_var(cur):
        default_sp = self._default_node_spine(node)
        if not default_sp.is_base:
          self._solve([(cur, default_sp, node)])

    # Ground unbound `current` input variables to deepest `current` consumer.
    current_nodes = [
        n
        for n in order
        if n.is_primitive('current')
        and len(n.inputs) >= 2
        and not self._graph.is_polymorphic_static(n.inputs[1])
    ]
    current_nodes.sort(
        key=lambda n: len(self._ctx.apply(self._node_spines[n.id]).parts),
        reverse=True,
    )
    for node in current_nodes:
      n_sp = self._ctx.apply(self._node_spines[node.id])
      i_sp = self._ctx.apply(self._stream_spines[node.inputs[1].id])
      if (
          not i_sp.is_never
          and i_sp.parts
          and isinstance(i_sp.parts[0], VarRef)
          and not i_sp.parts[0].is_user
      ):
        i_var = i_sp.parts[0]
        if all(p != i_var for p in n_sp.parts):
          i_tail = i_sp.parts[1:]
          n_parts = n_sp.parts
          overlap = 0
          for k in range(min(len(n_parts), len(i_tail)), 0, -1):
            if i_tail[:k] == n_parts[len(n_parts) - k :]:
              overlap = k
              break
          target_sp = make_spine(n_parts[: len(n_parts) - overlap])
          self._solve([(DepSpine((i_var,)), target_sp, node)])

    # Ground concrete 3-arg buffer polymorphic predicate vars.
    for node in concrete_buffers:
      for poly_idx, other_idx in ((1, 2), (2, 1)):
        pred_sp = self._buffer_pred_spines.get((node.id, poly_idx))
        if pred_sp is None:
          continue
        cur = self._ctx.apply(pred_sp)
        if not self._is_free_internal_var(cur):
          continue
        other_sp = self._ctx.apply(self._buffer_pred_spine(node, other_idx))
        if not self._is_free_internal_var(other_sp):
          self._solve([(cur, other_sp, node)])
      if _has_arm_scope(node) or (node.is_stateful and node.resets):
        default_sp = self._default_node_spine(node)
        if not default_sp.is_base:
          for poly_idx in (1, 2):
            pred_sp = self._buffer_pred_spines.get((node.id, poly_idx))
            if pred_sp is None:
              continue
            cur = self._ctx.apply(pred_sp)
            if self._is_free_internal_var(cur):
              self._solve([(cur, default_sp, node)])

    # Ground remaining unbound non-user internal variables to `BASE_SPINE`,
    # excluding concrete 3-arg buffer node vars (anchored to predicate LCP).
    deferred_buf_uids: set[int] = set()
    for node in concrete_buffers:
      n_app = self._ctx.apply(self._node_spines[node.id])
      if len(n_app.parts) == 1 and isinstance(n_app.parts[0], VarRef):
        deferred_buf_uids.add(n_app.parts[0].uid)
    all_spines = [
        *self._stream_spines.values(),
        *self._node_spines.values(),
        *self._buffer_pred_spines.values(),
    ]
    for sp in all_spines:
      applied = self._ctx.apply(sp)
      for part in applied.parts:
        if (
            isinstance(part, VarRef)
            and not part.is_user
            and part.uid not in deferred_buf_uids
            and part.uid not in self._ctx.bindings
        ):
          self._ctx.bindings[part.uid] = BASE_SPINE

    # Anchor concrete 3-arg buffer node clocks to predicate LCP.
    for node in concrete_buffers:
      p1 = self._ctx.apply(self._buffer_pred_spine(node, 1))
      p2 = self._ctx.apply(self._buffer_pred_spine(node, 2))
      lcp = lcp_len(p1.parts, p2.parts)
      self._solve(
          [(self._node_spines[node.id], make_spine(p1.parts[:lcp]), node)]
      )

  def _size_buffers(self, buf_edges: Sequence[_BufEdge]) -> None:
    """Sizes every `auto` edge via `analyze_dep_edge`."""
    static_word_cb = functools.partial(_static_step_word_info, self._graph)
    for edge in buf_edges:
      out_sp = self._ctx.apply(self._stream_spines[edge.out_stream.id])
      if self._graph.is_polymorphic_static(edge.in_stream):
        if edge.req_delay is not None:
          in_sp = BASE_SPINE
        else:
          in_sp = out_sp
      else:
        in_sp = self._ctx.apply(self._stream_spines[edge.in_stream.id])
      in_sp, out_sp = self._ctx.rewrite_to_shared_base(in_sp, out_sp)
      try:
        raw_plan = analyze_dep_edge(
            in_sp,
            out_sp,
            max_size=edge.max_size,
            ordering=edge.ordering,
            node=edge.node,
            node_reset_scope=node_reset_scope(self._graph, edge.node),
            static_word_fn=static_word_cb,
        )
      except ClockSolverError as err:
        raise ClockError(str(err), node=err.node or edge.node) from err
      mat_plan = self._materialize_plan(raw_plan)
      self._buffer_plans[edge.node.id] = mat_plan
      if mat_plan.kind == 'wire':
        self._node_spines[edge.node.id] = out_sp
      elif mat_plan.kind == 'shift_reg':
        self._node_spines[edge.node.id] = (
            BASE_SPINE
            if mat_plan.out_left_shift > mat_plan.in_left_shift
            else raw_plan.base_clock
        )
      else:
        self._node_spines[edge.node.id] = (
            BASE_SPINE
            if (mat_plan.in_left_shift > 0 or mat_plan.out_left_shift > 0)
            else raw_plan.base_clock
        )

  def _verify_assertions(
      self,
      check_anns: Sequence[Any],
      check_exclusives: Sequence[ExclusiveConstraint],
      check_partitions: Sequence[PartitionConstraint],
  ) -> None:
    """Verifies `check_clock`, `check_exclusive`, and `check_partition`."""
    for ann in check_anns:
      s = self._graph.resolve_stream(ann.stream)
      if self._graph.is_polymorphic_static(s):
        continue
      actual = self._ctx.apply(self._stream_spines[s.id])
      expected = self._ctx.apply(self._eval_clock_expr(ann.expr, ann.resets))
      if not self._ctx.are_equal_modulo_laws(actual, expected):
        raise ClockError(
            f'check_clock failed for {self._label(s)}: inferred {actual}, '
            f'expected {expected}.',
            node=self._graph.producer(s),
        )
    for con in check_exclusives:
      evals = [
          self._ctx.apply(self._eval_clock_expr(c, con.resets))
          for c in con.clocks
      ]
      for i in range(len(evals)):
        for j in range(i + 1, len(evals)):
          if not self._ctx.are_exclusive(evals[i], evals[j]):
            raise ClockError(
                f'check_exclusive failed: cannot prove exclusivity of '
                f'{evals[i]} and {evals[j]}.'
            )
    for con in check_partitions:
      parent_sp = self._ctx.apply(
          self._eval_clock_expr(con.parent, con.resets)
      )
      branch_sps = [
          self._ctx.apply(self._eval_clock_expr(b, con.resets))
          for b in con.branches
      ]
      if not self._ctx.is_partition(parent_sp, branch_sps):
        b_str = ', '.join(str(b) for b in branch_sps)
        raise ClockError(
            f'check_partition failed: ({b_str}) is not a provable partition '
            f'of {parent_sp}.'
        )

  def run(self) -> ClockAnalysis:
    """Runs 3-phase dependent & polymorphic periodic clock inference."""
    order, scc_rank = self._topo_scc_order()
    external_streams = self._register_scopes(order)

    # Elaborate wire equations, buffer edges, annotations, and constraints.
    equations: list[tuple[DepSpine, DepSpine, Any]] = []
    deferred_eqs: list[tuple[DepSpine, DepSpine, Any]] = []
    deferred_when_sr: list[Node] = []
    buf_edges: list[_BufEdge] = []
    concrete_buffers: list[Node] = []
    scoped_defaults: list[Node] = []
    merge_nodes: list[Node] = []
    check_anns = []
    check_exclusives: list[ExclusiveConstraint] = []
    check_partitions: list[PartitionConstraint] = []
    annotated_out_ids = {
        self._graph.resolve_stream(ann.stream).id
        for ann in self._graph.clock_annotations
        if not ann.check_only
    }

    pending_ann_eqs: list[
        tuple[Stream, ClockExpr, tuple[Stream, ...], Node | None]
    ] = []
    for node in order:
      n_sp = self._node_spines[node.id]
      if node.is_auto():
        has_to = 'to' in node.kwargs
        req_delay = node.kwargs.get('delay')
        buf_edges.append(
            _BufEdge(
                node=node,
                in_stream=node.inputs[0],
                out_stream=node.output,
                req_delay=req_delay,
                max_size=node.kwargs.get('max_size'),
                ordering=node.kwargs.get('ordering', 'auto'),
            )
        )
        if has_to:
          pending_ann_eqs.append(
              (node.output, node.kwargs['to'], node.resets, node)
          )
        elif req_delay is not None:
          deferred_when_sr.append(node)
        continue

      if node.is_primitive('buffer'):
        concrete_buffers.append(node)
        self._buffer_pred_spine(node, 1)
        self._buffer_pred_spine(node, 2)
        continue

      if node.is_primitive('shift_reg'):
        stages = int(node.kwargs.get('stages', 1))
        in_s = node.inputs[0]
        rst_scope = node_reset_scope(self._graph, node)
        if stages == 0:
          if not self._graph.is_polymorphic_static(in_s):
            equations.append((n_sp, self._stream_spines[in_s.id], node))
          else:
            equations.append((n_sp, BASE_SPINE, node))
          equations.append((self._stream_spines[node.output.id], n_sp, node))
        elif _has_arm_scope(node):
          if not self._graph.is_polymorphic_static(in_s):
            equations.append((n_sp, self._stream_spines[in_s.id], node))
          else:
            scoped_defaults.append(node)
          shift_step = PeriodicStep(delay(stages), reset_scope=rst_scope)
          equations.append((
              self._stream_spines[node.output.id],
              make_spine((n_sp, shift_step)),
              node,
          ))
        elif len(node.inputs) >= 2:
          equations.append((n_sp, BASE_SPINE, node))
          for s in node.inputs[:2]:
            if not self._graph.is_polymorphic_static(s):
              equations.append((self._stream_spines[s.id], BASE_SPINE, node))
          deferred_when_sr.append(node)
        else:
          equations.append((n_sp, BASE_SPINE, node))
          deferred_when_sr.append(node)
        continue

      dyn_ins = [
          s
          for s in node.rate_inputs()
          if not self._graph.is_polymorphic_static(s)
      ]
      for s in dyn_ins:
        equations.append((n_sp, self._stream_spines[s.id], node))
      if not dyn_ins:
        has_dyn_resets = node.is_stateful and any(
            not self._graph.is_polymorphic_static(r) for r in node.resets
        )
        if (
            _has_arm_scope(node)
            or has_dyn_resets
            or (
                node.is_static_stream()
                and node.kwargs.get('clock_polymorphic')
            )
            or node.output.id in annotated_out_ids
        ):
          scoped_defaults.append(node)
        else:
          equations.append((n_sp, BASE_SPINE, node))
      if node.is_primitive('when', 'whennot'):
        deferred_when_sr.append(node)
      elif node.is_primitive('merge'):
        merge_nodes.append(node)

    for ann in self._graph.clock_annotations:
      if ann.check_only:
        check_anns.append(ann)
        continue
      s = self._graph.resolve_stream(ann.stream)
      if self._graph.is_polymorphic_static(s):
        continue
      pending_ann_eqs.append((s, ann.expr, ann.resets, self._graph.producer(s)))
    deferred_out_ids = {n.output.id for n in deferred_when_sr}
    for s, expr, resets, owner_node in pending_ann_eqs:
      target_sp = self._eval_clock_expr(expr, resets)
      refs_deferred = s.id in deferred_out_ids or any(
          self._graph.resolve_stream(rs).id in deferred_out_ids
          for rs in iter_clock_expr_streams(expr)
      )
      eq = (self._stream_spines[s.id], target_sp, owner_node)
      if refs_deferred or len(target_sp.var_refs()) >= 2:
        deferred_eqs.append(eq)
      else:
        equations.append(eq)
    for con in self._graph.clock_constraints:
      if isinstance(con, ClockEqConstraint):
        lhs_sp = self._eval_clock_expr(con.lhs, con.resets)
        rhs_sp = self._eval_clock_expr(con.rhs, con.resets)
        refs_deferred = any(
            self._graph.resolve_stream(s).id in deferred_out_ids
            for s in itertools.chain(
                iter_clock_expr_streams(con.lhs),
                iter_clock_expr_streams(con.rhs),
            )
        )
        if (
            refs_deferred
            or len(lhs_sp.var_refs()) >= 2
            or len(rhs_sp.var_refs()) >= 2
        ):
          deferred_eqs.append((lhs_sp, rhs_sp, None))
        else:
          equations.append((lhs_sp, rhs_sp, None))
      elif isinstance(con, ExclusiveConstraint):
        if con.assumed:
          evals = [self._eval_clock_expr(c, con.resets) for c in con.clocks]
          for i in range(len(evals)):
            for j in range(i + 1, len(evals)):
              self._ctx.add_exclusive(evals[i], evals[j])
        else:
          check_exclusives.append(con)
      elif isinstance(con, PartitionConstraint):
        check_partitions.append(con)

    # Phase 1: 4-priority unification + deferred selector/shift/merge solving.
    self._solve(equations)
    self._resolve_deferred_ops(
        order,
        deferred_when_sr,
        concrete_buffers,
        merge_nodes,
        deferred_eqs,
        scoped_defaults,
    )

    # Phase 2: `e_R` and `e_L` Bellman-Ford shift propagation on clusters.
    pinned_uids = {v.uid for v in self._user_vars.values()}
    for s in external_streams:
      app = self._ctx.apply(self._stream_spines[s.id])
      for v in app.var_refs():
        pinned_uids.add(v.uid)
    self._run_phase2_shifts(buf_edges, scc_rank, pinned_uids)

    # Ground free internal variables & size every `auto` edge.
    self._ground_free_vars(order, concrete_buffers, buf_edges)
    self._size_buffers(buf_edges)
    self._verify_assertions(check_anns, check_exclusives, check_partitions)

    # Materialize `Clock`s and populate `port_clocks` / `reset_clocks`.
    _materialize_external_streams(
        self._graph,
        self._stream_clocks,
        lambda s: _spine_to_clock(
            self._ctx.apply(self._stream_spines[s.id]), self._var_display
        ),
    )
    for node in order:
      self._node_clocks[node.id] = _spine_to_clock(
          self._ctx.apply(self._node_spines[node.id]), self._var_display
      )
      self._stream_clocks[node.output.id] = _spine_to_clock(
          self._ctx.apply(self._stream_spines[node.output.id]),
          self._var_display,
      )
    for node in order:
      self._finalize_node_ports_and_resets(node)

    return ClockAnalysis(
        self._graph,
        self._node_clocks,
        self._stream_clocks,
        port_clocks=self._port_clocks,
        reset_clocks=self._reset_clocks,
        arm_prefix_clocks=self._arm_prefix_clocks,
        arm_clocks=self._arm_clocks,
        buffer_plans=self._buffer_plans,
        unifiers=self._ctx.unifiers,
        clock_context=self._ctx,
    )

  def _finalize_node_ports_and_resets(self, node: Node) -> None:
    """Records port/reset/arm clocks and validates `current` & reset rules."""
    if node.arms:
      arms_sp, pfx_sps = self._trace_arms_spine(node.arms)
      self._arm_clocks[node.id] = _spine_to_clock(
          self._ctx.apply(arms_sp), self._var_display
      )
      self._arm_prefix_clocks[node.id] = tuple(
          _spine_to_clock(self._ctx.apply(p), self._var_display)
          for p in pfx_sps
      )
    node_clk = self._node_clocks[node.id]
    if node.is_auto():
      plan = self._buffer_plans[node.id]
      if plan.in_clock != node_clk:
        self._port_clocks[(node.id, 0)] = plan.in_clock
    elif (
        node.is_primitive('shift_reg')
        and int(node.kwargs.get('stages', 1)) >= 1
        and not _has_arm_scope(node)
    ):
      in_s = node.inputs[0]
      if not self._graph.is_polymorphic_static(in_s):
        in_clk = self._stream_clocks[in_s.id]
        if in_clk != node_clk:
          self._port_clocks[(node.id, 0)] = in_clk
    elif node.is_primitive('merge'):
      n_sp = self._ctx.apply(self._node_spines[node.id])
      lookup: MergeSelector = node.kwargs['lookup']
      for idx in range(len(node.inputs) - 1):
        arm_sp = self._apply_selector_on_spine(
            n_sp, node.inputs[0], lookup.arm_selector(idx)
        )
        arm_clk = _spine_to_clock(self._ctx.apply(arm_sp), self._var_display)
        if arm_clk != node_clk:
          self._port_clocks[(node.id, 1 + idx)] = arm_clk
    elif node.is_primitive('buffer') and len(node.inputs) >= 3:
      ip_sp = self._ctx.apply(self._buffer_pred_spine(node, 1))
      in_sp = self._apply_selector_on_spine(
          ip_sp, node.inputs[1], _TRUE_SELECTOR
      )
      in_clk = _spine_to_clock(in_sp, self._var_display)
      if in_clk != node_clk:
        self._port_clocks[(node.id, 0)] = in_clk
      _validate_concrete_buffer_preds(
          self._graph,
          node,
          node_clk,
          self._stream_clocks,
          self._port_clocks,
          self._label,
          lambda idx: _spine_to_clock(
              self._ctx.apply(self._buffer_pred_spine(node, idx)),
              self._var_display,
          ),
      )

    _validate_current_input(
        self._graph,
        node,
        node_clk,
        self._stream_clocks,
        self._port_clocks,
        self._label,
        ctx=self._ctx,
        node_spine=self._node_spines[node.id],
        stream_spines=self._stream_spines,
        var_display=self._var_display,
    )
    _validate_node_resets(
        self._graph,
        node,
        node_clk,
        self._stream_clocks,
        self._reset_clocks,
        self._label,
        lambda arms: _spine_to_clock(
            self._ctx.apply(self._trace_arms_spine(arms)[0]), self._var_display
        ),
        allow_poly_stateful=True,
        ctx=self._ctx,
        node_spine=self._node_spines[node.id],
        stream_spines=self._stream_spines,
    )


def needs_extended_solver(graph: Graph) -> bool:
  """True when `graph` uses `auto()` sites, annotations, or constraints."""
  return bool(
      graph.clock_annotations
      or graph.clock_constraints
      or any(n.is_auto() for n in graph.nodes)
  )


def check_clocks(graph: Graph) -> ClockAnalysis:
  """Infers and validates synchronous clocks across graph.

  Static `Stream`s without a producer (and not base-clock-pinned) receive
  polymorphic clocks (`?a`, `?b`, ...), regardless of whether they are
  1-periodic constants or multi-element periodic sequences. Each consumer port
  instantiates them at the port's own inferred clock (`input_clock` /
  `reset_clock`). When the graph uses explicit clock-adapting `auto(...)`
  nodes, clock annotations (`with_clock`/`check_clock`), or clock constraints
  (`clock_eq`/`assume_exclusive`/`check_exclusive`/`check_partition`), runs the
  extended dependent & polymorphic periodic solver (`ClockContext`, Tarjan SCC
  + Bellman-Ford shift propagation, `RIGHT_DRAIN`/`LEFT_DRAIN` unifiers,
  5-rule exclusivity/partition prover, and `BufferPlan` synthesis).

  Args:
    graph: Finalized Psyre `Graph` to analyze.

  Returns:
    A `ClockAnalysis` containing inferred node, stream, port, reset, activity,
    buffer plan, and unifier information.

  Raises:
    RuntimeError: If `graph` has not been finalized.
    ClockError: If any node, port, activity, reset, buffer, or constraint
      violates static clock rules.
  """
  graph.require_finalized()
  if needs_extended_solver(graph):
    return _ExtendedClockSolver(graph).run()
  return _ClockAnalyzer(graph).run()
