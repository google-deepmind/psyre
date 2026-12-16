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
"""Dependent and polymorphic periodic clock unification, proving, and sizing.

Implements the algebraic core underlying `psyre.clock`:

* Canonical associative spines (`DepSpine`) mixing polymorphic clock variables
  (`VarRef`), value-erased dependent symbols (`ClockSymStep`), concrete stream
  selectors (`ClockStep`), and reset-scoped periodic words (`PeriodicStep`).
* Four-priority unification (`P1` direct variable binding with occurs and
  scope-extrusion checks, `P2` periodic `left_unify`/`right_unify` and
  `RIGHT_DRAIN`/`LEFT_DRAIN` stream unifiers, `P3` shared parent clock LCP, and
  `P4` residual port aliases).
* Five-rule compositional mutual-exclusivity and partition proving
  (`ClockContext.are_exclusive`, `ClockContext.is_partition`).
* Closed-form dependent buffer sizing (`analyze_dep_edge` -> `BufferPlan`) and
  iterative Tarjan SCC condensation (`tarjan_scc`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
import dataclasses
import enum
import itertools
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_expr import (
    ClockExpr,
    ClockSym,
    ClockVar,
    as_clock_expr,
)
from psyre.common import (
    WhenSelector,
)
from psyre.periodic_clock import (
    ALWAYS_FALSE,
    ALWAYS_TRUE,
    PeriodicWord,
    delay,
    flatten,
    intersect,
    is_strict_moore,
    left_unify,
    min_causal_shift,
    right_unify,
    same_asymptotic_rate,
    union,
    universal_buffer_cap,
)

# pylint: enable=g-importing-member,g-multiple-import

_SYNTH_VAR_COUNTER = itertools.count(1)
_SYNTH_SYM_COUNTER = itertools.count(1)


class ClockSolverError(ValueError):  # pylint: disable=g-bad-exception-name
  """Raised when clock unification, proving, or buffer sizing fails."""

  def __init__(self, message: str, *, node: Any = None):
    super().__init__(message)
    self.node = node


@dataclasses.dataclass(frozen=True, slots=True)
class PeriodicStep:
  """Canonical periodic boolean sampling step scoped by dynamic resets.

  Attributes:
    word: Canonical run-length-encoded `PeriodicWord` (`u(v)*`).
    reset_scope: Ordered tuple of resolved enclosing dynamic reset stream IDs
      that rewind this periodic sequence (empty for unreset periodic clocks).
    selector: Optional originating `Stream` for unfused formatting and Stage-1
      lowering (excluded from equality/hashing).
    negated: Whether `selector` was sampled negatively (`whennot`) when unfused.
  """

  word: PeriodicWord
  reset_scope: tuple[int, ...] = ()
  selector: Any = dataclasses.field(default=None, compare=False, repr=False)
  negated: bool = dataclasses.field(default=False, compare=False, repr=False)

  def _to_clock_expr(self) -> ClockExpr:
    return as_clock_expr(self.word)

  def to_when_selector(self) -> WhenSelector:
    """Converts this periodic step into a boolean `WhenSelector`."""
    return WhenSelector(is_boolean=True, negated=self.negated)

  def __invert__(self) -> PeriodicStep:
    return PeriodicStep(
        ~self.word,
        reset_scope=self.reset_scope,
        selector=self.selector,
        negated=self.selector is not None and not self.negated,
    )

  def __str__(self) -> str:
    return self.word.format_expr()


@dataclasses.dataclass(frozen=True, slots=True)
class ClockSymStep:
  """Value-erased abstract dependent clock symbol step (`clock(sym)`)."""

  name: str
  uid: int
  negated: bool = False

  def __invert__(self) -> ClockSymStep:
    return ClockSymStep(self.name, self.uid, negated=not self.negated)

  def _to_clock_expr(self) -> ClockExpr:
    return ClockSym(self.name, negated=self.negated, _uid=self.uid)

  def __str__(self) -> str:
    return f'clock(~{self.name})' if self.negated else f'clock({self.name})'


@dataclasses.dataclass(frozen=True, slots=True)
class VarRef:
  """Unique solver-internal clock variable identity (`?name`)."""

  uid: int
  name: str = dataclasses.field(compare=False)
  scope_depth: int = dataclasses.field(default=0, compare=False)
  is_user: bool = dataclasses.field(default=False, compare=False)
  delay_offset: int = 0

  def with_delay_offset(self, delay_offset: int) -> VarRef:
    """Returns a copy of this `VarRef` carrying `delay_offset`."""
    if delay_offset == self.delay_offset:
      return self
    return VarRef(
        uid=self.uid,
        name=self.name,
        scope_depth=self.scope_depth,
        is_user=self.is_user,
        delay_offset=delay_offset,
    )

  def _to_clock_expr(self) -> ClockExpr:
    return ClockVar(self.name)

  def __str__(self) -> str:
    return f'?{self.name}'


@dataclasses.dataclass(frozen=True, slots=True)
class DepSpine:
  """Normalized associative clock spine `parts[0] >> ... >> parts[m]`."""

  parts: tuple[Any, ...] = ()
  is_never: bool = False

  @property
  def is_base(self) -> bool:
    """True when this spine represents the root base clock `base`."""
    return not self.is_never and not self.parts

  def var_refs(self) -> tuple[VarRef, ...]:
    """Returns all `VarRef` variables appearing in this spine."""
    return tuple(p for p in self.parts if isinstance(p, VarRef))

  def format_spine(self) -> str:
    """Formats this spine in Psyre `>>` clock syntax."""
    if self.is_never:
      return '(f)*'
    if not self.parts:
      return 'base'
    return ' >> '.join(str(p) for p in self.parts)

  def __str__(self) -> str:
    return self.format_spine()


BASE_SPINE = DepSpine(())
NEVER_SPINE = DepSpine((), is_never=True)


def make_spine(parts: Iterable[Any], *, is_never: bool = False) -> DepSpine:
  """Constructs a normalized `DepSpine` fusing adjacent periodic steps."""
  if is_never:
    return NEVER_SPINE
  norm: list[Any] = []
  for elem in parts:
    if isinstance(elem, DepSpine):
      if elem.is_never:
        return NEVER_SPINE
      subparts = elem.parts
    else:
      subparts = (elem,)
    for part in subparts:
      if isinstance(part, PeriodicStep):
        if part.word.is_all_true:
          continue
        if part.word.is_all_false:
          return NEVER_SPINE
        if (
            norm
            and isinstance(norm[-1], PeriodicStep)
            and norm[-1].reset_scope == part.reset_scope
        ):
          fused = flatten(norm[-1].word, part.word)
          if fused.is_all_false:
            return NEVER_SPINE
          if fused.is_all_true:
            norm.pop()
          else:
            norm[-1] = PeriodicStep(fused, reset_scope=part.reset_scope)
          continue
      elif (
          hasattr(part, 'is_boolean')
          and hasattr(part, 'values')
          and not part.is_boolean
          and not part.values
      ):
        if getattr(part, 'negated', False):
          continue
        return NEVER_SPINE
      norm.append(part)
  return DepSpine(tuple(norm)) if norm else BASE_SPINE


def word_ones_before(word: PeriodicWord, n: int) -> int:
  """Returns the number of `True` ticks in `word` over indices `[0, n)`."""
  if n <= 0 or word.is_all_false:
    return 0
  if word.is_all_true:
    return n
  ones = 0
  rem = n
  if rem <= word.prefix_len:
    for bit, count in word.prefix:
      take = min(rem, count)
      if bit:
        ones += take
      rem -= take
      if rem == 0:
        return ones
    return ones
  ones += word.prefix_ones
  rem -= word.prefix_len
  full, tail = divmod(rem, word.period_len)
  ones += full * word.period_ones
  if tail > 0:
    for bit, count in word.period:
      take = min(tail, count)
      if bit:
        ones += take
      tail -= take
      if tail == 0:
        break
  return ones


def periodic_subclock_quotient(
    parent: PeriodicWord, child: PeriodicWord
) -> PeriodicWord | None:
  """Returns RLE `q` with `flatten(parent, q) == child`, or `None`."""
  if child == parent:
    return ALWAYS_TRUE
  if child.is_all_false:
    return ALWAYS_FALSE
  if not intersect(child, ~parent).is_all_false:
    return None
  if child.is_infinitely_active:
    res = left_unify(parent, child)
    return res[0] if res is not None else None
  runs: list[tuple[bool, int]] = []
  pos = 0
  for bit, count in child.prefix:
    if bit:
      if runs and runs[-1][0]:
        runs[-1] = (True, runs[-1][1] + count)
      else:
        runs.append((True, count))
    else:
      n_ones = word_ones_before(parent, pos + count) - word_ones_before(
          parent, pos
      )
      if n_ones > 0:
        if runs and not runs[-1][0]:
          runs[-1] = (False, runs[-1][1] + n_ones)
        else:
          runs.append((False, n_ones))
    pos += count
  return PeriodicWord(runs, ((False, 1),))


def _first_true_index(word: PeriodicWord) -> int | None:
  """Returns the smallest index `t >= 0` with `word[t] == True`, or `None`."""
  if word.is_all_false:
    return None
  if word.prefix:
    if word.prefix[0][0]:
      return 0
    if len(word.prefix) >= 2:
      return word.prefix[0][1]
    base_off = word.prefix[0][1]
    return base_off if word.period[0][0] else base_off + word.period[0][1]
  return 0 if word.period[0][0] else word.period[0][1]


def lcp_len(a: Sequence[Any], b: Sequence[Any]) -> int:
  """Returns the length of the longest common prefix of `a` and `b`."""
  lim = min(len(a), len(b))
  k = 0
  while k < lim and a[k] == b[k]:
    k += 1
  return k


def leading_pure_shift(
    parts: Sequence[Any], *, allow_reset: bool = False
) -> int:
  """Returns leading `k > 0` when `parts[0]` is `PeriodicStep(delay(k))`."""
  if not parts or not isinstance(parts[0], PeriodicStep):
    return 0
  if not allow_reset and parts[0].reset_scope:
    return 0
  pls = parts[0].word.pure_left_shift
  return pls if (pls is not None and pls > 0) else 0


def _shift_steps_impl(
    parts: Sequence[Any], delta: int, *, clamp: bool, shift_vars: bool
) -> tuple[Any, ...] | None:
  """Shifts `delay_offset` by `delta` on concrete steps (optionally vars)."""
  if delta == 0:
    return tuple(parts)
  out: list[Any] = []
  for elem in parts:
    if _is_concrete_stream_step(elem):
      new_off = getattr(elem, 'delay_offset', 0) + delta
      if new_off < 0:
        if not clamp:
          return None
        new_off = 0
      out.append(
          dataclasses.replace(
              elem,
              delay_offset=new_off,
              shifted_selector=None,
          )
      )
    elif shift_vars and isinstance(elem, VarRef):
      new_off = elem.delay_offset + delta
      if new_off < 0:
        if not clamp:
          return None
        new_off = 0
      out.append(elem.with_delay_offset(new_off))
    else:
      out.append(elem)
  return tuple(out)


def try_shift_concrete_steps(
    parts: Sequence[Any], delta: int
) -> tuple[Any, ...] | None:
  """Adjusts `delay_offset` by `delta`, returning `None` if any goes `< 0`."""
  return _shift_steps_impl(parts, delta, clamp=False, shift_vars=False)


def shift_concrete_steps(parts: Sequence[Any], delta: int) -> tuple[Any, ...]:
  """Adjusts `delay_offset` by `delta` on concrete stream steps."""
  res = _shift_steps_impl(parts, delta, clamp=True, shift_vars=False)
  assert res is not None
  return res


def try_shift_spine_steps(
    parts: Sequence[Any], delta: int
) -> tuple[Any, ...] | None:
  """Adjusts `delay_offset` on concrete steps and `VarRef`s; `None` if `< 0`."""
  return _shift_steps_impl(parts, delta, clamp=False, shift_vars=True)


def shift_spine_steps(parts: Sequence[Any], delta: int) -> tuple[Any, ...]:
  """Adjusts `delay_offset` by `delta` on concrete steps and `VarRef`s."""
  res = _shift_steps_impl(parts, delta, clamp=True, shift_vars=True)
  assert res is not None
  return res


def unshift_base_steps(
    b_parts: tuple[Any, ...], ref_k: int, rst_scope: tuple[int, ...]
) -> tuple[tuple[Any, ...], int]:
  """Unshifts concrete `delay_offset`s under leading `f{ref_k}(t)*`."""
  if ref_k <= 0 or not b_parts:
    return b_parts, 0
  offs = [
      getattr(st, 'delay_offset', 0)
      for st in b_parts
      if _is_concrete_stream_step(st)
      or (isinstance(st, VarRef) and st.delay_offset > 0)
  ]
  if not offs:
    return b_parts, 0
  peel_k = min(ref_k, min(offs))
  if peel_k > 0:
    b_parts = shift_spine_steps(b_parts, -peel_k)
  rem_k = ref_k - peel_k
  if rem_k > 0:
    b_parts = (PeriodicStep(delay(rem_k), reset_scope=rst_scope), *b_parts)
  return b_parts, rem_k


def _bases_shift_match(
    k1: int, b1: tuple[Any, ...], k2: int, b2: tuple[Any, ...]
) -> tuple[Any, ...] | None:
  """Returns shared base steps if `b1`/`b2` match up to `|k2 - k1|` shift."""
  if b1 == b2:
    return b1
  if k2 >= k1 and (
      shift_spine_steps(b1, k2 - k1) == b2
      or shift_concrete_steps(b1, k2 - k1) == b2
  ):
    return b1
  if k1 > k2 and (
      shift_spine_steps(b2, k1 - k2) == b1
      or shift_concrete_steps(b2, k1 - k2) == b1
  ):
    return b2
  return None


def split_spine(
    spine: DepSpine,
) -> tuple[int, tuple[Any, ...], PeriodicWord, tuple[int, ...]]:
  """Splits `spine` into `(left_shift, base_parts, right_word, reset_scope)`.

  Args:
    spine: Normalized `DepSpine` to decompose.

  Returns:
    Tuple `(left_shift, base_parts, right_word, reset_scope)` separating any
    leading `fk(t)*` shift, shared dependent base spine, trailing periodic
    sampling word, and reset scope.
  """
  if spine.is_never:
    return (0, (), ALWAYS_FALSE, ())
  parts = spine.parts
  if not parts:
    return (0, (), ALWAYS_TRUE, ())
  left_shift = 0
  lead_rst: tuple[int, ...] = ()
  rest = parts
  first = parts[0]
  if isinstance(first, PeriodicStep):
    pls = first.word.pure_left_shift
    if pls is not None:
      if len(parts) == 1:
        return (pls, (), ALWAYS_TRUE, first.reset_scope)
      if (
          not isinstance(parts[-1], PeriodicStep)
          or parts[-1].reset_scope == first.reset_scope
      ):
        left_shift = pls
        lead_rst = first.reset_scope
        rest = parts[1:]
    elif len(parts) == 1:
      return (0, (), first.word, first.reset_scope)
  if rest and isinstance(rest[-1], PeriodicStep):
    return (left_shift, rest[:-1], rest[-1].word, rest[-1].reset_scope)
  return (left_shift, rest, ALWAYS_TRUE, lead_rst)


def _is_concrete_stream_step(elem: Any) -> bool:
  """True when `elem` is a `psyre.clock.ClockStep` (duck-typed)."""
  return (
      hasattr(elem, 'selector_id')
      and hasattr(elem, 'values')
      and hasattr(elem, 'negated')
      and hasattr(elem, 'is_boolean')
  )


def _try_unshift_rule1(
    parts: Sequence[Any], delta: int
) -> tuple[Any, ...] | None:
  """Unshifts concrete steps and `VarRef`s (falling back to concrete-only)."""
  res = try_shift_spine_steps(parts, delta)
  return res if res is not None else try_shift_concrete_steps(parts, delta)


def _leading_left_shift(spine: DepSpine) -> tuple[int, DepSpine]:
  """Peels a leading unreset `fk(t)*` shift when followed by more steps."""
  if spine.is_never or len(spine.parts) < 2:
    return 0, spine
  lead_k = leading_pure_shift(spine.parts)
  if lead_k > 0:
    return lead_k, DepSpine(spine.parts[1:])
  return 0, spine


def strip_prefix_modulo_periodic(
    spine: DepSpine, prefix: DepSpine
) -> tuple[Any, ...] | None:
  """Returns trailing parts of `spine` after `prefix` modulo periodic fusion."""
  if prefix.is_base:
    return () if spine.is_never else spine.parts
  if prefix.is_never or spine.is_never:
    return None
  n_pfx = len(prefix.parts)
  if len(spine.parts) < n_pfx:
    return None
  if spine.parts[:n_pfx] == prefix.parts:
    return spine.parts[n_pfx:]
  if (
      spine.parts[: n_pfx - 1] == prefix.parts[:-1]
      and isinstance(prefix.parts[-1], PeriodicStep)
      and isinstance(spine.parts[n_pfx - 1], PeriodicStep)
      and prefix.parts[-1].reset_scope == spine.parts[n_pfx - 1].reset_scope
  ):
    q = periodic_subclock_quotient(
        prefix.parts[-1].word, spine.parts[n_pfx - 1].word
    )
    if q is None:
      return None
    rem = spine.parts[n_pfx:]
    if q.is_all_true:
      return rem
    return (PeriodicStep(q, reset_scope=prefix.parts[-1].reset_scope), *rem)
  return None


def _steps_are_disjoint(e1: Any, e2: Any) -> bool:
  """Returns True when single steps `e1` and `e2` on one parent disagree."""
  if isinstance(e1, ClockSymStep) and isinstance(e2, ClockSymStep):
    return e1.uid == e2.uid and e1.negated != e2.negated
  if (
      isinstance(e1, PeriodicStep)
      and isinstance(e2, PeriodicStep)
      and e1.reset_scope == e2.reset_scope
  ):
    return intersect(e1.word, e2.word).is_all_false
  if _is_concrete_stream_step(e1) and _is_concrete_stream_step(e2):
    if e1.selector_id != e2.selector_id:
      return False
    if getattr(e1, 'delay_offset', 0) != getattr(e2, 'delay_offset', 0):
      return False
    if not e1.negated and not e2.negated:
      return e1.values.isdisjoint(e2.values)
    if not e1.negated and e2.negated:
      return e1.values <= e2.values
    if e1.negated and not e2.negated:
      return e2.values <= e1.values
  return False


def _is_subclock_spine(sub: DepSpine, sup: DepSpine) -> bool:
  """Returns True when `sub` is syntactically a subclock of `sup`."""
  if sub.is_never:
    return True
  return strip_prefix_modulo_periodic(sub, sup) is not None


def _steps_cover_parent(tails: Sequence[tuple[Any, ...]]) -> bool:
  """Returns True when `tails` exhaustively partition their common parent."""
  if not tails:
    return False
  if any(not t for t in tails):
    return True
  firsts = [t[0] for t in tails]

  # Case 1: Periodic split on identical reset scope.
  if all(isinstance(f, PeriodicStep) for f in firsts):
    rst = firsts[0].reset_scope
    if all(f.reset_scope == rst for f in firsts):
      groups: dict[PeriodicWord, list[tuple[Any, ...]]] = {}
      for t in tails:
        groups.setdefault(t[0].word, []).append(t[1:])
      covered = ALWAYS_FALSE
      for word, sub_tails in groups.items():
        if not _steps_cover_parent(sub_tails):
          return False
        covered = union(covered, word)
      return covered.is_all_true

  # Case 2: Abstract ClockSym split (`clock(s)` and `clock(~s)`).
  if all(isinstance(f, ClockSymStep) for f in firsts):
    uid = firsts[0].uid
    if all(f.uid == uid for f in firsts):
      pos = [t[1:] for t in tails if not t[0].negated]
      neg = [t[1:] for t in tails if t[0].negated]
      return (
          bool(pos)
          and bool(neg)
          and _steps_cover_parent(pos)
          and _steps_cover_parent(neg)
      )

  # Case 3: Concrete stream selector split (boolean, enum, or tagged default).
  if all(_is_concrete_stream_step(f) for f in firsts):
    sel_id = firsts[0].selector_id
    d_off = getattr(firsts[0], 'delay_offset', 0)
    if all(
        f.selector_id == sel_id and getattr(f, 'delay_offset', 0) == d_off
        for f in firsts
    ):
      if all(f.is_boolean and not f.negated for f in firsts):
        pos = [t[1:] for t in tails if (True, True) in t[0].values]
        neg = [t[1:] for t in tails if (True, False) in t[0].values]
        return (
            bool(pos)
            and bool(neg)
            and _steps_cover_parent(pos)
            and _steps_cover_parent(neg)
        )
      # Tagged partition: positive tag groups plus negated complement or enum.
      pos_groups: dict[frozenset[Any], list[tuple[Any, ...]]] = {}
      neg_groups: dict[frozenset[Any], list[tuple[Any, ...]]] = {}
      for t in tails:
        step = t[0]
        if step.negated:
          neg_groups.setdefault(step.values, []).append(t[1:])
        else:
          pos_groups.setdefault(step.values, []).append(t[1:])
      covered_pos: set[Any] = set()
      for vals, sub_tails in pos_groups.items():
        if not _steps_cover_parent(sub_tails):
          return False
        covered_pos.update(vals)
      if not neg_groups:
        # Exhaustive finite `enum.Enum` partition without a default arm.
        if covered_pos and all(
            not is_b and isinstance(val, enum.Enum) for is_b, val in covered_pos
        ):
          enum_types = {type(val) for _, val in covered_pos}
          if len(enum_types) == 1:
            enum_cls = next(iter(enum_types))
            return {val for _, val in covered_pos} == set(enum_cls)
        return False
      for excl_vals, sub_tails in neg_groups.items():
        if excl_vals <= covered_pos and _steps_cover_parent(sub_tails):
          return True
  return False


@dataclasses.dataclass(frozen=True, slots=True)
class StreamUnifier:
  """Synthesized priority-draining stream unifier (`RIGHT_DRAIN`/`LEFT_DRAIN`).

  Bridges a dependent subclock `U` and an infinitely-active periodic clock `V`
  across distinct free parent clock variables (`?lhs >> U == ?rhs >> V`),
  introducing fresh base `?b` and supersampling symbols `lhs_sup`, `rhs_sup`:

  * `RIGHT_DRAIN` (`U` on LHS, periodic `V` on RHS):
    `lhs_sup = v_cur`, `rhs_sup = (v_cur & u) | ~v_cur`, guaranteeing
    `exclusive(?b >> lhs_sup, ?b >> rhs_sup >> ~V)`.
  * `LEFT_DRAIN` (periodic `V` on LHS, `U` on RHS):
    symmetric mirror with `exclusive(?b >> rhs_sup, ?b >> lhs_sup >> ~V)`.
  """

  kind: str
  base_var: VarRef
  lhs_var: VarRef
  rhs_var: VarRef
  lhs_sup: ClockSymStep
  rhs_sup: ClockSymStep
  dep_steps: tuple[Any, ...]
  periodic_word: PeriodicWord
  parent_prefix: tuple[Any, ...] = ()
  node: Any = dataclasses.field(default=None, compare=False, repr=False)


@dataclasses.dataclass(frozen=True, slots=True)
class BufferPlan:
  """Static synthesis plan inferred for an explicit clock-adapting `buffer`.

  Attributes:
    kind: `'wire'` (zero registers), `'shift_reg'` (pure base-clock pipeline
      delay with zero control wires), or `'fifo'` (bounded adaptive ring buffer
      with `moore` or `mealy` ordering).
    size: Minimum register capacity (`0` for `wire`, `stages` for `shift_reg`,
      `UniversalBufferCap` `L` for `fifo`).
    stages: Shift-register stage count (`> 0` for `shift_reg`, else `0`).
    ordering: `'moore'` (strictly causal, cycle-breaking) or `'mealy'`
      (requires empty bypass when write and read coincide).
    in_clock: Inferred producer `Clock` (or `DepSpine` before materialization).
    out_clock: Inferred consumer `Clock` (or `DepSpine` before materialization).
    in_word: Producer periodic sampling suffix `w1` on shared base `base_clock`.
    out_word: Consumer periodic sampling suffix `w2` on `base_clock`.
    in_left_shift: Producer left base-cycle shift `k1`.
    out_left_shift: Consumer left base-cycle shift `k2`.
    base_clock: Shared dependent parent `Clock` or `DepSpine` beneath `w1`/`w2`.
    reset_scope: Shared dynamic reset stream IDs scoping `w1`/`w2`.
  """

  kind: str
  size: int
  stages: int
  ordering: str
  in_clock: Any
  out_clock: Any
  in_word: PeriodicWord = ALWAYS_TRUE
  out_word: PeriodicWord = ALWAYS_TRUE
  in_left_shift: int = 0
  out_left_shift: int = 0
  base_clock: Any = None
  reset_scope: tuple[int, ...] = ()

  @property
  def is_cycle_breaking(self) -> bool:
    """True when this buffer breaks synchronous feedback cycles."""
    return self.ordering == 'moore' or (
        self.kind == 'shift_reg' and self.stages >= 1
    )

  def format_detail(self) -> str:
    """Returns concise plan summary for subgraph dumps and tooltips."""
    if self.kind == 'wire':
      return 'plan=wire'
    if self.kind == 'shift_reg':
      return f'plan=shift_reg(stages={self.stages})'
    return f'plan=fifo(size={self.size}, {self.ordering})'


def analyze_dep_edge(
    in_spine: DepSpine,
    out_spine: DepSpine,
    *,
    max_size: int | None = None,
    ordering: str = 'auto',
    node: Any = None,
    node_reset_scope: tuple[int, ...] = (),
    static_word_fn: Callable[[Any], tuple[PeriodicWord, tuple[int, ...]] | None]
    | None = None,
) -> BufferPlan:
  """Computes the exact `BufferPlan` adapting `in_spine` to `out_spine`.

  Implements the universal dependent buffer sizing theorem:
  * Identical spines -> `wire` (`size=0`).
  * Shared base spine `B` with identical periodic suffixes `w1 == w2` and
    `k2 > k1` -> `(k2 - k1)`-stage `shift_reg` (falling back to `fifo` only
    when `max_size` is tighter than `k2 - k1` on sparse `w1`).
  * Shared base spine `B` with equal asymptotic rates `rate(w1) == rate(w2)` ->
    `fifo` of exact depth `universal_buffer_cap(k1, w1, k2, w2)` with
    `ordering='moore'` when `is_strict_moore(k1, w1, k2, w2)` holds, else
    `ordering='mealy'`.

  Args:
    in_spine: Normalized producer `DepSpine`.
    out_spine: Normalized consumer `DepSpine`.
    max_size: Optional upper bound on register capacity (`None` = unbounded).
    ordering: `'auto'`, `'moore'`, or `'mealy'`.
    node: Optional `Node` attached to raised `ClockSolverError`s.
    node_reset_scope: Dynamic reset stream IDs enclosing the `buffer` node.
    static_word_fn: Optional callback extracting `(PeriodicWord, reset_scope)`
      from a named static boolean `ClockStep` when spines differ only in named
      static periodic tails.

  Returns:
    Exact `BufferPlan` for the buffer edge.

  Raises:
    ClockSolverError: If spines have uncorrelated dependent bases, mismatched
      rates, reset scopes, non-causal arrival, impossible `ordering='moore'`,
      or `size > max_size`.
  """
  if in_spine.is_never or out_spine.is_never:
    raise ClockSolverError(
        f'Cannot buffer between {in_spine} and {out_spine} (empty clock).',
        node=node,
    )

  if in_spine == out_spine:
    if ordering == 'moore':
      raise ClockSolverError(
          f'Cannot enforce ordering="moore" on identical clocks {in_spine} '
          '(zero-delay wire has no register latency).',
          node=node,
      )
    k, b_parts, w, rst = split_spine(in_spine)
    return BufferPlan(
        kind='wire',
        size=0,
        stages=0,
        ordering='mealy',
        in_clock=in_spine,
        out_clock=out_spine,
        in_word=w,
        out_word=w,
        in_left_shift=k,
        out_left_shift=k,
        base_clock=DepSpine(b_parts),
        reset_scope=rst,
    )

  k1, b1, w1, rst1 = split_spine(in_spine)
  k2, b2, w2, rst2 = split_spine(out_spine)

  def _align_concrete_shifts(
      lk1: int,
      lb1: tuple[Any, ...],
      lrst1: tuple[int, ...],
      lk2: int,
      lb2: tuple[Any, ...],
      lrst2: tuple[int, ...],
  ) -> tuple[int, tuple[Any, ...], int, tuple[Any, ...]]:
    """Aligns concrete `delay_offset` shifts and leading periodic prefixes."""
    matched = _bases_shift_match(lk1, lb1, lk2, lb2)
    if matched is not None:
      return lk1, matched, lk2, matched
    if (
        not lrst1
        and not lrst2
        and len(lb1) == len(lb2) >= 2
        and isinstance(lb1[0], PeriodicStep)
        and isinstance(lb2[0], PeriodicStep)
        and not lb1[0].reset_scope
        and not lb2[0].reset_scope
    ):
      t1 = _first_true_index(lb1[0].word)
      t2 = _first_true_index(lb2[0].word)
      if t1 is not None and t2 is not None:
        d = t2 - t1
        if (
            d >= 0
            and lb1[0].word.prepend_false(d) == lb2[0].word
            and shift_concrete_steps(lb1[1:], d) == lb2[1:]
        ):
          return lk1, lb1, lk2 + d, lb1
        if (
            d < 0
            and lb2[0].word.prepend_false(-d) == lb1[0].word
            and shift_concrete_steps(lb2[1:], -d) == lb1[1:]
        ):
          return lk1 - d, lb2, lk2, lb2
    return lk1, lb1, lk2, lb2

  # First align concrete selector `delay_offset` across pure left shifts
  # before attempting to peel named static boolean tails.
  k1, b1, k2, b2 = _align_concrete_shifts(k1, b1, rst1, k2, b2, rst2)

  # Optional fallback: if trailing named static boolean `ClockStep`s differ,
  # extract their underlying `PeriodicWord`s so `buffer(when(named_p, x), ...)`
  # still sizes cleanly without over-peeling a shared named-static prefix.
  if b1 != b2 and static_word_fn is not None:
    if k2 >= k1:
      cmp1, cmp2 = shift_concrete_steps(b1, k2 - k1), b2
    else:
      cmp1, cmp2 = b1, shift_concrete_steps(b2, k1 - k2)
    shared_lcp = lcp_len(cmp1, cmp2)

    def _peel_static_tail(
        k: int,
        b_parts: tuple[Any, ...],
        w: PeriodicWord,
        rst: tuple[int, ...],
        min_len: int,
    ) -> tuple[tuple[Any, ...], PeriodicWord, tuple[int, ...]]:
      cur_b = list(b_parts)
      cur_w = w
      cur_rst = rst
      while len(cur_b) > min_len:
        info = static_word_fn(cur_b[-1])
        if info is None:
          break
        sw, s_rst = info
        if (k > 0 or cur_w != ALWAYS_TRUE) and s_rst != cur_rst:
          break
        cur_w = sw if cur_w == ALWAYS_TRUE else flatten(sw, cur_w)
        cur_rst = s_rst
        cur_b.pop()
      return tuple(cur_b), cur_w, cur_rst

    nb1, nw1, nrst1 = _peel_static_tail(k1, b1, w1, rst1, shared_lcp)
    nb2, nw2, nrst2 = _peel_static_tail(k2, b2, w2, rst2, shared_lcp)
    ak1, ab1, ak2, ab2 = _align_concrete_shifts(
        k1, nb1, nrst1, k2, nb2, nrst2
    )
    if ab1 == ab2:
      k1, b1, w1, rst1 = ak1, ab1, nw1, nrst1
      k2, b2, w2, rst2 = ak2, ab2, nw2, nrst2

  if b1 != b2:
    raise ClockSolverError(
        f'Cannot statically buffer uncorrelated dependent clocks '
        f'{in_spine} -> {out_spine}.',
        node=node,
    )
  has_per1 = k1 > 0 or w1 != ALWAYS_TRUE
  has_per2 = k2 > 0 or w2 != ALWAYS_TRUE
  if rst1 != rst2 and has_per1 and has_per2:
    raise ClockSolverError(
        f'Cannot buffer periodic clocks with different reset scopes: '
        f'{in_spine} -> {out_spine}.',
        node=node,
    )
  if not same_asymptotic_rate(w1, w2):
    raise ClockSolverError(
        f'Incompatible asymptotic rates on buffer edge {in_spine} -> '
        f'{out_spine} ({w1.period_ones}/{w1.period_len} vs '
        f'{w2.period_ones}/{w2.period_len}).',
        node=node,
    )

  # Unshift shared base steps back to their unshifted origin `B` so
  # `in_clock == f{k1} >> B >> w1` and `out_clock == f{k2} >> B >> w2`
  # without double-shifting during execution or `lower_buffers()`.
  ref_k = min(k1, k2)
  rst_scope = rst1 if has_per1 else rst2
  b1, rem_k = unshift_base_steps(b1, ref_k, rst_scope)
  if rem_k > 0:
    k1 -= rem_k
    k2 -= rem_k
  base_spine = DepSpine(b1)

  def _make_plan(
      kind: str, size: int, stages: int, eff_ordering: str
  ) -> BufferPlan:
    return BufferPlan(
        kind=kind,
        size=size,
        stages=stages,
        ordering=eff_ordering,
        in_clock=in_spine,
        out_clock=out_spine,
        in_word=w1,
        out_word=w2,
        in_left_shift=k1,
        out_left_shift=k2,
        base_clock=base_spine,
        reset_scope=rst_scope,
    )

  def _check_node_reset() -> None:
    if node_reset_scope != rst_scope:
      raise ClockSolverError(
          f'Buffer reset scope {node_reset_scope} does not match periodic '
          f'clock reset scope {rst_scope} on edge {in_spine} -> {out_spine}.',
          node=node,
      )

  # Pure base-clock left shift (`w1 == w2`, `k2 > k1`, or reset-scoped
  # `base -> fk(t)*`) -> zero-control `shift_reg(stages=...)` unless
  # `max_size` demands a smaller FIFO.
  sr_stages = 0
  if w1 == w2 and k2 > k1:
    sr_stages = k2 - k1
  elif (
      w1.is_all_true
      and k1 == 0
      and k2 == 0
      and w2.pure_left_shift is not None
      and w2.pure_left_shift > 0
  ):
    sr_stages = w2.pure_left_shift
  if sr_stages > 0 and (max_size is None or sr_stages <= max_size):
    _check_node_reset()
    return _make_plan('shift_reg', sr_stages, sr_stages, 'moore')

  # On concrete `base` (`b1 == ()`) with matching reset scopes, fold left
  # shifts directly into `w1`/`w2` before causality & sizing so shifted
  # concrete named-static clocks (e.g. `(ft)*` vs `f(t)* >> (tf)*`) do not
  # incur a spurious sparse-regime penalty.
  if (
      not b1
      and (k1 > 0 or k2 > 0)
      and (rst1 == rst2 or not has_per1 or not has_per2)
  ):
    eff_w1 = w1.prepend_false(k1)
    eff_w2 = w2.prepend_false(k2)
    if eff_w1 == eff_w2:
      if ordering == 'moore':
        raise ClockSolverError(
            f'Cannot enforce ordering="moore" on identical clocks {in_spine} '
            f'and {out_spine} (zero-delay wire has no register latency).',
            node=node,
        )
      w1, w2, k1, k2 = eff_w1, eff_w2, 0, 0
      return _make_plan('wire', 0, 0, 'mealy')
    w1, w2, k1, k2 = eff_w1, eff_w2, 0, 0

  # Universal causality check (sparse and dense base-clock regimes).
  sparse_shift = min_causal_shift(w1, w2)
  common_k = min(k1, k2)
  dense_shift = min_causal_shift(
      w1.prepend_false(k1 - common_k),
      w2.prepend_false(k2 - common_k),
  )
  if sparse_shift > 0 or dense_shift > 0:
    raise ClockSolverError(
        f'Non-causal buffer edge {in_spine} -> {out_spine} '
        f'(consumer leads producer by sparse={sparse_shift}, '
        f'dense={dense_shift} cycle(s)).',
        node=node,
    )

  cap = universal_buffer_cap(k1, w1, k2, w2)
  strict_moore = is_strict_moore(k1, w1, k2, w2)
  if ordering == 'moore' and not strict_moore:
    raise ClockSolverError(
        f'Buffer edge {in_spine} -> {out_spine} is not strictly Moore '
        '(producer and consumer can coincide on the same tick).',
        node=node,
    )
  if max_size is not None and cap > max_size:
    raise ClockSolverError(
        f'Buffer edge {in_spine} -> {out_spine} requires capacity {cap}, '
        f'exceeding max_size={max_size}.',
        node=node,
    )
  eff_ordering = (
      'moore'
      if (ordering == 'moore' or (ordering == 'auto' and strict_moore))
      else 'mealy'
  )
  if cap == 0 and eff_ordering == 'mealy':
    return _make_plan('wire', 0, 0, 'mealy')
  _check_node_reset()
  return _make_plan('fifo', cap, 0, eff_ordering)


def _can_left_cancel(elem: Any) -> bool:
  """True when `elem` is left-cancellative under `>>`."""
  if isinstance(elem, PeriodicStep):
    return elem.word.is_infinitely_active
  return True


def _strip_matching_ends_with_prefix(
    lhs: DepSpine, rhs: DepSpine
) -> tuple[tuple[Any, ...], DepSpine, DepSpine]:
  """Cancels cancellative matching prefixes and injective dependent suffixes."""
  if lhs.is_never or rhs.is_never:
    return (), lhs, rhs
  lp = lhs.parts
  rp = rhs.parts
  i = 0
  lim = min(len(lp), len(rp))
  while i < lim and lp[i] == rp[i] and _can_left_cancel(lp[i]):
    i += 1
  stripped_prefix = lp[:i]
  rem_l = lp[i:]
  rem_r = rp[i:]
  # Never right-cancel `PeriodicStep` or `VarRef` (`>>` is not
  # right-cancellative on periodic words, and a `VarRef` may bind to one).
  j = 0
  lim = min(len(rem_l), len(rem_r))
  while (
      j < lim
      and rem_l[len(rem_l) - 1 - j] == rem_r[len(rem_r) - 1 - j]
      and not isinstance(rem_l[len(rem_l) - 1 - j], (PeriodicStep, VarRef))
  ):
    j += 1
  if j > 0:
    rem_l = rem_l[:-j]
    rem_r = rem_r[:-j]
  return stripped_prefix, DepSpine(rem_l), DepSpine(rem_r)


def _single_var_split(
    spine: DepSpine,
) -> tuple[tuple[Any, ...], VarRef, tuple[Any, ...]] | None:
  """Splits a spine containing exactly one `VarRef` into `(pre, var, post)`."""
  if spine.is_never:
    return None
  idx = -1
  for i, elem in enumerate(spine.parts):
    if isinstance(elem, VarRef):
      if idx != -1:
        return None
      idx = i
  if idx == -1:
    return None
  return (spine.parts[:idx], spine.parts[idx], spine.parts[idx + 1 :])


def _as_periodic_with_reset(
    parts: tuple[Any, ...],
) -> tuple[PeriodicWord, tuple[int, ...]] | None:
  """Returns `(word, reset_scope)` if `parts` is empty or one `PeriodicStep`."""
  if not parts:
    return ALWAYS_TRUE, ()
  if len(parts) == 1 and isinstance(parts[0], PeriodicStep):
    return parts[0].word, parts[0].reset_scope
  return None


def _as_pure_delay(
    parts: tuple[Any, ...],
) -> tuple[int, tuple[int, ...]] | None:
  """Returns `(k, reset_scope)` if `parts` is empty or `PeriodicStep(fk(t)*)`."""
  info = _as_periodic_with_reset(parts)
  if info is None:
    return None
  w, rst = info
  k = w.pure_left_shift
  return None if k is None else (k, rst if k > 0 else ())


def _shared_periodic_reset(
    w1: PeriodicWord,
    rst1: tuple[int, ...],
    w2: PeriodicWord,
    rst2: tuple[int, ...],
) -> tuple[int, ...] | None:
  """Returns shared `reset_scope` for two periodic modifiers, or `None`."""
  if w1.is_all_true:
    return rst2
  if w2.is_all_true:
    return rst1
  return rst1 if rst1 == rst2 else None


def _is_dependent_suffix(parts: tuple[Any, ...]) -> bool:
  """True when `parts` is a non-empty variable-free dependent step chain."""
  return (
      bool(parts)
      and not any(isinstance(p, VarRef) for p in parts)
      and any(
          isinstance(p, ClockSymStep) or _is_concrete_stream_step(p)
          for p in parts
      )
  )


def _prefix_rewrites(
    spine: DepSpine, eqs: Sequence[tuple[DepSpine, DepSpine]]
) -> Iterator[DepSpine]:
  """Yields single-step prefix rewrites of `spine` via `eqs` modulo fusion."""
  for lhs, rhs in eqs:
    for src, dst in ((lhs, rhs), (rhs, lhs)):
      rem = strip_prefix_modulo_periodic(spine, src)
      if rem is not None:
        yield make_spine(dst.parts + rem)


def _subspine_rewrites(
    spine: DepSpine, eqs: Sequence[tuple[DepSpine, DepSpine]]
) -> Iterator[DepSpine]:
  """Yields single-step sub-spine rewrites of `spine` via `eqs`."""
  if spine.is_never:
    return
  n = len(spine.parts)
  for pos in range(n):
    tail_spine = DepSpine(spine.parts[pos:])
    for rew_tail in _prefix_rewrites(tail_spine, eqs):
      yield make_spine(spine.parts[:pos] + rew_tail.parts)


@dataclasses.dataclass(slots=True)
class _ApplyFrame:
  """Iterative stack frame for `ClockContext.apply`."""

  sp: DepSpine
  idx: int
  out: list[Any] | None
  changed: bool
  chain_entries: list[tuple[int, int]]
  total_shift: int
  parent_shift: int
  hit_cycle: bool


class ClockContext:
  """Mutable unification, equational-law, and exclusivity proving context."""

  __slots__ = (
      'bindings',
      'var_scopes',
      'sym_scopes',
      'stream_scopes',
      'exclusive_facts',
      'unifier_eqs',
      'unifiers',
      'pure_delay_vars',
  )

  def __init__(self) -> None:
    self.bindings: dict[int, DepSpine] = {}
    self.var_scopes: dict[int, int] = {}
    self.sym_scopes: dict[int, int] = {}
    self.stream_scopes: dict[int, int] = {}
    self.exclusive_facts: list[tuple[DepSpine, DepSpine]] = []
    self.unifier_eqs: list[tuple[DepSpine, DepSpine]] = []
    self.unifiers: list[StreamUnifier] = []
    self.pure_delay_vars: dict[int, set[tuple[int, ...]]] = {}

  def clone(self) -> ClockContext:
    """Returns a shallow structural copy for speculative `check_clock` tests."""
    dup = ClockContext()
    dup.bindings = dict(self.bindings)
    dup.var_scopes = dict(self.var_scopes)
    dup.sym_scopes = dict(self.sym_scopes)
    dup.stream_scopes = dict(self.stream_scopes)
    dup.exclusive_facts = list(self.exclusive_facts)
    dup.unifier_eqs = list(self.unifier_eqs)
    dup.unifiers = list(self.unifiers)
    dup.pure_delay_vars = {k: set(v) for k, v in self.pure_delay_vars.items()}
    return dup

  def fresh_var(
      self, name: str = '', *, scope_depth: int = 0, is_user: bool = False
  ) -> VarRef:
    """Allocates a fresh solver-internal `VarRef` with unique negative UID."""
    uid = -next(_SYNTH_VAR_COUNTER)
    label = name or f'b{-uid}'
    ref = VarRef(uid=uid, name=label, scope_depth=scope_depth, is_user=is_user)
    self.register_var(ref)
    return ref

  def fresh_sym(self, name: str, *, scope_depth: int = 0) -> ClockSymStep:
    """Allocates a fresh value-erased `ClockSymStep` with a unique UID."""
    uid = -next(_SYNTH_SYM_COUNTER)
    step = ClockSymStep(name=name, uid=uid, negated=False)
    self.sym_scopes[uid] = scope_depth
    return step

  def register_var(self, ref: VarRef) -> None:
    """Records `ref`'s lexical scope depth (tightening to minimum seen)."""
    prev = self.var_scopes.get(ref.uid)
    if prev is None or ref.scope_depth < prev:
      self.var_scopes[ref.uid] = ref.scope_depth

  def register_sym(self, sym: ClockSymStep, scope_depth: int) -> None:
    """Records `sym`'s lexical scope depth (tightening to minimum seen)."""
    prev = self.sym_scopes.get(sym.uid)
    if prev is None or scope_depth < prev:
      self.sym_scopes[sym.uid] = scope_depth

  def register_stream_scope(self, stream_id: int, scope_depth: int) -> None:
    """Records a concrete stream selector's lexical scope depth."""
    prev = self.stream_scopes.get(stream_id)
    if prev is None or scope_depth < prev:
      self.stream_scopes[stream_id] = scope_depth

  def add_exclusive(self, c1: DepSpine, c2: DepSpine) -> None:
    """Registers a mutual-exclusivity hypothesis `exclusive(c1, c2)`."""
    self.exclusive_facts.append((c1, c2))

  def apply(self, spine: DepSpine) -> DepSpine:
    """Iteratively substitutes all bound `VarRef`s with path compression."""
    if spine.is_never or not spine.parts:
      return spine
    active: set[int] = set()
    frames: list[_ApplyFrame] = []

    def _compress_chain(
        chain_entries: list[tuple[int, int]],
        total_shift: int,
        res: DepSpine,
    ) -> None:
      for cuid, off in chain_entries:
        if res.is_never or not res.parts:
          self.bindings[cuid] = res
        else:
          delta = total_shift - off
          self.bindings[cuid] = (
              make_spine(shift_spine_steps(res.parts, delta))
              if delta > 0
              else res
          )

    def _start_frame(
        sp: DepSpine, compress_uid: int | None, parent_shift: int
    ) -> tuple[DepSpine | None, bool]:
      if sp.is_never or not sp.parts:
        if compress_uid is not None:
          self.bindings[compress_uid] = sp
        return sp, False
      chain_entries: list[tuple[int, int]] = []
      if compress_uid is not None:
        chain_entries.append((compress_uid, 0))
      acc_shift = 0
      if len(sp.parts) == 1 and isinstance(sp.parts[0], VarRef):
        cur_var: VarRef = sp.parts[0]
        acc_shift = cur_var.delay_offset
        seen_chain = set(active)
        if compress_uid is not None:
          seen_chain.add(compress_uid)
        while True:
          if cur_var.uid in seen_chain:
            return (
                DepSpine(
                    (cur_var.with_delay_offset(acc_shift + parent_shift),)
                ),
                True,
            )
          nxt = self.bindings.get(cur_var.uid)
          if nxt is None:
            base_v = cur_var.with_delay_offset(0)
            _compress_chain(chain_entries, acc_shift, DepSpine((base_v,)))
            return (
                DepSpine((base_v.with_delay_offset(acc_shift + parent_shift),)),
                False,
            )
          if nxt.is_never or not nxt.parts:
            _compress_chain(chain_entries, acc_shift, nxt)
            self.bindings[cur_var.uid] = nxt
            return nxt, False
          seen_chain.add(cur_var.uid)
          chain_entries.append((cur_var.uid, acc_shift))
          if len(nxt.parts) == 1 and isinstance(nxt.parts[0], VarRef):
            cur_var = nxt.parts[0]
            acc_shift += cur_var.delay_offset
            continue
          sp = nxt
          break
      for cuid, _ in chain_entries:
        active.add(cuid)
      frames.append(
          _ApplyFrame(
              sp=sp,
              idx=0,
              out=[],
              changed=False,
              chain_entries=chain_entries,
              total_shift=acc_shift,
              parent_shift=parent_shift,
              hit_cycle=False,
          )
      )
      return None, False

    def _finish_child(
        parent: _ApplyFrame, child_res: DepSpine, child_cycle: bool
    ) -> None:
      if child_cycle:
        parent.hit_cycle = True
      if child_res.is_never:
        parent.idx = len(parent.sp.parts)
        parent.out = None
      else:
        assert parent.out is not None
        parent.out.extend(child_res.parts)
        parent.changed = True

    direct, _ = _start_frame(spine, None, 0)
    if direct is not None:
      return direct

    result: DepSpine = spine
    while frames:
      fr = frames[-1]
      parts = fr.sp.parts
      if fr.idx < len(parts):
        elem = parts[fr.idx]
        fr.idx += 1
        if isinstance(elem, VarRef):
          bound = self.bindings.get(elem.uid)
          if bound is not None:
            if elem.uid in active:
              fr.hit_cycle = True
              assert fr.out is not None
              fr.out.append(elem)
              continue
            sub_res, sub_cycle = _start_frame(
                bound, elem.uid, elem.delay_offset
            )
            if sub_res is not None:
              _finish_child(fr, sub_res, sub_cycle)
            continue
        assert fr.out is not None
        fr.out.append(elem)
        continue

      frames.pop()
      for cuid, _ in fr.chain_entries:
        active.discard(cuid)
      res = (
          NEVER_SPINE
          if fr.out is None
          else (make_spine(fr.out) if fr.changed else fr.sp)
      )
      if not fr.hit_cycle:
        _compress_chain(fr.chain_entries, fr.total_shift, res)
      ret_shift = fr.total_shift + fr.parent_shift
      ret_res = (
          make_spine(shift_spine_steps(res.parts, ret_shift))
          if (ret_shift > 0 and not res.is_never and res.parts)
          else res
      )
      if not frames:
        result = ret_res
        break
      _finish_child(frames[-1], ret_res, fr.hit_cycle)
    return self._normalize_pure_delay(result)

  def _normalize_pure_delay(self, spine: DepSpine) -> DepSpine:
    """Canonicalizes `fa(t)* >> ?v >> fb(t)*` to `f(a+b)(t)* >> ?v` when safe."""
    if not self.pure_delay_vars or spine.is_never or len(spine.parts) < 2:
      return spine
    parts = spine.parts
    if isinstance(parts[0], VarRef):
      lead_k, lead_rst, v_idx = 0, None, 0
    elif (
        isinstance(parts[0], PeriodicStep)
        and (lk := parts[0].word.pure_left_shift) is not None
        and isinstance(parts[1], VarRef)
    ):
      lead_k, lead_rst, v_idx = lk, parts[0].reset_scope, 1
    else:
      return spine
    if v_idx + 1 >= len(parts):
      return spine
    v = parts[v_idx]
    nxt = parts[v_idx + 1]
    if not isinstance(nxt, PeriodicStep):
      return spine
    rk = nxt.word.pure_left_shift
    if rk is None or rk == 0:
      return spine
    rst = nxt.reset_scope
    if rst not in self.pure_delay_vars.get(v.uid, ()):
      return spine
    if lead_k > 0 and lead_rst != rst:
      return spine
    return make_spine((
        PeriodicStep(delay(lead_k + rk), reset_scope=rst),
        v.with_delay_offset(v.delay_offset + rk),
        *parts[v_idx + 2 :],
    ))

  def _elem_scope_depth(self, elem: Any) -> int:
    """Returns lexical scope depth of a spine element (`0` for top-level)."""
    if isinstance(elem, ClockSymStep):
      return self.sym_scopes.get(elem.uid, 0)
    if _is_concrete_stream_step(elem):
      return self.stream_scopes.get(elem.selector_id, 0)
    if isinstance(elem, PeriodicStep) and elem.reset_scope:
      return max(self.stream_scopes.get(rid, 0) for rid in elem.reset_scope)
    if isinstance(elem, VarRef):
      return self.var_scopes.get(elem.uid, elem.scope_depth)
    return 0

  def _clamp_prefix_to_scope(
      self, parts: Sequence[Any], max_scope: int
  ) -> tuple[Any, ...]:
    """Truncates `parts` before the first non-var element deeper than scope."""
    kept: list[Any] = []
    for elem in parts:
      if (
          not isinstance(elem, VarRef)
          and self._elem_scope_depth(elem) > max_scope
      ):
        break
      kept.append(elem)
    return tuple(kept)

  def _check_elements_in_scope(
      self,
      parts: Sequence[Any],
      max_scope: int,
      owner_label: Any,
      *,
      node: Any = None,
  ) -> None:
    """Raises `ClockSolverError` if any part escapes `max_scope`."""
    for elem in parts:
      if isinstance(elem, ClockSymStep):
        e_scope = self.sym_scopes.get(elem.uid, 0)
        if e_scope > max_scope:
          raise ClockSolverError(
              f'Scope extrusion: clock symbol {elem} (scope {e_scope}) '
              f'cannot escape into outer clock variable {owner_label} '
              f'(scope {max_scope}).',
              node=node,
          )
      elif _is_concrete_stream_step(elem):
        e_scope = self.stream_scopes.get(elem.selector_id, 0)
        if e_scope > max_scope:
          raise ClockSolverError(
              f'Scope extrusion: stream clock {elem} (scope {e_scope}) '
              f'cannot escape into outer clock variable {owner_label} '
              f'(scope {max_scope}).',
              node=node,
          )
      elif isinstance(elem, PeriodicStep) and elem.reset_scope:
        for rid in elem.reset_scope:
          e_scope = self.stream_scopes.get(rid, 0)
          if e_scope > max_scope:
            raise ClockSolverError(
                f'Scope extrusion: reset-scoped periodic clock {elem} '
                f'(scope {e_scope}) cannot escape into outer clock variable '
                f'{owner_label} (scope {max_scope}).',
                node=node,
            )

  def bind_var(
      self, var: VarRef, target: DepSpine, *, node: Any = None
  ) -> None:
    """Binds `var := target` with occurs check and scope-extrusion check."""
    self.register_var(var)
    res_target = self.apply(target)
    if (
        len(res_target.parts) == 1
        and isinstance(res_target.parts[0], VarRef)
        and res_target.parts[0].uid == var.uid
        and res_target.parts[0].delay_offset == 0
    ):
      return
    if any(
        isinstance(p, VarRef) and p.uid == var.uid for p in res_target.parts
    ):
      raise ClockSolverError(
          f'cyclic clock dependency did not converge '
          f'(cannot unify {var} with {res_target}).',
          node=node,
      )
    v_scope = self.var_scopes.get(var.uid, var.scope_depth)
    self._check_elements_in_scope(res_target.parts, v_scope, var, node=node)
    req_scopes = self.pure_delay_vars.get(var.uid)
    if req_scopes is not None and not res_target.is_never and res_target.parts:
      t_vars = res_target.var_refs()
      if not t_vars:
        info = _as_pure_delay(res_target.parts)
        if info is None or (info[0] > 0 and req_scopes != {info[1]}):
          raise ClockSolverError(
              f'incompatible input clocks {var} vs {res_target}.', node=node
          )
      elif len(t_vars) == 1:
        split = _single_var_split(res_target)
        assert split is not None
        pre_t, tv, post_t = split
        pre_d = _as_pure_delay(pre_t)
        post_d = _as_pure_delay(post_t)
        if tv.is_user or pre_d is None or post_d is None:
          raise ClockSolverError(
              f'incompatible input clocks {var} vs {res_target}.', node=node
          )
        for dk, drst in (pre_d, post_d):
          if dk > 0 and req_scopes != {drst}:
            raise ClockSolverError(
                f'incompatible input clocks {var} vs {res_target}.', node=node
            )
        self.pure_delay_vars.setdefault(tv.uid, set()).update(req_scopes)
        res_target = self._normalize_pure_delay(res_target)
      else:
        raise ClockSolverError(
            f'incompatible input clocks {var} vs {res_target}.', node=node
        )
    for elem in res_target.parts:
      if isinstance(elem, VarRef):
        self.register_var(elem)
        if self.var_scopes[elem.uid] > v_scope:
          self.var_scopes[elem.uid] = v_scope
    self.bindings[var.uid] = res_target

  def _normalized_unifier_eqs(self) -> list[tuple[DepSpine, DepSpine]]:
    """Returns `unifier_eqs` normalized under current variable bindings."""
    return [
        (self.apply(lhs), self.apply(rhs)) for lhs, rhs in self.unifier_eqs
    ]

  def are_equal_modulo_laws(
      self, c1: DepSpine, c2: DepSpine, *, max_depth: int = 4
  ) -> bool:
    """Returns True iff `c1 == c2` directly or via `unifier_eqs` rewrites."""
    a = self.apply(c1)
    b = self.apply(c2)
    if a == b:
      return True
    if not self.unifier_eqs or max_depth <= 0:
      return False
    eqs = self._normalized_unifier_eqs()
    vis_a: set[DepSpine] = {a}
    vis_b: set[DepSpine] = {b}
    front_a: set[DepSpine] = {a}
    front_b: set[DepSpine] = {b}
    # Bidirectional BFS keeps `are_equal_modulo_laws` strictly symmetric.
    sides = [(vis_a, front_a, vis_b), (vis_b, front_b, vis_a)]
    for step in range(max_depth):
      vis_cur, front_cur, vis_other = sides[step % 2]
      nxt: set[DepSpine] = set()
      for cur in front_cur:
        for rew in self._shifted_subspine_rewrites(cur, eqs):
          if rew in vis_other:
            return True
          if rew not in vis_cur:
            vis_cur.add(rew)
            nxt.add(rew)
      sides[step % 2] = (vis_cur, nxt, vis_other)
      if not sides[0][1] and not sides[1][1]:
        break
    return False

  def _unify_single_var_concrete(
      self,
      var_side: DepSpine,
      conc_side: DepSpine,
      orig_lhs: DepSpine,
      orig_rhs: DepSpine,
      node: Any,
  ) -> bool:
    """Solves Priority P2c (`pre >> ?v >> post == conc_side`)."""
    split = _single_var_split(var_side)
    assert split is not None
    pre, var, post = split
    if conc_side.is_never:
      self.bind_var(var, NEVER_SPINE, node=node)
      return True
    pre_info = _as_periodic_with_reset(pre)
    post_info = _as_periodic_with_reset(post)
    if pre_info is None or post_info is None:
      raise ClockSolverError(
          f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
      )
    pre_w, pre_rst = pre_info
    post_w, post_rst = post_info

    # Peel left periodic modifier `pre_w` from `conc_side`.
    rem_parts = conc_side.parts
    if not pre_w.is_all_true:
      if not rem_parts:
        raise ClockSolverError(
            f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
        )
      c0 = rem_parts[0]
      if isinstance(c0, PeriodicStep) and c0.reset_scope == pre_rst:
        q = periodic_subclock_quotient(pre_w, c0.word)
        if q is None:
          raise ClockSolverError(
              f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
          )
        tail_rem = rem_parts[1:]
        rem_parts = (
            (() if q.is_all_true else (PeriodicStep(q, reset_scope=pre_rst),))
            + tail_rem
        )
      else:
        raise ClockSolverError(
            f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
        )

    # Peel right periodic modifier `post_w` from the tail of `rem_parts`.
    if not post_w.is_all_true:
      if (
          post_w.period_ones == 0
          or not rem_parts
          or not isinstance(rem_parts[-1], PeriodicStep)
          or rem_parts[-1].reset_scope != post_rst
      ):
        raise ClockSolverError(
            f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
        )
      tail_w = rem_parts[-1].word
      if tail_w.period_ones == 0:
        raise ClockSolverError(
            f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
        )
      u1_p, u2_p, common = right_unify(post_w, tail_w)
      if not u2_p.is_all_true or common != tail_w:
        raise ClockSolverError(
            f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
        )
      rem_parts = (
          rem_parts[:-1]
          + (
              ()
              if u1_p.is_all_true
              else (PeriodicStep(u1_p, reset_scope=post_rst),)
          )
      )

    if var.delay_offset > 0:
      unshifted = try_shift_spine_steps(rem_parts, -var.delay_offset)
      if unshifted is None:
        raise ClockSolverError(
            f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
        )
      rem_parts = unshifted
    self.bind_var(var, make_spine(rem_parts), node=node)
    return True

  def _synthesize_drain_unifier(
      self,
      *,
      is_right_drain: bool,
      v1: VarRef,
      v2: VarRef,
      x1_p: PeriodicWord,
      x2_p: PeriodicWord,
      post_l: tuple[Any, ...],
      post_r: tuple[Any, ...],
      w_post_l: PeriodicWord | None,
      w_post_r: PeriodicWord | None,
      shared_scope: int,
      shared_user: bool,
      node: Any,
      common_prefix: tuple[Any, ...] = (),
  ) -> bool:
    """Synthesizes a `RIGHT_DRAIN` or `LEFT_DRAIN` stream unifier."""
    eff_prefix = common_prefix
    if (lead_k := leading_pure_shift(eff_prefix)) > 0:
      unshifted_pfx = try_shift_concrete_steps(eff_prefix[1:], -lead_k)
      if unshifted_pfx is not None:
        eff_prefix = unshifted_pfx
    dep_steps = post_l if is_right_drain else post_r
    if v1.delay_offset > 0:
      unshifted_dep = try_shift_spine_steps(dep_steps, -v1.delay_offset)
      if unshifted_dep is None:
        return False
      dep_steps = unshifted_dep
    other_var = v2 if is_right_drain else v1
    self._check_elements_in_scope(
        dep_steps, shared_scope, other_var, node=node
    )
    fresh_b = self.fresh_var(
        'b', scope_depth=shared_scope, is_user=shared_user
    )
    idx = len(self.unifiers)
    suffix = '' if idx == 0 else str(idx)
    if is_right_drain:
      assert w_post_r is not None
      kind = 'RIGHT_DRAIN'
      usup = self.fresh_sym(f'isup{suffix}', scope_depth=shared_scope)
      vsup = self.fresh_sym(f'ssup{suffix}', scope_depth=shared_scope)
      per_w = w_post_r
      lhs_law = make_spine((*eff_prefix, fresh_b, usup, *dep_steps))
      rhs_law = make_spine((*eff_prefix, fresh_b, vsup, PeriodicStep(per_w)))
      ex_a = make_spine((*eff_prefix, fresh_b, usup))
      ex_b = make_spine((*eff_prefix, fresh_b, vsup, PeriodicStep(~per_w)))
    else:
      assert w_post_l is not None
      kind = 'LEFT_DRAIN'
      usup = self.fresh_sym(f'ssup{suffix}', scope_depth=shared_scope)
      vsup = self.fresh_sym(f'isup{suffix}', scope_depth=shared_scope)
      per_w = w_post_l
      lhs_law = make_spine((*eff_prefix, fresh_b, usup, PeriodicStep(per_w)))
      rhs_law = make_spine((*eff_prefix, fresh_b, vsup, *dep_steps))
      ex_a = make_spine((*eff_prefix, fresh_b, vsup))
      ex_b = make_spine((*eff_prefix, fresh_b, usup, PeriodicStep(~per_w)))
    self.bind_var(
        v1, make_spine((PeriodicStep(x1_p), fresh_b, usup)), node=node
    )
    self.bind_var(
        v2, make_spine((PeriodicStep(x2_p), fresh_b, vsup)), node=node
    )
    self.unifier_eqs.append((lhs_law, rhs_law))
    self.exclusive_facts.append((ex_a, ex_b))
    self.unifiers.append(
        StreamUnifier(
            kind=kind,
            base_var=fresh_b,
            lhs_var=v1,
            rhs_var=v2,
            lhs_sup=usup,
            rhs_sup=vsup,
            dep_steps=dep_steps,
            periodic_word=per_w,
            parent_prefix=eff_prefix,
            node=node,
        )
    )
    return True

  def _cancel_pure_delay_pair(
      self,
      pre_a: tuple[Any, ...],
      v_a: VarRef,
      post_a: tuple[Any, ...],
      post_b: tuple[Any, ...],
  ) -> tuple[tuple[Any, ...], VarRef, tuple[Any, ...]] | None:
    """Cancels shared stages across `fa(t)* >> ?v_a` and `... >> fb(t)*`."""
    if post_a:
      return None
    p_pre = _as_pure_delay(pre_a)
    p_post = _as_pure_delay(post_b)
    if p_pre is None or p_post is None:
      return None
    a, rst_a = p_pre
    b, rst_b = p_post
    cancel = min(a, b)
    if (
        cancel == 0
        or rst_a != rst_b
        or rst_a not in self.pure_delay_vars.get(v_a.uid, ())
        or v_a.delay_offset < cancel
    ):
      return None
    new_pre = (
        ()
        if a == cancel
        else (PeriodicStep(delay(a - cancel), reset_scope=rst_a),)
    )
    new_post = (
        ()
        if b == cancel
        else (PeriodicStep(delay(b - cancel), reset_scope=rst_a),)
    )
    return new_pre, v_a.with_delay_offset(v_a.delay_offset - cancel), new_post

  def _try_p2_unify(
      self,
      lhs: DepSpine,
      rhs: DepSpine,
      orig_lhs: DepSpine,
      orig_rhs: DepSpine,
      node: Any,
      *,
      common_prefix: tuple[Any, ...] = (),
  ) -> bool:
    """Handles Priority P2 (single-var spines, periodic unify, draining)."""
    l_vars = lhs.var_refs()
    r_vars = rhs.var_refs()
    if len(l_vars) > 1 or len(r_vars) > 1:
      return False

    # Case P2a: both sides variable-free (after stripping shared ends).
    if not l_vars and not r_vars:
      if self.are_equal_modulo_laws(orig_lhs, orig_rhs):
        return True
      shared_vars = {v.uid for v in orig_lhs.var_refs()} & {
          v.uid for v in orig_rhs.var_refs()
      }
      if shared_vars:
        raise ClockSolverError(
            f'cyclic clock dependency did not converge '
            f'(cannot unify {orig_lhs} with {orig_rhs}).',
            node=node,
        )
      raise ClockSolverError(
          f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
      )

    # Case P2b: same variable on both sides (unregulated mismatch / occurs).
    if len(l_vars) == 1 and len(r_vars) == 1 and l_vars[0].uid == r_vars[0].uid:
      if self.are_equal_modulo_laws(orig_lhs, orig_rhs):
        return True
      l_sp = _single_var_split(lhs)
      r_sp = _single_var_split(rhs)
      if (
          l_sp is not None
          and r_sp is not None
          and not l_sp[2]
          and not r_sp[2]
          and l_sp[1].delay_offset == r_sp[1].delay_offset
      ):
        info1 = _as_periodic_with_reset(l_sp[0])
        info2 = _as_periodic_with_reset(r_sp[0])
        if info1 is not None and info2 is not None:
          w1, rst1 = info1
          w2, rst2 = info2
          same_rst = _shared_periodic_reset(w1, rst1, w2, rst2)
          if same_rst is not None:
            lu_same = left_unify(w1, w2)
            if lu_same is not None and lu_same[0] == lu_same[1]:
              v = l_vars[0]
              v_scope = self.var_scopes.get(v.uid, v.scope_depth)
              fresh_b = self.fresh_var(
                  'b', scope_depth=v_scope, is_user=v.is_user
              )
              self.bind_var(
                  v,
                  make_spine(
                      (PeriodicStep(lu_same[0], reset_scope=same_rst), fresh_b)
                  ),
                  node=node,
              )
              return True
      # Pure-delay commutation: `fa(t)* >> ?v >> fb(t)* == fc(t)* >> ?v >>
      # fd(t)*` with `a + b == c + d` (`a != c`, matching reset scope and shift
      # offsets) holds iff `?v` is a pure base-clock delay `fm(t)*` (or `(f)*`).
      if l_sp is not None and r_sp is not None and not l_sp[1].is_user:
        pre_l_d = _as_pure_delay(l_sp[0])
        post_l_d = _as_pure_delay(l_sp[2])
        pre_r_d = _as_pure_delay(r_sp[0])
        post_r_d = _as_pure_delay(r_sp[2])
        if (
            pre_l_d is not None
            and post_l_d is not None
            and pre_r_d is not None
            and post_r_d is not None
        ):
          a, _ = pre_l_d
          b, _ = post_l_d
          c, _ = pre_r_d
          d, _ = post_r_d
          rsts = {
              r for k, r in (pre_l_d, post_l_d, pre_r_d, post_r_d) if k > 0
          }
          if (
              a + b == c + d
              and a != c
              and len(rsts) == 1
              and l_sp[1].delay_offset - a == r_sp[1].delay_offset - c
          ):
            (shared_rst,) = tuple(rsts)
            self.pure_delay_vars.setdefault(l_sp[1].uid, set()).add(shared_rst)
            return True
      raise ClockSolverError(
          f'cyclic clock dependency did not converge '
          f'(cannot unify {orig_lhs} with {orig_rhs}).',
          node=node,
      )

    # Case P2c: one side has 1 variable, the other is concrete (0 vars).
    if (len(l_vars) == 1) != (len(r_vars) == 1):
      var_side, conc_side = (lhs, rhs) if len(l_vars) == 1 else (rhs, lhs)
      return self._unify_single_var_concrete(
          var_side, conc_side, orig_lhs, orig_rhs, node
      )

    # Case P2d: distinct free variables (`v1.uid != v2.uid`).
    l_split = _single_var_split(lhs)
    r_split = _single_var_split(rhs)
    assert l_split is not None and r_split is not None
    pre_l, v1, post_l = l_split
    pre_r, v2, post_r = r_split
    if self.pure_delay_vars:
      if (
          res := self._cancel_pure_delay_pair(pre_l, v1, post_l, post_r)
      ) is not None:
        pre_l, v1, post_r = res
      elif (
          res := self._cancel_pure_delay_pair(pre_r, v2, post_r, post_l)
      ) is not None:
        pre_r, v2, post_l = res
    pre_l_info = _as_periodic_with_reset(pre_l)
    pre_r_info = _as_periodic_with_reset(pre_r)
    if pre_l_info is None or pre_r_info is None:
      raise ClockSolverError(
          f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
      )
    w_pre_l, rst_pre_l = pre_l_info
    w_pre_r, rst_pre_r = pre_r_info
    pre_rst = _shared_periodic_reset(w_pre_l, rst_pre_l, w_pre_r, rst_pre_r)
    if pre_rst is None:
      raise ClockSolverError(
          f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
      )

    # Left unification (periodic intersection).
    if w_pre_l.is_all_true and w_pre_r.is_all_true:
      x1_p, x2_p = ALWAYS_TRUE, ALWAYS_TRUE
    else:
      lu = left_unify(w_pre_l, w_pre_r)
      if lu is None:
        raise ClockSolverError(
            f'Periodic clocks {orig_lhs} and {orig_rhs} have disjoint '
            'activations (LeftUnify failed).',
            node=node,
        )
      x1_p, x2_p, _ = lu

    shared_scope = min(
        self.var_scopes.get(v1.uid, v1.scope_depth),
        self.var_scopes.get(v2.uid, v2.scope_depth),
    )
    shared_user = v1.is_user or v2.is_user
    d1, d2 = v1.delay_offset, v2.delay_offset
    max_d = max(d1, d2)

    # Subcase 1: both right suffixes are periodic words with matching reset ->
    # RightUnify.
    post_l_info = _as_periodic_with_reset(post_l)
    post_r_info = _as_periodic_with_reset(post_r)
    if post_l_info is not None and post_r_info is not None:
      w_post_l, rst_post_l = post_l_info
      w_post_r, rst_post_r = post_r_info
      post_rst = _shared_periodic_reset(
          w_post_l, rst_post_l, w_post_r, rst_post_r
      )
      if post_rst is None:
        raise ClockSolverError(
            f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
        )
      if w_post_l.is_all_true and w_post_r.is_all_true:
        u1_p, u2_p = ALWAYS_TRUE, ALWAYS_TRUE
      else:
        if w_post_l.period_ones == 0 or w_post_r.period_ones == 0:
          raise ClockSolverError(
              f'Cannot right-unify finite periodic clocks '
              f'{orig_lhs} vs {orig_rhs}.',
              node=node,
          )
        u1_p, u2_p, _ = right_unify(w_post_l, w_post_r)
      fresh_b = self.fresh_var(
          'b', scope_depth=shared_scope, is_user=shared_user
      )
      self.bind_var(
          v1,
          make_spine((
              PeriodicStep(x1_p, reset_scope=pre_rst),
              fresh_b.with_delay_offset(max_d - d1),
              PeriodicStep(u1_p, reset_scope=post_rst),
          )),
          node=node,
      )
      self.bind_var(
          v2,
          make_spine((
              PeriodicStep(x2_p, reset_scope=pre_rst),
              fresh_b.with_delay_offset(max_d - d2),
              PeriodicStep(u2_p, reset_scope=post_rst),
          )),
          node=node,
      )
      return True

    # Subcase 2: one-sided empty suffix (`w_l >> ?v1 >> dep == w_r >> ?v2`).
    for (
        src_v,
        src_d,
        src_x,
        src_post,
        dst_v,
        dst_d,
        dst_x,
        dst_post,
    ) in (
        (v1, d1, x1_p, post_l, v2, d2, x2_p, post_r),
        (v2, d2, x2_p, post_r, v1, d1, x1_p, post_l),
    ):
      if (
          not dst_post
          and src_post
          and not any(isinstance(p, VarRef) for p in src_post)
      ):
        adj_post = try_shift_spine_steps(src_post, -dst_d)
        if adj_post is None:
          raise ClockSolverError(
              f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
          )
        fresh_b = self.fresh_var(
            'b', scope_depth=shared_scope, is_user=shared_user
        )
        self.bind_var(
            src_v,
            make_spine((
                PeriodicStep(src_x, reset_scope=pre_rst),
                fresh_b.with_delay_offset(max_d - src_d),
            )),
            node=node,
        )
        self.bind_var(
            dst_v,
            make_spine((
                PeriodicStep(dst_x, reset_scope=pre_rst),
                fresh_b.with_delay_offset(max_d - dst_d),
                *adj_post,
            )),
            node=node,
        )
        return True

    # Subcase 3: dependent vs infinitely-active unreset periodic ->
    # priority-draining stream unifier (`RIGHT_DRAIN` or symmetric
    # `LEFT_DRAIN`), requiring identical unreset left modifiers and offsets so
    # `usup` and `vsup` share one base.
    l_dep = _is_dependent_suffix(post_l)
    r_dep = _is_dependent_suffix(post_r)
    same_left = not pre_rst and w_pre_l == w_pre_r and d1 == d2
    is_right_drain = (
        same_left
        and l_dep
        and post_r_info is not None
        and not post_r_info[1]
        and post_r_info[0].period_ones > 0
        and not post_r_info[0].is_all_true
    )
    is_left_drain = (
        same_left
        and not is_right_drain
        and r_dep
        and post_l_info is not None
        and not post_l_info[1]
        and post_l_info[0].period_ones > 0
        and not post_l_info[0].is_all_true
    )
    if is_right_drain or is_left_drain:
      if self._synthesize_drain_unifier(
          is_right_drain=is_right_drain,
          v1=v1,
          v2=v2,
          x1_p=x1_p,
          x2_p=x2_p,
          post_l=post_l,
          post_r=post_r,
          w_post_l=post_l_info[0] if post_l_info is not None else None,
          w_post_r=post_r_info[0] if post_r_info is not None else None,
          shared_scope=shared_scope,
          shared_user=shared_user,
          node=node,
          common_prefix=common_prefix,
      ):
        return True

    raise ClockSolverError(
        f'incompatible input clocks {orig_lhs} vs {orig_rhs}.', node=node
    )

  def solve_equations(
      self, equations: Sequence[tuple[DepSpine, DepSpine, Any]]
  ) -> None:
    """Solves clock equations via strict 4-priority P1 -> P2 -> P3 -> P4."""
    pending: list[tuple[DepSpine, DepSpine, Any]] = list(equations)
    while pending:
      # Normalize and drop trivially satisfied equations.
      reduced: list[
          tuple[tuple[Any, ...], DepSpine, DepSpine, DepSpine, DepSpine, Any]
      ] = []
      for raw_l, raw_r, node in pending:
        app_l = self.apply(raw_l)
        app_r = self.apply(raw_r)
        if app_l == app_r:
          continue
        pfx, sl, sr = _strip_matching_ends_with_prefix(app_l, app_r)
        if sl == sr:
          continue
        reduced.append((pfx, sl, sr, app_l, app_r, node))
      if not reduced:
        return

      # Priority P1: direct 1-var binding `?v == T` (batched in one sweep).
      p1_fired = False
      next_pending: list[tuple[DepSpine, DepSpine, Any]] = []
      for _, sl, sr, app_l, app_r, node in reduced:
        if p1_fired:
          app_l = self.apply(app_l)
          app_r = self.apply(app_r)
          if app_l == app_r:
            continue
          _, sl, sr = _strip_matching_ends_with_prefix(app_l, app_r)
          if sl == sr:
            continue
        l_is_var = (
            not sl.is_never
            and len(sl.parts) == 1
            and isinstance(sl.parts[0], VarRef)
        )
        r_is_var = (
            not sr.is_never
            and len(sr.parts) == 1
            and isinstance(sr.parts[0], VarRef)
        )
        if l_is_var or r_is_var:
          if l_is_var and r_is_var:
            v1, v2 = sl.parts[0], sr.parts[0]
            if v1.uid == v2.uid:
              next_pending.append((app_l, app_r, node))
              continue
            self.register_var(v1)
            self.register_var(v2)
            if v1.delay_offset > v2.delay_offset:
              self.bind_var(
                  v2,
                  DepSpine((
                      v1.with_delay_offset(v1.delay_offset - v2.delay_offset),
                  )),
                  node=node,
              )
            elif v2.delay_offset > v1.delay_offset:
              self.bind_var(
                  v1,
                  DepSpine((
                      v2.with_delay_offset(v2.delay_offset - v1.delay_offset),
                  )),
                  node=node,
              )
            else:
              # Prefer keeping user vars, shallower-scope vars, and older UIDs.
              k1 = (
                  not v1.is_user,
                  self.var_scopes[v1.uid],
                  abs(v1.uid),
              )
              k2 = (
                  not v2.is_user,
                  self.var_scopes[v2.uid],
                  abs(v2.uid),
              )
              if k1 <= k2:
                self.bind_var(
                    v2, DepSpine((v1.with_delay_offset(0),)), node=node
                )
              else:
                self.bind_var(
                    v1, DepSpine((v2.with_delay_offset(0),)), node=node
                )
            p1_fired = True
            continue
          var_ref, other = (sl.parts[0], sr) if l_is_var else (sr.parts[0], sl)
          if var_ref.delay_offset > 0 and not other.is_never:
            unshifted = try_shift_spine_steps(
                other.parts, -var_ref.delay_offset
            )
            if unshifted is None:
              if other.var_refs():
                next_pending.append((app_l, app_r, node))
                continue
              raise ClockSolverError(
                  f'incompatible input clocks {app_l} vs {app_r}.', node=node
              )
            other = make_spine(unshifted)
          self.bind_var(var_ref, other, node=node)
          p1_fired = True
          continue
        next_pending.append((app_l, app_r, node))
      if p1_fired:
        pending = next_pending
        continue

      # Priority P2: single-var spines, periodic Left/RightUnify, draining.
      p2_fired = False
      next_pending = []
      for idx, (pfx, sl, sr, app_l, app_r, node) in enumerate(reduced):
        if len(sl.var_refs()) <= 1 and len(sr.var_refs()) <= 1:
          if self._try_p2_unify(
              sl, sr, app_l, app_r, node, common_prefix=pfx
          ):
            p2_fired = True
            next_pending.extend(
                (a, b, n) for _, _, _, a, b, n in reduced[idx + 1 :]
            )
            break
        next_pending.append((app_l, app_r, node))
      if p2_fired:
        pending = next_pending
        continue

      # Priority P3: shared parent clock LCP across multi-var spines
      # (`?p >> suffix_k == T_k` for `>= 2` branches).
      def _multi_var_pairs(
          sl_sp: DepSpine, sr_sp: DepSpine
      ) -> Iterator[tuple[VarRef, DepSpine, DepSpine]]:
        for multi, target in ((sl_sp, sr_sp), (sr_sp, sl_sp)):
          if (
              not multi.is_never
              and len(multi.parts) >= 2
              and isinstance(multi.parts[0], VarRef)
              and not target.is_never
          ):
            multi_uids = {v.uid for v in multi.var_refs()}
            target_uids = {v.uid for v in target.var_refs()}
            if multi_uids.isdisjoint(target_uids):
              yield (multi.parts[0], multi, target)

      p3_groups: dict[
          int, tuple[VarRef, list[tuple[DepSpine, DepSpine, Any]]]
      ] = {}
      for _, sl, sr, _, _, node in reduced:
        for lead, multi, target in _multi_var_pairs(sl, sr):
          bucket = p3_groups.setdefault(lead.uid, (lead, []))
          bucket[1].append((multi, target, node))
      p3_fired = False
      for _, (lead, entries) in p3_groups.items():
        if len(entries) < 2:
          continue
        first_parts = entries[0][1].parts
        pfx_len = len(first_parts)
        for _, tgt, _ in entries[1:]:
          pfx_len = min(pfx_len, lcp_len(first_parts[:pfx_len], tgt.parts))
        # Cap `pfx_len` before non-var non-periodic anchors in `multi.parts[1:]`
        # using a rightmost subsequence match so `?p` never swallows anchors.
        for multi, tgt, _ in entries:
          anchors = [
              e
              for e in multi.parts[1:]
              if not isinstance(e, (VarRef, PeriodicStep))
          ]
          if anchors:
            pos = len(tgt.parts) - 1
            ok = True
            for anc in reversed(anchors):
              while pos >= 0 and tgt.parts[pos] != anc:
                pos -= 1
              if pos < 0:
                ok = False
                break
              pos -= 1
            if ok:
              pfx_len = min(pfx_len, pos + 1)
        lead_scope = self.var_scopes.get(lead.uid, lead.scope_depth)
        clamped = self._clamp_prefix_to_scope(first_parts[:pfx_len], lead_scope)
        if lead.delay_offset > 0:
          unshifted = try_shift_spine_steps(clamped, -lead.delay_offset)
          if unshifted is None:
            continue
          clamped = unshifted
        self.bind_var(lead, make_spine(clamped), node=entries[0][2])
        p3_fired = True
        break
      if p3_fired:
        pending = [(a, b, n) for _, _, _, a, b, n in reduced]
        continue

      # Priority P4: residual multi-var port alias (`?p >> rest == T`).
      p4_fired = False
      for _, sl, sr, _, _, node in reduced:
        for lead, multi, target in _multi_var_pairs(sl, sr):
          lead_scope = self.var_scopes.get(lead.uid, lead.scope_depth)
          rest = multi.parts[1:]
          cand: tuple[Any, ...] | None = None
          if all(isinstance(x, VarRef) for x in rest):
            cand = self._clamp_prefix_to_scope(target.parts, lead_scope)
          else:
            # Mixed concrete multi-var spine (`?p >> anchor >> ... == T`): bind
            # `?p` to the prefix of `target` preceding `anchor` when unique.
            anchor = rest[0]
            if not isinstance(anchor, VarRef):
              hits = [
                  i for i, elem in enumerate(target.parts) if elem == anchor
              ]
              if len(hits) == 1:
                cand = self._clamp_prefix_to_scope(
                    target.parts[: hits[0]], lead_scope
                )
          if cand is None:
            continue
          if lead.delay_offset > 0:
            cand = try_shift_spine_steps(cand, -lead.delay_offset)
            if cand is None:
              continue
          self.bind_var(lead, make_spine(cand), node=node)
          p4_fired = True
          break
        if p4_fired:
          break
      if p4_fired:
        pending = [(a, b, n) for _, _, _, a, b, n in reduced]
        continue

      # No priority rule made progress -> unsolvable clock constraint.
      _, _, _, bad_l, bad_r, bad_node = reduced[0]
      raise ClockSolverError(
          f'incompatible input clocks {bad_l} vs {bad_r}.', node=bad_node
      )

  def _candidate_splitters(
      self,
      target: DepSpine,
      eqs: Sequence[tuple[DepSpine, DepSpine]],
      facts: Sequence[tuple[DepSpine, DepSpine]],
  ) -> list[Any]:
    """Finds candidate binary-partition steps immediately refining `target`."""
    if target.is_never:
      return []
    n = len(target.parts)
    seen: set[Any] = set()
    out: list[Any] = []

    def _collect_from(spine: DepSpine) -> None:
      if (
          not spine.is_never
          and len(spine.parts) > n
          and spine.parts[:n] == target.parts
      ):
        step = spine.parts[n]
        if isinstance(step, (PeriodicStep, ClockSymStep)) and step not in seen:
          seen.add(step)
          out.append(step)
        elif (
            _is_concrete_stream_step(step)
            and step.is_boolean
            and not step.negated
            and len(step.values) == 1
            and step not in seen
        ):
          seen.add(step)
          out.append(step)

    for lhs, rhs in eqs:
      _collect_from(lhs)
      _collect_from(rhs)
    for f1, f2 in facts:
      _collect_from(f1)
      _collect_from(f2)
    return out

  def _negate_step(self, step: Any) -> Any | None:
    """Returns exact binary complement of `step`, or `None` if unsupported."""
    if isinstance(step, (PeriodicStep, ClockSymStep)):
      return ~step
    if (
        _is_concrete_stream_step(step)
        and step.is_boolean
        and not step.negated
        and len(step.values) == 1
    ):
      ((_, truth),) = tuple(step.values)
      return dataclasses.replace(step, values=frozenset({(True, not truth)}))
    return None

  def are_exclusive(
      self, c1: DepSpine, c2: DepSpine, *, max_depth: int = 4
  ) -> bool:
    """Proves `exclusive(c1, c2)` using the 5 compositional clock-tree rules.

    Rules:
      1. Uniform left-delay invariance (`k1 == k2`; strictly rejects `k1 != k2`
         unless Rules 3/4 prove direct disjointness).
      2. Subclock monotonicity over assumed/unifier exclusivity facts.
      3. Complementary symbol / boolean / disjoint tag split on shared prefix.
      4. Periodic disjointness on shared prefix (`(w1 & w2).is_all_false`).
      5. Partition case-split + equational unifier rewriting (depth-bounded).

    Args:
      c1: First `DepSpine`.
      c2: Second `DepSpine`.
      max_depth: Maximum equational-rewrite / case-split search depth.

    Returns:
      True iff `c1` and `c2` are provably mutually exclusive.
    """
    eqs = self._normalized_unifier_eqs()
    facts: list[tuple[DepSpine, DepSpine]] = []
    for raw_f1, raw_f2 in self.exclusive_facts:
      f1 = self.apply(raw_f1)
      f2 = self.apply(raw_f2)
      facts.append((f1, f2))
      # Normalize facts sharing a common leading left shift (`min(kf1, kf2)`).
      kf1, rf1 = _leading_left_shift(f1)
      kf2, rf2 = _leading_left_shift(f2)
      common_kf = min(kf1, kf2)
      if common_kf > 0:
        uf1 = _try_unshift_rule1(rf1.parts, -common_kf)
        uf2 = _try_unshift_rule1(rf2.parts, -common_kf)
        if uf1 is not None and uf2 is not None:
          nf1 = (
              DepSpine(uf1)
              if kf1 == common_kf
              else make_spine((PeriodicStep(delay(kf1 - common_kf)), *uf1))
          )
          nf2 = (
              DepSpine(uf2)
              if kf2 == common_kf
              else make_spine((PeriodicStep(delay(kf2 - common_kf)), *uf2))
          )
          facts.append((nf1, nf2))
    return self._prove_exclusive(
        self.apply(c1),
        self.apply(c2),
        eqs=eqs,
        facts=facts,
        depth=max_depth,
        seen=frozenset(),
    )

  def _prove_exclusive(
      self,
      a: DepSpine,
      b: DepSpine,
      *,
      eqs: Sequence[tuple[DepSpine, DepSpine]],
      facts: Sequence[tuple[DepSpine, DepSpine]],
      depth: int,
      seen: frozenset[tuple[DepSpine, DepSpine]],
  ) -> bool:
    """Recursive depth-bounded mutual-exclusivity prover."""
    if a.is_never or b.is_never:
      return True
    if a == b:
      return False
    pair = (a, b) if str(a) <= str(b) else (b, a)
    if pair in seen:
      return False
    next_seen = seen | {pair}

    # Rule 2 (direct): subclock monotonicity over assumed / unifier facts
    # checked before rejecting mismatched left shifts so explicit hypotheses
    # involving shifted clocks are always honored.
    for f1, f2 in facts:
      if (_is_subclock_spine(a, f1) and _is_subclock_spine(b, f2)) or (
          _is_subclock_spine(a, f2) and _is_subclock_spine(b, f1)
      ):
        return True

    # Rules 3 & 4: complementary symbol/tag split or periodic disjointness on
    # longest common prefix `P` (checked before Rule 1 so `f(t)* >> X` vs
    # `t(f)*` proves disjoint immediately).
    lcp = lcp_len(a.parts, b.parts)
    if lcp < len(a.parts) and lcp < len(b.parts):
      if _steps_are_disjoint(a.parts[lcp], b.parts[lcp]):
        return True

    # Rule 1: uniform leading prefix / shared left-delay invariance.
    k1, r1 = _leading_left_shift(a)
    k2, r2 = _leading_left_shift(b)
    common_k = min(k1, k2)
    if common_k > 0:
      u1 = _try_unshift_rule1(r1.parts, -common_k)
      u2 = _try_unshift_rule1(r2.parts, -common_k)
      if u1 is not None and u2 is not None:
        na = (
            DepSpine(u1)
            if k1 == common_k
            else make_spine((PeriodicStep(delay(k1 - common_k)), *u1))
        )
        nb = (
            DepSpine(u2)
            if k2 == common_k
            else make_spine((PeriodicStep(delay(k2 - common_k)), *u2))
        )
        if self._prove_exclusive(
            na, nb, eqs=eqs, facts=facts, depth=depth, seen=next_seen
        ):
          return True

    if depth <= 0:
      return False

    # Rule 5a: equational rewriting via `unifier_eqs` modulo periodic fusion.
    for rew_a in self._shifted_subspine_rewrites(a, eqs):
      if self._prove_exclusive(
          rew_a, b, eqs=eqs, facts=facts, depth=depth - 1, seen=next_seen
      ):
        return True
    for rew_b in self._shifted_subspine_rewrites(b, eqs):
      if self._prove_exclusive(
          a, rew_b, eqs=eqs, facts=facts, depth=depth - 1, seen=next_seen
      ):
        return True

    # Rule 5b: exact binary partition case-split driven by `eqs`/`facts`.
    for split_right in (True, False):
      tgt = b if split_right else a
      for step in self._candidate_splitters(tgt, eqs, facts):
        comp = self._negate_step(step)
        if comp is None:
          continue
        t_pos = make_spine(tgt.parts + (step,))
        t_neg = make_spine(tgt.parts + (comp,))
        if split_right:
          ok = self._prove_exclusive(
              a, t_pos, eqs=eqs, facts=facts, depth=depth - 1, seen=next_seen
          ) and self._prove_exclusive(
              a, t_neg, eqs=eqs, facts=facts, depth=depth - 1, seen=next_seen
          )
        else:
          ok = self._prove_exclusive(
              t_pos, b, eqs=eqs, facts=facts, depth=depth - 1, seen=next_seen
          ) and self._prove_exclusive(
              t_neg, b, eqs=eqs, facts=facts, depth=depth - 1, seen=next_seen
          )
        if ok:
          return True
    return False

  def is_partition(
      self, parent: DepSpine, branches: Sequence[DepSpine]
  ) -> bool:
    """Proves `branches[0] (+) ... (+) branches[k-1] == parent`."""
    p = self.apply(parent)
    bs = [b for raw in branches if not (b := self.apply(raw)).is_never]
    if p.is_never:
      return not bs
    if not bs:
      return False
    if len(bs) == 1:
      return self.are_equal_modulo_laws(bs[0], p)

    # Rule 1: uniform left-delay invariance across `parent` and all `branches`.
    kp, rp = _leading_left_shift(p)
    if kp > 0:
      up = _try_unshift_rule1(rp.parts, -kp)
      stripped_bs: list[DepSpine] = []
      can_strip = up is not None
      for b in bs:
        kb, rb = _leading_left_shift(b)
        if kb != kp:
          return False
        if can_strip:
          ub = _try_unshift_rule1(rb.parts, -kb)
          if ub is None:
            can_strip = False
          else:
            stripped_bs.append(DepSpine(ub))
      if can_strip and up is not None:
        p = DepSpine(up)
        bs = stripped_bs

    # Verify pairwise mutual exclusivity.
    for i in range(len(bs)):
      for j in range(i + 1, len(bs)):
        if not self.are_exclusive(bs[i], bs[j]):
          return False

    # Strip `parent` prefix modulo periodic fusion (rewriting via `unifier_eqs`
    # when needed) and prove exhaustive coverage of the remaining tails.
    tails: list[tuple[Any, ...]] = []
    eqs = self._normalized_unifier_eqs()
    for b in bs:
      rem = strip_prefix_modulo_periodic(b, p)
      if rem is not None:
        tails.append(rem)
        continue
      matched = False
      for rew in self._shifted_subspine_rewrites(b, eqs):
        rem = strip_prefix_modulo_periodic(rew, p)
        if rem is not None:
          tails.append(rem)
          matched = True
          break
      if not matched:
        return False
    return _steps_cover_parent(tails)

  def _shifted_subspine_rewrites(
      self, spine: DepSpine, eqs: Sequence[tuple[DepSpine, DepSpine]]
  ) -> Iterator[DepSpine]:
    """Yields single-step sub-spine rewrites including under leading `fk`."""
    lead_k, tail = _leading_left_shift(spine)
    if lead_k == 0:
      yield from _subspine_rewrites(spine, eqs)
      return
    # Laws that already include `fk` apply directly at position 0.
    yield from _prefix_rewrites(spine, eqs)
    # Laws inside `tail` shift forward by `+lead_k` to match `delay_offset`
    # exactly without clamping or perturbing trailing steps.
    shift_fn = (
        shift_spine_steps
        if any(isinstance(e, VarRef) and e.delay_offset > 0 for e in tail.parts)
        else shift_concrete_steps
    )
    shifted_eqs = [
        (
            DepSpine(shift_fn(lhs.parts, lead_k)),
            DepSpine(shift_fn(rhs.parts, lead_k)),
        )
        for lhs, rhs in eqs
    ]
    for rew_tail in _subspine_rewrites(tail, shifted_eqs):
      yield make_spine((PeriodicStep(delay(lead_k)), *rew_tail.parts))

  def is_subclock_modulo_laws(
      self, sub: DepSpine, sup: DepSpine
  ) -> DepSpine | None:
    """Returns `sub` (or a unifier-rewritten spine) when `sup` prefixes it."""
    s_sub = self.apply(sub)
    s_sup = self.apply(sup)
    if strip_prefix_modulo_periodic(s_sub, s_sup) is not None:
      return s_sub
    eqs = self._normalized_unifier_eqs()
    if not eqs:
      return None
    for rew in self._shifted_subspine_rewrites(s_sub, eqs):
      if strip_prefix_modulo_periodic(rew, s_sup) is not None:
        return rew
    return None

  def rewrite_to_shared_base(
      self, s1: DepSpine, s2: DepSpine
  ) -> tuple[DepSpine, DepSpine]:
    """Rewrites `s1`/`s2` via unifier equalities when bases differ."""
    a1 = self.apply(s1)
    a2 = self.apply(s2)
    if a1 == a2 or split_spine(a1)[1] == split_spine(a2)[1]:
      return a1, a2
    eqs = self._normalized_unifier_eqs()
    if not eqs:
      return a1, a2
    k1, b1, _, _ = split_spine(a1)
    k2, b2, _, _ = split_spine(a2)
    for rew1 in self._shifted_subspine_rewrites(a1, eqs):
      rk1, rb1, _, _ = split_spine(rew1)
      if _bases_shift_match(rk1, rb1, k2, b2) is not None:
        return rew1, a2
    for rew2 in self._shifted_subspine_rewrites(a2, eqs):
      rk2, rb2, _, _ = split_spine(rew2)
      if _bases_shift_match(k1, b1, rk2, rb2) is not None:
        return a1, rew2
    return a1, a2


def tarjan_scc(
    num_nodes: int, adj: Sequence[Sequence[int]]
) -> list[list[int]]:
  """Iterative Tarjan SCC returning components in topological order.

  Upstream components precede downstream components. Within each SCC, node IDs
  are sorted ascending for deterministic ordering.

  Args:
    num_nodes: Total vertex count (`0 .. num_nodes - 1`).
    adj: Adjacency lists `adj[u]` listing outgoing neighbors `v` (`u -> v`).

  Returns:
    List of SCCs in topological order (sources first, sinks last).
  """
  index_counter = 0
  indices = [-1] * num_nodes
  lowlink = [0] * num_nodes
  on_stack = [False] * num_nodes
  stack: list[int] = []
  sccs: list[list[int]] = []

  for start in range(num_nodes):
    if indices[start] != -1:
      continue
    call_stack: list[tuple[int, int]] = [(start, 0)]
    indices[start] = lowlink[start] = index_counter
    index_counter += 1
    stack.append(start)
    on_stack[start] = True
    while call_stack:
      u, next_i = call_stack[-1]
      neighbors = adj[u]
      if next_i < len(neighbors):
        call_stack[-1] = (u, next_i + 1)
        v = neighbors[next_i]
        if indices[v] == -1:
          indices[v] = lowlink[v] = index_counter
          index_counter += 1
          stack.append(v)
          on_stack[v] = True
          call_stack.append((v, 0))
        elif on_stack[v] and indices[v] < lowlink[u]:
          lowlink[u] = indices[v]
      else:
        call_stack.pop()
        if call_stack:
          parent = call_stack[-1][0]
          if lowlink[u] < lowlink[parent]:
            lowlink[parent] = lowlink[u]
        if lowlink[u] == indices[u]:
          comp: list[int] = []
          while True:
            w = stack.pop()
            on_stack[w] = False
            comp.append(w)
            if w == u:
              break
          comp.sort()
          sccs.append(comp)
  sccs.reverse()
  return sccs
