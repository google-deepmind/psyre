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
"""Polynomial-time relational clock fact database (`ClockFacts`).

Provides canonical value-erased clock keys (`StepKey`, `ClockKey`) and the
zero-dependency `ClockFacts` coordinator running four cooperating engines in a
deterministic fixed-point loop (`structure -> offsets -> periodics ->
diff_graph`), delegating the offset, periodic, and difference-constraint
engines to `clock_offsets`, `clock_periodics`, and `clock_diff_graph`.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_diff_graph import close_diff_graph
from psyre.clock_offsets import OffsetFact, saturate_offsets
from psyre.clock_periodics import (
    PeriodicFact,
    are_periodic_disjoint,
    saturate_periodics,
)
from psyre.clock_predicates import (
    ClockContradictionError,
    ClockPredicate,
    ClockRef,
    EqPredicate,
    ExclusivePredicate,
    PeriodicPredicate,
    SynchronizablePredicate,
)
from psyre.common import (
    BOOL_TRUE_VALUES,
    WhenSelector,
    tag_sort_key,
)
from psyre.payload import (
    validate_non_negative_int,
)
from psyre.periodic_clock import (
    ALWAYS_FALSE,
    ALWAYS_TRUE,
    PeriodicWord,
)

# pylint: enable=g-importing-member,g-multiple-import

_NEVER_SELECTOR_ID = -1
_MAX_PARTITION_DEPTH = 4
_TRUE_SELECTOR = WhenSelector(is_boolean=True)
_NEVER_SELECTOR = WhenSelector(is_boolean=False, values=frozenset())


# ---------------------------------------------------------------------------
# Internal Canonical Value-Erased Clock Keys (`StepKey`, `ClockKey`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class StepKey:
  """Canonical value-erased clock refinement step inside `ClockFacts`."""

  selector_id: int
  selector: WhenSelector = _TRUE_SELECTOR
  is_presence: bool = False
  label: str = dataclasses.field(default='', compare=False)

  @classmethod
  def bool_step(
      cls,
      selector_id: int,
      *,
      negated: bool = False,
      label: str = '',
      is_presence: bool = False,
  ) -> StepKey:
    """Constructs a canonical boolean or presence `StepKey`."""
    if is_presence:
      sel = WhenSelector(
          is_boolean=False, values=BOOL_TRUE_VALUES, negated=negated
      )
    else:
      sel = WhenSelector(is_boolean=True, negated=negated)
    return cls(
        selector_id=selector_id,
        selector=sel,
        is_presence=is_presence,
        label=label,
    )

  def negate(self) -> StepKey:
    """Returns the complementary step on the same selector."""
    return StepKey(
        selector_id=self.selector_id,
        selector=self.selector.negate(),
        is_presence=self.is_presence,
        label=self.label,
    )

  def is_disjoint_from(self, other: StepKey) -> bool:
    """True when `self` and `other` act on the same selector with disjoint tags."""
    return (
        self.selector_id == other.selector_id
        and self.is_presence == other.is_presence
        and self.selector.is_disjoint_from(other.selector)
    )

  def is_complement_of(self, other: StepKey) -> bool:
    """True when `self` and `other` partition their shared selector clock."""
    return (
        self.selector_id == other.selector_id
        and self.is_presence == other.is_presence
        and self.selector.is_complement_of(other.selector)
    )

  def __str__(self) -> str:
    if self.selector_id == _NEVER_SELECTOR_ID:
      return '(f)*'
    lbl = self.label or f's{self.selector_id}'
    if self.is_presence:
      return f'~clock({lbl})' if self.selector.negated else f'clock({lbl})'
    return self.selector.format(lbl, prefix='on')


NEVER_STEP_KEY = StepKey(
    selector_id=_NEVER_SELECTOR_ID,
    selector=_NEVER_SELECTOR,
    label='(f)*',
)


@dataclasses.dataclass(frozen=True, slots=True)
class ClockKey:
  """Canonical value-erased clock key `(root, steps)` for `ClockFacts`."""

  root: str | None = None
  steps: tuple[StepKey, ...] = ()

  @property
  def is_base(self) -> bool:
    """True iff this key denotes the root `base` clock."""
    return self.root is None and not self.steps

  @property
  def is_never(self) -> bool:
    """True iff this key denotes the empty `(f)*` clock."""
    return (
        self.root is None
        and len(self.steps) == 1
        and self.steps[0].selector_id == _NEVER_SELECTOR_ID
    )

  def on(self, step: StepKey) -> ClockKey:
    if self.is_never or step.selector_id == _NEVER_SELECTOR_ID:
      return NEVER_CLOCK_KEY
    return ClockKey(root=self.root, steps=(*self.steps, step))

  def parent(self) -> ClockKey | None:
    if not self.steps or self.is_never:
      return None
    return ClockKey(root=self.root, steps=self.steps[:-1])

  def is_structural_prefix_of(self, other: ClockKey) -> bool:
    if other.is_never:
      return True
    if self.is_never:
      return False
    if self.root != other.root or len(self.steps) > len(other.steps):
      return False
    return other.steps[: len(self.steps)] == self.steps

  def __str__(self) -> str:
    if self.is_never:
      return '(f)*'
    parts: list[str] = []
    if self.root is not None:
      parts.append(self.root)
    parts.extend(str(s) for s in self.steps)
    return ' >> '.join(parts) if parts else 'base'


BASE_CLOCK_KEY = ClockKey()
NEVER_CLOCK_KEY = ClockKey(steps=(NEVER_STEP_KEY,))


# ---------------------------------------------------------------------------
# Ordering Helpers
# ---------------------------------------------------------------------------


def step_sort_key(step: StepKey) -> tuple[Any, ...]:
  sel = step.selector
  return (
      step.selector_id,
      sel.negated,
      sel.is_boolean,
      step.is_presence,
      tuple(sorted(sel.values, key=tag_sort_key)),
  )


def clock_sort_key(ck: ClockKey) -> tuple[Any, ...]:
  return (
      ck.root is not None,
      ck.root or '',
      tuple(step_sort_key(s) for s in ck.steps),
  )


def pair_key(a: ClockKey, b: ClockKey) -> tuple[ClockKey, ClockKey]:
  return (a, b) if clock_sort_key(a) <= clock_sort_key(b) else (b, a)


def _has_disjoint_step(steps: list[tuple[ClockKey, StepKey]]) -> bool:
  """True when `steps` contains two disjoint `StepKey`s on the same parent."""
  by_sel: dict[tuple[ClockKey, int, bool], list[StepKey]] = (
      collections.defaultdict(list)
  )
  for parent, st in steps:
    bucket = by_sel[(parent, st.selector_id, st.is_presence)]
    if any(prev.is_disjoint_from(st) for prev in bucket):
      return True
    bucket.append(st)
  return False


# ---------------------------------------------------------------------------
# `ClockFacts` Coordinator (Zero SMT / External Deps)
# ---------------------------------------------------------------------------


class ClockFacts:
  """Polynomial-time relational clock fact database and prover.

  Coordinates four engines in a sequential fixed-point loop (`saturate()`):
    1. Structure & congruence (`eq`, `>>`, self-exclusion, disjoint siblings).
    2. Offsets (`clock_offsets.saturate_offsets`).
    3. Periodics (`clock_periodics.saturate_periodics`).
    4. Difference constraints (`clock_diff_graph.close_diff_graph`).
  """

  def __init__(self) -> None:
    self._uf: dict[ClockKey, ClockKey] = {}
    self._members: dict[ClockKey, set[ClockKey]] = {}
    self._subclocks: set[tuple[ClockKey, ClockKey]] = set()
    self._exclusives: set[tuple[ClockKey, ClockKey]] = set()
    self._partitions: dict[tuple[ClockKey, tuple[ClockKey, ...]], None] = {}
    # Reset-scoped raw difference-constraint edges:
    #   ns[rst][(u, v)] -> min w such that ∀t in epoch. #_t(v) - #_t(u) <= w
    #   st[rst][(u, v)] -> min w such that ∀t in epoch. #_t(v) - #_{t-1}(u) <= w
    self._raw_diff_ns_by_rst: dict[
        tuple[int, ...], dict[tuple[ClockKey, ClockKey], int]
    ] = {(): {}}
    self._raw_diff_st_by_rst: dict[
        tuple[int, ...], dict[tuple[ClockKey, ClockKey], int]
    ] = {(): {}}
    self._dist_ns_by_rst: dict[
        tuple[int, ...], dict[ClockKey, dict[ClockKey, int]]
    ] = {}
    self._dist_st_by_rst: dict[
        tuple[int, ...], dict[ClockKey, dict[ClockKey, int]]
    ] = {}
    self._offsets: set[OffsetFact] = set()
    self._periodics: set[PeriodicFact] = set()
    # Saturated representative-keyed query indexes.
    self._subclock_adj: dict[ClockKey, set[ClockKey]] = {}
    self._anc_cache: dict[ClockKey, set[ClockKey]] = {}
    self._known_excl_reps: set[tuple[ClockKey, ClockKey]] = set()
    self._offsets_by_target: dict[ClockKey, list[OffsetFact]] = {}
    self._periodics_by_target: dict[ClockKey, list[PeriodicFact]] = {}
    self._excl_cache: dict[tuple[ClockKey, ClockKey], bool] = {}
    self._dirty: bool = False
    self._register(BASE_CLOCK_KEY)
    self._register(NEVER_CLOCK_KEY)

  # --- Registration & Union-Find ---

  def _register(self, ck: ClockKey) -> ClockKey:
    """Registers `ck` and all of its structural prefixes and parent edges."""
    cur: ClockKey | None = ck
    while cur is not None and cur not in self._uf:
      self._uf[cur] = cur
      self._members[cur] = {cur}
      parent = cur.parent()
      if parent is not None:
        self._subclocks.add((cur, parent))
      self._dirty = True
      cur = parent
    return self._find_raw(ck)

  def _find_raw(self, ck: ClockKey) -> ClockKey:
    root = ck
    while self._uf[root] != root:
      root = self._uf[root]
    curr = ck
    while self._uf[curr] != root:
      nxt = self._uf[curr]
      self._uf[curr] = root
      curr = nxt
    return root

  def _rep(self, ck: ClockKey) -> ClockKey:
    """Returns `ck`'s current representative without mutating the universe."""
    return self._find_raw(ck) if ck in self._uf else ck

  def find(self, ck: ClockKey) -> ClockKey:
    """Returns the canonical `eq`-class representative of `ck`."""
    self._ensure_saturated()
    return self._rep(ck)

  def _union(self, a: ClockKey, b: ClockKey) -> bool:
    """Merges the equivalence classes of `a` and `b` deterministically."""
    ra = self._register(a)
    rb = self._register(b)
    if ra == rb:
      return False
    if (ra.is_base and rb.is_never) or (ra.is_never and rb.is_base):
      raise ClockContradictionError(
          'Contradictory clock equality: base cannot equal (f)*.'
      )
    # Prefer BASE, then NEVER, then shorter step chains, then canonical order.
    if rb.is_base or (
        not ra.is_base
        and (
            rb.is_never
            or (
                not ra.is_never
                and (len(rb.steps), clock_sort_key(rb))
                < (len(ra.steps), clock_sort_key(ra))
            )
        )
    ):
      ra, rb = rb, ra
    self._uf[rb] = ra
    self._members[ra].update(self._members.pop(rb))
    self._dirty = True
    return True

  # --- Fact Ingestion API ---

  def add_eq(self, a: ClockKey, b: ClockKey) -> None:
    self._union(a, b)

  def add_subclock(self, sub: ClockKey, sup: ClockKey) -> bool:
    self._register(sub)
    self._register(sup)
    if (sub, sup) not in self._subclocks:
      self._subclocks.add((sub, sup))
      self._dirty = True
      return True
    return False

  def add_exclusive(self, *clocks: ClockKey) -> None:
    for c in clocks:
      self._register(c)
    for i in range(len(clocks)):
      for j in range(i + 1, len(clocks)):
        pair = pair_key(clocks[i], clocks[j])
        if pair not in self._exclusives:
          self._exclusives.add(pair)
          self._dirty = True

  def add_partition(self, parent: ClockKey, *branches: ClockKey) -> None:
    """Records an exhaustive disjoint partition of `parent` into `branches`."""
    self._register(parent)
    if not branches:
      self.add_eq(parent, NEVER_CLOCK_KEY)
      return
    for b in branches:
      self._register(b)
      self.add_subclock(b, parent)
    if len(branches) == 1:
      self.add_eq(parent, branches[0])
      return
    self.add_exclusive(*branches)
    entry = (parent, tuple(branches))
    if entry not in self._partitions:
      self._partitions[entry] = None
      self._dirty = True

  def _add_diff_ns(
      self,
      u: ClockKey,
      v: ClockKey,
      w: int,
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> bool:
    """Adds non-strict difference constraint `#_t(v) - #_t(u) <= w`."""
    self._register(u)
    self._register(v)
    rst = tuple(reset_ids)
    table = self._raw_diff_ns_by_rst.setdefault(rst, {})
    prev = table.get((u, v))
    if prev is None or w < prev:
      table[(u, v)] = w
      self._dirty = True
      return True
    return False

  def _add_diff_st(
      self,
      u: ClockKey,
      v: ClockKey,
      w: int,
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> bool:
    """Records a strict difference constraint `#_t(v) - #_{t-1}(u) <= w`."""
    rst = tuple(reset_ids)
    table = self._raw_diff_st_by_rst.setdefault(rst, {})
    changed = False
    prev = table.get((u, v))
    if prev is None or w < prev:
      table[(u, v)] = w
      self._dirty = True
      changed = True
    if self._add_diff_ns(u, v, w, reset_ids=rst):
      changed = True
    return changed

  def _add_synchronizable(
      self,
      producer: ClockKey,
      consumer: ClockKey,
      *,
      bound: int | None = None,
      strict: bool = False,
      reset_ids: tuple[int, ...] = (),
  ) -> bool:
    """Records precedence and optional bounded backlog (`bound >= 0`)."""
    changed = self._add_diff_ns(producer, consumer, 0, reset_ids=reset_ids)
    if bound is not None and self._add_diff_ns(
        consumer, producer, bound, reset_ids=reset_ids
    ):
      changed = True
    if strict and self._add_diff_st(producer, consumer, 0, reset_ids=reset_ids):
      changed = True
    return changed

  def _record_offset_fact(self, fact: OffsetFact) -> bool:
    """Registers a positive-stage `OffsetFact` and its derived diff bounds."""
    if fact in self._offsets:
      return False
    self._offsets.add(fact)
    if not fact.on.is_base:
      self.add_subclock(fact.source, fact.on)
      self.add_subclock(fact.target, fact.on)
    self._add_synchronizable(
        fact.source,
        fact.target,
        bound=fact.stages,
        strict=True,
        reset_ids=fact.reset_ids,
    )
    # Strict precedence (`#_{t-1}(source) >= #_t(target)`) holds globally
    # across resets because resets flush delayed tokens to False.
    if fact.reset_ids:
      self._add_synchronizable(
          fact.source, fact.target, strict=True, reset_ids=()
      )
    self._dirty = True
    return True

  def add_offset(
      self,
      source: ClockKey,
      target: ClockKey,
      stages: int,
      *,
      on: ClockKey = BASE_CLOCK_KEY,
      reset_ids: tuple[int, ...] = (),
  ) -> None:
    """Records an exact `stages`-tick offset on `(on, reset_ids)`."""
    validate_non_negative_int(stages, 'offset stages')
    self._register(source)
    self._register(target)
    self._register(on)
    if not on.is_base:
      self.add_subclock(source, on)
      self.add_subclock(target, on)
    if stages == 0:
      self._union(source, target)
      return
    self._record_offset_fact(
        OffsetFact(
            source=source,
            target=target,
            stages=stages,
            on=on,
            reset_ids=tuple(reset_ids),
        )
    )

  def _record_periodic_fact(self, fact: PeriodicFact) -> bool:
    """Registers a `PeriodicFact` and its derived subclock/eq/offset facts."""
    if fact in self._periodics:
      return False
    self._periodics.add(fact)
    self.add_subclock(fact.target, fact.on)
    if fact.word == ALWAYS_FALSE:
      self._union(fact.target, NEVER_CLOCK_KEY)
    elif fact.word == ALWAYS_TRUE:
      self._union(fact.target, fact.on)
    elif (shift_k := fact.word.pure_left_shift) is not None and shift_k >= 1:
      self.add_offset(
          fact.on, fact.target, shift_k, on=fact.on, reset_ids=fact.reset_ids
      )
    self._dirty = True
    return True

  def add_periodic(
      self,
      target: ClockKey,
      word: PeriodicWord,
      *,
      on: ClockKey = BASE_CLOCK_KEY,
      reset_ids: tuple[int, ...] = (),
  ) -> None:
    """Records a static periodicity fact on `(on, reset_ids)`."""
    self._register(target)
    self._register(on)
    self._record_periodic_fact(
        PeriodicFact(
            target=target, word=word, on=on, reset_ids=tuple(reset_ids)
        )
    )

  def add_predicate(
      self,
      pred: ClockPredicate,
      resolve_key: Callable[[ClockRef], ClockKey],
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> None:
    """Ingests a resolved `ClockPredicate` into this fact database."""
    rst = tuple(reset_ids)
    if isinstance(pred, EqPredicate):
      self.add_eq(resolve_key(pred.lhs), resolve_key(pred.rhs))
    elif isinstance(pred, ExclusivePredicate):
      self.add_exclusive(*(resolve_key(c) for c in pred.clocks))
    elif isinstance(pred, SynchronizablePredicate):
      self._add_synchronizable(
          resolve_key(pred.producer),
          resolve_key(pred.consumer),
          bound=pred.bound,
          strict=pred.strict,
          reset_ids=rst,
      )
    elif isinstance(pred, PeriodicPredicate):
      self.add_periodic(
          resolve_key(pred.target),
          pred.word,
          on=resolve_key(pred.within),
          reset_ids=rst,
      )
    else:
      raise TypeError(f'Unknown ClockPredicate type: {type(pred).__name__}.')

  # --- Fixed-Point Saturation ---

  @staticmethod
  def _bfs_subclocks(
      start: ClockKey, adj: dict[ClockKey, set[ClockKey]]
  ) -> set[ClockKey]:
    """Returns all subclock ancestors reachable from `start` via `adj`."""
    seen: set[ClockKey] = {start}
    q: collections.deque[ClockKey] = collections.deque([start])
    while q:
      cur = q.popleft()
      for nxt in adj.get(cur, ()):
        if nxt not in seen:
          seen.add(nxt)
          q.append(nxt)
    return seen

  def _saturate_structure_and_congruence(self) -> bool:
    """Propagates self-exclusion, congruence, and disjoint-sibling collapse."""
    changed = False
    for ea, eb in list(self._exclusives):
      ra = self._find_raw(ea)
      rb = self._find_raw(eb)
      if ra == rb and not ra.is_never and self._union(ra, NEVER_CLOCK_KEY):
        changed = True

    by_parent_step: dict[tuple[ClockKey, StepKey], ClockKey] = {}
    for ck in list(self._uf):
      parent = ck.parent()
      if parent is None:
        continue
      sig = (self._find_raw(parent), ck.steps[-1])
      prev = by_parent_step.get(sig)
      if prev is None:
        by_parent_step[sig] = ck
      elif self._union(prev, ck):
        changed = True

    # Collapse any equivalence class whose own members (or multi-parent subclock
    # ancestors) contain disjoint sibling steps on an equal parent prefix.
    sub_adj: dict[ClockKey, set[ClockKey]] = collections.defaultdict(set)
    for sub, sup in self._subclocks:
      rs, rp = self._find_raw(sub), self._find_raw(sup)
      if rs != rp:
        sub_adj[rs].add(rp)
    for rep, members in list(self._members.items()):
      if rep.is_never:
        continue
      if len(members) >= 2:
        own_steps = [
            (self._find_raw(p), m.steps[-1])
            for m in members
            if (p := m.parent()) is not None
        ]
        if _has_disjoint_step(own_steps):
          if self._union(rep, NEVER_CLOCK_KEY):
            changed = True
          continue
      if len(sub_adj.get(rep, ())) >= 2:
        anc = self._bfs_subclocks(rep, sub_adj)
        if _has_disjoint_step(self._ancestor_steps(anc)):
          if self._union(rep, NEVER_CLOCK_KEY):
            changed = True
    return changed

  def _rebuild_query_indexes(self) -> None:
    """Rebuilds canonicalized lookup tables after saturation."""
    sub_adj: dict[ClockKey, set[ClockKey]] = collections.defaultdict(set)
    for sub, sup in self._subclocks:
      sub_adj[self._find_raw(sub)].add(self._find_raw(sup))
    self._subclock_adj = dict(sub_adj)
    self._anc_cache.clear()
    self._known_excl_reps = {
        pair_key(self._find_raw(a), self._find_raw(b))
        for a, b in self._exclusives
    }
    offs_by_tgt: dict[ClockKey, list[OffsetFact]] = collections.defaultdict(
        list
    )
    for of in self._offsets:
      offs_by_tgt[self._find_raw(of.target)].append(of)
    for facts_list in offs_by_tgt.values():
      facts_list.sort(
          key=lambda f: (
              clock_sort_key(self._find_raw(f.source)),
              clock_sort_key(self._find_raw(f.on)),
              f.reset_ids,
              f.stages,
              clock_sort_key(f.source),
              clock_sort_key(f.target),
              clock_sort_key(f.on),
          )
      )
    self._offsets_by_target = dict(offs_by_tgt)
    pers_by_tgt: dict[ClockKey, list[PeriodicFact]] = collections.defaultdict(
        list
    )
    for pf in self._periodics:
      pers_by_tgt[self._find_raw(pf.target)].append(pf)
    for pfacts_list in pers_by_tgt.values():
      pfacts_list.sort(
          key=lambda f: (
              clock_sort_key(self._find_raw(f.on)),
              f.reset_ids,
              f.word.prefix,
              f.word.period,
              clock_sort_key(f.target),
              clock_sort_key(f.on),
          )
      )
    self._periodics_by_target = dict(pers_by_tgt)

  def saturate(self) -> None:
    """Runs `structure -> offsets -> periodics -> diff_graph` to a fixed point."""
    if not self._dirty:
      return
    self._excl_cache.clear()
    self._anc_cache.clear()
    while True:
      changed = self._saturate_structure_and_congruence()
      off_changed, by_src = saturate_offsets(
          self._offsets,
          find_raw=self._find_raw,
          union=self._union,
          record_offset=self._record_offset_fact,
          never_key=NEVER_CLOCK_KEY,
      )
      changed = changed or off_changed
      if saturate_periodics(
          self._offsets,
          self._periodics,
          by_src,
          find_raw=self._find_raw,
          union=self._union,
          add_subclock=self.add_subclock,
          add_synchronizable=self._add_synchronizable,
          record_offset=self._record_offset_fact,
          record_periodic=self._record_periodic_fact,
          clock_sort_key_fn=clock_sort_key,
      ):
        changed = True
      dist_ns, dist_st, diff_merged = close_diff_graph(
          self._subclocks,
          self._raw_diff_ns_by_rst,
          self._raw_diff_st_by_rst,
          find_raw=self._find_raw,
          union=self._union,
          base_key=BASE_CLOCK_KEY,
          never_key=NEVER_CLOCK_KEY,
      )
      self._dist_ns_by_rst = dist_ns
      self._dist_st_by_rst = dist_st
      if not (changed or diff_merged):
        break
    self._rebuild_query_indexes()
    self._dirty = False

  def _ensure_saturated(self) -> None:
    if self._dirty:
      self.saturate()

  # --- Query API ---

  def are_equal(self, a: ClockKey, b: ClockKey) -> bool:
    """True iff `eq(a, b)` is proven."""
    self._ensure_saturated()
    return a == b or self._rep(a) == self._rep(b)

  def eq_class_members(self, ck: ClockKey) -> frozenset[ClockKey]:
    """Returns all `ClockKey`s proven equal to `ck`."""
    self._ensure_saturated()
    rep = self._rep(ck)
    if rep not in self._uf:
      return frozenset({ck, rep})
    return frozenset(self._members.get(rep, {rep})) | {ck}

  def _subclock_ancestors(self, ck: ClockKey) -> set[ClockKey]:
    """Returns all canonical representatives `sup` proven to contain `ck`."""
    self._ensure_saturated()
    start = self._rep(ck)
    if start.is_never:
      return set(self._uf.values()) | {NEVER_CLOCK_KEY, BASE_CLOCK_KEY}
    if (cached := self._anc_cache.get(start)) is not None:
      return cached
    visited: set[ClockKey] = set()
    queue: collections.deque[ClockKey] = collections.deque()
    cur: ClockKey | None = start
    while cur is not None:
      rc = self._rep(cur)
      if rc not in visited:
        visited.add(rc)
        queue.append(rc)
      if rc in self._uf:
        break
      cur = cur.parent()
    while queue:
      node = queue.popleft()
      for nxt in self._subclock_adj.get(node, ()):
        if nxt not in visited:
          visited.add(nxt)
          queue.append(nxt)
    self._anc_cache[start] = visited
    return visited

  def is_subclock(self, sub: ClockKey, sup: ClockKey) -> bool:
    """True iff `subclock(sub, sup)` (`∀t. sub(t) => sup(t)`) is proven."""
    self._ensure_saturated()
    r_sub = self._rep(sub)
    r_sup = self._rep(sup)
    if r_sub.is_never or r_sup.is_base or r_sub == r_sup:
      return True
    if r_sup.is_structural_prefix_of(r_sub):
      return True
    return r_sup in self._subclock_ancestors(r_sub)

  def _ancestor_steps(
      self, ancestors: set[ClockKey]
  ) -> list[tuple[ClockKey, StepKey]]:
    out: list[tuple[ClockKey, StepKey]] = []
    for anc in ancestors:
      for mem in self._members.get(anc, (anc,)):
        p = mem.parent()
        if p is not None:
          out.append((self._rep(p), mem.steps[-1]))
    return out

  def are_exclusive(
      self,
      a: ClockKey,
      b: ClockKey,
      *,
      _depth: int = 0,
      _visiting: set[tuple[ClockKey, ClockKey]] | None = None,
  ) -> bool:
    """True iff `exclusive(a, b)` is proven by the 5 compositional rules."""
    self._ensure_saturated()
    ra = self._rep(a)
    rb = self._rep(b)
    if ra.is_never or rb.is_never:
      return True
    pair = pair_key(ra, rb)
    if (cached := self._excl_cache.get(pair)) is not None:
      return cached
    known_excl = self._known_excl_reps
    if pair in known_excl:
      self._excl_cache[pair] = True
      return True
    visiting = set() if _visiting is None else _visiting
    if pair in visiting:
      return False

    def _ret(res: bool) -> bool:
      if res or _depth == 0:
        self._excl_cache[pair] = res
      return res

    visiting.add(pair)
    try:
      # Rule 1: Uniform `offset` invariance (`offset(s1, a, k)` and
      # `offset(s2, b, k)` on equal `(on, reset_ids)` => `exclusive(s1, s2)`).
      if _depth < _MAX_PARTITION_DEPTH:
        offs_a = self._offsets_by_target.get(ra, ())
        offs_b = self._offsets_by_target.get(rb, ())
        for oa in offs_a:
          r_on_a = self._find_raw(oa.on)
          for ob in offs_b:
            if (
                oa.stages == ob.stages
                and oa.reset_ids == ob.reset_ids
                and r_on_a == self._find_raw(ob.on)
                and self.are_exclusive(
                    oa.source,
                    ob.source,
                    _depth=_depth + 1,
                    _visiting=visiting,
                )
            ):
              return _ret(True)

      anc_a = self._subclock_ancestors(ra)
      anc_b = self._subclock_ancestors(rb)
      # Rule 2: Subclock monotonicity against known exclusive pairs.
      for xa in anc_a:
        for xb in anc_b:
          if pair_key(xa, xb) in known_excl:
            return _ret(True)
      # Rule 3: Complementary or disjoint `StepKey` on an equal parent prefix.
      steps_a = self._ancestor_steps(anc_a)
      steps_b = self._ancestor_steps(anc_b)
      for pa, sa in steps_a:
        for pb, sb in steps_b:
          if pa == pb and sa.is_disjoint_from(sb):
            return _ret(True)
      # Rule 4: Disjoint periodic words on shared `(on, reset_ids)`.
      per_a: list[PeriodicFact] = []
      for xa in anc_a:
        per_a.extend(self._periodics_by_target.get(xa, ()))
      per_b: list[PeriodicFact] = []
      for xb in anc_b:
        per_b.extend(self._periodics_by_target.get(xb, ()))
      for pfa in per_a:
        r_on_a = self._find_raw(pfa.on)
        for pfb in per_b:
          if (
              pfa.reset_ids == pfb.reset_ids
              and r_on_a == self._find_raw(pfb.on)
              and are_periodic_disjoint(pfa.word, pfb.word)
          ):
            return _ret(True)
      # Rule 5: Partition case-splitting modulo `eq` (skip `base`).
      if _depth < _MAX_PARTITION_DEPTH:
        for part_parent, branches in self._partitions:
          rp = self._find_raw(part_parent)
          if rp.is_base:
            continue
          b_reps = tuple(self._find_raw(br) for br in branches)
          for target, target_anc, other in ((rb, anc_b, ra), (ra, anc_a, rb)):
            if rp in target_anc and target not in b_reps:
              if all(
                  self.are_exclusive(
                      other, br, _depth=_depth + 1, _visiting=visiting
                  )
                  for br in b_reps
              ):
                return _ret(True)
      return _ret(False)
    finally:
      visiting.discard(pair)

  def _is_partition(
      self, parent: ClockKey, branches: Sequence[ClockKey]
  ) -> bool:
    """True iff `branches` form a proven disjoint partition of `parent`."""
    self._ensure_saturated()
    if not branches:
      return self._rep(parent).is_never
    for i in range(len(branches)):
      for j in range(i + 1, len(branches)):
        if not self.are_exclusive(branches[i], branches[j]):
          return False
    if not all(self.is_subclock(b, parent) for b in branches):
      return False
    rp = self._rep(parent)
    branch_reps = frozenset(self._rep(b) for b in branches)
    if len(branches) == 1:
      return self.are_equal(parent, branches[0])
    for p_parent, p_branches in self._partitions:
      if self._find_raw(p_parent) == rp:
        if frozenset(self._find_raw(b) for b in p_branches) == branch_reps:
          return True
    if len(branches) == 2:
      b0 = self._rep(branches[0])
      b1 = self._rep(branches[1])
      for m0 in self._members.get(b0, (b0,)):
        p0 = m0.parent()
        if p0 is None or self._rep(p0) != rp:
          continue
        for m1 in self._members.get(b1, (b1,)):
          p1 = m1.parent()
          if (
              p1 is not None
              and self._rep(p1) == rp
              and m0.steps[-1].is_complement_of(m1.steps[-1])
          ):
            return True
    return False

  def _precedes(
      self,
      earlier: ClockKey,
      later: ClockKey,
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> bool:
    """True iff `∀t. #_t(earlier) >= #_t(later)` is proven in `reset_ids`."""
    self._ensure_saturated()
    re = self._rep(earlier)
    rl = self._rep(later)
    if re == rl or rl.is_never or re.is_base:
      return True
    dist_ns = self._dist_ns_by_rst.get(tuple(reset_ids))
    if dist_ns is not None:
      w = dist_ns.get(re, {}).get(rl)
      if w is not None and w <= 0:
        return True
    return self.is_subclock(rl, re)

  def _strictly_precedes(
      self,
      earlier: ClockKey,
      later: ClockKey,
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> bool:
    """True iff strict `∀t. #_{t-1}(earlier) >= #_t(later)` is proven."""
    self._ensure_saturated()
    re = self._rep(earlier)
    rl = self._rep(later)
    if rl.is_never:
      return True
    dist_st = self._dist_st_by_rst.get(tuple(reset_ids))
    if dist_st is None:
      return False
    w = dist_st.get(re, {}).get(rl)
    return w is not None and w <= 0

  def synchronization_bound(
      self,
      producer: ClockKey,
      consumer: ClockKey,
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> tuple[int, int, bool] | None:
    """Returns proven `(min_lag, max_bound, strict)` for `producer -> consumer`."""
    self._ensure_saturated()
    rp = self._rep(producer)
    rc = self._rep(consumer)
    if rp == rc:
      return (0, 0, rp.is_never)
    rst = tuple(reset_ids)
    dist_ns = self._dist_ns_by_rst.get(rst)
    if dist_ns is None:
      return None
    upper = dist_ns.get(rc, {}).get(rp)
    lower_neg = dist_ns.get(rp, {}).get(rc)
    if upper is None or lower_neg is None:
      return None
    strict = self._strictly_precedes(rp, rc, reset_ids=rst)
    return (-lower_neg, upper, strict)

  def get_offset(
      self,
      source: ClockKey,
      target: ClockKey,
      *,
      on: ClockKey | None = None,
      reset_ids: tuple[int, ...] | None = None,
      stages: int | None = None,
  ) -> OffsetFact | None:
    """Returns a proven `OffsetFact` from `source` to `target`, or `None`."""
    if stages is not None and stages < 0:
      return None
    self._ensure_saturated()
    rs = self._rep(source)
    rt = self._rep(target)
    r_on_req = None if on is None else self._rep(on)
    eff_on = BASE_CLOCK_KEY if r_on_req is None else r_on_req
    eff_rst = () if reset_ids is None else reset_ids
    if rs == rt:
      if not eff_on.is_base and not self.is_subclock(rs, eff_on):
        return None
      if stages is None or stages == 0:
        return OffsetFact(
            source=rs, target=rt, stages=0, on=eff_on, reset_ids=eff_rst
        )
      if rs.is_never:
        return OffsetFact(
            source=rs, target=rt, stages=stages, on=eff_on, reset_ids=eff_rst
        )
      return None
    best: OffsetFact | None = None
    for fact in self._offsets_by_target.get(rt, ()):
      if (
          self._find_raw(fact.source) == rs
          and (r_on_req is None or self._find_raw(fact.on) == r_on_req)
          and (reset_ids is None or fact.reset_ids == reset_ids)
          and (stages is None or fact.stages == stages)
      ):
        if stages is not None:
          return fact
        if best is None or (fact.stages, fact.reset_ids) < (
            best.stages,
            best.reset_ids,
        ):
          best = fact
    return best

  def get_periodic(
      self,
      target: ClockKey,
      *,
      on: ClockKey | None = None,
      reset_ids: tuple[int, ...] | None = None,
      word: PeriodicWord | None = None,
  ) -> PeriodicFact | None:
    """Returns a proven `PeriodicFact` for `target`, or `None`."""
    self._ensure_saturated()
    rt = self._rep(target)
    r_on_req = None if on is None else self._rep(on)
    eff_rst = () if reset_ids is None else reset_ids
    if rt.is_never and (word is None or word == ALWAYS_FALSE):
      return PeriodicFact(
          target=rt,
          word=ALWAYS_FALSE,
          on=BASE_CLOCK_KEY if r_on_req is None else r_on_req,
          reset_ids=eff_rst,
      )
    if (
        r_on_req is not None
        and rt == r_on_req
        and (word is None or word == ALWAYS_TRUE)
    ):
      return PeriodicFact(
          target=rt, word=ALWAYS_TRUE, on=r_on_req, reset_ids=eff_rst
      )
    if (
        r_on_req is None
        and rt.is_base
        and (word is None or word == ALWAYS_TRUE)
    ):
      return PeriodicFact(
          target=rt, word=ALWAYS_TRUE, on=BASE_CLOCK_KEY, reset_ids=eff_rst
      )
    for pf in self._periodics_by_target.get(rt, ()):
      if (
          (r_on_req is None or self._find_raw(pf.on) == r_on_req)
          and (reset_ids is None or pf.reset_ids == reset_ids)
          and (word is None or pf.word == word)
      ):
        return pf
    return None

  def verify_predicate(
      self,
      pred: ClockPredicate,
      resolve_key: Callable[[ClockRef], ClockKey],
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> tuple[bool, str]:
    """Checks whether `pred` is statically proven by this fact database."""
    self._ensure_saturated()
    rst = tuple(reset_ids)
    if isinstance(pred, EqPredicate):
      a, b = resolve_key(pred.lhs), resolve_key(pred.rhs)
      ok = self.are_equal(a, b)
      return ok, '' if ok else f'Cannot prove {pred} ({a} vs {b}).'
    if isinstance(pred, ExclusivePredicate):
      keys = tuple(resolve_key(c) for c in pred.clocks)
      for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
          if not self.are_exclusive(keys[i], keys[j]):
            return (
                False,
                f'Cannot prove {pred}: {keys[i]} and {keys[j]} may coincide.',
            )
      return True, ''
    if isinstance(pred, SynchronizablePredicate):
      a, b = resolve_key(pred.producer), resolve_key(pred.consumer)
      if pred.bound is None:
        ok = (
            self._strictly_precedes(a, b, reset_ids=rst)
            if pred.strict
            else self._precedes(a, b, reset_ids=rst)
        )
        return ok, '' if ok else f'Cannot prove {pred}.'
      info = self.synchronization_bound(a, b, reset_ids=rst)
      if info is None:
        return False, f'Cannot prove {pred}: no synchronization bound proven.'
      min_lag, upper, strict = info
      if min_lag < 0:
        return (
            False,
            (
                f'Cannot prove {pred}: precedence unproved '
                f'(min_lag {min_lag} < 0).'
            ),
        )
      if upper > pred.bound:
        return (
            False,
            (
                f'Cannot prove {pred}: proven backlog {upper} > '
                f'bound={pred.bound}.'
            ),
        )
      if pred.strict and not strict:
        return (
            False,
            f'Cannot prove {pred}: strict precedence unproved.',
        )
      return True, ''
    if isinstance(pred, PeriodicPredicate):
      t = resolve_key(pred.target)
      on_k = resolve_key(pred.within)
      pf = self.get_periodic(t, on=on_k, reset_ids=rst, word=pred.word)
      ok = pf is not None
      return ok, '' if ok else f'Cannot prove {pred}.'
    raise TypeError(f'Unknown ClockPredicate type: {type(pred).__name__}.')
