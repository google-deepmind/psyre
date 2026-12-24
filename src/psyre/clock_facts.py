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
zero-dependency `ClockFacts` solver discharging relational clock predicates via
union-find congruence closure and compositional inclusion, exclusion, and
partition proving.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_predicates import (
    ClockContradictionError,
    ClockPredicate,
    ClockRef,
    EqPredicate,
    ExclusivePredicate,
)
from psyre.common import (
    BOOL_TRUE_VALUES,
    WhenSelector,
    tag_sort_key,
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
# Polynomial-Time `ClockFacts` Solver (Zero SMT / External Deps)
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


class ClockFacts:
  """Polynomial-time relational clock fact database and prover.

  Discharges relational clock predicates over canonical value-erased
  `ClockKey`s using union-find congruence closure and compositional inclusion,
  exclusion, and partition proving.
  """

  def __init__(self) -> None:
    self._uf: dict[ClockKey, ClockKey] = {}
    self._members: dict[ClockKey, set[ClockKey]] = {}
    self._subclocks: set[tuple[ClockKey, ClockKey]] = set()
    self._exclusives: set[tuple[ClockKey, ClockKey]] = set()
    self._partitions: dict[tuple[ClockKey, tuple[ClockKey, ...]], None] = {}
    # Saturated representative-keyed query indexes.
    self._subclock_adj: dict[ClockKey, set[ClockKey]] = {}
    self._anc_cache: dict[ClockKey, set[ClockKey]] = {}
    self._known_excl_reps: set[tuple[ClockKey, ClockKey]] = set()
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

  def add_predicate(
      self,
      pred: ClockPredicate,
      resolve_key: Callable[[ClockRef], ClockKey],
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> None:
    """Ingests a resolved `ClockPredicate` into this fact database."""
    del reset_ids
    if isinstance(pred, EqPredicate):
      self.add_eq(resolve_key(pred.lhs), resolve_key(pred.rhs))
    elif isinstance(pred, ExclusivePredicate):
      self.add_exclusive(*(resolve_key(c) for c in pred.clocks))
    else:
      raise TypeError(
          f'Unsupported ClockPredicate type: {type(pred).__name__}.'
      )

  # --- Fixed-Point Saturation ---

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

  def _close_subclock_antisymmetry(self) -> bool:
    """Merges mutually subclocked representatives (`a <= b` and `b <= a`)."""
    adj: dict[ClockKey, set[ClockKey]] = collections.defaultdict(set)
    for sub, sup in self._subclocks:
      rs, rp = self._find_raw(sub), self._find_raw(sup)
      if rs != rp:
        adj[rs].add(rp)
    reach = {start: self._bfs_subclocks(start, adj) for start in adj}
    merged = False
    for u, u_anc in reach.items():
      for v in u_anc:
        if u != v and u in reach.get(v, ()) and self._union(u, v):
          merged = True
    return merged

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

  def saturate(self) -> None:
    """Saturates all engines to a fixed point and checks contradictions."""
    if not self._dirty:
      return
    self._excl_cache.clear()
    self._anc_cache.clear()
    while True:
      changed = self._saturate_structure_and_congruence()
      if self._close_subclock_antisymmetry():
        changed = True
      if not changed:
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
    # Walk unregistered structural prefixes once until reaching a registered
    # key; registered keys already carry `(ck, ck.parent())` in `_subclock_adj`.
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
    """True iff `exclusive(a, b)` is proven by compositional rules."""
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

  def verify_predicate(
      self,
      pred: ClockPredicate,
      resolve_key: Callable[[ClockRef], ClockKey],
      *,
      reset_ids: tuple[int, ...] = (),
  ) -> tuple[bool, str]:
    """Checks whether `pred` is statically proven by this fact database."""
    del reset_ids
    self._ensure_saturated()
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
    raise TypeError(f'Unsupported ClockPredicate type: {type(pred).__name__}.')
