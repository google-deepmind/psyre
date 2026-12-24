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
"""Stage-2 synchronous observers for unproved relational clock assumptions.

Compiles unproved `assume.<rel>(...)` directives into incremental tick-by-tick
observers (`ClockContractObserver`) that advance whenever all referenced
streams have defined (non-`Bottom`) values and raise `ClockContractError` on
the first violated tick.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_predicates import (
    BASE_CLOCK_REF,
    ClockContractError,
    ClockRef,
    EqPredicate,
    ExclusivePredicate,
    PeriodicPredicate,
    PredicateDirective,
    SynchronizablePredicate,
    iter_directive_streams,
)
from psyre.common import Absent, Bottom
from psyre.payload import is_stream_obj

# pylint: enable=g-importing-member,g-multiple-import

CounterKey = tuple[Literal['arm', 'rst'] | int, int]


def _is_present(_: Any) -> bool:
  return True


def _eval_step(
    sid: int,
    tick: int,
    lookup: Callable[[int], Any],
    match_fn: Callable[[Any], bool],
    *,
    static_lookup: Callable[[int, int], Any] | None = None,
    ckey: CounterKey | None = None,
    counts: Mapping[CounterKey, int] | None = None,
    pending_incs: list[CounterKey] | None = None,
) -> bool | None:
  """Evaluates one stream/arm step (`None` if `Bottom`, `False` if `Absent`)."""
  val: Any = Bottom
  if static_lookup is not None:
    if ckey is None:
      val = static_lookup(sid, tick)
    else:
      assert counts is not None
      val = static_lookup(sid, counts.get(ckey, 0))
      if val is not Bottom and pending_incs is not None:
        pending_incs.append(ckey)
  if val is Bottom:
    val = lookup(sid)
  if val is Bottom:
    return None
  if val is Absent:
    return False
  return match_fn(val)


def _eval_clock_ref_at_tick(
    ref: ClockRef,
    ref_idx: int,
    tick: int,
    lookup: Callable[[int], Any],
    *,
    static_lookup: Callable[[int, int], Any] | None = None,
    counts: Mapping[CounterKey, int] | None = None,
    pending_incs: list[CounterKey] | None = None,
) -> bool | None:
  """Evaluates activation of `ref` at one tick (`None` if still `Bottom`)."""
  for idx, part in enumerate(ref.parts):
    match_fn = _is_present if part.selector is None else part.selector
    bit = _eval_step(
        part.stream.id,
        tick,
        lookup,
        match_fn,
        static_lookup=static_lookup,
        ckey=(ref_idx, idx) if idx > 0 and part.selector is not None else None,
        counts=counts,
        pending_incs=pending_incs,
    )
    if bit is None:
      return None
    if not bit:
      return False
  return True


class _SinglePredicateObserver:
  """Stateful tick-by-tick synchronous observer for one `PredicateDirective`."""

  __slots__ = (
      'directive',
      'n1',
      'n2',
      'per_idx',
      'next_tick',
      'arm_active_ticks',
      'counts',
      '_reset_arm_lens',
      '_unique_refs',
  )

  def __init__(self, directive: PredicateDirective) -> None:
    self.directive = directive
    self.n1: int = 0
    self.n2: int = 0
    self.per_idx: int = 0
    self.next_tick: int = 0
    self.arm_active_ticks: int = 0
    self.counts: dict[CounterKey, int] = {}
    arms = directive.arms
    reset_arm_lens: list[int] = []
    for r_idx in range(len(directive.resets)):
      prefix_len = 0
      while prefix_len < len(arms) and arms[prefix_len].reset_depth <= r_idx:
        prefix_len += 1
      reset_arm_lens.append(prefix_len)
    self._reset_arm_lens: tuple[int, ...] = tuple(reset_arm_lens)
    unique_refs: list[ClockRef] = []
    seen: set[ClockRef] = {BASE_CLOCK_REF}
    for ref in directive.predicate.refs():
      if ref not in seen:
        seen.add(ref)
        unique_refs.append(ref)
    self._unique_refs: tuple[ClockRef, ...] = tuple(unique_refs)

  def _apply_reset(self) -> None:
    """Flushes stateful predicate accumulators on an enclosing reset."""
    self.n1 = 0
    self.n2 = 0
    self.per_idx = 0

  def _fail(self, tick: int, detail: str) -> None:
    raise ClockContractError(
        f'Clock contract {self.directive} violated at tick {tick}: {detail}',
        predicate=self.directive.predicate,
        tick=tick,
    )

  def _commit_counters(self, pending_incs: list[CounterKey]) -> None:
    for ckey in set(pending_incs):
      self.counts[ckey] = self.counts.get(ckey, 0) + 1

  def _step_cumulative_lag(
      self,
      tick: int,
      a1: bool,
      a2: bool,
      *,
      p1: ClockRef,
      p2: ClockRef,
      strict: bool,
      bound: int | None,
  ) -> None:
    """Checks cumulative precedence and optional bounded backlog on one tick."""
    if strict and self.n1 < self.n2 + int(a2):
      self._fail(
          tick,
          'strict precedence violated: '
          f'#_{{t-1}}({p1})={self.n1} < #_t({p2})={self.n2 + int(a2)}',
      )
    self.n1 += int(a1)
    self.n2 += int(a2)
    diff = self.n1 - self.n2
    if bound is None:
      if diff < 0:
        self._fail(tick, f'#_t({p1})={self.n1} < #_t({p2})={self.n2}')
    elif diff < 0 or diff > bound:
      self._fail(
          tick,
          f'backlog {diff} outside [0, {bound}] '
          f'(#prod={self.n1}, #cons={self.n2})',
      )

  def step(
      self,
      tick: int,
      lookup: Callable[[int], Any],
      *,
      static_lookup: Callable[[int, int], Any] | None = None,
  ) -> bool:
    """Checks tick `tick`. Returns `False` if any stream is still `Bottom`."""
    arms = self.directive.arms
    pending_incs: list[CounterKey] = []
    arm_bits: list[bool] = []

    def _arms_active(length: int) -> bool | None:
      for idx in range(length):
        if idx < len(arm_bits):
          bit = arm_bits[idx]
        else:
          arm = arms[idx]
          if not is_stream_obj(arm.cond):
            bit = True
          else:
            sel = arm.selector
            raw = _eval_step(
                arm.cond.id,
                tick,
                lookup,
                bool if sel is None else sel,
                static_lookup=static_lookup,
                ckey=('arm', idx) if idx > 0 else None,
                counts=self.counts,
                pending_incs=pending_incs,
            )
            if raw is None:
              return None
            bit = raw
          arm_bits.append(bit)
        if not bit:
          return False
      return True

    rst = False
    for r_idx, (r, arm_len) in enumerate(
        zip(self.directive.resets, self._reset_arm_lens)
    ):
      if arm_len:
        active = _arms_active(arm_len)
        if active is None:
          return False
        if not active:
          continue
      if not is_stream_obj(r):
        if bool(r):
          rst = True
        continue
      bit = _eval_step(
          r.id,
          tick,
          lookup,
          bool,
          static_lookup=static_lookup,
          ckey=('rst', r_idx),
          counts=self.counts,
          pending_incs=pending_incs,
      )
      if bit is None:
        return False
      if bit:
        rst = True

    if arms:
      active = _arms_active(len(arms))
      if active is None:
        return False
      if not active:
        self._commit_counters(pending_incs)
        if rst:
          self._apply_reset()
        return True

    static_idx = self.arm_active_ticks if arms else tick
    ref_vals: dict[ClockRef, bool] = {BASE_CLOCK_REF: True}
    for ref_idx, ref in enumerate(self._unique_refs):
      bit = _eval_clock_ref_at_tick(
          ref,
          ref_idx,
          static_idx,
          lookup,
          static_lookup=static_lookup,
          counts=self.counts,
          pending_incs=pending_incs,
      )
      if bit is None:
        return False
      ref_vals[ref] = bit
    self._commit_counters(pending_incs)
    if arms:
      self.arm_active_ticks += 1
    if rst:
      self._apply_reset()

    pred = self.directive.predicate
    if isinstance(pred, EqPredicate):
      a1, a2 = ref_vals[pred.lhs], ref_vals[pred.rhs]
      if a1 != a2:
        self._fail(tick, f'{pred.lhs}={a1} != {pred.rhs}={a2}')
      return True

    if isinstance(pred, ExclusivePredicate):
      active = [str(c) for c in pred.clocks if ref_vals[c]]
      if len(active) > 1:
        self._fail(tick, f'simultaneously active clocks: {", ".join(active)}')
      return True

    if isinstance(pred, SynchronizablePredicate):
      self._step_cumulative_lag(
          tick,
          ref_vals[pred.producer],
          ref_vals[pred.consumer],
          p1=pred.producer,
          p2=pred.consumer,
          strict=pred.strict,
          bound=pred.bound,
      )
      return True

    if isinstance(pred, PeriodicPredicate):
      at = ref_vals[pred.target]
      a_on = ref_vals[pred.within]
      if not a_on:
        if at:
          self._fail(tick, f'{pred.target}=True while parent clock inactive')
        return True
      expected = pred.word.value_at(self.per_idx)
      self.per_idx += 1
      if at != expected:
        self._fail(
            tick,
            f'expected {pred.target}={expected} at period index '
            f'{self.per_idx - 1}, got {at}',
        )
      return True

    raise TypeError(f'Unknown ClockPredicate type: {type(pred).__name__}.')


class ClockContractObserver:
  """Incremental Stage-2 observer checking unproved `assume.<rel>` directives."""

  def __init__(self, directives: Sequence[PredicateDirective]) -> None:
    self._observers: tuple[_SinglePredicateObserver, ...] = tuple(
        _SinglePredicateObserver(d) for d in directives
    )

  @property
  def watched_stream_ids(self) -> frozenset[int]:
    """Stream IDs whose traces must be tapped during Stage-2 execution."""
    ids: set[int] = set()
    for obs in self._observers:
      for s in iter_directive_streams(obs.directive):
        if is_stream_obj(s):
          ids.add(s.id)
    return frozenset(ids)

  def advance(
      self,
      horizon: int,
      slot_lookup: Callable[[int, int], Any],
      *,
      static_lookup: Callable[[int, int], Any] | None = None,
  ) -> None:
    """Advances every observer as far as defined (non-`Bottom`) up to `horizon`."""
    active = [obs for obs in self._observers if obs.next_tick < horizon]
    while active:
      t = min(obs.next_tick for obs in active)
      next_active: list[_SinglePredicateObserver] = []
      for obs in active:
        if obs.next_tick != t:
          next_active.append(obs)
        elif obs.step(
            t,
            lambda sid, tick=t: slot_lookup(sid, tick),
            static_lookup=static_lookup,
        ):
          obs.next_tick += 1
          if obs.next_tick < horizon:
            next_active.append(obs)
      active = next_active
