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
"""Periodic fact record and word propagation/derivation engine."""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Mapping
import dataclasses
import itertools
import operator
from typing import Any, TypeVar

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_offsets import OffsetFact
from psyre.clock_predicates import ClockContradictionError
from psyre.periodic_clock import (
    ALWAYS_FALSE,
    ALWAYS_TRUE,
    PeriodicWord,
    delay,
    intersect,
    is_strict_moore,
    max_clock_delay,
    min_causal_shift,
    same_asymptotic_rate,
)

# pylint: enable=g-importing-member,g-multiple-import

_T = TypeVar('_T')


@dataclasses.dataclass(frozen=True, slots=True)
class PeriodicFact:
  """Static periodicity `word` of `target` on `(on, reset_ids)`."""

  target: Any
  word: PeriodicWord
  on: Any
  reset_ids: tuple[int, ...] = ()


def try_periodic(
    fn: Callable[..., _T], *args: Any, default: _T | None = None
) -> _T | None:
  """Runs a `PeriodicWord` operation, returning `default` on budget overflow."""
  try:
    return fn(*args)
  except ValueError:
    return default


def are_periodic_disjoint(w1: PeriodicWord, w2: PeriodicWord) -> bool:
  """True iff `w1` and `w2` are disjoint within the periodic run budget."""
  return try_periodic(intersect, w1, w2) == ALWAYS_FALSE


def _first_true_idx(word: PeriodicWord) -> int | None:
  """Returns the first active index of `word`, or `None` if always False."""
  idx = 0
  for bit, count in itertools.chain(word.prefix, word.period):
    if bit:
      return idx
    idx += count
  return None


def _periodic_sync_bound(
    w1: PeriodicWord, w2: PeriodicWord
) -> tuple[int, bool] | None:
  """Returns `(bound, strict)` if `w1` causally precedes equal-rate `w2`."""
  if same_asymptotic_rate(w1, w2) and min_causal_shift(w1, w2) == 0:
    return max_clock_delay(w1, w2), is_strict_moore(0, w1, 0, w2)
  return None


def _check_base_consistency(
    r_tgt: Any,
    r_on: Any,
    pfact: PeriodicFact,
    per_by_tgt: dict[tuple[Any, Any, tuple[int, ...]], PeriodicWord],
) -> None:
  """Raises `ClockContradictionError` on inconsistent base periodic facts."""
  if r_tgt == r_on and not r_tgt.is_never:
    if (not pfact.reset_ids and not pfact.word.is_all_true) or (
        pfact.reset_ids and not pfact.word.value_at(0)
    ):
      raise ClockContradictionError(
          f'Contradictory periodic constraint: {r_tgt} cannot be '
          f'{pfact.word} relative to itself.'
      )
  if r_tgt.is_never:
    if (not pfact.reset_ids and not pfact.word.is_all_false) or (
        pfact.reset_ids and pfact.word.value_at(0)
    ):
      raise ClockContradictionError(
          'Contradictory periodic constraint: (f)* cannot be '
          f'{pfact.word}.'
      )
  tgt_key = (r_tgt, r_on, pfact.reset_ids)
  prev_w = per_by_tgt.get(tgt_key)
  if prev_w is not None and (
      prev_w.value_at(0) != pfact.word.value_at(0)
      if pfact.reset_ids
      else prev_w != pfact.word
  ):
    raise ClockContradictionError(
        f'Contradictory periodic constraints on {r_tgt}: '
        f'{prev_w} vs {pfact.word}.'
    )
  per_by_tgt[tgt_key] = pfact.word


def saturate_periodics(
    offsets: Iterable[OffsetFact],
    periodics: Iterable[PeriodicFact],
    by_src: Mapping[tuple[Any, Any, tuple[int, ...]], list[OffsetFact]],
    *,
    find_raw: Callable[[Any], Any],
    union: Callable[[Any, Any], bool],
    add_subclock: Callable[[Any, Any], bool],
    add_synchronizable: Callable[..., bool],
    record_offset: Callable[[OffsetFact], bool],
    record_periodic: Callable[[PeriodicFact], bool],
    clock_sort_key_fn: Callable[[Any], tuple[Any, ...]],
) -> bool:
  """Propagates periodic congruence, shift/chaining, and pairwise bounds."""
  changed = False
  # `offset(on, dst, k, on=on, rst)` => `periodic(dst, f^k(t)*, on=on, rst)`.
  for ofact in list(offsets):
    r_src = find_raw(ofact.source)
    r_tgt = find_raw(ofact.target)
    r_on = find_raw(ofact.on)
    if r_src == r_on and ofact.stages >= 1:
      cand_delay = PeriodicFact(
          target=r_tgt,
          word=delay(ofact.stages),
          on=r_on,
          reset_ids=ofact.reset_ids,
      )
      if record_periodic(cand_delay):
        changed = True

  per_by_sig: dict[tuple[PeriodicWord, Any, tuple[int, ...]], Any] = {}
  per_by_tgt: dict[tuple[Any, Any, tuple[int, ...]], PeriodicWord] = {}
  per_by_ctx: dict[
      tuple[Any, tuple[int, ...]], list[tuple[Any, PeriodicWord]]
  ] = collections.defaultdict(list)
  seen_periodics: set[PeriodicFact] = set()
  new_periodics: list[PeriodicFact] = []

  for pfact in list(periodics):
    seen_periodics.add(pfact)
    r_tgt = find_raw(pfact.target)
    r_on = find_raw(pfact.on)
    if r_on.is_never:
      continue
    if r_on.is_base:
      _check_base_consistency(r_tgt, r_on, pfact, per_by_tgt)
    psig = (pfact.word, r_on, pfact.reset_ids)
    prev = per_by_sig.get(psig)
    if prev is None:
      per_by_sig[psig] = r_tgt
    elif union(prev, r_tgt):
      changed = True
    r_tgt = find_raw(r_tgt)
    per_by_ctx[(r_on, pfact.reset_ids)].append((r_tgt, pfact.word))
    if r_tgt.is_never:
      continue
    # Propagate `periodic(src, w, on=e)` across `offset(src, dst, k, on=e)`.
    for ofact in by_src.get((r_tgt, r_on, pfact.reset_ids), ()):
      r_dst = find_raw(ofact.target)
      if r_dst.is_never or r_dst == r_tgt:
        continue
      cand_p = PeriodicFact(
          target=r_dst,
          word=pfact.word.prepend_false(ofact.stages),
          on=r_on,
          reset_ids=pfact.reset_ids,
      )
      if cand_p not in seen_periodics:
        seen_periodics.add(cand_p)
        new_periodics.append(cand_p)

  # Compose chained periodics: `periodic(c1, w1, on=e, rst)` and
  # `periodic(c2, w2, on=c1, rst)` => `periodic(c2, w1 >> w2, on=e, rst)`.
  for (r_on, ctx_rst), entries in list(per_by_ctx.items()):
    for r_tgt, w1 in entries:
      if r_tgt == r_on:
        continue
      for inner_tgt, w2 in per_by_ctx.get((r_tgt, ctx_rst), ()):
        if inner_tgt == r_tgt or inner_tgt == r_on:
          continue
        flat_w = try_periodic(operator.rshift, w1, w2)
        if flat_w is None:
          continue
        cand_flat = PeriodicFact(
            target=inner_tgt,
            word=flat_w,
            on=r_on,
            reset_ids=ctx_rst,
        )
        if cand_flat not in seen_periodics:
          seen_periodics.add(cand_flat)
          new_periodics.append(cand_flat)
  for cand_p in new_periodics:
    if record_periodic(cand_p):
      changed = True

  # Derive causal / buffer / offset / inclusion facts between periodic clocks
  # sharing `(on, reset_ids)`.
  for (ctx_on, ctx_rst), entries in per_by_ctx.items():
    items = sorted(
        {(ctx_on, ALWAYS_TRUE), *entries},
        key=lambda item: (
            clock_sort_key_fn(item[0]),
            item[1].prefix,
            item[1].period,
        ),
    )
    for c1, w1 in items:
      ft1 = _first_true_idx(w1)
      for c2, w2 in items:
        if c1 == c2:
          continue
        if are_periodic_disjoint(w1, w2.negate()) and add_subclock(c1, c2):
          changed = True
        if w1 == ALWAYS_FALSE or w2 == ALWAYS_FALSE:
          continue
        bound_info = try_periodic(_periodic_sync_bound, w1, w2)
        if bound_info is None:
          continue
        ft2 = _first_true_idx(w2)
        if (
            ft1 is not None
            and ft2 is not None
            and ft2 > ft1
            and w1.prepend_false(ft2 - ft1) == w2
        ):
          of_cand = OffsetFact(
              source=c1,
              target=c2,
              stages=ft2 - ft1,
              on=ctx_on,
              reset_ids=ctx_rst,
          )
          if record_offset(of_cand):
            changed = True
        cap, strict = bound_info
        if add_synchronizable(
            c1, c2, bound=cap, strict=strict, reset_ids=ctx_rst
        ):
          changed = True
  return changed
