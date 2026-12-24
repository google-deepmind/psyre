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
"""Offset fact record and congruence/composition/cycle saturation engine."""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable
import dataclasses
from typing import Any

OffsetGroupKey = tuple[Any, Any, tuple[int, ...]]
OffsetsBySource = dict[OffsetGroupKey, list['OffsetFact']]


@dataclasses.dataclass(frozen=True, slots=True)
class OffsetFact:
  """Exact `stages`-tick shifted offset `source -> target` on `(on, reset_ids)`."""

  source: Any
  target: Any
  stages: int
  on: Any
  reset_ids: tuple[int, ...] = ()


def saturate_offsets(
    offsets: Iterable[OffsetFact],
    *,
    find_raw: Callable[[Any], Any],
    union: Callable[[Any, Any], bool],
    record_offset: Callable[[OffsetFact], bool],
    never_key: Any,
) -> tuple[bool, OffsetsBySource]:
  """Propagates offset congruence, composition, subtraction, and cycles."""
  changed = False
  offset_by_sig: dict[tuple[Any, int, Any, tuple[int, ...]], Any] = {}
  offset_pair_stages: dict[tuple[Any, Any, Any, tuple[int, ...]], int] = {}
  by_src: OffsetsBySource = collections.defaultdict(list)
  min_never_stage: dict[OffsetGroupKey, int] = {}
  new_offsets: list[OffsetFact] = []
  seen_offsets: set[OffsetFact] = set()

  def _note_never(grp: OffsetGroupKey, stages: int) -> None:
    prev_k = min_never_stage.get(grp)
    if prev_k is None or stages < prev_k:
      min_never_stage[grp] = stages

  for fact in list(offsets):
    seen_offsets.add(fact)
    r_src = find_raw(fact.source)
    r_dst = find_raw(fact.target)
    r_on = find_raw(fact.on)
    # Positive-stage self-offset (`offset(a, a, k>=1)`) or empty source/on
    # forces `dst == (f)*` (and `src == (f)*` when `on` itself is `(f)*`).
    if r_src == r_dst or r_src.is_never or r_on.is_never:
      if union(r_dst, never_key):
        changed = True
      if r_on.is_never and union(r_src, never_key):
        changed = True
      continue
    sig = (r_src, fact.stages, r_on, fact.reset_ids)
    prev = offset_by_sig.get(sig)
    if prev is None:
      offset_by_sig[sig] = r_dst
    elif union(prev, r_dst):
      changed = True
    r_dst = find_raw(r_dst)
    grp = (r_src, r_on, fact.reset_ids)
    if r_dst.is_never:
      _note_never(grp, fact.stages)
      if r_on.is_base and not fact.reset_ids and union(r_src, never_key):
        changed = True
      continue
    pair_sig = (r_src, r_dst, r_on, fact.reset_ids)
    prev_st = offset_pair_stages.get(pair_sig)
    if prev_st is not None and prev_st != fact.stages:
      # Distinct positive offsets between the same endpoints collapse `dst` to
      # `(f)*` (preventing unbounded stage growth).
      _note_never(grp, min(prev_st, fact.stages))
      if union(r_dst, never_key):
        changed = True
      continue
    offset_pair_stages[pair_sig] = fact.stages
    by_src[grp].append(fact)

  # Transitive offset composition & shared-source offset subtraction:
  #   offset(a, b, k1) & offset(b, c, k2) => offset(a, c, k1 + k2)
  #   offset(r, a, k1) & offset(r, b, k2) (k2 > k1) => offset(a, b, k2 - k1)
  for (src_key, on_key, r_rst), sibling_facts in by_src.items():
    r_src = find_raw(src_key)
    r_on = find_raw(on_key)
    if r_src.is_never or r_on.is_never:
      continue
    k_never = min_never_stage.get((src_key, on_key, r_rst))
    for fact in sibling_facts:
      if find_raw(fact.target).is_never:
        k_never = (
            fact.stages if k_never is None else min(k_never, fact.stages)
        )
    if k_never is not None:
      for fact in sibling_facts:
        if fact.stages > k_never and union(find_raw(fact.target), never_key):
          changed = True
    for fact1 in sibling_facts:
      r_mid = find_raw(fact1.target)
      if r_mid.is_never or r_src == r_mid:
        continue
      for fact2 in by_src.get((r_mid, r_on, r_rst), ()):
        r_dst = find_raw(fact2.target)
        if r_dst.is_never or r_mid == r_dst:
          continue
        if r_src == r_dst:
          if union(r_src, never_key):
            changed = True
          if union(r_mid, never_key):
            changed = True
          continue
        k_sum = fact1.stages + fact2.stages
        pair_sig = (r_src, r_dst, r_on, r_rst)
        prev_st = offset_pair_stages.get(pair_sig)
        if prev_st is not None:
          if prev_st != k_sum and union(r_dst, never_key):
            changed = True
          continue
        cand = OffsetFact(
            source=r_src,
            target=r_dst,
            stages=k_sum,
            on=r_on,
            reset_ids=r_rst,
        )
        if cand not in seen_offsets:
          offset_pair_stages[pair_sig] = k_sum
          seen_offsets.add(cand)
          new_offsets.append(cand)
    if len(sibling_facts) >= 2:
      for f1 in sibling_facts:
        d1 = find_raw(f1.target)
        if d1.is_never:
          continue
        for f2 in sibling_facts:
          if f2.stages <= f1.stages:
            continue
          d2 = find_raw(f2.target)
          if d1 == d2 or d2.is_never:
            continue
          cand = OffsetFact(
              source=d1,
              target=d2,
              stages=f2.stages - f1.stages,
              on=r_on,
              reset_ids=r_rst,
          )
          if cand not in seen_offsets:
            seen_offsets.add(cand)
            new_offsets.append(cand)

  for cand in new_offsets:
    if record_offset(cand):
      changed = True
  return changed, by_src
