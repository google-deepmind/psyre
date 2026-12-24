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
"""Reset-scoped two-phase difference-constraint closure engine."""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Mapping
from typing import Any

# pylint: disable=g-importing-member
from psyre.clock_predicates import ClockContradictionError

# pylint: enable=g-importing-member

DistTable = dict[Any, dict[Any, int]]
DistByReset = dict[tuple[int, ...], DistTable]


def _put_ns(
    ns: DistTable,
    in_adj: dict[Any, set[Any]],
    u: Any,
    v: Any,
    w: int,
    touched: set[Any] | None = None,
) -> bool:
  """Tightens non-strict edge `u -> v <= w`, returning True if improved."""
  if u == v and w >= 0:
    return False
  row = ns.setdefault(u, {})
  prev = row.get(v)
  if prev is not None and w >= prev:
    return False
  row[v] = w
  in_adj.setdefault(v, set()).add(u)
  if touched is not None:
    touched.add(u)
    touched.add(v)
  return True


def _floyd_warshall(
    ns: DistTable,
    in_adj: dict[Any, set[Any]],
    pivots: Iterable[Any],
) -> None:
  """Runs sparse associative Floyd-Warshall over `pivots` in-place."""
  for k in pivots:
    ns_k = ns.get(k)
    in_k = in_adj.get(k)
    if not ns_k or not in_k:
      continue
    ns_k_items = list(ns_k.items())
    for u in list(in_k):
      ns_u = ns[u]
      w1 = ns_u[k]
      for v, w2 in ns_k_items:
        cand = w1 + w2
        prev = ns_u.get(v)
        if prev is None:
          ns_u[v] = cand
          in_adj.setdefault(v, set()).add(u)
        elif cand < prev:
          ns_u[v] = cand


def _check_negative_cycles(ns: DistTable) -> None:
  for u, ns_u in ns.items():
    if (w := ns_u.get(u, 0)) < 0:
      raise ClockContradictionError(
          f'Contradictory cumulative clock constraints involving {u} '
          f'(cycle weight {w} < 0).'
      )


def _relax(dst_map: dict[Any, int], w1: int, nbrs: Mapping[Any, int]) -> None:
  for v, w2 in nbrs.items():
    cand = w1 + w2
    if cand < dst_map.get(v, cand + 1):
      dst_map[v] = cand


def _merge_antisymmetric(
    ns: DistTable, union: Callable[[Any, Any], bool]
) -> bool:
  """Merges pairs with `ns[u][v] <= 0` and `ns[v][u] <= 0`."""
  merged = False
  for u in list(ns):
    for v, w_uv in list(ns[u].items()):
      if u != v and w_uv <= 0 and ns.get(v, {}).get(u, 1) <= 0:
        if union(u, v):
          merged = True
  return merged


def _close_strict_phase(
    ns: DistTable,
    in_adj: Mapping[Any, set[Any]],
    st0: DistTable,
    *,
    union: Callable[[Any, Any], bool],
    never_key: Any,
) -> tuple[DistTable, bool]:
  """Order-independent strict closure `st*(u, v) = min(ns_0+ + st0 + ns_0)`."""
  if not st0:
    return {}, False
  st_mid: dict[Any, dict[Any, int]] = collections.defaultdict(dict)
  for x, st_x in st0.items():
    _relax(st_mid[x], 0, st_x)
    for u in in_adj.get(x, ()):
      _relax(st_mid[u], max(0, ns[u][x]), st_x)

  st: dict[Any, dict[Any, int]] = collections.defaultdict(dict)
  for u, mid_u in st_mid.items():
    st_u = st[u]
    for y, w1 in mid_u.items():
      if w1 < st_u.get(y, w1 + 1):
        st_u[y] = w1
      if ns_y := ns.get(y):
        _relax(st_u, w1, ns_y)

  merged = False
  for u, st_u in st.items():
    for v, w_uv in st_u.items():
      if w_uv < 0:
        raise ClockContradictionError(
            f'Contradictory strict clock constraint {u} -> {v} '
            f'(weight {w_uv} < 0 impossible at tick 0).'
        )
    if st_u.get(u, 1) <= 0 and not u.is_never and union(u, never_key):
      merged = True
  return dict(st), merged


def close_diff_graph(
    subclocks: Iterable[tuple[Any, Any]],
    raw_ns_by_rst: Mapping[tuple[int, ...], Mapping[tuple[Any, Any], int]],
    raw_st_by_rst: Mapping[tuple[int, ...], Mapping[tuple[Any, Any], int]],
    *,
    find_raw: Callable[[Any], Any],
    union: Callable[[Any, Any], bool],
    base_key: Any,
    never_key: Any,
) -> tuple[DistByReset, DistByReset, bool]:
  """Computes deterministic all-pairs difference bounds per reset scope.

  Pre-closes the shared global `subclock` graph once and updates each reset
  scope incrementally using only the endpoints of newly added or tightened
  edges as Floyd-Warshall pivots.

  Args:
    subclocks: Global `(sub, sup)` inclusion edges shared across all scopes.
    raw_ns_by_rst: Non-strict raw difference edges keyed by reset tuple.
    raw_st_by_rst: Strict raw difference edges keyed by reset tuple.
    find_raw: Union-find representative lookup for registered clock keys.
    union: Union-find merge callback returning True when two classes merge.
    base_key: Canonical root `base` clock key.
    never_key: Canonical empty `(f)*` clock key.

  Returns:
    `(dist_ns_by_rst, dist_st_by_rst, merged)` closed distance tables and
    whether any equivalence classes merged.
  """
  base_ns: DistTable = {}
  base_in_adj: dict[Any, set[Any]] = {}
  _put_ns(base_ns, base_in_adj, base_key, never_key, -1)
  for sub, sup in subclocks:
    _put_ns(base_ns, base_in_adj, find_raw(sup), find_raw(sub), 0)
  base_nodes = set(base_ns) | set(base_in_adj)
  for u in list(base_nodes):
    if not u.is_never:
      _put_ns(base_ns, base_in_adj, u, never_key, 0)
    if not u.is_base:
      _put_ns(base_ns, base_in_adj, base_key, u, 0)
  base_nodes = set(base_ns) | set(base_in_adj)
  _floyd_warshall(
      base_ns, base_in_adj, [k for k in base_ns if k in base_in_adj]
  )
  _check_negative_cycles(base_ns)

  merged = _merge_antisymmetric(base_ns, union)
  scopes = sorted(set(raw_ns_by_rst) | set(raw_st_by_rst) | {()})
  dist_ns_by_rst: DistByReset = {}
  dist_st_by_rst: DistByReset = {}

  def _note_edge(
      ns: DistTable,
      in_adj: dict[Any, set[Any]],
      touched: set[Any],
      new_nodes: set[Any],
      u: Any,
      v: Any,
      w: int,
  ) -> tuple[Any, Any]:
    ru, rv = find_raw(u), find_raw(v)
    if ru not in base_nodes:
      new_nodes.add(ru)
    if rv not in base_nodes:
      new_nodes.add(rv)
    _put_ns(ns, in_adj, ru, rv, w, touched)
    return ru, rv

  for rst in scopes:
    raw_ns = raw_ns_by_rst.get(rst, {})
    raw_st = raw_st_by_rst.get(rst, {})
    if not raw_ns and not raw_st:
      dist_ns_by_rst[rst] = base_ns
      dist_st_by_rst[rst] = {}
      continue

    ns: DistTable = {u: dict(nbrs) for u, nbrs in base_ns.items()}
    in_adj: dict[Any, set[Any]] = {
        v: set(srcs) for v, srcs in base_in_adj.items()
    }
    st0: DistTable = {}
    touched: set[Any] = set()
    new_nodes: set[Any] = set()

    for (u, v), w in raw_ns.items():
      _note_edge(ns, in_adj, touched, new_nodes, u, v, w)
    for (u, v), w in raw_st.items():
      ru, rv = _note_edge(ns, in_adj, touched, new_nodes, u, v, w)
      st_row = st0.setdefault(ru, {})
      prev = st_row.get(rv)
      if prev is None or w < prev:
        st_row[rv] = w
    for u in new_nodes:
      if not u.is_never:
        _put_ns(ns, in_adj, u, never_key, 0, touched)
      if not u.is_base:
        _put_ns(ns, in_adj, base_key, u, 0, touched)

    if touched:
      pivots = [k for k in touched if k in in_adj and k in ns]
      _floyd_warshall(ns, in_adj, pivots)
      _check_negative_cycles(ns)

    st, st_merged = _close_strict_phase(
        ns, in_adj, st0, union=union, never_key=never_key
    )
    if st_merged:
      merged = True
    if touched and _merge_antisymmetric(ns, union):
      merged = True
    dist_ns_by_rst[rst] = ns
    dist_st_by_rst[rst] = st

  return dist_ns_by_rst, dist_st_by_rst, merged
