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
"""Automatic IR relational clock-fact extraction (`extract_graph_facts`).

Walks a finalized Psyre `Graph` in producer-before-consumer causal order and
populates a `ClockFacts` database with offsets from `shift`/`shift_reg` and
`fby(False, c)`, subclocks/partitions from `when`/`whennot`/`buffer`/`merge`,
boolean equivalences/inclusions/periodics from `~`/`&`/`|` and constant-branch
boolean `merge`, discrete `==` mutual exclusions, and periodic words from
boolean `StaticSequence` streams.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Sequence
import enum
from typing import Any, Literal

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_facts import (
    ClockFacts,
    ClockKey,
    NEVER_CLOCK_KEY,
    StepKey,
)
from psyre.clock_periodics import try_periodic
from psyre.common import MergeSelector
from psyre.graph import Graph, Node
from psyre.payload import is_nan_scalar, is_stream_obj
from psyre.periodic_clock import PeriodicWord, intersect, union
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

_HASHABLE_EQ_TYPES = (
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    enum.Enum,
    type(None),
)
_PendingShift = tuple[ClockKey, ClockKey, int, ClockKey, tuple[int, ...]]
_PendingBoolOp = tuple[
    Literal['not', 'and', 'or'],
    Stream,
    Stream | None,
    Stream,
    ClockKey,
    tuple[int, ...],
]


def _bool_step(stream: Stream, *, negated: bool = False) -> StepKey:
  return StepKey.bool_step(
      stream.id, negated=negated, label=stream.name or f's{stream.id}'
  )


def _unwrap_reset_id(graph: Graph, stream: Stream) -> int:
  """Unwraps `lower_resets` synthetic origins to a canonical reset stream ID."""
  curr = graph.resolve_stream(stream)
  seen: set[int] = set()
  while curr.id not in seen:
    seen.add(curr.id)
    prod = graph.producer(curr)
    if prod is None or not prod.is_lowered_synth or prod.lowered_origin is None:
      return curr.id
    curr = graph.resolve_stream(prod.lowered_origin)
  return curr.id


def resolve_reset_ids(graph: Graph, resets: Sequence[Any]) -> tuple[int, ...]:
  """Returns canonical non-const-false reset stream IDs from `resets`."""
  return tuple(
      _unwrap_reset_id(graph, r)
      for r in resets
      if is_stream_obj(r) and not graph.is_const_false_reset(r)
  )


def static_bool_periodic_word(stream: Stream) -> PeriodicWord | None:
  """Extracts a `PeriodicWord` from a boolean `StaticSequence`, or `None`."""
  if not stream.static:
    return None
  seq = stream.static_sequence
  if seq is None or not seq.is_bool():
    return None
  try:
    return PeriodicWord.from_static_sequence(seq)
  except (TypeError, ValueError):
    return None


def _causal_extraction_order(graph: Graph) -> list[Node]:
  """Orders `graph.nodes` producer-before-consumer for fact extraction."""
  nodes = graph.nodes
  n = len(nodes)
  if n <= 1:
    return list(nodes)
  node_idx = {node.id: i for i, node in enumerate(nodes)}
  all_succs: list[list[int]] = [[] for _ in range(n)]
  inst_succs: list[list[int]] = [[] for _ in range(n)]
  all_deg = [0] * n
  inst_deg = [0] * n

  def _add_edges(
      idx: int,
      node_id: int,
      streams: Iterable[Stream],
      succs: list[list[int]],
      deg: list[int],
  ) -> None:
    seen: set[int] = set()
    for s in streams:
      prod = graph.producer(graph.resolve_stream(s))
      if prod is not None and prod.id in node_idx and prod.id != node_id:
        p_idx = node_idx[prod.id]
        if p_idx not in seen:
          seen.add(p_idx)
          succs[p_idx].append(idx)
          deg[idx] += 1

  for idx, node in enumerate(nodes):
    _add_edges(idx, node.id, (*node.inputs, *node.resets), all_succs, all_deg)
    _add_edges(
        idx,
        node.id,
        node.instantaneous_input_streams(graph.domain),
        inst_succs,
        inst_deg,
    )

  ready_all = collections.deque(i for i in range(n) if all_deg[i] == 0)
  ready_inst = collections.deque(
      i for i in range(n) if inst_deg[i] == 0 and all_deg[i] > 0
  )
  visited = [False] * n
  order: list[Node] = []
  scan = 0
  while len(order) < n:
    curr: int | None = None
    for q in (ready_all, ready_inst):
      while q:
        cand = q.popleft()
        if not visited[cand]:
          curr = cand
          break
      if curr is not None:
        break
    if curr is None:
      while visited[scan]:
        scan += 1
      curr = scan
    visited[curr] = True
    order.append(nodes[curr])
    for nxt in all_succs[curr]:
      all_deg[nxt] -= 1
      if all_deg[nxt] == 0 and not visited[nxt]:
        ready_all.append(nxt)
    for nxt in inst_succs[curr]:
      inst_deg[nxt] -= 1
      if inst_deg[nxt] == 0 and all_deg[nxt] > 0 and not visited[nxt]:
        ready_inst.append(nxt)
  return order


class _GraphFactExtractor:
  """Per-op stateful extractor feeding a `ClockFacts` database."""

  def __init__(
      self,
      graph: Graph,
      stream_clock_key: Callable[[Stream], ClockKey],
      node_clock_key: Callable[[Node], ClockKey],
      db: ClockFacts,
  ) -> None:
    self.graph = graph
    self._stream_clock_key = stream_clock_key
    self._node_clock_key = node_clock_key
    self.db = db
    self._eq_preds: dict[tuple[int, ClockKey], dict[Any, Stream]] = (
        collections.defaultdict(dict)
    )
    self._pending_shifts: list[_PendingShift] = []
    self._pending_bool_ops: list[_PendingBoolOp] = []

  def _sck(self, s: Stream) -> ClockKey:
    return self._stream_clock_key(self.graph.resolve_stream(s))

  def _eff_ck(self, s: Stream, fallback: ClockKey) -> ClockKey:
    rs = self.graph.resolve_stream(s)
    return fallback if self.graph.is_polymorphic_static(rs) else self._sck(rs)

  def _bool_clk(self, s: Stream, *, negated: bool = False) -> ClockKey:
    rs = self.graph.resolve_stream(s)
    return self._sck(rs).on(_bool_step(rs, negated=negated))

  def _bool_clk_on(
      self, s: Stream, on_ck: ClockKey, *, negated: bool = False
  ) -> ClockKey:
    rs = self.graph.resolve_stream(s)
    base = on_ck if self.graph.is_polymorphic_static(rs) else self._sck(rs)
    cb = self.graph.const_bool(rs)
    if cb is not None:
      active = (not cb) if negated else cb
      return base if active else NEVER_CLOCK_KEY
    return base.on(_bool_step(rs, negated=negated))

  def _record_bool_periodic(
      self,
      stream: Stream,
      word: PeriodicWord,
      on_ck: ClockKey,
      rst_ids: tuple[int, ...] = (),
      *,
      include_negated: bool = False,
  ) -> None:
    """Records `word` (and optionally its negation) for boolean `stream`."""
    self.db.add_periodic(
        self._bool_clk(stream), word, on=on_ck, reset_ids=rst_ids
    )
    if include_negated:
      self.db.add_periodic(
          self._bool_clk(stream, negated=True),
          word.negate(),
          on=on_ck,
          reset_ids=rst_ids,
      )

  def _record_static_selector_periodic(
      self, sel: Stream, on_ck: ClockKey, rst_ids: tuple[int, ...] = ()
  ) -> None:
    """Records periodicity for a producer-free static boolean selector."""
    if on_ck.is_never:
      return
    rs = self.graph.resolve_stream(sel)
    if rs.static and self.graph.producer(rs) is None:
      if (
          self.graph.is_polymorphic_static(rs)
          and rst_ids
          and not rs.is_one_periodic
      ):
        return
      w = static_bool_periodic_word(rs)
      if w is not None:
        self.db.add_periodic(on_ck.on(_bool_step(rs)), w, on=on_ck)
        self.db.add_periodic(
            on_ck.on(_bool_step(rs, negated=True)), w.negate(), on=on_ck
        )

  def _record_bool_selector(
      self, sel: Stream, parent_ck: ClockKey, rst_ids: tuple[int, ...]
  ) -> None:
    if not self.graph.is_bool_stream(sel):
      return
    sel_ck = self._eff_ck(sel, parent_ck)
    self.db.add_partition(
        sel_ck,
        sel_ck.on(_bool_step(sel)),
        sel_ck.on(_bool_step(sel, negated=True)),
    )
    self._record_static_selector_periodic(sel, sel_ck, rst_ids)

  def _lookup_bool_word(
      self, s: Stream, on_ck: ClockKey, rst_ids: tuple[int, ...]
  ) -> PeriodicWord | None:
    rs = self.graph.resolve_stream(s)
    if self.graph.is_polymorphic_static(rs):
      if rst_ids and not rs.is_one_periodic:
        return None
      return static_bool_periodic_word(rs)
    pf = self.db.get_periodic(self._bool_clk(rs), on=on_ck, reset_ids=rst_ids)
    return None if pf is None else pf.word

  def _handle_shift(
      self,
      node: Node,
      out_ck: ClockKey,
      exec_ck: ClockKey,
      rst_ids: tuple[int, ...],
  ) -> None:
    """Extracts equality or (deferred) offset facts for a shift node."""
    stages = int(node.kwargs.get('stages', 1))
    if len(node.inputs) >= 2:
      pres = self.graph.resolve_stream(node.inputs[1])
      if self._eff_ck(pres, exec_ck) != exec_ck:
        return
      in_ck = self._bool_clk_on(pres, exec_ck)
      self._record_static_selector_periodic(pres, exec_ck, rst_ids)
    else:
      in_ck = self._eff_ck(node.inputs[0], exec_ck)
    if stages == 0:
      self.db.add_eq(in_ck, out_ck)
    elif exec_ck != out_ck and in_ck != out_ck:
      # Only emit `add_offset` (which implies `in_ck <= exec_ck`) once
      # containment holds, so ill-clocked shifts are still rejected upstream.
      if exec_ck.is_structural_prefix_of(
          in_ck
      ) and exec_ck.is_structural_prefix_of(out_ck):
        self.db.add_offset(in_ck, out_ck, stages, on=exec_ck, reset_ids=rst_ids)
      else:
        self._pending_shifts.append((in_ck, out_ck, stages, exec_ck, rst_ids))

  def _handle_when(
      self,
      node: Node,
      out_ck: ClockKey,
      exec_ck: ClockKey,
      rst_ids: tuple[int, ...],
  ) -> None:
    sel = self.graph.resolve_stream(node.inputs[0])
    data = self.graph.resolve_stream(node.inputs[1])
    self.db.add_subclock(out_ck, self._eff_ck(data, exec_ck))
    self._record_bool_selector(sel, exec_ck, rst_ids)

  def _handle_fby(
      self,
      node: Node,
      out: Stream,
      out_ck: ClockKey,
      rst_ids: tuple[int, ...],
  ) -> None:
    """Extracts offset facts for `fby(False, tail, n)` boolean delays."""
    init_s = self.graph.resolve_stream(node.inputs[0])
    tail_s = self.graph.resolve_stream(node.inputs[1])
    n_stages = int(node.kwargs.get('n', 1))
    if not self.graph.is_bool_stream(init_s):
      return
    init_bool = self.graph.const_bool(init_s)
    if (
        init_bool is not None
        and not init_bool
        and n_stages >= 1
        and self._eff_ck(tail_s, out_ck) == out_ck
    ):
      self.db.add_offset(
          self._bool_clk_on(tail_s, out_ck),
          self._bool_clk(out),
          n_stages,
          on=out_ck,
          reset_ids=rst_ids,
      )
      self._record_static_selector_periodic(tail_s, out_ck, rst_ids)

  def _link_bool_alias(
      self,
      inp: Stream,
      out: Stream,
      out_ck: ClockKey,
      rst_ids: tuple[int, ...],
      *,
      negated: bool,
  ) -> None:
    """Equates `out` (and its negation) with `inp` (or `~inp`) on `out_ck`."""
    in_pos = self._bool_clk_on(inp, out_ck)
    in_neg = self._bool_clk_on(inp, out_ck, negated=True)
    if negated:
      self.db.add_eq(self._bool_clk(out), in_neg)
      self.db.add_eq(self._bool_clk(out, negated=True), in_pos)
      self._pending_bool_ops.append(('not', inp, None, out, out_ck, rst_ids))
    else:
      self.db.add_eq(self._bool_clk(out), in_pos)
      self.db.add_eq(self._bool_clk(out, negated=True), in_neg)
    self.db.add_partition(out_ck, in_pos, in_neg)
    self._record_static_selector_periodic(inp, out_ck, rst_ids)

  def _handle_invert(
      self,
      node: Node,
      out: Stream,
      out_ck: ClockKey,
      rst_ids: tuple[int, ...],
  ) -> None:
    """Links a boolean `~inp` stream to its negated input clock."""
    inp = self.graph.resolve_stream(node.inputs[0])
    if (
        self.graph.is_bool_stream(inp)
        and self._eff_ck(inp, out_ck) == out_ck
    ):
      self._link_bool_alias(inp, out, out_ck, rst_ids, negated=True)

  def _handle_merge(
      self,
      node: Node,
      out: Stream,
      out_ck: ClockKey,
      exec_ck: ClockKey,
      rst_ids: tuple[int, ...],
  ) -> None:
    """Extracts selector partitions and constant-branch boolean `merge` facts."""
    sel = self.graph.resolve_stream(node.inputs[0])
    self._record_bool_selector(sel, exec_ck, rst_ids)
    # Match Layer-1 boolean indicator `merge` unwrapping in
    # `Graph.resolve_clock_selector_step`.
    if len(node.inputs) != 3 or not self.graph.is_bool_stream(out):
      return
    lookup = node.kwargs.get('lookup')
    if (
        not isinstance(lookup, MergeSelector)
        or not lookup.is_boolean
        or not self.graph.is_bool_stream(sel)
        or self._eff_ck(sel, out_ck) != out_ck
    ):
      return
    bt_val = self.graph.const_bool(node.inputs[1])
    bf_val = self.graph.const_bool(node.inputs[2])
    if bt_val is None or bf_val is None:
      return
    if bt_val == bf_val:
      pos, neg = (
          (out_ck, NEVER_CLOCK_KEY) if bt_val else (NEVER_CLOCK_KEY, out_ck)
      )
      self.db.add_eq(self._bool_clk(out), pos)
      self.db.add_eq(self._bool_clk(out, negated=True), neg)
      return
    self._link_bool_alias(sel, out, out_ck, rst_ids, negated=not bt_val)

  def _handle_bool_binop(
      self,
      node: Node,
      out: Stream,
      out_ck: ClockKey,
      rst_ids: tuple[int, ...],
  ) -> None:
    """Extracts inclusion and deferred periodic facts for boolean `&`/`|`."""
    is_and = node.op in ('__and__', '__rand__')
    a = self.graph.resolve_stream(node.inputs[0])
    b = self.graph.resolve_stream(node.inputs[1])
    if not (
        self.graph.is_bool_stream(a)
        and self.graph.is_bool_stream(b)
        and self._eff_ck(a, out_ck) == out_ck
        and self._eff_ck(b, out_ck) == out_ck
    ):
      return
    out_b = self._bool_clk(out)
    a_b = self._bool_clk_on(a, out_ck)
    b_b = self._bool_clk_on(b, out_ck)
    if is_and:
      self.db.add_subclock(out_b, a_b)
      self.db.add_subclock(out_b, b_b)
    else:
      self.db.add_subclock(a_b, out_b)
      self.db.add_subclock(b_b, out_b)
    self._record_static_selector_periodic(a, out_ck, rst_ids)
    self._record_static_selector_periodic(b, out_ck, rst_ids)
    self._pending_bool_ops.append(
        ('and' if is_and else 'or', a, b, out, out_ck, rst_ids)
    )

  def _handle_eq(self, node: Node, out: Stream, out_ck: ClockKey) -> None:
    """Records mutual exclusion/equality across `src == const` comparisons."""
    a = self.graph.resolve_stream(node.inputs[0])
    b = self.graph.resolve_stream(node.inputs[1])
    a_ok, a_val = self.graph.const_value(a)
    b_ok, b_val = self.graph.const_value(b)
    src_s, const_s, const_val = (
        (a, b, b_val)
        if (b_ok and not a_ok)
        else ((b, a, a_val) if (a_ok and not b_ok) else (None, None, None))
    )
    if (
        src_s is None
        or const_s is None
        or self.graph.is_polymorphic_static(src_s)
        or self._eff_ck(src_s, out_ck) != out_ck
        or self._eff_ck(const_s, out_ck) != out_ck
        or not isinstance(const_val, _HASHABLE_EQ_TYPES)
        or is_nan_scalar(const_val)
    ):
      return
    prev_map = self._eq_preds[(src_s.id, out_ck)]
    for other_val, other_s in prev_map.items():
      if other_val != const_val:
        self.db.add_exclusive(self._bool_clk(out), self._bool_clk(other_s))
      else:
        self.db.add_eq(self._bool_clk(out), self._bool_clk(other_s))
    prev_map.setdefault(const_val, out)

  def _drain_pending(self) -> None:
    """Saturates `db` and resolves deferred shifts and boolean periodics."""
    while True:
      self.db.saturate()
      added = False
      remaining_shifts: list[_PendingShift] = []
      for entry in self._pending_shifts:
        in_ck, out_ck, stages, exec_ck, rst_ids = entry
        if self.db.is_subclock(in_ck, exec_ck) and self.db.is_subclock(
            out_ck, exec_ck
        ):
          self.db.add_offset(
              in_ck, out_ck, stages, on=exec_ck, reset_ids=rst_ids
          )
          added = True
        else:
          remaining_shifts.append(entry)
      self._pending_shifts = remaining_shifts

      remaining_ops: list[_PendingBoolOp] = []
      for entry in self._pending_bool_ops:
        kind, a, b, out, out_ck, rst_ids = entry
        wa = self._lookup_bool_word(a, out_ck, rst_ids)
        if wa is None:
          remaining_ops.append(entry)
          continue
        if kind == 'not':
          combined: PeriodicWord | None = wa.negate()
        else:
          assert b is not None
          wb = self._lookup_bool_word(b, out_ck, rst_ids)
          if wb is None:
            remaining_ops.append(entry)
            continue
          combined = try_periodic(intersect if kind == 'and' else union, wa, wb)
        if combined is not None and (
            self.db.get_periodic(
                self._bool_clk(out),
                on=out_ck,
                reset_ids=rst_ids,
                word=combined,
            )
            is None
        ):
          self._record_bool_periodic(
              out,
              combined,
              out_ck,
              rst_ids,
              include_negated=(kind != 'not'),
          )
          added = True
      self._pending_bool_ops = remaining_ops
      if not added:
        break

  def run(self) -> ClockFacts:
    """Extracts facts from `self.graph`, saturates `self.db`, and returns it."""
    # 1. Non-polymorphic static boolean streams directly in `graph.streams`.
    for s in self.graph.streams:
      rs = self.graph.resolve_stream(s)
      if rs.static and not self.graph.is_polymorphic_static(rs):
        w = static_bool_periodic_word(rs)
        if w is not None:
          self._record_bool_periodic(rs, w, self._sck(rs), include_negated=True)

    # 2. Walk nodes in producer-before-consumer causal order.
    for node in _causal_extraction_order(self.graph):
      out = self.graph.resolve_stream(node.output)
      out_ck = self._sck(out)
      exec_ck = self._node_clock_key(node)
      rst_ids = resolve_reset_ids(self.graph, node.resets)
      op = node.builtin_op()

      if node.is_static_stream():
        src = self.graph.static_source(out)
        w = static_bool_periodic_word(src) if src is not None else None
        if w is not None:
          self._record_bool_periodic(
              out, w, out_ck, rst_ids, include_negated=True
          )
      elif op in ('shift', 'shift_reg') and node.inputs:
        self._handle_shift(node, out_ck, exec_ck, rst_ids)
      elif op in ('when', 'whennot') and len(node.inputs) >= 2:
        self._handle_when(node, out_ck, exec_ck, rst_ids)
      elif op == 'buffer' and len(node.inputs) >= 3:
        for p_idx in (1, 2):
          self._record_bool_selector(
              self.graph.resolve_stream(node.inputs[p_idx]), exec_ck, rst_ids
          )
      elif op == 'merge' and len(node.inputs) >= 2:
        self._handle_merge(node, out, out_ck, exec_ck, rst_ids)
      elif op == 'fby' and len(node.inputs) >= 2:
        self._handle_fby(node, out, out_ck, rst_ids)
      elif node.is_stream_op('__invert__') and len(node.inputs) == 1:
        self._handle_invert(node, out, out_ck, rst_ids)
      elif (
          node.is_stream_op('__and__', '__rand__', '__or__', '__ror__')
          and len(node.inputs) == 2
      ):
        self._handle_bool_binop(node, out, out_ck, rst_ids)
      elif (
          node.is_stream_op('__eq__')
          and len(node.inputs) == 2
          and self.graph.is_bool_stream(out)
      ):
        self._handle_eq(node, out, out_ck)

    # 3. Polymorphic static boolean selectors referenced in Layer-1 clock steps.
    for node in self.graph.nodes:
      ck = self._sck(node.output)
      if ck.is_never or not ck.steps:
        continue
      rst_ids = resolve_reset_ids(self.graph, node.resets)
      for idx, step in enumerate(ck.steps):
        if step.is_presence or not step.selector.is_boolean:
          continue
        sel_s = self.graph.resolve_stream_id(step.selector_id)
        if sel_s is not None and self.graph.is_polymorphic_static(sel_s):
          self._record_static_selector_periodic(
              sel_s, ClockKey(root=ck.root, steps=ck.steps[:idx]), rst_ids
          )

    self._drain_pending()
    return self.db


def extract_graph_facts(
    graph: Graph,
    stream_clock_key: Callable[[Stream], ClockKey],
    node_clock_key: Callable[[Node], ClockKey],
    *,
    facts: ClockFacts | None = None,
) -> ClockFacts:
  """Extracts automatic Layer-2 relational facts from a finalized `Graph`."""
  db = ClockFacts() if facts is None else facts
  return _GraphFactExtractor(graph, stream_clock_key, node_clock_key, db).run()
