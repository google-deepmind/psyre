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
"""Whole-program instantaneous causality analysis for Psyre dataflow Graphs.

Verifies that every feedback loop contains at least one unit delay (`fby` /
`pre`) by peeling the instantaneous dependency graph with Kahn's topological
sort algorithm (A. B. Kahn, *Comm. ACM*, 1962 — distinct from Gilles Kahn's
1974 process networks), following the static causality discipline of Lustre
(Caspi et al., POPL 1987; Halbwachs et al., *Proc. IEEE*, 1991).

Which edges are instantaneous depends on the domain of the Graph
(`Node.instantaneous_input_streams`): under `Domain.SCOTT`, a `post` breaks a
cycle too. The check of signed delays around cycles through `post` applies under
`Domain.KAHN` only.
"""

import collections
from collections.abc import Mapping, Sequence
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import Domain
from psyre.graph import (
    Graph,
    Node,
)

# pylint: enable=g-importing-member,g-multiple-import


class CausalityError(RuntimeError):
  """Raised when a Psyre Graph contains a causality-breaking instantaneous loop."""

  cycle: tuple[Node, ...]

  def __init__(self, cycle: Sequence[Node]):
    """Initializes CausalityError with the elementary instantaneous cycle."""
    if not cycle:
      raise ValueError('CausalityError requires a non-empty node cycle.')
    self.cycle = tuple(cycle)
    chain = ' -> '.join(str(node) for node in (*self.cycle, self.cycle[0]))
    super().__init__(f'Instantaneous causality cycle detected: {chain}')


def _auto_buffer_plan(node: Node, clocks: Any) -> Any:
  """Returns inferred `BufferPlan` for an `auto` node, or `None`."""
  if clocks is None or not node.is_auto():
    return None
  if isinstance(clocks, Mapping):
    return clocks.get(node.id)
  if not hasattr(clocks, 'buffer_plan'):
    return None
  return clocks.buffer_plan(node)


def _plan_base_control_streams(graph: Graph, plan: Any) -> tuple[Any, ...]:
  """Returns instantaneous selector and reset streams of `plan.base_clock`."""
  if plan.kind == 'wire':
    return ()
  base_clk = getattr(plan, 'base_clock', None)
  if base_clk is None or getattr(base_clk, 'is_base', True):
    return ()
  if plan.kind == 'shift' and plan.out_left_shift > plan.in_left_shift:
    return ()
  seen: set[int] = set()
  out: list[Any] = []
  steps = (
      *getattr(base_clk, 'left_steps', ()),
      *getattr(base_clk, 'steps', ()),
  )
  for step in steps:
    sel = getattr(step, 'selector', None)
    if sel is not None and getattr(step, 'delay_offset', 0) == 0:
      resolved = graph.resolve_stream(sel)
      if resolved.id not in seen:
        seen.add(resolved.id)
        out.append(resolved)
    for rid in getattr(step, 'reset_scope', ()):
      rs = graph.resolve_stream_id(rid)
      if rs is not None and rs.id not in seen:
        seen.add(rs.id)
        out.append(rs)
  return tuple(out)


def node_instantaneous_inputs(
    graph: Graph,
    node: Node,
    clocks: Any,
    domain: Domain = Domain.KAHN,
) -> Sequence[Any]:
  """Returns streams read instantaneously by `node` given optional `clocks`."""
  plan = _auto_buffer_plan(node, clocks)
  if plan is not None:
    base_inputs = (
        node.resets
        if plan.is_cycle_breaking
        else node.instantaneous_input_streams(domain)
    )
    ctrl = _plan_base_control_streams(graph, plan)
    if not ctrl:
      return base_inputs
    seen: set[int] = set()
    merged: list[Any] = []
    for s in (*base_inputs, *ctrl):
      if s.id not in seen:
        seen.add(s.id)
        merged.append(s)
    return tuple(merged)
  return node.instantaneous_input_streams(domain)


def _peel_causal_prefix(
    graph: Graph,
    domain: Domain | None = None,
    clocks: Any = None,
) -> tuple[
    tuple[Node, ...], list[Node], list[list[Node]], list[list[Node]], list[int]
]:
  """Runs A. B. Kahn's (1962) topological sort on instantaneous edges.

  Args:
    graph: Finalized Psyre `Graph` to sort.
    domain: Domain in which edges are classified; `None` for `graph.domain`.
    clocks: Optional `ClockAnalysis` or `Mapping[int, BufferPlan]`.
  """
  graph.require_finalized()
  edge_domain = graph.domain if domain is None else domain
  nodes = graph.nodes
  num_nodes = len(nodes)
  preds: list[list[Node]] = [[] for _ in range(num_nodes)]
  succs: list[list[Node]] = [[] for _ in range(num_nodes)]
  in_deg = [0] * num_nodes
  for node in nodes:
    for stream in node_instantaneous_inputs(graph, node, clocks, edge_domain):
      prod = graph.producer(stream)
      if prod is not None:
        preds[node.id].append(prod)
        succs[prod.id].append(node)
    in_deg[node.id] = len(preds[node.id])
  queue: collections.deque[Node] = collections.deque(
      node for node in nodes if in_deg[node.id] == 0
  )
  order: list[Node] = []
  while queue:
    curr = queue.popleft()
    order.append(curr)
    for nxt in succs[curr.id]:
      in_deg[nxt.id] -= 1
      if in_deg[nxt.id] == 0:
        queue.append(nxt)
  return nodes, order, preds, succs, in_deg


def _rotate_cycle(
    nodes: Sequence[Node], cycle_ids: Sequence[int]
) -> tuple[Node, ...]:
  """Rotates an elementary cycle to start at its minimum node ID."""
  min_pos, _ = min(enumerate(cycle_ids), key=lambda item: item[1])
  rotated = (*cycle_ids[min_pos:], *cycle_ids[:min_pos])
  return tuple(nodes[node_id] for node_id in rotated)


def _extract_shortest_cycle(
    nodes: Sequence[Node],
    preds: Sequence[Sequence[Node]],
    succs: Sequence[Sequence[Node]],
    in_deg: Sequence[int],
) -> tuple[Node, ...]:
  """Extracts a shortest elementary cycle through a deterministic seed node."""
  # Walks backward from the lowest-ID remaining node to locate `seed_id` on a
  # cycle, then runs forward BFS from `seed_id` for the shortest elementary
  # cycle containing `seed_id` (not necessarily globally shortest across
  # disconnected cycles), rotated to start at its minimum node ID.
  remaining_ids = {node.id for node in nodes if in_deg[node.id] > 0}
  curr_id = min(remaining_ids)
  visited: set[int] = set()
  while curr_id not in visited:
    visited.add(curr_id)
    curr_id = next(u.id for u in preds[curr_id] if u.id in remaining_ids)
  seed_id = curr_id

  parent: dict[int, int] = {}
  bfs_queue: collections.deque[int] = collections.deque([seed_id])
  cycle_ids: list[int] = []
  while bfs_queue and not cycle_ids:
    u_id = bfs_queue.popleft()
    for nxt in succs[u_id]:
      v_id = nxt.id
      if v_id not in remaining_ids:
        continue
      if v_id == seed_id:
        path = [u_id]
        while path[-1] != seed_id:
          path.append(parent[path[-1]])
        path.reverse()
        cycle_ids = path
        break
      if v_id not in parent:
        parent[v_id] = u_id
        bfs_queue.append(v_id)

  return _rotate_cycle(nodes, cycle_ids)


def _find_nonpositive_delay_cycle(
    graph: Graph, nodes: Sequence[Node], clocks: Any = None
) -> tuple[Node, ...] | None:
  """Detects any `post`-containing cycle with total signed delay <= 0."""
  if not any(node.is_primitive('post') for node in nodes):
    return None
  num_nodes = len(nodes)
  # Scaling integer delay weights by `(N + 1)` and subtracting `1` only on
  # `post` input edges maps every elementary `post`-containing cycle (`p >= 1`
  # `post` edges, length `L <= N`) with `(pre/fby) - post` delay `W <= 0`
  # strictly below 0 while keeping causal cycles (`W >= 1`) strictly positive
  # and `post`-free cycles (such as `shift` or cycle-breaking `buffer`
  # loops) non-negative. `shift` and cycle-breaking buffers contribute
  # weight `0` because they emit `Absent` (nothing in `Timing.ASYNC`) rather
  # than a present token that `post` can consume.
  scale = num_nodes + 1
  edges: list[tuple[int, int, int]] = []
  for node in nodes:
    delay = int(node.kwargs.get('n', 1))
    is_fby = node.is_primitive('fby')
    is_post = node.is_primitive('post')
    plan = _auto_buffer_plan(node, clocks)
    if node.is_primitive('pre'):
      base_w = delay
    elif is_post:
      base_w = -delay
    else:
      base_w = 0
    post_bias = 1 if is_post else 0
    for port_idx, stream in enumerate(node.inputs):
      prod = graph.producer(stream)
      if prod is not None:
        w = (0 if port_idx == 0 else delay) if is_fby else base_w
        edges.append((prod.id, node.id, w * scale - post_bias))
    for stream in node.resets:
      prod = graph.producer(stream)
      if prod is not None:
        edges.append((prod.id, node.id, 0))
    if plan is not None:
      for stream in _plan_base_control_streams(graph, plan):
        prod = graph.producer(stream)
        if prod is not None:
          edges.append((prod.id, node.id, 0))

  dist = [0] * num_nodes
  parent = [-1] * num_nodes
  updated = -1
  for _ in range(num_nodes):
    updated = -1
    for u, v, w in edges:
      cand = dist[u] + w
      if cand < dist[v]:
        dist[v] = cand
        parent[v] = u
        if updated == -1:
          updated = v
    if updated == -1:
      return None

  curr = updated
  for _ in range(num_nodes):
    curr = parent[curr]
  cycle_ids = [curr]
  nxt = parent[curr]
  while nxt != curr:
    cycle_ids.append(nxt)
    nxt = parent[nxt]
  cycle_ids.reverse()
  return _rotate_cycle(nodes, cycle_ids)


def _analyze_causality(
    graph: Graph,
    domain: Domain | None = None,
    clocks: Any = None,
) -> tuple[tuple[Node, ...], tuple[Node, ...] | None]:
  """Returns `(causal_order, cycle)` where `cycle` is non-None iff non-causal."""
  nodes, order, preds, succs, in_deg = _peel_causal_prefix(
      graph, domain, clocks=clocks
  )
  if len(order) < len(nodes):
    return (), _extract_shortest_cycle(nodes, preds, succs, in_deg)
  if (graph.domain if domain is None else domain) is Domain.SCOTT:
    return tuple(order), None
  return tuple(order), _find_nonpositive_delay_cycle(
      graph, nodes, clocks=clocks
  )


def find_instantaneous_cycle(
    graph: Graph, *, domain: Domain | None = None, clocks: Any = None
) -> tuple[Node, ...] | None:
  """Finds a deterministic elementary instantaneous cycle if present.

  Locates the shortest elementary instantaneous cycle passing through a
  deterministic seed node (`seed_id` reached by walking backward from the
  lowest-ID node remaining after peeling). Note that if `graph` contains
  multiple disconnected cycles, this need not be the globally shortest cycle.
  Under `Domain.KAHN`, when the graph contains `post` (negative delay `-n`),
  also rejects any feedback cycle whose total signed delay is `<= 0`; under
  `Domain.SCOTT` this check is not applied.

  Args:
    graph: Finalized Psyre `Graph` to inspect.
    domain: Domain in which edges are classified (see
      `Node.instantaneous_input_streams`); defaults to `graph.domain`.
    clocks: Optional `ClockAnalysis` enabling cycle-breaking recognition of
      strictly Moore / shift-register `auto` nodes.

  Returns:
    A non-empty tuple of `Node`s forming an elementary non-causal cycle
    rotated to start at the minimum node ID, or `None` if `graph` is causal.

  Raises:
    RuntimeError: If `graph` has not been finalized.
  """
  _, cycle = _analyze_causality(graph, domain, clocks=clocks)
  return cycle


def check_causality(
    graph: Graph, *, domain: Domain | None = None, clocks: Any = None
) -> None:
  """Validates that graph contains no instantaneous dependency cycles.

  Args:
    graph: Finalized Psyre `Graph` to validate.
    domain: Domain in which edges are classified (see
      `Node.instantaneous_input_streams`); defaults to `graph.domain`.
    clocks: Optional `ClockAnalysis` enabling cycle-breaking recognition of
      strictly Moore / shift-register `auto` nodes.

  Raises:
    RuntimeError: If `graph` has not been finalized.
    CausalityError: If an instantaneous dependency cycle exists in `graph`.
  """
  cycle = find_instantaneous_cycle(graph, domain=domain, clocks=clocks)
  if cycle is not None:
    raise CausalityError(cycle)


def topological_sort(
    graph: Graph, *, domain: Domain | None = None, clocks: Any = None
) -> tuple[Node, ...]:
  """Returns nodes of graph in causal topological order.

  Args:
    graph: Finalized Psyre `Graph` to sort.
    domain: Domain in which edges are classified (see
      `Node.instantaneous_input_streams`); defaults to `graph.domain`.
    clocks: Optional `ClockAnalysis` enabling cycle-breaking recognition of
      strictly Moore / shift-register `auto` nodes.

  Returns:
    All `Node`s of `graph` ordered so every instantaneous predecessor precedes
    its consumers.

  Raises:
    RuntimeError: If `graph` has not been finalized.
    CausalityError: If an instantaneous dependency cycle exists in `graph`.
  """
  order, cycle = _analyze_causality(graph, domain, clocks=clocks)
  if cycle is not None:
    raise CausalityError(cycle)
  return order


def post_eof_stream_ids(graph: Graph) -> frozenset[int]:
  """Returns stream IDs transitively reachable from any `post` node."""
  graph.require_finalized()
  queue = collections.deque(
      node.output for node in graph.nodes if node.is_primitive('post')
  )
  if not queue:
    return frozenset()
  seen: set[int] = {s.id for s in queue}
  while queue:
    for consumer in graph.consumers(queue.popleft()):
      if consumer.output.id not in seen:
        seen.add(consumer.output.id)
        queue.append(consumer.output)
  return frozenset(seen)


def causal_node_order(
    graph: Graph, *, domain: Domain | None = None, clocks: Any = None
) -> tuple[Node, ...]:
  """Returns the causal prefix of graph followed by any cyclic nodes by ID.

  Args:
    graph: Finalized Psyre `Graph` to order.
    domain: Domain in which edges are classified (see
      `Node.instantaneous_input_streams`); defaults to `graph.domain`.
    clocks: Optional `ClockAnalysis` or `Mapping[int, BufferPlan]` enabling
      cycle-breaking recognition of Moore / shift-register `auto` nodes.

  Returns:
    Tuple of all `Node`s in `graph` starting with the peeled causal prefix.
  """
  nodes, order, _, _, _ = _peel_causal_prefix(graph, domain, clocks=clocks)
  if len(order) == len(nodes):
    return tuple(order)
  visited = {node.id for node in order}
  order.extend(node for node in nodes if node.id not in visited)
  return tuple(order)
