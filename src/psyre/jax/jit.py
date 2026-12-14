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
"""`jax.jit` lifting and maximal same-clock convex island fusion.

Provides lazy `jax.jit` wrapping (`jit`, zero Stage-1 tracing; inactive
`Absent` ticks short-circuit before entering XLA) and whole-graph island fusion
(`fuse_jit_islands` / `jit_graph`), which contracts maximal same-clock convex
combinational DAGs of pure JAX (and eligible `Stream`) nodes into single
`jax.jit` super-nodes.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Mapping
import dataclasses
import itertools
from typing import Any

# pylint: disable=g-import-not-at-top
try:
  import jax
except ImportError as err:  # pragma: no cover
  raise ImportError(
      'psyre.jax requires JAX. Install it with: pip install "psyre[jax]"'
  ) from err

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import causal_node_order, check_causality
from psyre.clock import Clock, check_clocks
from psyre.common import (
    Domain,
    callable_name,
    is_pure_step_func,
    validate_positive_int,
)
from psyre.graph import Graph, Node, iter_output_leaves, map_output_leaves
from psyre.jax.hijax import is_hival
from psyre.jax.ops import (
    NON_TRACED_STREAM_OPS,
    is_jax_step_func,
    isolate_stage1,
    lift_with_nout_spec,
    make_jax_step_func,
    make_proj_step_func,
    read_wrapper_nout_spec,
    unwrap_jax_fn,
)
from psyre.payload import (
    CALL_PLAN_KWARG,
    ContainerTemplate,
    DynamicSlot,
    is_array_object,
    is_int_axis,
    is_numpy_scalar,
    materialize_comb_call,
    normalize_static_argnames,
    normalize_static_argnums,
)
from psyre.stream import Stream

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import


@dataclasses.dataclass(frozen=True)
class JitIslandInfo:
  """Metadata summarizing one fused same-clock `jax.jit` combinational island."""

  name: str
  clock: Clock
  node_names: tuple[str, ...]
  num_inputs: int
  num_outputs: int

  @property
  def num_nodes(self) -> int:
    """Number of original primitive nodes contracted into this island."""
    return len(self.node_names)


def jit(
    fn: Callable[..., Any],
    *,
    static_argnums: int | Iterable[int] = (),
    static_argnames: str | Iterable[str] = (),
    nout: int | None = None,
    name: str = '',
    **jit_kwargs: Any,
) -> Callable[..., Any]:
  """Lifts a pure JAX function behind `jax.jit` (lazy, zero Stage-1 tracing).

  Args:
    fn: Pure JAX callable (or already lifted `@psyre_comb` wrapper).
    static_argnums: Zero-based positional indices kept static.
    static_argnames: Keyword argument names kept static.
    nout: Optional positive output arity for tuple unpacking.
    name: Optional Stage-1 node label (defaults to `fn`'s name).
    **jit_kwargs: Additional keyword arguments forwarded to `jax.jit`.

  Returns:
    A lifted callable producing `Stream`s (or a tuple of `nout` `Stream`s).
  """
  if nout is not None:
    validate_positive_int(nout, 'psyre.jax.jit nout')

  raw_fn, is_pure = unwrap_jax_fn(fn, label='jit', require_pure=False)
  argnums = normalize_static_argnums(static_argnums) | getattr(
      fn, '_psyre_static_argnums', frozenset()
  )
  argnames = normalize_static_argnames(static_argnames) | getattr(
      fn, '_psyre_static_argnames', frozenset()
  )
  nout_spec = nout if nout is not None else read_wrapper_nout_spec(fn)
  scope_name = name or callable_name(raw_fn, 'jit_fn')

  jit_fn_kwargs = dict(jit_kwargs)
  if argnums:
    jit_fn_kwargs['static_argnums'] = tuple(sorted(argnums))
  if argnames:
    jit_fn_kwargs['static_argnames'] = tuple(sorted(argnames))
  jitted_fn = jax.jit(isolate_stage1(raw_fn), **jit_fn_kwargs)

  return lift_with_nout_spec(
      jitted_fn,
      pure=is_pure,
      nout_spec=nout_spec,
      static_argnums=argnums,
      static_argnames=argnames,
      name=f'jit({scope_name})',
  )


def _iter_dynamic_slots(item: Any) -> Iterable[int]:
  if isinstance(item, DynamicSlot):
    yield item.index
  elif isinstance(item, ContainerTemplate):
    for child in item.children:
      yield from _iter_dynamic_slots(child)


def _host_scalar_stream_ids(graph: Graph) -> frozenset[int]:
  """Returns stream IDs that must remain host Python values, not jax.Array."""
  host_ids: set[int] = set()
  queue: collections.deque[Stream] = collections.deque()

  def seed(stream: Stream) -> None:
    resolved = graph.resolve_stream(stream)
    if resolved.id not in host_ids:
      host_ids.add(resolved.id)
      queue.append(resolved)

  for nd in graph.nodes:
    for sc in nd.arms:
      seed(sc.cond)
    if nd.is_primitive('is_', 'is_not'):
      for inp in nd.inputs:
        seed(inp)
    elif nd.is_primitive('when', 'whennot', 'merge', 'switch') and nd.inputs:
      seed(nd.inputs[0])
    elif nd.op == '__getitem__':
      plan = nd.kwargs.get(CALL_PLAN_KWARG)
      if plan is not None:
        if len(plan.args_template) >= 2:
          for slot_idx in _iter_dynamic_slots(plan.args_template[1]):
            seed(nd.inputs[slot_idx])
      elif len(nd.inputs) >= 2:
        seed(nd.inputs[1])

  while queue:
    prod = graph.producer(queue.popleft())
    if prod is None or is_jax_step_func(prod):
      continue
    for inp in prod.inputs:
      seed(inp)
  return frozenset(host_ids)


def _is_jax_leaf(leaf: Any) -> bool:
  """Returns True when `leaf` can be traced across a `jax.jit` boundary."""
  if (
      type(leaf) in (bool, int, float, complex)
      or isinstance(leaf, jax.Array)
      or is_hival(leaf)
  ):
    return True
  if is_array_object(leaf) or is_numpy_scalar(leaf):
    dtype = getattr(leaf, 'dtype', None)
    if dtype is None:
      return False
    return dtype.kind in ('b', 'i', 'u', 'f', 'c') or (
        dtype.kind == 'V'
        and dtype.names is None
        and getattr(dtype.type, '__module__', '') == 'ml_dtypes'
    )
  return False


def _is_jax_compatible_value(val: Any) -> bool:
  return all(_is_jax_leaf(leaf) for leaf in jax.tree_util.tree_leaves(val))


def _is_static_int_getitem(node: Node) -> bool:
  if node.op != '__getitem__' or len(node.inputs) != 1:
    return False
  plan = node.kwargs.get(CALL_PLAN_KWARG)
  return (
      plan is not None
      and not plan.kwargs_template
      and len(plan.args_template) == 2
      and isinstance(plan.args_template[0], DynamicSlot)
      and is_int_axis(plan.args_template[1])
  )


def _is_core_unpack(node: Node) -> bool:
  return node.op == 'unpack_stream' and 'tree_spec' in node.kwargs


def _is_jax_compatible_stream(
    graph: Graph, stream: Stream, memo: dict[int, bool]
) -> bool:
  """Returns True when `stream` is provably safe to pass into `jax.jit`."""
  resolved = graph.resolve_stream(stream)
  if (cached := memo.get(resolved.id)) is not None:
    return cached
  memo[resolved.id] = False
  ok = False
  if resolved.static:
    ok = resolved.static_sequence is not None and all(
        _is_jax_compatible_value(v)
        for v in resolved.static_sequence.iter_atoms()
    )
  elif (prod := graph.producer(resolved)) is not None:
    if is_jax_step_func(prod):
      ok = True
    elif prod.is_primitive('pack_stream'):
      try:
        tmpl = materialize_comb_call(prod.kwargs, (0,) * len(prod.inputs))
        tmpl_ok = _is_jax_compatible_value(tmpl)
      except Exception:  # pylint: disable=broad-exception-caught
        tmpl_ok = False
      ok = tmpl_ok and all(
          _is_jax_compatible_stream(graph, inp, memo) for inp in prod.inputs
      )
    elif _is_core_unpack(prod) or _is_static_int_getitem(prod):
      ok = _is_jax_compatible_stream(graph, prod.inputs[0], memo)
    elif prod.is_stream_op() and prod.op not in NON_TRACED_STREAM_OPS:
      ok = bool(prod.inputs) and all(
          _is_jax_compatible_stream(graph, inp, memo) for inp in prod.inputs
      )
  memo[resolved.id] = ok
  return ok


def _is_core_pack_or_unpack(
    graph: Graph,
    node: Node,
    host_scalar_ids: frozenset[int],
    jax_memo: dict[int, bool],
) -> bool:
  """Returns True for JAX-safe core `pack_stream`/`unpack_stream` & projs."""
  if node.is_primitive('pack_stream') or _is_core_unpack(node):
    return _is_jax_compatible_stream(graph, node.output, jax_memo)
  if _is_static_int_getitem(node):
    src = graph.resolve_stream(node.inputs[0])
    if src.id in host_scalar_ids:
      return False
    prod = graph.producer(src)
    return (
        prod is not None
        and (
            is_jax_step_func(prod)
            or prod.is_primitive('pack_stream')
            or _is_core_unpack(prod)
        )
        and _is_jax_compatible_stream(graph, src, jax_memo)
    )
  return False


def _is_island_eligible(
    graph: Graph,
    node: Node,
    include_stream_ops: bool,
    host_scalar_ids: frozenset[int],
    jax_memo: dict[int, bool],
) -> bool:
  """Returns True when `node` may be contracted into a `jax.jit` island."""
  if (
      node.is_stateful
      or not is_pure_step_func(node.step_func)
      or getattr(node.step_func, '_psyre_inst_func', None) is None
  ):
    return False
  if is_jax_step_func(node):
    return True
  if node.output.id in host_scalar_ids:
    return False
  if _is_core_pack_or_unpack(graph, node, host_scalar_ids, jax_memo):
    return True
  return (
      include_stream_ops
      and node.op not in NON_TRACED_STREAM_OPS
      and node.is_stream_op()
  )


def _eof_input_ports(
    node: Node,
) -> tuple[tuple[Stream, ...], tuple[Stream, ...]]:
  """Splits `node`'s inputs into `(always_pulled, conditional_or_delayed)`."""
  if node.is_primitive('fby', 'pre', 'morph'):
    return node.resets, node.inputs
  if node.is_primitive('when', 'whennot', 'merge', 'current'):
    return (*node.inputs[:1], *node.resets), node.inputs[1:]
  if node.is_primitive('buffer'):
    return (*node.inputs[1:3], *node.resets), node.inputs[:1]
  return (*node.inputs, *node.resets), ()


def _eof_cones(
    graph: Graph, topo_order: tuple[Node, ...]
) -> list[frozenset[int]]:
  """Maps each node ID to `post` EOF barrier IDs reaching it."""
  cones: list[set[int]] = [set() for _ in range(len(graph.nodes))]
  has_post = False
  for node in graph.nodes:
    if node.is_primitive('post'):
      cones[node.id].add(node.id)
      has_post = True
  if not has_post:
    return [frozenset() for _ in range(len(graph.nodes))]
  changed = True
  while changed:
    changed = False
    for node in topo_order:
      dst = cones[node.id]
      before = len(dst)
      eager, conditional = _eof_input_ports(node)
      for stream in eager:
        prod = graph.producer(stream)
        if prod is not None:
          dst.update(cones[prod.id])
      if node.id not in dst and any(
          (p := graph.producer(s)) is not None and cones[p.id]
          for s in conditional
      ):
        dst.add(node.id)
      if len(dst) > before:
        changed = True
  return [frozenset(c) for c in cones]


def _find_convex_islands(
    graph: Graph,
    topo_order: tuple[Node, ...],
    clocks: Any,
    *,
    include_stream_ops: bool,
    min_nodes: int,
) -> list[list[Node]]:
  """Partitions same-clock eligible nodes into maximal convex DAG clusters."""
  n_nodes = len(graph.nodes)
  host_scalar_ids = _host_scalar_stream_ids(graph)
  jax_memo: dict[int, bool] = {}
  eligible = [
      _is_island_eligible(
          graph, nd, include_stream_ops, host_scalar_ids, jax_memo
      )
      for nd in graph.nodes
  ]
  node_clock = [clocks.node_clock(nd) for nd in graph.nodes]
  node_arms = [nd.arms for nd in graph.nodes]
  eof_cone = _eof_cones(graph, topo_order)

  rep = list(range(n_nodes))
  members: dict[int, set[int]] = {i: {i} for i in range(n_nodes)}
  q_succ: dict[int, set[int]] = {i: set() for i in range(n_nodes)}
  q_pred: dict[int, set[int]] = {i: set() for i in range(n_nodes)}
  # Edges as in the Kahn domain, whatever the domain of `graph`: the data
  # input of `post` is an edge under `Domain.SCOTT` too.
  for node in graph.nodes:
    for stream in node.instantaneous_input_streams(Domain.KAHN):
      prod = graph.producer(stream)
      if prod is not None and prod.id != node.id:
        q_succ[prod.id].add(node.id)
        q_pred[node.id].add(prod.id)

  def _can_merge(ca: int, cb: int) -> bool:
    # Acyclic iff no alternative path `ca -> X ->+ cb` bypasses direct edge.
    visited = {nxt for nxt in q_succ[ca] if nxt != cb}
    queue = collections.deque(visited)
    while queue:
      cur = queue.popleft()
      for nxt in q_succ[cur]:
        if nxt == cb:
          return False
        if nxt not in visited:
          visited.add(nxt)
          queue.append(nxt)
    return True

  def _contract(ca: int, cb: int) -> None:
    members[ca].update(members.pop(cb))
    for mid in members[ca]:
      rep[mid] = ca
    for p in q_pred.pop(cb):
      q_succ[p].discard(cb)
      if p != ca:
        q_succ[p].add(ca)
        q_pred[ca].add(p)
    for s in q_succ.pop(cb):
      q_pred[s].discard(cb)
      if s != ca:
        q_pred[s].add(ca)
        q_succ[ca].add(s)
    q_succ[ca].discard(ca)
    q_pred[ca].discard(ca)

  changed = True
  while changed:
    changed = False
    for node in topo_order:
      if not eligible[node.id]:
        continue
      for stream in node.instantaneous_input_streams():
        prod = graph.producer(stream)
        if (
            prod is None
            or not eligible[prod.id]
            or node_clock[prod.id] != node_clock[node.id]
            or node_arms[prod.id] != node_arms[node.id]
            or eof_cone[prod.id] != eof_cone[node.id]
        ):
          continue
        ca, cb = rep[prod.id], rep[node.id]
        if ca != cb and _can_merge(ca, cb):
          _contract(ca, cb)
          changed = True

  topo_pos = {nd.id: pos for pos, nd in enumerate(topo_order)}
  islands: list[list[Node]] = []
  seen_reps: set[int] = set()
  for node in topo_order:
    r = rep[node.id]
    if not eligible[node.id] or r in seen_reps:
      continue
    seen_reps.add(r)
    cluster = sorted(
        (graph.nodes[mid] for mid in members[r]), key=lambda nd: topo_pos[nd.id]
    )
    if (
        len(cluster) >= min_nodes
        and not (
            len(cluster) == 1
            and getattr(cluster[0].step_func, '_psyre_jit_island', False)
        )
        and any(is_jax_step_func(nd) for nd in cluster)
    ):
      islands.append(cluster)
  return islands


def _build_island_evaluator(
    cluster: list[Node],
    ext_inputs: tuple[Stream, ...],
    exit_streams: tuple[Stream, ...],
    label: str,
    jit_kwargs: Mapping[str, Any],
) -> Callable[..., Any]:
  """Builds a single `jax.jit`-compiled combinational `step_func` for island."""
  steps = tuple(
      (
          nd.output.id,
          getattr(nd.step_func, '_psyre_inst_func'),
          tuple(inp.id for inp in nd.inputs),
          dict(nd.kwargs),
      )
      for nd in cluster
  )
  ext_ids = tuple(s.id for s in ext_inputs)
  exit_ids = tuple(s.id for s in exit_streams)

  def _eval_island(*ext_vals: Any) -> Any:
    env = dict(zip(ext_ids, ext_vals))
    for out_id, inst_fn, in_ids, node_kwargs in steps:
      c_args, c_kw = materialize_comb_call(
          node_kwargs, tuple(env[sid] for sid in in_ids)
      )
      env[out_id] = inst_fn(*c_args, **c_kw) if c_kw else inst_fn(*c_args)
    if len(exit_ids) == 1:
      return env[exit_ids[0]]
    return tuple(env[sid] for sid in exit_ids)

  _eval_island.__name__ = label
  step_fn = make_jax_step_func(
      jax.jit(_eval_island, **jit_kwargs), name=label, pure=True
  )
  setattr(step_fn, '_psyre_jit_island', True)
  return step_fn


def _common_prefixes(cluster: list[Node]) -> tuple[tuple[str, int], ...]:
  return tuple(
      col[0]
      for col in itertools.takewhile(
          lambda c: len(set(c)) == 1, zip(*(nd.prefixes for nd in cluster))
      )
  )


def _common_node_scopes(cluster: list[Node]) -> tuple[tuple[int, int], ...]:
  return tuple(
      col[0]
      for col in itertools.takewhile(
          lambda c: len(set(c)) == 1, zip(*(nd.node_scopes for nd in cluster))
      )
  )


def _add_wired_node(
    graph: Graph,
    *,
    op: str,
    name: str,
    output: Stream,
    step_func: Callable[..., Any],
    inputs: tuple[Stream, ...],
    arms: Any,
    prefixes: tuple[tuple[str, int], ...],
    node_scopes: tuple[tuple[int, int], ...] = (),
) -> None:
  """Adds a stateless node to `graph` and wires its input streams."""
  nd = graph.add_node(
      op=op,
      name=name,
      output=output,
      step_func=step_func,
      kwargs={},
      is_stateful=False,
      arms=arms,
      prefixes=prefixes,
      node_scopes=node_scopes,
  )
  graph.rewire_node(nd, inputs=inputs, resets=())


def fuse_jit_islands(
    graph: Graph,
    *,
    min_nodes: int = 2,
    include_stream_ops: bool = True,
    extra_roots: Iterable[Any] | None = None,
    jit_kwargs: Mapping[str, Any] | None = None,
) -> tuple[Graph, tuple[JitIslandInfo, ...]]:
  """Fuses maximal same-clock convex JAX islands into single `jax.jit` nodes.

  Args:
    graph: Finalized Stage-1 `Graph` to fuse (left untouched).
    min_nodes: Minimum number of nodes required to form a fused island (`>= 1`).
    include_stream_ops: Include adjacent eligible `Stream` arithmetic ops.
    extra_roots: Optional extra root `Stream`s / `Node`s / names kept visible.
    jit_kwargs: Optional keyword args forwarded to `jax.jit` per island.

  Returns:
    `(fused_graph, islands)` pair.
  """
  graph.require_finalized()
  validate_positive_int(min_nodes, 'fuse_jit_islands min_nodes')
  topo_order = causal_node_order(graph)
  clocks = check_clocks(graph)
  extra_ids: set[int] = set()
  if extra_roots is not None:
    extra_ids = {
        s.id
        for s in graph.collect_root_streams(extra_roots, include_output=False)
    }
  arm_cond_ids: set[int] = set()
  for nd in graph.nodes:
    arm_cond_ids.update(graph.resolve_stream(sc.cond).id for sc in nd.arms)
  output_ids = (
      {s.id for s in iter_output_leaves(graph.output)}
      | extra_ids
      | arm_cond_ids
  )
  jit_opts = dict(jit_kwargs or {})

  islands = _find_convex_islands(
      graph,
      topo_order,
      clocks,
      include_stream_ops=include_stream_ops,
      min_nodes=min_nodes,
  )
  island_specs: list[
      tuple[list[Node], tuple[Stream, ...], tuple[Stream, ...], str, Clock]
  ] = []
  node_to_island: dict[int, int] = {}
  hidden_ids: set[int] = set()
  for cluster in islands:
    member_ids = {nd.id for nd in cluster}
    ext_in: dict[int, Stream] = {}
    for nd in cluster:
      for inp in nd.inputs:
        prod = graph.producer(inp)
        if prod is None or prod.id not in member_ids:
          ext_in.setdefault(inp.id, inp)
    exits = list(
        {
            nd.output.id: nd.output
            for nd in cluster
            if nd.output.id in output_ids
            or any(c.id not in member_ids for c in graph.consumers(nd.output))
        }.values()
    )
    if not exits:
      continue
    slot = len(island_specs)
    island_specs.append((
        cluster,
        tuple(ext_in.values()),
        tuple(exits),
        f'jit_island_{slot}',
        clocks.node_clock(cluster[0]),
    ))
    exit_ids = {e.id for e in exits}
    for nd in cluster:
      node_to_island[nd.id] = slot
      if nd.output.id not in exit_ids:
        hidden_ids.add(nd.output.id)

  new_graph, stream_map = graph.clone_streams(exclude_ids=hidden_ids)
  info_by_slot: dict[int, JitIslandInfo] = {}
  for node in graph.nodes:
    slot = node_to_island.get(node.id)
    if slot is None:
      new_graph.copy_node_into(node, stream_map)
      continue
    if slot in info_by_slot:
      continue
    cluster, ext_inputs, exits, label, clk = island_specs[slot]
    arms = new_graph.remap_arms(cluster[0].arms, stream_map)
    prefixes = _common_prefixes(cluster)
    node_scopes = _common_node_scopes(cluster)
    prefix_str = '/'.join(seg for seg, _ in prefixes)
    scoped_name = f'{prefix_str}/{label}' if prefix_str else label
    super_out = (
        stream_map[exits[0].id]
        if len(exits) == 1
        else Stream._new_detached(name=f'{label}_bundle')  # pylint: disable=protected-access
    )
    _add_wired_node(
        new_graph,
        op=label,
        name=scoped_name,
        output=super_out,
        step_func=_build_island_evaluator(
            cluster, ext_inputs, exits, label, jit_opts
        ),
        inputs=tuple(stream_map.get(s.id, s) for s in ext_inputs),
        arms=arms,
        prefixes=prefixes,
        node_scopes=node_scopes,
    )
    if len(exits) > 1:
      for out_idx, exit_s in enumerate(exits):
        _add_wired_node(
            new_graph,
            op=f'island_out_{out_idx}',
            name=f'{scoped_name}[{out_idx}]',
            output=stream_map[exit_s.id],
            step_func=make_proj_step_func(out_idx, jax_tagged=False),
            inputs=(super_out,),
            arms=arms,
            prefixes=prefixes,
            node_scopes=node_scopes,
        )
    info_by_slot[slot] = JitIslandInfo(
        name=scoped_name,
        clock=clk,
        node_names=tuple(nd.name or nd.op for nd in cluster),
        num_inputs=len(ext_inputs),
        num_outputs=len(exits),
    )

  if graph.output is not None:
    new_graph.set_output(
        map_output_leaves(lambda s: stream_map.get(s.id, s), graph.output)
    )
  new_graph.prune_node_scopes()
  new_graph.mark_finalized()
  check_causality(new_graph)
  return new_graph, tuple(info_by_slot[i] for i in range(len(island_specs)))


def jit_graph(
    graph: Graph,
    *,
    min_nodes: int = 2,
    include_stream_ops: bool = True,
    extra_roots: Iterable[Any] | None = None,
    jit_kwargs: Mapping[str, Any] | None = None,
) -> Graph:
  """Convenience wrapper returning the fused `Graph` from `fuse_jit_islands`.

  Args:
    graph: Finalized Stage-1 `Graph` to fuse.
    min_nodes: Minimum number of nodes required to form a fused island (`>= 1`).
    include_stream_ops: Include adjacent eligible `Stream` arithmetic ops.
    extra_roots: Optional extra root `Stream`s / `Node`s / names kept visible.
    jit_kwargs: Optional keyword args forwarded to `jax.jit` per island.

  Returns:
    Fused finalized `Graph`.
  """
  return fuse_jit_islands(
      graph,
      min_nodes=min_nodes,
      include_stream_ops=include_stream_ops,
      extra_roots=extra_roots,
      jit_kwargs=jit_kwargs,
  )[0]
