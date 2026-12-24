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
"""Whole-program dataflow Graph optimizations and dead-code elimination (DCE).

Applies clock-preserving algebraic simplifications (`when`/`whennot`, `merge`/
`switch`, `ifthenelse`, boolean identities), pure combinational CSE, and
backward reachability DCE to a fixed point, preserving Lustre/Lucid Synchrone
clock polymorphism and synchronous/asynchronous equivalence (Halbwachs et al.,
*Proc. IEEE*, 1991; Caspi & Pouzet, ICFP 1996; Colaço & Pouzet, EMSOFT 2003).
"""

import collections
from collections.abc import Iterable, Iterator, Sequence
import types
from typing import Any

from psyre import analysis
from psyre import clock
from psyre import clock_expr
from psyre import clock_predicates
from psyre import common
from psyre import graph as graph_lib
from psyre import payload
from psyre import static_stream as static_stream_lib
from psyre import stream as stream_lib

Graph = graph_lib.Graph
Node = graph_lib.Node
Stream = stream_lib.Stream
MergeSelector = common.MergeSelector
TagKey = common.TagKey
WhenSelector = common.WhenSelector

_SIMPLIFY_BOOL_OPS = frozenset({
    '__and__', '__rand__', '__or__', '__ror__', '__invert__',
})
_BOOL_STREAM_OPS = (
    common.BOOL_PRODUCER_OPS | common.BOOL_BINARY_OPS | {'__invert__'}
)
_MAX_TAG_DOMAIN_SIZE = 256


def _same_kwarg_value(a: Any, b: Any) -> bool:
  """Returns True iff two static node kwarg values are safely equivalent."""
  if a is b:
    return True
  if type(a) is not type(b):
    return False
  if callable(a) and not isinstance(
      a, (common.WhenSelector, common.MergeSelector)
  ):
    # Distinct functions/types (`a is not b`) never equate via `__eq__`.
    # `WhenSelector` and `MergeSelector` are frozen value dataclasses whose
    # `__call__` should still compare structurally via `same_const_value`.
    return False
  if isinstance(a, payload.DynamicSlot):
    return a.index == b.index
  if isinstance(a, payload.CombCallPlan):
    return _same_kwarg_value(
        a.args_template, b.args_template
    ) and _same_kwarg_value(a.kwargs_template, b.kwargs_template)
  if isinstance(a, payload.ContainerTemplate):
    return (
        a.rebuild is b.rebuild
        and _same_kwarg_value(a.aux, b.aux)
        and _same_kwarg_value(a.children, b.children)
    )
  if isinstance(a, payload.PyTreeSpec):
    return a.num_leaves == b.num_leaves and _same_kwarg_value(
        a.template, b.template
    )
  if isinstance(a, slice):
    return (
        _same_kwarg_value(a.start, b.start)
        and _same_kwarg_value(a.stop, b.stop)
        and _same_kwarg_value(a.step, b.step)
    )
  if isinstance(a, tuple):
    return len(a) == len(b) and all(
        _same_kwarg_value(x, y) for x, y in zip(a, b)
    )
  if isinstance(a, types.MappingProxyType):
    return (
        len(a) == len(b)
        and a.keys() == b.keys()
        and all(_same_kwarg_value(a[k], b[k]) for k in a)
    )
  if payload.is_array_object(a):
    return False
  return static_stream_lib.same_const_value(a, b)


def _same_kwargs(
    ka: dict[str, Any], kb: dict[str, Any]
) -> bool:
  """Returns True iff two `node.kwargs` mappings are safely equivalent."""
  if not ka and not kb:
    return True
  if ka.keys() != kb.keys():
    return False
  return all(_same_kwarg_value(ka[k], kb[k]) for k in ka)


def _tag_value_key(value: Any) -> Any | None:
  """Returns a hashable exact key separating types and signed zeros, or None."""
  key = payload.exact_value_key(value)
  if key is None:
    return None
  try:
    hash(common.tag_key(value))
  except (TypeError, ValueError, RuntimeError):
    return None
  return key


def _collect_root_streams(
    graph: Graph,
    extra_roots: Iterable[Any] | None = None,
) -> list[Stream]:
  """Collects unique root Streams from graph.output and optional extra_roots."""
  return graph.collect_root_streams(extra_roots)


def _iter_constraint_streams(con: Any) -> Iterator[Stream]:
  """Yields every `Stream` referenced by a `ClockConstraint`."""
  for expr in clock_expr.iter_constraint_exprs(con):
    yield from clock_expr.iter_clock_expr_streams(expr)
  for rst in getattr(con, 'resets', ()):
    yield rst


def _collect_clock_metadata_ids(graph: Graph) -> frozenset[int]:
  """Returns resolved stream IDs referenced by clock annotations/constraints."""
  ids: set[int] = set()
  for ann in graph.clock_annotations:
    ids.add(graph.resolve_stream(ann.stream).id)
    for ref in clock_expr.iter_clock_expr_streams(ann.expr):
      ids.add(graph.resolve_stream(ref).id)
    for rst in ann.resets:
      ids.add(graph.resolve_stream(rst).id)
  for con in graph.clock_constraints:
    for ref in _iter_constraint_streams(con):
      ids.add(graph.resolve_stream(ref).id)
  for directive in graph.clock_predicates:
    for ref in clock_predicates.iter_directive_streams(directive):
      if isinstance(ref, Stream):
        ids.add(graph.resolve_stream(ref).id)
  for node in graph.nodes:
    if node.is_auto() and 'to' in node.kwargs:
      for ref in clock_expr.iter_clock_expr_streams(node.kwargs['to']):
        ids.add(graph.resolve_stream(ref).id)
  return frozenset(ids)


def _stream_clock_target(
    directive: clock_predicates.PredicateDirective,
) -> Stream | None:
  """Returns the target stream of an `assume` `stream_clock` directive."""
  if directive.kind != 'assume' or directive.label != 'stream_clock':
    return None
  pred = directive.predicate
  if isinstance(pred, clock_predicates.EqPredicate):
    ref = pred.lhs
  elif isinstance(pred, clock_predicates.PeriodicPredicate):
    ref = pred.target
  else:
    return None
  if len(ref.parts) == 1 and ref.parts[0].is_presence:
    target = ref.parts[0].stream
    if isinstance(target, Stream):
      return target
  return None


def find_live_nodes(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
) -> tuple[Node, ...]:
  """Returns all Nodes transitively feeding graph.output (or extra_roots).

  Traverses backward from `graph.output` (and any `extra_roots`) across data
  `inputs`, synchronous/asynchronous `resets`, and enclosing `ArmScope`
  condition streams.

  Args:
    graph: Finalized Psyre `Graph` to analyze.
    extra_roots: Optional iterable of additional root `Stream`s, `Node`s, or
      stream names to treat as live outputs.

  Returns:
    Tuple of live `Node`s in their original instantiation order.

  Raises:
    RuntimeError: If `graph` has not been finalized.
  """
  graph.require_finalized()
  root_streams = _collect_root_streams(graph, extra_roots=extra_roots)
  for node in graph.nodes:
    if common.is_side_effect_step_func(node.step_func):
      root_streams.append(node.output)
  anns_by_stream: dict[int, list[clock_expr.ClockAnnotation]] = {}
  for ann in graph.clock_annotations:
    sid = graph.resolve_stream(ann.stream).id
    anns_by_stream.setdefault(sid, []).append(ann)
  stream_clocks_by_sid: dict[
      int, list[clock_predicates.PredicateDirective]
  ] = {}
  unconditional_preds: list[clock_predicates.PredicateDirective] = []
  for directive in graph.clock_predicates:
    target = _stream_clock_target(directive)
    if target is not None:
      stream_clocks_by_sid.setdefault(
          graph.resolve_stream(target).id, []
      ).append(directive)
    else:
      unconditional_preds.append(directive)
  visited_ids: set[int] = set()
  queue: collections.deque[Stream] = collections.deque()
  live_ids: set[int] = set()

  def enqueue(stream: Stream) -> None:
    resolved = graph.resolve_stream(stream)
    if resolved.id not in visited_ids:
      visited_ids.add(resolved.id)
      queue.append(resolved)
      for ann in anns_by_stream.get(resolved.id, ()):
        for ref in clock_expr.iter_clock_expr_streams(ann.expr):
          enqueue(ref)
        for rst in ann.resets:
          enqueue(rst)
      for directive in stream_clocks_by_sid.get(resolved.id, ()):
        for ref in clock_predicates.iter_directive_streams(directive):
          if isinstance(ref, Stream):
            enqueue(ref)

  for root in root_streams:
    enqueue(root)
  for ann in graph.clock_annotations:
    if ann.check_only:
      enqueue(ann.stream)
  for con in graph.clock_constraints:
    for ref in _iter_constraint_streams(con):
      enqueue(ref)
  for directive in unconditional_preds:
    for ref in clock_predicates.iter_directive_streams(directive):
      if isinstance(ref, Stream):
        enqueue(ref)

  while queue:
    stream = queue.popleft()
    prod = graph.producer(stream)
    if prod is None or prod.id in live_ids:
      continue
    live_ids.add(prod.id)
    for in_stream in prod.input_streams():
      enqueue(in_stream)
    for scope in prod.arms:
      if isinstance(scope.cond, Stream):
        enqueue(scope.cond)
    if prod.is_auto() and 'to' in prod.kwargs:
      for ref in clock_expr.iter_clock_expr_streams(prod.kwargs['to']):
        enqueue(ref)

  return tuple(node for node in graph.nodes if node.id in live_ids)


def find_dead_nodes(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
) -> tuple[Node, ...]:
  """Returns all Nodes in `graph` that do not transitively feed any output.

  Args:
    graph: Finalized Psyre `Graph` to analyze.
    extra_roots: Optional iterable of additional root streams, nodes, or names.

  Returns:
    Tuple of dead `Node`s in their original instantiation order.
  """
  live_ids = {
      node.id for node in find_live_nodes(graph, extra_roots=extra_roots)
  }
  return tuple(node for node in graph.nodes if node.id not in live_ids)


def eliminate_dead_code(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
) -> Graph:
  """Eliminates dead Nodes not transitively reachable from `graph.output`.

  Mutates `graph` in place via `graph.retain_nodes(...)`, renumbering remaining
  live `Node.id`s contiguously (`0 .. len(graph.nodes) - 1`) and pruning dead
  producer/consumer mappings and unreferenced dead output streams.

  Args:
    graph: Finalized Psyre `Graph` to prune.
    extra_roots: Optional iterable of additional root streams, nodes, or names
      to keep alive alongside `graph.output`.

  Returns:
    The pruned `graph`.
  """
  live_nodes = find_live_nodes(graph, extra_roots=extra_roots)
  graph.retain_nodes(live_nodes)
  return graph


def _clock_compatible(
    clocks: clock.ClockAnalysis,
    node: Node,
    replacement: Stream,
    clock_meta_ids: frozenset[int] = frozenset(),
) -> bool:
  """Returns True when `replacement` preserves `node.output`'s clock.

  Unpinned static streams are clock-polymorphic (`∀ 'a. 'a`) and have no
  `Absent` ticks or finite-horizon `ASYNC` token-count cap of their own, so they
  may replace a `Node` only when `node.output` executes on `BASE_CLOCK` (`.`)
  and is neither referenced by clock metadata nor feeding an `auto` node
  or concrete `buffer` with a polymorphic input predicate. Dynamic streams and
  base-clock-pinned anchors must match `node.output`'s exact inferred clock.

  Args:
    clocks: Inferred `ClockAnalysis` for the finalized `Graph`.
    node: Candidate `Node` whose output stream would be replaced.
    replacement: Replacement `Stream` candidate.
    clock_meta_ids: Stream IDs referenced by clock annotations/constraints.

  Returns:
    `True` if `replacement` matches `node.output`'s clock.
  """
  out_clk = clocks.stream_clock(node.output)
  if clocks.graph.is_polymorphic_static(replacement):
    if not out_clk.is_base:
      return False
    if node.output.id in clock_meta_ids:
      return False
    for cons in clocks.graph.consumers(node.output):
      if (
          cons.is_auto()
          and cons.inputs
          and cons.inputs[0] is node.output
      ):
        return False
      if (
          cons.is_primitive('buffer')
          and len(cons.inputs) >= 3
          and cons.inputs[0] is node.output
          and clocks.graph.is_polymorphic_static(cons.inputs[1])
      ):
        return False
    return True
  return clocks.stream_clock(replacement) == out_clk


def _may_truncate_eof(graph: Graph) -> frozenset[int]:
  """Returns stream IDs transitively reachable from any `post` node."""
  queue: collections.deque[Stream] = collections.deque(
      node.output for node in graph.nodes if node.is_primitive('post')
  )
  if not queue:
    return frozenset()
  seen: set[int] = {s.id for s in queue}
  while queue:
    stream = queue.popleft()
    for consumer in graph.consumers(stream):
      if consumer.output.id not in seen:
        seen.add(consumer.output.id)
        queue.append(consumer.output)
  return frozenset(seen)


def _preserves_eof(
    node: Node, replacement: Stream, eof_ids: frozenset[int]
) -> bool:
  """Returns True when folding `node` to `replacement` keeps `post` EOF."""
  if not eof_ids:
    return True
  if any(r is not replacement and r.id in eof_ids for r in node.resets):
    return False
  # Double negation `~(~x) -> x` stays in `x`'s `post` EOF cone; disallow
  # dropping a `post`-reset constant source `~c -> Stream(not c)`.
  if node.op == '__invert__':
    return node.inputs[0].id not in eof_ids or replacement.id in eof_ids
  # `merge` eagerly pulls only selector `inputs[0]`; arms are lazy and guarded.
  if node.op == 'merge':
    return node.inputs[0].id not in eof_ids or node.inputs[0] is replacement
  return not any(s is not replacement and s.id in eof_ids for s in node.inputs)


def _unwrap_matching_when(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    mux_node: Node,
    arm_h: Stream,
    sel_s: Stream,
    expected_pred: tuple[bool, frozenset[TagKey], bool],
) -> Stream | None:
  """Returns payload Stream if `arm_h` is `when`/`whennot(sel_s, payload)`."""
  prod = graph.producer(arm_h)
  if (
      prod is None
      or not prod.is_primitive('when', 'whennot')
      or len(prod.inputs) < 2
      or prod.inputs[0] is not sel_s
      or clocks.node_clock(prod) != clocks.node_clock(mux_node)
  ):
    return None
  actual_pred = graph.normalize_when_selector(
      sel_s, prod.kwargs.get('selector'), op=prod.op
  )
  return prod.inputs[1] if actual_pred == expected_pred else None


def _is_const_value(graph: Graph, stream: Stream, expected: Any) -> bool:
  """Returns True when `stream` is a 1-periodic constant matching `expected`."""
  const_s = graph.one_periodic_stream(stream)
  return const_s is not None and static_stream_lib.same_const_value(
      const_s.const_value, expected
  )


def _selector_tag_domain(
    graph: Graph, sel_s: Stream
) -> tuple[Any, ...] | None:
  """Returns a finite upper bound of values `sel_s` can emit, or None.

  Uses `Graph.static_source` and `Node.value_forward_args` to propagate exact
  values (distinguishing Python types and signed float zeros) to a fixed point,
  and checks every nested non-default `merge`/`switch` selector against its own
  arms so folding never masks a `KeyError`.

  Args:
    graph: Finalized Stage-1 `Graph` being optimized.
    sel_s: Selector `Stream` whose finite value domain is computed.

  Returns:
    Tuple of reachable discrete values, or `None` if unbounded.
  """
  root = graph.resolve_stream(sel_s)
  queue: collections.deque[Stream] = collections.deque([root])
  seen: set[int] = {root.id}
  seed_vals: dict[int, dict[Any, Any]] = {}
  forward_deps: dict[int, list[int]] = {}
  mux_checks: list[tuple[int, MergeSelector]] = []

  def enqueue(stream: Stream) -> int:
    resolved = graph.resolve_stream(stream)
    if resolved.id not in seen:
      seen.add(resolved.id)
      queue.append(resolved)
    return resolved.id

  def add_values(
      bucket: dict[Any, Any], values: Iterable[Any]
  ) -> bool:
    for val in values:
      key = _tag_value_key(val)
      if key is None:
        return False
      bucket[key] = val
      if len(bucket) > _MAX_TAG_DOMAIN_SIZE:
        return False
    return True

  while queue:
    curr = queue.popleft()
    bucket = seed_vals.setdefault(curr.id, {})
    deps = forward_deps.setdefault(curr.id, [])
    static_src = graph.static_source(curr)
    if static_src is not None and static_src.static_sequence is not None:
      if not add_values(bucket, static_src.static_sequence.iter_atoms()):
        return None
      continue
    prod = graph.producer(curr)
    if prod is None:
      return None
    if (
        prod.op in _BOOL_STREAM_OPS
        and prod.is_stream_op()
        and graph.is_bool_stream(curr)
    ):
      add_values(bucket, (True, False))
    elif prod.is_primitive('pre') and prod.inputs:
      if not add_values(bucket, (None,)):
        return None
      deps.append(enqueue(prod.inputs[0]))
    elif (fwd := prod.value_forward_args()) is not None:
      if not fwd:
        return None
      for src in fwd:
        deps.append(enqueue(src))
      if prod.op in {'merge', 'switch'}:
        lk = prod.kwargs.get('lookup')
        if not isinstance(lk, MergeSelector):
          return None
        # Only non-default muxes can raise `KeyError` on missing tags; record
        # them to verify exhaustiveness (default muxes fold like `ifthenelse`).
        if not lk.is_boolean and lk.default_index is None:
          mux_checks.append((enqueue(prod.inputs[0]), lk))
    else:
      return None

  changed = True
  while changed:
    changed = False
    for sid, deps in forward_deps.items():
      cur = seed_vals[sid]
      for dep_id in deps:
        for key, val in seed_vals[dep_id].items():
          if key not in cur:
            cur[key] = val
            if len(cur) > _MAX_TAG_DOMAIN_SIZE:
              return None
            changed = True

  for mux_sel_id, lk in mux_checks:
    sel_vals = seed_vals[mux_sel_id]
    if not sel_vals:
      return None
    try:
      if any(common.tag_key(v) not in lk.arms for v in sel_vals.values()):
        return None
    except (TypeError, ValueError, RuntimeError):
      return None

  root_vals = seed_vals[root.id]
  return tuple(root_vals.values()) if root_vals else None


def _const_bool_value(graph: Graph, stream: Stream) -> bool | None:
  """Returns the constant `bool` emitted by `stream` when present, or `None`."""
  has_val, val = graph.const_value(stream)
  return val if has_val and isinstance(val, bool) else None


def _as_const_or_stream(
    graph: Graph, item: Any
) -> tuple[bool, Any, Stream | None]:
  if isinstance(item, Stream):
    has_v, val = graph.const_value(item)
    return has_v, val, item
  return True, item, None


def _bool_operand_info(
    graph: Graph, item: Any
) -> tuple[bool, bool | None, Stream | None]:
  """Returns `(is_bool, const_bool, stream_or_none)` for a bool op operand."""
  has_v, val, stream = _as_const_or_stream(graph, item)
  is_b = graph.is_bool_stream(stream) if stream is not None else isinstance(
      item, bool
  )
  return is_b, (val if has_v and isinstance(val, bool) else None), stream


def _same_operand_value(a: Any, b: Any) -> bool:
  if isinstance(a, Stream) and isinstance(b, Stream):
    return stream_lib.same_stream_or_const(a, b)
  if isinstance(a, Stream):
    return a.is_one_periodic and static_stream_lib.same_const_value(
        a.const_value, b
    )
  if isinstance(b, Stream):
    return b.is_one_periodic and static_stream_lib.same_const_value(
        a, b.const_value
    )
  return static_stream_lib.same_const_value(a, b)


def _simplify_bool_op(
    graph: Graph, clocks: clock.ClockAnalysis, node: Node
) -> Stream | None:
  """Returns a replacement Stream for a degenerate boolean `&`/`|`/`~` op."""
  pos_args = graph_lib.logical_positional_args(node)
  if pos_args is None:
    return None
  if node.op == '__invert__':
    if len(pos_args) != 1:
      return None
    a_is_b, a_val, a_s = _bool_operand_info(graph, pos_args[0])
    if not a_is_b:
      return None
    if a_val is not None:
      if a_s is None or graph.one_periodic_stream(a_s) is not None:
        return (
            Stream(not a_val)
            if clocks.stream_clock(node.output).is_base
            else None
        )
    prod = graph.producer(a_s) if a_s is not None else None
    if (
        prod is not None
        and prod.is_stream_op('__invert__')
        and len(prod.inputs) == 1
        and graph.is_bool_stream(prod.inputs[0])
    ):
      return prod.inputs[0]
    return None
  if len(pos_args) != 2:
    return None
  a_is_b, a_val, a_s = _bool_operand_info(graph, pos_args[0])
  b_is_b, b_val, b_s = _bool_operand_info(graph, pos_args[1])
  if not (a_is_b and b_is_b):
    return None
  def to_stream(s: Stream | None, v: Any) -> Stream:
    return s if s is not None else Stream(v)

  identity, absorb = (
      (True, False) if node.op in {'__and__', '__rand__'} else (False, True)
  )
  for target in (identity, absorb):
    if a_val is target and b_val is target:
      if a_s is not None and _clock_compatible(clocks, node, a_s):
        return a_s
      return to_stream(b_s, target)
    if a_val is target:
      return (
          to_stream(b_s, b_val) if target is identity else to_stream(a_s, a_val)
      )
    if b_val is target:
      return (
          to_stream(a_s, a_val) if target is identity else to_stream(b_s, b_val)
      )
  if (
      a_s is not None
      and b_s is not None
      and stream_lib.same_stream_or_const(a_s, b_s)
  ):
    return a_s
  return None


def _simplify_ifthenelse(graph: Graph, node: Node) -> Stream | None:
  """Returns a candidate replacement Stream for a degenerate `ifthenelse`."""
  pos_args = graph_lib.logical_positional_args(node)
  if pos_args is None or len(pos_args) != 3:
    return None
  c_item, t_item, f_item = pos_args

  def as_stream(x: Any) -> Stream:
    return x if isinstance(x, Stream) else Stream.constant(x)
  has_c, c_val, c_s = _as_const_or_stream(graph, c_item)
  if has_c:
    truth = common.when_selector_matches_const(None, c_val)
    if truth is not None:
      return as_stream(t_item if truth else f_item)
  if _same_operand_value(t_item, f_item):
    return as_stream(t_item)
  has_t, t_val, _ = _as_const_or_stream(graph, t_item)
  has_f, f_val, _ = _as_const_or_stream(graph, f_item)
  if (
      c_s is not None
      and graph.is_bool_stream(c_s)
      and has_t
      and isinstance(t_val, bool)
      and t_val
      and has_f
      and isinstance(f_val, bool)
      and not f_val
  ):
    return c_s
  return None


def _simplify_when(graph: Graph, node: Node) -> tuple[Stream | None, bool]:
  """Normalizes boolean `WhenSelector` and folds trivial `when`/`whennot`."""
  if len(node.inputs) < 2:
    return None, False
  sel_h, data_h = node.inputs[0], node.inputs[1]
  selector = node.kwargs.get('selector')
  rewired = False
  norm = graph.normalize_when_selector(sel_h, selector, op=node.op)
  if (
      node.op == 'when'
      and isinstance(selector, WhenSelector)
      and not selector.is_boolean
      and norm[0]
      and len(norm[1]) == 1
  ):
    selector = common.selector_from_norm(norm)
    if selector is None:
      node.kwargs.pop('selector', None)
    else:
      node.kwargs['selector'] = selector
    rewired = True
  if graph.is_always_active_when(sel_h, selector, op=node.op, norm=norm):
    return data_h, rewired
  return None, rewired


def _set_node_primitive(
    graph: Graph,
    node: Node,
    op: str,
    *,
    inputs: tuple[Stream, ...],
    kwargs: dict[str, Any],
) -> None:
  """Rewrites `node` in place to registered builtin primitive `op`."""
  timing = graph.timing or common.Timing.SYNC
  step_func = common.get_primitive_step_func(timing, op)
  node.op = op
  node.step_func = step_func
  node.kwargs = kwargs
  graph.rewire_node(node, inputs=inputs, resets=node.resets)


def _collapse_mux_arms(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    node: Node,
    sel_s: Stream,
    lookup: MergeSelector,
    unwrapped: Sequence[Stream | None],
    sel_domain: tuple[Any, ...] | None,
    clock_meta_ids: frozenset[int] = frozenset(),
) -> Stream | None:
  """Returns collapsed replacement for an exhaustive mux's unwrapped arms."""
  def is_identity_arm(arm_idx: int, expected_val: Any) -> bool:
    src = unwrapped[arm_idx]
    return src is not None and (
        src is sel_s or _is_const_value(graph, src, expected_val)
    )

  identity_match = False
  if (
      lookup.is_boolean
      and len(unwrapped) == 2
      and graph.is_bool_stream(sel_s)
  ):
    identity_match = is_identity_arm(0, True) and is_identity_arm(1, False)
  elif (
      not lookup.is_boolean
      and lookup.default_index is None
      and lookup.arms
      and sel_domain is not None
  ):
    identity_match = all(
        is_identity_arm(lookup.arms[common.tag_key(v)], v)
        for v in sel_domain
    ) and all(
        is_identity_arm(idx, val) for (_, val), idx in lookup.arms.items()
    )
  if identity_match and _clock_compatible(clocks, node, sel_s, clock_meta_ids):
    return sel_s

  first = unwrapped[0]
  if (
      first is not None
      and all(
          s is not None and stream_lib.same_stream_or_const(s, first)
          for s in unwrapped[1:]
      )
      and _clock_compatible(clocks, node, first, clock_meta_ids)
  ):
    return first
  return None


def _is_total_control_op(graph: Graph, prod: Node) -> bool:
  """Returns True when `prod` is a pure, total, exception-free control op."""
  # Speculatively lifting a subclocked arm op onto the enclosing `merge` clock
  # evaluates it on *every* tick (including inactive arms). Restrict strictly to
  # exception-free scalar control ops: ordering ops (`<`, `<=`, `>`, `>=`) and
  # arithmetic (e.g. `//`, `/`) are excluded because inactive-arm values may
  # raise `TypeError`/`ZeroDivisionError`, whereas `==`/`!=` with
  # `is_bool_stream` proven only run on built-in Python scalars.
  if prod.is_stateful:
    return False
  if prod.is_primitive('ifthenelse'):
    return len(prod.inputs) == 3 and graph.is_bool_stream(prod.inputs[0])
  if prod.is_primitive('is_', 'is_not'):
    return True
  if prod.is_primitive('to_bool'):
    return len(prod.inputs) == 1 and (
        graph.is_bool_stream(prod.inputs[0])
        or graph.is_builtin_scalar_stream(prod.inputs[0], strict_builtin=True)
    )
  if (
      prod.op in (common.BOOL_BINARY_OPS | {'__invert__', '__eq__', '__ne__'})
      and prod.is_stream_op()
  ):
    return graph.is_bool_stream(prod.output)
  if prod.is_primitive('switch') and len(prod.inputs) >= 2:
    lk = prod.kwargs.get('lookup')
    if not isinstance(lk, MergeSelector):
      return False
    sel = prod.inputs[0]
    if lk.is_boolean:
      return graph.is_bool_stream(sel) or graph.is_builtin_scalar_stream(
          sel, strict_builtin=True
      )
    dom = _selector_tag_domain(graph, sel)
    if dom is None:
      return lk.default_index is not None and graph.is_bool_stream(sel)
    try:
      if lk.default_index is not None:
        for v in dom:
          _ = common.tag_key(v) in lk.arms
        return True
      return all(common.tag_key(v) in lk.arms for v in dom)
    except (TypeError, ValueError, RuntimeError):
      return False
  return False


def _demote_merge_to_switch(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    node: Node,
    sel_s: Stream,
    lookup: MergeSelector,
    protected_nodes: frozenset[Node],
    root_ids: frozenset[int],
    arm_cond_ids: frozenset[int],
    eof_ids: frozenset[int],
    clock_meta_ids: frozenset[int],
) -> bool:
  """Demotes an exhaustive `merge` to `switch` by lifting total control arms."""
  # Key soundness invariants:
  # 1. Only 1-periodic constants, matching unnamed `when`/`whennot(sel_s, x)`
  #    leaves, and pure total control ops exclusive to this `merge`'s cone are
  #    lifted. Multi-element polymorphic statics have `producer(s) is None` and
  #    are rejected so per-arm cursor rates never change.
  # 2. Explicitly user-named streams (e.g. `whennot(..., name='complement')`)
  #    are never unwrapped or lifted so `Scheduler.run_graph(..., streams=...)`
  #    observes their exact subclocked traces.
  # 3. Any `post`-derived unwrapped leaf aborts demotion because `switch` pulls
  #    every arm eagerly and would propagate early EOF from inactive arms.
  # 4. All mutations happen in place on the finalized `Graph`; the caller
  #    returns `restart_pass=True` so `check_clocks` and DCE refresh at once.
  arm_streams = node.inputs[1:]
  lifted_by_id: dict[int, Node] = {}
  rewired_inputs: dict[int, tuple[Stream, ...]] = {}
  new_arms: list[Stream] = []
  unwrapped_leaves: list[Stream] = []
  used_when = False

  def lift_stream(
      stream: Stream,
      pred: tuple[bool, frozenset[TagKey], bool],
      arm_clk: clock.Clock,
      visiting: set[int],
  ) -> Stream | None:
    nonlocal used_when
    const_s = graph.one_periodic_stream(stream)
    if const_s is not None:
      return const_s
    unwrapped = _unwrap_matching_when(graph, clocks, node, stream, sel_s, pred)
    if unwrapped is not None:
      if graph.has_explicit_name(stream):
        return None
      used_when = True
      unwrapped_leaves.append(unwrapped)
      return unwrapped
    if common.is_tautological_selector(pred):
      return stream
    prod = graph.producer(stream)
    if (
        prod is None
        or prod in protected_nodes
        or stream.id in root_ids
        or stream.id in arm_cond_ids
        or stream.id in clock_meta_ids
        or graph.has_explicit_name(stream)
        or prod.id in visiting
        or clocks.node_clock(prod) != arm_clk
        or clocks.stream_clock(stream) != arm_clk
        or not _is_total_control_op(graph, prod)
    ):
      return None
    if prod.id in lifted_by_id:
      return stream
    visiting.add(prod.id)
    lifted_ins: list[Stream] = []
    for in_s in prod.inputs:
      mapped = lift_stream(in_s, pred, arm_clk, visiting)
      if mapped is None:
        return None
      lifted_ins.append(mapped)
    visiting.discard(prod.id)
    lifted_by_id[prod.id] = prod
    rewired_inputs[prod.id] = tuple(lifted_ins)
    return stream

  for arm_idx, arm_h in enumerate(arm_streams):
    pred = graph.normalize_when_selector(sel_s, lookup.arm_selector(arm_idx))
    arm_clk = clocks.input_clock(node, arm_idx + 1)
    lifted_arm = lift_stream(arm_h, pred, arm_clk, set())
    if lifted_arm is None:
      return False
    new_arms.append(lifted_arm)

  if not used_when and not lifted_by_id:
    return False
  if eof_ids and any(s.id in eof_ids for s in unwrapped_leaves):
    return False
  for ln in lifted_by_id.values():
    if any(
        cons is not node and cons.id not in lifted_by_id
        for cons in graph.consumers(ln.output)
    ):
      return False

  for lid, ln in lifted_by_id.items():
    ln.arms = node.arms
    graph.rewire_node(ln, inputs=rewired_inputs[lid], resets=ln.resets)
  _set_node_primitive(
      graph,
      node,
      'switch',
      inputs=(sel_s, *new_arms),
      kwargs=dict(node.kwargs),
  )
  return True


def _factor_switch_guard(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    node: Node,
    sel_s: Stream,
    lookup: MergeSelector,
    sel_domain: tuple[Any, ...] | None,
    protected_nodes: frozenset[Node],
    root_ids: frozenset[int],
    arm_cond_ids: frozenset[int],
    eof_ids: frozenset[int],
    clock_meta_ids: frozenset[int],
) -> bool:
  """Factors a shared leading `ifthenelse` guard out of an exhaustive `switch`."""
  # Rewrites `switch(s, ite(c, t_0, e_0), ..., ite(c, t_k, e_k))` into
  # `ite(c, switch(s, t_...), switch(s, e_...))` (collapsing either branch via
  # `_collapse_mux_arms` whenever all its arms agree or equal `sel_s`).
  # Finalized `Graph`s disallow `add_node()`, so factoring is strictly in place:
  # the cost gate `len(reusable) > needed_switches` simultaneously guarantees
  # strict node-count reduction AND enough exclusive, unnamed `ite` nodes to
  # repurpose as the 0, 1, or 2 residual `switch` nodes.
  arm_streams = node.inputs[1:]
  if len(arm_streams) < 2:
    return False
  node_clk = clocks.node_clock(node)
  arm_ites: list[Node | None] = []
  by_cond: dict[int, tuple[Stream, list[Node]]] = {}
  for arm_h in arm_streams:
    prod = graph.producer(arm_h)
    if (
        prod is not None
        and not prod.is_stateful
        and prod.is_primitive('ifthenelse')
        and len(prod.inputs) == 3
        and clocks.node_clock(prod) == node_clk
    ):
      arm_ites.append(prod)
      cond_s = prod.inputs[0]
      entry = by_cond.setdefault(cond_s.id, (cond_s, []))
      if (
          prod not in protected_nodes
          and arm_h is not sel_s
          and arm_h.id not in root_ids
          and arm_h.id not in arm_cond_ids
          and arm_h.id not in clock_meta_ids
          and prod.arms == node.arms
          and graph.consumers(arm_h) == (node,)
          and not graph.has_explicit_name(arm_h)
          and all(existing is not prod for existing in entry[1])
      ):
        entry[1].append(prod)
    else:
      arm_ites.append(None)

  candidates = sorted(
      by_cond.values(), key=lambda item: len(item[1]), reverse=True
  )
  for cond_s, reusable in candidates:
    if not reusable:
      continue
    then_arms: list[Stream] = []
    else_arms: list[Stream] = []
    orig_eof_ids: set[int] = set()
    if eof_ids:
      for s in node.inputs:
        if s.id in eof_ids:
          orig_eof_ids.add(s.id)
    for arm_h, prod in zip(arm_streams, arm_ites):
      if prod is not None and prod.inputs[0] is cond_s:
        then_arms.append(prod.inputs[1])
        else_arms.append(prod.inputs[2])
        if eof_ids:
          for s in prod.inputs:
            if s.id in eof_ids:
              orig_eof_ids.add(s.id)
      else:
        then_arms.append(arm_h)
        else_arms.append(arm_h)
    then_val = _collapse_mux_arms(
        graph,
        clocks,
        node,
        sel_s,
        lookup,
        then_arms,
        sel_domain,
        clock_meta_ids,
    )
    else_val = _collapse_mux_arms(
        graph,
        clocks,
        node,
        sel_s,
        lookup,
        else_arms,
        sel_domain,
        clock_meta_ids,
    )
    needed_switches = (then_val is None) + (else_val is None)
    if len(reusable) <= needed_switches:
      continue
    if eof_ids and orig_eof_ids:
      kept_ids: set[int] = {cond_s.id}
      if then_val is not None:
        kept_ids.add(then_val.id)
      else:
        kept_ids.add(sel_s.id)
        kept_ids.update(s.id for s in then_arms)
      if else_val is not None:
        kept_ids.add(else_val.id)
      else:
        kept_ids.add(sel_s.id)
        kept_ids.update(s.id for s in else_arms)
      # Allow dropping an exclusive `ite` output when all its EOF inputs remain.
      replaced_ite_ids = {p.output.id for p in reusable}
      if not (orig_eof_ids - replaced_ite_ids) <= kept_ids:
        continue

    pool = iter(reusable)
    pfx = '/'.join(seg for seg, _ in node.prefixes)
    sw_name = f'{pfx}/switch' if pfx else 'switch'

    def materialize_branch(
        collapsed: Stream | None,
        branch_arms: Sequence[Stream],
        *,
        _pool: Iterator[Node] = pool,
        _sw_name: str = sw_name,
    ) -> Stream:
      if collapsed is not None:
        return collapsed
      sw_node = next(_pool)
      sw_node.prefixes = node.prefixes
      sw_node.node_scopes = node.node_scopes
      sw_node.name = _sw_name
      sw_node.output.name = _sw_name
      _set_node_primitive(
          graph,
          sw_node,
          'switch',
          inputs=(sel_s, *branch_arms),
          kwargs={'lookup': lookup},
      )
      return sw_node.output

    then_s = materialize_branch(then_val, then_arms)
    else_s = materialize_branch(else_val, else_arms)
    _set_node_primitive(
        graph,
        node,
        'ifthenelse',
        inputs=(cond_s, then_s, else_s),
        kwargs={},
    )
    return True
  return False


def _is_const_false_reset_stream(graph: Graph, r_s: Stream) -> bool:
  """Returns True when `r_s` is constant `False` under `when`/`whennot`."""
  val = graph.const_bool(graph.unwrap_when(r_s))
  return val is not None and not val


def _prune_trailing_const_false_resets(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    node: Node,
    eof_ids: frozenset[int],
) -> bool:
  """Drops trailing constant-`False` resets while preserving subclock anchors."""
  # Only *trailing* entries may be truncated because `Node.arms_at_reset(idx)`
  # indexes `node.resets` positionally. On `BASE_CLOCK` all trailing `False`
  # resets drop freely. On subclocks (`not node_clk.is_base`) three invariants
  # must hold before dropping `node.resets[idx]`:
  # 1. `clock.py` requires `len(node.resets) >= 1` on subclocked stateful nodes.
  # 2. At least one *concrete* (non-polymorphic) reset must remain in `kept` so
  #    nodes whose user resets are all polymorphic static keep their concrete
  #    activation carrier (`match.py` / `host_job_source` clock anchoring).
  # 3. If the dropped reset sits at `node_clk`, either `node.arms` spans full
  #    `node_clk` depth (`arms_cover_node_clk`) or another concrete reset in
  #    `kept` pins `node_clk`, preventing nested non-arm `reset(when(c, False))`
  #    scopes from collapsing to a coarser ancestor clock.
  if (
      not node.is_stateful
      or not node.resets
      or graph.is_resets_lowered_for(common.Timing.SYNC)
      or graph.is_resets_lowered_for(common.Timing.ASYNC)
  ):
    return False
  node_clk = clocks.node_clock(node)
  arms_cover_node_clk = (
      not node_clk.is_base and clocks.arms_clock(node) == node_clk
  )

  end = len(node.resets)
  while end > 0:
    idx = end - 1
    r_s = node.resets[idx]
    if not _is_const_false_reset_stream(graph, r_s) or (
        eof_ids and r_s.id in eof_ids
    ):
      break
    if not node_clk.is_base:
      kept = node.resets[:idx]
      if not any(not graph.is_polymorphic_static(prev) for prev in kept):
        break
      if (
          clocks.reset_clock(node, idx) == node_clk
          and not arms_cover_node_clk
          and not any(
              not graph.is_polymorphic_static(kept[i])
              and clocks.reset_clock(node, i) == node_clk
              for i in range(idx)
          )
      ):
        break
    end = idx
  if end == len(node.resets):
    return False
  graph.rewire_node(node, inputs=node.inputs, resets=node.resets[:end])
  return True


def _simplify_static_stream(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    node: Node,
    root_ids: frozenset[int],
    arm_cond_ids: frozenset[int],
    eof_ids: frozenset[int],
    clock_meta_ids: frozenset[int],
) -> Stream | None:
  """Dematerializes a `static_stream` whose resets are all constant `False`."""
  # Replacing a subclocked `static_stream` with its underlying polymorphic
  # static `Stream` is safe only when every consumer's clock remains pinned:
  # cross-clock `current(b, out_s, default)` relies on `out_s`'s cadence to
  # decide latch ticks, while non-`merge`-arm consumers need at least one other
  # concrete rate input or same-clock reset so their clock cannot collapse.
  if (
      not node.is_static_stream()
      or graph.is_resets_lowered_for(common.Timing.SYNC)
      or graph.is_resets_lowered_for(common.Timing.ASYNC)
  ):
    return None
  source = node.kwargs.get('source')
  if not isinstance(source, Stream) or not source.static:
    return None
  out_s = node.output
  if (
      out_s.id in root_ids
      or out_s.id in arm_cond_ids
      or out_s.id in clock_meta_ids
  ):
    return None
  if eof_ids and any(r.id in eof_ids for r in node.resets):
    return None
  if not all(_is_const_false_reset_stream(graph, r) for r in node.resets):
    return None
  node_clk = clocks.node_clock(node)
  for cons in graph.consumers(out_s):
    if cons.is_auto() and cons.inputs and cons.inputs[0] is out_s:
      return None
    if (
        cons.is_primitive('buffer')
        and len(cons.inputs) >= 3
        and cons.inputs[0] is out_s
        and (
            clocks.node_clock(cons) != node_clk
            or graph.is_polymorphic_static(cons.inputs[1])
        )
    ):
      return None
  if not node_clk.is_base:
    for cons in graph.consumers(out_s):
      if (
          cons.is_positive_shift()
          and cons.inputs
          and cons.inputs[0] is out_s
          and clocks.node_clock(cons) != node_clk
      ):
        return None
      if (
          cons.is_primitive('current')
          and len(cons.inputs) >= 2
          and cons.inputs[1] is out_s
          and clocks.node_clock(cons) != node_clk
      ):
        return None
      if (
          cons.is_primitive('buffer')
          and len(cons.inputs) >= 3
          and (cons.inputs[1] is out_s or cons.inputs[2] is out_s)
          and clocks.node_clock(cons) != node_clk
      ):
        return None
      only_merge_arm = (
          cons.is_primitive('merge')
          and cons.inputs
          and cons.inputs[0] is not out_s
          and all(r is not out_s for r in cons.resets)
      )
      if only_merge_arm:
        continue
      cons_clk = clocks.node_clock(cons)
      has_other_anchor = any(
          s is not out_s and not graph.is_polymorphic_static(s)
          for s in cons.rate_inputs()
      ) or any(
          r is not out_s
          and not graph.is_polymorphic_static(r)
          and clocks.reset_clock(cons, i) == cons_clk
          for i, r in enumerate(cons.resets)
      )
      if not has_other_anchor:
        return None
  return source


def _simplify_mux(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    node: Node,
    eof_ids: frozenset[int],
    protected_nodes: frozenset[Node],
    root_ids: frozenset[int],
    arm_cond_ids: frozenset[int],
    clock_meta_ids: frozenset[int],
) -> tuple[Stream | None, bool, bool]:
  """Folds/normalizes muxes, demotes pure-control `merge`, and factors guards.

  Under uniform static clock polymorphism, each arm of `merge` maintains an
  independent cursor over any un-sampled multi-element static `Stream`. Only
  `switch` arms (pulled in lockstep every tick), 1-periodic constant arms
  (value-invariant under downsampling), tautological single-arm predicates, and
  explicit `when`/`whennot(sel_s, payload)` arms on the same `node_clock` may
  be unwrapped.

  Args:
    graph: Finalized Stage-1 `Graph` being optimized.
    clocks: Inferred `ClockAnalysis` for `graph`.
    node: Candidate `merge` or `switch` `Node`.
    eof_ids: Stream IDs in the transitive forward cone of any `post` node.
    protected_nodes: Explicit `extra_roots` nodes that must not be mutated.
    root_ids: Root stream IDs that must remain live.
    arm_cond_ids: Stream IDs referenced by any `ArmScope.cond`.
    clock_meta_ids: Stream IDs referenced by clock annotations/constraints.

  Returns:
    `(replacement, rewired, restart_pass)` where `restart_pass` is `True` when
    upstream nodes were structurally rewritten in place so clock analysis and
    DCE should refresh immediately.
  """
  if graph.is_lifted_bool_merge(node.output):
    return None, False, False
  lookup = node.kwargs.get('lookup')
  if not isinstance(lookup, MergeSelector) or len(node.inputs) < 2:
    return None, False, False
  sel_s = node.inputs[0]
  arm_streams = node.inputs[1:]

  def unwrap_arm(arm_idx: int) -> Stream | None:
    arm_h = arm_streams[arm_idx]
    if node.op == 'switch':
      return arm_h
    const_arm = graph.one_periodic_stream(arm_h)
    if const_arm is not None:
      return const_arm
    pred = graph.normalize_when_selector(sel_s, lookup.arm_selector(arm_idx))
    if common.is_tautological_selector(pred):
      return arm_h
    return _unwrap_matching_when(graph, clocks, node, arm_h, sel_s, pred)

  # 0. Constant selector: pick the active arm (keeping KeyError intact).
  has_sel_val, sel_val = graph.const_value(sel_s)
  if has_sel_val:
    try:
      sel_idx = lookup(sel_val)
    except (KeyError, TypeError, ValueError):
      sel_idx = None
    if sel_idx is not None:
      cand = arm_streams[sel_idx]
      if _clock_compatible(clocks, node, cand, clock_meta_ids):
        return cand, False, False

  sel_domain: tuple[Any, ...] | None = None
  if lookup.is_boolean or lookup.default_index is not None:
    is_exhaustive = True
  else:
    sel_domain = _selector_tag_domain(graph, sel_s)
    try:
      is_exhaustive = sel_domain is not None and all(
          common.tag_key(val) in lookup.arms for val in sel_domain
      )
    except (TypeError, ValueError, RuntimeError):
      is_exhaustive = False

  # 1-2. Exhaustive identity or uniform mux collapse.
  if is_exhaustive:
    unwrapped = [unwrap_arm(i) for i in range(len(arm_streams))]
    collapsed = _collapse_mux_arms(
        graph,
        clocks,
        node,
        sel_s,
        lookup,
        unwrapped,
        sel_domain,
        clock_meta_ids,
    )
    if collapsed is not None:
      return collapsed, False, False

  # 3. Normalize exhaustive tag-mapped boolean merge/switch to is_boolean=True.
  if not lookup.is_boolean and graph.is_bool_stream(sel_s):
    t_idx = lookup.arms.get((True, True), lookup.default_index)
    f_idx = lookup.arms.get((True, False), lookup.default_index)
    if (
        t_idx is not None
        and f_idx is not None
        and (
            t_idx != f_idx
            or node.op == 'switch'
            or (
                graph.is_polymorphic_static(arm_streams[t_idx])
                and arm_streams[t_idx].is_one_periodic
            )
        )
        and not (
            eof_ids
            and node.op == 'switch'
            and any(
                s.id in eof_ids
                for idx, s in enumerate(arm_streams)
                if idx not in {t_idx, f_idx}
            )
        )
    ):
      node.kwargs['lookup'] = MergeSelector(is_boolean=True)
      graph.rewire_node(
          node,
          inputs=(node.inputs[0], arm_streams[t_idx], arm_streams[f_idx]),
          resets=node.resets,
      )
      replacement, _, restart = _simplify_mux(
          graph,
          clocks,
          node,
          eof_ids,
          protected_nodes,
          root_ids,
          arm_cond_ids,
          clock_meta_ids,
      )
      return replacement, True, restart

  # 4. Demote exhaustive `merge` with pure total-control arms to `switch`.
  if is_exhaustive and node.op == 'merge':
    if _demote_merge_to_switch(
        graph,
        clocks,
        node,
        sel_s,
        lookup,
        protected_nodes,
        root_ids,
        arm_cond_ids,
        eof_ids,
        clock_meta_ids,
    ):
      return None, True, True

  # 5. Factor shared leading `ifthenelse` guards out of exhaustive `switch`.
  if is_exhaustive and node.op == 'switch':
    if _factor_switch_guard(
        graph,
        clocks,
        node,
        sel_s,
        lookup,
        sel_domain,
        protected_nodes,
        root_ids,
        arm_cond_ids,
        eof_ids,
        clock_meta_ids,
    ):
      return None, True, True

  return None, False, False


_CseBucketKey = tuple[Any, ...]


def _cse_value_key(val: Any) -> Any:
  """Returns a hashable coarsening key consistent with `_same_kwarg_value`."""
  val_type = type(val)
  if (
      val is None
      or val_type is bool
      or val_type is int
      or val_type is str
      or val_type is bytes
  ):
    return (val_type, val)
  if val_type is float or val_type is complex:
    return (val_type, 'nan') if val != val else (val_type, val)  # pylint: disable=comparison-with-itself
  if payload.is_nan_scalar(val):
    return (val_type, 'nan')
  if isinstance(val, tuple):
    return (val_type, tuple(_cse_value_key(x) for x in val))
  if isinstance(val, frozenset):
    return (val_type, frozenset(_cse_value_key(x) for x in val))
  if val_type is slice:
    return (
        val_type,
        _cse_value_key(val.start),
        _cse_value_key(val.stop),
        _cse_value_key(val.step),
    )
  if isinstance(val, payload.DynamicSlot):
    return (val_type, val.index)
  if isinstance(val, payload.CombCallPlan):
    return (
        val_type,
        _cse_value_key(val.args_template),
        _cse_value_key(val.kwargs_template),
    )
  if isinstance(val, payload.ContainerTemplate):
    return (
        val_type,
        id(val.rebuild),
        _cse_value_key(val.aux),
        _cse_value_key(val.children),
    )
  if isinstance(val, payload.PyTreeSpec):
    return (val_type, val.num_leaves, _cse_value_key(val.template))
  if val_type is types.MappingProxyType:
    return (
        val_type,
        frozenset(
            (_cse_value_key(k), _cse_value_key(v)) for k, v in val.items()
        ),
    )
  if isinstance(val, (common.WhenSelector, common.MergeSelector)):
    return val_type
  if callable(val):
    return (val_type, id(val))
  if payload.is_array_object(val):
    try:
      shape = getattr(val, 'shape', None)
      dtype = getattr(val, 'dtype', None)
    except (AttributeError, TypeError, ValueError, RuntimeError):
      shape, dtype = None, None
    if (
        isinstance(shape, tuple)
        and not shape
        and val_type.__module__ == 'numpy'
        and dtype is not None
        and getattr(dtype, 'kind', None) != 'O'
    ):
      return (val_type, dtype, _cse_value_key(val.item()))
    return (val_type, id(val))
  if payload.is_mutable_container(val):
    return (val_type, id(val))
  try:
    return (val_type, hash(val))
  except TypeError:
    return val_type


def _cse_bucket(
    node: Node,
    *,
    cross_scope_cse: bool = True,
) -> _CseBucketKey | None:
  """Returns a lightweight identity bucket for pure CSE, or `None`."""
  if node.is_stateful or not (
      node.is_primitive('when', 'whennot', 'merge', 'switch')
      or common.is_pure_step_func(node.step_func)
  ):
    return None
  if (
      node.is_primitive('when', 'whennot', 'merge', 'switch')
      and len(node.inputs) < 2
  ):
    return None
  if cross_scope_cse:
    scope_key = None
  else:
    scope_key = (
        tuple(p for p, _ in node.prefixes),
        tuple(sid for sid, _ in node.node_scopes),
    )
  if node.is_primitive('when', 'whennot'):
    s0, s1 = node.inputs[0], node.inputs[1]
    return (
        'when',
        scope_key,
        None if s0.is_one_periodic else s0.id,
        None if s1.is_one_periodic else s1.id,
    )
  if node.is_primitive('merge', 'switch'):
    sel_s = node.inputs[0]
    key_stream_id = None if sel_s.is_one_periodic else sel_s.id
    return (node.op, scope_key, key_stream_id)
  if node.is_primitive('is_', 'is_not'):
    key_stream_id = next(
        (h.id for h in node.inputs if not h.is_one_periodic),
        None,
    )
    return (node.op, scope_key, key_stream_id)
  inputs_key = tuple(
      ('c', _cse_value_key(h.const_value)) if h.is_one_periodic else h.id
      for h in node.inputs
  )
  kw = node.kwargs
  if not kw:
    kwargs_key = ()
  elif len(kw) == 1:
    k, v = next(iter(kw.items()))
    kwargs_key = ((k, _cse_value_key(v)),)
  else:
    kwargs_key = tuple((k, _cse_value_key(kw[k])) for k in sorted(kw))
  return (node.op, scope_key, inputs_key, kwargs_key)


def _common_scoped_prefix(
    a: tuple[tuple[Any, int], ...], b: tuple[tuple[Any, int], ...]
) -> tuple[tuple[Any, int], ...]:
  """Returns the longest matching prefix of `(key, reset_depth)` stacks."""
  out: list[tuple[Any, int]] = []
  for (ka, da), (kb, db) in zip(a, b):
    if ka != kb:
      break
    out.append((ka, min(da, db)))
  return tuple(out)


def _hoist_cse_metadata(graph: Graph, existing: Node, merged: Node) -> None:
  """Hoists `existing` to the common prefix & scope shared with `merged`."""
  old_scope_ids = {sid for sid, _ in existing.node_scopes} | {
      sid for sid, _ in merged.node_scopes
  }
  new_scopes = _common_scoped_prefix(existing.node_scopes, merged.node_scopes)
  kept_scope_ids = {sid for sid, _ in new_scopes}
  existing.node_scopes = new_scopes
  existing.cse_scope_ids = frozenset(
      existing.cse_scope_ids
      | merged.cse_scope_ids
      | (old_scope_ids - kept_scope_ids)
  )
  new_prefixes = _common_scoped_prefix(existing.prefixes, merged.prefixes)
  if new_prefixes != existing.prefixes:
    old_pfx = '/'.join(seg for seg, _ in existing.prefixes)
    new_pfx = '/'.join(seg for seg, _ in new_prefixes)
    old_name = existing.name
    if old_pfx and old_name.startswith(f'{old_pfx}/'):
      leaf = old_name[len(old_pfx) + 1 :]
      new_name = f'{new_pfx}/{leaf}' if new_pfx else leaf
      if existing.output.name == old_name:
        was_explicit = graph.is_explicit_stream_name(existing.output, old_name)
        existing.output.name = new_name
        if was_explicit:
          graph.add_stream_name(existing.output, old_name)
      existing.name = new_name
    existing.prefixes = new_prefixes


def _same_identity_operand(a: Any, b: Any) -> bool:
  """Returns True when two `is_`/`is_not` operands share object identity."""
  if isinstance(a, Stream) and isinstance(b, Stream):
    return a is b or (
        a.is_one_periodic
        and b.is_one_periodic
        and a.const_value is b.const_value
    )
  if isinstance(a, Stream):
    return a.is_one_periodic and a.const_value is b
  if isinstance(b, Stream):
    return b.is_one_periodic and a is b.const_value
  return a is b


def _same_pure_node(graph: Graph, a: Node, b: Node) -> bool:
  """Returns True when two pure nodes in the same bucket are equivalent."""
  if a.is_primitive('when', 'whennot') and b.is_primitive('when', 'whennot'):
    return (
        stream_lib.same_stream_or_const(a.inputs[0], b.inputs[0])
        and stream_lib.same_stream_or_const(a.inputs[1], b.inputs[1])
        and graph.normalize_when_selector(
            a.inputs[0], a.kwargs.get('selector'), op=a.op
        )
        == graph.normalize_when_selector(
            b.inputs[0], b.kwargs.get('selector'), op=b.op
        )
    )
  if a.op != b.op or not common.same_step_func(a.step_func, b.step_func):
    return False
  if a.is_primitive('merge', 'switch'):
    if a.is_primitive('merge') and (
        graph.is_lifted_bool_merge(a.output)
        != graph.is_lifted_bool_merge(b.output)
    ):
      return False
    la, lb = a.kwargs.get('lookup'), b.kwargs.get('lookup')
    if (
        not isinstance(la, MergeSelector)
        or not isinstance(lb, MergeSelector)
        or la.is_boolean != lb.is_boolean
        or not stream_lib.same_stream_or_const(a.inputs[0], b.inputs[0])
    ):
      return False
    if la.is_boolean:
      return (
          len(a.inputs) == 3
          and len(b.inputs) == 3
          and all(
              stream_lib.same_stream_or_const(ha, hb)
              for ha, hb in zip(a.inputs[1:], b.inputs[1:])
          )
      )
    if la.arms.keys() != lb.arms.keys() or (
        (la.default_index is None) != (lb.default_index is None)
    ):
      return False
    def same_mux_arm(idx_a: int, idx_b: int) -> bool:
      arm_a = a.inputs[1 + idx_a]
      arm_b = b.inputs[1 + idx_b]
      if not stream_lib.same_stream_or_const(arm_a, arm_b):
        return False
      # Multi-element polymorphic static arms hold one StreamPort cursor per
      # port, so distinct tag partitions (`case(0, 1)` vs `case(0); case(1)`)
      # advance at different rates and cannot share CSE identity.
      if a.is_primitive('merge') and (
          (graph.is_polymorphic_static(arm_a) and not arm_a.is_one_periodic)
          or (graph.is_polymorphic_static(arm_b) and not arm_b.is_one_periodic)
      ):
        return la.arm_selector(idx_a) == lb.arm_selector(idx_b)
      return True

    if la.default_index is not None and not same_mux_arm(
        la.default_index, lb.default_index
    ):
      return False
    if a.is_primitive('switch'):
      if len(a.inputs) != len(b.inputs):
        return False
      used_a = set(la.arms.values())
      if la.default_index is not None:
        used_a.add(la.default_index)
      used_b = set(lb.arms.values())
      if lb.default_index is not None:
        used_b.add(lb.default_index)
      if len(used_a) != len(a.inputs) - 1 or len(used_b) != len(b.inputs) - 1:
        extra_a = [
            a.inputs[1 + i]
            for i in range(len(a.inputs) - 1)
            if i not in used_a
        ]
        extra_b = [
            b.inputs[1 + i]
            for i in range(len(b.inputs) - 1)
            if i not in used_b
        ]
        if len(extra_a) != len(extra_b) or not all(
            stream_lib.same_stream_or_const(ha, hb)
            for ha, hb in zip(extra_a, extra_b)
        ):
          return False
    return all(
        same_mux_arm(idx_a, lb.arms[tag_k]) for tag_k, idx_a in la.arms.items()
    )
  if a.is_primitive('is_', 'is_not'):
    if (
        payload.CALL_PLAN_KWARG in a.kwargs and len(a.kwargs) > 1
    ) or (
        payload.CALL_PLAN_KWARG in b.kwargs and len(b.kwargs) > 1
    ):
      return False
    args_a, kw_a = payload.materialize_comb_call(a.kwargs, a.inputs)
    args_b, kw_b = payload.materialize_comb_call(b.kwargs, b.inputs)
    return (
        len(args_a) == len(args_b)
        and kw_a.keys() == kw_b.keys()
        and all(
            _same_identity_operand(xa, xb) for xa, xb in zip(args_a, args_b)
        )
        and all(_same_identity_operand(kw_a[k], kw_b[k]) for k in kw_a)
    )
  return (
      len(a.inputs) == len(b.inputs)
      and _same_kwargs(a.kwargs, b.kwargs)
      and all(
          stream_lib.same_stream_or_const(ha, hb)
          for ha, hb in zip(a.inputs, b.inputs)
      )
  )


def _simplify_once(
    graph: Graph,
    clocks: clock.ClockAnalysis,
    protected_nodes: frozenset[Node],
    root_ids: frozenset[int] = frozenset(),
    *,
    cross_scope_cse: bool = True,
) -> bool:
  """Runs one pass of algebraic simplification and combinational CSE."""
  changed = False
  cse_buckets: dict[_CseBucketKey, list[Node]] = {}
  eof_ids = _may_truncate_eof(graph)
  arm_cond_set: set[int] = set()
  for n in graph.nodes:
    for scope in n.arms:
      arm_cond_set.add(graph.resolve_stream(scope.cond).id)
  arm_cond_ids = frozenset(arm_cond_set)
  clock_meta_ids = _collect_clock_metadata_ids(graph)
  # Graphs reaching this pass are causal in the Kahn domain (see
  # `optimize_graph`), so this order is topological in either domain.
  order = analysis.causal_node_order(
      graph, domain=common.Domain.KAHN, clocks=clocks
  )
  for node in order:
    if node in protected_nodes:
      bucket_key = _cse_bucket(node, cross_scope_cse=cross_scope_cse)
      if bucket_key is not None:
        cse_buckets.setdefault(bucket_key, []).append(node)
      continue

    replacement: Stream | None = None
    skip_clock_compat = False
    if node.is_stateful:
      replacement = _simplify_static_stream(
          graph,
          clocks,
          node,
          root_ids,
          arm_cond_ids,
          eof_ids,
          clock_meta_ids,
      )
      if replacement is not None:
        skip_clock_compat = True
      elif _prune_trailing_const_false_resets(graph, clocks, node, eof_ids):
        changed = True
    else:
      # Guard every fold with builtin identity (`is_primitive` / `is_step_of`)
      # so user `@psyre_comb` ops colliding with builtin names are
      # never mis-folded.
      if node.is_primitive('ifthenelse'):
        replacement = _simplify_ifthenelse(graph, node)
      elif node.is_primitive('when', 'whennot'):
        replacement, rewired = _simplify_when(graph, node)
        if rewired:
          changed = True
      elif node.is_primitive('merge', 'switch'):
        replacement, rewired, restart = _simplify_mux(
            graph,
            clocks,
            node,
            eof_ids,
            protected_nodes,
            root_ids,
            arm_cond_ids,
            clock_meta_ids,
        )
        if rewired:
          changed = True
        if restart:
          return True
      elif node.op in _SIMPLIFY_BOOL_OPS and node.is_stream_op():
        replacement = _simplify_bool_op(graph, clocks, node)

    if (
        replacement is not None
        and replacement is not node.output
        and (
            skip_clock_compat
            or _clock_compatible(clocks, node, replacement, clock_meta_ids)
        )
        and _preserves_eof(node, replacement, eof_ids)
    ):
      graph.replace_stream(node.output, replacement)
      changed = True
      continue

    bucket_key = _cse_bucket(node, cross_scope_cse=cross_scope_cse)
    if bucket_key is not None:
      bucket = cse_buckets.setdefault(bucket_key, [])
      node_clk = clocks.node_clock(node)
      existing = next(
          (
              cand
              for cand in bucket
              if _same_pure_node(graph, cand, node)
              and clocks.node_clock(cand) == node_clk
              and _clock_compatible(clocks, node, cand.output, clock_meta_ids)
          ),
          None,
      )
      if existing is not None:
        _hoist_cse_metadata(graph, existing, node)
        graph.replace_stream(node.output, existing.output)
        changed = True
      else:
        bucket.append(node)
  return changed


def optimize_graph(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
    cross_scope_cse: bool = True,
) -> Graph:
  """Optimizes a finalized Graph in place (algebraic folding, CSE, and DCE).

  Iterates sound algebraic simplification (constant/identity `ifthenelse`,
  constant/identity/uniform `merge`/`switch`, always-active `when`/`whennot`,
  boolean identities/double negation, and boolean mux/when selector
  normalization), pure combinational CSE, and dead-code elimination to a fixed
  point. Respects uniform clock polymorphism (`∀ ?a. ?a`) on all unpinned
  static `Stream`s: polymorphic statics replace `Node`s only on `BASE_CLOCK`
  (`base`), un-sampled multi-element `merge` arms are never collapsed to a
  single cursor, CSE merges nodes only with identical execution and output
  clocks, and folds never drop eagerly-pulled `post`-derived streams or
  unhandled static mux tags. Leaves graphs containing instantaneous causality
  cycles or static clock errors untouched so diagnostics remain exact. Cycles
  are those of the Kahn domain in either domain, so a `Domain.SCOTT` graph with
  a cycle through `post` is left untouched too.

  Args:
    graph: Finalized Psyre `Graph` to optimize.
    extra_roots: Optional iterable of additional root streams, nodes, or names
      to keep alive. Explicit `Node` objects in `extra_roots` are not replaced.
    cross_scope_cse: When `True` (default), CSE merges equivalent pure nodes
      across `@psyre_node` / `push_prefix` boundaries and hoists the retained
      node to their common enclosing scope and prefix. When `False`, CSE is
      restricted to nodes sharing the same prefix and `NodeScope` stack so
      hierarchical scope boundaries stay intact (for example, in schematic
      visualization).

  Returns:
    The optimized `graph`.
  """
  graph.require_finalized()
  if isinstance(extra_roots, str):
    raise TypeError(
        'extra_roots must be an iterable of streams/nodes/names, not a bare '
        'str.'
    )
  extra_list = None if extra_roots is None else list(extra_roots)
  protected_nodes = frozenset(
      item for item in (extra_list or ()) if isinstance(item, Node)
  )
  eliminate_dead_code(graph, extra_roots=extra_list)
  requested_names = [
      item for item in (extra_list or ()) if isinstance(item, str)
  ]
  named_roots: dict[str, tuple[Stream, tuple[str, ...]]] = {}
  if requested_names:
    for req, stream in graph.resolve_named_streams(requested_names).items():
      named_roots[req] = (stream, graph.stream_names(stream))
  # Cycles are classified as in the Kahn domain whatever the domain of `graph`:
  # under `Domain.SCOTT`, a graph with a cycle through `post` is also returned
  # here, before any simplification.
  cached_clocks: clock.ClockAnalysis | None = None
  if any(n.is_auto() for n in graph.nodes):
    try:
      cached_clocks = clock.check_clocks(graph)
    except clock.ClockError:
      return graph
    if (
        analysis.find_instantaneous_cycle(
            graph, domain=common.Domain.KAHN, clocks=cached_clocks
        )
        is not None
    ):
      return graph
  elif (
      analysis.find_instantaneous_cycle(graph, domain=common.Domain.KAHN)
      is not None
  ):
    return graph
  while True:
    if cached_clocks is not None:
      clocks = cached_clocks
      cached_clocks = None
    else:
      try:
        clocks = clock.check_clocks(graph)
      except clock.ClockError:
        return graph
    root_ids = frozenset(
        s.id for s in graph.collect_root_streams(extra_list)
    )
    if not _simplify_once(
        graph,
        clocks,
        protected_nodes,
        root_ids,
        cross_scope_cse=cross_scope_cse,
    ):
      return graph
    # Re-attach explicit `extra_roots` names whose stream matched a default
    # `prod.op` (skipped by `replace_stream`'s `is_explicit_stream_name` filter)
    # so `resolve_named_streams` still resolves them across DCE passes.
    for req_name, (orig_stream, orig_names) in named_roots.items():
      target = graph.resolve_stream(orig_stream)
      if target is not orig_stream:
        for s_name in orig_names:
          if s_name == req_name or (
              '/' not in req_name and s_name.rsplit('/', 1)[-1] == req_name
          ):
            graph.add_stream_name(target, s_name, forwarded=True)
    eliminate_dead_code(graph, extra_roots=extra_list)
