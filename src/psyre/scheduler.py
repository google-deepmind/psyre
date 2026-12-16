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
"""Psyre Stage-2 demand-driven coroutine scheduler.

Executes finalized dataflow graphs across implemented `(Timing, Domain)` modes
(`Timing.SYNC` Lustre-style synchronous streams with `Absent` or `Timing.ASYNC`
dense Kahn Process Network streams, under either `Domain.KAHN` in-order
execution or `Domain.SCOTT` out-of-order slot execution) on the unified
event-loop-free `psyre.scott.RuntimeEngine`.
"""

from __future__ import annotations

import collections
from collections.abc import (
    Callable,
    Iterable,
    Sequence,
)
import logging
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import (
    causal_node_order,
    check_causality,
)
from psyre.builder import (
    build_graph,
    lower_resets,
    requires_clock_analysis,
)
from psyre.clock import (
    ClockAnalysis,
    ClockError,
    check_clocks,
)
from psyre.clock_lowering import (
    find_unmaterialized_clock_sym,
    lower_buffers,
    materialize_unifiers,
)
from psyre.clock_solver import PeriodicStep
from psyre.common import (
    Domain,
    MergeSelector,
    Timing,
    active_builder,
    active_scheduler,
    is_any_order_step_func,
    is_builtin_primitive_step,
    is_side_effect_step_func,
    logger,
    require_implemented_domain,
    require_timing_and_domain,
    validate_non_negative_int,
)
from psyre.graph import (
    Graph,
    Node,
    map_output_leaves,
)
from psyre.scott import (
    ClockCondition,
    RuntimeEngine,
    Verdict,
    step_func_for,
)
from psyre.stream import SlotChannel, Stream

# pylint: enable=g-importing-member,g-multiple-import


def _is_standard_reader(node: Node) -> bool:
  """Returns True when `node` reads input ports with known cursor rules."""
  step_func = node.step_func
  return (
      is_builtin_primitive_step(node.op, step_func)
      or hasattr(step_func, '_psyre_inst_func')
      or bool(getattr(step_func, '_psyre_standard_reader', False))
  )


def _always_select(_: Any) -> bool:
  return True


def _clock_conditions(
    graph: Graph,
    nodes: Iterable[Node],
    *,
    clocks: ClockAnalysis | None = None,
) -> dict[int, tuple[ClockCondition, ...]]:
  """Returns clock conditions for per-tick stateful `Domain.SCOTT` nodes."""
  per_tick = [
      node
      for node in nodes
      if node.is_stateful and is_any_order_step_func(step_func_for(node))
  ]
  if not per_tick:
    return {}
  if clocks is None:
    clocks = check_clocks(graph)
  conditions: dict[int, tuple[ClockCondition, ...]] = {}
  for node in per_tick:
    steps = clocks.node_clock(node).steps
    conds: list[ClockCondition] = []
    # Coalesce leading unreset `PeriodicStep`s on `BASE_CLOCK` into one static
    # boolean stream so `nth_active_tick` avoids spurious reset dependencies.
    lead_word = None
    idx = 0
    while (
        idx < len(steps)
        and isinstance(steps[idx], PeriodicStep)
        and not steps[idx].reset_scope
    ):
      w = steps[idx].word
      lead_word = w if lead_word is None else (lead_word >> w)
      idx += 1
    if lead_word is not None:
      conds.append(
          ClockCondition(Stream(lead_word.to_static_sequence()), bool)
      )
    needs_reset_fallback = False
    for step in steps[idx:]:
      if isinstance(step, PeriodicStep):
        if step.selector is not None and not graph.is_polymorphic_static(
            step.selector
        ):
          sel = step.selector
        else:
          sel = None
      elif getattr(step, 'delay_offset', 0) > 0:
        sel = getattr(step, 'shifted_selector', None)
      else:
        sel = step.selector
      if sel is None:
        needs_reset_fallback = True
        break
      conds.append(ClockCondition(sel, step.to_when_selector()))
    if needs_reset_fallback:
      active_reset = next(
          (r for r in node.resets if not graph.is_polymorphic_static(r)),
          None,
      )
      if active_reset is None:
        raise ClockError(
            f'Cannot derive Domain.SCOTT clock condition for {node.name!r} '
            f'on clock {clocks.node_clock(node)} without a lowered reset '
            'stream.',
            node=node,
        )
      conditions[node.output.id] = (
          ClockCondition(active_reset, _always_select),
      )
    else:
      conditions[node.output.id] = tuple(conds)
  return conditions


def _normalize_streams_arg(
    streams: Iterable[str] | None,
) -> tuple[str, ...] | None:
  """Validates `streams` (rejecting bare `str`) and copies it to a tuple."""
  if streams is None:
    return None
  if isinstance(streams, str):
    raise TypeError(
        'streams must be an iterable of stream names, not a bare str.'
    )
  return tuple(streams)


def _post_eof_stream_ids(graph: Graph) -> frozenset[int]:
  """Returns stream IDs in the transitive forward cone of any `post` node."""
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


def _group_sibling_merges(
    graph: Graph,
    ordered_nodes: Sequence[Node],
) -> tuple[dict[int, tuple[Node, ...]], frozenset[int]]:
  """Groups causally independent sibling `merge` nodes sharing `(sel, lookup)`.

  A subset of `merge` nodes sharing `(selector_id, arity, lookup)` (and free of
  `post`-truncated arms) can execute in one Stage-2 driver without changing the
  Stage-1 IR whenever no member can reach another member through instantaneous
  dependencies (DAG contraction convexity).

  Args:
    graph: Lowered finalized `Graph` about to execute in Stage 2.
    ordered_nodes: Nodes of `graph` in valid `causal_node_order`.

  Returns:
    `(fused_by_spawn_id, fused_member_ids)` mapping the last member's `Node.id`
    (the driver spawn point) to the full fused `tuple[Node, ...]`, plus the set
    of all member `Node.id`s belonging to any fused group.
  """
  eof_ids = _post_eof_stream_ids(graph)
  buckets: dict[Any, list[Node]] = {}
  for node in ordered_nodes:
    if (
        node.is_stateful
        or node.resets
        or not node.is_primitive('merge')
        or len(node.inputs) < 2
    ):
      continue
    lookup = node.kwargs.get('lookup')
    if not isinstance(lookup, MergeSelector):
      continue
    # Exclude merges with any `post`-derived arm: an unready lookahead arm
    # would suspend the shared driver and block sibling outputs.
    if eof_ids and any(s.id in eof_ids for s in node.inputs[1:]):
      continue
    key = (
        node.inputs[0].id,
        len(node.inputs),
        lookup.is_boolean,
        lookup.default_index,
        frozenset(lookup.arms.items()),
    )
    buckets.setdefault(key, []).append(node)

  multi_buckets = [b for b in buckets.values() if len(b) >= 2]
  if not multi_buckets:
    return {}, frozenset()

  inst_succ: dict[int, list[Node]] = {}
  for node in graph.nodes:
    for s in node.instantaneous_input_streams():
      prod = graph.producer(s)
      if prod is not None:
        inst_succ.setdefault(prod.id, []).append(node)

  reach_cache: dict[int, frozenset[int]] = {}

  def inst_reach(start_id: int) -> frozenset[int]:
    cached = reach_cache.get(start_id)
    if cached is not None:
      return cached
    visited: set[int] = set()
    stack = list(inst_succ.get(start_id, ()))
    while stack:
      curr = stack.pop()
      if curr.id not in visited:
        visited.add(curr.id)
        stack.extend(inst_succ.get(curr.id, ()))
    res = frozenset(visited)
    reach_cache[start_id] = res
    return res

  # DAG contraction acyclicity: because `bucket` is in `causal_node_order`,
  # later `cand` cannot reach any earlier `member` instantaneously; checking
  # `cand.id not in inst_reach(member.id)` is therefore both necessary and
  # sufficient so the contracted supernode stays acyclic. Spawning at `grp[-1]`
  # guarantees every instantaneous producer of every member has already run.
  fused_by_spawn_id: dict[int, tuple[Node, ...]] = {}
  fused_members: set[int] = set()
  for bucket in multi_buckets:
    groups: list[list[Node]] = []
    for cand in bucket:
      placed = False
      for grp in groups:
        if all(cand.id not in inst_reach(member.id) for member in grp):
          grp.append(cand)
          placed = True
          break
      if not placed:
        groups.append([cand])
    for grp in groups:
      if len(grp) >= 2:
        grp_tuple = tuple(grp)
        fused_by_spawn_id[grp_tuple[-1].id] = grp_tuple
        for member in grp_tuple:
          fused_members.add(member.id)
  return fused_by_spawn_id, frozenset(fused_members)


_DEFAULT_HORIZON = 4


class _SchedulerAttr[T]:
  """Descriptor delegating class access to the active Scheduler instance."""

  _attr: str

  def __set_name__(self, owner: type[Any], name: str) -> None:
    del owner
    self._attr = f'_{name}'

  def __get__(self, obj: Scheduler | None, objtype: Any = None) -> T:
    target = Scheduler.current() if obj is None else obj
    return getattr(target, self._attr)

  def __set__(self, obj: Scheduler, value: T) -> None:
    setattr(obj, self._attr, value)


class Scheduler:
  """Stage-2 coroutine scheduler executing finalized Psyre dataflow Graphs.

  After a run, `deadlocked` is True when a slot of the requested outputs is in
  a circular or starved wait (`Verdict.CIRCULAR`), and `truncated` (read-only)
  is True when a slot of the requested outputs waits beyond the horizon
  (`Verdict.HORIZON`). Read on the class, both read the active Scheduler.
  """

  deadlocked = _SchedulerAttr[bool]()
  truncated = _SchedulerAttr[bool]()
  graph = _SchedulerAttr[Graph]()
  timing = _SchedulerAttr[Timing]()
  domain = _SchedulerAttr[Domain]()

  @property
  def horizon(self) -> int:
    """Returns the finite execution horizon configured for this Scheduler."""
    return self._horizon

  def __init__(
      self,
      timing: Timing = Timing.SYNC,
      horizon: int = _DEFAULT_HORIZON,
      graph: Graph | None = None,
      *,
      domain: Domain = Domain.KAHN,
  ):
    """Initializes a Scheduler instance with its own Stage-2 runtime state."""
    require_timing_and_domain('Scheduler', timing, domain)
    validate_non_negative_int(horizon, 'horizon')
    require_implemented_domain(timing, domain)
    self._timing: Timing = timing
    self._domain: Domain = domain
    self._horizon: int = horizon
    self._deadlocked: bool = False
    self._horizon_cut: int = 0
    self._running: bool = False
    self._graph: Graph = (
        Graph(timing=timing, domain=domain) if graph is None else graph
    )
    self._engine: RuntimeEngine | None = None

  @property
  def _truncated(self) -> bool:
    """Read-only backing of `truncated`."""
    return self._horizon_cut > 0

  @classmethod
  def current(cls) -> Scheduler:
    """Returns the ambient active Scheduler instance."""
    sched = active_scheduler.get()
    if sched is None:
      sched = cls()
      active_scheduler.set(sched)
    return sched

  @classmethod
  def _require_not_reentrant(cls) -> None:
    """Rejects nested Stage-1 or Stage-2 Scheduler invocations."""
    if active_builder.get() is not None:
      raise RuntimeError(
          'Re-entrant Scheduler execution inside an active Stage-1 graph '
          'build is not allowed.'
      )
    curr = active_scheduler.get()
    if curr is not None and curr.is_active_run():
      raise RuntimeError(
          'Re-entrant Scheduler execution inside an active Stage-2 run is '
          'not allowed.'
      )

  @classmethod
  def run(
      cls,
      main_func: Callable[..., Any],
      *args: Any,
      horizon: int = _DEFAULT_HORIZON,
      timing: Timing = Timing.SYNC,
      domain: Domain = Domain.KAHN,
      causality_analysis: bool = True,
      clock_calculus: bool = True,
      streams: Iterable[str] | None = None,
      optimize: bool = True,
      **kwargs: Any,
  ) -> Any:
    """Constructs and checks the Psyre graph (Stage 1), then runs it (Stage 2)."""
    cls._require_not_reentrant()
    require_timing_and_domain(
        'Scheduler.run',
        timing,
        domain,
        timing_may_be_none=True,
        forwards_kwargs=True,
    )
    validate_non_negative_int(horizon, 'horizon')
    if not clock_calculus and timing is not Timing.ASYNC:
      raise ValueError(
          'Clock analysis is mandatory under Timing.SYNC; '
          'clock_calculus=False is only supported under Timing.ASYNC.'
      )
    stream_names = _normalize_streams_arg(streams)
    graph = build_graph(
        main_func,
        *args,
        timing=timing,
        domain=domain,
        optimize=optimize,
        extra_roots=stream_names,
        **kwargs,
    )
    has_abstract_buffers = any(n.is_abstract_buffer() for n in graph.nodes)
    if has_abstract_buffers and clock_calculus:
      clocks = check_clocks(graph)
      if causality_analysis:
        check_causality(graph, clocks=clocks)
    else:
      if causality_analysis:
        check_causality(graph)
      clocks = check_clocks(graph) if clock_calculus else None
    return cls.run_graph(
        graph, horizon=horizon, streams=stream_names, clocks=clocks
    )

  @classmethod
  def run_graph(
      cls,
      graph: Graph | None = None,
      *,
      horizon: int = _DEFAULT_HORIZON,
      domain: Domain | None = None,
      streams: Iterable[str] | None = None,
      clocks: ClockAnalysis | None = None,
  ) -> Any:
    """Executes Stage 2 scheduling on a fresh Scheduler instance."""
    cls._require_not_reentrant()
    validate_non_negative_int(horizon, 'horizon')
    stream_names = _normalize_streams_arg(streams)
    if graph is None:
      graph = cls.current().graph
    graph.require_finalized()
    exec_timing = graph.timing or Timing.SYNC
    exec_domain = graph.domain if domain is None else domain
    require_timing_and_domain('Scheduler.run_graph', exec_timing, exec_domain)
    sched = cls(
        timing=exec_timing,
        domain=exec_domain,
        horizon=horizon,
        graph=graph,
    )
    active_scheduler.set(sched)
    return sched._execute(streams=stream_names, clocks=clocks)

  def is_active_run(self) -> bool:
    """Returns True while Stage-2 computations are actively executing."""
    return self._running

  def channel_of(self, stream: Stream) -> SlotChannel | None:
    """Returns the per-session `SlotChannel` for `stream`, if active."""
    if self._engine is None:
      return None
    return self._engine.channel_of(stream, create=False)

  def reset_runtime_state(self) -> None:
    """Clears any active Stage-2 engine reference."""
    self._graph.require_finalized()
    if self._engine is not None:
      self._engine.close()
      self._engine = None

  def _extract_traces_for(
      self,
      target_graph: Graph,
      named: dict[str, Stream] | None = None,
      *,
      pad_bottom: bool = False,
  ) -> Any:
    """Materializes stream traces against `target_graph`'s alias/output map."""
    target_graph.require_finalized()
    if pad_bottom and (
        active_builder.get() is not None or self.is_active_run()
    ):
      raise RuntimeError(
          'extract_traces(pad_bottom=True) can only be used after a Scheduler '
          'run completes.'
      )

    def trace_of(stream: Stream) -> list[Any]:
      resolved = target_graph.resolve_stream(stream)
      if resolved.static:
        return resolved.trace(self._horizon)
      if self._engine is not None:
        return self._engine.trace(resolved)
      return []

    if named is not None:
      return {name: trace_of(stream) for name, stream in named.items()}
    return map_output_leaves(trace_of, target_graph.output)

  def extract_traces(
      self,
      named: dict[str, Stream] | None = None,
      *,
      pad_bottom: bool = False,
  ) -> Any:
    """Materializes stream traces for named streams or graph output."""
    return self._extract_traces_for(
        self._graph, named, pad_bottom=pad_bottom
    )

  def _execute(
      self,
      *,
      streams: tuple[str, ...] | None = None,
      clocks: ClockAnalysis | None = None,
  ) -> Any:
    """Runs Stage-2 execution on `RuntimeEngine` and extracts traces."""
    named = (
        None
        if streams is None
        else self._graph.resolve_named_streams(streams)
    )
    work_graph = self._graph
    work_clocks: ClockAnalysis | None = clocks
    if work_clocks is None and self._timing is Timing.SYNC:
      work_clocks = check_clocks(work_graph)
    if work_clocks is not None:
      if (
          work_clocks.unifiers
          or work_clocks.buffer_plans
          or work_graph.clock_annotations
          or work_graph.clock_constraints
      ):
        sym_name = find_unmaterialized_clock_sym(
            work_graph, work_clocks, ignore_unifiers=True
        )
        if sym_name is not None:
          raise ClockError(
              f'Cannot execute unmaterialized ClockSymStep {sym_name!r}; '
              'materialize abstract clock symbols via '
              'materialize_unifiers(..., sym_streams=...) before running.'
          )
      if work_clocks.unifiers:
        work_graph = materialize_unifiers(work_graph, work_clocks)
        work_clocks = check_clocks(work_graph)
      if work_clocks.buffer_plans:
        work_graph = lower_buffers(work_graph, work_clocks)
        work_clocks = check_clocks(work_graph)
      exec_graph = lower_resets(work_graph, work_clocks)
    else:
      if requires_clock_analysis(self._graph):
        raise ClockError(
            'ASYNC execution with subclocked resets, static streams, '
            'current() inputs, buffer() predicates, abstract buffers, '
            'shift_reg(), or clock constraints requires '
            'clock analysis (pass clock_calculus=True to Scheduler.run() or '
            'clocks=... to Scheduler.run_graph()).'
        )
      exec_graph = self._graph

    ordered_nodes = causal_node_order(exec_graph, domain=self._domain)
    # Under `Domain.KAHN`, fuse causally independent sibling `merge` nodes
    # when free of side-effect mutations and backed by clock analysis.
    if (
        self._domain is Domain.KAHN
        and (self._timing is Timing.SYNC or clocks is not None)
        and not any(
            is_side_effect_step_func(n.step_func) for n in ordered_nodes
        )
    ):
      fused_by_spawn_id, _ = _group_sibling_merges(exec_graph, ordered_nodes)
    else:
      fused_by_spawn_id = {}
    requested = self._requested_outputs(exec_graph, named)
    retained_ids = (
        {s.id for s in requested} if self._domain is Domain.KAHN else None
    )
    if self._domain is Domain.SCOTT and self._timing is Timing.SYNC:
      clock_conditions = _clock_conditions(
          exec_graph,
          ordered_nodes,
          clocks=work_clocks if exec_graph is work_graph else None,
      )
    else:
      clock_conditions = None
    engine = RuntimeEngine(
        ordered_nodes,
        is_standard_reader=_is_standard_reader,
        timing=self._timing,
        domain=self._domain,
        clock_conditions=clock_conditions,
        fused_by_spawn_id=fused_by_spawn_id,
        retained_ids=retained_ids,
    )
    self._deadlocked = False
    self._horizon_cut = 0
    self._engine = engine
    try:
      self._running = True
      try:
        engine.advance(self._horizon)
      finally:
        try:
          engine.close()
        finally:
          self._running = False
      self._report_unfinished(requested)
      return self._extract_traces_for(exec_graph, named)
    finally:
      self._engine = None

  def _requested_outputs(
      self, target_graph: Graph, named: dict[str, Stream] | None
  ) -> tuple[Stream, ...]:
    """Returns the streams whose traces a run returns, once each."""
    leaves = (
        target_graph.output_streams() if named is None else named.values()
    )
    resolved = (target_graph.resolve_stream(s) for s in leaves)
    return tuple({s.id: s for s in resolved}.values())

  def _report_unfinished(self, outputs: Iterable[Stream]) -> None:
    """Sets `deadlocked` and `truncated` from unfilled slots of `outputs`."""
    engine = self._engine
    assert engine is not None
    debug = logger.isEnabledFor(logging.DEBUG)
    cut = 0
    stuck: dict[str, int] = {}
    for stream in outputs:
      for why in engine.unfinished(stream).values():
        if why.verdict is Verdict.HORIZON:
          cut += 1
        else:
          reason = engine.describe(why) if debug else ''
          stuck[reason] = stuck.get(reason, 0) + 1
    self._horizon_cut = cut
    self._deadlocked = bool(stuck)
    if not debug:
      return
    for reason, count in stuck.items():
      logger.debug(
          'Deadlock detected: %d unfilled slot(s) of the requested outputs: %s',
          count,
          reason,
      )
    if cut:
      logger.debug(
          'Truncated by the horizon: %d unfilled slot(s) of the requested '
          'outputs wait for ticks at or beyond the horizon (%d)',
          cut,
          self._horizon,
      )
