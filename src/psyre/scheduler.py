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
import functools
import logging
import types
from typing import Any, Concatenate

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
    UNSET,
    active_builder,
    active_scheduler,
    is_any_order_step_func,
    is_builtin_primitive_step,
    is_side_effect_step_func,
    logger,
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
  if isinstance(streams, (str, bytes, bytearray)):
    raise TypeError(
        'streams must be an iterable of stream names, not a bare str/bytes.'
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
  """Read-only descriptor delegating class access to the active Scheduler."""

  _name: str
  _attr: str

  def __init__(self, fget: Callable[[Scheduler], T] | None = None):
    self._fget = fget

  def __set_name__(self, owner: type[Any], name: str) -> None:
    del owner
    self._name = name
    self._attr = f'_{name}'

  def __get__(self, obj: Scheduler | None, objtype: Any = None) -> T:
    cls = Scheduler if objtype is None else objtype
    target = cls.current() if obj is None else obj
    if self._fget is not None:
      return self._fget(target)
    return getattr(target, self._attr)

  def __set__(self, obj: Scheduler, value: T) -> None:
    del value
    raise AttributeError(
        f"attribute '{self._name}' of '{type(obj).__name__}' objects is "
        'read-only'
    )


class _SchedulerMethod[**P, R]:
  """Descriptor binding a method to `obj` or call-time `cls.current()`."""

  def __init__(self, func: Callable[Concatenate[Scheduler, P], R]):
    self._func = func
    functools.update_wrapper(self, func)

  def __get__(
      self, obj: Scheduler | None, objtype: Any = None
  ) -> Callable[P, R]:
    if obj is not None:
      return types.MethodType(self._func, obj)
    cls = Scheduler if objtype is None else objtype
    func = self._func

    @functools.wraps(func)
    def bound(*args: P.args, **kwargs: P.kwargs) -> R:
      return func(cls.current(), *args, **kwargs)

    return bound


class Scheduler:
  """Stage-2 demand-driven, resumable coroutine scheduler.

  Executes finalized Psyre dataflow graphs either one-shot (`Scheduler.run()`,
  `Scheduler.run_graph()`) or incrementally across growing horizons via
  context-managed sessions (`with Scheduler(graph=g) as s:`,
  `with Scheduler.open(prog) as s:`) or `close=False` + `Scheduler.resume()` +
  `Scheduler.close()`.

  After any step, `deadlocked` is True when a slot of the requested outputs is
  in a circular or starved wait (`Verdict.CIRCULAR`), and `truncated`
  (read-only) is True when a slot of the requested outputs waits beyond the
  current horizon (`Verdict.HORIZON`). Read on the class, both read the active
  Scheduler.
  """

  deadlocked = _SchedulerAttr[bool]()
  graph = _SchedulerAttr[Graph]()
  timing = _SchedulerAttr[Timing]()
  domain = _SchedulerAttr[Domain]()
  # pylint: disable=protected-access
  truncated = _SchedulerAttr[bool](lambda s: s._horizon_cut > 0)
  horizon = _SchedulerAttr[int](
      lambda s: s._last_horizon if s._engine is None else s._engine.horizon
  )
  is_open = _SchedulerAttr[bool](
      lambda s: not s._closed and s._engine is not None
  )
  # pylint: enable=protected-access

  def __init__(
      self,
      timing: Timing | Any = UNSET,
      graph: Graph | None = None,
      *,
      domain: Domain | Any = UNSET,
      streams: Iterable[str] | None = None,
      clocks: ClockAnalysis | None = None,
      retain_all: bool = False,
  ):
    """Initializes a Scheduler session starting at `horizon == 0`."""
    if timing is UNSET:
      resolved_timing = (
          Timing.SYNC if graph is None else (graph.timing or Timing.SYNC)
      )
    else:
      resolved_timing = timing
    if domain is UNSET:
      resolved_domain = Domain.KAHN if graph is None else graph.domain
    else:
      resolved_domain = domain
    require_timing_and_domain('Scheduler', resolved_timing, resolved_domain)
    if (
        graph is not None
        and graph.timing is not None
        and resolved_timing is not graph.timing
    ):
      raise ValueError(
          f'Scheduler timing {resolved_timing} does not match '
          f'graph.timing {graph.timing}.'
      )
    stream_names = _normalize_streams_arg(streams)
    self._timing: Timing = resolved_timing
    self._domain: Domain = resolved_domain
    self._last_horizon: int = 0
    self._deadlocked: bool = False
    self._horizon_cut: int = 0
    self._running: bool = False
    self._closed: bool = False
    self._retain_all: bool = bool(retain_all)
    self._graph: Graph = (
        Graph(timing=resolved_timing, domain=resolved_domain)
        if graph is None
        else graph
    )
    self._streams: tuple[str, ...] | None = stream_names
    self._clocks: ClockAnalysis | None = clocks
    self._exec_graph: Graph | None = None
    self._named: dict[str, Stream] | None = None
    self._requested: tuple[Stream, ...] = ()
    self._engine: RuntimeEngine | None = None

  def __enter__(self) -> Scheduler:
    if self._closed:
      raise RuntimeError('Cannot enter a closed Scheduler session.')
    self._ensure_open()
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    del exc_type, exc_val, exc_tb
    self.close()

  def __del__(self) -> None:
    engine = getattr(self, '_engine', None)
    if engine is None or engine.is_closed:
      return
    sched_var = active_scheduler
    token = None
    if sched_var is not None:
      try:
        token = sched_var.set(self)
      except BaseException:  # pylint: disable=broad-exception-caught
        token = None
    try:
      engine._close_internal()  # pylint: disable=protected-access
    except BaseException:  # pylint: disable=broad-exception-caught
      pass
    finally:
      if token is not None and sched_var is not None:
        try:
          sched_var.reset(token)
        except BaseException:  # pylint: disable=broad-exception-caught
          pass
    self._engine = None
    self._closed = True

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

  def _run_ambient(self, horizon: int, close: bool) -> Any:
    """Opens `self`, binds it as ambient scheduler, and steps to `horizon`."""
    self._ensure_open()
    active_scheduler.set(self)
    try:
      return self.resume(horizon=horizon)
    finally:
      if close:
        self.close()

  @classmethod
  def _open_program(
      cls,
      caller: str,
      main_func: Callable[..., Any],
      *args: Any,
      timing: Timing | None = Timing.SYNC,
      domain: Domain = Domain.KAHN,
      causality_analysis: bool = True,
      clock_calculus: bool = True,
      streams: Iterable[str] | None = None,
      optimize: bool = True,
      retain_all: bool = False,
      **kwargs: Any,
  ) -> Scheduler:
    """Builds and checks Stage 1 and returns a Scheduler ready to open."""
    cls._require_not_reentrant()
    require_timing_and_domain(
        caller,
        timing,
        domain,
        timing_may_be_none=True,
        forwards_kwargs=True,
    )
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
    if clock_calculus and any(n.is_abstract_buffer() for n in graph.nodes):
      clocks = check_clocks(graph)
      if causality_analysis:
        check_causality(graph, clocks=clocks)
    else:
      if causality_analysis:
        check_causality(graph)
      clocks = check_clocks(graph) if clock_calculus else None
    return cls(
        graph=graph,
        streams=stream_names,
        clocks=clocks,
        retain_all=retain_all,
    )

  @classmethod
  def open(
      cls,
      main_func: Callable[..., Any],
      *args: Any,
      timing: Timing | None = Timing.SYNC,
      domain: Domain = Domain.KAHN,
      causality_analysis: bool = True,
      clock_calculus: bool = True,
      streams: Iterable[str] | None = None,
      optimize: bool = True,
      retain_all: bool = False,
      **kwargs: Any,
  ) -> Scheduler:
    """Builds and checks Stage 1 and returns an open session at horizon 0."""
    sched = cls._open_program(
        'Scheduler.open',
        main_func,
        *args,
        timing=timing,
        domain=domain,
        causality_analysis=causality_analysis,
        clock_calculus=clock_calculus,
        streams=streams,
        optimize=optimize,
        retain_all=retain_all,
        **kwargs,
    )
    sched._ensure_open()  # pylint: disable=protected-access
    return sched

  @classmethod
  def run(
      cls,
      main_func: Callable[..., Any],
      *args: Any,
      horizon: int = _DEFAULT_HORIZON,
      timing: Timing | None = Timing.SYNC,
      domain: Domain = Domain.KAHN,
      causality_analysis: bool = True,
      clock_calculus: bool = True,
      streams: Iterable[str] | None = None,
      optimize: bool = True,
      close: bool = True,
      retain_all: bool = False,
      **kwargs: Any,
  ) -> Any:
    """Constructs and checks Stage 1, then runs Stage 2 up to `horizon`."""
    validate_non_negative_int(horizon, 'horizon')
    sched = cls._open_program(
        'Scheduler.run',
        main_func,
        *args,
        timing=timing,
        domain=domain,
        causality_analysis=causality_analysis,
        clock_calculus=clock_calculus,
        streams=streams,
        optimize=optimize,
        retain_all=retain_all,
        **kwargs,
    )
    return sched._run_ambient(horizon, close)  # pylint: disable=protected-access

  @classmethod
  def run_graph(
      cls,
      graph: Graph | None = None,
      *,
      horizon: int = _DEFAULT_HORIZON,
      domain: Domain | None = None,
      streams: Iterable[str] | None = None,
      clocks: ClockAnalysis | None = None,
      close: bool = True,
      retain_all: bool = False,
  ) -> Any:
    """Executes Stage 2 scheduling on a finalized `Graph` up to `horizon`."""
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
        graph=graph,
        domain=exec_domain,
        streams=stream_names,
        clocks=clocks,
        retain_all=retain_all,
    )
    return sched._run_ambient(horizon, close)  # pylint: disable=protected-access

  def is_active_run(self) -> bool:
    """Returns True while Stage-2 computations are actively executing."""
    return self._running

  def channel_of(self, stream: Stream) -> SlotChannel | None:
    """Returns the per-session `SlotChannel` for `stream`, if active."""
    if self._engine is None:
      return None
    resolved = (self._exec_graph or self._graph).resolve_stream(stream)
    return self._engine.channel_of(resolved, create=False)

  def reset_runtime_state(self) -> None:
    """Closes any active Stage-2 engine so the Scheduler can be restarted."""
    if self._running:
      raise RuntimeError(
          'Cannot reset a Scheduler session while a step is actively running.'
      )
    self._graph.require_finalized()
    try:
      self.close()
    finally:
      self._exec_graph = None
      self._named = None
      self._requested = ()
      self._last_horizon = 0
      self._deadlocked = False
      self._horizon_cut = 0
      self._closed = False

  def _ensure_open(self) -> RuntimeEngine:
    """Lowers `self._graph` once and initializes `self._engine` at horizon 0."""
    if self._closed:
      raise RuntimeError('Scheduler session is closed.')
    if self._engine is not None:
      return self._engine
    self._graph.require_finalized()
    named = (
        None
        if self._streams is None
        else self._graph.resolve_named_streams(self._streams)
    )
    work_graph = self._graph
    work_clocks: ClockAnalysis | None = self._clocks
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
        and work_clocks is not None
        and not any(
            is_side_effect_step_func(n.step_func) for n in ordered_nodes
        )
    ):
      fused_by_spawn_id, _ = _group_sibling_merges(exec_graph, ordered_nodes)
    else:
      fused_by_spawn_id = {}
    requested = self._requested_outputs(exec_graph, named)
    if self._domain is Domain.KAHN and not self._retain_all:
      retained_ids = {s.id for s in requested}
    else:
      retained_ids = None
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
        demand_streams=None if self._retain_all else requested,
    )
    self._exec_graph = exec_graph
    self._named = named
    self._requested = requested
    self._engine = engine
    return engine

  @_SchedulerMethod
  def resume(
      self,
      horizon: int | None = None,
      *,
      steps: int | None = None,
  ) -> Any:
    """Advances this session incrementally and returns traces up to `horizon`."""
    self._require_not_reentrant()
    if self._closed:
      raise RuntimeError('Cannot resume a closed Scheduler session.')
    if horizon is not None and steps is not None:
      raise ValueError('Specify either horizon or steps, not both.')
    current_horizon = self.horizon
    if steps is not None:
      validate_non_negative_int(steps, 'steps')
      target = current_horizon + steps
    elif horizon is not None:
      validate_non_negative_int(horizon, 'horizon')
      if horizon < current_horizon:
        raise ValueError(
            f'Cannot resume backwards from horizon {current_horizon} to '
            f'{horizon}.'
        )
      target = horizon
    else:
      target = current_horizon + 1
    engine = self._ensure_open()
    token = active_scheduler.set(self)
    try:
      self._running = True
      try:
        engine.advance(target)
      finally:
        self._running = False
      self._report_unfinished(self._requested)
      return self._extract_traces_for(self._named)
    except BaseException:
      if engine.is_closed:
        self._deadlocked = False
        self._horizon_cut = 0
        self._engine = None
        self._closed = True
      raise
    finally:
      self._last_horizon = engine.horizon
      active_scheduler.reset(token)

  @_SchedulerMethod
  def traces(
      self,
      *,
      since: int = 0,
      streams: Iterable[str] | None = None,
  ) -> Any:
    """Returns a read-only trace snapshot at `horizon` without stepping."""
    validate_non_negative_int(since, 'since')
    stream_names = _normalize_streams_arg(streams)
    if self._closed:
      raise RuntimeError('Scheduler session is closed.')
    curr = active_scheduler.get()
    if (
        active_builder.get() is not None
        or self._running
        or (curr is not None and curr.is_active_run())
    ):
      raise RuntimeError(
          'traces() cannot be called while Stage 1 or a Stage-2 step is active.'
      )
    if stream_names is not None:
      named = self._graph.resolve_named_streams(stream_names)
    elif self._named is None and self._streams is not None:
      named = self._graph.resolve_named_streams(self._streams)
    else:
      named = self._named
    return self._extract_traces_for(named, since=since)

  @_SchedulerMethod
  def close(self) -> None:
    """Idempotently unwinds live operator generators and closes this session."""
    if self._running:
      raise RuntimeError(
          'Cannot close a Scheduler session while a step is actively running.'
      )
    if self._closed:
      return
    self._closed = True
    engine = self._engine
    if engine is not None:
      self._last_horizon = engine.horizon
      token = active_scheduler.set(self)
      try:
        self._running = True
        try:
          engine.close()
        finally:
          self._running = False
      finally:
        active_scheduler.reset(token)
        self._engine = None

  def _extract_traces_for(
      self,
      named: dict[str, Stream] | None = None,
      *,
      since: int = 0,
  ) -> Any:
    """Materializes stream traces against the active graph's alias/output map."""
    target_graph = self._exec_graph or self._graph
    target_graph.require_finalized()
    engine = self._engine

    def trace_of(stream: Stream) -> list[Any]:
      resolved = target_graph.resolve_stream(stream)
      vals = [] if engine is None else engine.trace(resolved)
      return vals[since:] if since else vals

    if named is not None:
      return {name: trace_of(stream) for name, stream in named.items()}
    return map_output_leaves(trace_of, target_graph.output)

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
          engine.horizon,
      )
