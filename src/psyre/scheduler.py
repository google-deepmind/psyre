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

Executes finalized dataflow graphs under both timings, `Timing.SYNC`
(synchronous Lustre-style cycle stepping; Halbwachs et al., *Proc. IEEE* 1991)
and `Timing.ASYNC` (demand-driven Kahn Process Network coroutines; Kahn,
*IFIP* 1974; Kahn & MacQueen, *IFIP* 1977), in `Domain.KAHN` with one coroutine
per node. Under `Timing.SYNC`, a `Domain.SCOTT` graph runs instead on the Scott
engine (`psyre.scott.ScottEngine`), which computes each value of a stream once,
in any order.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
import inspect
import logging
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import (
    causal_node_order,
    check_causality,
    node_instantaneous_inputs,
)
from psyre.builder import (
    build_graph,
    lower_resets,
    requires_clock_analysis,
)
from psyre.clock import (
    BASE_CLOCK,
    Clock,
    ClockAnalysis,
    ClockError,
    ClockStep,
    check_clocks,
    ground_polymorphic_clock,
)
from psyre.clock_lowering import lower_buffers, materialize_unifiers
from psyre.clock_solver import (
    BufferPlan,
    ClockSymStep,
    PeriodicStep,
    try_shift_concrete_steps,
)
from psyre.common import (
    Absent,
    Domain,
    MergeSelector,
    RingBuffer,
    Timing,
    UNREADY,
    active_builder,
    active_scheduler,
    is_any_order_step_func,
    is_builtin_primitive_step,
    is_side_effect_step_func,
    logger,
    next_start_flag,
    require_implemented_domain,
    require_timing_and_domain,
    validate_non_negative_int,
)
from psyre.graph import (
    Graph,
    Node,
    map_output_leaves,
)
from psyre.scott import ClockCondition, ScottEngine, Verdict
from psyre.stream import Stream, StreamPort

# pylint: enable=g-importing-member,g-multiple-import


def _resolve_barrier_fut(fut: asyncio.Future[None]) -> None:
  if not fut.done():
    fut.set_result(None)


class _CycleBarrier:
  """Synchronizes active SYNC tasks at each tick boundary in causal order."""

  def __init__(self, scheduler: Scheduler):
    self._scheduler = scheduler
    self._waiting: list[tuple[int, asyncio.Future[None]]] = []

  @property
  def waiting_count(self) -> int:
    return len(self._waiting)

  def maybe_release(self) -> None:
    if self._waiting and len(self._waiting) >= len(
        self._scheduler._tasks  # pylint: disable=protected-access
    ):
      loop = asyncio.get_running_loop()
      waiters = sorted(self._waiting, key=lambda item: item[0])
      self._waiting = []
      for _, fut in waiters:
        loop.call_soon(_resolve_barrier_fut, fut)

  async def wait(self, order_idx: int) -> None:
    fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    self._waiting.append((order_idx, fut))
    if len(self._waiting) >= len(
        self._scheduler._tasks  # pylint: disable=protected-access
    ):
      self.maybe_release()
    else:
      self._scheduler._check_deadlock()  # pylint: disable=protected-access
    await fut


def _stream_ready(port: StreamPort) -> bool:
  """Returns True if pulling the next element of port will not block."""
  stream = port.stream
  return stream.static or port.index < stream.pushed_count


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
    graph: Graph, nodes: Iterable[Node]
) -> dict[int, tuple[ClockCondition, ...]]:
  """Returns the clock conditions of the nodes that `ScottEngine` asks.

  These are the nodes with memory whose step function is marked `any_order`:
  run per tick, they may ask for a later tick at which they are active
  (`common.nth_active_tick`), which the engine reads from their clock. The
  clocks of the lowered `graph` are analysed only if it has such a node.

  Args:
    graph: The lowered graph.
    nodes: Its nodes.

  Returns:
    For each such node, by the id of its output stream, the condition of every
    step of its clock, outermost first: an empty tuple for the base clock.
  """
  per_tick = [
      node
      for node in nodes
      if node.is_stateful and is_any_order_step_func(node.step_func)
  ]
  if not per_tick:
    return {}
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
          conds.append(
              ClockCondition(step.selector, step.to_when_selector())
          )
        else:
          needs_reset_fallback = True
          break
      elif getattr(step, 'delay_offset', 0) > 0:
        shifted_sel = getattr(step, 'shifted_selector', None)
        if shifted_sel is not None:
          conds.append(
              ClockCondition(shifted_sel, step.to_when_selector())
          )
        else:
          needs_reset_fallback = True
          break
      else:
        conds.append(ClockCondition(step.selector, step.to_when_selector()))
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
    exec_plans: Mapping[int, BufferPlan] | None = None,
) -> tuple[dict[int, tuple[Node, ...]], frozenset[int]]:
  """Groups causally independent sibling `merge` nodes sharing `(sel, lookup)`.

  A subset of `merge` nodes sharing `(selector_id, arity, lookup, bool(arms))`
  (and free of `post`-truncated arms) can execute in one Stage-2 task without
  changing the Stage-1 IR whenever no member can reach another member through
  instantaneous dependencies (DAG contraction convexity).

  Args:
    graph: Lowered finalized `Graph` about to execute in Stage 2.
    ordered_nodes: Nodes of `graph` in valid `causal_node_order`.
    exec_plans: Optional mapping of abstract buffer `Node.id` to `BufferPlan`,
      used so instantaneous reachability tracks base-clock control streams.

  Returns:
    `(fused_by_spawn_id, fused_member_ids)` mapping the last member's `Node.id`
    (the task spawn point) to the full fused `tuple[Node, ...]`, plus the set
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
    # Exclude merges with any `post`-derived arm: an arm hitting early EOF in
    # a shared task would cancel sibling outputs that have no `post` lookahead.
    if eof_ids and any(s.id in eof_ids for s in node.inputs[1:]):
      continue
    # Include `bool(node.arms)` so every member shares the same ASYNC EOF
    # classification in `_is_waiting_on_completed_producer`.
    key = (
        node.inputs[0].id,
        len(node.inputs),
        lookup.is_boolean,
        lookup.default_index,
        frozenset(lookup.arms.items()),
        bool(node.arms),
    )
    buckets.setdefault(key, []).append(node)

  multi_buckets = [b for b in buckets.values() if len(b) >= 2]
  if not multi_buckets:
    return {}, frozenset()

  inst_succ: dict[int, list[Node]] = {}
  for node in graph.nodes:
    for s in node_instantaneous_inputs(graph, node, exec_plans or None):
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


async def _always_true(tick_id: int) -> bool:
  del tick_id
  return True


async def _always_false(tick_id: int) -> bool:
  del tick_id
  return False


class _ClockTracker:
  """Evaluates concrete `Clock` activation bitstreams on `BASE_CLOCK`.

  Used during direct Stage-2 execution of abstract `buffer` nodes without
  requiring graph-rewriting `lower_buffers()`. All selector `StreamPort`s are
  registered up front in `readers_by_stream` and `cleanups` so stream eviction
  tracks them accurately.
  """

  __slots__ = (
      '_sched',
      '_graph',
      '_clocks',
      '_is_sync',
      '_readers',
      '_cleanups',
      '_stream_by_id',
      '_evals',
      '_cache',
      '_sel_ports',
      '_sel_vals',
      '_delayed_advancers',
  )

  def __init__(
      self,
      scheduler: Scheduler,
      work_graph: Graph,
      work_clocks: ClockAnalysis,
      is_sync: bool,
      readers_by_stream: dict[int, list[Any]],
      cleanups: list[tuple[Stream, Any]],
  ):
    self._sched = scheduler
    self._graph = work_graph
    self._clocks = work_clocks
    self._is_sync = is_sync
    self._readers = readers_by_stream
    self._cleanups = cleanups
    self._stream_by_id: dict[int, Stream] = {
        s.id: s for s in work_graph.streams
    }
    self._evals: dict[Clock, Callable[[int], Awaitable[bool]]] = {}
    self._cache: dict[Clock, tuple[int, bool]] = {}
    self._sel_ports: dict[int, StreamPort] = {}
    self._sel_vals: dict[int, tuple[int, Any]] = {}
    self._delayed_advancers: list[Callable[[int], Awaitable[None]]] = []

  async def advance_delayed(self, tick_id: int) -> None:
    """Advances delayed selector queues after output push for `tick_id`."""
    for adv in self._delayed_advancers:
      await adv(tick_id)

  def _get_port(self, stream: Stream) -> StreamPort:
    port = self._sel_ports.get(stream.id)
    if port is None:
      port = StreamPort(stream)
      self._sel_ports[stream.id] = port
      if not stream.static:
        self._readers.setdefault(stream.id, []).append(port)
        self._cleanups.append((stream, port))
    return port

  async def _pull_stream_once(
      self, stream: Stream, tick_id: int
  ) -> Any:
    cached = self._sel_vals.get(stream.id)
    if cached is not None and cached[0] == tick_id:
      return cached[1]
    port = self._get_port(stream)
    val = await self._sched._pull_fast(port)  # pylint: disable=protected-access
    self._sel_vals[stream.id] = (tick_id, val)
    return val

  def prepare(self, clk: Clock) -> Callable[[int], Awaitable[bool]]:
    """Prepares (and registers ports for) a per-tick evaluator of `clk`."""
    clk = ground_polymorphic_clock(clk)
    existing = self._evals.get(clk)
    if existing is not None:
      return existing
    if clk.is_base:
      self._evals[clk] = _always_true
      return _always_true
    if clk.is_never:
      self._evals[clk] = _always_false
      return _always_false

    steps = BASE_CLOCK.relative_steps(clk)
    assert steps is not None, clk
    parent_clk = Clock(steps=steps[:-1])
    last_step = steps[-1]
    parent_eval = self.prepare(parent_clk)

    if isinstance(last_step, PeriodicStep):
      word = last_step.word
      dyn_rsts: list[
          tuple[Stream, Callable[[int], Awaitable[bool]] | None]
      ] = []
      static_rsts: list[list[Any]] = []
      for rid in last_step.reset_scope:
        rs = self._stream_by_id.get(rid)
        if rs is None:
          continue
        if rs.static and self._graph.producer(rs) is None:
          r_seq = rs.static_sequence
          assert r_seq is not None
          r_clk = self._clocks.resolve_reset_stream_clock(
              rs, owner_stream=last_step.selector, enclosing_clock=parent_clk
          )
          r_eval = self.prepare(r_clk)
          static_rsts.append([r_seq, r_eval, 0])
        else:
          self._get_port(rs)
          r_eval = (
              None
              if self._is_sync
              else self.prepare(self._clocks.stream_clock(rs))
          )
          dyn_rsts.append((rs, r_eval))
      word_it = word.iter_bits()
      pending_rst = False

      async def _eval_periodic(tick_id: int) -> bool:
        nonlocal word_it, pending_rst
        cached = self._cache.get(clk)
        if cached is not None and cached[0] == tick_id:
          return cached[1]
        p_act = await parent_eval(tick_id)
        for rs, r_eval in dyn_rsts:
          if r_eval is None or await r_eval(tick_id):
            rv = await self._pull_stream_once(rs, tick_id)
            if rv is not Absent and bool(rv):
              pending_rst = True
        for st_entry in static_rsts:
          r_seq, r_eval = st_entry[0], st_entry[1]
          if p_act if r_eval is None else await r_eval(tick_id):
            rv = r_seq.value_at(st_entry[2])
            st_entry[2] += 1
            if rv is not Absent and bool(rv):
              pending_rst = True
        if p_act:
          if pending_rst:
            word_it = word.iter_bits()
            pending_rst = False
          active = next(word_it)
        else:
          active = False
        self._cache[clk] = (tick_id, active)
        return active

      self._evals[clk] = _eval_periodic
      return _eval_periodic

    if isinstance(last_step, ClockSymStep):
      raise ClockError(
          f'Cannot execute unmaterialized ClockSymStep {last_step.name!r}; '
          'materialize abstract clock symbols via materialize_unifiers() '
          'before running.'
      )
    assert isinstance(last_step, ClockStep), last_step
    sel = last_step.selector
    ws = last_step.to_when_selector()
    d_off = last_step.delay_offset
    is_static_src = sel.static and self._graph.producer(sel) is None
    is_poly = is_static_src and self._graph.is_polymorphic_static(sel)
    # Polymorphic static selectors normally advance on `parent_eval` (which
    # already shifts ticks by `d_off`), EXCEPT when an ancestor `PeriodicStep`
    # carries a `reset_scope`: resetting `delay(d_off)` pauses `parent_eval`
    # while the unreset polymorphic selector keeps advancing on its unshifted
    # parent clock and feeds a `d_off`-stage `delay_q`.
    poly_unshifted: tuple[Any, ...] | None = None
    if (
        d_off > 0
        and is_poly
        and any(
            isinstance(st, PeriodicStep) and st.reset_scope for st in steps[:-1]
        )
    ):
      rem = d_off
      idx = 0
      while (
          rem > 0
          and idx < len(steps) - 1
          and isinstance(steps[idx], PeriodicStep)
          and (pk := steps[idx].word.pure_left_shift) is not None
          and 0 < pk <= rem
      ):
        rem -= pk
        idx += 1
      if rem == 0:
        poly_unshifted = try_shift_concrete_steps(steps[idx:-1], -d_off)
    use_delay_q = d_off > 0 and (not is_poly or poly_unshifted is not None)
    delay_q: collections.deque[Any] | None = (
        collections.deque((Absent,) * d_off) if use_delay_q else None
    )
    seq = sel.static_sequence if is_static_src else None
    if is_static_src:
      assert seq is not None
      if poly_unshifted is not None:
        sel_eval = (
            self.prepare(Clock(steps=poly_unshifted))
            if poly_unshifted
            else _always_true
        )
      else:
        sel_eval = (
            None if is_poly else self.prepare(self._clocks.stream_clock(sel))
        )
    else:
      self._get_port(sel)
      sel_eval = (
          None
          if self._is_sync
          else self.prepare(self._clocks.stream_clock(sel))
      )
    cursor = 0

    async def _read_sel(tick_id: int, p_act: bool | None = None) -> Any:
      nonlocal cursor
      if seq is not None:
        if sel_eval is not None:
          should_step = await sel_eval(tick_id)
        else:
          should_step = await parent_eval(tick_id) if p_act is None else p_act
        if should_step:
          raw = seq.value_at(cursor)
          cursor += 1
          return raw
        return Absent
      if sel_eval is None or await sel_eval(tick_id):
        return await self._pull_stream_once(sel, tick_id)
      return Absent

    if delay_q is not None:

      async def _eval_delayed_clock_step(tick_id: int) -> bool:
        cached = self._cache.get(clk)
        if cached is not None and cached[0] == tick_id:
          return cached[1]
        p_act = await parent_eval(tick_id)
        shifted = delay_q[0]
        active = p_act and shifted is not Absent and bool(ws(shifted))
        self._cache[clk] = (tick_id, active)
        return active

      async def _advance_delay(tick_id: int) -> None:
        raw = await _read_sel(tick_id)
        delay_q.popleft()
        delay_q.append(raw)

      self._delayed_advancers.append(_advance_delay)
      self._evals[clk] = _eval_delayed_clock_step
      return _eval_delayed_clock_step

    async def _eval_clock_step(tick_id: int) -> bool:
      cached = self._cache.get(clk)
      if cached is not None and cached[0] == tick_id:
        return cached[1]
      p_act = await parent_eval(tick_id)
      raw = await _read_sel(tick_id, p_act)
      active = p_act and raw is not Absent and bool(ws(raw))
      self._cache[clk] = (tick_id, active)
      return active

    self._evals[clk] = _eval_clock_step
    return _eval_clock_step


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

  After a run, `deadlocked` is True when, under `Domain.KAHN`, every task waited
  on another, or, under `Domain.SCOTT`, a slot of the requested outputs is in a
  circular wait. `truncated` (`Domain.SCOTT` only, read-only) is True when a
  slot of the requested outputs is cut by the horizon. Read on the class, both
  read the active Scheduler.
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
    """Initializes a Scheduler instance with its own Stage-2 runtime state.

    Args:
      timing: Whether streams carry `Absent` (`Timing.SYNC` or `Timing.ASYNC`).
      horizon: Number of ticks to run.
      graph: Graph to run; a new empty Graph with `timing` and `domain` when
        omitted.
      domain: In which order stream values are computed.

    Raises:
      TypeError: If `timing` is not a `Timing` or `domain` not a `Domain`.
      NotImplementedError: If `domain` is not implemented under `timing`.
      ValueError: If `graph` was built for another domain than `domain`.
    """
    require_timing_and_domain('Scheduler', timing, domain)
    validate_non_negative_int(horizon, 'horizon')
    require_implemented_domain(timing, domain)
    if graph is not None and graph.domain is not domain:
      # A graph's step functions are chosen for its domain when it is built.
      raise ValueError(
          f'The graph is built for {graph.domain}, but the Scheduler is given '
          f'domain={domain}; run a graph in the domain it was built for.'
      )
    self._timing: Timing = timing
    self._domain: Domain = domain
    self._horizon: int = horizon
    self._deadlocked: bool = False
    self._horizon_cut: int = 0
    self._failed: bool = False
    self._running: bool = False
    self._graph: Graph = (
        Graph(timing=timing, domain=domain) if graph is None else graph
    )
    self._tasks: set[asyncio.Task[Any]] = set()
    self._blocked: dict[asyncio.Task[Any], StreamPort] = {}
    self._producer_tasks: dict[int, asyncio.Task[Any]] = {}
    self._task_nodes: dict[asyncio.Task[Any], Node] = {}
    self._eof_cancelled: set[asyncio.Task[Any]] = set()
    self._eof_streams: set[int] = set()
    self._cycle_barrier: _CycleBarrier | None = None
    self._scott: ScottEngine | None = None

  @property
  def _truncated(self) -> bool:
    """Read-only backing of `truncated`.

    True after a `Domain.SCOTT` run that leaves a slot of the requested
    outputs unfilled because what it waits for reaches the horizon
    (`psyre.scott.Verdict.HORIZON`); see `_report_unfinished`. Always False
    under `Domain.KAHN`.
    """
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
    """Constructs and checks the Psyre graph (Stage 1), then runs it (Stage 2).

    Static clock analysis (`check_clocks`) is mandatory under `Timing.SYNC`
    (`clock_calculus=False` raises `ValueError`). Under `Timing.ASYNC`,
    `clock_calculus=False` may skip static clock analysis when the graph does
    not require `lower_resets()`. `domain` must be implemented under `timing`
    (see `require_implemented_domain`). `timing` and `domain` are arguments of
    this method: a keyword argument of `main_func` named `timing` or `domain`
    cannot be passed through `**kwargs`.

    Raises:
      TypeError: If `timing` is neither a `Timing` nor `None` (an
        unspecified timing), or `domain` is not a `Domain`.
    """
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
      streams: Iterable[str] | None = None,
      clocks: ClockAnalysis | None = None,
  ) -> Any:
    """Executes Stage 2 scheduling on a fresh Scheduler instance.

    Runs under the graph's `timing` (`Timing.SYNC` when unspecified) and
    `domain`. Under `Timing.SYNC`, static clock analysis (`check_clocks`) and
    `lower_resets()` always run when `clocks` is omitted. Under
    `Timing.ASYNC`, omitting `clocks` skips static clock checking unless the
    graph requires `lower_resets()`.
    """
    cls._require_not_reentrant()
    validate_non_negative_int(horizon, 'horizon')
    stream_names = _normalize_streams_arg(streams)
    if graph is None:
      graph = cls.current().graph
    graph.require_finalized()
    sched = cls(
        timing=graph.timing or Timing.SYNC,
        domain=graph.domain,
        horizon=horizon,
        graph=graph,
    )
    active_scheduler.set(sched)
    return sched._execute(streams=stream_names, clocks=clocks)

  def is_active_run(self) -> bool:
    """Returns True for the full `_execute` lifecycle (guards re-entrancy).

    Unlike `is_executing_tasks()`, stays `True` during graph lowering and final
    `extract_traces()` after `asyncio.TaskGroup` has emptied `_tasks`.
    """
    return self._running or bool(self._tasks)

  def is_executing_tasks(self) -> bool:
    """Returns True only while Stage-2 node tasks are actively running.

    Used by `extract_traces` and `Stream.trace` (`pad_bottom=True`) to allow
    post-run padding right after `asyncio.TaskGroup` exits, while `_running`
    is still `True`. In a `Domain.SCOTT` run, True while the engine exists.
    """
    return bool(self._tasks) or self._scott is not None

  def unblock_task(self, task: asyncio.Task[Any], stream: Stream) -> None:
    """Removes a woken consumer task if it is blocked on `stream`."""
    blocked_port = self._blocked.get(task)
    if blocked_port is not None and blocked_port.stream is stream:
      self._blocked.pop(task, None)

  def reset_runtime_state(self) -> None:
    """Clears dynamic stream buffers for a fresh Stage-2 execution."""
    self._graph.require_finalized()
    for stream in self._graph.streams:
      stream.reset()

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
        active_builder.get() is not None or self.is_executing_tasks()
    ):
      raise RuntimeError(
          'extract_traces(pad_bottom=True) can only be used after a Scheduler '
          'run completes.'
      )

    def trace_of(stream: Stream) -> list[Any]:
      resolved = target_graph.resolve_stream(stream)
      if self._scott is not None:
        return self._scott.trace(resolved)
      return resolved.trace(
          self._horizon,
          pad_bottom=(
              pad_bottom and target_graph.producer(resolved) is not None
          ),
      )

    if named is not None:
      return {name: trace_of(stream) for name, stream in named.items()}
    return map_output_leaves(trace_of, target_graph.output)

  def extract_traces(
      self,
      named: dict[str, Stream] | None = None,
      *,
      pad_bottom: bool = False,
  ) -> Any:
    """Materializes stream traces for named streams or graph output.

    Args:
      named: Optional mapping from stream name to `Stream`. When `None`,
        materializes traces in the shape of `graph.output`.
      pad_bottom: When True, pads dynamic producer-backed streams shorter than
        `self._horizon` with trailing `Bottom` entries.

    Returns:
      Either a `dict[str, list[Any]]` when `named` is provided, or a PyTree
      matching `graph.output` whose stream leaves are replaced by trace lists.

    Raises:
      RuntimeError: If `pad_bottom=True` is called while a Stage-1 build or
        Stage-2 task loop is still active, or if the graph is not finalized.
    """
    return self._extract_traces_for(
        self._graph, named, pad_bottom=pad_bottom
    )

  def _execute(
      self,
      *,
      streams: tuple[str, ...] | None = None,
      clocks: ClockAnalysis | None = None,
  ) -> Any:
    """Runs Stage-2 node tasks for `self._graph` and extracts traces.

    Under `Domain.SCOTT`, the lowered graph runs on a `ScottEngine` instead of
    one asyncio task per node, and traces are read from its slots.
    """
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
      if work_clocks.unifiers:
        work_graph = materialize_unifiers(work_graph, work_clocks)
        work_clocks = check_clocks(work_graph)
      if self._domain is Domain.SCOTT and work_clocks.buffer_plans:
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

    exec_plans: Mapping[int, BufferPlan] = (
        work_clocks.buffer_plans if work_clocks is not None else {}
    )
    ordered_nodes = causal_node_order(exec_graph, clocks=exec_plans or None)
    if self._domain is Domain.SCOTT:
      return self._execute_scott(exec_graph, ordered_nodes, named)
    has_mutations = any(
        is_side_effect_step_func(n.step_func) for n in ordered_nodes
    )
    use_cycle_barrier = (
        has_mutations
        and self._timing is Timing.SYNC
        and len(ordered_nodes) > 1
        and not any(n.is_primitive('post') for n in ordered_nodes)
    )
    # Skip fusion when ASYNC runs with `clock_calculus=False` so unchecked,
    # intentionally starved sibling merges preserve exact deadlock behavior,
    # and skip when cycle barriers synchronize individual node tasks.
    if not use_cycle_barrier and (
        self._timing is Timing.SYNC or clocks is not None
    ):
      fused_by_spawn_id, fused_member_ids = _group_sibling_merges(
          exec_graph, ordered_nodes, exec_plans
      )
    else:
      fused_by_spawn_id, fused_member_ids = {}, frozenset()
    if named is not None:
      retained_ids = {
          exec_graph.resolve_stream(s).id for s in named.values()
      }
    else:
      retained_ids = {
          exec_graph.resolve_stream(s).id
          for s in exec_graph.output_streams()
      }
    node_ports: dict[
        int,
        tuple[
            StreamPort,
            tuple[StreamPort, ...],
            tuple[StreamPort, ...],
            list[tuple[Stream, Any]],
        ],
    ] = {}
    fused_ports: dict[
        int,
        tuple[
            StreamPort,
            tuple[tuple[StreamPort, tuple[StreamPort, ...]], ...],
            list[tuple[Stream, Any]],
        ],
    ] = {}
    readers_by_stream: dict[int, list[Any]] = {}
    abstract_buf_runners: dict[
        int, tuple[BufferPlan, _ClockTracker | None]
    ] = {}
    is_sync = self._timing is Timing.SYNC
    for node in ordered_nodes:
      if node.id in fused_member_ids:
        continue
      o_port = StreamPort(node.output)
      in_ports = tuple(StreamPort(s) for s in node.inputs)
      rst_ports = tuple(StreamPort(s) for s in node.resets)
      is_std = _is_standard_reader(node)
      cleanups: list[tuple[Stream, Any]] = []
      for in_port in in_ports:
        s = in_port.stream
        if s.static:
          continue
        if not is_std:
          retained_ids.add(s.id)
          continue
        readers_by_stream.setdefault(s.id, []).append(in_port)
        cleanups.append((s, in_port))
      for r_port in rst_ports:
        rs = r_port.stream
        if rs.static:
          continue
        readers_by_stream.setdefault(rs.id, []).append(r_port)
        cleanups.append((rs, r_port))
      if node.is_abstract_buffer() and node.id in exec_plans:
        plan = exec_plans[node.id]
        tracker: _ClockTracker | None = None
        if work_clocks is not None:
          g_base = ground_polymorphic_clock(plan.base_clock)
          g_in = ground_polymorphic_clock(plan.in_clock)
          needs_base = g_base != BASE_CLOCK and (
              plan.kind == 'fifo'
              or (
                  plan.kind == 'shift_reg'
                  and plan.out_left_shift <= plan.in_left_shift
              )
          )
          needs_kahn_sr = (
              not is_sync
              and plan.kind == 'shift_reg'
              and plan.out_left_shift > plan.in_left_shift
              and g_in != BASE_CLOCK
          )
          if needs_base or needs_kahn_sr:
            tracker = _ClockTracker(
                self,
                work_graph,
                work_clocks,
                is_sync,
                readers_by_stream,
                cleanups,
            )
            if needs_base:
              tracker.prepare(plan.base_clock)
            if needs_kahn_sr:
              tracker.prepare(plan.in_clock)
        abstract_buf_runners[node.id] = (plan, tracker)
      node_ports[node.id] = (o_port, in_ports, rst_ports, cleanups)

    for spawn_id, grp in fused_by_spawn_id.items():
      sel_port = StreamPort(grp[0].inputs[0])
      cleanups = []
      if not sel_port.stream.static:
        readers_by_stream.setdefault(sel_port.stream.id, []).append(sel_port)
        cleanups.append((sel_port.stream, sel_port))
      members: list[tuple[StreamPort, tuple[StreamPort, ...]]] = []
      for node in grp:
        o_port = StreamPort(node.output)
        arm_ports = tuple(StreamPort(s) for s in node.inputs[1:])
        for arm_port in arm_ports:
          if not arm_port.stream.static:
            readers_by_stream.setdefault(arm_port.stream.id, []).append(
                arm_port
            )
            cleanups.append((arm_port.stream, arm_port))
        members.append((o_port, arm_ports))
      fused_ports[spawn_id] = (sel_port, tuple(members), cleanups)

    async def inner() -> None:
      self._cycle_barrier = _CycleBarrier(self) if use_cycle_barrier else None
      try:
        async with asyncio.TaskGroup() as tg:
          for order_idx, node in enumerate(ordered_nodes):
            if node.id in fused_member_ids:
              grp = fused_by_spawn_id.get(node.id)
              if grp is None:
                continue
              sel_port, members, cleanups = fused_ports[node.id]
              sel_label = grp[0].inputs[0].name or 'sel'
              task = tg.create_task(
                  self._run_fused_merges(grp, sel_port, members, cleanups),
                  name=f'fused_merge({sel_label}:{len(grp)})',
              )
              self._tasks.add(task)
              self._task_nodes[task] = grp[0]
              for m_node in grp:
                self._producer_tasks[m_node.output.id] = task
              continue
            o_port, in_ports, rst_ports, cleanups = node_ports[node.id]
            if node.id in abstract_buf_runners:
              plan, tracker = abstract_buf_runners[node.id]
              coro = self._run_abstract_buffer(
                  node,
                  plan,
                  tracker,
                  o_port,
                  in_ports[0],
                  rst_ports,
                  cleanups,
                  order_idx,
              )
            else:
              coro = self._run_node(
                  node, o_port, in_ports, rst_ports, cleanups, order_idx
              )
            task = tg.create_task(coro, name=f'{node.name}')
            self._tasks.add(task)
            self._producer_tasks[node.output.id] = task
            self._task_nodes[task] = node
      finally:
        self._cycle_barrier = None
        self._tasks.clear()
        self._blocked.clear()
        self._producer_tasks.clear()
        self._task_nodes.clear()
        self._eof_cancelled.clear()
        self._eof_streams.clear()

    def reset_streams() -> None:
      self.reset_runtime_state()
      if work_graph is not self._graph:
        for stream in work_graph.streams:
          stream.reset()
      if exec_graph is not self._graph and exec_graph is not work_graph:
        for stream in exec_graph.streams:
          stream.reset()

    self._failed = False
    self._running = True
    reset_streams()
    for node in ordered_nodes:
      out_s = node.output
      if not out_s.static and out_s.id not in retained_ids:
        out_s.configure_eviction(readers_by_stream.get(out_s.id, []))
    try:
      asyncio.run(inner())
      pad_bottom = self._timing is Timing.SYNC and not self._deadlocked
      return self._extract_traces_for(
          exec_graph, named, pad_bottom=pad_bottom
      )
    finally:
      self._running = False
      reset_streams()

  def _execute_scott(
      self,
      exec_graph: Graph,
      ordered_nodes: tuple[Node, ...],
      named: dict[str, Stream] | None,
  ) -> Any:
    """Runs lowered `ordered_nodes` on a `ScottEngine` and extracts traces.

    Then sets `deadlocked` and `truncated` from the unfilled slots of the
    requested outputs (`_report_unfinished`).
    """
    engine = ScottEngine(
        ordered_nodes,
        self._horizon,
        is_standard_reader=_is_standard_reader,
        clock_conditions=_clock_conditions(exec_graph, ordered_nodes),
    )
    self._running = True
    self._deadlocked = False
    self._horizon_cut = 0
    self._scott = engine
    try:
      self._scott.run()
      self._report_unfinished(self._requested_outputs(exec_graph, named))
      return self._extract_traces_for(exec_graph, named)
    finally:
      self._scott = None
      self._running = False

  def _requested_outputs(
      self, target_graph: Graph, named: dict[str, Stream] | None
  ) -> tuple[Stream, ...]:
    """Returns the streams whose traces a run returns, once each.

    The streams named by `streams=`, or else the leaves of the graph's output,
    resolved: the streams that `_execute` retains under `Domain.KAHN`.

    Args:
      target_graph: Lowered graph being executed.
      named: The streams named by `streams=`, or `None`.
    """
    leaves = (
        target_graph.output_streams() if named is None else named.values()
    )
    resolved = (target_graph.resolve_stream(s) for s in leaves)
    return tuple({s.id: s for s in resolved}.values())

  def _report_unfinished(self, outputs: Iterable[Stream]) -> None:
    """Sets the flags of a `Domain.SCOTT` run from unfilled slots of `outputs`.

    Only the slots of the requested outputs count. `deadlocked` is set when a
    slot of `outputs` is unfilled with the verdict `Verdict.CIRCULAR`,
    `truncated` when one is with the verdict `Verdict.HORIZON`. One debug line
    gives the number of slots cut by the horizon, one per circular wait names
    its nodes.

    Args:
      outputs: Streams of the run, each listed once.
    """
    engine = self._scott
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

  async def pull(self, port: StreamPort) -> Any:
    """Pulls the next value from `port` with deadlock tracking."""
    ready = port.try_pull_ready()
    if ready is not UNREADY:
      return ready
    if self._scott is not None:
      return await self._scott.pull(port)
    task = asyncio.current_task()
    assert task is not None
    try:
      self._blocked[task] = port
      self._check_deadlock()
      return await port.pull()
    finally:
      self._blocked.pop(task, None)

  async def nth_active_tick(self, port: StreamPort, n: int) -> int:
    """Forwards `common.nth_active_tick` to the `ScottEngine` of the run.

    Returns:
      The `n`-th tick after the cursor of `port` at which its node is active.

    Raises:
      RuntimeError: If the run is not under `Domain.SCOTT`.
    """
    if self._scott is None:
      raise RuntimeError('nth_active_tick() requires a Domain.SCOTT run.')
    return await self._scott.nth_active_tick(port.stream, port.index, n)

  def _complete_task(self) -> None:
    """Marks the current task completed and checks remaining tasks."""
    task = asyncio.current_task()
    if task is not None and task in self._tasks:
      self._tasks.discard(task)
      self._blocked.pop(task, None)
      if self._cycle_barrier is not None:
        self._cycle_barrier.maybe_release()
      self._check_deadlock()

  def _handle_eof_cancel(self) -> bool:
    """Returns True if the current task was cleanly EOF-cancelled."""
    curr_task = asyncio.current_task()
    if (
        self._deadlocked
        or self._failed
        or curr_task is None
        or curr_task not in self._eof_cancelled
    ):
      return False
    self._eof_cancelled.discard(curr_task)
    # Under Python 3.12+ `asyncio.TaskGroup`, decrement our single EOF-cancel
    # count via `uncancel()`. A non-zero remainder means `TaskGroup` also
    # cancelled this task (e.g. due to a concurrent sibling failure), so we
    # must re-raise `CancelledError` rather than swallow it.
    return curr_task.uncancel() == 0

  def _is_waiting_on_completed_producer(self, task: asyncio.Task[Any]) -> bool:
    """Returns True if a task waits on a completed producer (EOF)."""
    node = self._task_nodes.get(task)
    if node is None:
      return False
    port = self._blocked.get(task)
    if port is None:
      return False
    prod_task = self._producer_tasks.get(port.stream.id)
    if prod_task is None or prod_task in self._tasks:
      return False
    if self._timing is Timing.SYNC:
      return True
    # Under ASYNC, separate benign horizon-EOF truncation from local starvation
    # (e.g. `when(False, counter()) + 1`, which sits un-reset at `index == 0`):
    # a blocked consumer is treated as clean EOF iff its producer exited via
    # clean EOF, or the consumer is arm-scoped, resettable, a lookahead `post`,
    # or has already consumed >= 1 token.
    return bool(
        port.stream.id in self._eof_streams
        or node.arms
        or node.resets
        or node.is_primitive('post')
        or node.is_abstract_buffer()
        or port.index > 0
    )

  def _check_deadlock(self) -> None:
    """Cancels blocked tasks when no active task is ready to make progress."""
    waiting = (
        0
        if self._cycle_barrier is None
        else self._cycle_barrier.waiting_count
    )
    if (
        self._deadlocked
        or self._failed
        or not self._tasks
        or not self._blocked
        or len(self._blocked) + waiting < len(self._tasks)
        # Wait while an already-issued EOF cancellation unwinds asynchronously.
        or any(task.cancelling() for task in self._tasks)
        or any(_stream_ready(port) for port in self._blocked.values())
    ):
      return
    eof_tasks = [
        task
        for task in self._tasks
        if self._is_waiting_on_completed_producer(task)
    ]
    if eof_tasks:
      for task in eof_tasks:
        if not task.done():
          self._eof_cancelled.add(task)
          task.cancel()
      return
    self._deadlocked = True
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(
          'Deadlock detected: %d blocked task(s) with no ready producer: %s',
          len(self._tasks),
          ', '.join(sorted(t.get_name() for t in self._tasks)),
      )
    for task in list(self._tasks):
      if not task.done():
        task.cancel('Deadlock: no ready tasks')

  async def _run_node(
      self,
      node: Node,
      o_port: StreamPort,
      in_ports: tuple[StreamPort, ...],
      rst_ports: tuple[StreamPort, ...],
      reader_cleanups: list[tuple[Stream, Any]],
      order_idx: int = 0,
  ) -> None:
    """Executes node.step_func repeatedly up to the horizon (Stage 2)."""
    step_func = node.step_func
    kwargs = node.kwargs
    name = node.name
    agen: AsyncGenerator[Any, Any] | None = None
    start = True
    debug = logger.isEnabledFor(logging.DEBUG)
    if debug:
      logger.debug(
          'loop %s (%d inputs), o_stream=%s',
          name,
          len(in_ports),
          node.output._debug_tag(),  # pylint: disable=protected-access
      )
    try:
      if node.is_stateful:
        agen = (
            step_func(o_port, *in_ports, **kwargs)
            if kwargs
            else step_func(o_port, *in_ports)
        )
        await anext(agen)
      for k in range(self._horizon):
        if debug:
          logger.debug('loop %s.%s', name, k)
        try:
          if agen is None:
            if kwargs:
              await step_func(o_port, *in_ports, **kwargs)
            else:
              await step_func(o_port, *in_ports)
          else:
            # Pull every enclosing reset port to keep cursors in sync. All
            # non-1-periodic resets are already lowered onto `node_clk` by
            # `lower_resets()`; if any dynamic reset yields `Absent` on an
            # inactive tick, `_step_resets` keeps `start` latched until active.
            step_start, start = await self._step_resets(rst_ports, start)
            try:
              await agen.asend(step_start)
            except StopAsyncIteration as err:
              if not node.is_primitive('post'):
                raise RuntimeError(
                    f'Stateful node {name!r} generator stopped unexpectedly.'
                ) from err
              self._eof_streams.add(node.output.id)
              break
          if self._cycle_barrier is not None and k + 1 < self._horizon:
            await self._cycle_barrier.wait(order_idx)
        except asyncio.CancelledError:
          if not self._handle_eof_cancel():
            raise
          self._eof_streams.add(node.output.id)
          break
      else:
        if node.is_primitive('shift_reg', 'buffer'):
          self._eof_streams.add(node.output.id)
    except BaseException as exc:
      if not isinstance(exc, asyncio.CancelledError):
        self._failed = True
      raise
    finally:
      try:
        if inspect.isasyncgen(agen):
          await agen.aclose()
      except BaseException as exc:
        if not isinstance(exc, asyncio.CancelledError):
          self._failed = True
        raise
      finally:
        for stream, entry in reader_cleanups:
          stream.remove_reader(entry)
        self._complete_task()

  async def _pull_fast(self, port: StreamPort) -> Any:
    """Fast-path pull using `try_pull_ready()` before awaiting `self.pull()`."""
    val = port.try_pull_ready()
    if val is UNREADY:
      val = await self.pull(port)
    return val

  async def _step_resets(
      self, rst_ports: tuple[StreamPort, ...], start: bool
  ) -> tuple[bool | object, bool]:
    """Pulls `rst_ports` for one tick and returns `(step_start, next_start)`."""
    if not rst_ports:
      return start, False
    reset_values = [await self._pull_fast(r_port) for r_port in rst_ports]
    return next_start_flag(start, reset_values)

  async def _run_abstract_loop(
      self,
      node: Node,
      order_idx: int,
      tracker: _ClockTracker | None,
      step_fn: Callable[[int], Awaitable[None]],
      *,
      mark_eof_on_done: bool,
  ) -> None:
    """Shared horizon/EOF/cycle-barrier loop for abstract buffer runners."""
    for k in range(self._horizon):
      try:
        await step_fn(k)
        if tracker is not None:
          await tracker.advance_delayed(k)
        if self._cycle_barrier is not None and k + 1 < self._horizon:
          await self._cycle_barrier.wait(order_idx)
      except asyncio.CancelledError:
        if not self._handle_eof_cancel():
          raise
        self._eof_streams.add(node.output.id)
        break
    else:
      if mark_eof_on_done:
        self._eof_streams.add(node.output.id)

  async def _run_abstract_wire(
      self,
      node: Node,
      o_port: StreamPort,
      in_port: StreamPort,
      rst_ports: tuple[StreamPort, ...],
      order_idx: int,
  ) -> None:
    """Executes an abstract zero-delay wire `buffer` node."""
    start = True

    async def step_wire(k: int) -> None:
      del k
      nonlocal start
      o_port.push(await self._pull_fast(in_port))
      if rst_ports:
        _, start = await self._step_resets(rst_ports, start)

    await self._run_abstract_loop(
        node, order_idx, None, step_wire, mark_eof_on_done=False
    )

  async def _run_abstract_shift_reg(
      self,
      node: Node,
      plan: BufferPlan,
      tracker: _ClockTracker | None,
      o_port: StreamPort,
      in_port: StreamPort,
      rst_ports: tuple[StreamPort, ...],
      order_idx: int,
  ) -> None:
    """Executes an abstract `shift_reg`-planned `buffer` node."""
    is_sync = self._timing is Timing.SYNC
    stages = plan.stages
    buf: collections.deque[Any] = collections.deque((Absent,) * stages)
    is_base_left_shift = plan.out_left_shift > plan.in_left_shift
    base_eval = (
        tracker.prepare(plan.base_clock)
        if (not is_base_left_shift and tracker is not None)
        else None
    )
    in_eval = (
        tracker.prepare(plan.in_clock)
        if (is_base_left_shift and not is_sync and tracker is not None)
        else None
    )
    start = True

    async def step_shift_reg(k: int) -> None:
      nonlocal buf, start
      active = True
      if not is_base_left_shift and base_eval is not None:
        active = await base_eval(k)
        if not active and is_sync and rst_ports:
          _, start = await self._step_resets(rst_ports, start)
      if active:
        step_start, start = await self._step_resets(rst_ports, start)
        active = step_start is not Absent
      else:
        step_start = Absent
      if not active:
        if is_sync:
          o_port.push(Absent)
          in_port.skip_absent()
        return
      if step_start:
        buf = collections.deque((Absent,) * stages)
      out = buf.popleft()
      if is_sync or out is not Absent:
        o_port.push(out)
      if is_base_left_shift and in_eval is not None:
        buf.append(
            await self._pull_fast(in_port) if await in_eval(k) else Absent
        )
      else:
        buf.append(await self._pull_fast(in_port))

    await self._run_abstract_loop(
        node, order_idx, tracker, step_shift_reg, mark_eof_on_done=True
    )

  async def _run_abstract_fifo(
      self,
      node: Node,
      plan: BufferPlan,
      tracker: _ClockTracker | None,
      o_port: StreamPort,
      in_port: StreamPort,
      rst_ports: tuple[StreamPort, ...],
      order_idx: int,
  ) -> None:
    """Executes an abstract `fifo`-planned `buffer` node directly."""
    is_sync = self._timing is Timing.SYNC
    fifo = RingBuffer(plan.size)
    ordering = plan.ordering
    w1_it = plan.in_word.iter_bits()
    w2_it = plan.out_word.iter_bits()
    k1 = plan.in_left_shift
    k2 = plan.out_left_shift
    has_shifts = k1 > 0 or k2 > 0
    in_q = collections.deque((False,) * k1) if k1 > 0 else None
    out_q = collections.deque((False,) * k2) if k2 > 0 else None
    base_eval = (
        tracker.prepare(plan.base_clock) if tracker is not None else None
    )

    def _do_read(do_read: bool) -> None:
      if do_read:
        o_port.push(fifo.dequeue())
      elif is_sync:
        o_port.push(Absent)

    async def _do_write(do_write: bool) -> None:
      if do_write:
        fifo.enqueue(await self._pull_fast(in_port))
      elif is_sync:
        in_port.skip_absent()

    async def step_fifo(do_write: bool, do_read: bool) -> None:
      if ordering != 'moore' and do_write and do_read and fifo.is_empty:
        o_port.push(await self._pull_fast(in_port))
        return
      _do_read(do_read)
      await _do_write(do_write)

    start = True

    async def step_tick(k: int) -> None:
      nonlocal fifo, w1_it, w2_it, in_q, out_q, start
      active = True
      if has_shifts:
        step_start, start = await self._step_resets(rst_ports, start)
        active = step_start is not Absent
      else:
        base_act = True if base_eval is None else await base_eval(k)
        if not base_act:
          active = False
          step_start = Absent
          if is_sync and rst_ports:
            _, start = await self._step_resets(rst_ports, start)
        else:
          step_start, start = await self._step_resets(rst_ports, start)
          active = step_start is not Absent

      if not active:
        if is_sync:
          in_port.skip_absent()
          o_port.push(Absent)
        return
      if step_start:
        fifo = RingBuffer(plan.size)
        if plan.reset_scope:
          w1_it = plan.in_word.iter_bits()
          w2_it = plan.out_word.iter_bits()
          if in_q is not None:
            in_q = collections.deque((False,) * k1)
          if out_q is not None:
            out_q = collections.deque((False,) * k2)
      if not has_shifts:
        await step_fifo(next(w1_it), next(w2_it))
        return
      if in_q is not None and out_q is not None:
        await step_fifo(in_q.popleft(), out_q.popleft())
        base_act = True if base_eval is None else await base_eval(k)
        in_q.append(next(w1_it) if base_act else False)
        out_q.append(next(w2_it) if base_act else False)
      elif out_q is not None and (
          ordering == 'moore' or not out_q[0] or not fifo.is_empty
      ):
        _do_read(out_q.popleft())
        base_act = True if base_eval is None else await base_eval(k)
        do_write = next(w1_it) if base_act else False
        out_q.append(next(w2_it) if base_act else False)
        await _do_write(do_write)
      else:
        base_act = True if base_eval is None else await base_eval(k)
        raw_w = next(w1_it) if base_act else False
        raw_r = next(w2_it) if base_act else False
        if in_q is not None:
          do_write = in_q.popleft()
          in_q.append(raw_w)
        else:
          do_write = raw_w
        if out_q is not None:
          do_read = out_q.popleft()
          out_q.append(raw_r)
        else:
          do_read = raw_r
        await step_fifo(do_write, do_read)

    await self._run_abstract_loop(
        node, order_idx, tracker, step_tick, mark_eof_on_done=True
    )

  async def _run_abstract_buffer(
      self,
      node: Node,
      plan: BufferPlan,
      tracker: _ClockTracker | None,
      o_port: StreamPort,
      in_port: StreamPort,
      rst_ports: tuple[StreamPort, ...],
      reader_cleanups: list[tuple[Stream, Any]],
      order_idx: int = 0,
  ) -> None:
    """Executes an abstract `buffer` node directly from its `BufferPlan`."""
    try:
      if plan.kind == 'wire':
        await self._run_abstract_wire(
            node, o_port, in_port, rst_ports, order_idx
        )
      elif plan.kind == 'shift_reg':
        await self._run_abstract_shift_reg(
            node, plan, tracker, o_port, in_port, rst_ports, order_idx
        )
      else:
        await self._run_abstract_fifo(
            node, plan, tracker, o_port, in_port, rst_ports, order_idx
        )
    except BaseException as exc:
      if not isinstance(exc, asyncio.CancelledError):
        self._failed = True
      raise
    finally:
      for stream, entry in reader_cleanups:
        stream.remove_reader(entry)
      self._complete_task()

  async def _run_fused_merges(
      self,
      group: tuple[Node, ...],
      sel_port: StreamPort,
      members: tuple[tuple[StreamPort, tuple[StreamPort, ...]], ...],
      reader_cleanups: list[tuple[Stream, Any]],
  ) -> None:
    """Executes causally independent sibling `merge` nodes in one task."""
    # Pulls the shared selector and evaluates `lookup(tag)` once per tick across
    # all member outputs; under `SYNC`, `Absent` selector ticks propagate
    # `Absent` and advance every inactive arm cursor via `skip_absent()`.
    lookup = group[0].kwargs['lookup']
    is_sync = self._timing is Timing.SYNC
    try:
      for _ in range(self._horizon):
        try:
          tag = await self._pull_fast(sel_port)
          sel = None if (is_sync and tag is Absent) else lookup(tag)
          for o_port, arm_ports in members:
            if sel is None:
              o_port.push(Absent)
            else:
              o_port.push(await self._pull_fast(arm_ports[sel]))
            if is_sync:
              for idx, arm_port in enumerate(arm_ports):
                if idx != sel:
                  arm_port.skip_absent()
        except asyncio.CancelledError:
          if not self._handle_eof_cancel():
            raise
          for node in group:
            self._eof_streams.add(node.output.id)
          break
    except BaseException as exc:
      if not isinstance(exc, asyncio.CancelledError):
        self._failed = True
      raise
    finally:
      for stream, entry in reader_cleanups:
        stream.remove_reader(entry)
      self._complete_task()
