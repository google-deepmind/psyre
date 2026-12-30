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
"""Unified event-loop-free Stage-2 engine (`Domain.KAHN` and `Domain.SCOTT`).

Drives Stage-2 coroutines directly via `coro.send(None)` without an `asyncio`
event loop:

* Under `Domain.KAHN`, every node runs as a persistent in-order driver (with
  optional sibling-`merge` fusion) backed by dense `SlotChannel`s supporting
  Tier-2 sliding-window eviction.
* Under `Domain.SCOTT`, stateless standard readers and `any_order` nodes
  (`post`) run per tick, stateful nodes run as persistent in-order drivers, and
  under `Timing.ASYNC` `when`/`whennot`/`merge` split selector scanning from
  per-slot data copying, backed by sparse `SlotChannel`s.

Persistent drivers suspend at the current horizon without closing their
generators, enabling incremental `advance(horizon)` stepping and deterministic
`close()` unwinding. After any step, unfilled slots read as `Bottom`, and
`RuntimeEngine.unfinished` classifies each one (`Verdict.HORIZON` vs.
`Verdict.CIRCULAR`).
"""

from __future__ import annotations

import collections
from collections.abc import (
    Callable,
    Coroutine,
    Generator,
    Iterable,
    Mapping,
    Sequence,
    Set as AbstractSet,
)
import dataclasses
import enum
import inspect
import itertools
import operator
from typing import Any, NamedTuple

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    MergeSelector,
    Timing,
    UNREADY,
    is_any_order_step_func,
    is_side_effect_step_func,
    nth_active_tick,
    pull,
    require_timing_and_domain,
    when_selector_matches_const,
)
from psyre.graph import Node
from psyre.payload import (
    validate_non_negative_int,
    validate_positive_int,
)
from psyre.stream import SlotChannel, Stream, StreamPort

# pylint: enable=g-importing-member,g-multiple-import

# A slot of the table: (stream id, tick).
SlotKey = tuple[int, int]


def next_start_flag(
    pending: bool, reset_values: Iterable[Any]
) -> tuple[bool | object, bool]:
  """Derives `(step_start, next_pending)` for one tick of a stateful node."""
  has_absent = False
  for r in reset_values:
    if r is Absent:
      has_absent = True
    elif r:
      pending = True
  if has_absent:
    return Absent, pending
  return pending, False


def _is_never_emitting_when(node: Node) -> bool:
  """Returns True for a user `when`/`whennot` with a constant false selector."""
  if (
      node.is_lowered_synth
      or node.arms
      or not node.is_primitive('when', 'whennot')
      or not node.inputs
      or not node.inputs[0].is_one_periodic
  ):
    return False
  matched = when_selector_matches_const(
      node.kwargs.get('selector'), node.inputs[0].const_value, op=node.op
  )
  return matched is not None and not matched


async def _scott_post_step(o_stream, i_stream, *, n: int = 1):
  """Per-tick `post` kernel dispatched under `Domain.SCOTT`."""
  if (yield) is Absent:
    o_stream.push(Absent)
    return
  i_stream.index = await nth_active_tick(o_stream, n)
  o_stream.push(await pull(i_stream))


setattr(_scott_post_step, '_psyre_any_order', True)
setattr(_scott_post_step, '_psyre_stateful', True)


def step_func_for(node: Node) -> Callable[..., Any]:
  """Returns the Stage-2 step function for `node` under `Domain.SCOTT`."""
  return _scott_post_step if node.is_primitive('post') else node.step_func


class ClockCondition(NamedTuple):
  """Condition of one step of a node's clock (stream + selection predicate)."""

  stream: Stream
  selects: Callable[[Any], bool]


class _Wait:
  """Awaitable suspending a computation on a slot (`key`) or horizon frontier."""

  __slots__ = ('key', 'horizon')

  def __init__(self, key: SlotKey | None, horizon: int | None = None):
    self.key = key
    self.horizon = horizon

  def __await__(self) -> Generator[_Wait, None, None]:
    yield self


_NEXT_TICK = _Wait(None)


class _AbandonError(BaseException):
  """Unwinds a suspended computation when its run ends."""


def _abandon(coro: Coroutine[Any, Any, None]) -> None:
  """Closes `coro`, unwinding awaited step functions innermost first."""
  if inspect.getcoroutinestate(coro) != inspect.CORO_SUSPENDED:
    coro.close()
    return
  try:
    for attempt in range(9):
      if inspect.getcoroutinestate(coro) != inspect.CORO_SUSPENDED:
        break
      try:
        coro.throw(_AbandonError())
      except (_AbandonError, StopIteration):
        if attempt == 0:
          return
        break
  finally:
    if inspect.getcoroutinestate(coro) == inspect.CORO_SUSPENDED:
      coro.close()
  raise RuntimeError('An operator awaited while its run was being closed.')


class Computation:
  """Unit of work of the engine, run as a coroutine."""

  __slots__ = ('node', 'tick', 'coro', 'waiting')

  node: Node
  tick: int
  coro: Coroutine[Any, Any, None]
  waiting: SlotKey | None

  def __init__(
      self,
      node: Node,
      tick: int,
      coro: Coroutine[Any, Any, None] | None = None,
  ):
    self.node = node
    self.tick = tick
    if coro is not None:
      self.coro = coro
    self.waiting = None

  def __repr__(self) -> str:
    return (
        f'Computation({self.node}, tick={self.tick}, waiting={self.waiting})'
    )


class Verdict(enum.Enum):
  """Why a slot is unfilled when a step ends (`RuntimeEngine.unfinished`)."""

  HORIZON = enum.auto()
  CIRCULAR = enum.auto()


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class Unfinished:
  """Why a slot is unfilled when a step ends (`HORIZON` or `CIRCULAR`)."""

  verdict: Verdict
  cycle: tuple[Computation, ...] = ()
  end: SlotKey | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _PerTickSpec:
  """Pre-resolved step function and channel bindings for a per-tick node."""

  step_func: Callable[..., Any]
  out_channel: SlotChannel | None
  inputs: tuple[tuple[Stream, SlotChannel | None], ...]
  resets: tuple[tuple[Stream, SlotChannel | None], ...]


class _Owners(NamedTuple):
  """Index of a finished step: who owes each unfilled slot."""

  per_tick: dict[tuple[int, int], Computation]  # Suspended, by (node id, tick).
  drivers: dict[int, Computation]  # Suspended drivers, by node id.
  streams: dict[int, Stream]  # Streams referenced by nodes/clocks/queries.


class RuntimeEngine:
  """Unified event-loop-free Stage-2 engine for `Domain.KAHN` & `Domain.SCOTT`.

  Supports incremental stepping via `advance(target_horizon)` and explicit
  deterministic teardown via `close()`.
  """

  def __init__(
      self,
      nodes: Sequence[Node],
      *,
      is_standard_reader: Callable[[Node], bool],
      timing: Timing = Timing.SYNC,
      domain: Domain = Domain.SCOTT,
      clock_conditions: Mapping[int, tuple[ClockCondition, ...]] | None = None,
      fused_by_spawn_id: Mapping[int, tuple[Node, ...]] | None = None,
      retained_ids: AbstractSet[int] | None = None,
      demand_streams: Iterable[Stream] | None = None,
  ):
    """Initializes a Stage-2 runtime engine across `(Timing, Domain)` modes."""
    require_timing_and_domain('RuntimeEngine', timing, domain)
    self._nodes: tuple[Node, ...] = tuple(nodes)
    self._horizon: int = 0
    self._timing: Timing = timing
    self._domain: Domain = domain
    self._sparse: bool = domain is Domain.SCOTT
    self._is_standard_reader = is_standard_reader
    self._fused_by_spawn_id: dict[int, tuple[Node, ...]] = (
        dict(fused_by_spawn_id)
        if domain is Domain.KAHN and fused_by_spawn_id
        else {}
    )
    fused_skip: set[int] = set()
    for sid, grp in self._fused_by_spawn_id.items():
      for m in grp:
        if m.id != sid:
          fused_skip.add(m.id)
    self._clock_conditions = (
        dict(clock_conditions or {})
        if domain is Domain.SCOTT and timing is Timing.SYNC
        else {}
    )
    self._demand_driven: bool = (
        domain is Domain.SCOTT
        and timing is Timing.SYNC
        and demand_streams is not None
        and not any(
            is_side_effect_step_func(node.step_func) for node in self._nodes
        )
    )
    self._producers: dict[int, Node] = {}
    self._channels: dict[int, SlotChannel] = {}
    split_nodes: set[int] = set()
    per_tick: set[int] = set()
    any_order_streams: set[int] = set()
    open_plan: list[tuple[Node, bool]] = []
    build_open_plan = not self._demand_driven
    for node in self._nodes:
      out_s = node.output
      self._producers[out_s.id] = node
      if not out_s.static:
        self._channels[out_s.id] = SlotChannel(
            out_s, sparse=self._sparse, on_fill=self._wake_slot
        )
      is_per_tick = False
      if self._sparse:
        if (
            timing is Timing.ASYNC
            and is_standard_reader(node)
            and node.is_primitive('when', 'whennot', 'merge')
        ):
          split_nodes.add(node.id)
        else:
          sf = step_func_for(node)
          is_per_tick = is_any_order_step_func(sf) or (
              not node.is_stateful and is_standard_reader(node)
          )
          if is_per_tick:
            per_tick.add(node.id)
            if node.is_stateful:
              any_order_streams.add(out_s.id)
              if (
                  timing is Timing.SYNC
                  and out_s.id not in self._clock_conditions
              ):
                raise ValueError(
                    f'No clock conditions given for {node}, run per tick.'
                )
      if build_open_plan and node.id not in fused_skip:
        open_plan.append((node, is_per_tick))
    self._split_nodes: frozenset[int] = frozenset(split_nodes)
    self._per_tick: frozenset[int] = frozenset(per_tick)
    self._any_order_streams: frozenset[int] = frozenset(any_order_streams)
    self._open_plan: tuple[tuple[Node, bool], ...] = tuple(open_plan)
    self._deferred_demands: dict[int, dict[int, None]] = {}
    self._root_demand_ids: tuple[int, ...] = ()
    self._spawned: dict[int, set[int]] = {}
    self._driver_demand: dict[int, int] = {}
    self._first_dep: dict[int, int] = {}
    if self._demand_driven:
      assert demand_streams is not None
      self._init_demand_driven(demand_streams)
    self._per_tick_specs: dict[int, _PerTickSpec] = (
        self._build_per_tick_specs() if self._sparse else {}
    )
    # Both waiter maps are defaultdict(list): readers must use .pop(),
    # .values(), or iteration rather than [] indexing on missing keys.
    self._waiters: collections.defaultdict[SlotKey, list[Computation]] = (
        collections.defaultdict(list)
    )
    self._horizon_waiters: collections.defaultdict[int, list[Computation]] = (
        collections.defaultdict(list)
    )
    self._parked: dict[int, Computation] = {}
    self._drivers: set[Computation] = set()
    self._ready: collections.deque[Computation] = collections.deque()
    self._opened: int = -1
    self._closed: bool = False
    # Under `Timing.ASYNC`, rate-changing nodes that finished all control ticks.
    self._stopped: dict[int, int] = {}
    # Under `Timing.ASYNC`, driver emission tracking for active token bounds.
    self._emitted: dict[int, int] = {}
    self._driver_ports: dict[
        int, tuple[StreamPort, tuple[StreamPort, ...]]
    ] = {}
    self._in_step_out: dict[int, int] = {}
    # Built lazily by `unfinished()` / `describe()`, invalidated on `advance()`.
    self._owners: _Owners | None = None
    self._active_counts: dict[int, int] | None = None
    self._explained: dict[SlotKey, Unfinished] = {}
    self._init_drivers(retained_ids, fused_skip)

  def _init_demand_driven(self, demand_streams: Iterable[Stream]) -> None:
    """Initializes demand-driven root IDs, spawned sets, and first deps."""
    demand_ids = {s.id for s in demand_streams if not s.static}
    self._root_demand_ids = tuple(
        node.output.id
        for node in self._nodes
        if node.output.id in demand_ids
    )
    for node in self._nodes:
      if node.id not in self._per_tick:
        self._driver_demand[node.id] = -1
        continue
      self._spawned[node.output.id] = set()
      if not node.is_stateful and (
          hasattr(node.step_func, '_psyre_inst_func')
          or node.is_primitive('switch')
      ):
        for inp in node.inputs:
          if not inp.static:
            self._first_dep[node.output.id] = inp.id
            break
      elif (
          node.is_primitive('when', 'whennot', 'merge')
          and node.inputs
          and not node.inputs[0].static
      ):
        self._first_dep[node.output.id] = node.inputs[0].id

  def _build_per_tick_specs(self) -> dict[int, _PerTickSpec]:
    """Builds pre-resolved channel specs for sparse per-tick nodes."""
    return {
        node.id: _PerTickSpec(
            step_func_for(node),
            None if node.output.static else self.channel_of(node.output),
            tuple(
                (s, None if s.static else self.channel_of(s))
                for s in node.inputs
            ),
            tuple(
                (s, None if s.static else self.channel_of(s))
                for s in node.resets
            ),
        )
        for node in self._nodes
        if node.id in self._per_tick
    }

  def _park_driver(
      self, driver: Computation, coro: Coroutine[Any, Any, None]
  ) -> None:
    """Attaches `coro` to `driver` and registers it in `_drivers`/`_parked`."""
    driver.coro = coro
    self._drivers.add(driver)
    self._parked[driver.node.id] = driver

  def _init_drivers(
      self,
      retained_ids: AbstractSet[int] | None,
      fused_skip: set[int],
  ) -> None:
    """Instantiates persistent drivers and configures `KAHN` Tier-2 eviction."""
    track_eviction = self._domain is Domain.KAHN and retained_ids is not None
    effective_retained: set[int] = (
        set(retained_ids) if track_eviction and retained_ids else set()
    )
    readers_by_stream: dict[int, list[StreamPort]] = {}

    def track_reader(port: StreamPort, *, retain: bool = False) -> None:
      if not track_eviction or port.stream.static:
        return
      if retain:
        effective_retained.add(port.stream.id)
      else:
        readers_by_stream.setdefault(port.stream.id, []).append(port)

    for node in self._nodes:
      if node.id in self._per_tick or node.id in fused_skip:
        continue
      if node.id in self._split_nodes:
        driver = Computation(node, 0)
        self._park_driver(driver, self._drive_split(driver))
        continue
      grp = self._fused_by_spawn_id.get(node.id)
      if grp is not None:
        sel_port = self._port_of(grp[0].inputs[0])
        track_reader(sel_port)
        members: list[tuple[StreamPort, tuple[StreamPort, ...]]] = []
        for m_node in grp:
          o_port = self._port_of(m_node.output)
          arm_ports = tuple(self._port_of(s) for s in m_node.inputs[1:])
          for arm_port in arm_ports:
            track_reader(arm_port)
          if self._timing is Timing.ASYNC:
            self._driver_ports[m_node.id] = (o_port, (sel_port, *arm_ports))
          members.append((o_port, arm_ports))
        driver = Computation(node, 0)
        self._park_driver(
            driver,
            self._drive_fused_merges(
                driver, grp[0].kwargs['lookup'], sel_port, tuple(members)
            ),
        )
        continue

      o_port = self._port_of(node.output)
      in_ports = tuple(self._port_of(s) for s in node.inputs)
      rst_ports = tuple(self._port_of(s) for s in node.resets)
      if track_eviction:
        retain_inputs = not self._is_standard_reader(node)
        for in_port in in_ports:
          track_reader(in_port, retain=retain_inputs)
        if (
            self._timing is Timing.ASYNC
            and node.is_primitive('buffer')
            and len(node.inputs) >= 3
            and node.kwargs.get('ordering', 'legacy') == 'mealy'
            and not node.inputs[2].static
        ):
          effective_retained.add(node.inputs[2].id)
        for r_port in rst_ports:
          track_reader(r_port)
      driver = Computation(node, 0)
      self._park_driver(
          driver, self._drive(driver, o_port, in_ports, rst_ports)
      )

    if track_eviction:
      for node in self._nodes:
        out_s = node.output
        if not out_s.static and out_s.id not in effective_retained:
          self._channels[out_s.id].configure_eviction(
              readers_by_stream.get(out_s.id, [])
          )

  @property
  def horizon(self) -> int:
    """Returns the current executed horizon frontier."""
    return self._horizon

  @property
  def is_closed(self) -> bool:
    """Returns True after `close()` has unwound all computations."""
    return self._closed

  def channel_of(
      self, stream: Stream, *, create: bool = True
  ) -> SlotChannel | None:
    """Returns the per-session `SlotChannel` of dynamic `stream`."""
    if stream.static:
      if create:
        raise RuntimeError('Cannot create a SlotChannel for a static stream.')
      return None
    ch = self._channels.get(stream.id)
    if ch is None and create:
      ch = SlotChannel(stream, sparse=self._sparse, on_fill=self._wake_slot)
      self._channels[stream.id] = ch
    return ch

  def _port_of(self, stream: Stream, index: int = 0) -> StreamPort:
    """Creates a `StreamPort` cursor on `stream` at `index`."""
    return StreamPort(
        stream, None if stream.static else self.channel_of(stream), index
    )

  def trace(self, stream: Stream) -> list[Any]:
    """Returns materialized slots of `stream` up to `horizon`."""
    if stream.static:
      return stream.trace(self._horizon)
    ch = self._channels.get(stream.id)
    if ch is None:
      return [] if self._timing is Timing.ASYNC else [Bottom] * self._horizon
    if self._timing is Timing.ASYNC:
      return ch.trace(self._horizon, elide_trailing=True)
    return ch.trace(self._horizon, pad_bottom=True)

  def suspended(self) -> list[Computation]:
    """Returns computations waiting on a slot or horizon, in arrival order."""
    suspended: list[Computation] = []
    for comps in self._waiters.values():
      suspended.extend(comps)
    for comps in self._horizon_waiters.values():
      suspended.extend(comps)
    return suspended

  def _ensure_owners(self) -> _Owners:
    """Lazily builds the wait-graph owner index and `ASYNC` active bounds."""
    if self._owners is None:
      self._owners = self._index_owners()
      if self._timing is Timing.ASYNC:
        self._active_counts = self._compute_active_counts()
    return self._owners

  def unfinished(self, stream: Stream) -> dict[int, Unfinished]:
    """Returns why each unfilled slot of `stream` below `horizon` is unfilled."""
    if stream.static:
      return {}
    ch = self._channels.get(stream.id)
    if ch is not None and ch.filled_prefix >= self._horizon:
      return {}
    producer = self._producers.get(stream.id)
    if (
        self._timing is Timing.ASYNC
        and producer is not None
        and _is_never_emitting_when(producer)
        and self._is_standard_reader(producer)
    ):
      return {}
    if self._timing is Timing.ASYNC:
      owners = self._ensure_owners()
      limit = (
          self._active_counts.get(stream.id, self._horizon)
          if self._active_counts is not None
          else self._horizon
      )
    else:
      owners = None
      limit = self._horizon
    unfilled: Sequence[int] | None = None
    if self._demand_driven and producer is not None:
      if producer.id in self._per_tick:
        spawned = self._spawned.get(stream.id)
        if not spawned:
          return {}
        unfilled = sorted(tick for tick in spawned if tick < limit)
      else:
        limit = min(limit, self._driver_demand[producer.id] + 1)
    if unfilled is None:
      start = ch.filled_prefix if ch is not None else 0
      if ch is not None and self._sparse:
        slots = ch.slots
        unfilled = [tick for tick in range(start, limit) if tick not in slots]
      else:
        unfilled = range(start, limit)
    if not unfilled:
      return {}
    if owners is None:
      owners = self._ensure_owners()
    owners.streams.setdefault(stream.id, stream)
    return {tick: self._explain((stream.id, tick)) for tick in unfilled}

  def describe(self, why: Unfinished) -> str:
    """Returns why a slot is unfilled, in words, naming the operators involved."""
    if not why.cycle:
      if why.end is None:
        raise ValueError('Unfinished with no cycle must record an end slot.')
      owners = self._ensure_owners()
      stream_id, tick = why.end
      stream = owners.streams[stream_id]
      tag = stream._debug_tag()  # pylint: disable=protected-access
      producer = self._producers.get(stream_id)
      if producer is None:
        return f'wait for {tag}, which no operator produces'
      if why.verdict is Verdict.HORIZON:
        if tick < self._horizon:
          return (
              f'wait for {tag}@{tick}, past the {self._stopped[producer.id]} '
              f'token(s) emitted by {producer} below the horizon'
          )
        return f'wait for {tag}@{tick}, at or beyond the horizon'
      return f'wait for {tag}@{tick}, which {producer} did not fill'
    first = min(
        range(len(why.cycle)),
        key=lambda idx: (why.cycle[idx].node.id, why.cycle[idx].tick),
    )
    cycle = why.cycle[first:] + why.cycle[:first]
    path = ' -> '.join(str(comp.node) for comp in (*cycle, cycle[0]))
    backward = any(
        comp.waiting is not None and comp.waiting[1] > comp.tick
        for comp in cycle
    )
    in_order = dict.fromkeys(
        str(comp.node) for comp in cycle if comp in self._drivers
    )
    position = ' and sits on a backward cycle' if backward else ''
    notes = '; '.join(
        f'{name} runs its ticks in order{position}' for name in in_order
    )
    return f'circular wait {path}' + (f' ({notes})' if notes else '')

  def _index_owners(self) -> _Owners:
    """Indexes the streams and suspended computations of the current step."""
    owners = _Owners(per_tick={}, drivers={}, streams={})
    for node in self._nodes:
      for stream in (node.output, *node.inputs, *node.resets):
        owners.streams[stream.id] = stream
    for conditions in self._clock_conditions.values():
      for condition in conditions:
        owners.streams[condition.stream.id] = condition.stream
    for comp in self.suspended():
      if comp in self._drivers:
        grp = self._fused_by_spawn_id.get(comp.node.id)
        if grp is not None:
          for m_node in grp:
            owners.drivers[m_node.id] = comp
        else:
          owners.drivers[comp.node.id] = comp
      else:
        owners.per_tick[(comp.node.id, comp.tick)] = comp
    return owners

  def _compute_active_counts(self) -> dict[int, int]:
    """Computes each stream's active token bound under `Timing.ASYNC`."""
    assert self._owners is not None
    counts: dict[int, int] = {
        node.output.id: self._horizon for node in self._nodes
    }
    for node_id, (o_port, _) in self._driver_ports.items():
      self._emitted[node_id] = o_port.index

    def count_of(stream: Stream) -> int:
      return (
          self._horizon
          if stream.static
          else counts.get(stream.id, self._horizon)
      )

    def finished_last_tick_output(
        node: Node, driver: Computation, ctrl_bound: int
    ) -> bool:
      if driver.tick != ctrl_bound - 1 or node.id not in self._in_step_out:
        return False
      if node.is_primitive('shift'):
        return node.kwargs.get('stages', 1) > 0
      if node.is_primitive('buffer') and len(node.inputs) >= 3:
        ordering = node.kwargs.get('ordering', 'legacy')
        if ordering in ('moore', 'mealy'):
          o_port, in_ports = self._driver_ports[node.id]
          if in_ports[1].index < ctrl_bound or in_ports[2].index < ctrl_bound:
            return False
          if ordering == 'moore':
            return (
                driver.waiting is not None
                and driver.waiting[0] == node.inputs[0].id
            )
          if o_port.index > self._in_step_out[node.id]:
            return True
          return not bool(
              self._port_of(node.inputs[2], driver.tick).try_pull_ready()
          )
      return False

    def finished_bound(node: Node, ctrl_bound: int) -> bool:
      parked = self._parked.get(node.id)
      if parked is not None and parked.tick >= ctrl_bound:
        return True
      driver = self._owners.drivers.get(node.id)
      if driver is None or driver.waiting is None:
        return False
      if finished_last_tick_output(node, driver, ctrl_bound):
        return True
      if driver.tick < ctrl_bound:
        return False
      wait_sid, wait_tick = driver.waiting
      wait_stream = self._owners.streams.get(wait_sid)
      wait_bound = (
          self._horizon if wait_stream is None else count_of(wait_stream)
      )
      return wait_tick >= wait_bound

    def rate_changing_ctrl(node: Node) -> Sequence[Stream] | None:
      if node.is_primitive('when', 'whennot') and self._is_standard_reader(
          node
      ):
        return (node.inputs[0],)
      if node.is_primitive('shift') or (
          node.is_primitive('buffer') and len(node.inputs) >= 3
      ):
        return (*node.rate_inputs(), *node.resets)
      return None

    changed = True
    while changed:
      changed = False
      for node in self._nodes:
        out_id = node.output.id
        if (ctrl_streams := rate_changing_ctrl(node)) is not None:
          if _is_never_emitting_when(node):
            continue
          ctrl_bound = min(
              (count_of(s) for s in ctrl_streams), default=self._horizon
          )
          if finished_bound(node, ctrl_bound):
            new_n = self._emitted.get(node.id, 0)
            self._stopped[node.id] = new_n
          else:
            new_n = min(counts[out_id], ctrl_bound)
        else:
          same_rate = (*node.rate_inputs(), *node.resets)
          new_n = min((count_of(s) for s in same_rate), default=self._horizon)
        if new_n < counts[out_id]:
          counts[out_id] = new_n
          changed = True
    return counts

  def _owner(self, key: SlotKey) -> Computation | None:
    """Returns the suspended computation that owes slot `key`, if any."""
    assert self._owners is not None
    stream_id, tick = key
    if tick >= self._horizon:
      return None
    node = self._producers.get(stream_id)
    if node is None:
      return None
    if node.id in self._stopped and tick >= self._stopped[node.id]:
      return None
    if node.id in self._split_nodes:
      per_tick = self._owners.per_tick.get((node.id, tick))
      if per_tick is not None:
        return per_tick
      if tick < self._emitted.get(node.id, 0):
        return None
      return self._owners.drivers.get(node.id)
    if node.id in self._per_tick:
      return self._owners.per_tick.get((node.id, tick))
    driver = self._owners.drivers.get(node.id)
    if driver is None:
      return None
    emitted_floor = self._emitted.get(node.id, driver.tick)
    return driver if emitted_floor <= tick else None

  def _explain(self, key: SlotKey) -> Unfinished:
    """Follows wait chains from unfilled slot `key` to classify its verdict."""
    assert self._owners is not None
    walked: list[SlotKey] = []
    chain: list[Computation] = []
    met: dict[Computation, int] = {}
    while (why := self._explained.get(key)) is None:
      walked.append(key)
      owner = self._owner(key)
      if owner is None:
        stream_id, tick = key
        producer = self._producers.get(stream_id)
        cut = producer is not None and tick >= self._stopped.get(
            producer.id, self._horizon
        )
        why = Unfinished(
            Verdict.HORIZON if cut else Verdict.CIRCULAR, end=key
        )
        break
      if owner in met:
        why = Unfinished(Verdict.CIRCULAR, cycle=tuple(chain[met[owner] :]))
        break
      met[owner] = len(chain)
      chain.append(owner)
      assert owner.waiting is not None
      key = owner.waiting
    for slot in walked:
      self._explained[slot] = why
    return why

  def _demand_slot(self, stream_id: int, index: int) -> None:
    """Schedules computation of atomic slot `(stream_id, index)` if needed."""
    if self._closed:
      return
    if index >= self._horizon:
      if stream_id in self._producers:
        self._deferred_demands.setdefault(index, {})[stream_id] = None
      return
    channels = self._channels
    producers = self._producers
    per_tick = self._per_tick
    spawned_map = self._spawned
    first_dep = self._first_dep
    stack: list[Node] = []
    cur: int | None = stream_id
    while cur is not None:
      ch = channels.get(cur)
      if ch is not None and index in ch.slots:
        break
      producer = producers.get(cur)
      if producer is None:
        break
      if producer.id not in per_tick:
        if index > self._driver_demand[producer.id]:
          self._driver_demand[producer.id] = index
          driver = self._parked.pop(producer.id, None)
          if driver is not None:
            self._ready.append(driver)
        break
      spawned = spawned_map[cur]
      if index in spawned:
        break
      spawned.add(index)
      stack.append(producer)
      cur = first_dep.get(cur)
    if stack:
      ready_append = self._ready.append
      for producer in reversed(stack):
        ready_append(
            Computation(producer, index, self._compute(producer, index))
        )

  async def pull(self, port: StreamPort, *, _checked: bool = False) -> Any:
    """Reads the slot under `port`, demanding and suspending until filled."""
    if not _checked and (value := port.try_pull_ready()) is not UNREADY:
      return value
    while True:
      if self._demand_driven:
        self._demand_slot(port.stream.id, port.index)
      await _Wait((port.stream.id, port.index))
      if (value := port.try_pull_ready()) is not UNREADY:
        return value

  async def wait_horizon(self, target: int, *, _checked: bool = False) -> None:
    """Suspends until `self._horizon > target`."""
    if not _checked:
      validate_non_negative_int(target, 'index')
    while target >= self._horizon:
      await _Wait(None, target)

  async def nth_active_tick(self, stream: Stream, tick: int, n: int) -> int:
    """Returns the `n`-th tick after `tick` at which `stream`'s node is active."""
    if self._domain is not Domain.SCOTT:
      raise RuntimeError('nth_active_tick() requires a Domain.SCOTT run.')
    # Reject bool (subclass of int) without two isinstance calls.
    if type(tick) is not int or tick < 0:  # pylint: disable=unidiomatic-typecheck
      validate_non_negative_int(tick, 'tick')
    if type(n) is not int or n < 1:  # pylint: disable=unidiomatic-typecheck
      validate_positive_int(n, 'n')
    if stream.id not in self._any_order_streams:
      tag = stream._debug_tag()  # pylint: disable=protected-access
      raise RuntimeError(
          'nth_active_tick() needs the output port of an async generator '
          'step function marked @psyre_loop(any_order=True); got a port of '
          f'{tag}.'
      )
    if self._timing is Timing.ASYNC:
      target = tick + n
      while target >= self._horizon:
        await _Wait((stream.id, target), target)
      return target
    conditions = self._clock_conditions[stream.id]
    if not conditions and tick + n < self._horizon:
      return tick + n
    cond_ports = [
        (self._port_of(c.stream, tick), c.selects) for c in conditions
    ]
    while n:
      tick += 1
      while tick >= self._horizon:
        await _Wait((stream.id, tick), tick)
      for port, selects in cond_ports:
        port.index = tick
        if (value := port.try_pull_ready()) is UNREADY:
          value = await self.pull(port, _checked=True)
        if value is Absent or not selects(value):
          break
      else:
        n -= 1
    return tick

  def _wake_slot(self, stream: Stream, index: int, value: Any) -> None:
    """Schedules computations waiting on filled slot `(stream, index)`."""
    del value
    if self._demand_driven:
      spawned = self._spawned.get(stream.id)
      if spawned is not None:
        spawned.discard(index)
    if self._waiters:
      woken = self._waiters.pop((stream.id, index), None)
      if woken:
        self._ready.extend(woken)

  def _close_internal(self) -> list[Exception]:
    """Unwinds all live computations once and returns any close errors."""
    if self._closed:
      return []
    self._closed = True
    self._deferred_demands.clear()
    errors: list[Exception] = []
    base_exc: BaseException | None = None
    for comp in (*self._ready, *self._parked.values(), *self.suspended()):
      try:
        _abandon(comp.coro)
      except Exception as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        if base_exc is None:
          base_exc = exc
    if base_exc is not None:
      raise base_exc
    return errors

  def close(self) -> None:
    """Idempotently unwinds all parked and suspended computations."""
    errors = self._close_internal()
    if errors:
      raise ExceptionGroup(
          f'unhandled errors while closing a {self._domain} run', errors
      )

  def _drain_ready(self) -> None:
    """Runs queued computations until `_ready` is empty."""
    ready = self._ready
    resume = self._resume
    popleft = ready.popleft
    while ready:
      # Dequeued once it has run: if it fails, `_close_internal` closes it.
      resume(ready[0])
      popleft()

  def advance(self, target_horizon: int) -> None:
    """Advances execution incrementally from `self.horizon` to `target_horizon`."""
    validate_non_negative_int(target_horizon, 'horizon')
    if self._closed:
      raise RuntimeError('Cannot advance a closed RuntimeEngine.')
    if target_horizon < self._horizon:
      raise ValueError(
          f'Cannot move horizon backwards from {self._horizon} to '
          f'{target_horizon}.'
      )
    if target_horizon == self._horizon:
      return
    self._owners = None
    self._active_counts = None
    self._explained.clear()
    self._stopped.clear()
    prev_horizon = self._horizon
    self._horizon = target_horizon
    try:
      if self._horizon_waiters:
        for t in sorted(
            t for t in self._horizon_waiters if t < target_horizon
        ):
          self._ready.extend(self._horizon_waiters.pop(t))
      if self._demand_driven and self._deferred_demands:
        for idx in sorted(
            idx for idx in self._deferred_demands if idx < target_horizon
        ):
          for stream_id in self._deferred_demands.pop(idx):
            self._demand_slot(stream_id, idx)
      if self._ready:
        self._drain_ready()
      if self._demand_driven:
        for tick in range(prev_horizon, target_horizon):
          for root_id in self._root_demand_ids:
            self._demand_slot(root_id, tick)
            self._drain_ready()
      else:
        for tick in range(prev_horizon, target_horizon):
          self._open(tick)
          self._drain_ready()
    except Exception as exc:  # pylint: disable=broad-exception-caught
      close_errors = self._close_internal()
      raise ExceptionGroup(
          f'unhandled errors in a {self._domain} run', [exc, *close_errors]
      ) from None
    except BaseException:
      try:
        self._close_internal()
      except BaseException:  # pylint: disable=broad-exception-caught
        pass
      raise

  def _open(self, tick: int) -> None:
    """Opens `tick`: schedules its computations in causal order."""
    self._opened = tick
    parked = self._parked
    ready_append = self._ready.append
    for node, is_per_tick in self._open_plan:
      if is_per_tick:
        ready_append(Computation(node, tick, self._compute(node, tick)))
      elif (driver := parked.pop(node.id, None)) is not None:
        ready_append(driver)

  def _resume(self, comp: Computation) -> None:
    """Runs `comp` until it finishes or waits, and records what it waits on."""
    comp.waiting = None
    try:
      request = comp.coro.send(None)
    except StopIteration:
      return
    if request is _NEXT_TICK:
      self._parked[comp.node.id] = comp
      return
    if not isinstance(request, _Wait):
      raise RuntimeError(
          f'{comp.node} awaited {request!r} at tick {comp.tick}; an operator '
          'may only await psyre.common.pull(), pull_all(), nth_active_tick() '
          'or wait_horizon().'
      )
    if request.horizon is not None:
      comp.waiting = (
          (comp.node.output.id, request.horizon)
          if request.key is None
          else request.key
      )
      self._horizon_waiters[request.horizon].append(comp)
      return
    assert request.key is not None
    comp.waiting = request.key
    self._waiters[request.key].append(comp)

  async def _compute(self, node: Node, tick: int) -> None:
    """Computes per-tick `node` at `tick` with ports starting at `tick`."""
    spec = self._per_tick_specs[node.id]
    o_port = StreamPort(node.output, spec.out_channel, tick)
    in_ports = [StreamPort(s, ch, tick) for s, ch in spec.inputs]
    kwargs = node.kwargs
    if not node.is_stateful:
      if kwargs:
        await spec.step_func(o_port, *in_ports, **kwargs)
      else:
        await spec.step_func(o_port, *in_ports)
      return
    if spec.resets:
      reset_values = []
      for s, ch in spec.resets:
        rp = StreamPort(s, ch, tick)
        if (rv := rp.try_pull_ready()) is UNREADY:
          rv = await self.pull(rp, _checked=True)
        reset_values.append(rv)
      active, _ = next_start_flag(True, reset_values)
    else:
      active = True
    agen = spec.step_func(o_port, *in_ports, **kwargs)
    try:
      try:
        await anext(agen)
        await agen.asend(active)
      except StopAsyncIteration:
        pass
    finally:
      await agen.aclose()

  async def _drive(
      self,
      driver: Computation,
      o_port: StreamPort,
      in_ports: tuple[StreamPort, ...],
      rst_ports: tuple[StreamPort, ...],
  ) -> None:
    """Runs the ticks of `driver.node` in order across arbitrary horizons."""
    node = driver.node
    node_id = node.id
    demand = self._driver_demand if self._demand_driven else None
    step_func = step_func_for(node) if self._sparse else node.step_func
    kwargs = node.kwargs
    if self._timing is Timing.ASYNC:
      self._driver_ports[node_id] = (o_port, in_ports)
    if not node.is_stateful:
      for tick in itertools.count():
        driver.tick = tick
        while tick > (self._opened if demand is None else demand[node_id]):
          await _NEXT_TICK
        await step_func(o_port, *in_ports, **kwargs)
    track_in_step = self._timing is Timing.ASYNC and node.is_primitive(
        'buffer', 'shift'
    )
    agen = step_func(o_port, *in_ports, **kwargs)
    try:
      await anext(agen)
      start = True
      for tick in itertools.count():
        driver.tick = tick
        while tick > (self._opened if demand is None else demand[node_id]):
          await _NEXT_TICK
        if rst_ports:
          if len(rst_ports) == 1:
            rp = rst_ports[0]
            if (rv := rp.try_pull_ready()) is UNREADY:
              rv = await self.pull(rp, _checked=True)
            step_start, start = (
                (Absent, start) if rv is Absent else (start or bool(rv), False)
            )
          else:
            rvals = []
            for rp in rst_ports:
              if (rv := rp.try_pull_ready()) is UNREADY:
                rv = await self.pull(rp, _checked=True)
              rvals.append(rv)
            step_start, start = next_start_flag(start, rvals)
        else:
          step_start, start = start, False
        if track_in_step:
          self._in_step_out[node.id] = o_port.index
        await agen.asend(step_start)
        if track_in_step:
          self._in_step_out.pop(node.id, None)
    except StopAsyncIteration as err:
      raise RuntimeError(
          f'Stateful node {node.name!r} generator stopped unexpectedly.'
      ) from err
    finally:
      await agen.aclose()

  async def _drive_fused_merges(
      self,
      driver: Computation,
      lookup: MergeSelector,
      sel_port: StreamPort,
      members: tuple[tuple[StreamPort, tuple[StreamPort, ...]], ...],
  ) -> None:
    """Executes causally independent sibling `merge` nodes in one driver."""
    is_sync = self._timing is Timing.SYNC
    is_bool = lookup.is_boolean
    for tick in itertools.count():
      driver.tick = tick
      while tick > self._opened:
        await _NEXT_TICK
      if (tag := sel_port.try_pull_ready()) is UNREADY:
        tag = await self.pull(sel_port, _checked=True)
      sel = (
          None
          if (is_sync and tag is Absent)
          else ((0 if tag else 1) if is_bool else lookup(tag))
      )
      for o_port, arm_ports in members:
        if sel is None:
          o_port.push(Absent)
        else:
          arm = arm_ports[sel]
          if (val := arm.try_pull_ready()) is UNREADY:
            val = await self.pull(arm, _checked=True)
          o_port.push(val)
        if is_sync:
          if sel is not None and len(arm_ports) == 2:
            arm_ports[1 - sel].skip_absent()
          else:
            for idx, arm_port in enumerate(arm_ports):
              if idx != sel:
                arm_port.skip_absent()

  async def _copy_slot(
      self, out_ch: SlotChannel, out_idx: int, src_port: StreamPort
  ) -> None:
    """Copies one slot from `src_port` to `(out_ch, out_idx)`."""
    # Do not pass `_checked=True`: another queued computation may fill
    # `src_port` between `_emit_split_slot()` and `_copy_slot` starting.
    out_ch.push(await self.pull(src_port), out_idx)

  def _emit_split_slot(
      self,
      node: Node,
      out_ch: SlotChannel,
      slot: int,
      src: Stream,
      src_ch: SlotChannel | None,
      src_idx: int,
  ) -> None:
    """Emits `src[src_idx]` into `(out_ch, slot)` immediately or via copy."""
    src_port = StreamPort(src, src_ch, src_idx)
    if (val := src_port.try_pull_ready()) is not UNREADY:
      out_ch.push(val, slot)
      return
    self._ready.append(
        Computation(node, slot, self._copy_slot(out_ch, slot, src_port))
    )

  async def _drive_split_merge(
      self, driver: Computation, out_ch: SlotChannel, sel_port: StreamPort
  ) -> None:
    """Runs an `ASYNC` split `merge` driver scanning `sel_port` in order."""
    node = driver.node
    arm_streams = node.inputs[1:]
    arm_chs = tuple(
        None if s.static else self.channel_of(s) for s in arm_streams
    )
    lookup = node.kwargs['lookup']
    is_bool = lookup.is_boolean
    arm_counts = [0] * len(arm_streams)
    for tick in itertools.count():
      driver.tick = tick
      while tick > self._opened:
        await _NEXT_TICK
      if (tag := sel_port.try_pull_ready()) is UNREADY:
        tag = await self.pull(sel_port, _checked=True)
      arm_idx = (0 if tag else 1) if is_bool else lookup(tag)
      src_idx = arm_counts[arm_idx]
      arm_counts[arm_idx] = src_idx + 1
      self._emitted[node.id] = tick + 1
      self._emit_split_slot(
          node, out_ch, tick, arm_streams[arm_idx], arm_chs[arm_idx], src_idx
      )

  async def _drive_split_when(
      self, driver: Computation, out_ch: SlotChannel, sel_port: StreamPort
  ) -> None:
    """Runs an `ASYNC` split `when`/`whennot` driver scanning `sel_port`."""
    node = driver.node
    i_stream = node.inputs[1]
    i_ch = None if i_stream.static else self.channel_of(i_stream)
    selector = node.kwargs.get('selector')
    if node.is_primitive('whennot'):
      pred = operator.not_
    elif selector is None:
      pred = bool
    else:
      pred = selector
    emitted = 0
    for tick in itertools.count():
      driver.tick = tick
      while tick > self._opened:
        await _NEXT_TICK
      if (cond := sel_port.try_pull_ready()) is UNREADY:
        cond = await self.pull(sel_port, _checked=True)
      if pred(cond):
        slot = emitted
        emitted += 1
        self._emitted[node.id] = emitted
        self._emit_split_slot(node, out_ch, slot, i_stream, i_ch, tick)

  def _drive_split(self, driver: Computation) -> Coroutine[Any, Any, None]:
    """Returns the `ASYNC` split-driver coroutine for `driver.node`."""
    out_ch = self.channel_of(driver.node.output)
    assert out_ch is not None
    sel_port = self._port_of(driver.node.inputs[0])
    if driver.node.is_primitive('merge'):
      return self._drive_split_merge(driver, out_ch, sel_port)
    return self._drive_split_when(driver, out_ch, sel_port)
