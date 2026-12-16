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
"""Psyre Stage-2 engine of the Scott domain (`Timing.SYNC`, `Domain.SCOTT`).

Under `Domain.SCOTT` each value of a stream is computed once, in any order.
The engine keeps one *slot* per dynamic stream and tick, filled once by a
*computation*: a coroutine that the engine drives with `send`, without an
event loop. It opens the ticks one at a time. Opening tick k goes through the
nodes in causal order and queues, for each node, a new computation at k (a
node run per tick) or its driver (a node run in tick order); see
`ScottEngine._runs_per_tick`. A computation that reads an unfilled slot waits
until the slot is filled.

The step functions are those of `Domain.KAHN`, on `ScottPort`s, except that
built-in `post` nodes dispatch to the per-tick `_scott_post_step` kernel here.
A step function may await only `psyre.common.pull`, `psyre.common.pull_all`,
`psyre.common.nth_active_tick`, and `psyre.common.wait_horizon`. After a run,
the unfilled slots read as `Bottom`, and `ScottEngine.unfinished` tells why
each one is unfilled (`Verdict`).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Coroutine, Generator, Sequence
import dataclasses
import enum
import inspect
import logging
from typing import Any, NamedTuple

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    Absent,
    Bottom,
    UNREADY,
    format_tag,
    is_any_order_step_func,
    logger,
    next_start_flag,
    nth_active_tick,
    pull,
)
from psyre.graph import Node
from psyre.payload import (
    BUILTIN_SCALAR_TYPES,
    reject_callable,
    validate_non_negative_int,
    validate_positive_int,
)
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

# A slot of the table: (stream id, tick).
SlotKey = tuple[int, int]

_DEBUG = logging.DEBUG


async def _scott_post_step(o_stream, i_stream, *, n: int = 1):
  """Per-tick `post` kernel dispatched under `Domain.SCOTT` (`SYNC` & `ASYNC`)."""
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
  """Condition of one step of a node's clock.

  The node is active at tick t when every condition of its clock, read at t,
  is present and selects it.

  Attributes:
    stream: Condition stream of the step.
    selects: Returns True for a value of `stream` that selects the node.
  """

  stream: Stream
  selects: Callable[[Any], bool]


class _Wait:
  """Awaitable suspending the running computation until `key` is filled.

  A `None` key suspends a driver until its next tick is opened.
  """

  __slots__ = ('key',)

  def __init__(self, key: SlotKey | None):
    self.key = key

  def __await__(self) -> Generator[_Wait, None, None]:
    yield self


class _WaitHorizon:
  """Awaitable suspending the running computation until `horizon > target`."""

  __slots__ = ('target', 'key')

  def __init__(self, target: int, key: SlotKey | None = None):
    self.target = target
    self.key = key

  def __await__(self) -> Generator[_WaitHorizon, None, None]:
    yield self


_NEXT_TICK = _Wait(None)


class _AbandonError(BaseException):
  """Unwinds a suspended computation when its run ends."""


def _abandon(coro: Coroutine[Any, Any, None]) -> None:
  """Closes `coro`, unwinding the step functions it awaits, innermost first.

  Throws a private `BaseException` into `coro`, which runs the `finally`
  clauses of its step functions, as `asyncio.CancelledError` does in the Kahn
  engine. A step function that awaits while it unwinds gets the exception
  once more.

  Args:
    coro: Coroutine of a computation, not running.

  Raises:
    RuntimeError: If the coroutine awaits again while unwinding.
    Exception: Any error a step function raises while it unwinds.
  """
  if inspect.getcoroutinestate(coro) != inspect.CORO_SUSPENDED:
    coro.close()
    return
  try:
    coro.throw(_AbandonError())
  except (_AbandonError, StopIteration):
    return
  try:
    coro.throw(_AbandonError())
  except (_AbandonError, StopIteration):
    pass
  raise RuntimeError('An operator awaited while its run was being closed.')


class ScottPort:
  """Cursor of a step function on the slots of one stream, from a given tick.

  Same interface as `psyre.stream.StreamPort`: `try_pull_ready`, `pull`,
  `push`, `skip` and `skip_absent` each move the cursor by one, and `index`
  can be read and set. A static stream is read from its static sequence.
  """

  __slots__ = ('_engine', '_slots', 'stream', 'index')

  stream: Stream
  index: int

  def __init__(self, engine: ScottEngine, stream: Stream, index: int):
    self._engine = engine
    self._slots = None if stream.static else engine.slots_of(stream)
    self.stream = stream
    self.index = index

  def __str__(self) -> str:
    return f'{self._debug_tag()}@{self.index}'

  def _debug_tag(self) -> str:
    return self.stream._debug_tag()  # pylint: disable=protected-access

  def try_pull_ready(self) -> Any:
    """Reads the slot under the cursor if it is known, else `UNREADY`."""
    idx = self.index
    stream = self.stream
    if self._slots is None:
      value = (
          stream.const_value
          if stream.is_one_periodic
          else stream.static_value_at(idx)
      )
    else:
      if idx < 0:
        raise ValueError(f'Stream index must be non-negative, got {idx}.')
      value = self._slots.get(idx, UNREADY)
      if value is UNREADY:
        return UNREADY
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'pull %s, %s -> %s', self._debug_tag(), idx, format_tag(value)
      )
    self.index = idx + 1
    return value

  async def pull(self) -> Any:
    """Reads the slot under the cursor, waiting until it is filled."""
    return await self._engine.pull(self)

  def push(self, value: Any) -> None:
    """Fills the slot under the cursor and advances the cursor."""
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug(
          'push %s, %s <- %s', self._debug_tag(), self.index, format_tag(value)
      )
    self._engine.fill(self.stream, self.index, value)
    self.index += 1

  def skip(self) -> None:
    """Advances the cursor past an active-tick discarded slot."""
    if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
      logger.debug('skip %s, %s', self._debug_tag(), self.index)
    self.index += 1

  def skip_absent(self) -> None:
    """Advances past an inactive (`Absent`) dynamic slot, preserving statics."""
    if not self.stream.static:
      self.index += 1


class Computation:
  """Unit of work of the engine, run as a coroutine.

  For a node run per tick, the computation of the node at `tick`. For a node
  run in tick order, its driver: `tick` is the tick it is computing.

  Attributes:
    node: The node computed.
    tick: Tick computed (current tick of a driver).
    coro: Coroutine of the computation, driven with `send`.
    waiting: Slot the computation is suspended on, or `None`.
  """

  __slots__ = ('node', 'tick', 'coro', 'waiting')

  node: Node
  tick: int
  coro: Coroutine[Any, Any, None]  # Set by the engine after construction.
  waiting: SlotKey | None

  def __init__(self, node: Node, tick: int):
    self.node = node
    self.tick = tick
    self.waiting = None

  def __repr__(self) -> str:
    return (
        f'Computation({self.node}, tick={self.tick}, waiting={self.waiting})'
    )


class Verdict(enum.Enum):
  """Why a slot is unfilled when a run ends (`ScottEngine.unfinished`).

  * `HORIZON`: what the slot waits for, followed from computation to
    computation, ends on a slot at or beyond the horizon, or past the finite
    token count emitted below the horizon under `Timing.ASYNC`. A longer
    horizon may give the value.
  * `CIRCULAR`: the waits come back to a computation already met (a circular
    wait), or end on a slot that nothing will fill: a slot of a stream that no
    operator produces, or a slot below the horizon that its operator passed
    without filling it. No horizon gives the value.
  """

  HORIZON = enum.auto()
  CIRCULAR = enum.auto()


@dataclasses.dataclass(frozen=True, eq=False)
class Unfinished:
  """Why a slot is unfilled when a run ends.

  Attributes:
    verdict: Cut by the horizon, or circular.
    cycle: For a circular wait, its computations in wait order: each waits on
      a slot owed by the next one, the last on a slot owed by the first. Empty
      when the waits end on a slot.
    end: The slot the waits end on, or `None` for a circular wait.
  """

  verdict: Verdict
  cycle: tuple[Computation, ...] = ()
  end: SlotKey | None = None


class _Owners(NamedTuple):
  """Index of a finished run: who owes each unfilled slot."""

  producers: dict[int, Node]  # By output stream id.
  per_tick: dict[tuple[int, int], Computation]  # Suspended, by (node id, tick).
  drivers: dict[int, Computation]  # Suspended drivers, by node id.
  # By id: every stream of a node or of a clock condition of the run, and
  # those passed to `unfinished`.
  streams: dict[int, Stream]


class ScottEngine:
  """Runs lowered `Timing.SYNC` nodes slot by slot up to a horizon.

  Every slot is kept until the end of the run. After `run()` returns, the
  computations that never finished stay listed by `suspended()`, each with the
  slot it waits on, and `unfinished()` tells why a slot is unfilled.
  """

  def __init__(
      self,
      nodes: Sequence[Node],
      horizon: int,
      *,
      is_standard_reader: Callable[[Node], bool],
      clock_conditions: dict[int, tuple[ClockCondition, ...]] | None = None,
  ):
    """Initializes an engine.

    Args:
      nodes: Every node of the lowered graph, in causal order.
      horizon: Number of ticks to open.
      is_standard_reader: The scheduler's test that a node reads its ports with
        known cursor rules (`Scheduler`'s `_is_standard_reader`).
      clock_conditions: For each node with memory run per tick, by the id of
        its output stream, the conditions of the steps of its clock,
        outermost first (an empty tuple on the base clock).

    Raises:
      ValueError: If a node with memory run per tick has no entry in
        `clock_conditions`.
    """
    self._nodes: tuple[Node, ...] = tuple(nodes)
    self._horizon: int = horizon
    self._is_standard_reader = is_standard_reader
    self._in_order: frozenset[int] = frozenset(
        node.id for node in self._nodes if not self._runs_per_tick(node)
    )
    self._clock_conditions = dict(clock_conditions or {})
    for node in self._nodes:
      if (
          node.is_stateful
          and node.id not in self._in_order
          and node.output.id not in self._clock_conditions
      ):
        raise ValueError(
            f'No clock conditions given for {node}, run per tick.'
        )
    self._slots: dict[int, dict[int, Any]] = {
        node.output.id: {} for node in self._nodes
    }
    self._waiters: dict[SlotKey, list[Computation]] = {}
    self._horizon_waiters: dict[int, list[Computation]] = {}
    self._parked: dict[int, Computation] = {}
    self._ready: collections.deque[Computation] = collections.deque()
    self._opened: int = -1
    self._stopped: dict[int, int] = {}
    # Built by `unfinished()`, once the run has ended.
    self._owners: _Owners | None = None
    self._explained: dict[SlotKey, Unfinished] = {}

  def _runs_per_tick(self, node: Node) -> bool:
    """Returns True when `node` gets a new computation and new ports per tick.

    That is when its effective Stage-2 step function is marked
    `@psyre_loop(any_order=True)`, or when the node has no memory and is a
    standard reader. Every other node runs its ticks in order, on ports kept
    for the whole run.

    Args:
      node: Node of the lowered graph.
    """
    if is_any_order_step_func(step_func_for(node)):
      return True
    return not node.is_stateful and self._is_standard_reader(node)

  def slots_of(self, stream: Stream) -> dict[int, Any]:
    """Returns the filled slots of dynamic `stream`, by tick."""
    return self._slots.setdefault(stream.id, {})

  def trace(self, stream: Stream) -> list[Any]:
    """Returns the slots of `stream` below the horizon, `Bottom` if unfilled."""
    if stream.static:
      return stream.trace(self._horizon)
    slots = self._slots.get(stream.id, {})
    return [slots.get(k, Bottom) for k in range(self._horizon)]

  def suspended(self) -> list[Computation]:
    """Returns computations waiting on a slot or horizon, in arrival order."""
    suspended: list[Computation] = []
    for comps in self._waiters.values():
      suspended.extend(comps)
    for comps in self._horizon_waiters.values():
      suspended.extend(comps)
    return suspended

  def unfinished(self, stream: Stream) -> dict[int, Unfinished]:
    """Returns why each unfilled slot of `stream` below the horizon is unfilled.

    Called once `run()` has returned. The slot is owed by a computation: for a
    node run per tick, the computation of that tick; for a node run in tick
    order, its driver, if it waits at that tick or before. That computation
    waits on one slot, owed in turn by a computation, and so on. The chain
    ends:

    * on a computation already met: `Verdict.CIRCULAR`, with that cycle;
    * on a slot that no waiting computation owes: `Verdict.HORIZON` if an
      operator produces it and its tick is never computed, else
      `Verdict.CIRCULAR` (see `Verdict`).

    Each slot met is explained once, so explaining every unfilled slot of a
    run takes time linear in the number of slots and computations met.

    Args:
      stream: A stream of the run. A static stream has no unfilled slot.

    Returns:
      For each unfilled slot of `stream` below the horizon, by tick, why it is
      unfilled.
    """
    if stream.static:
      return {}
    slots = self._slots.get(stream.id, {})
    unfilled = [tick for tick in range(self._horizon) if tick not in slots]
    if not unfilled:
      return {}
    if self._owners is None:
      self._owners = self._index_owners()
    self._owners.streams.setdefault(stream.id, stream)
    return {tick: self._explain((stream.id, tick)) for tick in unfilled}

  def describe(self, why: Unfinished) -> str:
    """Returns why a slot is unfilled, in words, naming the operators involved.

    A circular wait lists its nodes in wait order, from the one with the
    lowest id, and names those that run their ticks in order. The cycle is
    called backward when one of its computations waits on a slot at a later
    tick than its own.

    Args:
      why: A result of `unfinished()` on this engine.
    """
    if not why.cycle:
      assert why.end is not None and self._owners is not None
      stream_id, tick = why.end
      stream = self._owners.streams[stream_id]
      tag = stream._debug_tag()  # pylint: disable=protected-access
      producer = self._owners.producers.get(stream_id)
      if producer is None:
        return f'wait for {tag}, which no operator produces'
      if why.verdict is Verdict.HORIZON:
        if tick < self._horizon:
          return (
              f'wait for {tag}@{tick}, which {producer} did not fill: its '
              'generator stopped where its static input reaches the horizon'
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
        str(comp.node) for comp in cycle if comp.node.id in self._in_order
    )
    position = ' and sits on a backward cycle' if backward else ''
    notes = '; '.join(
        f'{name} runs its ticks in order{position}' for name in in_order
    )
    return f'circular wait {path}' + (f' ({notes})' if notes else '')

  def _index_owners(self) -> _Owners:
    """Indexes the producers and the suspended computations of the run."""
    owners = _Owners(
        producers={node.output.id: node for node in self._nodes},
        per_tick={},
        drivers={},
        streams={},
    )
    for node in self._nodes:
      for stream in (node.output, *node.inputs, *node.resets):
        owners.streams[stream.id] = stream
    for conditions in self._clock_conditions.values():
      for condition in conditions:
        owners.streams[condition.stream.id] = condition.stream
    for comp in self.suspended():
      if comp.node.id in self._in_order:
        owners.drivers[comp.node.id] = comp
      else:
        owners.per_tick[(comp.node.id, comp.tick)] = comp
    return owners

  def _owner(self, key: SlotKey) -> Computation | None:
    """Returns the suspended computation that owes slot `key`, if any."""
    assert self._owners is not None
    stream_id, tick = key
    if tick >= self._horizon:
      return None
    node = self._owners.producers.get(stream_id)
    if node is None:
      return None
    if node.id not in self._in_order:
      return self._owners.per_tick.get((node.id, tick))
    driver = self._owners.drivers.get(node.id)
    return driver if driver is not None and driver.tick <= tick else None

  def _explain(self, key: SlotKey) -> Unfinished:
    """Follows the waits from unfilled slot `key` (see `unfinished`)."""
    assert self._owners is not None
    walked: list[SlotKey] = []
    chain: list[Computation] = []
    met: dict[Computation, int] = {}
    while (why := self._explained.get(key)) is None:
      walked.append(key)
      owner = self._owner(key)
      if owner is None:
        stream_id, tick = key
        producer = self._owners.producers.get(stream_id)
        # The ticks of a producer are computed below the horizon, and below
        # the tick where its generator stopped, if it did.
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

  async def pull(self, port: ScottPort) -> Any:
    """Reads the slot under `port`, suspending until it is filled."""
    while (value := port.try_pull_ready()) is UNREADY:
      await _Wait((port.stream.id, port.index))
    return value

  async def wait_horizon(self, target: int) -> None:
    """Suspends until `self._horizon > target`."""
    validate_non_negative_int(target, 'index')
    while target >= self._horizon:
      await _WaitHorizon(target)

  async def nth_active_tick(self, stream: Stream, tick: int, n: int) -> int:
    """Returns the `n`-th tick after `tick` at which a node is active.

    Answers `psyre.common.nth_active_tick` for the node whose output is
    `stream`, an async generator marked `@psyre_loop(any_order=True)`. The
    answer comes from the node's clock. On the base clock it is `tick + n`,
    read from no slot. On a subclock, at each tick after `tick`, the
    conditions of the clock are read outermost first, up to the first that is
    `Absent` or does not select the node. When the count reaches the horizon,
    on the base clock too, the computation suspends on `_WaitHorizon`.

    Args:
      stream: Output stream of the node.
      tick: Tick from which to count, the one the node computes.
      n: Number of active ticks to count after `tick`.

    Returns:
      The `n`-th tick after `tick` at which the node is active.

    Raises:
      ValueError: If `n` is not an integer >= 1.
      RuntimeError: If `stream` is not the output of such a node.
    """
    validate_positive_int(n, 'n')
    if stream.id not in self._clock_conditions:
      tag = stream._debug_tag()  # pylint: disable=protected-access
      raise RuntimeError(
          'nth_active_tick() needs the output port of an async generator '
          'step function marked @psyre_loop(any_order=True); got a port of '
          f'{tag}.'
      )
    conditions = self._clock_conditions[stream.id]
    if not conditions and tick + n < self._horizon:
      return tick + n
    while n:
      tick += 1
      while tick >= self._horizon:
        await _WaitHorizon(tick, (stream.id, tick))
      for condition in conditions:
        value = await self.pull(ScottPort(self, condition.stream, tick))
        if value is Absent or not condition.selects(value):
          break
      else:
        n -= 1
    return tick

  def fill(self, stream: Stream, index: int, value: Any) -> None:
    """Fills slot `(stream, index)` and schedules the computations it wakes.

    Args:
      stream: Dynamic stream of the slot.
      index: Tick of the slot.
      value: Value or `Absent`, checked as `Stream.push` checks it.

    Raises:
      RuntimeError: If `stream` is static or the slot is already filled.
      TypeError: If `value` is `Bottom`, a callable, or a `Stream`.
    """
    if stream.static:
      raise RuntimeError('Cannot push to a static stream.')
    if value is Bottom:
      raise TypeError(
          'Bottom cannot be pushed; only used to pad traces to horizon.'
      )
    if value is not Absent and type(value) not in BUILTIN_SCALAR_TYPES:
      reject_callable(value, label='Stream value', reject_streams=True)
    slots = self.slots_of(stream)
    if index in slots:
      tag = stream._debug_tag()  # pylint: disable=protected-access
      raise RuntimeError(f'Slot {index} of {tag} filled twice.')
    slots[index] = value
    woken = self._waiters.pop((stream.id, index), None)
    if woken:
      self._ready.extend(woken)

  def run(self) -> None:
    """Opens every tick below the horizon and runs it to completion.

    When the run ends or fails, every unfinished computation is closed
    (`_abandon`), each one even if closing another fails.

    Raises:
      ExceptionGroup: Holding the first error raised while computing a slot
        (by a step function, by the generator of a node other than `post`
        that stops, or by a step function awaiting anything but `pull` or
        `nth_active_tick`), then the errors raised while closing (a step
        function raising, or awaiting, in a `finally` clause), as the
        `asyncio.TaskGroup` of the Kahn engine does. Errors raised while
        closing also fail the run on their own.
    """
    for node in self._nodes:
      if node.id in self._in_order:
        driver = Computation(node, 0)
        driver.coro = self._drive(driver)
        self._parked[node.id] = driver
    errors: list[Exception] = []
    try:
      for tick in range(self._horizon):
        self._open(tick)
        while self._ready:
          # Dequeued once it has run: if it fails, it is closed below.
          self._resume(self._ready[0])
          self._ready.popleft()
    except Exception as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)
    finally:
      for comp in (*self._ready, *self._parked.values(), *self.suspended()):
        try:
          _abandon(comp.coro)
        except Exception as exc:  # pylint: disable=broad-exception-caught
          errors.append(exc)
    if errors:
      raise ExceptionGroup('unhandled errors in a Domain.SCOTT run', errors)

  def _open(self, tick: int) -> None:
    """Opens `tick`: schedules its computations in causal order."""
    self._opened = tick
    for node in self._nodes:
      if node.id in self._in_order:
        driver = self._parked.pop(node.id, None)
        if driver is not None:
          self._ready.append(driver)
      else:
        comp = Computation(node, tick)
        comp.coro = self._compute(node, tick)
        self._ready.append(comp)

  def _resume(self, comp: Computation) -> None:
    """Runs `comp` until it finishes or waits, and records what it waits on."""
    comp.waiting = None
    try:
      request = comp.coro.send(None)
    except StopIteration:
      return
    if isinstance(request, _WaitHorizon):
      comp.waiting = (
          (comp.node.output.id, request.target)
          if request.key is None
          else request.key
      )
      self._horizon_waiters.setdefault(request.target, []).append(comp)
      return
    if not isinstance(request, _Wait):
      raise RuntimeError(
          f'{comp.node} awaited {request!r} at tick {comp.tick}; under '
          'Domain.SCOTT an operator may only await psyre.common.pull(), '
          'pull_all(), nth_active_tick() or wait_horizon().'
      )
    if request.key is None:
      self._parked[comp.node.id] = comp
    else:
      comp.waiting = request.key
      self._waiters.setdefault(request.key, []).append(comp)

  async def _compute(self, node: Node, tick: int) -> None:
    """Computes `node`, run per tick, at `tick`, with ports starting at `tick`.

    The async generator of a node with memory is created for this tick only
    and stepped once: its one `yield` receives `True` if the node is active at
    `tick`, `Absent` if not. It is closed when it ends or yields again.

    Args:
      node: Node run per tick.
      tick: Tick computed.
    """
    step_func = step_func_for(node)
    o_port = ScottPort(self, node.output, tick)
    in_ports = [ScottPort(self, s, tick) for s in node.inputs]
    if not node.is_stateful:
      await step_func(o_port, *in_ports, **node.kwargs)
      return
    reset_values = [
        await self.pull(ScottPort(self, s, tick)) for s in node.resets
    ]
    active, _ = next_start_flag(True, reset_values)
    agen = step_func(o_port, *in_ports, **node.kwargs)
    try:
      try:
        await anext(agen)
        await agen.asend(active)
      except StopAsyncIteration:
        pass
    finally:
      # The generator is closed here. If the run ends or fails while it waits
      # for a slot, `_abandon` unwinds the generator first and this is a no-op.
      await agen.aclose()

  async def _tick_open(self, driver: Computation, tick: int) -> None:
    """Waits until `tick` is open, then marks `driver` as computing it."""
    if tick > self._opened:
      await _NEXT_TICK
    driver.tick = tick

  async def _drive(self, driver: Computation) -> None:
    """Runs the ticks of `driver.node` in order, on ports kept for the run.

    The async generator of a node with memory is created once and stepped once
    per tick with the `start` flag derived from its resets; any other step
    function is called once per tick, as `Scheduler._run_node` does.

    Args:
      driver: The node's driver, updated with the tick it computes.

    Raises:
      RuntimeError: If a stateful node's generator stops unexpectedly.
    """
    node = driver.node
    step_func, kwargs = step_func_for(node), node.kwargs
    o_port = ScottPort(self, node.output, 0)
    in_ports = [ScottPort(self, s, 0) for s in node.inputs]
    if not node.is_stateful:
      for tick in range(self._horizon):
        await self._tick_open(driver, tick)
        await step_func(o_port, *in_ports, **kwargs)
      return
    rst_ports = [ScottPort(self, s, 0) for s in node.resets]
    agen = step_func(o_port, *in_ports, **kwargs)
    try:
      await anext(agen)
      start = True
      for tick in range(self._horizon):
        await self._tick_open(driver, tick)
        reset_values = [await self.pull(r_port) for r_port in rst_ports]
        step_start, start = next_start_flag(start, reset_values)
        try:
          await agen.asend(step_start)
        except StopAsyncIteration as err:
          raise RuntimeError(
              f'Stateful node {node.name!r} generator stopped unexpectedly.'
          ) from err
    finally:
      await agen.aclose()
