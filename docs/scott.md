# `psyre.scott`

Stage-2 execution engine of the Scott domain (`Timing.SYNC` +
`Domain.SCOTT`): a table of slots, each filled once and in any order by
coroutines driven with `send`, with ticks opened one at a time and no
`asyncio` event loop.

## Overview & Role

Under `Domain.SCOTT`, each value of a stream is computed once, in any order
(see [`Domain`](common.md#execution-settings-timing--domain)): a value may
wait for a value of a later tick. Only `Timing.SYNC` is supported:
`Timing.ASYNC` with `Domain.SCOTT` raises `NotImplementedError`.

A [`Scheduler`](scheduler.md#scott-domain-runs-domainscott) whose domain is
`Domain.SCOTT` checks clocks and lowers resets as for any `Timing.SYNC` run,
orders the lowered nodes with
[`causal_node_order`](analysis.md#causal_node_order), and runs them on a
`ScottEngine` instead of one `asyncio.Task` per node.

The step functions are those of `Domain.KAHN`, except `post`, which has its
own in [`sync_scott_primitives`](sync_scott_primitives.md). They use a
`ScottPort` in place of a [`StreamPort`](stream.md#streamport), and reach the
engine through [`common.pull`](common.md#runtime-execution--decorators) and
[`common.nth_active_tick`](common.md#later-active-ticks-nth_active_tick).

## Design & Key Invariants

### Slots: One Value per Stream and Tick

- **Slot**: One value of one dynamic stream at one tick, keyed by
  `SlotKey = (stream.id, tick)`. The engine keeps the slots in its own table,
  never in `Stream.seq`. A static stream has no slots: it is read from its
  [`StaticSequence`](static_stream.md#staticsequence).
- **Filled once, in any order**: `fill(stream, index, value)` applies the
  checks of `Stream.push` (`RuntimeError` on a static stream, `TypeError` on
  `Bottom`, callables, thunks, and `Stream`s), accepts any tick, and raises
  `RuntimeError` (`'Slot <k> of <stream> filled twice.'`) on a second write.
  `Absent` is an ordinary slot value.
- **No eviction**: Every slot is kept until the end of the run, so any stream
  can be traced.

### Two Ways to Run a Node (`_runs_per_tick`)

The engine runs each node as one or more *computations*, coroutines that it
drives with `send`. `ScottEngine._runs_per_tick(node)` chooses how a node
runs:

- **Per tick**: When tick `k` opens, a new computation calls the step
  function once, with new ports at index `k`. This applies to a step function
  marked `@psyre_loop(any_order=True)`, such as `post`, and to a node without
  memory whose step function is a standard reader (`is_standard_reader`): a
  built-in primitive (`when`, `whennot`, `merge`, `switch`, the
  [`common_primitives`](common_primitives.md)), a step function made by
  `@psyre_comb` (`Stream` operators and pure lifted NumPy and JAX functions
  included), or one marked `_psyre_standard_reader`. The computations of one
  node at different ticks are independent.
- **In tick order**: One computation, the *driver*, runs the node for the
  whole run, on ports created once at index `0`, as `Scheduler._run_node`
  does. At each tick, it waits until the tick is open, then calls the step
  function once, or steps its async generator once. This applies to every
  other node: nodes with memory (such as `fby`, `pre`, `counter`,
  `@psyre_sequ` functions, `Stream.__setitem__`, impure lifted NumPy and JAX
  functions, and the `static_stream` and `reset_latch` nodes of
  `lower_resets`) and every `@psyre_loop` step function not marked
  `any_order`.

### Opening Ticks & Order of Work

- `run()` opens the ticks `0 .. horizon - 1` one at a time. Opening tick `k`
  goes through the nodes in causal order and appends to a first-in first-out
  queue either the node's driver, when it waits for a new tick, or a new
  computation of the node at `k`. The queue runs until it is empty before the
  next tick opens.
- A computation runs until it finishes or waits for an unfilled slot. A value
  that needs a later tick waits until that tick opens; one that needs a tick
  at or beyond the horizon is never computed.
- The order of work depends only on the graph and its inputs.

### Suspension Without an Event Loop

- `ScottEngine.pull(port)` reads the slot under the cursor of `port`. While
  the slot is unfilled, the computation waits on it (`Computation.waiting`).
  `fill` appends the computations waiting on the slot to the end of the
  queue, and each one reads it again.
- A step function may await only `pull`
  ([`common.pull`](common.md#runtime-execution--decorators), `pull_all`,
  `Scheduler.pull`, or `port.pull()`) and `nth_active_tick`, directly or
  through the coroutines and async generators it awaits. Any other suspension
  (such as `await asyncio.sleep(0)`, which works under `Domain.KAHN`) fails
  the run with `RuntimeError` (`'<node> awaited <request> at tick <k>; under
  Domain.SCOTT an operator may only await psyre.common.pull(), pull_all() or
  nth_active_tick().'`).

### `ScottPort` vs. `StreamPort`

`ScottPort` has the interface of [`StreamPort`](stream.md#streamport)
(`stream`, `index`, `try_pull_ready`, `pull`, `push`, `skip`,
`skip_absent`), on the engine's table instead of `Stream.seq`:

- `try_pull_ready()` returns `UNREADY`, without moving the cursor, while the
  slot under the cursor is unfilled.
- `push(value)` fills the slot under the cursor, at any tick.
- A static stream is read from its static sequence and is never `UNREADY`.
- Nothing is evicted, and `index` may be set, as `post` does to read its
  input at a later tick.

### Start Flag of Step Functions with Memory

- **In tick order**: The driver creates the async generator once and primes
  it with `anext`. At each tick, it reads the reset ports of the node at that
  tick, derives the flag with
  [`common.next_start_flag`](common.md#start-flag-of-stateful-nodes-next_start_flag),
  and sends it with `asend`: `True` to restart, `False` to continue, `Absent`
  on an inactive tick. The generator is closed (`aclose()`) when the driver
  ends.
- **Per tick** (an async generator marked `any_order`): The computation at
  tick `k` reads the reset ports at `k`, creates a generator for `k` only,
  primes it, and sends it one flag: `True` if the node is active at `k`,
  `Absent` if not. The generator is closed when it ends or yields again.
- **A generator that stops** (`asend` raises `StopAsyncIteration`) ends its
  driver. For the `post` of
  [`sync_primitives`](sync_primitives.md#lookahead-post--one-time-priming),
  when a program calls it directly, this is a clean end: its slots from that
  tick on stay unfilled
  ([`Verdict.HORIZON`](#verdicts-on-unfinished-values-unfinished)). For any
  other node, the run fails with `RuntimeError` (`'Stateful node <name>
  generator stopped unexpectedly.'`).

### Active Ticks (`nth_active_tick`)

At tick `k`, an async generator marked `any_order` may call
`await common.nth_active_tick(o_port, n)`: the `n`-th tick after `k` at which
its node is active. The answer comes from the node's clock.

- On the base clock, it is `k + n`, read from no slot.
- On a subclock, the node is active at a tick when the condition of every
  step of its clock is present there and selects the node. The engine reads
  these conditions ([`ClockCondition`](#clockcondition)) outermost first and
  stops at the first that is `Absent` or does not select the node.
- Whether the node is active at a tick at or past the horizon is never known,
  on the base clock too. When the count reaches the horizon, the computation
  waits until the run ends, and its slot is cut by the horizon
  ([`Verdict.HORIZON`](#verdicts-on-unfinished-values-unfinished)).

### End of a Run & Errors

- **Closing**: When the queue of the last tick is empty, or at the first
  error, `run()` closes every unfinished computation, each one even if
  closing another fails. Closing runs the `finally` clauses of its step
  functions, innermost first, as `asyncio.CancelledError` does in a
  `Domain.KAHN` run. A step function that awaits while it is closed fails the
  run with `RuntimeError('An operator awaited while its run was being
  closed.')`.
- **Unfinished values**: The slots that unfinished computations would have
  filled read as `Bottom`, anywhere in the trace; a trace always has
  `horizon` entries. After `run()`, `suspended()` lists the computations that
  were waiting.
- **Errors**: The first error raised while computing a slot stops the run,
  and no later tick opens. `run()` raises `ExceptionGroup('unhandled errors
  in a Domain.SCOTT run', ...)` holding that error first, then the errors
  raised while closing, as the `asyncio.TaskGroup` of a `Domain.KAHN` run
  does. Errors raised while closing also fail the run on their own.

### Verdicts on Unfinished Values (`unfinished`)

After `run()`, `unfinished(stream)` tells why each unfilled slot of `stream`
below the horizon is unfilled. The slot is owed by a waiting computation: for
a node run per tick, the one of that tick; for a node run in tick order, its
driver, if it waits at that tick or before. That computation waits on another
slot, owed in turn, and so on, until one of two verdicts:

- **`Verdict.HORIZON`**: The waits end on a slot that a node produces, at or
  beyond the horizon, or from the tick where the generator of a `post` run in
  tick order stopped. A longer horizon may give the value.
- **`Verdict.CIRCULAR`**: The waits come back to a computation already met (a
  circular wait), or end on a slot that nothing will fill: a slot of a stream
  that no node produces, or a slot below the horizon that its node passed
  without filling it. No horizon gives the value.

[`Scheduler`](scheduler.md#scott-domain-runs-domainscott) reads the verdicts
on the requested outputs after each run.

### Differences from `Domain.KAHN`

For one program run under `Timing.SYNC` in both domains, with the same
arguments and horizon:

- **Values**: Every value of the `Domain.KAHN` run (every trace entry but
  `Bottom`) is also computed, and equal, by the `Domain.SCOTT` run, provided
  the program has no impure operator, every step function awaits only `pull`
  or `nth_active_tick`, and no operator raises on a value that only the Scott
  run computes. The Scott run may compute more values.
- **`Bottom` and flags**: A `Domain.KAHN` run stops a node at its first
  missing value and pads the rest of its trace with `Bottom`, or returns
  shorter traces and sets `deadlocked` on a deadlock. A Scott run has
  `Bottom` only where a slot is unfilled, and sets `deadlocked` and
  `truncated` from the
  [verdicts](#verdicts-on-unfinished-values-unfinished).
- **Impure operators**: Operators are called tick by tick, in causal order
  within a tick, so impure operators can be called in another order than
  under `Domain.KAHN` (random draws land on other slots), the same on every
  run.
- **In-place mutation**: `stream[key] = value` is undefined across suspended
  ticks: a computation that resumes at a later tick reads the payload as
  mutated since.
- **Errors**: An operator that raises on a value that only the Scott run
  computes fails the Scott run.

## Public API Reference

`psyre.scott` is not re-exported from top-level `psyre`: a run selects it with
`domain=Domain.SCOTT`, and `Scheduler` creates the engine.

### `SlotKey`

```python
SlotKey = tuple[int, int]  # (stream id, tick)
```

Key of one slot of the table.

### `ScottPort`

```python
class ScottPort:
    stream: Stream
    index: int

    def __init__(self, engine: ScottEngine, stream: Stream, index: int) -> None
```

Slotted (`__slots__ = ('_engine', '_slots', 'stream', 'index')`) cursor of a
step function on the slots of one stream, from tick `index`
(`str(port)` is `'<stream>@<index>'`):

- `try_pull_ready() -> Any` (`ValueError` on a negative index of a dynamic
  stream)
- `async def pull() -> Any` (through `ScottEngine.pull`)
- `push(value: Any) -> None` (through `ScottEngine.fill`)
- `skip() -> None`, `skip_absent() -> None`

### `Computation`

```python
class Computation:
    node: Node
    tick: int
    coro: Coroutine[Any, Any, None]  # set by the engine after construction
    waiting: SlotKey | None

    def __init__(self, node: Node, tick: int) -> None
```

One node at `tick`, for a node run per tick, or the driver of a node run in
tick order, `tick` being the tick it computes. `waiting` is the slot it waits
on, or `None`.

### `ClockCondition`

```python
class ClockCondition(NamedTuple):
    stream: Stream
    selects: Callable[[Any], bool]
```

Condition of one step of a node's clock: the node is active at a tick only if
the slot of `stream` there is present and `selects` it (see
[Active Ticks](#active-ticks-nth_active_tick)).

### `Verdict` & `Unfinished`

```python
@dataclasses.dataclass(frozen=True, eq=False)
class Unfinished:
    verdict: Verdict
    cycle: tuple[Computation, ...] = ()
    end: SlotKey | None = None
```

Why one slot is unfilled when a run ends. `Verdict` is an `Enum` with members
`HORIZON` and `CIRCULAR` (see
[Verdicts](#verdicts-on-unfinished-values-unfinished)). `cycle` holds the
computations of a circular wait, each waiting on a slot owed by the next, or
`()`; `end` is the slot the waits end on, or `None`. Slots whose waits meet
share one `Unfinished`.

### `ScottEngine`

```python
class ScottEngine:
    def __init__(
        self,
        nodes: Sequence[Node],
        horizon: int,
        *,
        is_standard_reader: Callable[[Node], bool],
        clock_conditions: dict[int, tuple[ClockCondition, ...]] | None = None,
    ) -> None
```

Runs the nodes of a lowered `Timing.SYNC` graph slot by slot up to `horizon`.
`nodes` holds every node of the graph, in causal order. `is_standard_reader`
is the scheduler's test of a standard reader (see
[Two Ways to Run a Node](#two-ways-to-run-a-node-_runs_per_tick)).
`clock_conditions` maps the output stream id of each async generator run per
tick to the conditions of the steps of its clock, outermost first (an empty
tuple on the base clock); a missing entry raises `ValueError` (`'No clock
conditions given for <node>, run per tick.'`).

- `run() -> None`: Opens every tick below the horizon, runs each to
  completion, then closes the unfinished computations; raises
  `ExceptionGroup` on any error (see
  [End of a Run & Errors](#end-of-a-run--errors)).
- `async def pull(port: ScottPort) -> Any`: Reads the slot under `port`,
  waiting until it is filled.
- `async def nth_active_tick(stream: Stream, tick: int, n: int) -> int`: The
  `n`-th tick after `tick` at which the node whose output is `stream` is
  active (see [Active Ticks](#active-ticks-nth_active_tick)); raises
  `ValueError` (`'n must be an integer >= 1, got <n>.'`) when `n` is not an
  integer >= 1, and `RuntimeError` (`'nth_active_tick() needs the output port
  of an async generator step function marked @psyre_loop(any_order=True); got
  a port of <stream>.'`) when `stream` has no entry in `clock_conditions`.
- `fill(stream: Stream, index: int, value: Any) -> None`: Fills slot
  `(stream, index)` and queues the computations waiting on it.
- `slots_of(stream: Stream) -> dict[int, Any]`: Filled slots of dynamic
  `stream`, by tick.
- `trace(stream: Stream) -> list[Any]`: `horizon` entries, `Bottom` where a
  slot is unfilled.
- `suspended() -> list[Computation]`: Computations waiting on a slot, grouped
  by slot, then in arrival order.
- `unfinished(stream: Stream) -> dict[int, Unfinished]`: After `run()`, why
  each unfilled slot of `stream` below the horizon is unfilled, by tick.
- `describe(why: Unfinished) -> str`: A result of `unfinished()`, in words.

## See Also

- [`psyre.scheduler`](scheduler.md#scott-domain-runs-domainscott) — Engine selection, clock conditions, trace extraction, and the flags of a run
- [`psyre.common`](common.md#execution-settings-timing--domain) — `Timing` and `Domain`, `pull`, `nth_active_tick`, `any_order`, and `next_start_flag`
- [`psyre.stream`](stream.md#streamport) — `StreamPort`, whose interface `ScottPort` follows
- [`psyre.sync_scott_primitives`](sync_scott_primitives.md) — The per-tick `post` of `Domain.SCOTT`, and recurrences through `post`
