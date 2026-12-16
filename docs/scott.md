# `psyre.scott`

Unified event-loop-free Stage-2 execution engine (`RuntimeEngine`) driving all
four `(Timing, Domain)` combinations (`Timing.SYNC` and `Timing.ASYNC`, under
both `Domain.KAHN` and `Domain.SCOTT`) via direct coroutine `send(None)`
stepping, incremental `advance(horizon)` resumption, pull-on-demand per-slot
evaluation under `(Timing.SYNC, Domain.SCOTT)`, and deterministic `close()`
unwinding.

## Overview & Role

`psyre.scott` implements the single Stage-2 execution runtime behind
[`Scheduler`](scheduler.md). Rather than running `asyncio` tasks for
`Domain.KAHN` and a separate runtime for `Domain.SCOTT`, `RuntimeEngine`
executes every mode without an event loop:

- Under **`Domain.KAHN`**, every node runs as a persistent in-order driver
  (with optional sibling-`merge` fusion) over dense
  [`SlotChannel`](stream.md#slotchannel)s with Tier-2 sliding-window eviction.
- Under **`Domain.SCOTT`**, each slot of a stream is computed once, in any
  order (see [`Domain`](common.md#execution-settings-timing--domain)), backed
  by sparse [`SlotChannel`](stream.md#slotchannel)s so a slot may wait for a
  later tick (`post` recurrences). Both `Timing.SYNC` and `Timing.ASYNC` are
  supported.

Stage-1 `Graph`s are domain-independent: step functions come from
`sync_primitives` or `async_primitives`, except that under `Domain.SCOTT`,
`step_func_for(node)` dispatches built-in `post` nodes to the per-tick
`_scott_post_step` kernel (for both `Timing.SYNC` and `Timing.ASYNC`), and
under `(Timing.ASYNC, Domain.SCOTT)`, built-in `when`, `whennot`, and `merge`
use control/data-split drivers inside the engine. Every step function uses the
unified [`StreamPort`](stream.md#streamport) cursor and communicates with the
engine through [`common.pull`](common.md#runtime-execution--decorators),
`common.pull_all`, [`common.nth_active_tick`](common.md#later-active-ticks-nth_active_tick),
and `common.wait_horizon`.

## Design & Key Invariants

### Slots & Per-Session `SlotChannel`s

- **Slot**: One atomic value (scalar, `Absent`, or complete PyTree/tuple
  payload) of one dynamic stream at one tick, keyed by
  `SlotKey = (stream.id, tick)`. Dynamic slot storage lives strictly in
  per-session [`SlotChannel`](stream.md#slotchannel) instances owned by the
  engine, never on Stage-1 [`Stream`](stream.md#stream) objects. Static streams
  are read directly from their [`StaticSequence`](static_stream.md#staticsequence).
- **Dense vs. sparse channels**: `Domain.KAHN` allocates dense channels
  (`sparse=False`, enforcing in-order pushes and supporting Tier-2 eviction).
  `Domain.SCOTT` allocates sparse channels (`sparse=True`, accepting
  out-of-order single-assignment pushes with no eviction, raising
  `RuntimeError('Slot <k> of <stream> filled twice.')` on duplicate writes).
- **Validation**: `SlotChannel.push(value, index)` validates every write
  (`TypeError` on `Bottom`, callables, thunks, or `Stream`s; `SlotChannel`
  rejects static streams upfront). `Absent` is an ordinary slot value.

### Two Ways to Run a Node

The engine runs each node as one or more *computations* (coroutines driven with
`send(None)`). Under `Domain.KAHN`, every node runs in tick order (with
optional sibling-`merge` fusion). Under `Domain.SCOTT`, `RuntimeEngine` chooses
how each node executes during initialization:

- **Per tick**: A fresh computation runs the step function for one tick `k` on
  ports starting at index `k`. This applies to step functions marked
  `@psyre_loop(any_order=True)` (including built-in `post` via
  `step_func_for`), and to stateless nodes whose step function is a standard
  reader (`is_standard_reader`: built-in primitives such as `switch`,
  [`common_primitives`](common_primitives.md), and under `Timing.SYNC` also
  `when`, `whennot`, `merge`; `@psyre_comb` operators including lifted NumPy
  and JAX pure ops; or functions marked `_psyre_standard_reader`).
- **Control/data-split (`Timing.ASYNC` + `Domain.SCOTT`)**: Built-in `when`,
  `whennot`, and `merge` run one control driver scanning the selector stream in
  index order without awaiting data inputs, spawning an independent per-slot
  copy computation for each selected token so backward `post` recurrences on
  data streams resolve out of order.
- **In tick order**: One persistent *driver* coroutine runs the node across all
  ticks and across incremental `advance()` horizons, on ports created once at
  index `0`. This applies to all `Domain.KAHN` nodes and to stateful /
  non-`any_order` `Domain.SCOTT` nodes (`fby`, `pre`, `counter`, `buffer`,
  `shift_reg`, `@psyre_sequ`, `Stream.__setitem__`, impure lifted ops,
  `static_stream`, `reset_latch`, and plain `@psyre_loop` operators).

### Pull-On-Demand Per-Slot Evaluation

Under `(Timing.SYNC, Domain.SCOTT)`, when `demand_streams` is provided (passed
by `Scheduler` as the requested outputs when `retain_all=False`) and the graph
contains no side-effect nodes (`is_side_effect_step_func`), `RuntimeEngine`
evaluates atomic stream slots lazily on demand within `[0, horizon)`:

- **Causal root demand**: For each new tick `k`, the engine demands only the
  requested output streams in `causal_node_order`, draining ready work after
  each root.
- **Recursive pull demand (`_demand_slot`)**: Whenever a computation calls
  `pull(port)` on an unfilled slot `(stream_id, index)` with
  `0 <= index < horizon`, the engine schedules that atomic slot's producer:
  spawning a per-tick `Computation(producer, index)` (at most once while
  unfilled) or advancing an in-order driver's demand frontier up to `index`.
  Pulls with `index >= horizon` are recorded in `_deferred_demands` and
  dispatched in `O(1)` amortized work when a later `advance()` crosses `index`.
- **Skipped unselected arms**: Because `merge` pulls only its selected arm at
  tick `k` and calls `skip_absent()` on unselected arms, unselected
  `match`/`automaton` branches and unused `post` nodes (such as the unselected
  `post` at the final tick of `backfill`) are never demanded or spawned.
  `unfinished()` skips undemanded internal slots rather than reporting them as
  `Verdict.CIRCULAR`.
- **Atomic slots**: Stream slots—including tuple and PyTree payloads—are
  demanded and filled atomically, transitioning directly from `Bottom` to a
  fully defined value or `Absent`.
- **Automatic eager fallback**: Graphs containing side-effect nodes
  (`Stream.__setitem__`), sessions with `retain_all=True`, and direct
  `RuntimeEngine` callers that omit `demand_streams` fall back to causal
  tick-by-tick opening to preserve mutation ordering and full internal-stream
  inspection.

### Incremental Horizons (`advance`) & Suspension Without an Event Loop

- **`advance(target_horizon)`**: Advances monotonically from `self.horizon` to
  `target_horizon` (`ValueError` if backwards, `RuntimeError` if closed):
  1. Wakes any computations waiting on a horizon target below `target_horizon`,
     and (in demand-driven mode) demands any deferred slots in
     `[prev_horizon, target_horizon)`.
  2. Drains ready work, then opens/demands ticks
     `range(prev_horizon, target_horizon)` one tick at a time in causal order,
     draining the FIFO ready queue to quiescence.
  3. Leaves all persistent drivers, generators, suspended computations, and
     channels alive for subsequent `advance()` calls.
- **Allowed awaits**: A step function may await only `pull`
  ([`common.pull`](common.md#runtime-execution--decorators) or `pull_all`),
  `nth_active_tick`, and `wait_horizon`. Any other suspension (such as `await
  asyncio.sleep(0)`) fails the run with `RuntimeError` in both `Domain.KAHN`
  and `Domain.SCOTT`.

### Start Flag of Stateful Nodes (`next_start_flag`)

- **Rule**: `next_start_flag(pending, reset_values)` derives `(step_start,
  next_pending)` for one tick of a stateful node (see
  [`sync_primitives`](sync_primitives.md#inactive-tick--reset-protocol)). If
  any reset value is `Absent`, it returns `(Absent, pending)` so a pending start
  (tick-0 start or a true reset on an inactive tick) carries forward to the next
  active tick; otherwise any truthy reset sets `pending`, and it returns
  `(pending, False)`.
- **In tick order**: The persistent driver creates the async generator once and
  primes it with `anext`. At each open/demanded tick, it reads the node's reset
  ports, computes the flag via `next_start_flag`, and sends it with `asend`:
  `True` to restart, `False` to continue, `Absent` on an inactive tick. The
  generator stays alive across `advance()` pauses and is closed (`aclose()`)
  when `close()` runs.
- **Per tick** (an async generator marked `any_order`): The computation at tick
  `k` reads reset ports at `k`, creates a generator for `k` only, primes it,
  sends `True` (active) or `Absent` (inactive), and closes it when it finishes.
- **Unexpected generator stop**: If any stateful driver's `asend` raises
  `StopAsyncIteration`, the run fails with `RuntimeError('Stateful node <name>
  generator stopped unexpectedly.')`. Lookahead operators like `post` suspend
  cleanly on `wait_horizon` / `nth_active_tick` instead of stopping, so they
  resume cleanly when the horizon grows.

### Active Ticks (`nth_active_tick`)

At tick `k`, an async generator marked `any_order` may call
`await common.nth_active_tick(o_port, n)` to obtain the `n`-th tick after `k`
at which its node is active:

- Under `Timing.SYNC`: on the base clock this is `k + n` (read from no slot);
  on a subclock, the engine reads the node's
  [`ClockCondition`](#clockcondition)s outermost first until `n` active ticks
  pass. Whenever the scan reaches `self.horizon`, the computation suspends on
  a horizon wait (resumable on a later `advance()`, or classified as
  `Verdict.HORIZON` if execution stops there).
- Under `Timing.ASYNC`: streams hold present tokens only, so the answer is
  `k + n`, suspending on a horizon wait while `k + n >= self.horizon`.

### Asynchronous Scott Runs (`Timing.ASYNC` + `Domain.SCOTT`)

Running `Domain.SCOTT` under `Timing.ASYNC` completes the `(Timing, Domain)`
matrix and supports un-clocked (`clock_calculus=False`) runs when
`requires_clock_analysis` is `False`, with three semantic distinctions from
`(Timing.SYNC, Domain.SCOTT)`:

- **Control/data split vs. prefix-strict selectors**: Built-in `when`,
  `whennot`, and `merge` split in-order selector scanning from out-of-order
  data copying, supporting backward `post` cycles on data streams when selector
  streams resolve in index order.
- **No general `Absent`-elision equivalence with
  `(Timing.SYNC, Domain.SCOTT)`**:
  Eliding `Absent` makes every selector stream prefix-strict (rank-indexed).
  Forward-selector programs (such as Figs. 13–18, 24, 29 `sample_backfill`,
  and 30 `merge_backfill` of arXiv:2311.16977) match `(SYNC, SCOTT)` present
  values, whereas mutually recursive control/data cycles such as Fig. 31
  (`rec_merge_backfill`) deadlock under `(ASYNC, SCOTT)`. General `SYNC`/`ASYNC`
  `Absent`-elision equivalence holds under **`Domain.KAHN`**.
- **Traces & active token bounds**: Under `Timing.ASYNC`, `trace(stream)`
  returns entries up to the last filled slot (`[]` when empty), preserving any
  interior `Bottom` while eliding trailing unfilled slots. `unfinished()`
  computes active token bounds `N_s <= horizon` from finished rate-changing
  nodes so benign subclock shortening does not falsely set `truncated`, while
  lookahead past `N_s` reports `Verdict.HORIZON` and circular waits or
  constant-false consumer starvation report `Verdict.CIRCULAR`.

### Closing & Error Handling (`close`)

- **`close()`**: Idempotently unwinds every live computation (ready, parked,
  and suspended), running every operator `finally:` block innermost first. A
  step function that awaits while closing fails with `RuntimeError('An operator
  awaited while its run was being closed.')`. Post-close inspection methods
  (`suspended()`, `unfinished()`, `describe()`, `trace()`) remain readable on
  the engine instance.
- **Errors**: The first error raised during `advance()` stops execution, closes
  all live computations, and raises
  `ExceptionGroup(f'unhandled errors in a {domain} run', [exc, *close_errors])`.
  Errors raised during standalone `close()` also raise `ExceptionGroup`.

### Verdicts on Unfinished Values (`unfinished`)

After any `advance()`, `unfinished(stream)` classifies every
unfilled slot of `stream` below `self.horizon` (or below its active token bound
under `Timing.ASYNC`) by following wait chains across suspended computations:

- **`Verdict.HORIZON`**: Waits end at a slot produced by a node at or beyond
  `self.horizon` (or past a finished rate-changing producer under
  `Timing.ASYNC`). Advancing the horizon via `resume()` may fill the slot.
- **`Verdict.CIRCULAR`**: Waits form a cycle back to an already-visited
  computation, end on a stream with no producer or a slot its producer skipped,
  or wait on a never-emitting user constant-false `when`/`whennot` under
  `Timing.ASYNC`. No longer horizon will fill the slot.

[`Scheduler`](scheduler.md) reads these verdicts on the requested outputs after
every step in both `Domain.KAHN` and `Domain.SCOTT`.

### Differences Between `Domain.KAHN` and `Domain.SCOTT`

- **Values**: Under `Timing.SYNC`, every non-`Bottom` value computed by
  `Domain.KAHN` is also computed, and equal, by `Domain.SCOTT` (when pure,
  awaiting only Psyre suspension primitives, and error-free on extra slots).
  `Domain.SCOTT` may compute additional slots (such as backward `post` cycles
  and ticks past a deadlocked tick).
- **Padding & verdicts**: Under `Timing.SYNC`, both domains pad every unfilled
  slot `< horizon` with `Bottom` and set `deadlocked` / `truncated` via the
  same wait-graph verdicts.
- **Eviction vs. pull-on-demand**: `Domain.KAHN` streams slots sequentially
  with Tier-2 sliding-window eviction on dense channels; `Domain.SCOTT` keeps
  sparse slot tables and (under `Timing.SYNC`) avoids evaluating unselected
  pure arms via pull-on-demand per-slot scheduling.
- **In-place mutation**: `stream[key] = value` is undefined across suspended
  ticks under `Domain.SCOTT`: a computation resuming later observes mutations
  made in between.

## Public API Reference

`psyre.scott` is an internal Stage-2 runtime module used by `Scheduler`.

### `SlotKey`, `next_start_flag` & `step_func_for`

```python
SlotKey = tuple[int, int]  # (stream id, tick)

def next_start_flag(
    pending: bool, reset_values: Iterable[Any]
) -> tuple[bool | object, bool]

def step_func_for(node: Node) -> Callable[..., Any]
```

`next_start_flag` computes `(step_start, next_pending)` from reset values for
stateful nodes; `step_func_for(node)` returns `_scott_post_step` for built-in
`post` nodes and `node.step_func` otherwise.

### `Computation`

```python
class Computation:
    node: Node
    tick: int
    coro: Coroutine[Any, Any, None]
    waiting: SlotKey | None
```

Represents one per-tick evaluation or one persistent driver (`tick` tracks the
tick currently being computed; `waiting` records its current `SlotKey` wait, if
any).

### `ClockCondition`

```python
class ClockCondition(NamedTuple):
    stream: Stream
    selects: Callable[[Any], bool]
```

Condition of one step of a node's clock (see
[Active Ticks](#active-ticks-nth_active_tick)).

### `Verdict` & `Unfinished`

```python
@dataclasses.dataclass(frozen=True, eq=False)
class Unfinished:
    verdict: Verdict  # Verdict.HORIZON or Verdict.CIRCULAR
    cycle: tuple[Computation, ...] = ()
    end: SlotKey | None = None
```

Explains why an unfilled slot below `horizon` was not filled. Slots whose wait
chains converge share one `Unfinished` instance.

### `RuntimeEngine`

```python
class RuntimeEngine:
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
    ) -> None
```

- **Properties**: `horizon -> int`, `is_closed -> bool`.
- **Execution**: `advance(target_horizon: int) -> None`, `close() -> None`.
- **Suspension & channels**:
  - `async def pull(port: StreamPort) -> Any`
  - `async def wait_horizon(target: int) -> None`
  - `async def nth_active_tick(stream: Stream, tick: int, n: int) -> int`
  - `channel_of(stream: Stream, *, create: bool = True) -> SlotChannel | None`
- **Inspection & verdicts**:
  - `trace(stream: Stream) -> list[Any]`
  - `suspended() -> list[Computation]`
  - `unfinished(stream: Stream) -> dict[int, Unfinished]`
  - `describe(why: Unfinished) -> str`

## See Also

- [`psyre.scheduler`](scheduler.md) — Resumable `Scheduler` session API, lowering, clock conditions, and flags
- [`psyre.common`](common.md#execution-settings-timing--domain) — `Timing` and `Domain`, `pull`, `nth_active_tick`, `wait_horizon`, and `any_order`
- [`psyre.stream`](stream.md#streamport) — Per-session `SlotChannel` and unified `StreamPort`
