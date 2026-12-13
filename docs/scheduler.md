# `psyre.scheduler`

Stage-2 demand-driven `asyncio` coroutine scheduler executing finalized Psyre
graphs under both `Semantics.SYNC` and `Semantics.KAHN` with sliding-window
eviction, deadlock/EOF distinction, and post-run trace extraction.
`Domain.SCOTT` runs go to the [Scott-domain engine](scott.md).

## Overview & Role

`psyre.scheduler` owns Stage 2 of Psyre's two-stage architecture. Given a
finalized [`Graph`](graph.md) (either passed to `Scheduler.run_graph` or built
end-to-end by `Scheduler.run`), `Scheduler` verifies and lowers the graph,
spawns one `asyncio.Task` per node inside an `asyncio.TaskGroup`, coordinates
blocking pulls and deadlock/EOF termination up to `horizon` ticks, reclaims
consumed intermediate stream buffers online, extracts requested traces, and
cleans up dynamic runtime buffers in a `finally:` block.

Under `Domain.SCOTT` (implemented under `Timing.SYNC` only), the lowered graph
runs instead on a [`ScottEngine`](scott.md#scottengine), without `asyncio`
(see [Scott-Domain Runs](#scott-domain-runs-domainscott)); the subsections on
tasks, sibling-`merge` fusion, deadlocks, and eviction concern `Domain.KAHN`
runs.

## Design & Key Invariants

### Mandatory `SYNC` Clock Analysis vs. Optional `KAHN`

- **`Semantics.SYNC` (default)**: Static clock analysis (`check_clocks`) and
  [`lower_resets`](builder.md#lower_resets) are **mandatory**. Passing
  `clock_calculus=False` to `Scheduler.run(..., semantics=Semantics.SYNC)`
  raises `ValueError`, and calling `Scheduler.run_graph(graph, clocks=None)`
  automatically invokes `check_clocks(graph)` and `lower_resets(graph, clocks)`.
- **`Semantics.KAHN`**: `clock_calculus=False` (or `clocks=None`) is permitted
  when [`requires_clock_analysis(graph)`](builder.md#conservative-kahn-lowering-gate-requires_clock_analysis)
  is `False`; otherwise `run_graph` raises `ClockError` requesting clock
  analysis so subclocked resets, static ports, or `current()` inputs are lowered
  soundly.

### Causal Task Spawning, Sibling-`merge` Fusion & Fast Paths

- Node tasks are spawned in [`causal_node_order(exec_graph)`](analysis.md#causal_node_order)
  so producers run ahead of consumers, maximizing synchronous
  `StreamPort.try_pull_ready()` hits without suspending onto the `asyncio`
  event loop. On acyclic DAGs, because `try_pull_ready()` never yields, each
  upstream producer runs through all `horizon` ticks before its downstream
  consumers begin tick 0; feedback cycles suspend and resume tick-by-tick.
- **Stage-2 sibling-`merge` fusion (`_group_sibling_merges`,
  `_run_fused_merges`)**: When clock analysis is active (always under `SYNC`,
  and under `KAHN` unless `clock_calculus=False`, so unchecked KAHN deadlock
  graphs stay unaltered), causally independent primitive `merge` nodes sharing
  `(selector_id, arity, lookup, bool(arms))` and free of `post`-truncated arms
  are grouped into a single `asyncio.Task` without modifying the Stage-1
  `Graph` IR. Grouping runs greedily in `causal_node_order`, requiring that no
  earlier group member instantaneously reaches a candidate (necessary and
  sufficient for acyclic supernode contraction) and spawning each fused task at
  its last member `grp[-1]` so upstream producers run first. Each fused task
  performs one selector pull (and registers one selector eviction reader) plus
  one `lookup(tag)` per tick across all member outputs, preserving `Absent`
  skipping, `KeyError`, EOF cancellation, and sliding-window eviction while
  cutting task-switching overhead on multi-output `match()` and `automaton()`
  blocks.
- `_run_node` drives stateless coroutines and stateful async generators up to
  `self._horizon` iterations:
  - Stateful nodes pull all enclosing `rst_ports` synchronously when ready,
    latching `start = True` across any `Absent` tick and forwarding
    `step_start = Absent` on inactive ticks so internal state stays untouched
    (the rule is
    [`common.next_start_flag`](common.md#start-flag-of-stateful-nodes-next_start_flag),
    shared with the Scott-domain engine).
  - Async generators are always closed via `await agen.aclose()` in `finally:`.

### `O(1)` Deadlock Detection & Clean EOF Cancellation

- **Port-matched waiter eviction**: Whenever a task blocks in `Scheduler.pull`,
  it registers `self._blocked[task] = port`. When a producer writes to that
  stream, `Stream.push` calls `Scheduler.unblock_task(task, stream)` (checking
  `blocked_port.stream is stream`) before the next event-loop turn, avoiding
  quadratic deadlock scans.
- **EOF vs. true deadlock (`_check_deadlock`, `_handle_eof_cancel`)**:
  When every active task is blocked and no blocked port is ready (and no prior
  EOF cancellation is mid-unwind):
  - Tasks blocked on a **completed producer** are classified as clean horizon
    EOF (always under `SYNC`; under `KAHN`, when the producer exited via clean
    EOF in `_eof_streams` or the consumer is arm-scoped, resettable, a `post`
    node, or has already consumed `>= 1` token, separating benign
    finite-horizon truncation—including 0-token `post` when `n >= horizon`—from
    `index == 0` starvation like `when(False, counter()) + 1`). Those tasks
    receive a targeted EOF
    cancellation; `_handle_eof_cancel()` uses Python 3.12+ `task.uncancel() == 0`
    so concurrent sibling-exception cancellations from `asyncio.TaskGroup` are
    never swallowed.
  - If *no* task is waiting on a completed producer, `self._deadlocked = True`
    is set, a compact `DEBUG` summary is logged, and remaining tasks are
    cancelled.
- **Post-horizon `Bottom` padding**: After `TaskGroup` exits, under
  `Semantics.SYNC` when `not self._deadlocked`, `extract_traces` passes
  `pad_bottom=True` so producer-backed streams truncated early by `post`
  lookahead are padded with trailing [`Bottom`](common.md#sentinels-absent-bottom-none-unset-and-unready)
  entries up to `horizon` without mutating `Stream.seq`.

### Tier-2 Sliding-Window Slot Eviction

Before launching tasks, `Scheduler._execute` identifies all probed streams
(`retained_ids`: either `streams` or `graph.output_streams()`, plus any input of
a non-standard custom `@psyre_loop` node). Every other intermediate dynamic
stream receives `out_s.configure_eviction(readers)`:

- Every active consumer registers its monotonic `StreamPort` (including `post`,
  which primes once without rewinding on reset).
- Completed tasks unregister their reader entries in `finally:` via
  `stream.remove_reader(entry)`, allowing upstream buffers to reclaim slots as
  soon as downstream consumers finish.

### Scott-Domain Runs (`Domain.SCOTT`)

- **Engine selection**: `_execute` checks clocks and lowers resets as for any
  `Timing.SYNC` run and orders the lowered nodes with `causal_node_order`. When
  `self._domain is Domain.SCOTT`, `_execute_scott` then runs them on a
  [`ScottEngine`](scott.md#scottengine), passing `_is_standard_reader` as its
  `is_standard_reader` and the clock conditions below as its
  `clock_conditions`, and extracts traces, instead of spawning tasks: no
  event loop, no sibling-`merge` fusion, no `Stream` buffer, no eviction, and
  no deadlock detection (`deadlocked` and `truncated` come from the verdicts
  below).
- **Clock conditions (`_clock_conditions`)**: The stateful nodes whose step
  function is marked `@psyre_loop(any_order=True)` (such as `post` under
  `Domain.SCOTT`) [run per tick](scott.md#two-ways-to-run-a-node-_runs_per_tick)
  and may ask for their later active ticks. Only when the lowered graph has such
  a node, `_clock_conditions` runs one more `check_clocks` on it and gives, by
  the id of each such node's output stream, the condition of every step of its
  clock, outermost first, as a tuple of
  [`ClockCondition`](scott.md#clockcondition) (`ClockStep.selector` and
  `ClockStep.to_when_selector()`): an empty tuple on the base clock
  ([Active Ticks](scott.md#active-ticks-nth_active_tick)).
- **`pull`**: `Scheduler.pull(port)` first tries `port.try_pull_ready()`;
  during a Scott run, an unfilled slot is forwarded to
  `ScottEngine.pull`, which suspends the computation until the slot is filled.
- **`nth_active_tick`**: `Scheduler.nth_active_tick(port, n)`, reached from
  [`common.nth_active_tick`](common.md#later-active-ticks-nth_active_tick),
  forwards to `ScottEngine.nth_active_tick(port.stream, port.index, n)`, and
  raises `RuntimeError('nth_active_tick() requires a Domain.SCOTT run.')` when
  no Scott engine runs (in a `Domain.KAHN` run, inside the `TaskGroup`'s
  `ExceptionGroup`).
- **Traces**: While the engine exists, `extract_traces` reads
  `ScottEngine.trace`: exactly `horizon` entries per stream, `Bottom` wherever
  a slot was left unfilled, and `pad_bottom` plays no role. Streams requested
  through `streams` are read the same way.
- **Verdicts on unfinished values (`_report_unfinished`)**: Once the engine
  has run, and before traces are extracted, `_execute_scott` reads
  [`ScottEngine.unfinished`](scott.md#verdicts-on-unfinished-values-unfinished)
  on each requested output (`_requested_outputs`: the streams named by
  `streams`, or else the leaves of `graph.output`, resolved, each once). It
  sets `deadlocked` when one of their unfilled slots has the verdict
  `Verdict.CIRCULAR`, and `truncated` when one has `Verdict.HORIZON`; both
  may hold. Both are reset when the run starts, and stay `False` if it
  raises. Only the slots of the requested outputs count.
- **Debug log lines**: Only when the `psyre` logger is enabled for `DEBUG`: one
  line per distinct description of a `Verdict.CIRCULAR` slot, `'Deadlock
  detected: <count> unfilled slot(s) of the requested outputs:
  <description>'`, then, if a slot is cut by the horizon, `'Truncated by the
  horizon: <count> unfilled slot(s) of the requested outputs wait for ticks at
  or beyond the horizon (<horizon>)'`.
- **Phase guard**: `is_executing_tasks()` is also `True` while the engine
  exists (during its run and the final `extract_traces()`), so
  `extract_traces(pad_bottom=True)` raises `RuntimeError` then, as during a
  task loop.

### Re-Entrancy & Phase Guards

- Both `Scheduler.run` and `Scheduler.run_graph` reject re-entrant calls during
  an active Stage-1 `GraphBuilder` build or an active Stage-2 run
  (`RuntimeError`).
- `is_active_run()` remains `True` across the entire `_execute()` lifecycle
  (lowering, task loop, and `extract_traces()`), whereas `is_executing_tasks()`
  is `True` only while node tasks are live—allowing `extract_traces(pad_bottom=True)`
  right after `TaskGroup` exits while rejecting calls from inside running node
  tasks.
- `streams` rejects bare `str` (`TypeError`) and materializes iterables once to
  a `tuple` so single-use iterators are not exhausted before `run_graph`.

## Public API Reference

`Scheduler` is re-exported from top-level `psyre`.

### `Scheduler`

```python
class Scheduler:
    deadlocked: bool      # descriptor delegating to active instance on class access
    truncated: bool       # read-only, delegating like deadlocked
    graph: Graph          # descriptor delegating to active instance on class access
    timing: Timing        # descriptor delegating to active instance on class access
    domain: Domain        # descriptor delegating to active instance on class access
    semantics: Semantics  # descriptor delegating to active instance on class access

    def __init__(
        self,
        timing: Timing = Timing.SYNC,
        horizon: int = 4,
        graph: Graph | None = None,
        *,
        domain: Domain = Domain.KAHN,
    ) -> None
```

- **Construction**: Raises `TypeError` unless `timing` is a `Timing` (`None` is
  rejected here) and `domain` a `Domain`, and `NotImplementedError` for
  [`Domain.SCOTT`](common.md#execution-settings-timing--domain) under
  `Timing.ASYNC`, and `ValueError` when `graph` was built for another domain
  than `domain` (`run_graph` passes the graph's domain). Also accepts the
  former `semantics=`, by keyword or as the first positional argument;
  `semantics` returns the former spelling of `timing`, and assigning it sets
  the timing and leaves the domain unchanged (`NotImplementedError` when that
  would pair `Timing.ASYNC` with `Domain.SCOTT`).
- **Flags of a run**: `deadlocked` is `True` after a `Domain.KAHN` run that
  ends in a [true deadlock](#o1-deadlock-detection--clean-eof-cancellation),
  or a `Domain.SCOTT` run that leaves a slot of the requested outputs
  unfilled with the verdict `Verdict.CIRCULAR`; `truncated` (read-only,
  always `False` under `Domain.KAHN`) after a `Domain.SCOTT` run that leaves
  one with the verdict `Verdict.HORIZON` (see
  [Scott-Domain Runs](#scott-domain-runs-domainscott)).
- **Class methods**:
  - `Scheduler.current() -> Scheduler`: Returns (or lazily initializes) the
    ambient `active_scheduler` `ContextVar` instance.
  - `Scheduler.run(main_func, *args, horizon=4, timing=Timing.SYNC, domain=Domain.KAHN, causality_analysis=True, clock_calculus=True, streams=None, optimize=True, **kwargs) -> Any`:
    End-to-end Stage-1 (`build_graph`, optional
    [`check_causality`](analysis.md#which-edges-break-cycles) in the graph's
    domain, `check_clocks`) + Stage-2 (`run_graph`) execution returning
    materialized traces matching `graph.output` or `dict[str, list[Any]]` when
    `streams` is specified. Also accepts the former `semantics=`. `timing` and
    `domain` are type-checked (`TypeError`) and never forwarded to
    `main_func`: a program parameter named `timing` or `domain` cannot be
    passed through `**kwargs`.
  - `Scheduler.run_graph(graph=None, *, horizon=4, streams=None, clocks=None) -> Any`:
    Executes Stage 2 on a finalized `Graph` (defaulting to `cls.current().graph`)
    using a fresh `Scheduler` instance with the graph's `timing` (`Timing.SYNC`
    when unspecified) and `domain`.
- **Instance methods**:
  - `is_active_run() -> bool`, `is_executing_tasks() -> bool` (the latter
    also `True` while a Scott-domain engine exists)
  - `unblock_task(task: asyncio.Task[Any], stream: Stream) -> None`
  - `reset_runtime_state() -> None`: Clears dynamic stream buffers on
    `self._graph`.
  - `extract_traces(named: dict[str, Stream] | None = None, *, pad_bottom: bool
    = False) -> Any`:
    Called internally by `_execute()` right after `TaskGroup` exits and
    *before* the `finally:` block calls `reset_runtime_state()` (which clears
    dynamic `Stream.seq` buffers after `run`/`run_graph` returns). Reads the
    engine's slots during a `Domain.SCOTT` run.
  - `async def pull(port: StreamPort) -> Any`: Deadlock-tracked pull used by
    [`common.pull`](common.md#runtime-execution--decorators); during a
    `Domain.SCOTT` run, forwards a slot not filled yet to
    [`ScottEngine.pull`](scott.md#scottengine).
  - `async def nth_active_tick(port: StreamPort, n: int) -> int`: Forwards
    [`common.nth_active_tick`](common.md#later-active-ticks-nth_active_tick)
    to the `ScottEngine` of the run (`RuntimeError` outside a `Domain.SCOTT`
    run).

## See Also

- [`psyre.builder`](builder.md) — `build_graph`, `lower_resets`, `requires_clock_analysis`
- [`psyre.scott`](scott.md) — Scott-domain engine running `Domain.SCOTT` graphs
- [`psyre.stream`](stream.md#stage-2-storage-waiters--sliding-window-eviction) — `StreamPort` and eviction mechanics
- [`psyre.trace`](trace.md) — Post-run `is_present`, `is_absent`, `is_bottom`, `present_values`
