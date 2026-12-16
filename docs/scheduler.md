# `psyre.scheduler`

Stage-2 demand-driven, resumable coroutine scheduler executing finalized Psyre
graphs across all four `(Timing, Domain)` modes (`Timing.SYNC` / `Timing.ASYNC`
× `Domain.KAHN` / `Domain.SCOTT`) on the unified event-loop-free
[`RuntimeEngine`](scott.md#runtimeengine).

## Overview & Role

`psyre.scheduler` owns Stage 2 of Psyre's two-stage architecture. Given a
finalized [`Graph`](graph.md) (either passed to `Scheduler(...)` /
`Scheduler.run_graph` or built end-to-end by `Scheduler.open` /
`Scheduler.run`), `Scheduler` verifies and lowers the graph once per session,
drives operator coroutines incrementally on
[`psyre.scott.RuntimeEngine`](scott.md#runtimeengine) without an `asyncio`
event loop, reclaims consumed intermediate stream slots online under
`Domain.KAHN` (unless `retain_all=True`), evaluates atomic stream slots on
demand under `(Timing.SYNC, Domain.SCOTT)`, classifies unfilled slots into
`deadlocked` and `truncated`, extracts traces, and unwinds live operator
generators deterministically on `close()`.

## Design & Key Invariants

### Mandatory `SYNC` Clock Analysis vs. Optional `ASYNC`

- **`Timing.SYNC` (default)**: Static clock analysis (`check_clocks`) and
  [`lower_resets`](builder.md#lower_resets) are **mandatory**. Passing
  `clock_calculus=False` to `Scheduler.run(..., timing=Timing.SYNC)` or
  `Scheduler.open(..., timing=Timing.SYNC)` raises `ValueError`, and opening a
  session from a built `Graph` with `clocks=None` automatically invokes
  `check_clocks(graph)` and `lower_resets(graph, clocks)`.
- **`Timing.ASYNC`**: `clock_calculus=False` (or `clocks=None`) is permitted
  when [`requires_clock_analysis(graph)`](builder.md#conservative-async-lowering-gate-requires_clock_analysis)
  is `False`; otherwise opening the session raises `ClockError` requesting
  clock analysis so subclocked resets, static ports, or `current()` inputs are
  lowered soundly.
- **Cross-domain execution**: Stage-1 `Graph`s are decoupled from execution
  domain. `Scheduler.run_graph(graph, domain=...)` and
  `Scheduler(graph=graph, domain=...)` default to `graph.domain` and allow
  overriding to either `Domain.KAHN` or `Domain.SCOTT`.

### Resumable Incremental Sessions (`open`, `resume`, `traces`, `close`)

A `Scheduler` session lowers its graph once (at `_ensure_open()`) and keeps all
per-session [`SlotChannel`](stream.md#slotchannel)s,
[`StreamPort`](stream.md#streamport) cursors, persistent drivers, and stateful
operator generators alive across pauses until closed:

- **One-shot execution (`close=True`, default)**: `Scheduler.run(...)` and
  `Scheduler.run_graph(...)` advance to `horizon`, extract traces, and close
  the session in `finally:`, unwinding all operator `finally:` blocks
  deterministically (preserving existing one-shot semantics).
- **Explicit context-managed sessions**: `with Scheduler(graph=g) as s:` and
  `with Scheduler.open(prog, *args, **kwargs) as s:` open a session at
  `s.horizon == 0` (`s.is_open is True`), let callers step incrementally via
  `s.resume(horizon=...)` or `s.resume(steps=...)` (default `steps=1` when both
  are omitted), inspect read-only snapshots via
  `s.traces(since=0, streams=None)`, and unwind cleanly on context exit or
  explicit `s.close()`.
- **Ambient resumable sessions (`close=False`)**: Passing `close=False` to
  `Scheduler.run(...)` or `Scheduler.run_graph(...)` leaves the session open on
  `Scheduler.current()`, allowing class-level `Scheduler.resume(...)`,
  `Scheduler.traces(...)`, and `Scheduler.close()`.
- **Monotonic `Bottom` refinement**: Under `Timing.SYNC`, every trace returned
  at `horizon` has length `horizon`, padding unfilled slots with
  [`Bottom`](common.md#sentinels-absent-bottom-none-unset-and-unready). As
  `resume()` advances the horizon, previously unfilled `Bottom` slots may
  monotonically refine to concrete values or `Absent`, while already-filled
  slots never change.
- **Lifecycle & error guarantees**: Moving `horizon` backwards, passing both
  `horizon` and `steps`, or passing negative `steps`/`since` raises
  `ValueError`. Calling `resume()`, `traces()`, or re-entering a closed session
  raises `RuntimeError`. `close()` is idempotent. If any operator raises an
  unhandled error during `resume()`, all live computations are unwound
  immediately, `is_open` becomes `False`, and `ExceptionGroup` is raised.

### Unified Event-Loop-Free Engine, Fusion & Eviction

- **Unified `RuntimeEngine`**: All four `(Timing, Domain)` modes execute on
  [`psyre.scott.RuntimeEngine`](scott.md#runtimeengine) by driving coroutines
  directly via `send(None)` without an `asyncio` event loop. Nodes are ordered
  in [`causal_node_order(exec_graph, domain=...)`](analysis.md#causal_node_order).
- **Stage-2 sibling-`merge` fusion (`_group_sibling_merges`)**: Under
  `Domain.KAHN`, when the graph is free of side-effect mutations
  (`is_side_effect_step_func`) and backed by clock analysis (`Timing.SYNC`, or
  `Timing.ASYNC` with `clocks` provided), causally independent primitive
  `merge` nodes sharing `(selector_id, arity, lookup, bool(arms))` and free of
  `post`-truncated arms are fused into a single persistent driver without
  modifying the Stage-1 `Graph` IR.
- **Tier-2 sliding-window eviction (`Domain.KAHN`) & `retain_all`**: Unless
  `retain_all=True`, every unrequested dynamic stream in `Domain.KAHN` whose
  readers are all standard monotonic readers gets
  `SlotChannel.configure_eviction(readers)` enabled across repeated `resume()`
  calls, bounding intermediate memory to `O(1)` slots. Pass `retain_all=True`
  to disable both `Domain.KAHN` Tier-2 eviction and `(Timing.SYNC,
  Domain.SCOTT)` pull-on-demand so arbitrary internal streams are evaluated and
  inspectable via `traces(streams=...)` while paused.
- **Unified `deadlocked` and `truncated` verdicts (`_report_unfinished`)**:
  After every step in **both** `Domain.KAHN` and `Domain.SCOTT`, `Scheduler`
  queries [`RuntimeEngine.unfinished`](scott.md#verdicts-on-unfinished-values-unfinished)
  on each requested output (`_requested_outputs`). `deadlocked` is set when any
  unfilled slot of the requested outputs has `Verdict.CIRCULAR` (circular wait,
  unproduced stream, or constant-false starvation), and `truncated` (read-only)
  is set when any has `Verdict.HORIZON` (waiting at or past the horizon, or
  past a finished rate-changing producer under `Timing.ASYNC`). Both may hold
  simultaneously when a graph has separate deadlocked and truncated outputs.
- **Debug log lines**: When the `psyre` logger is enabled for `DEBUG`,
  `_report_unfinished` logs one line per distinct `Verdict.CIRCULAR`
  description (`'Deadlock detected: <count> unfilled slot(s) of the requested
  outputs: <description>'`) and, if truncated, `'Truncated by the horizon:
  <count> unfilled slot(s) of the requested outputs wait for ticks at or beyond
  the horizon (<horizon>)'`.

### Scott-Domain Runs (`Domain.SCOTT`)

- **Pull-on-demand per-slot evaluation (`Timing.SYNC`)**: When
  `retain_all=False`, `Scheduler` passes `demand_streams=requested` to
  `RuntimeEngine`, so under `(Timing.SYNC, Domain.SCOTT)` only slots needed to
  compute the requested outputs are evaluated within `[0, horizon)` (see
  [Pull-On-Demand Per-Slot Evaluation](scott.md#pull-on-demand-per-slot-evaluation)).
  Graphs containing side-effect nodes (`Stream.__setitem__`) or sessions with
  `retain_all=True` automatically fall back to causal tick-by-tick opening to
  preserve mutation ordering and allow inspecting arbitrary internal streams.
- **Clock conditions (`_clock_conditions`, `Timing.SYNC` only)**: Only when the
  lowered `Timing.SYNC` graph contains a stateful node marked
  `@psyre_loop(any_order=True)` (such as built-in `post`), `_clock_conditions`
  runs `check_clocks` on the lowered graph and builds its
  [`ClockCondition`](scott.md#clockcondition) tuple outermost first (coalescing
  leading unreset `PeriodicStep`s into one static boolean stream). Under
  `Timing.ASYNC`, `post` indexes dense token streams directly without
  `ClockCondition`s.
- **Direct engine dispatch**: `common.pull(port)`, `common.pull_all(*ports)`,
  `common.nth_active_tick(port, n)`, and `common.wait_horizon(index)` dispatch
  directly to the active scheduler's `RuntimeEngine`. `nth_active_tick` raises
  `RuntimeError` outside `Domain.SCOTT`.

### Re-Entrancy & Phase Guards

- `Scheduler.run`, `Scheduler.run_graph`, `Scheduler.open`, and `resume()`
  reject re-entrant calls during an active Stage-1 `GraphBuilder` build or an
  active Stage-2 step (`RuntimeError`).
- `close()` and `traces()` also raise `RuntimeError` if invoked from inside a
  running Stage-2 step. Between `resume()` calls on a paused session
  (`is_open == True`, `is_active_run() == False`), `psyre.trace` helpers,
  `build_graph()`, and independent concurrent `Scheduler` sessions all work
  freely.
- `streams` rejects bare `str` (`TypeError`) and copies iterables once to a
  `tuple` so single-use iterators are not exhausted early.

## Public API Reference

`Scheduler` is re-exported from top-level `psyre`.

### `Scheduler`

```python
class Scheduler:
    deadlocked: bool  # read-only; delegates to active instance on class access
    truncated: bool   # read-only; delegates to active instance on class access
    graph: Graph      # read-only; delegates to active instance on class access
    timing: Timing    # read-only; delegates to active instance on class access
    domain: Domain    # read-only; delegates to active instance on class access
    horizon: int      # read-only live tick frontier; delegates on class access
    is_open: bool     # read-only open session state; delegates on class access

    def __init__(
        self,
        timing: Timing | Any = UNSET,
        graph: Graph | None = None,
        *,
        domain: Domain | Any = UNSET,
        streams: Iterable[str] | None = None,
        clocks: ClockAnalysis | None = None,
        retain_all: bool = False,
    ) -> None
```

- **Construction**: When `graph` is provided and `timing` or `domain` is
  omitted, defaults to `graph.timing or Timing.SYNC` and `graph.domain`.
  `self.horizon` always starts at `0` until `resume()` advances it. Raises
  `TypeError` if `timing` is not a `Timing`, `domain` is not a `Domain`, or
  `streams` is a bare `str`/`bytes`, and `ValueError` if an explicit `timing`
  conflicts with `graph.timing`. All class-delegating attributes above are
  read-only.
- **Context manager**: `__enter__()` opens the session at `horizon == 0`
  (`RuntimeError` if already closed) and returns `self`; `__exit__()` calls
  `close()`.
- **Class methods**:
  - `Scheduler.current() -> Scheduler`: Returns (or lazily initializes) the
    ambient `active_scheduler` `ContextVar` instance.
  - `Scheduler.open(main_func, *args, timing=Timing.SYNC, domain=Domain.KAHN,
    causality_analysis=True, clock_calculus=True, streams=None, optimize=True,
    retain_all=False, **kwargs) -> Scheduler`:
    Builds and checks the Stage-1 graph and returns an open `Scheduler` at
    `horizon == 0` ready for `resume()` / `traces()` / `close()`.
  - `Scheduler.run(main_func, *args, horizon=4, timing=Timing.SYNC,
    domain=Domain.KAHN, causality_analysis=True, clock_calculus=True,
    streams=None, optimize=True, close=True, retain_all=False, **kwargs)
    -> Any`:
    End-to-end Stage-1 + Stage-2 execution returning materialized traces. Pass
    `close=False` to keep the session open on `Scheduler.current()`. `timing`
    and `domain` are never forwarded to `main_func`.
  - `Scheduler.run_graph(graph=None, *, horizon=4, domain=None, streams=None,
    clocks=None, close=True, retain_all=False) -> Any`:
    Executes Stage 2 on a finalized `Graph` (defaulting to
    `cls.current().graph`) under `graph.timing or Timing.SYNC` and
    `graph.domain` (or explicit `domain=`).
- **Session methods** (usable on an instance or on `Scheduler`, delegating to
  `Scheduler.current()`):
  - `resume(horizon: int | None = None, *, steps: int | None = None) -> Any`:
    Advances incrementally to `horizon` (or by `steps`; default `steps=1`) and
    returns traces up to the new horizon.
  - `traces(*, since: int = 0, streams: Iterable[str] | None = None) -> Any`:
    Returns a read-only trace snapshot at the current horizon sliced from
    `since`, without advancing the engine.
  - `close() -> None`: Idempotently unwinds all live operator generators and
    closes the session.
- **Inspection & runtime helpers**:
  - `is_active_run() -> bool`: True while `engine.advance()` or `engine.close()`
    is executing on the stack.
  - `channel_of(stream: Stream) -> SlotChannel | None`: Returns the active
    per-session `SlotChannel` for `stream` (or `None` when closed).
  - `reset_runtime_state() -> None`: Closes any active engine and resets the
    session back to `horizon == 0` so it can be restarted.

## See Also

- [`psyre.builder`](builder.md) — `build_graph`, `lower_resets`, `requires_clock_analysis`
- [`psyre.scott`](scott.md) — Unified event-loop-free `RuntimeEngine`
- [`psyre.stream`](stream.md#stage-2-storage-slotchannel--sliding-window-eviction) — `SlotChannel`, `StreamPort`, and eviction mechanics
- [`psyre.trace`](trace.md) — Post-run and paused-session trace inspection helpers
