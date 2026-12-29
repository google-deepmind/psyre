# `psyre.builder`

Stage-1 graph elaboration (`GraphBuilder`, `build_graph`), deferred thunk
resolution with scope preservation, and Stage-2 pre-execution reset/subclock
lowering (`lower_resets`, `requires_clock_analysis`).

## Overview & Role

`psyre.builder` owns the boundary between user Python code (Stage 1) and the
pure [`Graph`](graph.md) IR consumed by static analyses and [`Scheduler`](scheduler.md)
(Stage 2). Importing `psyre.builder` also loads `psyre.sync_primitives` and
`psyre.async_primitives` so every entry of the primitive registry is populated
before any build starts.

Its two primary responsibilities are:

1. **Stage-1 elaboration (`GraphBuilder`, `build_graph`)**: Runs a user function
   under an active `active_builder` `ContextVar`, records unresolved nodes along
   with their lexical `arm_stack`, `prefix_stack`, and `reset_stack`, forces
   deferred `lambda:` / `Thunk` references inside their captured scopes,
   invokes [`psyre.arm_lowering.finalize_arms`](arm_lowering.md) for arm
   confinement checking and subclock lowering, finalizes the `Graph`, and
   optionally runs [`optimize_graph`](optimization.md).
2. **Reset & subclock lowering (`lower_resets`)**: Non-destructively compiles
   ancestor modular resets, subclocked polymorphic static ports, and (under
   `ASYNC`) subclocked `current()` inputs into standard Psyre primitives so
   Stage-2 [`Scheduler`](scheduler.md) execution remains completely clock-free.

## Design & Key Invariants

### Deferred Thunk Resolution & `CapturedEnv` Preservation

- `GraphBuilder.add_loop_node()` captures the active `arm_stack`, `prefix_stack`,
  and `reset_stack` unconditionally (even on stateless nodes!) so deferred
  thunks forced during `resolve_pending_nodes()` evaluate inside the exact
  enclosing `with reset(r):`, `with match(...):`, and `@psyre_node` scopes where
  the node was constructed.
- `resolve_pending_nodes()` loops dynamically until `idx >= len(graph.nodes)`
  because forcing a thunk may append new nodes, and memoizes resolved thunks
  (including bare `lambda:`s) in `_resolved_thunks` by object identity so shared
  thunks are not re-evaluated on fan-out (bare `lambda:`s adopt the first
  resolved consumer's scope; wrap cross-scope references in `Thunk` to bind
  their definition scope). For stateful resets, each
  reset `raw_r` at `r_idx` is resolved inside only the scopes strictly enclosing
  that reset (`env_at_reset(r_idx)`, covering `resets[:r_idx]`,
  `arms_at_reset(r_idx)`, and the enclosing prefixes and node scopes).
- On user non-boolean `merge`/`switch` nodes (`node.merge_arms is None`),
  `_dedup_mux_arms` deduplicates shared resolved arm streams after thunk forcing
  so `{0: lambda: w, 1: lambda: w}` shares a single `StreamPort` (skipped when
  `merge_arms is not None` so `match`/`automaton` preserve distinct per-arm
  cursors on polymorphic statics).
- **Re-entrancy guard**: `build_graph()` refuses to run inside either an active
  Stage-1 build (`active_builder` set) or an active Stage-2 `Scheduler` run
  (`RuntimeError`), and isolates user execution inside a clean empty
  `CapturedEnv().restore()`.

### Non-Destructive, Idempotent `lower_resets(graph, clocks)`

`lower_resets` validates that `graph` is finalized and matches `clocks.graph`
(`TypeError`/`ValueError`). If no lowering is required (or
`graph.is_resets_lowered_for(timing)` is already `True`, with
`timing = graph.timing or Timing.SYNC`), it marks the graph lowered and returns
`graph` unchanged. Otherwise, it shallow-clones via `graph.clone_unfinalized()`
(preserving dynamic `Stream` identities and the graph's `timing` and `domain`)
and applies four composable lowerings:

1. **Polymorphic static input lowering**:
   - Under both `SYNC` and `ASYNC`: lowers port `0` of subclocked `merge`,
     `when`, `whennot`, `post`, and `auto`, predicate ports `1` and `2` of
     subclocked `buffer`, and port `0` of any subclocked stateless node whose
     inputs are all polymorphic static.
   - Under `SYNC` additionally: lowers any non-1-periodic polymorphic static
     input on `input_clock != BASE_CLOCK`.
   - Each `(src.id, target_clk)` pair is memoized into a stateful
     `static_stream` node driven by a base-clock-pinned `activation_const`
     chain (`when` down `target_clk`).
2. **Polymorphic static reset lowering**: Lowers non-1-periodic polymorphic
   static resets on subclocks (`SYNC`) and all-polymorphic-static reset tuples
   on subclocked stateful nodes (`SYNC` and `ASYNC`).
3. **Ancestor reset latching (`r_clk != node_clk`)**:
   - 1-periodic polymorphic static constants (rejecting array objects with
     `TypeError`) align directly via `activation_const(target_clk, bool(val))`.
   - General ancestor resets walk each intervening `ClockStep` from `r_clk` to
     `node_clk` (memoized per `(latch, curr.id, next_clk)`). When `sel` is
     1-periodic, or when `sel` is an `fby` directly reset by `curr` whose
     constant initial tag matches `step`'s selector (initial-state bypass:
     every tick where `curr` fires immediately activates `step`, so the pending
     bit is identically `False`), `curr` is downsampled directly via
     `emit_when` without a latch register. Otherwise, a single compact stateful
     `reset_latch(curr, sel, selector=...)` node (`held = True if curr else
     pending`, `next_pending = False if selector(sel) else held`, tagged
     `_psyre_standard_reader=True` for sliding-window eviction) holds an
     ancestor reset firing on an inactive tick until the subclock's very next
     active tick before downsampling with `emit_when`.
4. **ASYNC subclocked `current()` and `buffer()` lifting**: Under
   `Timing.ASYNC` only:
   - When a `current(b, i, default)` node's dynamic `i` lies on a strict
     subclock `i_clk != node_clk`, walks intervening `ClockStep`s bottom-up
     nesting complementary `merge` nodes (`lifted_i`, `present`) and gates `b`
     by `present` so the shared `current` kernel executes on a single dense
     clock matching `SYNC` up to `Absent`/`Bottom` elision.
   - When a `buffer(i_stream, i_p_stream, o_p_stream)` node's dynamic write
     predicate `i_p_stream` or read predicate `o_p_stream` lies on a strict
     subclock of `node_clk`, walks intervening `ClockStep`s bottom-up nesting
     `merge(..., False)` so `async_primitives.buffer` pulls both predicates in
     lockstep on `node_clk` while preserving exact subclocked token counts and
     clock-checking idempotency.

Finally, any `ArmScope.cond` referencing a lowered polymorphic static stream is
patched to the synthesized `static_stream` output, newly added nodes are
resolved, and the cloned `Graph` is finalized and marked lowered.

### Conservative ASYNC Lowering Gate (`requires_clock_analysis`)

When running under `Timing.ASYNC` with `clock_calculus=False` (or
`clocks=None`), `Scheduler` calls `requires_clock_analysis(graph)` to detect
whether `auto()` nodes, subclocked `current()` inputs, subclocked `buffer()`
predicates, subclocked static ports, all-static subclocked nodes, or subclocked
stateful resets require `check_clocks` + `lower_resets()` (and `lower_buffers()`
for `auto()`). If so, execution raises `ClockError` rather than silently
producing wrong token counts.

## Public API Reference

`GraphBuilder`, `lazy`, `build_graph`, and `lower_resets` are re-exported from
top-level `psyre`.

### `GraphBuilder`

```python
class GraphBuilder:
    scoped_lasts: list[tuple[Stream, tuple[ArmScope, ...]]]

    def __init__(
        self,
        timing: Timing | None = None,
        *,
        domain: Domain = Domain.KAHN,
        graph: Graph | None = None,
    ) -> None
```

- Construction: Builds a new `Graph(timing=timing, domain=domain)`, or extends
  `graph`, whose own `timing` and `domain` then apply (the two arguments are
  ignored). Raises `TypeError` unless `timing` is a `Timing` or `None` and
  `domain` a `Domain`.
- Classmethods: `current() -> GraphBuilder | None`, `is_building() -> bool`.
- Properties (read-only): `graph -> Graph`, `timing -> Timing | None`, and
  `domain -> Domain` (both read from `graph`).
- Methods:
  - `next_fsm_id() -> int`: Allocates sequential IDs for anonymous `automaton()`
    prefixes (`fsm_0`, `fsm_1`, …).
  - `add_stream(stream: Stream) -> Stream`
  - `add_lazy_stream(thunk: Thunk, *, name: str = '') -> Stream`:
    Registers a detached placeholder `Stream` forced and aliased directly to its
    resolved target during `finalize()` (raising `RecursionError` on pure lazy
    cycles).
  - `resolve_stream(stream_or_thunk: Any) -> Stream` (staticmethod delegating to
    `psyre.stream.resolve_stream`)
  - `add_loop_node(step_func, *args, _prepare=None, **kwargs) -> Stream`:
    Validates active builder, runs `_prepare`, attaches qualified prefix name,
    records pending inputs/resets, and returns the output `Stream`.
  - `add_static_stream_node(output: Stream, source: Stream, *, name: str = '') -> Stream`:
    Registers a resettable `static_stream` node backed by detached static
    `source`.
  - `is_bool_stream(stream: Stream) -> bool`: Pre-resolution boolean stream
    check inspecting pending unresolved node inputs.
  - `arm_is_stateless(arm_scope, *, extra_values=())`:
    Returns `True` when `arm_scope` contains no stateful nodes, deferred thunks,
    or raw non-1-periodic literals (`list`, `StaticWord`, `StaticSequence`).
  - `bind_output(output: Any) -> None`
  - `resolve_pending_nodes(start_idx: int, resolve_fn: Callable[[Any], Stream]) -> int`
  - `finalize(resolve_fn: Callable[[Any], Stream] = resolve_stream) -> Graph`

### `lazy`

```python
def lazy(fn: Callable[[], Any] | Thunk, *, name: str = '') -> Any
```

Inside an active `GraphBuilder`, allocates a deferred placeholder `Stream` (via
`GraphBuilder.add_lazy_stream`) usable directly in operators (`~x`, `x + 1`),
combinators, or graph outputs, and aliased to its target stream during
`finalize()` with zero added nodes. Outside an active build, returns a memoized
`Thunk` (or `fn` unchanged when already a `Thunk`).

### `build_graph`

```python
def build_graph(
    main_func: Callable[..., Any],
    *args: Any,
    timing: Timing = Timing.SYNC,
    domain: Domain = Domain.KAHN,
    optimize: bool = True,
    extra_roots: Iterable[Any] | None = None,
    cross_scope_cse: bool = True,
    **kwargs: Any,
) -> Graph
```

Executes Stage 1 to construct, finalize, and optionally optimize a `Graph` from
`main_func(*args, **kwargs)`. Defaults to `Timing.SYNC`, `Domain.KAHN`,
`optimize=True`, and `cross_scope_cse=True` (`timing=None` leaves the graph's
timing unspecified; set `cross_scope_cse=False` to disable cross-scope CSE
hoisting while keeping algebraic folding, intra-scope CSE, and DCE active).
`timing` and `domain` are type-checked (`TypeError`) and never forwarded to
`main_func`, so a program parameter named `timing` or `domain` cannot be passed
through `**kwargs`. Both `Domain.KAHN` and `Domain.SCOTT` are supported under
either timing.

### `lower_resets`

```python
def lower_resets(graph: Graph, clocks: ClockAnalysis) -> Graph
```

Non-destructively compiles ancestor resets, subclocked polymorphic statics, and
(under `ASYNC`) subclocked `current()` inputs into primitive nodes. Idempotent.

### `requires_clock_analysis`

```python
def requires_clock_analysis(graph: Graph) -> bool
```

Conservative check indicating whether a `Timing.ASYNC` graph requires static
clock analysis and `lower_resets()` before Stage-2 execution.

## See Also

- [`psyre.graph`](graph.md) — Pure `Graph` and `Node` IR
- [`psyre.arm_lowering`](arm_lowering.md) — Stage-1 arm confinement & lowering invoked by `finalize()`
- [`psyre.match`](match.md) — Pattern matching (`match`/`case`/`default`) and `BlockHandle`
- [`psyre.scheduler`](scheduler.md) — Stage-2 execution calling `lower_resets`
