# Psyre Documentation

Reference documentation for **Psyre**, a two-stage reactive dataflow DSL in
Python unifying synchronous Lustre / Lucid Synchrone semantics (`Timing.SYNC`)
and asynchronous Kahn Process Networks (`Timing.ASYNC`), together with optional
NumPy and JAX array-lifting packages.

## Two-Stage Architecture

Psyre cleanly separates **Stage-1 elaboration and static compilation** from
**Stage-2 runtime execution**:

```text
User Python function (Stream ops, primitives, match/automaton, @psyre_comb/@psyre_sequ/@psyre_node)
  │
  ▼  Stage 1: GraphBuilder / build_graph()  [builder.py, match.py, automaton.py]
Finalized Graph IR (Nodes + single-assignment Streams)  [graph.py]
  ├─► Static causality analysis (check_causality)        [analysis.py]
  ├─► Dependent & periodic clock calculus (check_clocks) [clock.py, clock_solver.py, periodic_clock.py, clock_expr.py]
  ├─► Optional Stage-1 unifier/buffer lowering           [clock_lowering.py]
  ├─► Whole-program optimization (optimize_graph)        [optimization.py]
  ├─► Optional JAX graph passes (rewrite_dtype, jit_graph) [jax/transforms.py, jax/jit.py]
  └─► Interactive SVG schematic visualization            [visualize.py, gui.py]
  │
  ▼  Pre-execution lowering: lower_resets(graph, clocks)  [builder.py]
  │
  ▼  Stage 2: Scheduler.run_graph() / open() + resume()  [scheduler.py, scott.py, sync_primitives.py, async_primitives.py]
Post-run / paused traces (list[Any] / PyTree) + trace helpers [trace.py]
```

## Core Design Principles

- **Zero-dependency pure-stdlib core**: Core `psyre` requires only Python >=
  3.12 with zero runtime dependencies. Optional array and visualization
  capabilities live behind extras (`psyre[numpy]`, `psyre[jax]`, `psyre[viz]`).
- **Strict first-order streams & immutability contract**: Streams carry
  first-order values—never callables or nested `Stream`s (enforced by
  [`psyre.payload.reject_callable`](payload.md#strict-first-order-payload-enforcement-reject_callable)).
  Values are stored by reference without deep-copying; treat stream payloads as
  immutable.
- **Distinct `Absent`, `Bottom`, and `None`**: `None` is an ordinary valid
  stream value, `Absent` marks inactive synchronous subclock ticks (`SYNC`
  only), and `Bottom` marks uninitialized internal slots, post-horizon EOF
  trace padding, and values a `Domain.SCOTT` run leaves uncomputed
  ([`psyre.common`](common.md#sentinels-absent-bottom-none-unset-and-unready)).
- **Uniform static clock polymorphism (`∀ ?a. ?a`)**: All unpinned
  producer-less static streams (both 1-periodic constants and multi-element
  periodic sequences backed by symbolic [`StaticWord`](static_stream.md)s)
  instantiate independently at each consumer's clock unless explicitly anchored
  with `Stream.on_base(seq)`.
- **Mandatory `SYNC` clock calculus & `Domain.KAHN` `SYNC`/`ASYNC` parity**:
  Static clock unification and `lower_resets()` are mandatory under
  `Timing.SYNC` (and automatically enforced under `Timing.ASYNC` whenever
  subclocked resets, static ports, or `current()` inputs require lowering),
  guaranteeing matching traces under `Absent`/`Bottom` elision
  (`present_values`) under `Domain.KAHN`. Under `Domain.SCOTT`, `Timing.ASYNC`
  remains strictly weaker than `Timing.SYNC` on mutually recursive control/data
  cycles (see [`psyre.scott`](scott.md#asynchronous-scott-runs-timingasync--domainscott)).
- **`Domain.KAHN`/`Domain.SCOTT` agreement**: Both `Timing.SYNC` and
  `Timing.ASYNC` programs run in the Scott domain (`domain=Domain.SCOTT`,
  [`psyre.scott`](scott.md)), which computes each value of a stream once, in
  any order. Over the same timing and horizon, every value a `Domain.KAHN` run
  computes is computed, and equal, by its `Domain.SCOTT` run, provided the
  program has no impure operator, every step function awaits only `pull`,
  `pull_all`, `nth_active_tick`, or `wait_horizon`, and no operator raises on
  a value that only the Scott run computes. Recurrences through `post` run in
  the Scott domain only, whose causality check accepts them
  ([`psyre.scott`](scott.md)).
- **Step-function identity over string matching**: Primitives and pure
  combinational operators are identified by step-function identity and metadata
  (`Node.is_primitive`, `common.same_step_func`) rather than `node.op` strings,
  keeping user functions safe from built-in-name collisions and eliminating
  closure caches.

## Rosetta Stone for Synchronous Languages

| Lustre / Heptagon / Lucid Synchrone | Psyre (`Timing.SYNC` & `Timing.ASYNC`) | Key Notes & Semantic Deltas |
|---|---|---|
| Constant `c : ∀ ?a. ?a` | `Stream(c)` or `Stream.constant(c)` | Unpinned static streams are clock-polymorphic (`∀ ?a. ?a`). Bare literals in `@psyre_comb`, `@psyre_sequ`, and `Stream` operators default to `static_literals=True` (use explicit `Stream([...])` for temporal waveforms). |
| Periodic waveform `u(v)*` | `Stream(prefix, period=p)` / `Stream.periodic(prefix, p)` | `Stream([v0, ..., vk])` stutters `vk` forever. Symbolic `O(1)` words: `StaticWord`, `repeat(v, k)`, `word_concat(*parts)`, `EMPTY_WORD`, `Stream.once(k)`. Outside `reset(...)`, unpinned static streams are `∀ ?a. ?a`. |
| Monomorphic input stream (`base`) | `Stream()` (unbound) or `Stream.on_base(seq)` | `Stream.on_base(seq)` anchors a static waveform to `base` so `match`/`automaton` arms sample global ticks instead of pausing the cursor. |
| Initialization `x -> y` | `morph(x, y, n=1)` | Emits `x` for `n` active ticks after start/reset (skipping `y`), then `y` (skipping `x`). **Instantaneous** on both inputs (does not break cycles). |
| Uninitialized delay `pre x` | `pre(x, n=1)` | **Cycle-breaking.** Emits Python `None` (not `nil`/`Bottom`) for the first `n` active ticks; no static init analysis (`pre(x) + 1` fails at Stage 2 tick 0). |
| Initialized delay `v0 fby x` (`v0 -> pre x`) | `fby(init, x, n=1)` | `init` is **instantaneous** (sampled once on start/reset, repeated `n` times for `n >= 2`); `x` is **delayed / cycle-breaking**. Subclocked use requires enclosing `reset`/`match`/`automaton`. |
| Synchronous pipeline shift register | `shift_reg(x, stages=1)` | **Cycle-breaking (`stages >= 1`).** Shifts raw `(value \| Absent)` slots by `stages` ticks, prepending `delay(stages)` (`f<stages>(t)*`) to `clk(x)` and flushing to `Absent` on reset. |
| *(No Lustre equiv.; bidirectional)* | `post(x, n=1)` | Lookahead `x[t + n]`; crosses reset boundaries; **instantaneous** under `Domain.KAHN` (negative delay `-n`, checked by `check_causality`); under `Domain.SCOTT`, its data input is **cycle-breaking** and the delay check is not applied; pads truncated `SYNC` tail with `Bottom`. |
| Pointwise `if c then t else f` | `ifthenelse(c, t, f)` | Same-clock, strictly scalar Python truthiness on `c` (use `np.where` / `srjax.jnp.where` / `srlax.select` for arrays). |
| Same-clock multi-way mux | `switch(sel, t, f)` or `switch(sel, {tag: arm}, default=...)` | Pulls **all** arms on the same clock. |
| Downsampling `x when c` / `x whenot c` | `when(c, x)` / `whennot(c, x)` | **Condition comes first** (inverted from Lustre `x when c`). |
| Tagged sampling `x when C(s)` | `when(s, x, values=C, negated=False)` | `bool` and `int` tags never collide (`True ≠ 1`, `False ≠ 0`). |
| Clock merge `merge c (true -> t) (false -> f)` | `merge(c, t, f)` / `merge(s, {C1: e1}, default=...)` | Pulls **only** the selected subclocked arm; raises Stage-2 `KeyError` on unhandled tag without `default=`. |
| Upsampling latch `current x` | `current(b, x, default=None)` | **Ternary, not unary.** `b` is a latch-enable gate with `clk(b).is_prefix_of(clk(x))`; holds `default` until first truthy `b`. |
| Bounded N-synchronous FIFO | `buffer(x, i_p, o_p, size=1, *, ordering='legacy')` | Concrete 3-arg bounded lossless FIFO supporting `'legacy'` (write-before-read), `'moore'` (read-before-write, cycle-breaking), and `'mealy'` (empty bypass). |
| Explicit clock-adapting bridge | `auto(x, *, to=..., delay=..., max_size=None, ordering='auto')` | Locally authorizes automatic `wire` / `shift_reg` / bounded `fifo` inference across mismatching periodic or shifted clocks during `check_clocks` (maps elementwise over PyTrees of streams; [`periodic_clock.md`](periodic_clock.md)). |
| Modular reset `reset e every r` | `with reset(r): ...` | Resets stateful nodes and freshly constructed non-1-periodic `Stream`s inside the block (`with reset(False):` preserves static polymorphism). Ancestor resets auto-latch across subclocks. |
| `match s with \| C1 -> ... \| _ -> ...` | `with match.match(s) as m:` + top-level `case`, `default` | Lowers to `when`/`merge`; supports pre-arm default outputs on `m`; checks exhaustiveness for single `Enum` or `bool`; `int`/`str` checked at runtime; no implicit `x = last x` hold. |
| `automaton \| S1 -> ... unless c then S2 \| ... until d continue S1` | `with automaton.automaton(...) as a:` + top-level `state`, `unless`, `until` | `reset=True` (default) = `then`; `reset=False` = `continue`. Strong `unless(...)` passes to `state(tag, ...)` header; weak `until(...)` runs inside `state(...)` body. Supports pre-arm defaults on `a` and read-only `a.state`. |
| Shared memory `last x` | `last(lambda: a.x, init=None, n=1, *, handle=None)` | Re-exported from `psyre`, `psyre.match`, and `psyre.automaton`. Pass `handle=outer` inside nested blocks to target an outer block's clock & reset scope. |
| `not`, `and`, `or` | `~x`, `x & y`, `x \| y`, `x ^ y` | `Stream.__bool__` raises `TypeError`; `~bool` returns `not x` (never `-2`). Parenthesize comparisons: `(a == 1) & (b == 2)`. |
| Built-in accumulators | `counter(start=0, max_val=None, tick=True, mod_val=UNSET)`<br>`prefix_sum(data, start=0)` / `scan(data, op=operator.add)` | `counter` is strict in `tick` (cannot break cycles); `prefix_sum` and `scan` are **inclusive** (`start + data[0]` at tick 0). |
| Recursive equations `x = 0 fby (x + 1)` | `x = fby(0, lambda: x + 1)` (or `with psyre_equations():`) | Core `lambda:` thunks must return a `Stream`; `psyre.equations` auto-wraps resolved literal forward refs. |
| `function` / `node` / hierarchy | `@psyre_comb` / `@psyre_sequ` / `@psyre_node` | `@psyre_comb` is always pure (eligible for CSE); use `@psyre_sequ` for stateful/impure ops; `@psyre_node` (or `@psyre_node('name')`) records a lexical [`NodeScope`](graph.md#nodescope) for signatures, subgraph dumps, traces, and visualization (it does not introduce state or a clock boundary). |
| Clocks `base`, `'a`, `ck on c`, `u(v)*` | `base` (`BASE_CLOCK`, `BASE_CLOCK_EXPR`), `(f)*`, `?a` (`ClockVar`), `clock(c)`, `clock(~c)`, `clock(s == C)`, `P('u(v)*')` (`PeriodicWord`), `>>`, `with_clock`, `clock_eq` | Checked via `check_clocks(graph)` (mandatory under `SYNC`) with dependent/periodic unification, `RIGHT_DRAIN`/`LEFT_DRAIN` stream unifiers, and automatic `auto()` buffer sizing ([`periodic_clock.md`](periodic_clock.md)). |
| Absence / `nil` / EOF / `None` | `Absent` (`'□'`), `Bottom` (`'⊥'`), `None` (present value) | `Absent == Absent` is `False`; use `is` or `is_present`/`is_absent`/`is_bottom`/`present_values`. |

## Top-Level `psyre` Package Exports

Importing `psyre` (`__version__` = `'0.1.0'`) re-exports the core language
facade:

- **Streams & static words**: `Stream`, `resolve_stream`, `StaticWord`,
  `StaticSequence`, `EMPTY_WORD`, `repeat`, `word_concat`, `Absent`, `Bottom`,
  `LazyThunk`, `is_thunk`, `force_thunk`, `__version__`
- **Primitives & math**: `fby`, `fby_pytree`, `pre`, `post`, `morph`,
  `shift_reg`, `when`, `whennot`, `merge`, `switch`, `ifthenelse`, `mux_pytree`,
  `is_`, `is_not`, `to_bool`, `to_float`, `to_int`, `pack_stream`,
  `unpack_stream`, `current`, `auto`, `buffer`, `counter`, `prefix_sum`, `scan`,
  `tree_reduce`, `reset`, `axpy`, `exp`, `sumprod`, `tanh`, `random_stream`,
  `top2_softmax`, `grad_top2_softmax`
- **Control submodules, helpers & decorators**: `match`, `automaton` (kept as
  submodules), `case`, `default`, `last`, `state`, `unless`, `until`,
  `psyre_comb`, `psyre_sequ`, `psyre_loop`, `psyre_node`, `is_pure_step_func`,
  `register_pytree_node`, `unregister_pytree_node`
- **Stage-1 IR, analysis & optimization**: `Graph`, `Node`, `NodeScope`,
  `GraphBuilder`, `build_graph`, `lower_resets`, `materialize_unifiers`,
  `lower_buffers`, `stream_unifier_controller`, `is_building`, `Timing`,
  `Domain`, `register_primitives`, `require_sync_semantics`, `CausalityError`,
  `check_causality`, `find_instantaneous_cycle`, `causal_node_order`,
  `topological_sort`, `BASE_CLOCK`, `BASE_CLOCK_EXPR`, `ALWAYS_TRUE`,
  `ALWAYS_FALSE`, `P`, `PeriodicWord`, `PeriodicStep`, `always`, `never`,
  `every`, `burst`, `delay`, `Clock`, `ClockStep`, `ClockSymStep`, `ClockExpr`,
  `ClockVar`, `ClockSym`, `ClockAnnotation`, `ClockConstraint`,
  `ClockEqConstraint`, `ExclusiveConstraint`, `PartitionConstraint`,
  `ClockContext`, `ClockAnalysis`, `ClockError`, `BufferPlan`, `StreamUnifier`,
  `PortClock`, `NodeSignature`, `SubgraphInfo`, `SubgraphStreamInfo`,
  `SubgraphNodeInfo`, `clk`, `clock` (submodule), `clock_on`, `with_clock`,
  `check_clock`, `clock_eq`, `assume_exclusive`, `check_exclusive`,
  `check_partition`, `format_clock_step_expr`, `format_clock_expr`,
  `check_clocks`, `optimize_graph`, `eliminate_dead_code`, `find_live_nodes`,
  `find_dead_nodes`
- **Stage-2 execution & trace inspection**: `Scheduler`, `is_present`,
  `is_absent`, `is_bottom`, `present_values`, `format_cell`,
  `format_chronogram`, `print_chronogram`, `slice_trace_at`, `logger`

*(Visualization [`psyre.visualize`](visualize.md) / [`psyre.gui`](gui.md),
experimental [`psyre.equations`](equations.md), and optional
[`psyre.numpy`](numpy.md) / [`psyre.jax`](jax.md) are imported explicitly from
their respective submodules.)*

## Module Documentation Index

### Core Language & Runtime

| Module | Document | Summary |
|---|---|---|
| `psyre.payload` | [payload.md](payload.md) | Zero-dep payload validation, array inspection, PyTrees, and `CombCallPlan` |
| `psyre.lifting` | [lifting.md](lifting.md) | Stdlib-only shared backend lifting, `LiftedNamespace`, arities, and `make_batch_ops` |
| `psyre.common` | [common.md](common.md) | Sentinels, `Timing`/`Domain`, selectors, Stage-1 stacks, decorators, `same_step_func`, primitive dispatchers |
| `psyre.common_primitives` | [common_primitives.md](common_primitives.md) | Timing-independent primitives (`ifthenelse`, `is_`/`is_not`, casts, `pack_stream`/`unpack_stream`, `RingBuffer`, `buffer_step`, shared stateful kernels, `fby_pytree`, `mux_pytree`, `tree_reduce`) |
| `psyre.static_stream` | [static_stream.md](static_stream.md) | Symbolic `StaticWord` grammar, `StaticSequence`, `same_const_value`, resettable `static_stream` kernel |
| `psyre.stream` | [stream.md](stream.md) | Pure Stage-1 `Stream` handles (`Stream.on_base`), operators, NEP-13/NEP-18 hooks, per-session `SlotChannel`, unified `StreamPort`, sliding-window eviction |
| `psyre.math` | [math.md](math.md) | Scalar/tuple `axpy`, `exp`, `sumprod`, `tanh`, impure `random_stream`, sparse `top2_softmax`, and `grad_top2_softmax` |
| `psyre.trace` | [trace.md](trace.md) | Post-run `is_present`, `is_absent`, `is_bottom`, `present_values`, `format_cell`, `format_chronogram`, `print_chronogram` |
| `psyre.sync_primitives` | [sync_primitives.md](sync_primitives.md) | Synchronous `Absent`-propagating rate-changing kernels (`when`, `whennot`, `merge`, `buffer`, `shift_reg`) and `Timing.SYNC` registration |
| `psyre.async_primitives` | [async_primitives.md](async_primitives.md) | Asynchronous KPN rate-changing kernels (`when`, `whennot`, `merge`, `buffer`, `shift_reg`) and `Timing.ASYNC` registration |
| `psyre.graph` | [graph.md](graph.md) | Pure Stage-1 `Graph`, `Node`, and `NodeScope` IR, alias compression, selector canonicalization, subgraph dumps, cloning |
| `psyre.analysis` | [analysis.md](analysis.md) | Static instantaneous causality checking and topological ordering |
| `psyre.clock` | [clock.md](clock.md) | Colaço-Pouzet & extended dependent/periodic clock unification, `Clock`, `ClockStep`, `ClockAnalysis`, `@psyre_node` signature & subgraph dumps |
| `psyre.periodic_clock`, `clock_expr`, `clock_solver`, `clock_lowering` | [periodic_clock.md](periodic_clock.md) | RLE periodic boolean words (`P`), `ClockExpr` combinators & constraints, 4-priority unification & stream unifiers, `auto()` buffer sizing, `materialize_unifiers`, `lower_buffers` |
| `psyre.optimization` | [optimization.md](optimization.md) | Fixed-point algebraic/boolean/mux folding, `merge`→`switch` demotion, guard factoring, reset pruning, pure CSE, and DCE |
| `psyre.arm_lowering` | [arm_lowering.md](arm_lowering.md) | Stage-1 arm confinement validation and multi-pass `ArmScope` lowering pass |
| `psyre.builder` | [builder.md](builder.md) | Stage-1 `GraphBuilder`, `build_graph`, `lower_resets`, `requires_clock_analysis` |
| `psyre.match` | [match.md](match.md) | Clocked pattern matching (`match`/`case`/`default`), `last`, and shared `BlockContext`/`BlockHandle` |
| `psyre.automaton` | [automaton.md](automaton.md) | Hierarchical mode automata (`automaton`/`state`/`until`/`unless`) |
| `psyre.scheduler` | [scheduler.md](scheduler.md) | Resumable Stage-2 `Scheduler` (`open`, `resume`, `traces`, `close`), sibling-`merge` fusion, eviction, and unified `deadlocked`/`truncated` verdicts |
| `psyre.scott` | [scott.md](scott.md) | Unified event-loop-free Stage-2 `RuntimeEngine` for all `(Timing, Domain)` modes: incremental `advance()`, pull-on-demand `Domain.SCOTT` slot evaluation, and wait-graph verdicts |

### Visualization & Experimental Equations

| Module | Document | Summary |
|---|---|---|
| `psyre.visualize` | [visualize.md](visualize.md) | Stage-1 Graphviz DOT/SVG compiler, collapsible hierarchies, constrained feedback routing |
| `psyre.gui` | [gui.md](gui.md) | Pure-stdlib SVG glyph post-processing and interactive HTML/JS viewer |
| `psyre.equations` | [equations.md](equations.md) | *(Experimental)* Lambda-free declarative recursive stream equations (`psyre_equations`, `Equations`, `Thunk`) |

### Optional Array Packages

| Module | Document | Summary |
|---|---|---|
| `psyre.numpy` | [numpy.md](numpy.md) | *(Optional)* NumPy stream-lifting proxy, multi-output unpacking, `batch_streams`, eager `vmap` |
| `psyre.jax` & `psyre.jax.ops` | [jax.md](jax.md) | *(Optional)* JAX package entry point, `jnp`/`nn`/`random`/`scipy`, `lift`, `make_hijax_namespace`, `to_jax`/`to_numpy`, `register_jax_pytree` |
| `psyre.jax.hijax` | [jax_hijax.md](jax_hijax.md) | *(Optional)* Generic HiJAX (`HiType`/`HiPrim`) interop, `HiTypeAdapter`, `to_host`, `block_until_ready` |
| `psyre.jax.lax` | [jax_lax.md](jax_lax.md) | *(Optional)* Lifted `jax.lax` & `jax.lax.linalg` with canonical JAX `Primitive` metadata |
| `psyre.jax.transforms` | [jax_transforms.md](jax_transforms.md) | *(Optional)* Pointwise `lift_transform`, `vmap`, `grad`, `value_and_grad`, `pack_stream`/`unpack_stream`, `batch_streams`, `rewrite_dtype` |
| `psyre.jax.jit` | [jax_jit.md](jax_jit.md) | *(Optional)* Lazy `jit` and convex same-clock `fuse_jit_islands`/`jit_graph` |

## See Also

- [Top-level README](../README.md) — Overview, installation extras, and academic references
