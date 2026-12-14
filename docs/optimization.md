# `psyre.optimization`

Fixed-point Stage-1 whole-program optimizer performing clock-preserving and
EOF-preserving algebraic/boolean folding, mux simplification, cache-free pure
combinational CSE, and backward-reachability dead-code elimination.

## Overview & Role

`psyre.optimization` shrinks and simplifies finalized [`Graph`](graph.md) IRs in
place (invoked automatically by [`build_graph(..., optimize=True)`](builder.md)
and directly via `optimize_graph` / `eliminate_dead_code`). Optimization is
strictly **semantics-preserving** across both `Timing.SYNC` and `Timing.ASYNC`:
it preserves exact clocks, `Absent` carriers, runtime `KeyError` behavior on
non-exhaustive selectors, finite-horizon `post` EOF truncation (`Bottom`
padding), user-requested stream names, and diagnostics on invalid graphs.

## Design & Key Invariants

### Fixed-Point Pipeline & Invalid-Graph Preservation

`optimize_graph(graph, extra_roots=...)` runs:

1. Initial `eliminate_dead_code(graph, extra_roots=...)` (compacts unreachable
   nodes in place before running causality and clock validation).
2. Snapshots `protected_nodes` (any explicit `Node` in `extra_roots` is never
   folded away, though later equivalent nodes may still CSE onto it) and
   `named_roots` (preserving requested `str` aliases even when they match a
   default `prod.op` leaf name).
3. **Diagnostic safety**: Immediately returns the DCE-compacted `graph` without
   running algebraic rewrites or CSE if
   [`find_instantaneous_cycle(graph, domain=Domain.KAHN)`](analysis.md) is
   non-`None` or [`check_clocks(graph)`](clock.md) raises `ClockError`,
   ensuring live causality and clock errors report cleanly. Cycles are those
   of `Domain.KAHN` in either domain: a `Domain.SCOTT` graph with a cycle
   through `post` is also returned after the initial dead-code elimination.
4. Iterates `check_clocks` → single-pass simplification + CSE → named-root alias
   re-attachment → `eliminate_dead_code` until a fixed point is reached.

### Backward-Reachability Dead-Code Elimination

`find_live_nodes` performs a backward BFS from
`graph.collect_root_streams(extra_roots)` across both `node.input_streams()`
(data inputs + resets) **and** `node.arms` condition streams. Retaining
`ArmScope.cond` ensures that probing an arm-local all-static stream via
`extra_roots` keeps its enclosing clock selectors alive. `eliminate_dead_code`
compacts the graph in place via `graph.retain_nodes()`, preserving instantiation
order.

### Soundness Guards: Clock Compatibility, `post` EOF & Tag Domains

Three static invariants guard every rewrite:

- **Clock compatibility (`_clock_compatible`)**: Replacing a node with a
  concrete stream requires exact clock equality (`clocks.stream_clock(repl) ==
  out_clk`). Replacing a node with an unpinned polymorphic static stream is
  permitted **only on `BASE_CLOCK`** (`base`), because polymorphic statics carry no
  `Absent` markers (`SYNC`) or finite-horizon subclock token bounds (`ASYNC`).
- **`post` early-EOF (`Bottom`) preservation**: Computes `eof_ids`, the forward
  transitive cone of all `post` nodes (zero overhead when no `post` exists).
  Simplifications never drop an eagerly pulled input in `eof_ids` unless the
  replacement preserves that truncation (note: `merge` only pulls selector
  `inputs[0]` eagerly, while `switch` and binary ops pull all inputs eagerly).
- **Finite-domain tag analysis (`_selector_tag_domain`)**: Abstractly computes a
  finite upper bound (capped at 256 distinct values) on discrete tags a selector
  can emit (using [`payload.exact_value_key`](payload.md) to keep `bool`/`int`/
  `float` and `-0.0`/`+0.0` distinct) across static streams, boolean ops, `pre`,
  and `Node.value_forward_args()`. Folding a non-boolean, default-less `merge`/
  `switch` requires provable exhaustiveness across all nested muxes so runtime
  `KeyError` exceptions are never masked.

### Algebraic, Boolean, Mux & Reset Simplifications

All stateless rewrites check `node.is_primitive(...)` or
`node.is_stream_op(...)` (never matching user functions by string name):

- **`ifthenelse`**: Constant selector → selected branch; identical branches
  (`same_stream_or_const(t, f)`) → `t`; `ifthenelse(bool_c, True, False)` → `c`.
- **`when` / `whennot`**: Normalizes single-boolean-tag `WhenSelector`s on
  boolean selectors; folds always-active selectors (`is_always_active_when`,
  such as `when(Stream(True), x)` or `when(Stream('A'), x, values='A')`) to
  `data_h`.
- **`merge` / `switch`**:
  - Constant 1-periodic selector → handled arm.
  - Exhaustive identity mux (every unwrapped arm yields `sel` or its exact-type
    tag constant) → `sel`.
  - Exhaustive uniform mux (all unwrapped arms pairwise `same_stream_or_const`)
    → first arm. Never unwraps bare multi-element polymorphic static `merge`
    arms (which advance independent per-arm cursors).
  - Non-boolean `merge`/`switch` over a boolean selector (`is_bool_stream`) →
    normalized to `MergeSelector(is_boolean=True)` (guarding single-arm
    duplication and `switch` `post`-EOF arms).
  - **`merge` → `switch` demotion (`_demote_merge_to_switch`)**: When an
    exhaustive `merge`'s arms consist solely of 1-periodic constants, matching
    unnamed `when`/`whennot(sel, payload)` nodes, and single-cone pure total
    control ops (`ifthenelse`, `is_`, `is_not`, `to_bool`, boolean `&`/`|`/`~`,
    scalar `==`/`!=`, exhaustive `switch`) without `post`-derived unwrapped
    leaves, lifts those control ops to the `merge`'s clock and rewrites the
    `merge` in place to `switch`, letting synthetic `when` wrappers die via DCE.
  - **Shared-guard factoring (`_factor_switch_guard`)**: When an exhaustive
    `switch` has exclusive, unnamed `ifthenelse(c, t, f)` arms sharing the same
    guard `c`, factors `c` outside (`ifthenelse(c, then_val, else_val)`) in
    place whenever reusable exclusive `ifthenelse` nodes strictly exceed the
    residual `switch` count (0, 1, or 2 after branch collapse) and `post` EOF
    truncation is preserved.
- **Boolean ops (`&`, `|`, `~`)**: Gated on `is_bool_stream` for all operands;
  folds constant `~c` (on `BASE_CLOCK`), double negation `~(~x) -> x`,
  identity (`True` for `&`, `False` for `|`), absorption (`False` for `&`,
  `True` for `|`) symmetrically in operand order, and idempotence (`x & x -> x`).
- **Pre-lowering stateful reset & `static_stream` simplification**:
  - **Trailing constant-`False` reset pruning**: Drops trailing `False` or
    `when(..., False)` resets on stateful nodes (before `lower_resets`) while
    keeping at least one concrete subclock anchor whenever `node_clock != .`.
  - **`static_stream` dematerialization**: Replaces a `static_stream` node whose
    resets are all constant `False` with its underlying polymorphic static
    `Stream` when every consumer remains clock-anchored (and no cross-clock
    `current` depends on its subclock cadence).

### In-Place Rewrite & Reset-Pruning Invariants

Because finalized `Graph`s forbid `Graph.add_node()`, structural mux rewrites
operate strictly in place and enforce five non-obvious soundness conditions:

- **Total-op whitelist**: `_demote_merge_to_switch` speculatively evaluates
  lifted arm ops on inactive ticks, so it excludes arithmetic (`//`, `/`) and
  ordering comparisons (`<`, `<=`, `>`, `>=`) that could raise on inactive-arm
  values, admitting only `ifthenelse` (with `is_bool_stream` guard), `is_`,
  `is_not`, scalar-gated `to_bool`, boolean `&`/`|`/`^`/`~`, scalar `==`/`!=`
  (with `is_bool_stream`), and exhaustive/hashable-domain `switch`.
- **User-name & static-cursor preservation**: Explicitly user-named `when` or
  control streams are never unwrapped or lifted so `Scheduler.run_graph(...,
  streams=...)` observes exact subclocked traces, and multi-element polymorphic
  static arms are never lifted (preserving independent per-arm cursors).
- **Cost-gated node reuse (`_factor_switch_guard`)**: Requiring
  `len(reusable) > needed_switches` both guarantees strict node reduction and
  supplies enough exclusive, unnamed `ifthenelse` nodes to repurpose in place
  as the 0, 1, or 2 residual `switch` nodes.
- **Immediate pass restart**: Structural mux rewrites return
  `restart_pass=True` so `optimize_graph` immediately refreshes `check_clocks`
  and runs DCE on orphaned `when`/`ifthenelse` nodes before further folding.
- **Positional reset indices & concrete subclock anchors**:
  `_prune_trailing_const_false_resets` truncates only *trailing* resets because
  `Node.arms_at_reset(idx)` indexes `node.resets` positionally. On subclocks,
  it retains at least one concrete (non-polymorphic) reset and verifies that
  either `node.arms` spans `node_clock`'s full depth or another retained
  concrete reset pins `node_clock`, preventing non-arm `reset(when(c, False))`
  scopes from collapsing to a coarser clock.

### Cache-Free Pure Combinational CSE

Pure stateless nodes—built-in `when`, `whennot`, `merge`, `switch` and any node
where `common.is_pure_step_func(node.step_func)` is `True` (including built-in
`Stream` ops, `psyre.math.{axpy,exp,sumprod,tanh,top2_softmax,grad_top2_softmax}`,
`@psyre_comb`, and pure NumPy/JAX lifted ops)—are deduplicated when:

1. By default (`cross_scope_cse=True`), hierarchy decorations (`@psyre_node` /
   `push_prefix`) are ignored so CSE breaks through `@psyre_node` boundaries,
   hoisting the retained node to the common enclosing prefix and `NodeScope`.
   When `cross_scope_cse=False`, CSE requires matching prefix and `NodeScope`
   stacks so pure ops stay confined to their authored scopes without hoisting.
2. They share the same operator identity via
   [`common.same_step_func(a.step_func, b.step_func)`](common.md#node-decorators--cache-free-structural-cse-same_step_func)
   (with `when`/`whennot` unified under `normalize_when_selector` and
   `merge`/`switch` compared structurally over `MergeSelector` tag-to-arm
   bindings, requiring matching `arm_selector` partitions on non-1-periodic
   polymorphic static `merge` arms).
3. All inputs match via `same_stream_or_const` (or strict object identity `is`
   for 1-periodic constant operands of `is_` and `is_not`) and static kwargs /
   `CombCallPlan`s match strictly (rejecting `NaN`, distinct callables, and
   dense array objects).
4. Clocks match strictly (`node_clock(cand) == node_clock(node)` and
   `_clock_compatible`).

## Public API Reference

All four functions are re-exported from top-level `psyre`.

### `find_live_nodes`

```python
def find_live_nodes(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
) -> tuple[Node, ...]
```

Returns all `Node`s in instantiation order transitively feeding `graph.output`
or `extra_roots` (accepting `Stream`, `Node`, or stream-name `str` entries;
rejecting bare `str` with `TypeError`).

### `find_dead_nodes`

```python
def find_dead_nodes(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
) -> tuple[Node, ...]
```

Returns all `Node`s in `graph` not included in `find_live_nodes(...)`.

### `eliminate_dead_code`

```python
def eliminate_dead_code(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
) -> Graph
```

Prunes dead `Node`s from `graph` in place via `graph.retain_nodes()` and returns
`graph`.

### `optimize_graph`

```python
def optimize_graph(
    graph: Graph,
    *,
    extra_roots: Iterable[Any] | None = None,
    cross_scope_cse: bool = True,
) -> Graph
```

Runs fixed-point algebraic/boolean/mux folding, pure combinational CSE, and DCE
in place on a finalized `Graph` and returns `graph`. Passing
`cross_scope_cse=False` keeps CSE intra-scope while preserving all other
simplifications and DCE.

## See Also

- [`psyre.clock`](clock.md) — Clock checks gating every rewrite
- [`psyre.common`](common.md#node-decorators--cache-free-structural-cse-same_step_func) — `same_step_func` and `is_pure_step_func`
- [`psyre.builder`](builder.md) — `build_graph(..., optimize=True)`
