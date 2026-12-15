# `psyre.graph`

Pure, `ContextVar`-free Stage-1 dataflow intermediate representation (`Node`
and `Graph`), single-assignment connectivity, union-find stream alias
compression, and shared IR query/rewriting utilities.

## Overview & Role

`psyre.graph` is Psyre's standalone whole-program IR decoupling Stage-1
construction ([`psyre.builder`](builder.md)) from static analyses
([`psyre.analysis`](analysis.md), [`psyre.clock`](clock.md)), optimization
([`psyre.optimization`](optimization.md)), visualization
([`psyre.visualize`](visualize.md)), transformations
([`psyre.jax.transforms`](jax_transforms.md), [`psyre.jax.jit`](jax_jit.md)),
and Stage-2 execution ([`psyre.scheduler`](scheduler.md)).

It holds **zero global `ContextVar` state**: every `Graph` is a self-contained,
inspectable dataflow DAG (with explicit delayed feedback edges) that can be
cloned, analyzed, optimized, visualized, and executed repeatedly.

## Design & Key Invariants

### Single-Assignment & Two-Phase Lifecycle

- **Single assignment**: Every dynamic `Stream` has at most one producer `Node`
  (`_producer[stream.id]`). Static `Stream`s cannot be node outputs
  (`TypeError`).
- **Contiguous node IDs**: `Node.id` runs contiguously `0 .. len(graph.nodes) - 1`;
  `retain_nodes()` renumbers surviving nodes contiguously in instantiation
  order.
- **Unresolved → resolved → finalized**:
  1. During Stage-1 elaboration, `Node`s start unresolved (`_resolved=False`,
     `inputs=()`, `resets=()`). Querying `input_streams()`, `rate_inputs()`,
     `instantaneous_input_streams()`, or `delayed_input_streams()` before
     resolution raises `RuntimeError`.
  2. `resolve()` / `rewire_node()` binds resolved `Stream` inputs and resets
     (forcing `resets=()` on stateless nodes) and maintains consumer adjacency.
  3. `Graph.mark_finalized()` verifies every node is resolved (`RuntimeError`
     otherwise). Mutating `add_node()`/`set_output()` is forbidden after
     finalization; analysis, cloning, and rewriting APIs require
     `require_finalized()`.

### Union-Find Stream Alias Compression

When [`optimize_graph`](optimization.md) folds or deduplicates a node via
`Graph.replace_stream(old_stream, new_stream)`:

- All consumer `inputs` and `resets` are rewired, `graph.output` PyTree leaves
  are remapped, explicit user stream names (`is_explicit_stream_name`) are
  copied to `new_stream`, and `_stream_aliases[old_stream.id] = new_s` is
  recorded in `O(1)` time (replacing an already-aliased `old_stream` raises
  `ValueError`).
- `resolve_stream(stream)` follows aliases with 0-hop and 1-hop fast paths,
  cycle protection, and **union-find path compression**, keeping repeated
  resolutions amortized `O(1)`.
- `retain_nodes()` prunes dead nodes and transitively cleans dangling alias
  targets.
- Every structural mutation (`pin_base_clock`, `add_node`, `rewire_node`,
  `replace_stream`, `retain_nodes`) clears `_lowered_timings` so
  [`builder.lower_resets`](builder.md#lower_resets) idempotence checks never
  serve stale state.

### Builtin Identity & Port Classification

All semantic queries use `Node.is_primitive(*ops)` (verifying both `op` and
registered builtin `step_func` identity) rather than raw `node.op` string
matching, preventing collisions with user `@psyre_comb`/`@psyre_sequ` functions
named `merge`, `when`, `fby`, `ifthenelse`, etc.:

- **Instantaneous vs. delayed edges**: `pre` treats `inputs[0]` as delayed
  (`instantaneous=()`, `delayed=(inputs[0],)`); `shift_reg(..., stages >= 1)`
  treats all data inputs as delayed (`instantaneous=()`, `delayed=inputs`);
  `fby` treats `inputs[0]` (init) as instantaneous and `inputs[1:]` as delayed;
  concrete Moore `buffer(..., ordering='moore')` treats data port `inputs[0]`
  as delayed and predicate ports `inputs[1:3]` as instantaneous (abstract
  `buffer` causality is classified per-plan via `BufferPlan.is_cycle_breaking`
  in [`psyre.analysis`](analysis.md)); all other primitives and all `resets`
  are instantaneous, except the data input of `post` under `Domain.SCOTT`.
- **Classification by domain**: `instantaneous_input_streams(domain)` classifies
  inputs in `domain` (`Domain.KAHN` when omitted, whatever the domain of the
  node's `Graph`). Under `Domain.SCOTT`, the data input of `post` breaks
  instantaneous cycles; its `resets` do not. `Graph.predecessors` /
  `Graph.successors` with `instantaneous_only=True` classify inputs in the
  domain of the `Graph`. `delayed_input_streams()` takes no domain, so under
  `Domain.SCOTT` the data input of `post` is in neither list.
- **Rate-determining inputs (`rate_inputs`)**: `merge` → `(inputs[0],)`
  (selector only); `buffer` → `inputs[1:3]` (`i_p_stream`, `o_p_stream`, whose
  longest common prefix clock determines `node_clk`); `current` →
  `(inputs[0], inputs[2])` (`b`, `default`, excluding subclocked `i`); all
  others → `inputs`.
- **Value-forwarding ports (`value_forward_args`)**: Single source of truth for
  `when`/`whennot`, `post`, `fby`/`morph`, `current`/`ifthenelse`, and
  `merge`/`switch` shared by `is_bool_stream`, scalar inference, and
  `optimization._selector_tag_domain`.
- **Reset-clock inheritance**: Any stateful node (`is_stateful == True`,
  including `pre`, `fby`, `static_stream`, `counter`, `morph`, `prefix_sum`,
  `scan`, `post`, `current`, `buffer`, and `@psyre_sequ`/`@psyre_loop`
  generators) with no dynamic `rate_inputs()` inherits the deepest enclosing
  `reset(...)` clock compatible with its `arms` scope.

### Coinductive Boolean Classification & Shared Selector Unwrapping

- **`is_bool_stream(stream, seen=None, *, args_fn=None)`**: Greatest-fixed-point
  cycle-guarded traversal (`seen` is sound because all recursive checks combine
  with `all(...)`). Rich comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) are
  classified as boolean **only** when both operands are proven built-in Python
  scalars (preventing unsound folds like `(arr > 0) & False -> False` on NumPy
  or JAX arrays).
- **`resolve_clock_selector_step(...)`**: Shared canonicalizer used by both
  [`psyre.clock`](clock.md) and [`psyre.match`](match.md). Iteratively unwraps
  `when`/`whennot` chains, folds 1-periodic boolean constants, flips expectations
  across boolean `~`, and unwraps constant-boolean indicator `merge` nodes under
  caller-supplied rate-prefix guards (`can_unwrap_when`, `can_unwrap_node`,
  `can_unwrap_poly`).

### `@psyre_node` Scope Tracking (`NodeScope`)

Every `@psyre_node` invocation during Stage-1 elaboration records an immutable
`NodeScope` on `Graph.node_scopes` (preserving nested `parent_id`, formal
`inputs`, formal `outputs`, and entry `resets`) and tags each created `Node`
with its enclosing `node_scopes: tuple[tuple[int, int], ...]` (`(scope_id,
reset_depth)` pairs):

- **Zero-node pass-through scopes**: `@psyre_node` functions that emit no
  primitive nodes (returning static or forwarded streams) are still recorded
  and survive `retain_nodes()` whenever at least one of their outputs remains
  live.
- **Thunk & `BlockHandle` handling**: Deferred thunk arguments resolve through
  `GraphBuilder`'s memoized thunk cache (never double-forcing side-effecting
  thunks), and `BlockHandle` inputs are filtered to the fields actually read
  inside the scope.
- **Local vs. captured streams & resets**: `Graph.scope_resets()` isolates
  enclosing resets active on scope entry (`node.resets[:entry_reset_depth]`,
  filtering out constant-`False` and synthetic `when(..., False)` cadence
  anchors by default), while `Graph.scope_captured_inputs()` reports only
  genuine free external streams (excluding local named static streams recorded
  via `set_stream_node_scopes` and compiler-inserted arm projections of formal
  inputs).
- **Preserved across rewrites**: `clone_unfinalized()`, `clone_streams()`,
  `retain_nodes()`, and `psyre.jax.jit.fuse_jit_islands()` preserve live
  `NodeScope` metadata and prune dead scopes whose nodes, outputs, and child
  scopes are all dead.

### Execution Settings (`timing`, `domain`)

- Every `Graph` stores a `timing` and a `domain` (see
  [`psyre.common`](common.md#execution-settings-timing--domain)), both
  type-checked by `Graph.__init__` (`TypeError` unless `timing` is a `Timing`
  or `None` and `domain` a `Domain`). `timing=None` (the default) leaves the
  timing unspecified, which runs as `Timing.SYNC`; `domain` defaults to
  `Domain.KAHN`.
- `mark_resets_lowered` / `is_resets_lowered_for` key the
  [`lower_resets`](builder.md#lower_resets) idempotence marks by `Timing`
  (`_lowered_timings`).

### Cloning Utilities

- `empty_like()`: Returns an empty `Graph` with the same `timing` and `domain`;
  `clone_unfinalized()` and `clone_streams()` start from it, so no copy falls
  back to the default settings.
- `clone_unfinalized()`: Shallow-copies nodes and metadata while sharing
  `Stream` instances (used by `lower_resets` to preserve stream identity).
- `clone_streams(exclude_ids=...)`: Allocates fresh detached `Stream` clones
  for non-excluded dynamic streams while sharing static streams and preserving
  aliases and base-clock pins; paired with `remap_arms()` (preserving `ArmScope`
  object identity) and `copy_node_into()` for non-destructive whole-graph
  rewrites (`rewrite_dtype`, `fuse_jit_islands`).

## Public API Reference

### Output PyTree Helpers

- `map_output_leaves(fn: Callable[[Stream], Any], value: Any) -> Any`: Applies
  `fn` across `None`, `Stream`, `tuple` (preserving `NamedTuple` types), `list`,
  and `Mapping` outputs (`TypeError` on unsupported containers/values).
- `iter_output_leaves(value: Any) -> Iterator[Stream]`: Yields all `Stream`
  leaves of a validated output PyTree.

### `NodeScope`

Re-exported from top-level `psyre`.

```python
@dataclasses.dataclass(frozen=True)
class NodeScope:
    id: int
    func_name: str
    name: str
    prefixes: tuple[str, ...]
    parent_id: int | None
    inputs: tuple[tuple[str, Stream], ...]
    outputs: tuple[tuple[str, Stream], ...]
    resets: tuple[Stream, ...] = ()
```

Immutable Stage-1 record of a `@psyre_node` invocation (`path` property joins
`prefixes` with `'/'`).

### `Node`

Re-exported from top-level `psyre`.

- **Attributes**: `id: int`, `op: str`, `name: str`, `output: Stream`,
  `step_func: Callable`, `kwargs: dict[str, Any]`, `inputs: tuple[Stream, ...]`,
  `resets: tuple[Stream, ...]`, `is_stateful: bool`,
  `arms: tuple[ArmScope, ...]`, `prefixes: tuple[tuple[str, int], ...]`,
  `node_scopes: tuple[tuple[int, int], ...]`,
  `merge_arms: tuple[tuple[ArmScope, ...], ...] | None`.
- **Properties & methods**: `is_resolved`, `resolve(*, inputs, resets=())`,
  `input_streams()`, `rate_inputs()`, `is_primitive(*ops)`,
  `is_stream_op(*ops)`, `is_static_stream()`, `is_reset_latch()`,
  `is_abstract_buffer()`, `is_positive_shift_reg()`,
  `is_concrete_moore_buffer()`, `builtin_op()`, `arms_at_reset(reset_index)`,
  `prefixes_at_reset(reset_index)`, `scopes_at_reset(reset_index)`,
  `value_forward_args(args=None)`,
  `instantaneous_data_inputs(domain=Domain.KAHN)`,
  `instantaneous_input_streams(domain=Domain.KAHN)`, `delayed_input_streams()`.

### `Graph`

Re-exported from top-level `psyre`.

- **Constructor**: `Graph(timing: Timing | None = None, *, domain: Domain = Domain.KAHN)`.
- **Attributes & properties**: `timing: Timing | None`, `domain: Domain`,
  `output`, `nodes: tuple[Node, ...]`, `node_scopes: tuple[NodeScope, ...]`,
  `streams: tuple[Stream, ...]`, `clock_annotations`, `clock_constraints`,
  `is_finalized`.
- **Construction & mutation**: `add_stream(stream)`, `add_node(...)`,
  `add_node_scope(scope)`, `set_stream_node_scopes(stream, scope_ids)`,
  `add_clock_annotation(ann)`, `add_clock_constraint(con)`,
  `replace_clock_metadata(annotations, constraints)`,
  `rewire_node(node, *, inputs, resets=())`, `set_output(output)`,
  `mark_finalized()`, `pin_base_clock(stream)`,
  `mark_resets_lowered(timing)`, `mark_lifted_bool_merge(stream)`,
  `add_stream_name(stream, name, *, forwarded=False)`,
  `alias_streams(replacements, *, source_graph=None)`,
  `replace_stream(old_stream, new_stream)`, `retain_nodes(live_nodes) -> int`.
- **Cloning**: `empty_like()`, `clone_unfinalized()`,
  `clone_streams(*, exclude_ids=frozenset())`,
  `remap_arms(scopes, stream_map)`, `copy_node_into(node, stream_map, *, step_func=None, kwargs=None)`.
- **`@psyre_node` scope queries & unclocked subgraph dump**:
  `find_node_scopes(name=None)`, `resolve_node_scope(scope)`,
  `scope_nodes(scope, *, recursive=True)`,
  `scope_inputs(scope, *, live_only=True)`,
  `scope_outputs(scope, *, live_only=True)`,
  `scope_resets(scope, *, include_const_false=False)`,
  `scope_captured_inputs(scope)`, `scope_streams(scope, *, recursive=True)`,
  `format_subgraph(scope=None, *, recursive=True, indent='')`.
- **Queries & lookups**: `require_finalized()`, `validate_node(node)`,
  `has_stream(stream)`, `is_base_clock_pinned(stream)`,
  `is_resets_lowered_for(timing)`, `is_polymorphic_static(stream)`,
  `is_const_false_reset(stream)`, `is_lifted_bool_merge(stream)`,
  `stream_names(stream)`, `is_explicit_stream_name(stream, name)`,
  `has_explicit_name(stream, *, include_forwarded=True)`,
  `explicit_stream_names()`, `resolve_stream(stream)`,
  `resolve_stream_id(stream_id)`, `resolve_named_streams(names)`,
  `collect_root_streams(extra_roots=None, *, include_output=True)`,
  `output_streams()`, `producer(stream)`, `consumers(stream)`,
  `predecessors(node, *, instantaneous_only=False)`,
  `successors(node, *, instantaneous_only=False)`.
- **Static & selector analysis**: `static_source(stream)`,
  `one_periodic_stream(stream)`, `const_bool(stream)`,
  `unwrap_when(stream, *, can_unwrap=None)`, `const_value(stream)`,
  `normalize_when_selector(...)`, `is_always_active_when(...)`,
  `resolve_clock_selector_step(...)`, `is_builtin_scalar_stream(...)`,
  `is_bool_stream(...)`.

## See Also

- [`psyre.builder`](builder.md) — Stage-1 `GraphBuilder` producing finalized `Graph`s
- [`psyre.analysis`](analysis.md), [`psyre.clock`](clock.md), [`psyre.optimization`](optimization.md) — Static passes over `Graph`
