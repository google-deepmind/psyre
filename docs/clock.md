# `psyre.clock`

Synchronous Lustre / Colaço-Pouzet constraint-based clock calculus: clock term
representation, union-find unification, lazy selector canonicalization, and
whole-graph clock validation.

## Overview & Role

`psyre.clock` infers and validates hierarchical synchronous subclocks
(`BASE_CLOCK` `base`, refined by `clock(<predicate>)` steps chained with `>>`)
across every node, stream, subclocked input port, reset port, and
`match`/`automaton` arm prefix in a finalized [`Graph`](graph.md).

Static clock analysis is **mandatory under `Timing.SYNC`** (enforced by
[`Scheduler`](scheduler.md)) and also drives [`optimize_graph`](optimization.md)
(clock-compatible folding and CSE), [`builder.lower_resets`](builder.md#lower_resets)
(lowering ancestor resets, polymorphic static ports, and `ASYNC` subclocked
`current()` inputs), [`psyre.visualize`](visualize.md) (subclock cluster boxes),
and [`psyre.jax.jit`](jax_jit.md) (same-clock island fusion).

## Design & Key Invariants

### Uniform Static Clock Polymorphism (`∀ ?a. ?a`)

Every unpinned, producer-less static [`Stream`](stream.md)—whether a 1-periodic
constant (`Stream(0)`) or a multi-element periodic sequence
(`Stream([1, 2, 3])`, `Stream.once(k)`)—is **clock-polymorphic**
(`Graph.is_polymorphic_static`):

- Each consumer port and reset scope instantiates a polymorphic static stream at
  its own concrete clock (`ClockAnalysis.input_clock` / `reset_clock`) without
  forcing sibling consumers onto the same clock.
- In the resulting `ClockAnalysis`, each polymorphic static stream is displayed
  with a fresh polymorphic clock variable (`?a`, `?b`, …, `?z`, `?a1`, …).
- By contrast, streams pinned via `Graph.pin_base_clock()` are anchored to
  `BASE_CLOCK` (`base`), and each unbound external dynamic `Stream()` receives a
  single shared **monomorphic** clock variable so all its consumers must agree
  on its clock.
- To anchor a static waveform explicitly to the base clock (so inactive subclock
  ticks skip elements rather than pausing the static cursor), wrap it in
  `when(Stream(True), seq)`.

### Colaço-Pouzet Constraint-Based Unification

Earlier fixed-point sweep solvers suffered from declaration-order sensitivity
across delayed `fby`/`pre` edges and fixed sweep bounds on cyclic clock
dependencies. `psyre.clock` implements Colaço-Pouzet constraint-based
unification:

- **Internal term algebra**:
  - `_BaseTerm` (`BASE_CLOCK`, `base`),
  - `_ClockVar` (mutable union-find variable with path compression), and
  - `_OnTerm(base, cond, selector, owner_id)` (lazy subclock refinement).
- **Lazy selector canonicalization**: `_OnTerm` defers selector normalization
  until decomposition so clocks inferred later justify unwrapping. Resolution
  delegates to [`Graph.resolve_clock_selector_step`](graph.md#coinductive-boolean-classification--shared-selector-unwrapping)
  with strict cycle guards and rate guards:
  - Never unwraps through a non-1-periodic polymorphic static payload inside a
    `when` (whose rate belongs to the `when` node).
  - Never collapses a non-1-periodic polymorphic static selector across an
    indicator `merge` or `~` unless the producer's clock is **strictly equal**
    to the refinement base clock (not merely a prefix).
  - Drops always-active / tautological steps cleanly.
- **Right-to-left unification & occurs check**: Unifying two clock terms strips
  matching `ClockStep`s from right to left (raising `ClockError` on step
  mismatch), binds a remaining `_ClockVar` root to the opposing prefix, and
  catches cyclic clock dependencies (`α = α >> ...`, such as instantaneous
  self-sampling `x = when(lambda: x, 0)`) directly via an **occurs check**
  (`ClockError`).

### Four-Phase Inference, Grounding & Validation Pipeline

`_ClockAnalyzer.run()` traverses nodes in `causal_node_order(graph)`:

1. **Phase 0 (Elaboration)**: Assigns `_BASE_TERM` to pinned streams, a shared
   `_ClockVar` to each unbound dynamic `Stream()`, a `node_var` to each node,
   and a distinct output `_ClockVar` to clock-changing ops (`when`, `whennot`,
   `buffer`).
2. **Phase 1 (Constraint Generation)**:
   - Unifies `node_term` with all non-polymorphic `rate_inputs()` (for `buffer`
     with two dynamic predicates `i_p_stream` and `o_p_stream`, allows them to
     lie on independent subclocks rather than forcing equality).
   - Defers input-free nodes with arm scopes (`node.arms` on stateful or
     input-bearing nodes; zero-input stateless nodes stay on `BASE_CLOCK`) or
     stateful reset scopes (`node.is_stateful` with dynamic `node.resets`) so
     they anchor to their scope clocks rather than premature `BASE_CLOCK`.
   - Emits output `_OnTerm` constraints for `when`, `whennot`, and `buffer`
     (`clk(o_p_stream) >> clock(o_p_stream)`), and subclock port constraints
     for `merge` arms (`1 + idx`) and `buffer` input port `0`
     (`clk(i_p_stream) >> clock(i_p_stream)`).
3. **Phase 2 (Grounding)**: Grounds any remaining free `_ClockVar`s in priority
   order: enclosing scope defaults (`arms` / stateful `resets`),
   deepest `current` consumers (for unbound `i_stream`), and finally
   `BASE_CLOCK`; then anchors dual-predicate `buffer` nodes to the longest
   common prefix of `clk(i_p_stream)` and `clk(o_p_stream)`.
4. **Phase 3 (Materialization & Validation)**:
   - Assigns polymorphic names (`?a`, `?b`, …) to polymorphic static streams and
     materializes all concrete `Clock`s.
   - Verifies all `rate_inputs()` match `node_clk` (for `buffer`, verifies
     `node_clk.is_prefix_of(clk(pred))` on ports `1`/`2`), and verifies all
     `merge`/`buffer` subclock ports match their expected subclocks, recording
     per-port clocks for [`builder.lower_resets`](builder.md#lower_resets).
   - **Prefix/ancestor `current` contract**: Validates
     `node_clk.is_prefix_of(i_clk)` for dynamic `current(b, i, default)` inputs
     (allowing same-clock or arbitrarily nested subclocks while rejecting faster
     or sibling clocks with `ClockError`).
   - **Reset prefix & subclocked-state contract**: Validates
     `r_clk.is_prefix_of(node_clk)` for every reset port, and rejects any
     subclocked stateful node (`node_clk != BASE_CLOCK`) with no reset carrier
     (`ClockError`).

### Unified Dependent & Periodic Clock Expression Syntax

`Clock.__str__()`, `ClockStep.__str__()`, `format_clock_expr()`,
`format_clock_step_expr()`, `@psyre_node` signature dumps, subgraph dumps, and
visualization metadata all share one unified clock expression syntax:

| Construct | Clock Syntax | Example |
|---|---|---|
| Base clock (`BASE_CLOCK`) | `base` | `base` (identity of `>>`, omitted when refined) |
| Empty / never-active clock | `(f)*` | `(f)*` (absorbing zero of `>>`) |
| Polymorphic clock variable | `?a`, `?b`, … | `?a` (renumbered locally per signature) |
| Boolean dependent step | `clock(c)` / `clock(~c)` | `clock(c1)`, `clock(~valid)` |
| Tagged / enum step | `clock(s == C)` / `clock(s != C)` / `clock(s in {…})` / `clock(s not in {…})` | `clock(train/pns == 'GRAD_DESCENT')` |
| Anonymous boolean periodic word | Symbolic `u(v)*` in `O(\|DAG\|)` time | `(tf)*`, `f4t(f)*`, `f5(f4t)3(f)*` |
| Nested subclock chaining | `>>` (associative right-chaining) | `clock(train/pns == 'GRAD_DESCENT') >> clock(c1)` |
| DCE-pruned output port | `<pruned>` | `row_out: <pruned>` |

Anonymous boolean periodic streams created inside `with reset(r):` (`static_stream`
nodes) still format as periodic words (`(tf)*`, `f4t(f)*`)—understood as
"periodic up to the next reset"—while clock unification continues to key on
distinct selector stream IDs so differently-reset sequences never unify.

## Public API Reference

All symbols below are re-exported from top-level `psyre`.

### `BASE_CLOCK`

```python
BASE_CLOCK: Clock = Clock()
NEVER_CLOCK: Clock = Clock(steps=(PeriodicStep(ALWAYS_FALSE),))
```

Concrete root base clock (`'base'`) and never-active clock (`'(f)*'`). Note that
`bool(Clock)` is always `True` even though `len(BASE_CLOCK) == 0`.

### `ClockStep`

```python
@dataclasses.dataclass(frozen=True)
class ClockStep:
    selector: Stream                 # compare=False
    values: frozenset[TagKey]
    negated: bool = False
    is_boolean: bool = False
    selector_label: str = ''         # compare=False
    delay_offset: int = 0
    shifted_selector: Stream | None = None  # compare=False
    selector_id: int                 # init=False, repr=False (used for eq/hash)
```

Represents one `clock(<predicate>)` clock refinement step (optionally shifted
left by `delay_offset` cycles via `shift_reg`). Equality and hashing key on
`(selector_id, values, negated, is_boolean, delay_offset)` because
`Stream.__hash__` is disabled.

- `to_when_selector() -> WhenSelector`: Converts the step back into an
  executable [`WhenSelector`](common.md#thunks-tags--validation) for `lower_resets`.
- `__str__() -> str`: Formats as `clock(c)`, `clock(~c)`, `clock(s == v)`,
  `clock(s != v)`, `clock(s in {...})`, or `clock(s not in {...})`.

### `Clock`

```python
@dataclasses.dataclass(frozen=True)
class Clock:
    steps: tuple[ClockStepLike, ...] = ()
    var: str | None = None
    left_shift: int = 0
    left_word: PeriodicWord | None = None
    left_steps: tuple[ClockStepLike, ...] = ()
```

Immutable synchronous / extended clock (`base`, `(f)*`, `?a`, or
`<step1> >> <step2> >> ...`), where `ClockStepLike` covers `ClockStep`,
[`PeriodicStep`](periodic_clock.md#solver--step-types-re-exported-from-psyre),
and `ClockSymStep`.

- `Clock.polymorphic(var: int | str = 0) -> Clock`: Builds a polymorphic clock
  variable (`?a`..`?z`, `?a1`, …; auto-prefixes `?` on strings; rejects
  negative ints or empty names with `ValueError`).
- Properties: `is_base -> bool`, `is_never -> bool`, `is_polymorphic -> bool`,
  `leading_periodic -> PeriodicWord | None`.
- Methods: `on(step: ClockStepLike) -> Clock`,
  `shift_left(delta: int) -> Clock`,
  `relative_steps(target: Clock) -> tuple[ClockStepLike, ...] | None`,
  `is_prefix_of(target: Clock) -> bool`,
  `__len__() -> int`, `__iter__() -> Iterator[ClockStepLike]`,
  `__bool__() -> True`.

### `ClockError`

```python
class ClockError(RuntimeError):
    node: Node | None

    def __init__(self, message: str, *, node: Node | None = None) -> None
```

Raised when a finalized `Graph` violates synchronous clock unification, occurs
check, `current` prefix, or reset rules.

### `ClockAnalysis`

Immutable query table returned by `check_clocks(graph)`:

- Property: `graph -> Graph`.
- Properties: `buffer_plans -> Mapping[int, BufferPlan]`,
  `unifiers -> tuple[StreamUnifier, ...]`,
  `clock_context -> ClockContext | None`.
- `buffer_plan(node: Node) -> BufferPlan | None`: Returns the inferred
  [`BufferPlan`](periodic_clock.md#clock-adapting-auto--shift_reg) for an
  `auto` node, or `None` for other nodes.
- `stream_clock(stream: Stream) -> Clock`: Resolves stream aliases; raises
  `ValueError` if `stream` does not belong to `graph`.
- `node_clock(node: Node) -> Clock`: Validates node ownership.
- `input_clock(node: Node, port_index: int) -> Clock`: Returns the expected
  clock of `node.inputs[port_index]` (differing from `node_clock` on `merge`
  arms, `auto` data port `0`, `buffer` data port `0` and strictly subclocked
  predicate ports `1`/`2`, and strictly subclocked `current` port `1`).
- `reset_clock(node: Node, reset_index: int) -> Clock`: Returns the clock of
  `node.resets[reset_index]`.
- `arm_prefix_clocks(node: Node) -> tuple[Clock, ...]`: Selector evaluation
  clock for each enclosing `ArmScope` on `node`.
- `arms_clock(node: Node) -> Clock | None`: Combined subclock implied by
  `node.arms`, or `None` when `node` has no enclosing arm scopes.
- `node_activity_clocks(node: Node) -> tuple[Clock, ...]`: All prefix clocks
  from root down to `node_clock(node)`.
- `stream_clocks(streams=None) -> dict[str, Clock]`: Maps each label in
  `streams: Mapping[str, Stream] | None` (defaulting to `graph.output` when it
  is a `Mapping[str, Stream]`) to its `stream_clock`.
- `format_clocks(streams=None, *, indent: str = '  ') -> str`: Formats aligned
  `name : clock` lines for `streams: Mapping[str, Stream] | None` (defaulting
  to `graph.output`).
- `format_clock(clk: Clock) -> str`: Formats `clk` in extended dependent /
  periodic clock syntax using `self.graph` context.
- `format_node_op_signature(node, ...) -> str`: Formats a single primitive
  `Node`'s port-to-output clock signature (accepting `include_op=True` and
  `include_const_false_resets=False`, e.g.,
  `buffer(clock(w_en), base, base) -> clock(r_en)`).
- `node_signature(scope, *, var_map=None) -> NodeSignature`: Computes the
  clocked I/O `NodeSignature` for a `@psyre_node` scope (formal `inputs`,
  enclosing `resets`, free `captured` streams, formal `outputs`, `base_clock`,
  node counts, and direct `child_scopes`).
- `node_signatures(scopes=None) -> tuple[NodeSignature, ...]`: Computes
  `NodeSignature`s for all (or selected) `@psyre_node` scopes in `self.graph`.
- `scope_subgraph(scope, *, recursive=True) -> SubgraphInfo`: Returns the
  `NodeSignature` together with all clocked `SubgraphStreamInfo` and
  `SubgraphNodeInfo` records inside `scope`.
- `format_node_signature(scope, *, include_subgraph=False, ...) -> str`:
  Formats a `@psyre_node` signature (accepting `recursive=True`,
  `compact=False`, `indent=''`) and optionally its aligned `streams:` and
  `nodes:` subgraph listing.
- `format_node_signatures(scopes=None, *, include_subgraphs=False, ...) -> str`:
  Formats all (or selected) `@psyre_node` signatures in `self.graph` (accepting
  `recursive=False`, `compact=False`, `indent=''`).
- `format_subgraph(scope=None, *, recursive=True, indent='') -> str`: Formats a
  single `@psyre_node` scope subgraph or (when `scope is None`) the entire
  finalized `Graph` with extended clock annotations.

### Signature & Subgraph Formatting Helpers & Dataclasses

- `format_clock_step_expr(step, *, graph=None, enclosing_shift=0) -> str`:
  Formats one `ClockStep` in unified syntax (`clock(c)`, `clock(~c)`,
  `clock(shift_reg(c, k))`, `clock(s == C)`, or a symbolic periodic boolean
  word `u(v)*`).
- `format_clock_expr(clk, *, graph=None, var_map=None) -> str`: Formats a full
  `Clock` in unified syntax (`base`, `(f)*`, `?a`, or `>>`-chained steps).
- `PortClock`: Frozen dataclass describing one port on a `@psyre_node` boundary
  (`name`, `stream`, `clock`, `clock_expr`, `is_live=True`, `static_repr=''`).
- `SubgraphStreamInfo`: Frozen dataclass describing one stream in a subgraph
  dump (`label`, `stream`, `role`, `clock`, `clock_expr`, `producer_id=None`,
  `static_repr=''`).
- `SubgraphNodeInfo`: Frozen dataclass describing one primitive `Node` in a
  subgraph dump (including input/output/reset labels and extended clock
  expressions).
- `NodeSignature`: Frozen dataclass returned by `ClockAnalysis.node_signature`
  with `.format_compact(include_header: bool = True) -> str`.
- `SubgraphInfo`: Frozen dataclass `(signature, streams, nodes)` returned by
  `ClockAnalysis.scope_subgraph`.

### `check_clocks`

```python
def check_clocks(graph: Graph) -> ClockAnalysis
```

Infers and validates synchronous clocks across `graph`. Raises `RuntimeError` if
`graph` is not finalized and `ClockError` on any clock violation.

### Extended Dependent & Periodic Clock Calculus

When a `Graph` contains `ClockAnnotation`s (`with_clock`, `check_clock`),
`ClockConstraint`s (`clock_eq`, `assume_exclusive`, `check_exclusive`,
`check_partition`), or explicit clock-adapting `auto(...)` nodes,
`check_clocks(graph)` automatically dispatches to the extended dependent and
polymorphic periodic solver (`psyre.clock_solver`), computing `BufferPlan`s,
synthesizing `RIGHT_DRAIN` / `LEFT_DRAIN` `StreamUnifier`s, and proving
exclusivity/partition assertions. See
[Dependent & Polymorphic Periodic Clocks](periodic_clock.md) for the full
specification of `PeriodicWord`, `ClockExpr`, `BufferPlan`, `StreamUnifier`,
`materialize_unifiers`, and `lower_buffers`.

## See Also

- [Dependent & Polymorphic Periodic Clocks](periodic_clock.md) — `P(...)`, `ClockExpr`, `BufferPlan`, `StreamUnifier`, `materialize_unifiers`, `lower_buffers`
- [`psyre.graph`](graph.md) — `resolve_clock_selector_step`, `is_polymorphic_static`, `pin_base_clock`
- [`psyre.builder`](builder.md#lower_resets) — `lower_resets(graph, clocks)`
- [`psyre.optimization`](optimization.md) — Clock-compatible folding and CSE
