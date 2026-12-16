# `psyre.arm_lowering`

Stage-1 arm confinement validation and multi-pass arm lowering pass compiling
lexical `ArmScope` stacks into explicit `when` / `whennot` subclock equations.

## Overview & Role

`psyre.arm_lowering` is invoked directly by [`GraphBuilder.finalize()`](builder.md)
(via `finalize_arms(builder)`) immediately after deferred thunks and clock
metadata are resolved. Keeping arm lowering separate from [`psyre.match`](match.md)
decouples Stage-1 graph finalization from user-facing pattern-matching syntax
and eliminates import-order hooks.

## Design & Key Invariants

### Arm Confinement (`check_arm_confinement`)

Every stream produced inside a `case()`/`state()` arm (`node.arms` non-empty)
and every `last()` created inside an arm (`builder.scoped_lasts`) is confined
to that arm scope: leaking it into `graph.output`, consuming it from a node
outside that arm prefix, or using it in an outer reset raises `RuntimeError`.

### Multi-Pass Arm Lowering (`lower_arms`)

Compiles lexical `ArmScope` stacks into explicit `when`/`whennot` sampling
nodes following Lucid Synchrone v3 and Heptagon/BZR (Colaço, Pagano & Pouzet,
*EMSOFT* 2005):

- **Pass 0 (Fixed-point `rate_inputs()` propagation)**: Iterates over initial
  nodes (up to `len + 2` passes) propagating symbolic clock-step tuples
  canonicalized via
  [`Graph.resolve_clock_selector_step`](graph.md#coinductive-boolean-classification--shared-selector-unwrapping)
  across `node.rate_inputs()` (including delayed `fby`/`pre` edges and stateful
  `resets`). This ensures forward-thunk subclocked state nodes constructed
  before their producers already know their exact subclock steps before Pass 1.
- **Pass 1 (Instantaneous DFS lowering)**: Visits instantaneous inputs before
  consumers, inserting memoized chained `when`/`whennot` nodes (`emit_when`)
  whenever an outer concrete stream enters a deeper arm scope (skipping
  clock-polymorphic static streams). Places synthetic `when` nodes inside the
  narrowest shared visualization prefix/scope hierarchy, rewires `merge` arm
  ports against `node.merge_arms`, and appends a base-clock-pinned
  `Stream(False)` carrier reset downsampled onto `node.arms` for any arm-scoped
  stateful node lacking a full-depth activation reset.
- **Pass 2 (Delayed back-edges)**: Lowers delayed `fby` port `1` and
  `pre`/`shift_reg(stages >= 1)` port `0` of arm-scoped nodes once Pass 1 has
  recorded all producer steps.
- **Pass 3 (Nested `ArmScope` alignment)**: For nodes nested inside 2+ arms,
  replaces inner dynamic `ArmScope.cond` references with their lowered `when`
  streams so `node.arms` stays aligned with inner `merge` selectors even after
  `optimize_graph` folds outer `when(Stream(True), seq)`.
- Clears transient `node.merge_arms = None` on every node upon completion.

## Public API Reference

- `check_arm_confinement(builder) -> None`: Validates that arm-local streams
  and scoped `last()` streams do not escape their enclosing arm scopes.
- `lower_arms(builder) -> None`: Compiles enclosing-clock arm inputs and resets
  into explicit `when`/`whennot` subclock nodes.
- `finalize_arms(builder) -> None`: Runs `check_arm_confinement(builder)`
  followed by `lower_arms(builder)` during `GraphBuilder.finalize()`.

## See Also

- [`psyre.builder`](builder.md) — Stage-1 `GraphBuilder.finalize()` pipeline
- [`psyre.match`](match.md) — Pattern matching (`match`/`case`/`default`),
  `last()`, and shared `BlockContext`/`BlockHandle`
- [`psyre.automaton`](automaton.md) — Hierarchical mode automata lowered via
  `ArmScope`
- [`psyre.clock`](clock.md) — Subclock inference over lowered `when`/`merge`
  graphs
