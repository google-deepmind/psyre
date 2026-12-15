# `psyre.analysis`

Whole-program static instantaneous causality checking and topological node
ordering for finalized Psyre graphs.

## Overview & Role

In synchronous dataflow languages (Lustre, Lucid Synchrone), a program is
statically causal when every feedback cycle passes through at least one unit
delay (`fby` or `pre`). `psyre.analysis` verifies this property on a finalized
[`Graph`](graph.md) before clock analysis or Stage-2 execution, and supplies a
deterministic causal node order reused by [`psyre.clock`](clock.md),
[`psyre.optimization`](optimization.md), [`psyre.jax.jit`](jax_jit.md), and
[`psyre.scheduler`](scheduler.md). Under `Domain.SCOTT`, where each value of
a stream is computed once, in any order, a `post` breaks a cycle too.

## Design & Key Invariants

### Which Edges Break Cycles

Instantaneous dependencies are read from
`Node.instantaneous_input_streams(domain)` together with optional
`ClockAnalysis` buffer plans, in the domain of the analyzed graph unless a
`domain` argument overrides it (whereas `Node.instantaneous_input_streams()`
alone defaults to `Domain.KAHN`):

- **Cycle-breaking (delayed) edges**: `pre(x)` (`inputs[0]`), the recursive
  tail of `fby(init, x)` (`inputs[1:]`), positive-stage `shift_reg(x, stages)`
  (`stages >= 1`), concrete Moore `buffer(x, i_p, o_p, *, ordering='moore')`
  data port `0`, and abstract `buffer(x, ...)` data port `0` whenever its
  inferred [`BufferPlan`](periodic_clock.md#clock-adapting-buffer--shift_reg)
  is cycle-breaking (`kind='shift_reg'` or `'moore'` FIFO; its `base_clock`
  selectors/resets remain instantaneous) in both domains; under `Domain.SCOTT`,
  also the data input of `post(x)` (`inputs[0]`).
- **Instantaneous edges (do *not* break cycles)**: `fby`'s initial value
  (`inputs[0]`), all enclosing `resets` (including those of `post`), the data
  input of `post` under `Domain.KAHN`, `when`, `whennot`, `merge`, `switch`,
  `current`, `morph`, `ifthenelse`, `shift_reg(..., stages=0)`, concrete
  `'legacy'` / `'mealy'` `buffer` (and predicate ports `1`/`2` of concrete
  `'moore'` `buffer`), non-cycle-breaking abstract `buffer` (`'wire'` or
  `'mealy'` FIFO), and all combinational/sequential user nodes (in both domains,
  including step functions marked `@psyre_loop(any_order=True)`).
- **Signed delays around cycles through `post` (`Domain.KAHN` only)**: Under
  `Domain.KAHN`, when the graph has no instantaneous cycle but contains a
  `post`, `find_instantaneous_cycle` (hence `check_causality`) and
  `topological_sort` also add up delays around each cycle (the input of `pre`
  and the recursive tail of `fby`: `+n`; the data input of `post`: `-n`; any
  other edge: `0`) and report a cycle whose total is `<= 0`, such as
  `x = fby(0, post(x))`. This check is not applied under `Domain.SCOTT`.
- **Accepted cycles without values**: Under `Domain.SCOTT`, a cycle through
  `post` that nothing cuts, such as `o = post(o) + 1`, or whose delays add up
  to `<= 0`, such as `x = fby(0, post(x))`, is accepted; its values are
  `Bottom`.
- **Kahn classification in `optimize_graph` and `jax.jit`**:
  [`optimize_graph`](optimization.md) (in deciding whether to optimize a graph
  at all) and the island fusion of [`psyre.jax.jit`](jax_jit.md) (in testing
  convexity) classify edges in `Domain.KAHN`, whatever the domain of the
  graph.

### Deterministic Peeling & Elementary Cycle Extraction

- **A. B. Kahn's (1962) topological peeling**: Computes instantaneous in-degrees
  across `graph.nodes` and peels zero-in-degree nodes in deterministic FIFO
  instantiation order (`Node.id` ascending). (Note: this is A. B. Kahn's 1962
  topological sort algorithm, distinct from Gilles Kahn's 1974 Process Networks.)
- **Elementary cycle extraction**: If any nodes remain unpeeled, the checker
  walks backward deterministically from `min(remaining_ids)` until revisiting a
  node `seed_id` guaranteed to lie on a cycle, then runs forward BFS restricted
  to `remaining_ids` from `seed_id` back to itself to extract a short elementary
  cycle. The cycle tuple is rotated to start at its minimum `Node.id` so
  `CausalityError` diagnostics are deterministic across runs.
- **Total ordering fallback (`causal_node_order`)**: Returns the peeled acyclic
  prefix followed by any remaining cyclic nodes in ascending `Node.id` order.
  This allows clock inference, optimization, visualization, and unguarded
  (`causality_analysis=False`) execution to operate on cyclic graphs without
  crashing during ordering.

## Public API Reference

All symbols are re-exported from top-level `psyre`.
Every function requires a finalized `Graph` (`RuntimeError` otherwise) and
classifies edges in `domain`, or in `graph.domain` when `domain` is `None`
(see [Which Edges Break Cycles](#which-edges-break-cycles)).

### `CausalityError`

```python
class CausalityError(RuntimeError):
    cycle: tuple[Node, ...]

    def __init__(self, cycle: Sequence[Node]) -> None
```

Raised when a `Graph` contains an instantaneous dependency cycle. Stores the
elementary cycle nodes in `.cycle` and formats them as
`'Instantaneous causality cycle detected: n0 -> n1 -> ... -> n0'`. Raises
`ValueError` if constructed with an empty `cycle`.

### `find_instantaneous_cycle`

```python
def find_instantaneous_cycle(
    graph: Graph,
    *,
    domain: Domain | None = None,
    clocks: ClockAnalysis | None = None,
) -> tuple[Node, ...] | None
```

Returns a deterministic elementary instantaneous cycle `tuple[Node, ...]`, or
`None` if the graph is statically causal (using `clocks` when provided to
recognize cycle-breaking abstract `buffer` plans). Used by
[`psyre.optimization`](optimization.md) and [`psyre.visualize`](visualize.md) to
inspect cycles without raising.

### `check_causality`

```python
def check_causality(
    graph: Graph,
    *,
    domain: Domain | None = None,
    clocks: ClockAnalysis | None = None,
) -> None
```

Validates that `graph` has no instantaneous cycles, raising `CausalityError` if
one exists.

### `topological_sort`

```python
def topological_sort(
    graph: Graph,
    *,
    domain: Domain | None = None,
    clocks: ClockAnalysis | None = None,
) -> tuple[Node, ...]
```

Returns all nodes of `graph` in deterministic causal topological order, raising
`CausalityError` on any instantaneous cycle.

### `causal_node_order`

```python
def causal_node_order(
    graph: Graph,
    *,
    domain: Domain | None = None,
    clocks: ClockAnalysis | None = None,
) -> tuple[Node, ...]
```

Returns the peeled causal prefix followed by any cyclic nodes in `Node.id`
order. Never raises `CausalityError`.

## See Also

- [`psyre.graph`](graph.md#builtin-identity--port-classification) — `Node.instantaneous_input_streams()` and `Node.delayed_input_streams()`
- [`psyre.clock`](clock.md) — Synchronous clock inference following causal order
- [`psyre.visualize`](visualize.md) — Rendering causality cycles in schematics
