# `psyre.jax.jit` *(Optional)*

XLA compilation and graph fusion for JAX-backed Psyre programs: lazy `jax.jit`
wrapping and maximal same-clock convex island fusion without Stage-1 tracing.

## Overview & Role

`psyre.jax.jit` (all public symbols re-exported from [`psyre.jax`](jax.md))
keeps Stage-1 graph construction completely shape-polymorphic with zero
tracing:

- **`jit(fn, **jit_kwargs)`**: Lazily lifts a pure JAX function behind
  `jax.jit`—no Stage-1 tracing and no shape annotations.
- **`fuse_jit_islands(graph)` / `jit_graph(graph)`**: Contracts maximal
  same-clock convex DAGs of pure JAX (and eligible `Stream`) nodes into fused
  `jax.jit` super-nodes.

```python
import jax.numpy as jnp
from psyre import Scheduler, Stream, build_graph
from psyre import jax as srjax

def prog():
  x = Stream([jnp.array([1.0, -2.0]), jnp.array([3.0, 0.5])])
  return srjax.jnp.tanh(srjax.jnp.sin(x) * 2.0)

fused = srjax.jit_graph(build_graph(prog))
traces = Scheduler.run_graph(fused, horizon=2)
```

## Design & Key Invariants

### Lazy `jit`

- Merges `static_argnums` / `static_argnames` with any inherited wrapper
  metadata and delegates to
  [`transforms.lift_transform`](jax_transforms.md#uniform-pointwise-lifting-lift_transform)
  with `jax.jit` (preserving `nout_spec` and `require_pure=False`).
- Dynamic calls emit a single pure JAX-tagged node; calls with zero dynamic
  inputs (or outside Stage 1) execute eagerly.
- Under `Timing.SYNC`, inactive `Absent` ticks short-circuit in
  `psyre.common._comb` before ever tracing or invoking XLA.

### Convex Same-Clock Island Fusion (`fuse_jit_islands`, `jit_graph`)

- **Eligibility**: Pure, stateless JAX-tagged nodes (`is_jax_step_func`),
  core [`psyre.pack_stream`](common_primitives.md) and `psyre.unpack_stream`
  with JAX-compatible inputs, and static integer `Stream.__getitem__`
  projections (including chained projections) emitted for multi-output JAX ops
  (such as `top_k`, `svd`, `jit(..., nout=...)`, `vmap`, and `value_and_grad`)
  or JAX-compatible `pack_stream`/`unpack_stream` nodes, plus pure kwarg-free
  `Stream` arithmetic/comparison operators when `include_stream_ops=True`
  (excluding Python `max`/`min`, which fail tracing on 0-D JAX arrays, and
  other `Stream.__getitem__` calls, keeping arbitrary user dict/metadata
  indexing outside XLA islands). Stateful nodes, reactive and scalar built-in
  primitives
  (`fby`, `pre`, `post`, `when`, `whennot`, `merge`, `switch`, `ifthenelse`,
  `is_`, `is_not`, `to_bool`, `to_float`, `to_int`, `buffer`, `current`,
  `morph`, `counter`, `prefix_sum`, `scan`), impure nodes, and host `to_numpy` /
  NumPy nodes are never fused and act as clean island boundaries. Non-JAX scalar
  nodes feeding discrete clock selectors (`when`, `merge`, `switch`,
  `ArmScope.cond`) or identity tests (`is_`, `is_not`) also remain host Python
  scalars rather than promoting to unhashable 0-D `jax.Array`s.
- **Convexity-preserving contraction & `post` EOF-cone partitioning**: Builds
  the instantaneous dependency DAG (excluding delayed `fby`/`pre` back-edges),
  partitions nodes by `post` EOF-reachability cones (preventing `fby`+`post`
  tick-0 deadlocks and exit-trace truncation across `post` EOF boundaries), and
  iteratively merges connected eligible clusters sharing identical
  `node_clock`, `node.arms`, and EOF cone only when a BFS on the
  quotient DAG proves no external path bypasses the direct edge
  (`ca -> X ->+ cb`). This guarantees fused islands never introduce
  instantaneous causality cycles across host/control diamonds. Edges are
  classified as in `Domain.KAHN` (`instantaneous_input_streams(Domain.KAHN)`)
  whatever the domain of `graph`, so under `Domain.SCOTT` too the data input
  of `post` is an edge of this DAG.
- **Filtering & idempotency**: Retains only clusters with
  `len(cluster) >= min_nodes` containing at least one JAX-tagged node (so pure
  non-JAX `Stream` subgraphs are untouched) and at least one observable exit
  (`graph.output`, `extra_roots`, `ArmScope.cond`, or external consumer).
  Multi-exit islands emit a `{label}_bundle` super-node followed by standard
  `Stream.__getitem__` projection nodes; projections directly off an
  already-fused island are skipped so `fuse_jit_islands` stays idempotent.
- **Non-destructive reconstruction**: Clones via `graph.clone_streams`, labels
  each super-node with the longest shared hierarchy prefix across its member
  nodes, preserves `check_clocks`, and verifies `check_causality(new_graph)`
  in the domain of `graph`, which the fused graph keeps.

## Public API Reference

All symbols below are re-exported from `psyre.jax`.

### `JitIslandInfo`

```python
@dataclasses.dataclass(frozen=True)
class JitIslandInfo:
    name: str
    clock: Clock
    node_names: tuple[str, ...]
    num_inputs: int
    num_outputs: int

    @property
    def num_nodes(self) -> int: ...
```

Summary metadata for one fused same-clock `jax.jit` super-node returned by
`fuse_jit_islands`.

### `jit`

```python
def jit(
    fn: Callable[..., Any],
    *,
    static_argnums: int | Iterable[int] = (),
    static_argnames: str | Iterable[str] = (),
    nout: int | None = None,
    name: str = '',
    **jit_kwargs: Any,
) -> Callable[..., Any]
```

Lazily lifts a pure JAX function behind `jax.jit` with zero Stage-1 tracing.

### `fuse_jit_islands` & `jit_graph`

```python
def fuse_jit_islands(
    graph: Graph,
    *,
    min_nodes: int = 2,
    include_stream_ops: bool = True,
    extra_roots: Iterable[Any] | None = None,
    jit_kwargs: Mapping[str, Any] | None = None,
) -> tuple[Graph, tuple[JitIslandInfo, ...]]

def jit_graph(
    graph: Graph,
    *,
    min_nodes: int = 2,
    include_stream_ops: bool = True,
    extra_roots: Iterable[Any] | None = None,
    jit_kwargs: Mapping[str, Any] | None = None,
) -> Graph
```

Non-destructively contracts maximal same-clock convex JAX islands in `graph`
into single `jax.jit` super-nodes. `fuse_jit_islands` returns `(fused_graph,
islands)`; `jit_graph` returns only `fused_graph`.

## See Also

- [`psyre.jax`](jax.md) — `to_jax` / `to_numpy` island boundaries and `is_jax_step_func`
- [`psyre.jax.transforms`](jax_transforms.md) — `vmap`, `grad`, and `rewrite_dtype`
- [`psyre.clock`](clock.md) and [`psyre.analysis`](analysis.md) — Clocks and causality preserved across fusion
