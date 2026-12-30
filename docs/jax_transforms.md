# `psyre.jax.transforms` *(Optional)*

Pointwise lifting of pure instantaneous JAX function transformations (`vmap`,
`grad`, `value_and_grad`, or arbitrary transforms via `lift_transform`),
explicit PyTree stream packing/unpacking (`pack_stream`, `unpack_stream`),
structural stream batching (`batch_streams`), and non-destructive mixed-precision
graph rewriting (`rewrite_dtype`).

## Overview & Role

`psyre.jax.transforms` lifts pure JAX function transformations **pointwise**
onto dynamic and static Psyre `Stream`s without Stage-1 `Jaxpr` tracing or
rewriting stateful/clocked Psyre primitives. Every public symbol is re-exported
from [`psyre.jax`](jax.md).

```python
import jax.numpy as jnp
from psyre import Scheduler, Stream, fby
from psyre import jax as srjax

def sgd_demo():
  loss_and_grad = srjax.value_and_grad(lambda w, x: jnp.sum((w * x - 1.0) ** 2))
  x = Stream([jnp.array([1.0, 2.0]), jnp.array([1.0, 2.0])])
  w = fby(jnp.zeros((2,)), lambda: w - 0.1 * g)
  loss_s, g = loss_and_grad(w, x)
  return loss_s

losses = Scheduler.run(sgd_demo, horizon=2)
```

## Design & Key Invariants

### Uniform Pointwise Lifting (`lift_transform`)

Every pointwise transform (`vmap`, `grad`, `value_and_grad`, or user-supplied
`jax.jacfwd`/`jax.jacrev`/`jax.hessian`/`jax.remat`) delegates to one shared
`lift_transform(jax_transform, fn, ...)`:

- **Validation & unwrapping**: Rejects non-callables, `Thunk`, stateful
  Psyre nodes (`@psyre_sequ`), host `numpy` callables, and (when
  `require_pure=True`) impure wrappers with `TypeError`. Unwraps lifted wrappers
  via `unwrap_inst_func`.
- **Stage-1 isolation**: Wraps `raw_fn` so any active `GraphBuilder` is
  temporarily cleared while JAX traces or evaluates `raw_fn`, preventing pure
  JAX transforms from mutating an enclosing graph.
- **Single wrap-time transform & `CombCallPlan` reuse**: Applies `jax_transform`
  once at decoration time and delegates to `ops.lift_with_nout_spec`. Because
  `CombCallPlan` reconstructs full argument PyTrees (mixing `Stream` tick values
  and static/batched literals) before invoking the transformed function, `vmap`,
  `grad`, `value_and_grad`, and lazy `jit` compose freely via `unwrap_inst_func`
  with full `optimize_graph` CSE deduplication.
- **Uniform dynamic & static `Stream` semantics**: Zero-stream calls execute
  eagerly and return raw JAX values; both dynamic and static `Stream`s
  (`Stream.constant`, `Stream.periodic`) emit pure JAX-tagged combinational
  nodes (no eager Stage-1 JAX execution).

### One-Stream Payload Discipline (`pack_stream` / `unpack_stream`)

Each transformed call emits a single JAX-tagged node whose output stays a single
`Stream` carrying its PyTree payload (aside from top-level tuple `nout`, such as
`nout=2` for `value_and_grad` and `grad(..., has_aux=True)`):

- `pack_stream(tree)` validates that no leaf is an unregistered `jax.tree_util`
  PyTree (including purely static and zero-leaf ones; custom classes must be
  bridged via [`register_jax_pytree`](jax.md#pytree-bridging-register_jax_pytree)
  matching `psyre.jax.lift`), returns `tree` unchanged when it has no dynamic
  leaves, and otherwise delegates to core
  [`psyre.pack_stream`](common_primitives.md).
- `unpack_stream(stream, spec)` projects a `Stream` (or eager value) carrying
  an `n`-tuple (`spec: int`, verifying `len == spec` on eager calls) or a
  PyTree (`spec: PyTreeSpec`, `PyTreeDef`, or example tree), delegating dynamic
  calls to core [`psyre.unpack_stream`](common_primitives.md). Matching core
  `PyTreeSpec`, `None` is treated as a leaf (a `PyTreeDef` containing `None` or
  an unregistered JAX PyTree in either a `PyTreeDef` or an example-tree spec
  raises `TypeError` on both eager and dynamic calls). Both `pack_stream` and
  `unpack_stream` fuse under [`fuse_jit_islands`](jax_jit.md) when their inputs
  are provably JAX-compatible.

For stateful, cyclic, or clocked Psyre subgraphs (`fby`, `match`, `automaton`,
`reset`), use structural Stage-1 [`batch_streams`](#public-api-reference).

### Non-Destructive Mixed-Precision Casting (`rewrite_dtype`)

`rewrite_dtype` clones a finalized `Graph` via `graph.clone_streams()` (leaving
the original untouched) and wraps matching stateless combinational nodes to cast
floating inputs to `target_dtype`:

- Matches JAX-tagged nodes (and optionally built-in `Stream` ops when
  `include_stream_ops=True`), filtered by `ops` and/or `primitives`.
- Casts all floating arrays/scalars and Python `float`s when `source_dtype is
  None`, or only exact `jnp.dtype(source_dtype)` matches when set (skipping
  `'dtype'` and `'preferred_element_type'` kwargs).
- Optionally injects `preferred_element_type` on `dot_general`,
  `conv_general_dilated`, and `matmul` when not already specified.
- Preserves `pure`, `_psyre_jax_backend`, and `_psyre_jax_primitive` metadata.

## Public API Reference

All symbols below are re-exported from `psyre.jax`.

- `BatchError(ValueError)`: Raised when `batch_streams` receives mismatched
  `in_axes`.
- `stack_streams(*streams, axis=0, name='') -> Stream`
- `unstack_stream(stream, size, *, axis=0, name='') -> tuple[Stream, ...]`
- `batch_streams(fn, *streams, size, in_axes=0, out_axis=0, name='') -> Any`
- `pack_stream(tree, *, name='') -> Any`
- `unpack_stream(stream, spec, *, name='') -> Any`
- `field(stream, attr, *, name='') -> Any`: Pure JAX-tagged projection reading
  attribute/field `attr` from a `HiType` or struct `Stream`.
- `unpack_struct(stream, fields, *, name='') -> tuple[Any, ...]`: Projects
  multiple named fields from a `HiType` or struct `Stream`.
- `lift_transform(jax_transform, fn, *t_args, name='', nout=None, require_pure=True, inherit_nout=True, **t_kwargs) -> Callable[..., Any]`
- `vmap(fn, in_axes=0, out_axes=0, *, axis_name=None, axis_size=None, spmd_axis_name=None, nout=None, name='') -> Callable[..., Any]`
- `grad(fun, argnums=0, has_aux=False, holomorphic=False, allow_int=False, *, nout=None, name='') -> Callable[..., Any]`
- `value_and_grad(fun, argnums=0, has_aux=False, holomorphic=False, allow_int=False, *, nout=None, name='') -> Callable[..., Any]`
- `rewrite_dtype(graph, *, target_dtype, source_dtype=None, ops=None, primitives=None, preferred_element_type=None, include_stream_ops=False) -> Graph`
- `rewrite_types(graph, converter, *, ops=None, primitives=None,`
  `include_stream_ops=False) -> Graph`: Non-destructively applies `converter` to
  matching node leaves (generalizing `rewrite_dtype` to custom `HiType`
  conversions).

## See Also

- [`psyre.jax`](jax.md) — `register_jax_pytree`, `get_primitive`, `is_jax_step_func`
- [`psyre.jax.lax`](jax_lax.md) — Canonical `Primitive` metadata for `rewrite_dtype`
- [`psyre.jax.jit`](jax_jit.md) — Fusing transformed/grad/vmapped graphs into `jax.jit` islands
