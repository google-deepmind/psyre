# `psyre.common_primitives`

Semantics-independent pure combinational and PyTree-packing stream primitives
shared verbatim between [`psyre.sync_primitives`](sync_primitives.md)
(`Semantics.SYNC`) and [`psyre.kahn_primitives`](kahn_primitives.md)
(`Semantics.KAHN`).

## Overview & Role

All 8 primitives in `psyre.common_primitives` are stateless, length-preserving
`@psyre_comb(pure=True)` (or PyTree projection) operators whose Stage-2 behavior
is identical under both synchronous and Kahn Process Network execution. Both
semantics modules re-export them directly, and top-level `psyre` exposes them
through its dynamic primitive dispatchers with attached `inspect.Signature`
metadata.

## Design & Key Invariants

- **Fixed positional `node.inputs` arity with `static_literals=True`
  semantics**: `ifthenelse`, `is_`, `is_not`, `to_float`, `to_int`, and
  `to_bool` use `prepare=wrap_const_literals` (`Stream.constant` for pure
  non-stream/non-thunk literals) so bare `list` and `StaticWord` arguments are
  treated as scalar constants (matching `@psyre_comb`'s default
  `static_literals=True`) while keeping fixed positional `node.inputs` arity for
  inline fast paths, algebraic simplifications, and downstream IR consumers.
- **Boolean and scalar-return classification**: `is_`, `is_not`, `to_float`,
  `to_int`, and `to_bool` are tagged via `mark_builtin_scalar_op`, and
  [`Graph.is_bool_stream`](graph.md) recognizes `is_`, `is_not`, and `to_bool`
  as guaranteed Python `bool` streams for clock-selector unwrapping.
- **Identity-sensitive CSE**: [`optimize_graph`](optimization.md) compares
  1-periodic constant operands of `is_` and `is_not` by object identity (`is`)
  rather than value equality (`==`), preventing unsound merging of equal-value
  distinct objects.
- **JAX JIT island fusion**: [`fuse_jit_islands`](jax_jit.md#convex-same-clock-island-fusion-fuse_jit_islands-jit_graph)
  treats scalar control/identity/cast primitives (`ifthenelse`, `is_`, `is_not`,
  `to_bool`, `to_float`, `to_int`) as island boundaries, while fusing core
  `pack_stream`, `unpack_stream`, and their static integer projections when
  connected to JAX-tagged nodes.

## Public API Reference

All 8 functions below are exported in `psyre.common_primitives.__all__` and
re-exported from `psyre`, `psyre.sync_primitives`, and `psyre.kahn_primitives`:

- `ifthenelse(c, t, f) -> Stream`: Same-clock strictly scalar conditional
  (`t if c else f`). For elementwise array selection, use `np.where`,
  `srjax.jnp.where`, or `srlax.select`.
- `is_(a, b) -> Stream`: Pointwise object-identity test (`a is b`).
- `is_not(a, b) -> Stream`: Pointwise negated object-identity test
  (`a is not b`).
- `to_float(x) -> Stream`: Pointwise conversion to Python `float` (`float(x)`).
- `to_int(x) -> Stream`: Pointwise conversion to Python `int` (`int(x)`).
- `to_bool(x) -> Stream`: Pointwise conversion to Python `bool` (`bool(x)`).
- `pack_stream(tree) -> Stream`: Packs a tuple or registered PyTree of `Stream`s
  (with `static_literals=True`) into a single `Stream`.
- `unpack_stream(stream, spec, *, name='') -> Any`: Unpacks a `Stream` carrying
  a tuple or PyTree into projected `Stream`s matching `spec`:
  - Positive non-`bool` `int` `spec`: returns an `spec`-tuple of indexed
    projections (`name=f'{name}[{i}]'` when `name` is given).
  - [`PyTreeSpec`](payload.md#pytree-registration--call-plans) or example
    PyTree: flattens up to `spec`, validates `stream` via `resolve_stream`, and
    unflattens projected leaf `Stream`s (returning an empty reconstructed tree
    when `num_leaves == 0`).

## See Also

- [`psyre.sync_primitives`](sync_primitives.md) and [`psyre.kahn_primitives`](kahn_primitives.md) — Semantics-specific primitive kernels
- [`psyre.jax.transforms`](jax_transforms.md) — JAX-tagged `pack_stream` / `unpack_stream`
- [`psyre.payload`](payload.md#pytree-registration--call-plans) — `PyTreeSpec` and `compile_pytree_spec`
