# `psyre.jax.hijax` *(Optional)*

Generic HiJAX (`jax.experimental.hijax`) interoperability for custom and
composite array data types on Psyre `Stream`s.

## Overview & Role

`psyre.jax.hijax` (all public symbols re-exported from [`psyre.jax`](jax.md))
enables Psyre `Stream`s, lifting-time transforms, and XLA JIT island fusion to
carry arbitrary `HiType` values (such as block-floating-point tensors,
quantized arrays, and bit-packed composite records) without hard-requiring
`jax.experimental.hijax` or touching private `jax._src` internals:

- **Soft-imported feature gate (`HAS_HIJAX`)**: Older JAX installations without
  `jax.experimental.hijax` or `jax.typeof` continue to work unchanged with
  `HAS_HIJAX = False`.
- **Core payload safety**: Registers `is_hival` with
  [`psyre.payload.register_array_like_predicate`](payload.md) so `HiType` values
  that omit NumPy `.dtype` are still recognized as arrays by `is_array_object`,
  `exact_value_key`, and `safe_scalar_eq`.
- **`HiPrim` lifting & external namespaces**:
  [`psyre.jax.lift`](jax.md#psyrejaxops-symbols) accepts `HiPrim` instances
  directly (inferring purity from `prim.effects`) and
  `make_hijax_namespace(module)` lifts external HiJAX modules while leaving
  `HiType` / record classes untouched for annotations.
- **Full `fuse_jit_islands` fusion**: `HiType` values, static `HiType`
  constants, `field` / `unpack_struct` projections, and lifted `HiPrim` chains
  fuse into maximal same-clock `jax.jit` islands so `HiType` intermediates
  lower to standard JAX arrays inside XLA without paying Python boundary
  `lower_val`/`raise_val` overhead on every tick.
- **Extensible stream ops (`HiTypeAdapter`)**: `stack_streams`,
  `unstack_stream`, `batch_streams`, `to_jax`, `to_numpy` / `to_host`, and
  `block_until_ready` work out of the box via tracing-safe generic `HiPrim`s
  and can be customized per `HiType` hierarchy via `register_hitype_adapter`.

## Public API Reference

All symbols below are re-exported from `psyre.jax`:

- `HAS_HIJAX: bool` — True when `jax.experimental.hijax` (`HiType`, `HiPrim`)
  and `jax.typeof` are available.
- `is_hitype(obj) -> bool` — True for abstract `HiType` instances.
- `is_hiprim(obj) -> bool` — True for `HiPrim` instances.
- `is_hival(val) -> bool` — True for concrete values or tracers of a `HiType`.
- `HiTypeAdapter(stack=None, unstack=None, slice_axis=None, get_field=None, to_host=None)`
- `register_hitype_adapter(hitype_cls, ...)` /
  `unregister_hitype_adapter(hitype_cls)` / `get_hitype_adapter(aval_or_cls)`
- `to_host(val)` — Materializes a `HiType` (or plain JAX value) to host NumPy
  array(s), working around `jax.device_get` skipping atomic `HiType` leaves.
- `block_until_ready(tree)` — Synchronizes all `jax.Array`s and `HiType`
  component buffers across an arbitrary PyTree.
- `make_hijax_namespace(module, label='', *, pure=True, ...)` (from
  `psyre.jax.ops`)
- `field(stream, attr, *, name='')` /
  `unpack_struct(stream, fields, *, name='')` /
  `rewrite_types(graph, converter, ...)` (from `psyre.jax.transforms`)

## See Also

- `psyre.jax.examples.hijax_block_fp` — End-to-end `BlockFloat` and
  `PackedPacket` HiJAX reactive stream examples
- [`psyre.jax`](jax.md) — Core JAX lifting and backend boundary adapters
- [`psyre.jax.transforms`](jax_transforms.md) — `vmap`, `grad`, `value_and_grad`, `batch_streams`, `rewrite_types`
- [`psyre.jax.jit`](jax_jit.md) — Maximal same-clock convex `jax.jit` island fusion
