# `psyre.lifting`

Stdlib-only lifting, multi-output arity, axis validation, and stream-batching
infrastructure shared by optional array backends
([`psyre.numpy`](numpy.md), [`psyre.jax`](jax.md),
[`psyre.jax.lax`](jax_lax.md), [`psyre.jax.transforms`](jax_transforms.md)).

## Overview & Role

`psyre.lifting` depends only on Python's standard library,
[`psyre.payload`](payload.md), and [`psyre.common`](common.md) (zero imports of
`numpy` or `jax`). Keeping backend-lifting helpers in their own module keeps
`psyre.payload` focused on first-order validation and `CombCallPlan` execution
while letting every array backend share identical lifting, axis, and batching
semantics without duplication.

## Design & Key Invariants

- **Lazy cached module proxy (`LiftedNamespace`)**: Wraps a Python module or
  submodule lazily on first attribute access, caching wrapped callables and
  submodules while rejecting configured attribute names with backend-specific
  guidance.
- **Argument-aware multi-output arities**: `ARRAY_LINALG_NOUT` (`eig`, `eigh`,
  `lstsq`, `qr`, `slogdet`, `svd`) pairs with `resolve_nout` to unpack
  multi-output linalg ops cleanly across NumPy and JAX (including
  `svd(compute_uv=...)` and `qr(mode=...)`).
- **Structural stream batching (`make_batch_ops`)**: Builds backend-specific
  `(stack_streams, unstack_stream, batch_streams)` operators directly on
  `common.emit_comb_node`, `common.require_builder`, and `common.push_prefix`:
  - Per-backend stack/unstack combinators are cached via `functools.cache` to
    keep Stage-1 elaboration and CSE cheap across repeated calls.
  - `stack_output_trees` reuses
    [`payload.compile_pytree_spec(..., include_slice=False)`](payload.md#pytree-registration--call-plans)
    (preserving `OrderedDict`/`MappingProxyType` and skipping `BlockHandle`
    mappings) to validate and stack matching lane output PyTrees.

## Public API Reference

- **Types & tables**:
  - `NoutSpec = int | Callable[[tuple[Any, ...], Mapping[str, Any]], int]`
  - `ARRAY_LINALG_NOUT`: `MappingProxyType` for `eig`, `eigh`, `lstsq`, `qr`,
    `slogdet`, and `svd`.
- **Arity & axis helpers**:
  - `resolve_nout(spec: NoutSpec | None, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int`
  - `read_wrapper_nout_spec(fn: Any) -> NoutSpec | None`
  - `validate_axis(axis: Any, label: str = 'axis') -> int`
  - `validate_optional_axis(axis: Any, label: str = 'axis') -> int | None`
  - `normalize_arg_axes(axes_spec: Any, num_args: int, label: str = 'in_axes', *, error_cls: type[Exception] = ValueError) -> tuple[Any, ...]`
  - `stack_output_trees(items: Sequence[Any], leaf_stack_fn: Callable[[list[Any], str], Any], *, name: str = '') -> Any`
- **Namespace & stream-batching factories**:
  - `LiftedNamespace(module, label='', *, wrap_attr, submodules=None, rejected=frozenset(), reject_message=...)`
  - `make_batch_ops(...)`: Constructs backend-parameterized `(stack_streams,
    unstack_stream, batch_streams)` from `(stack_fn, asarray_fn, moveaxis_fn)`
    plus optional `make_step_fn`, custom slicing hooks, and `error_cls`.

## See Also

- [`psyre.payload`](payload.md) — First-order payload validation, `PyTreeSpec`, and `CombCallPlan`
- [`psyre.numpy`](numpy.md) — Optional NumPy backend built on `psyre.lifting`
- [`psyre.jax`](jax.md) and [`psyre.jax.transforms`](jax_transforms.md) — Optional JAX backend built on `psyre.lifting`
