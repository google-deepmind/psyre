# `psyre.payload`

Dependency-free leaf module providing first-order payload enforcement,
metadata-only scalar/array inspection, NumPy immutability and purity guards,
and PyTree registration and call plans.

## Overview & Role

`psyre.payload` sits at the bottom of Psyre's dependency graph: it imports
**only Python's standard library** (zero imports of `psyre`, `numpy`, or `jax`).
Separating payload inspection and PyTree call-plan infrastructure into this leaf
module keeps core `psyre` pure Python stdlib while interoperating seamlessly
with plain Python scalars, NumPy arrays (NEP-13/NEP-18), and JAX arrays without
importing either package. Optional-backend lifting and stream-batching factories
sit directly above `psyre.payload` in [`psyre.lifting`](lifting.md).

## Design & Key Invariants

### Zero-Import & Zero-Transfer Inspection

- **Marker-attribute type checks**: `is_stream_obj`, `is_sentinel_obj`,
  `is_lazy_thunk_obj`, and `is_block_handle_obj` inspect class attributes
  (`_psyre_is_stream`, `_psyre_is_sentinel`, `_psyre_is_lazy_thunk`,
  `_psyre_is_block_handle`) on `type(value)` rather than importing `Stream` or
  calling `getattr` on instances, avoiding both circular imports and custom
  `__getattr__` side effects.
- **Metadata-only array checks**: `is_array_object` fast-rejects built-in
  scalars, streams, sentinels, thunks, NumPy scalars, enums, and standard
  containers, then checks `.shape` (must be a `tuple`) and `.dtype`
  (non-`None`) before falling back to `is_registered_array_like`. It never calls
  `repr()`, `bool()`, or `__array__()` and never triggers JAX device-to-host
  synchronization.
- **NumPy scalar detection**: `is_numpy_scalar`, `is_numpy_bool`, and
  `is_numpy_bool_array_scalar` inspect `type(value).__mro__` modules (supporting
  `np.generic` subclasses such as `ml_dtypes.bfloat16`), `ndim`, `dtype.kind`,
  and `.item` without importing `numpy`.

### Strict First-Order Payload Enforcement (`reject_callable`)

Psyre enforces a strict first-order stream discipline: streams carry values,
never callables, nested `Stream`s, `BlockHandle`s, or nested `Absent`/`Bottom`
sentinels inside containers. `reject_callable` runs an iterative, cycle-safe DFS
(`O(|visited|)`) across `tuple`, `list`, `set`, `frozenset`, `slice`, `Mapping`
(both keys and values), and registered custom PyTrees, fast-pathing top-level
sentinels and `BUILTIN_SCALAR_TYPES`.

- **Error precedence**: `LazyThunk` proxies and user callables raise `TypeError`
  immediately. When `reject_streams=True`, encountering a nested `Stream` or
  `BlockHandle` continues scanning the container so an unresolved `LazyThunk` or
  callable elsewhere in the structure still reports first before raising the
  nested-stream error.

### Exact Value Keys & Signed-Zero Safety

- `zero_sign_key(value)` uses `math.copysign(1.0, ...)` to separate `+0.0` from
  `-0.0` on `float`, `complex` (2-tuple for real and imaginary parts), and
  NumPy float/complex scalars.
- `exact_value_key(value)` returns a hashable key `(cls, value, sign_key)` that
  separates exact Python types (`True` vs `1` vs `1.0`) and signed zeros,
  recursing on `tuple`, `frozenset`, and `slice`. Returns `None` for `NaN`,
  dense arrays, streams, thunks, and unhashable/mutable containers. Shared by
  [`static_stream.same_const_value`](static_stream.md) and
  [`optimization.py`](optimization.md).
- `safe_scalar_eq(av, bv)` evaluates `av == bv` safely: skips non-0-D arrays,
  non-NumPy arrays (such as `jax.Array`), and containers enclosing streams or
  thunks; permits 0-D `np.ndarray` comparisons; catches `(TypeError, ValueError,
  RuntimeError)`; and returns `True` only when equality yields a `bool` or
  `np.bool_`.

### NumPy Immutability & Purity Guards

- `reject_numpy_inplace_ufunc` rejects ufunc `.at` and any non-null `out=`
  (`TypeError`).
- `reject_numpy_mutating_func` rejects in-place functions in
  `MUTATING_NUMPY_FUNCS` (`copyto`, `fill_diagonal`, `place`, `put`,
  `put_along_axis`, `putmask`) and non-null `out=`.
- `strip_null_out` strips validated null `out=None` or tuples of `None`
  (e.g. `out=(None, None)` from multi-output ufuncs) before building nodes.
- `is_pure_numpy_func` returns `True` only for deterministic, non-I/O,
  non-`numpy.random` NumPy functions (excluding `empty`, `empty_like`, file I/O
  loaders/savers, and `memmap`) so CSE never merges impure NumPy calls.

### PyTree Registry & `CombCallPlan`

[`@psyre_comb`](common.md#runtime-execution--decorators) and [`@psyre_sequ`](common.md#runtime-execution--decorators)
accept nested containers (`tuple`, `NamedTuple`, `list`, `Mapping`, `slice`) and
custom registered PyTrees mixing `Stream` leaves with static data:

- **Zero-overhead fast path**: When `partition_comb_args` sees flat positional
  arguments, no matching `static_argnums`, no literals under
  `static_literals=True`, and no dynamic leaves inside `kwargs`, it skips
  `CombCallPlan` allocation entirely and returns `(tuple(dyn_inputs),
  dict(kwargs))`.
- **Single-pass bottom-up template construction**: Otherwise, `partition_comb_args`
  builds a frozen `CombCallPlan` stored under `CALL_PLAN_KWARG`
  (`'_psyre_call_plan'`). Subtrees containing zero dynamic leaves remain
  verbatim without allocating `PlanNode` wrappers, and custom PyTree
  `flatten_fn` callbacks run at most once per node. Mapping keys remain static
  while values are templated. Cyclic containers enclosing a dynamic leaf raise
  `ValueError` (purely static cyclic containers pass through verbatim).
- **Stage-2 materialization**: `CombCallPlan.materialize(values)` and
  `materialize_comb_call(kwargs, values)` reconstruct `(args, kwargs)` on each
  active tick from the flat stream tick values.

## Public API Reference

### Constants & Type Aliases

- `STREAM_MARKER_ATTR = '_psyre_is_stream'`
- `SENTINEL_MARKER_ATTR = '_psyre_is_sentinel'`
- `LAZY_THUNK_MARKER_ATTR = '_psyre_is_lazy_thunk'`
- `BLOCK_HANDLE_MARKER_ATTR = '_psyre_is_block_handle'`
- `CALL_PLAN_KWARG = '_psyre_call_plan'`
- `BUILTIN_SCALAR_TYPES`: `frozenset({type(None), bool, int, float, complex, str, bytes, bytearray})`
- `NUMPY_UFUNC_METHODS`: `frozenset({'__call__', 'reduce', 'accumulate', 'reduceat', 'outer'})`
- `MUTATING_NUMPY_FUNCS`: `frozenset({'copyto', 'fill_diagonal', 'place', 'put', 'put_along_axis', 'putmask'})`
- `PyTreeFlattenFn = Callable[[Any], tuple[Sequence[Any], Any]]`
- `PyTreeUnflattenFn = Callable[[Any, Sequence[Any]], Any]`

### Predicates, Keys & Validators

- `is_stream_obj(value: Any) -> bool`
- `is_sentinel_obj(value: Any) -> bool`
- `is_lazy_thunk_obj(value: Any) -> bool`
- `is_block_handle_obj(value: Any) -> bool`
- `is_callable_target(value: Any) -> bool`: True when callable and not a
  `LazyThunk`.
- `is_dynamic_leaf(val: Any) -> bool`: True when `val` is a `Stream`,
  `LazyThunk`, or strictly zero-argument Python function.
- `is_zero_arg_function(val: Any) -> bool`: True for plain 0-arg `FunctionType`
  (rejecting `*args`, `**kwargs`, generators, coroutines, async generators).
- `is_namedtuple(value: Any) -> bool`, `is_namedtuple_type(cls: Any) -> bool`:
  Distinguishes `NamedTuple` subclasses from arbitrary `tuple` subclasses.
- `is_mutable_container(value: Any) -> bool`: Shallow check returning True for
  `list`, `set`, `Mapping` (including `MappingProxyType`), `bytearray`,
  `collections.deque`, or any type defining `__setitem__`.
- `is_from_package(obj: Any, package: str) -> bool`
- `is_numpy_bool(value: Any) -> bool`, `is_numpy_bool_array_scalar(value: Any) -> bool`,
  `is_numpy_scalar(value: Any) -> bool`, `is_array_object(value: Any) -> bool`,
  `is_nan_scalar(value: Any) -> bool`, `is_builtin_scalar_value(value: Any) -> bool`
- `register_array_like_predicate(pred: Callable[[Any], bool]) -> None`,
  `unregister_array_like_predicate(pred: Callable[[Any], bool]) -> None`,
  `is_registered_array_like(value: Any) -> bool`: Extensible hook letting
  optional backends (such as [`psyre.jax.hijax`](jax_hijax.md)) mark custom
  array-like payloads (e.g. JAX `HiType` values without `.shape`/`.dtype`) as
  opaque array leaves without adding dependencies to core `psyre`.
- `iter_streams(value: Any) -> Iterator[Any]`,
  `contains_stream(value: Any) -> bool`,
  `contains_stream_or_thunk(value: Any, seen: set[int] | None = None, *,
  include_zero_arg_fn: bool = False) -> bool`
- `zero_sign_key(value: Any) -> Any`,
  `exact_value_key(value: Any) -> Any | None`,
  `safe_scalar_eq(av: Any, bv: Any) -> bool`,
  `aux_equal(a: Any, b: Any) -> bool`
- `is_int_ge(value: Any, minimum: int) -> bool`,
  `validate_non_negative_int(k: int, op_name: str = 'value') -> int`,
  `validate_positive_int(n: int, label: str = 'value') -> int`,
  `is_int_axis(value: Any) -> bool`
- `reject_callable(value: Any, *, label: str = 'Stream value', reject_streams: bool = False) -> None`
- `ufunc_nout(ufunc: Any, method: str) -> int`,
  `reject_out_kwarg(fn_name: str, kwargs: Mapping[str, Any], *, kind: str = 'function') -> None`,
  `strip_null_out(kwargs: Mapping[str, Any]) -> dict[str, Any]`,
  `reject_numpy_inplace_ufunc(ufunc: Any, method: str, kwargs: Mapping[str, Any]) -> None`,
  `reject_numpy_mutating_func(func: Any, kwargs: Mapping[str, Any]) -> None`,
  `is_pure_numpy_func(func: Any) -> bool`

### PyTree Registration & Call Plans

- `register_pytree_node(node_type: type[Any], flatten_fn: PyTreeFlattenFn, unflatten_fn: PyTreeUnflattenFn) -> None`
  *(re-exported from top-level `psyre`)*: Registers a custom container class for
  `@psyre_comb` / `@psyre_sequ` PyTree traversal (matching `jax.tree_util`'s
  contract).
- `unregister_pytree_node(node_type: type[Any]) -> None` *(re-exported from
  top-level `psyre`)*: Removes a registered custom PyTree node type if present.
- `get_pytree_node(node_type: type[Any]) -> tuple[PyTreeFlattenFn,
  PyTreeUnflattenFn] | None`:
  Looks up registered `(flatten_fn, unflatten_fn)` for `node_type` (or `None`).
- `decompose_registered_pytree(value: Any) -> tuple[type[Any], tuple[Any, ...],
  Any, PyTreeUnflattenFn] | None`:
  Flattens `value` via the custom PyTree registry if `type(value)` is
  registered, returning `(node_type, children, aux, unflatten_fn)` or `None`.
- `decompose_container(val: Any, *, include_slice: bool = True) ->
  tuple[PyTreeUnflattenFn, Any, tuple[Any, ...]] | None`:
  Decomposes standard containers (`tuple`, `NamedTuple`, `list`, `Mapping`
  excluding `BlockHandle`, and `slice` when `include_slice=True`) and
  registered custom PyTrees into `(rebuild, aux, children)`.
- `class PyTreeSpec(template: Any, num_leaves: int)` &
  `compile_pytree_spec(example: Any) -> PyTreeSpec`: Compiles an example
  container tree into a reusable spec supporting `.flatten_up_to(value, *,
  exact=False)` and `.unflatten(leaves)` (used by
  [`psyre.common_primitives.unpack_stream`](common_primitives.md)).
- Template classes (frozen slotted dataclasses implementing
  `.materialize(values)`): `PlanNode`, `DynamicSlot(index)`,
  `ContainerTemplate(rebuild, aux, children)`, and
  `CombCallPlan(args_template, kwargs_template)` (also
  `.materialize_args(values)`).
- `iter_plan_slots(tmpl: Any) -> Iterator[int]`: Yields every
  `DynamicSlot.index` inside a `PlanNode` (`DynamicSlot` / `ContainerTemplate`)
  template tree.
- `materialize_comb_call(kwargs: Mapping[str, Any], values: Sequence[Any]) -> tuple[tuple[Any, ...], dict[str, Any]]`
- `partition_comb_args(args, kwargs, *, static_argnums=frozenset(), static_argnames=frozenset(), static_literals=False) -> tuple[tuple[Any, ...], dict[str, Any]]`
- `normalize_static_argnums(static_argnums: int | Iterable[int]) -> frozenset[int]`
- `normalize_static_argnames(static_argnames: str | Iterable[str]) -> frozenset[str]`

## See Also

- [`psyre.lifting`](lifting.md) — Shared optional-backend lifting and batching helpers
- [`psyre.common`](common.md) — `@psyre_comb`, `@psyre_sequ`, and `CombCallPlan` execution
- [`psyre.numpy`](numpy.md) and [`psyre.jax`](jax.md) — Optional backends built on `psyre.payload` and `psyre.lifting`
