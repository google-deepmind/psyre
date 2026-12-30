# `psyre.jax` & `psyre.jax.ops` *(Optional)*

Optional JAX stream-lifting package (`pip install "psyre[jax]"`, requiring
`jax>=0.12.2` and `numpy>=2.2.0`) providing
lifted JAX namespaces (`jnp`, `lax`, `nn`, `random`, `scipy`), JAX backend and
`Primitive` metadata tagging, explicit host/device converters, PyTree bridging,
and unified exports for transformations and XLA JIT compilation.

## Overview & Role

`psyre.jax` brings JAX arrays, pure operations, lifting-time transformations,
and XLA compilation to Psyre without adding a hard `jax` or `numpy` dependency
to core `psyre`. Importing `psyre.jax` without JAX installed raises an
actionable `ImportError` pointing to `pip install "psyre[jax]"`.

The package is organized into five focused implementation modules re-exported
from `psyre.jax`:

- **`psyre.jax.ops`** *(documented on this page)*: Core JAX lifting engine
  (`lift`, `make_jax_namespace`), backend/primitive metadata (`get_primitive`,
  `is_jax_step_func`), explicit boundary adapters (`to_jax`, `to_numpy`),
  `register_jax_pytree`, and lifted namespaces `numpy` (`jnp`), `nn`, `random`,
  and `scipy`.
- **[`psyre.jax.hijax`](jax_hijax.md)**: Generic HiJAX (`HiType` / `HiPrim`)
  predicates, `HiTypeAdapter` hooks, host synchronization, and stream interop.
- **[`psyre.jax.lax`](jax_lax.md)**: Lifted `jax.lax` and `jax.lax.linalg` with
  auto-discovered canonical JAX `Primitive` metadata, higher-order intra-tick
  control flow, and multi-output unpacking.
- **[`psyre.jax.transforms`](jax_transforms.md)**: Pointwise lifting-time
  transformations without Stage-1 `Jaxpr` tracing (`lift_transform`, `vmap`,
  `grad`, `value_and_grad`, `pack_stream`, `unpack_stream`, `field`,
  `unpack_struct`, `stack_streams`, `unstack_stream`, `batch_streams`,
  `rewrite_dtype`, and `rewrite_types`).
- **[`psyre.jax.jit`](jax_jit.md)**: Lazy `jax.jit` lifting and maximal
  same-clock convex island fusion (`fuse_jit_islands`, `jit_graph`).

```python
import jax.numpy as jnp
from psyre import Scheduler, Stream, fby
from psyre import jax as srjax

def ema_step():
  x = Stream([jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0]), jnp.array([5.0, 6.0])])
  avg = fby(srjax.jnp.zeros((2,)), lambda: 0.5 * avg + 0.5 * x)
  return srjax.jnp.tanh(avg)

traces = Scheduler.run(ema_step, horizon=3)
```

### Temporal (Psyre Clocks) vs. Spatial (JAX/NumPy Axes)

| Dimension | Mechanism | Example |
|---|---|---|
| **Temporal (across ticks)** | Psyre `Stream`, clocks (`base` / `clock(c)`), `fby`, `when`, `merge`, `match`, `automaton`, `reset` | Sparse expert dispatch (`when(c_k, x)`), recurrent state (`fby(w0, lambda: w_next)`), mode switches |
| **Spatial (within one tick)** | JAX / NumPy array axes, `srjax.vmap`, `srjax.jnp.*`, `srlax.*` | Batched matrix multiply, intra-tick `srlax.scan`, `srjax.value_and_grad` over parameters |
| **Bridge (streams ↔ batch axis)** | `stack_streams`, `unstack_stream`, `batch_streams`, `pack_stream`, `unpack_stream` | Structural lane expansion across heterogeneous stateful/clocked subgraphs |

## Design & Key Invariants (`psyre.jax.ops`)

### Backend & `Primitive` Metadata Tagging

- `PRIMITIVE_TYPE = type(jax.lax.add_p)` discovers JAX's `Primitive` type via
  public `jax.lax` without depending on internal `jax.extend` APIs.
- `make_jax_step_func` stamps `_psyre_jax_backend = True` and optional
  `_psyre_jax_primitive` onto combinational `step_func` closures.
- Because [`common.same_step_func`](common.md#node-decorators--cache-free-structural-cse-same_step_func)
  compares all `__dict__` metadata tags strictly by identity, `optimize_graph`
  CSE never merges JAX-tagged nodes with host NumPy/Python nodes or nodes with
  different `Primitive` tags.
- `get_primitive(obj)` and `is_jax_step_func(obj)` work uniformly on `Node`s,
  lifted wrappers, and `step_func` closures.

### Purity Inference & Metadata Inheritance

- `lift` defaults to `pure=None` (matching [`psyre.numpy.lift`](numpy.md#lift)):
  re-lifting an already-lifted wrapper inherits its purity; deterministic
  non-I/O `jax.*` functions (including explicit-key `jax.random`) default to
  `pure=True`; uninitialized allocation ops (`jnp.empty`, `jnp.empty_like`,
  `lax.empty`) and arbitrary non-JAX user callables default to `pure=False`
  unless the caller passes `pure=True`.
- Zero dynamic inputs execute eagerly and return plain JAX arrays/scalars,
  preserving clock polymorphism for constants (`srjax.jnp.zeros`, `srlax.iota`)
  inside `match` and `automaton` arms.
- Re-lifting an already-lifted wrapper inherits its `primitive`, `nout_spec`,
  and unions `_psyre_static_argnums` / `_psyre_static_argnames`.
- `psyre.jax` always emits via `partition_comb_args` and `emit_comb_node` (no
  NEP-13/NEP-18 deferral, unlike `psyre.numpy` which defers NEP-18 `Thunk`s
  such as equation forward references via `__array_function__`).

### Impure Op, `out=`, and Coercion Guards

- Impure/IO APIs (`breakpoint`, `callback`, `io_callback`, `print`, plus
  `jax.debug.*` callbacks, `jax.experimental.io_callback`, and host I/O
  functions `jnp.fromfile`/`load`/`save`/`savez` matched by object identity)
  are rejected unconditionally with `TypeError`.
- Non-null `out=` kwargs on JAX functions are rejected (`TypeError`), while
  null `out=None` is stripped.
- `jnp.array`, `jnp.asarray`, and `jnp.asanyarray` run eagerly on non-streams
  and raise `TypeError` when given dynamic `Stream`s, directing callers to
  `to_jax(...)` or `stack_streams(...)`.

### Host/Device Boundary Adapters (`to_jax` vs. `to_numpy`)

Both adapters run eagerly on non-streams and LRU-cache per-`dtype` step
functions (`maxsize=64`) for CSE, with one deliberate tagging difference:

- **`to_jax`** uses `make_jax_step_func` (JAX-tagged), so it fuses cleanly into
  downstream [`jax.jit`](jax_jit.md) islands.
- **`to_numpy`** uses plain `make_comb_step_func` (intentionally **not**
  JAX-tagged), cleanly terminating [`fuse_jit_islands`](jax_jit.md#convex-same-clock-island-fusion-fuse_jit_islands-jit_graph)
  at host NumPy boundaries.

### PyTree Bridging (`register_jax_pytree`)

`register_jax_pytree(node_type)` bridges any class registered with
`jax.tree_util` into [`psyre.payload.register_pytree_node`](payload.md#pytree-registration--call-plans)
so custom dataclasses and containers pass seamlessly through `@psyre_comb`,
`CombCallPlan`, `psyre.jax.vmap`, and `psyre.jax.jit`. Built-in `(tuple, list,
dict)` are no-ops. If an unregistered class is flattened at call time (where
`jax.tree_util.tree_flatten` treats it as an opaque 1-leaf self-reference), the
bridge raises `TypeError` instead of recursing infinitely.

## Public API Reference

### `psyre.jax` Package Exports (`__all__`)

- **From `psyre.jax.ops`**: `get_primitive`, `is_jax_step_func`, `lift`,
  `make_hijax_namespace`, `numpy` (and alias `jnp`), `nn`, `random`, `scipy`,
  `register_jax_pytree`, `to_jax`, `to_numpy`.
- **From [`psyre.lifting`](lifting.md)**: `LiftedNamespace`.
- **From [`psyre.jax.hijax`](jax_hijax.md)**: `hijax` submodule,
  `HiTypeAdapter`, `is_hitype`, `is_hiprim`, `is_hival`,
  `register_hitype_adapter`, `unregister_hitype_adapter`, `get_hitype_adapter`,
  `to_host`, `block_until_ready`.
- **From [`psyre.jax.lax`](jax_lax.md)**: `lax` submodule.
- **From [`psyre.jax.transforms`](jax_transforms.md)**: `BatchError`,
  `lift_transform`, `vmap`, `grad`, `value_and_grad`, `pack_stream`,
  `unpack_stream`, `field`, `unpack_struct`, `stack_streams`, `unstack_stream`,
  `batch_streams`, `rewrite_dtype`, `rewrite_types`.
- **From [`psyre.jax.jit`](jax_jit.md)**: `JitIslandInfo`, `jit`,
  `fuse_jit_islands`, `jit_graph`.

### `psyre.jax.ops` Symbols

- **Constants**: `BACKEND_ATTR = '_psyre_jax_backend'`,
  `PRIMITIVE_ATTR = '_psyre_jax_primitive'`, `PRIMITIVE_TYPE: type[Any]`.
- **Namespaces**:
  - `numpy` / `jnp`: `LiftedNamespace` over `jax.numpy` with elementwise
    multi-output unpacking (`divmod`, `frexp`, `modf`) and submodules `linalg`
    (`ARRAY_LINALG_NOUT`) and `fft`.
  - `nn`: `LiftedNamespace` over `jax.nn`.
  - `random`: `LiftedNamespace` over `jax.random`.
  - `scipy`: `LiftedNamespace` over `jax.scipy`.
- **Functions**:
  - `get_primitive(obj: Any) -> Any`: Returns attached JAX `Primitive` or `None`.
  - `is_jax_step_func(obj: Any) -> bool`: True if `obj` (a `Node`, wrapper, or
    `step_func`) is JAX-tagged.
  - `lift(fn, *, pure=None, nout=None, static_argnums=(), static_argnames=(),
    static_literals=True, primitive=None, name='') -> Callable[..., Any]`:
    Lifts a JAX/Python callable onto Psyre `Stream`s (`pure=None` inherits
    wrapper purity, `True` for deterministic non-I/O `jax.*`, `False` for
    unknown user callables).
  - `to_jax(value: Any, *, dtype: Any = None, name: str = '') -> Any`:
    Converts a `Stream` (or eager value) to a JAX array via `jnp.asarray`.
  - `to_numpy(value: Any, *, dtype: Any = None, name: str = '') -> Any`:
    Converts a `Stream` (or eager value) to a host NumPy array via `np.asarray`.
  - `register_jax_pytree(node_type: type[Any]) -> type[Any]`: Decorator-friendly
    bridge registering a `jax.tree_util` PyTree class with `psyre.payload`.
  - Shared internal/extension helpers on `psyre.jax.ops`:
    `lift_with_nout_spec`, `make_jax_step_func`, `make_jax_namespace`,
    `attach_wrapper_meta`, `read_wrapper_nout_spec`, `is_impure_jax_op`,
    `isolate_stage1`, `unwrap_jax_fn`.

## See Also

- [`psyre.jax.lax`](jax_lax.md) — Lifted `jax.lax` & `jax.lax.linalg` primitives
- [`psyre.jax.transforms`](jax_transforms.md) — `vmap`, `grad`, `value_and_grad`, `batch_streams`, `rewrite_dtype`
- [`psyre.jax.jit`](jax_jit.md) — Lazy `jit` and convex same-clock island fusion
- [`psyre.numpy`](numpy.md) — Standalone NumPy lifting
- `psyre.jax.examples.cnn_mnist_eager` and `psyre.jax.examples.cnn_mnist_jit` (sharing `psyre.jax.examples.cnn_mnist`) — Eager and XLA JIT-compiled MNIST CNN training examples using `value_and_grad`
