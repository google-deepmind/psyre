# `psyre.numpy` *(Optional)*

Standalone optional NumPy stream-lifting package (`pip install "psyre[numpy]"`)
exposing a lazy drop-in `numpy` proxy, multi-output ufunc/linalg unpacking,
stream stacking/batching, and eager per-tick pointwise `vmap`.

## Overview & Role

`psyre.numpy` (implemented in `psyre.numpy.numpy` and re-exported from
`psyre.numpy`) lets you write NumPy computations directly over Psyre
[`Stream`](stream.md)s without adding a hard `numpy` dependency to core `psyre`:

```python
from psyre import Scheduler, Stream
from psyre import numpy as srnp

def prog():
  x = Stream([srnp.array([1.0, 2.0]), srnp.array([3.0, 4.0])])
  return srnp.sin(x) + srnp.sum(x, axis=-1, keepdims=True)

traces = Scheduler.run(prog, horizon=2)
```

Importing `psyre.numpy` when NumPy is not installed raises an actionable
`ImportError` directing to `pip install "psyre[numpy]"`. Pure-Python payload
validation and mutation/purity guards live in [`psyre.payload`](payload.md),
and shared backend lifting and batching factories (`LiftedNamespace`,
`make_batch_ops`) live in
[`psyre.lifting`](lifting.md).

## Design & Key Invariants

### Lazy Proxy & Eager Zero-Stream Constants vs. `numpy.random`

- `psyre.numpy` implements module-level PEP 562 `__getattr__` and `__dir__`
  backed by a [`LiftedNamespace`](lifting.md#public-api-reference)
  over `numpy`, alongside eager submodule proxies `linalg`, `fft`, and `random`:
  - `np.ufunc` attributes wrap in `LiftedUfunc`;
  - non-type callables wrap via `lift(attr)`;
  - submodules wrap recursively in `LiftedNamespace`;
  - classes, dtypes, and constants (e.g. `srnp.float32`, `srnp.pi`, `srnp.newaxis`)
    pass through verbatim.
- **Zero-stream eager execution**: When `partition_comb_args(...,
  static_literals=True)` finds no dynamic `Stream` or thunk inputs, pure
  functions execute **eagerly** and return plain NumPy arrays/scalars—keeping
  constants such as `srnp.zeros((2, 2))` clock-polymorphic across `match` /
  `automaton` arms.
- **Impure `numpy.random` samplers**: Bound methods of `np.random.Generator` /
  `np.random.RandomState` and `numpy.random.*` sampling functions (excluding
  setup helpers `default_rng`, `seed`, `get_state`, `set_state`,
  `get_bit_generator`, `set_bit_generator`, `spawn`) called during Stage 1 with
  zero dynamic inputs emit a 0-input stateful (`make_sequ_step_func`) stream
  node yielding a fresh draw on every tick.

### Purity Defaults, Mutation Guards & Coercion Rejection

- **Purity (`pure=None` default)**: `True` for `np.ufunc` and deterministic
  non-I/O `numpy.*` functions (`payload.is_pure_numpy_func`); `False` for
  `numpy.random` samplers, `empty`/`empty_like`, NumPy file I/O functions, and
  arbitrary non-NumPy user callables. Explicit `pure=True|False` overrides.
- **In-place mutation rejection**: `LiftedUfunc` rejects `.at` and non-null
  `out=` (`TypeError`). `lift` rejects `random.shuffle` / `rng.shuffle`
  (suggesting `permutation()`), `MUTATING_NUMPY_FUNCS` (`copyto`,
  `fill_diagonal`, `place`, `put`, `put_along_axis`, `putmask`), and non-null
  `out=` (`TypeError`), while stripping validated null `out=None` / `out=(None, ...)`.
- **Stream coercion rejection**: `srnp.array`, `srnp.asarray`, `srnp.asanyarray`,
  `srnp.asarray_chkfinite`, `srnp.ascontiguousarray`, `srnp.asfortranarray`, and
  `srnp.asmatrix` (matched by object identity) run eagerly on non-streams and
  raise `TypeError` when given dynamic `Stream`s, directing users to
  `stack_streams(...)`.

### Direct Emission, CSE Parity & Multi-Output Unpacking

- **CSE parity with bare `np.<op>`**: `LiftedUfunc` and `lift` emit directly
  through `partition_comb_args` and `emit_comb_node` for `Stream` and bare-thunk
  inputs; when a NEP-18-capable `Thunk` (such as an equation forward reference)
  is present, they invoke its `__array_function__` directly with Psyre's wrapper
  instead of re-delegating through NumPy's dispatchers. Because
  [`common.same_step_func`](common.md#node-decorators--cache-free-structural-cse-same_step_func)
  matches step functions structurally by underlying callable (including bound C
  methods such as `np.add.reduce`), `srnp.sin(x)` and `np.sin(x)` (as well as
  `srnp.sum(m, axis=0)` and `np.sum(m, axis=0)`) deduplicate under
  `optimize_graph` CSE.
- **Automatic multi-output unpacking**: Multi-output ufuncs (`divmod`, `modf`,
  `frexp`, including `.outer`) and `numpy.linalg` routines (`eig`, `eigh`,
  `lstsq`, `qr`, `slogdet`, `svd`) automatically unpack into tuples of projected
  `Stream`s whose unused outputs are pruned by DCE.

### Eager Pointwise `vmap` vs. Structural `batch_streams`

- **`vmap`**: Runs per-tick Python-loop vectorization inside a single
  combinational node (no JAX dependency, no composite Psyre subgraph rewriting).
  Stacks homogeneous output PyTrees (`tuple`, `NamedTuple`, `list`, `Mapping`,
  registered PyTrees) via `stack_output_trees`.
- **`batch_streams`**: Performs Stage-1 structural lane expansion—unstacks
  mapped stream inputs into `size` scalar lanes, instantiates `fn` per lane
  inside `push_prefix(f'{name}[{lane}]')`, and stacks matching output trees.
  Supports arbitrary stateful nodes, automata, and heterogeneous per-lane
  clocks.

## Public API Reference

All symbols below are exported in `psyre.numpy.__all__` (plus any lazily
resolved `numpy` attribute via `__getattr__` / `__dir__`).

### Classes & Submodules

- `LiftedNamespace` *(re-exported from `psyre.lifting`)*: Lazy caching module
  proxy.
- `LiftedUfunc(ufunc: np.ufunc)`: Stream-lifted proxy exposing `__call__`,
  `reduce`, `accumulate`, `reduceat`, `outer`, forwarding ufunc metadata
  (`.nin`, `.nout`, `.identity`), and rejecting `.at` and non-null `out=`.
- `linalg`, `fft`, `random`: `LiftedNamespace` proxies over `np.linalg`,
  `np.fft`, and `np.random`.

### Functions

#### `lift`

```python
def lift(
    fn: Callable[..., Any],
    *,
    pure: bool | None = None,
    nout: int | None = None,
    static_argnums: int | Iterable[int] = (),
    static_argnames: str | Iterable[str] = (),
    static_literals: bool = True,
    name: str = '',
) -> Any
```

Lifts a NumPy ufunc or callable onto Psyre `Stream`s. Returns `LiftedUfunc(fn)`
for a bare `np.ufunc` with default options; otherwise returns a wrapped callable
with inferred or explicit `pure` and `nout`.

#### `stack_streams` & `unstack_stream`

```python
def stack_streams(*streams: Any, axis: int = 0, name: str = '') -> Stream
def unstack_stream(stream: Any, size: int, *, axis: int = 0, name: str = '') -> tuple[Stream, ...]
```

Emits pure `np.stack` / axis-slice nodes (requiring an active Stage-1 builder;
step functions are LRU-cached by axis/size/index for CSE). `unstack_stream`
validates `shape[axis] == size` at Stage 2.

#### `batch_streams`

```python
def batch_streams(
    fn: Callable[..., Any],
    *streams: Any,
    size: int,
    in_axes: int | None | Sequence[int | None] = 0,
    out_axis: int | None = 0,
    name: str = '',
) -> Any
```

Structural Stage-1 lane expansion unstacking mapped inputs into `size` lanes,
evaluating `fn` per lane under `push_prefix`, and re-stacking outputs along
`out_axis` (returning a plain `tuple` of lane results if `out_axis is None` or
no lane output is dynamic).

#### `vmap`

```python
def vmap(
    fn: Callable[..., Any],
    in_axes: int | None | tuple[Any, ...] | list[Any] = 0,
    out_axes: int = 0,
    *,
    pure: bool = True,
    nout: int | None = None,
    name: str = '',
) -> Callable[..., Any]
```

Eager NumPy per-tick pointwise vectorization over batched array `Stream`s.
Validates non-zero consistent batch sizes across mapped inputs (`ValueError` on
0-D scalars, empty batch size `0`, mismatched sizes, or all-`None` `in_axes`).
`out_axes` must be a single `int`. Runs eagerly on zero-stream calls.

*(Internal module-hook helpers in `psyre.numpy.numpy`: `get_attr(name)` and
`dir_names()`.)*

## See Also

- [`psyre.payload`](payload.md) — Shared zero-dependency lifting & PyTree foundation
- [`psyre.stream`](stream.md#numpy-nep-13--nep-18-auto-lifting) — Built-in `Stream` NEP-13/NEP-18 hooks
- [`psyre.jax`](jax.md) — Optional JAX & `lax` lifting, pointwise `vmap`, `grad`, and `jit`
- `psyre.numpy.examples.cnn_mnist` — Stride-group MNIST CNN training example using `fby` parameter streams
