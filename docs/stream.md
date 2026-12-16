# `psyre.stream`

Pure Stage-1 `Stream` IR handles with built-in pointwise operators and NumPy
NEP-13/NEP-18 auto-lifting, plus Stage-2 per-session `SlotChannel` storage
(dense sliding-window eviction and sparse out-of-order tables) and unified
`StreamPort` cursors.

## Overview & Role

`Stream` is Psyre's user-facing Stage-1 handle for dataflow edges and static
sequences. Stage-1 `Stream` objects carry **no mutable Stage-2 buffers**: all
runtime slot storage lives in per-session [`SlotChannel`](#slotchannel)
instances created by [`RuntimeEngine`](scott.md#runtimeengine), allowing a
single finalized [`Graph`](graph.md) to back multiple independent or concurrent
[`Scheduler`](scheduler.md) sessions safely. Per-port read/write cursors are
isolated into unified lightweight [`StreamPort`](#streamport) objects shared
across both `Domain.KAHN` and `Domain.SCOTT`.

> **Reference & Mutation Semantics:** Streams store payloads by reference
> without deep-copying. Mutable PyTree payloads (`list`, `dict`, `OrderedDict`,
> `bytearray`, writable `np.ndarray`, and custom mutable PyTrees implementing
> `__setitem__`) may be updated via `stream[key] = value` (wrapped in
> `@psyre_sequ`); semantics are determined by the dataflow schedule (with
> cycle-boundary synchronization under `Timing.SYNC`) and are undefined when
> multiple `__setitem__` nodes race within a single clock cycle. Under
> `Domain.SCOTT`, mutations across suspended ticks are undefined (see
> [`scott`](scott.md)).

## Design & Key Invariants

### Dynamic vs. Static Streams & Reset Scoping

- **Dynamic stream (`Stream()`, `static=False`)**: Produced by at most one
  Stage-1 `Node` (single assignment) or supplied as an external channel.
- **Static stream (`Stream(val)`, `Stream.periodic(...)`, `Stream.once(k)`,
  `Stream.constant(val)`)**: Backed by an immutable
  [`StaticSequence`](static_stream.md#staticsequence). Unpinned static streams
  are **uniformly clock-polymorphic (`∀ ?a. ?a`)**—both 1-periodic constants and
  multi-element periodic sequences instantiate at each consumer's clock.
- **No variadic `Stream(a, b)`**: `Stream` accepts `(value=UNSET, *, name='',
  period=UNSET, clock=UNSET)`. Multi-element sequences must be passed
  explicitly as a `list`, `StaticWord`, `StaticSequence`, or periodic clock
  word (`PeriodicWord` / `P('...')`). Passing `clock=` attaches a Stage-1
  [`with_clock`](periodic_clock.md#clock-expressions-annotations--constraints)
  annotation automatically.
- **Identity-preserving re-wrapping**: `Stream(existing_stream)` (with
  `period=UNSET`) returns `existing_stream` via `__new__`, recording any
  distinct `name` as an alias in the active `Graph`.
- **Lexical reset lowering**: When a **non-1-periodic** static `Stream` is
  freshly instantiated inside an active `with reset(r):` or `automaton`
  `state(...)` scope where at least one enclosing reset is not statically
  constant `False`, Stage 1 automatically converts it into a dynamic stream
  driven by a stateful, resettable `static_stream` node backed by a detached
  static source. When every reset in `reset_stack` is constant `False` (e.g.,
  `with reset(False):`), static polymorphism is preserved (`reset e every false
  == e`). 1-periodic constants remain node-free and reset-invariant, and
  aliasing an existing outer stream via `Stream(outer)` inside `reset(...)`
  does not reset it.

### Pointwise Operators, Indexing & Safety Guards

- `Stream` disables `__hash__` (`__hash__ = None` because `__eq__` builds a
  comparison node; internal compiler tables key by `stream.id: int`) and
  supports runtime generic typing (`Stream[T]`) via `types.GenericAlias`.
- `__bool__`, `__iter__`, and `__array__` all raise `TypeError`,
  preventing accidental Python truthiness tests, iteration, or
  `np.asarray(stream)` boxing into an object array.
- `__getitem__` is `@psyre_comb(static_literals=True)`, supporting
  both static and dynamic stream indices/slices.
- `__setitem__` is backed by a side-effect-rooted `@psyre_sequ(static_literals=True)`
  node supporting in-place item/slice assignment on all mutable PyTree payloads
  (raising `TypeError` on immutable payloads in Stage 2).
- Arithmetic (`+`, `-`, `*`, `@`, `/`, `//`, `%`, `**`, `<<`, `>>` and reflected
  variants), bitwise (`&`, `|`, `^` and reflected), comparisons (`<`, `<=`,
  `==`, `!=`, `>`, `>=`), unary (`+`, `-`, `abs`, `~`), and `max`, `min`, `sum`
  are all pure `@psyre_comb` operators (with `static_literals=True` by
  default, matching NEP-13/18, `psyre.numpy.lift`, and `psyre.jax.lift`; wrap
  sequences explicitly with `Stream([...])` to build a temporal waveform):
  - `__invert__` (`~x`) evaluates `not x` on Python `bool` payloads (avoiding
    Python's `~True == -2` integer quirk) and bitwise `~x` otherwise.
  - `Stream.sum(self, *rest)` folds left with `operator.add` starting from
    `self` (no `int(0)` seed, preserving array dtypes and custom objects).

### NumPy NEP-13 & NEP-18 Auto-Lifting

Without importing `numpy`, `Stream` implements `__array_priority__ = 1000`,
`__array_ufunc__` (NEP-13), and `__array_function__` (NEP-18):

- Rejects mutating APIs (`.at`, `MUTATING_NUMPY_FUNCS`, and non-null `out=`)
  with `TypeError`.
- Defers (`NotImplemented`) when another operand is a `LazyThunk` implementing
  the same protocol (so [`psyre.equations.Thunk`](equations.md#thunk) can defer
  forward references cleanly).
- Unpacks multi-output ufuncs (`ufunc_nout(ufunc, method) > 1`, e.g., `divmod`,
  `modf`, `frexp`) into tuples of projected `Stream`s.
- Marks ufuncs `pure=True` and array functions `pure=is_pure_numpy_func(func)`;
  CSE deduplicates matching lifted nodes via
  [`common.same_step_func`](common.md#node-decorators--cache-free-structural-cse-same_step_func)
  without closure caches.

### Stage-2 Storage (`SlotChannel`) & Sliding-Window Eviction

During Stage-2 execution, each dynamic `Stream` is backed by a per-session
`SlotChannel` owned by [`RuntimeEngine`](scott.md#runtimeengine):

- **Two storage modes**:
  - *Dense mode (`sparse=False`, `Domain.KAHN`)*: Stores logical slots
    `[_seq_base + _head, _seq_base + len(_seq))` (`pushed_count == _seq_base +
    len(_seq)`), enforces in-order pushes (`index == pushed_count`), and
    supports Tier-2 sliding-window eviction.
  - *Sparse mode (`sparse=True`, `Domain.SCOTT`)*: Stores single-assignment
    slots in a `dict[int, Any]` (`slots`), accepts writes at any non-negative
    index in any order, and rejects duplicate writes
    (`RuntimeError('Slot <k> of <stream> filled twice.')`).
- **Fill notification & validation**: `push(value, index)` rejects static
  streams (`RuntimeError`), `Bottom` (`TypeError`), and callables/thunks/nested
  streams (`TypeError`), then notifies `on_fill(stream, index, value)` so
  `RuntimeEngine` immediately wakes waiting computations without an event loop.
- **Sliding-window slot eviction (`configure_eviction`)**: Under `Domain.KAHN`
  (when `retain_all=False`), unrequested intermediate dynamic streams register
  all monotonic `StreamPort` readers so consumed slots are reclaimed online in
  amortized `O(1)` time (compacting `del _seq[:rel]` with hysteresis once
  `rel >= 64` and `rel * 2 >= len(_seq)`), persisting across incremental
  `resume()` calls:
  - *Zero readers or already-skipped single reader*: `push()` drops values
    immediately without appending.
  - *Single monotonic `StreamPort` reader*: `StreamPort.try_pull_ready()` and
    `skip()` evict inline on every read.
  - *Multi-reader streams*: `push()` runs strided watermark sweeps every
    `min(max(8, 2 * num_readers), 64)` ticks across registered `StreamPort`
    readers.
- **Cursor discipline (`StreamPort`)**:
  - `skip()` advances `index` unconditionally (discarded active ticks).
  - `skip_absent()` advances `index` **only on dynamic streams**, leaving static
    stream cursors untouched across `Absent` ticks so clock-polymorphic static
    streams advance strictly on active ticks.

## Public API Reference

### `Stream`

Re-exported from top-level `psyre`. Pure Stage-1 handle with no mutable
Stage-2 runtime buffers.

```python
class Stream:
    id: int
    name: str
    static: bool
    static_sequence: StaticSequence | None

    def __init__(
        self,
        value: Any = UNSET,
        *,
        name: str = '',
        period: Any = UNSET,
        clock: Any = UNSET,
    ) -> None
```

- **Class constructors**:
  - `Stream.constant(value: Any, *, name: str = '') -> Stream`: Wraps any
    non-`Stream` first-order value verbatim as a 1-periodic constant without
    unpacking `list` or `StaticWord` (`TypeError` on `Stream`).
  - `Stream.periodic(prefix: Any, period: Any, name: str = '') -> Stream`:
    Constructs an eventually periodic static stream `u(v)*`.
  - `Stream.once(k: int, *, name: str = '') -> Stream`: `O(1)` symbolic boolean
    impulse stream (`True` at active tick `k >= 0`, `False` elsewhere; becomes a
    resettable `static_stream` node inside `with reset(...)`).
  - `Stream.on_base(value: Any, *, name: str = '') -> Stream`: Anchors a static
    sequence or literal onto `BASE_CLOCK` (`base`) via `when(Stream(True), ...)`
    so `match` and `automaton` arms sample global base ticks instead of pausing
    the static cursor on inactive ticks.
  - `Stream.random(**kwargs: Any) -> Stream`: Delegates to
    [`psyre.math.random_stream`](math.md#random_stream).
- **Properties & static accessors**: `prefix`, `period`, `is_one_periodic`,
  `const_value`, `static_value_at(index: int) -> Any`,
  `trace(horizon: int, *, pad_bottom: bool = False) -> list[Any]` (for static
  streams; `pad_bottom` is accepted for compatibility; dynamic traces live on
  per-session `SlotChannel`s).
- **Operators & combinators**: `__getitem__`, `__setitem__`,
  arithmetic/bitwise/comparison/unary dunders, `max(stream, *rest)`,
  `min(stream, *rest)`, `sum(*rest)`, `__array_ufunc__`, `__array_function__`.

### `SlotChannel`

```python
class SlotChannel:
    stream: Stream

    def __init__(
        self,
        stream: Stream,
        *,
        sparse: bool = False,
        on_fill: Callable[[Stream, int, Any], None] | None = None,
    ) -> None
```

Per-session Stage-2 slot buffer owned by `RuntimeEngine` (rejects static
streams with `RuntimeError`):

- **Properties**: `slots -> dict[int, Any]`, `pushed_count -> int`,
  `filled_prefix -> int`, `buffered_len -> int`.
- **Methods**:
  - `push(value: Any, index: int) -> None`
  - `trace(horizon: int, *, pad_bottom: bool = False, elide_trailing: bool = False) -> list[Any]`
  - `configure_eviction(readers: list[Any]) -> None`.

### `StreamPort`

```python
class StreamPort:
    stream: Stream
    index: int

    def __init__(
        self,
        stream: Stream,
        channel: SlotChannel | None = None,
        index: int = 0,
    ) -> None
```

Unified slotted (`__slots__ = ('stream', '_channel', 'index')`) Stage-2
per-port read/write cursor shared across both `Domain.KAHN` and `Domain.SCOTT`
(dynamic streams require a non-`None` `SlotChannel`):

- `try_pull_ready() -> Any`: Synchronous non-blocking fast path reading from
  static sequence or `SlotChannel` (evicting inline on single-reader dense
  channels), returning `UNREADY` when unfilled.
- `push(value: Any) -> None`: Pushes `value` into `_channel` at `index` and
  advances `index`.
- `skip() -> None`: Advances `index` unconditionally after validating a
  non-negative index (discarded active tick).
- `skip_absent() -> None`: Advances `index` only for dynamic streams.

### Functions

- `same_stream_or_const(a: Stream, b: Stream) -> bool`: Returns `True` if
  `a is b` or both are 1-periodic static streams with equal constants
  (`same_const_value`).
- `resolve_stream(stream_or_thunk: Any) -> Stream` *(re-exported from `psyre`)*:
  Forces a single `LazyThunk` or zero-arg function step via `force_thunk`
  (requiring the result to be a `Stream`, else `TypeError`), or wraps a literal
  via `Stream(...)`.

## See Also

- [`psyre.static_stream`](static_stream.md) — `StaticWord`, `StaticSequence`, and `static_stream`
- [`psyre.scheduler`](scheduler.md) — Resumable Stage-2 scheduling and eviction wiring
- [`psyre.scott`](scott.md#runtimeengine) — Unified `RuntimeEngine` owning per-session `SlotChannel`s
- [`psyre.trace`](trace.md) — Post-run trace inspection predicates
