# `psyre.common_primitives`

Timing-independent Psyre stream primitives, `RingBuffer`, `buffer_step`,
shared stateful/same-clock Stage-2 kernels, and Stage-1 structural PyTree
combinators shared verbatim between [`psyre.sync_primitives`](sync_primitives.md)
(`Timing.SYNC`) and [`psyre.async_primitives`](async_primitives.md)
(`Timing.ASYNC`).

## Overview & Role

`psyre.common_primitives` is the single definition site for every Psyre
primitive whose Stage-2 implementation does not depend on whether inactive
ticks carry `Absent` tokens:

- **8 stateless `@psyre_comb` / PyTree-packing primitives**: `ifthenelse`,
  `is_`, `is_not`, `to_float`, `to_int`, `to_bool`, `pack_stream`, and
  `unpack_stream`.
- **12 shared stateful / same-clock kernels + `RingBuffer` / `buffer_step`**:
  `auto`, `switch`, `fby`, `fby_step`, `fby_step_1`, `pre`, `morph`, `current`,
  `counter`, `prefix_sum`, `scan`, `post`, `RingBuffer`, and `buffer_step`.
- **3 Stage-1 structural PyTree combinators**: `fby_pytree`, `mux_pytree`, and
  `tree_reduce`.

Both `psyre.sync_primitives` and `psyre.async_primitives` import directly from
`psyre.common_primitives` and define only their 5 timing-specific kernels
(`when`, `whennot`, `merge`, `buffer`, `shift`), keeping the two timing
modules symmetric with zero cross-dependency.

## Design & Key Invariants

### Stateless & Scalar Classification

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

### Strict Lossless `RingBuffer`

`RingBuffer(size)` backs `buffer_step` (and therefore `buffer` in both `SYNC`
and `ASYNC`):

- Initializes `slots = [Bottom] * size` with write cursor `pull_idx = 0` and
  read cursor `push_idx = 0`.
- Using `Bottom` for empty/drained slots allows `None` to be buffered safely and
  distinguishes full (`slots[pull_idx] is not Bottom`) from empty
  (`slots[push_idx] is Bottom`) in `O(1)` time without a length counter.
- `enqueue(val)` (compatibility alias `pull(val)`) rejects `Absent`/`Bottom`
  (`TypeError`) and raises `BufferError` on overflow without mutating indices or
  slots.
- `dequeue()` (compatibility alias `push()`) raises `BufferError` on underflow
  without advancing `push_idx`, and resets each popped slot back to `Bottom`.

### Shared Stateful & Same-Clock Kernels

Under `Timing.ASYNC`, streams never emit `Absent`, so every `is Absent` guard in
the shared stateful kernels is a never-taken pointer-identity check (`O(1)`):

- **`O(1)` multi-stage delays (`fby`, `pre`, `fby_step_1`, `fby_step`)**:
  `fby_step_1` pushes its held state *before* pulling `j_stream` (breaking
  instantaneous feedback cycles). `fby_step` (`n >= 2`) uses a
  run-length-encoded `absent_after: deque[int]` (`O(n)` memory, amortized
  `O(1)`/tick) matching `n` chained 1-stage delays identically across `Absent`
  ticks, `None` payloads, and resets.
- **Sample-and-hold latch (`current`)**: Static clock checking enforces
  `clk(b_stream).is_prefix_of(clk(i_stream))`. Under `Timing.ASYNC`,
  [`builder.lower_resets`](builder.md#lower_resets) lifts any strictly slower
  `i_stream` via nested complementary `merge` + presence gating before Stage-2
  execution so the shared `current` kernel sees a dense same-clock input.
- **Lookahead (`post`)**: Under `Domain.KAHN`, skips `n` active ticks once on
  the first active tick (`primed`), crosses resets monotonically, and awaits
  [`common.wait_horizon`](common.md#runtime-execution--decorators) on
  clock-polymorphic static inputs so resumable sessions advance cleanly. Under
  `Domain.SCOTT`, [`psyre.scott`](scott.md) dispatches `post` to its per-tick
  kernel.
- **Sequential accumulators (`counter`, `prefix_sum`, `scan`)**: Implemented via
  `@psyre_sequ` using out-of-place `+` so mutable payloads are never mutated in
  place.
- **Same-clock multiplexer (`switch`)**: Pulls selector and all arms via
  `pull_all`; emits `Absent` if any input is `Absent`, else emits the selected
  arm.

## Public API Reference

- **Stateless combinational & PyTree packing** *(re-exported from `psyre`,
  `psyre.sync_primitives`, and `psyre.async_primitives`)*:
  - `ifthenelse(c, t, f) -> Stream`
  - `is_(a, b) -> Stream`, `is_not(a, b) -> Stream`
  - `to_float(x) -> Stream`, `to_int(x) -> Stream`, `to_bool(x) -> Stream`
  - `pack_stream(tree) -> Stream`,
    `unpack_stream(stream, spec, *, name='') -> Any` (defers Stage-1 thunk
    resolution for integer and non-empty container specs so forward references
    in `psyre_equations()` resolve at finalization)
- **Buffer data structure & shared FIFO kernel**:
  - `class RingBuffer(size: int = 1)` with `enqueue(val)` / `dequeue() -> Any`
    (aliases `pull` / `push`) and `is_empty -> bool`
  - `buffer_step(o_stream, i_stream, i_p_stream, o_p_stream, *, size=1, ordering='legacy', emit_absent=True)`
- **Shared Stage-2 stateful & same-clock kernels** *(re-exported from
  `psyre.sync_primitives` and `psyre.async_primitives`)*:
  - `auto`, `switch`, `fby`, `fby_step`, `fby_step_1`, `pre`, `morph`,
    `current`, `counter`, `prefix_sum`, `scan`, `post`
- **Stage-1 structural PyTree combinators** *(re-exported from `psyre`)*:
  - `fby_pytree(init, next_val, *, enable=None, n=1, name='fby') -> Any`
  - `mux_pytree(cond, on_true, on_false, *, name='ifthenelse') -> Any`
  - `tree_reduce(items, op) -> Any`

## See Also

- [`psyre.sync_primitives`](sync_primitives.md) and [`psyre.async_primitives`](async_primitives.md) — The 5 timing-specific primitive kernels for `Timing.SYNC` and `Timing.ASYNC`
- [`psyre.jax.transforms`](jax_transforms.md) — JAX transformations and `pack_stream` / `unpack_stream` delegation
- [`psyre.payload`](payload.md#pytree-registration--call-plans) — `PyTreeSpec` and `compile_pytree_spec`
