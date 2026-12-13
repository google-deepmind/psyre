# `psyre.sync_primitives`

Synchronous (`Semantics.SYNC`) Stage-2 primitive kernels implementing
length-preserving, `Absent`-propagating Lustre / Lucid Synchrone and bounded
lookahead stream combinators.

## Overview & Role

`psyre.sync_primitives` implements all 21 core reactive primitives under
`Semantics.SYNC` and registers itself into `psyre.common.primitives_registry`
at import time via `register_primitives(Timing.SYNC, sys.modules[__name__])`.
User code normally invokes primitives through top-level `psyre` (which
dispatches dynamically to the active `GraphBuilder`'s semantics); importing
`psyre.sync_primitives` directly is mainly needed by runtime internals or custom
extensions. Under `Domain.SCOTT`, `post` is replaced by the per-tick step
function of [`psyre.sync_scott_primitives`](sync_scott_primitives.md); every
other primitive here runs in both domains.

Under `Semantics.SYNC`, every stream carries one slot per base-clock tick up to
the execution horizon: active ticks carry present payloads and inactive subclock
ticks carry [`Absent`](common.md#sentinels-absent-bottom-none-unset-and-unready).
Static clock analysis ([`psyre.clock.check_clocks`](clock.md)) and
[`builder.lower_resets`](builder.md#lower_resets) are mandatory under
`Semantics.SYNC`, allowing every kernel here to assume all input ports and
resets satisfy their static clock invariants without ad-hoc unclocked fallback
branches.

## Design & Key Invariants

### Inactive-Tick & Reset Protocol

- Stateful async generators receive `start = yield` from [`Scheduler`](scheduler.md)
  (from the [Scott-domain engine](scott.md#start-flag-of-step-functions-with-memory)
  under `Domain.SCOTT`) on every base tick (`True`/`False` on active ticks;
  `Absent` when an enclosing reset or activation clock is inactive).
- On `start is Absent`, every stateful kernel pushes `Absent`, advances dynamic
  input ports via `StreamPort.skip_absent()` (leaving clock-polymorphic static
  stream cursors untouched), and preserves internal state unchanged.

### `O(1)` Multi-Stage Delays & Feedback Causality (`fby`, `pre`)

- `fby` and `pre` are decorated with `@psyre_loop(..., stateful=True)` and
  dispatch to a specialized single-stage `fby_step_1` when `n == 1` and a
  general sliding-window `fby_step` when `n >= 2`.
- **`fby_step_1`**: Pushes its held state *before* awaiting `pull(j_stream)`,
  breaking instantaneous feedback cycles.
- **`fby_step` (`n >= 2`)**: Replaces naive `O(n)`/tick stage shifting with an
  **amortized `O(1)`/tick** interlock queue using a run-length-encoded
  `absent_after: deque[int]` (bounding memory to `O(n)` even across arbitrarily
  long silent `Absent` runs), `init_held`, `state`, and reset fill counter
  `rem`. It defers the first `n - 1` pulls of `j_stream` so multi-stage
  feedback stays causal without letting `skip_absent()` overtake buffered
  active slots. Its observable trace matches `n` chained `fby_step_1` stages
  identically across `Absent` ticks, `None` payloads, and repeated resets.

### Sample-and-Hold Latch (`current`) Prefix Contract

- Static clock checking guarantees `clk(b_stream) == clk(default_stream) ==
  clk(o_stream)` and `clk(b_stream).is_prefix_of(clk(i_stream))`, allowing
  `i_stream` to lie on `b_stream`'s clock or any strictly slower subclock of it.
- Initializes `memory = Bottom`. On `start`, loads `default_stream` into
  `memory` (skipping `default_stream` on subsequent active ticks). When `b_val`
  is truthy, pulls `i_val` and updates `memory = i_val` only when
  `i_val is not Absent` (preserving the held value on slower subclock ticks).
  When `b_val` is falsy, pushes `memory` and skips `i_stream`.

### Strict Bounded FIFO (`buffer`)

- Stage-1 signature: `buffer(i_stream, i_p_stream, o_p_stream, size=1, *,
  name='')` returning `o_stream` (Stage-2 `@psyre_loop` kernel receives
  `(o_stream, i_stream, i_p_stream, o_p_stream, *, size=1)` with `o_stream`
  first, matching all other `@psyre_loop` kernels).
- Backed by [`RingBuffer(size)`](common.md#strict-lossless-ringbuffer) (reset to
  a fresh `RingBuffer(size)` on truthy `start`).
- Always **writes (`enqueue`) before reading (`dequeue`)** on each active tick
  of the buffer's execution clock (the longest common prefix of
  `clk(i_p_stream)` and `clk(o_p_stream)`):
  - When `i_p_stream` is present and truthy, pulls from `i_stream` and writes
    (`buf.enqueue(...)`) into the ring buffer; when `Absent` or falsy, calls
    `i_stream.skip_absent()` (matching `i_stream`'s clock
    `clk(i_p_stream) on i_p_stream`).
  - When `o_p_stream` is present and truthy, reads (`buf.dequeue()`) from the
    ring buffer and pushes onto `o_stream`; when `Absent` or falsy, pushes
    `Absent` (matching `o_stream`'s clock `clk(o_p_stream) on o_p_stream`).
- Because write precedes read, simultaneous truthy `i_p_stream` and `o_p_stream`
  on an empty (or non-full) buffer passes through **instantaneously** on the
  same tick. Raises `BufferError` on overflow (including simultaneous write+read
  on a full buffer) or underflow (including when buffering `None` payloads).

### Lookahead (`post`) & One-Time Priming

This is the `post` of `Domain.KAHN`, under both timings (`kahn_primitives`
re-exports it); `Domain.SCOTT` uses
[its own](sync_scott_primitives.md#per-tick-post-any_order), which computes
each tick on its own.

- `post` stays registered as a stateful async generator so `Scheduler` delivers
  `start is Absent` on inactive subclock ticks (pushing `Absent` without moving
  `i_stream`'s lookahead cursor).
- On the first active tick (`not primed`), skips `n` non-`Absent` values from
  `i_stream` once and sets `primed = True`. Subsequent resets do not rewind
  `i_stream` because `post` crosses reset boundaries monotonically (`x[t + n]`),
  keeping `i_stream` eligible for fast single-reader sliding-window eviction.
- On every active tick, pulls forward until the next non-`Absent` element and
  emits it.
- On unlowered clock-polymorphic static inputs (`i_stream.stream.static`),
  `post` bounds lookahead by the active [`Scheduler`](scheduler.md) horizon
  (`i_stream.index >= horizon`), returning cleanly at EOF so `post(x, n)` is
  equivalent to $n$-fold `post` composition for all $n \ge 1$—padded with
  $\min(n, \text{horizon})$ trailing `Bottom` slots under `Semantics.SYNC`
  (and emitting $\max(0, \text{horizon} - n)$ values under `Semantics.KAHN`),
  matching dynamic and subclocked static inputs uniformly.

### Rate-Changing & Multiplexing Cursor Discipline

- **`when` / `whennot`**: On `cond is Absent`, calls `i_stream.skip_absent()`
  and emits `Absent`; when `cond` fails the predicate, calls `i_stream.skip()`
  and emits `Absent`; when `cond` matches, pulls and emits `i_stream`.
- **`merge`**: Pulls selector `s_stream`; if `Absent`, emits `Absent` and calls
  `skip_absent()` on all arms; otherwise pulls *only* `arm_streams[lookup(tag)]`
  and calls `skip_absent()` on all unselected arms.
- **`switch`**: Pulls selector and *all* arms via `pull_all`; emits `Absent` if
  any input is `Absent`, else emits the selected arm.
- **`ifthenelse`**: `@psyre_comb` evaluating strictly scalar
  `t if c else f` (never array-valued `c`).

### Sequential Accumulators (`counter`, `prefix_sum`, `scan`)

- Implemented via `@psyre_sequ` using out-of-place addition (`+`, never `+=`) so
  mutable payload references are never mutated in place.
- `counter(start=0, max_val=None, tick=True, mod_val=UNSET)` accepts a
  polymorphic boolean `tick` enable (holding when falsy, incrementing when
  truthy), tracks dynamic `max_val` cleanly across `None` ticks, or wraps modulo
  `mod_val` (`cur % mod_val`, mutually exclusive with `max_val` and requiring
  `start >= 0` and `mod_val > 0`).
- `scan(data, op=operator.add)` unwraps `@psyre_comb` operators via
  `unwrap_inst_func` and passes the raw callable as static kwarg `bin_op`.

## Public API Reference

- **Re-exported from [`psyre.common_primitives`](common_primitives.md) (pure combinational & PyTree packing)**:
  - `ifthenelse(c, t, f)`: Strictly scalar pointwise conditional.
  - `is_(a, b)` / `is_not(a, b)`: Pointwise object-identity predicates (`a is b`,
    `a is not b`; marked scalar via `mark_builtin_scalar_op`).
  - `to_float(x)`, `to_int(x)`, `to_bool(x)`: Pointwise scalar conversions
    (`float(x)`, `int(x)`, `bool(x)`; marked scalar via
    `mark_builtin_scalar_op`).
  - `pack_stream(tree)`: Packs a tuple or PyTree of `Stream`s (with
    `static_literals=True`) into a single `Stream`.
  - `unpack_stream(stream, spec, *, name='')`: Projects a `Stream` carrying a
    tuple or PyTree into `Stream`s matching `spec` (positive `int` tuple arity,
    `PyTreeSpec`, or example PyTree).
- **Stateless loops (`@psyre_loop`, Stage-1 user signatures first)**:
  - `when(c, i, *, values=UNSET, negated=False, name='')` *(Stage-2 kernel:
    `(o_stream, c_stream, i_stream, *, selector=None)`)*
  - `whennot(c, i, *, name='')` *(Stage-2 kernel: `(o_stream, c_stream,
    i_stream)`)*
  - `merge(s, *arms, default=UNSET, name='')` *(Stage-2 kernel: `(o_stream,
    s_stream, *arm_streams, lookup)`)*
  - `switch(s, *arms, default=UNSET, name='')` *(Stage-2 kernel: `(o_stream,
    s_stream, *arm_streams, lookup)`)*
- **Stateful loops (`@psyre_loop`, Stage-1 user signatures first)**:
  - `buffer(i_stream, i_p_stream, o_p_stream, size=1, *, name='')` *(Stage-2
    kernel: `(o_stream, i_stream, i_p_stream, o_p_stream, *, size=1)`)*
  - `fby(init, x, n=1, *, name='')` and `pre(x, n=1, *, name='')` *(Stage-2
    kernels: `(o_stream, i_stream, j_stream, *, n=1)` and `(o_stream, i_stream,
    *, n=1)`)*
  - `morph(i, j, n=1, *, name='')`: Emits `i` for `n` active ticks after
    start/reset (skipping `j`), then `j` (skipping `i`). *(Stage-2 kernel:
    `(o_stream, i_stream, j_stream, *, n=1)`)*
  - `current(b, i, default=None, *, name='')` *(Stage-2 kernel: `(o_stream,
    b_stream, i_stream, default_stream)`)*
  - `post(i, n=1, *, name='')` *(Stage-2 kernel: `(o_stream, i_stream, *,
    n=1)`)*
- **Delay step coroutines**:
  - `fby_step_1(o_stream, i_stream, j_stream) -> AsyncGenerator[None, Any]`
  - `fby_step(o_stream, i_stream, j_stream, *, n=1) -> AsyncGenerator[None, Any]`
- **Sequential generators (`@psyre_sequ`, Stage-1 user signatures first)**:
  - `counter(start=0, max_val=None, tick=True, mod_val=UNSET, *, name='')`
    *(Stage-2 kernel: `(init_val, tick_val=True, max_val=UNSET,
    mod_val=UNSET)`)*
  - `prefix_sum(data, start=UNSET, *, name='')` *(Stage-2 kernel: `(data_val,
    init_val=UNSET)`)*
  - `scan(data, op=operator.add, *, name='')` *(Stage-2 kernel: `(data_val, *,
    bin_op)`)*

## See Also

- [`psyre.kahn_primitives`](kahn_primitives.md) — Asynchronous KPN counterparts
- [`psyre.sync_scott_primitives`](sync_scott_primitives.md) — The `post` that replaces this one under `Domain.SCOTT`
- [`psyre.common`](common.md) — Primitive dispatchers, `RingBuffer`, and `prepare_*` validators
- [`psyre.clock`](clock.md) — Static synchronous clock rules enforced on every primitive
