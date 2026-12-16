# `psyre.sync_primitives`

Synchronous (`Timing.SYNC`) Stage-2 primitive kernels implementing the 5
`Absent`-propagating rate-changing operators (`when`, `whennot`, `merge`,
`buffer`, `shift_reg`) and re-exporting all 19 timing-independent kernels from
[`psyre.common_primitives`](common_primitives.md).

## Overview & Role

`psyre.sync_primitives` exposes all 22 core reactive primitives under
`Timing.SYNC` and registers itself into `psyre.common.primitives_registry` at
import time via `register_primitives(Timing.SYNC, sys.modules[__name__])`. User
code normally invokes primitives through top-level `psyre` (which dispatches
dynamically to the active `GraphBuilder`'s timing); importing
`psyre.sync_primitives` directly is mainly needed by runtime internals or custom
extensions. Under `Domain.SCOTT`, Stage-2 execution dispatches `post` to the
per-tick kernel in [`psyre.scott`](scott.md); every other primitive runs in both
domains.

Under `Timing.SYNC`, every stream carries one slot per base-clock tick up to the
execution horizon: active ticks carry present payloads and inactive subclock
ticks carry [`Absent`](common.md#sentinels-absent-bottom-none-unset-and-unready).
Static clock analysis ([`psyre.clock.check_clocks`](clock.md)) and
[`builder.lower_resets`](builder.md#lower_resets) are mandatory under
`Timing.SYNC`, allowing every kernel here to assume all input ports and resets
satisfy their static clock invariants without ad-hoc unclocked fallback
branches.

## Design & Key Invariants

### Inactive-Tick & Reset Protocol

- Stateful async generators receive `start = yield` from
  [`RuntimeEngine`](scott.md#start-flag-of-stateful-nodes-next_start_flag) on
  every base tick (`True`/`False` on active ticks; `Absent` when an enclosing
  reset or activation clock is inactive).
- On `start is Absent`, every stateful kernel pushes `Absent`, advances dynamic
  input ports via `StreamPort.skip_absent()` (leaving clock-polymorphic static
  stream cursors untouched), and preserves internal state unchanged.

### The 5 `Timing.SYNC`-Specific Kernels

- **`when` / `whennot`**: On `cond is Absent`, calls `i_stream.skip_absent()`
  and emits `Absent`; when `cond` fails the predicate, calls `i_stream.skip()`
  and emits `Absent`; when `cond` matches, pulls and emits `i_stream`.
- **`merge`**: Pulls selector `s_stream`; if `Absent`, emits `Absent` and calls
  `skip_absent()` on all arms; otherwise pulls *only* `arm_streams[lookup(tag)]`
  and calls `skip_absent()` on all unselected arms.
- **`buffer`**: Thin wrapper over
  [`common_primitives.buffer_step(..., emit_absent=True)`](common_primitives.md#strict-lossless-ringbuffer)
  backed by [`RingBuffer(size)`](common_primitives.md#strict-lossless-ringbuffer)
  with `'legacy'`, `'moore'`, and `'mealy'` ordering modes (raises `BufferError`
  on overflow or underflow). Abstract 1-arg clock-adapting `buffer(i_stream, *,
  to=..., delay=...)` calls are sized during
  [`check_clocks`](periodic_clock.md) and lowered via `lower_buffers()`.
- **`shift_reg(i_stream, stages=1, *, name='')`**: Cycle-breaking
  (`stages >= 1`) `stages`-slot shift register initialized to `Absent`, shifting
  raw `(value | Absent)` slots each active tick and flushing back to `Absent` on
  reset. `stages=0` acts as a zero-delay pass-through.

## Public API Reference

All 24 symbols in `psyre.sync_primitives.__all__`:

- **Synchronous-specific implementations**:
  - `when(o_stream, c_stream, i_stream, *, selector=None)`
  - `whennot(o_stream, c_stream, i_stream)`
  - `merge(o_stream, s_stream, *arm_streams, lookup)`
  - `buffer(o_stream, i_stream, i_p_stream, o_p_stream, *, size=1, ordering='legacy')`
  - `shift_reg(o_stream, i_stream, *, stages=1)`
- **Re-exported from [`psyre.common_primitives`](common_primitives.md)**:
  - `ifthenelse`, `is_`, `is_not`, `pack_stream`, `to_bool`, `to_float`,
    `to_int`, `unpack_stream`, `switch`, `fby`, `fby_step`, `fby_step_1`, `pre`,
    `morph`, `current`, `counter`, `prefix_sum`, `scan`, `post`.

## See Also

- [`psyre.common_primitives`](common_primitives.md) — Shared timing-independent kernels, `RingBuffer`, `buffer_step`, and PyTree combinators
- [`psyre.async_primitives`](async_primitives.md) — Asynchronous KPN counterparts
- [`psyre.scott`](scott.md) — Stage-2 per-tick `post` dispatch under `Domain.SCOTT`
- [`psyre.common`](common.md) — Primitive dispatchers and `prepare_*` validators
- [`psyre.clock`](clock.md) — Static synchronous clock rules enforced on every primitive
