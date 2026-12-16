# `psyre.async_primitives`

Asynchronous Kahn Process Network (`Timing.ASYNC`) Stage-2 primitive kernels
implementing the 5 dense, `Absent`-free rate-changing operators (`when`,
`whennot`, `merge`, `buffer`, `shift_reg`) and re-exporting all 20
timing-independent kernels directly from
[`psyre.common_primitives`](common_primitives.md).

## Overview & Role

`psyre.async_primitives` provides the `Timing.ASYNC` implementations of Psyre's
23 reactive primitives and registers itself at import time via
`register_primitives(Timing.ASYNC, sys.modules[__name__])`. It depends only on
`psyre.common` and `psyre.common_primitives` (no dependency on
`psyre.sync_primitives`).

Under `Timing.ASYNC`, streams carry only present tokens—rate-changing
primitives (`when`, `whennot`, `merge`, `buffer`) alter the number of emitted
tokens rather than writing `Absent` placeholders. Under `Domain.KAHN`, when a
well-clocked graph is lowered by [`builder.lower_resets`](builder.md#lower_resets)
(handling ancestor modular resets, subclocked polymorphic static ports, and
subclocked `current()` inputs), `Timing.ASYNC` and `Timing.SYNC` produce
identical traces after eliding `Absent` and `Bottom` sentinels
(`present_values`) on `post`-free graphs. Under `Domain.SCOTT`, `post` is
dispatched to the per-tick kernel in [`psyre.scott`](scott.md) and
`when`/`whennot`/`merge` use control/data-split dispatchers in
[`psyre.scott`](scott.md#asynchronous-scott-runs-timingasync--domainscott),
where general `Absent`-elision equivalence with `Timing.SYNC` does not hold on
mutually recursive control/data cycles. Note also one finite-horizon edge case
with `post` under `Domain.KAHN`: when a strictly subclocked
`current(b, i, default)` input `i` truncates early due to `post` lookahead,
`ASYNC`'s lifted `merge` stops pulling on the truncated subclock earlier than
`SYNC` pads with `Bottom`, so trailing ticks after the `post` EOF boundary can
diverge at finite `horizon`.

## Design & Key Invariants

### Shared Kernels via Direct Re-Export

20 of the 25 exported symbols are **re-exported directly from
[`psyre.common_primitives`](common_primitives.md)** with zero duplication:

- **Stateless combinational & PyTree packing** (8): `ifthenelse`, `is_`,
  `is_not`, `pack_stream`, `to_bool`, `to_float`, `to_int`, and
  `unpack_stream`.
- **Stateful & same-clock kernels** (12): `auto`, `counter`, `current`, `fby`,
  `fby_step`, `fby_step_1`, `morph`, `post`, `pre`, `prefix_sum`, `scan`, and
  `switch`.

Under `Timing.ASYNC`, no primitive ever emits `Absent`, so every `is Absent`
guard in the shared kernels is an untaken pointer-identity check (`O(1)`), and
[`builder.lower_resets`](builder.md#lower_resets) lifts any strictly subclocked
`current(b, i, default)` data input `i` up to `b`'s clock before Stage-2
execution.

### The 5 KPN-Specific Primitives

Only the 5 rate-changing / presence-tracking primitives require bespoke `ASYNC`
implementations because they alter token counts instead of emitting `Absent`:

- **`when`**: Pulls `cond`; if matched, pulls and pushes `i_stream`; otherwise
  calls `i_stream.skip()` and emits **nothing**.
- **`whennot`**: Pulls `cond`; if `not cond`, pulls and pushes `i_stream`;
  otherwise calls `i_stream.skip()` and emits **nothing**.
- **`merge`**: Pulls selector `tag`, then pulls and pushes **only**
  `arm_streams[lookup(tag)]`. Unselected arm streams are never pulled or skipped
  because they carry no `Absent` placeholders.
- **`buffer`**: Thin wrapper over
  [`common_primitives.buffer_step(..., emit_absent=False)`](common_primitives.md#strict-lossless-ringbuffer)
  backed by [`RingBuffer(size)`](common_primitives.md#strict-lossless-ringbuffer)
  supporting `'legacy'`, `'moore'`, and `'mealy'` orderings with `BufferError`
  on overflow/underflow. When `i_p_stream` or `o_p_stream` lies on a strict
  subclock of the buffer's execution clock, `builder.lower_resets` lifts it via
  nested `merge(..., False)` before Stage-2 execution.
- **`shift_reg`**: `stages`-slot shift register (flushed to `Absent` on reset)
  emitting only non-`Absent` tokens. For base-clock `shift_reg` consuming a
  strictly subclocked stream, `builder.lower_resets` passes an explicit
  `present_stream` so finite-horizon token counts match `Timing.SYNC`
  identically.

## Public API Reference

All 25 symbols in `psyre.async_primitives.__all__`:

- **KPN-specific implementations**:
  - `when(o_stream, c_stream, i_stream, *, selector=None)`
  - `whennot(o_stream, c_stream, i_stream)`
  - `merge(o_stream, s_stream, *arm_streams, lookup)`
  - `buffer(o_stream, i_stream, i_p_stream, o_p_stream, *, size=1, ordering='legacy')`
  - `shift_reg(o_stream, i_stream, present_stream=None, *, stages=1)`
- **Re-exported from [`psyre.common_primitives`](common_primitives.md)**:
  - `auto`, `ifthenelse`, `is_`, `is_not`, `pack_stream`, `to_bool`, `to_float`,
    `to_int`, `unpack_stream`, `counter`, `current`, `fby`, `fby_step`,
    `fby_step_1`, `morph`, `post`, `pre`, `prefix_sum`, `scan`, `switch`.

## See Also

- [`psyre.common_primitives`](common_primitives.md) — Shared timing-independent kernels, `RingBuffer`, and `buffer_step`
- [`psyre.sync_primitives`](sync_primitives.md) — Synchronous `Absent`-propagating counterparts
- [`psyre.builder`](builder.md#lower_resets) — `lower_resets` and `requires_clock_analysis` for `ASYNC`
- [`psyre.scheduler`](scheduler.md) — Resumable Stage-2 KPN scheduling and horizon/deadlock verdicts
