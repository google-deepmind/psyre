# `psyre.trace`

Post-run inspection utilities for querying presence, absence, and post-horizon
bottom padding on materialized trace sequences.

## Overview & Role

After a Stage-2 run or incremental step, [`Scheduler.run`](scheduler.md#scheduler),
[`Scheduler.run_graph`](scheduler.md#scheduler), `Scheduler.resume`, and
`Scheduler.traces` return Python lists (or nested containers of lists)
representing per-tick stream traces. Under `Timing.SYNC` (in both `Domain.KAHN`
and `Domain.SCOTT`), every returned trace has length `horizon` and each entry
can be:

- a **present payload value** (including `None`, `False`, `0`, or `''`),
- **`Absent`** (an inactive subclock tick), or
- **`Bottom`** (any slot left unfilled at the current horizon—such as lookahead
  past the horizon or a deadlocked tick—which may monotonically refine to a
  value or `Absent` on a subsequent `resume()`).

`psyre.trace` provides identity-safe inspection and chronogram formatting
helpers that never confuse `None` or falsy payloads with `Absent` or `Bottom`,
and prevent accidental use during Stage-1 elaboration or active Stage-2
execution. All seven functions are re-exported from top-level `psyre`.

## Design & Key Invariants

- **Strict post-run phase guard**: Every trace-sequence helper raises
  `RuntimeError` if called while `active_builder` is set (Stage 1) or while
  `active_scheduler.is_active_run()` is `True` (Stage 2). `format_cell` is a
  pure single-value formatter with no phase guard.
- **Strict sequence & index validation**:
  - Rejects `str`, `bytes`, `bytearray` (despite being Python `Sequence`s) and
    non-`Sequence` objects such as live `Stream` instances with `TypeError`.
  - Rejects `bool` indices with `TypeError` and normalizes integer indices via
    `operator.index(index)` (supporting negative indices and integer-like types
    such as `np.int64`, while rejecting `slice` and `float` with `TypeError` and
    out-of-range indices with `IndexError`).
- **Identity comparisons**: Uses `is` / `is not` against `Absent` and `Bottom`
  so custom payload `__eq__` methods (such as NumPy/JAX arrays) are never
  invoked and `None` / `False` / `0` are treated as present values.

## Public API Reference

All functions below are re-exported from top-level `psyre`.

### `is_present`

```python
def is_present(trace: Sequence[Any], index: int) -> bool
```

Returns `True` in `O(1)` time when `trace[index]` is neither `Absent` nor
`Bottom` (ordinary `None` payloads return `True`).

### `is_absent`

```python
def is_absent(trace: Sequence[Any], index: int) -> bool
```

Returns `True` in `O(1)` time when `trace[index] is Absent`.

### `is_bottom`

```python
def is_bottom(trace: Sequence[Any], index: int) -> bool
```

Returns `True` in `O(1)` time when `trace[index] is Bottom`.

### `present_values`

```python
def present_values(trace: Sequence[Any]) -> list[Any]
```

Returns a new list containing all elements of `trace` that are neither `Absent`
nor `Bottom` (`O(len(trace))`). Useful for comparing `Timing.SYNC` and
`Timing.ASYNC` traces under `Absent`/`Bottom` elision.

### `format_cell`

```python
def format_cell(val: Any) -> str
```

Formats a single materialized tick value for chronogram display (`'□'` for
`Absent`, `'⊥'` for `Bottom`, `'T'`/`'F'` for booleans, up to 2 decimal places
with `'.0'` preserved and scientific notation for `|x| >= 1e6`, and newlines
collapsed in `str(val)` otherwise). Uses identity checks against
`Absent`/`Bottom` so custom `__eq__` methods are never invoked.

### `format_chronogram`

```python
def format_chronogram(
    title: str,
    traces: Mapping[str, Sequence[Any]],
    *,
    horizon: int | None = None,
    clocks: Mapping[str, Any] | None = None,
) -> str
```

Builds an aligned multi-cycle ASCII chronogram table (`=== {title} ===`) across
cycles `0..horizon-1` (defaulting to the longest trace, padding shorter traces
with `'·'`). Optional `clocks` entries append ` :: {clock}` to matching row
labels. Validates every trace as a post-run `Sequence`, rejects negative or
non-integer `horizon`, and returns `''` when `traces` is empty.

### `print_chronogram`

```python
def print_chronogram(
    title: str,
    traces: Mapping[str, Sequence[Any]],
    *,
    horizon: int | None = None,
    clocks: Mapping[str, Any] | None = None,
    file: TextIO | None = None,
) -> None
```

Prints `format_chronogram(...)` followed by a trailing blank line when `traces`
is non-empty.

## See Also

- [`psyre.common`](common.md#sentinels-absent-bottom-none-unset-and-unready) — `Absent` and `Bottom` sentinel semantics
- [`psyre.scheduler`](scheduler.md) — Stage-2 execution and trace extraction
- [`psyre.stream`](stream.md#slotchannel) — `SlotChannel.trace(...)` and static `Stream.trace(horizon)`
