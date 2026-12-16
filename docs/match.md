# `psyre.match`

Clocked combinational pattern matching (`match`, `case`, `default`), shared
inter-arm memory (`last`), and the unified block/arm output infrastructure
(`BlockContext`, `BlockHandle`, `MatchArm`, `ArmRecord`, `active_block`) shared
with [`psyre.automaton`](automaton.md).

## Overview & Role

`psyre.match` provides structured multi-way subclocking so users can write
conditional reactive branches without manually threading `when`, `whennot`, and
`merge` across every signal:

```python
from psyre import Stream, case, default, match as pmatch

with pmatch.match(mode) as m:
  m.y = x * 2  # optional block-level default before the first case()
  with case('A'):
    m.y = x + 1
  with default():
    pass
out = m.y
```

> **Static vs. Base-Clock Waveforms Inside Arms:** An unpinned static stream
> `s = Stream([10, 20, 30])` is clock-polymorphic (`∀ ?a. ?a`): its cursor
> advances **only** on ticks when the consuming arm is active. Anchor it with
> `Stream.on_base([10, 20, 30])` to sample global base ticks instead:
>
> ```text
> arm active?            | F  | T  | F  | T
> Stream([10, 20, 30])   | □  | 10 | □  | 20   (pauses cursor when inactive)
> Stream.on_base([...])  | □  | 20 | □  | 30   (samples global base ticks)
> ```

In addition to user-facing pattern matching, `psyre.match` supplies the shared
block/arm context (`BlockContext`, `BlockHandle`, `active_block`), arm
validation, `last()`, and output-merging machinery reused by
[`psyre.automaton`](automaton.md). Stage-1 arm confinement checking and
multi-pass lowering live in [`psyre.arm_lowering`](arm_lowering.md) and are
invoked directly by `GraphBuilder.finalize()`.

## Design & Key Invariants

### Block Context & `BlockHandle`

- `active_block` (`ContextVar[BlockContext | None]`) + `BlockHandle(Mapping)`
  collect optional block-level default outputs (assigned before the first arm)
  and per-arm named outputs during `match`/`automaton` construction.
- `BlockHandle` rejects reads before finalization, post-arm top-level writes,
  reserved `Mapping` names, and writes to `'state'` on `automaton()` handles;
  once finalized, it exposes read-only merged `Stream` outputs (plus read-only
  `handle.state` on `automaton()` handles).
- `block_active_arm_outputs(handle)` and `block_merged_outputs(handle)` provide
  read-only views for instrumentation and tracers without raising before
  finalization.

### Memoized Selector & Exhaustiveness

- **Deferred selector memoization**: `match(selector)` wraps `selector` in a
  memoized thunk evaluated inside the enclosing `CapturedEnv`. If a raw
  non-1-periodic list literal is passed as `selector` inside `with reset(r):`,
  it emits a single resettable `static_stream` node shared across every arm's
  `when` gate and the closing `merge`.
- **Discrete tag validation (`validate_discrete_tag`)**: Rejects `Stream`,
  thunks, `Absent`/`Bottom`, callables, `NaN`, and unhashable objects. Duplicate
  or overlapping tags across `case(*tags)` arms raise `ValueError`.
- **Exhaustiveness checking (`validate_exhaustiveness`)**: When no `default()`
  wildcard arm is present and all arm tags belong to a single `Enum` subclass or
  are all `bool`/NumPy `bool_`, missing members raise `ValueError` at Stage 1.
- **Structured arm outputs & block-level defaults (`finalize_named_outputs`)**:
  Outputs assigned on the yielded `BlockHandle` *before* the first
  `case()`/`state()` act as block-level defaults inherited by any arm that
  omits them. Every arm's effective output set (defaults union explicit
  assignments) must match identically. Matching nested `tuple`, `NamedTuple`,
  and registered custom PyTree structures merge recursively via
  `payload.decompose_container` and `payload.aux_equal`; mixed scalar/container
  shapes raise `ValueError`, and raw `Stream`/thunk leaves inside non-tuple
  `list`/`set`/`frozenset`/`Mapping` outputs raise `TypeError`.

### Inter-Arm Memory (`last`)

- `last(source, init=None, n=1, *, handle=None, name='last')` emits
  `fby(init, source, n=n)` in the target block's **enclosing** clock and reset
  environment (`ctx.enclosing_env`), defaulting to the innermost open
  `match`/`automaton` block (or `handle` when specified inside nested blocks),
  allowing arms or automaton states to read the previous enclosing-clock value
  of a shared merged output. Arm-local `last()` streams are registered on
  `builder.scoped_lasts` for confinement validation in
  [`psyre.arm_lowering`](arm_lowering.md).

## Public API Reference

The `match` submodule is kept as a submodule at top level (`from psyre import
match`), while `case`, `default`, and `last` are re-exported at top-level
`psyre` (and `last` is also re-exported from `psyre.automaton`).

### Context Managers

#### `match`

```python
@contextlib.contextmanager
def match(selector: Any) -> Iterator[BlockHandle]
```

Opens a clocked combinational pattern-matching block keyed on `selector`,
yielding a `BlockHandle` used to bind named outputs inside each
`case()`/`default()` arm and read merged output `Stream`s after the `with`
block exits. Requires at least one arm (`ValueError`).

#### `case`

```python
@contextlib.contextmanager
def case(*tags: Any) -> Iterator[Stream]
```

Declares an arm inside `with match(...)` matching any tag in `tags` (passing no
tags creates a trailing wildcard arm). Yields the downsampled selector `Stream`
on the arm's subclock. Rejects duplicate tags, tags after a wildcard, or use
outside `match()`.

#### `default`

```python
@contextlib.contextmanager
def default() -> Iterator[Stream]
```

Trailing wildcard arm shorthand equivalent to `case()`.

### Shared Block, Arm & Merging Helpers

- `last(source: Any, init: Any = None, n: int = 1, *, handle: BlockHandle | None
  = None, name: str = 'last') -> Stream`:
  Returns the `n`-th previous enclosing-clock value of `source`.
- `class MatchArm`, `class ArmRecord`, `class BlockContext`,
  `class BlockHandle(Mapping)`, `active_block: ContextVar[BlockContext | None]`
- `block_active_arm_outputs(handle: BlockHandle) -> Mapping[str, Any] | None`,
  `block_merged_outputs(handle: BlockHandle) -> Mapping[str, Any]`
- `activate_block_context(ctx)`, `require_open_arm_context(expected_kind, caller)`
- `validate_discrete_tag(tag: Any, caller: str) -> None`
- `validate_exhaustiveness(arms: Sequence[MatchArm], *, construct: str) -> None`
- `make_arm_selector(arm: MatchArm, excluded_for_wildcard: tuple[Any, ...] = ()) -> WhenSelector`
- `bind_thunk_env(val: Any, env: CapturedEnv) -> Callable[[], Stream]`
- `merge_arm_outputs(selector_stream, arms, arm_values, name, arm_scopes, arm_envs) -> Stream`
- `finalize_named_outputs(ctx: BlockContext, selector_stream: Any, arms: Sequence[MatchArm]) -> None`

## See Also

- [`psyre.arm_lowering`](arm_lowering.md) — Stage-1 arm confinement and multi-pass arm lowering
- [`psyre.automaton`](automaton.md) — Hierarchical mode automata built on `psyre.match`
- [`psyre.clock`](clock.md) — Subclock inference over lowered `when`/`merge` graphs
- [`psyre.builder`](builder.md) — Stage-1 `GraphBuilder.finalize()` lifecycle
