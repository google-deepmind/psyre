# `psyre.automaton`

Hierarchical synchronous mode automata (`automaton`, `state`, `until`, `unless`)
with strong and weak guarded transitions, reset vs. history re-entry, and
inter-state `last()` memory.

## Overview & Role

`psyre.automaton` implements Lucid Synchrone / SCADE-style hierarchical mode
automata (Maraninchi & Rémond, 2003; Colaço, Pagano & Pouzet, 2005) as pure
Stage-1 lowering onto core Psyre primitives (`fby`, `switch`, `merge`, `when`,
and `reset`). Because automata lower completely to primitive dataflow equations
and [`builder.lower_resets`](builder.md#lower_resets) compiles modular resets
for both semantics, automata execute identically (up to `Absent`/`Bottom`
elision) under both `Semantics.SYNC` and `Semantics.KAHN`.

```python
from psyre import automaton as pauto, last, state, unless, until

with pauto.automaton(init='IDLE', name='ctrl') as a:
  a.out = 0  # optional block-level default inherited by states that omit it
  with state('IDLE', unless(go, 'RUN', reset=True)):
    pass
  with state('RUN'):
    a.out = last(lambda: a.out, 0) + 1
    until(done, 'IDLE', reset=False)
active_state, result = a.state, a.out
```

> **Static vs. Base-Clock Waveforms Inside States:** An unpinned static stream
> `s = Stream([10, 20, 30])` is clock-polymorphic (`∀ ?a. ?a`): its cursor
> advances **only** on ticks when the consuming state is active. Anchor it with
> `Stream.on_base([10, 20, 30])` to sample global base ticks instead:
>
> ```text
> state active?          | F  | T  | F  | T
> Stream([10, 20, 30])   | □  | 10 | □  | 20   (pauses cursor when inactive)
> Stream.on_base([...])  | □  | 20 | □  | 30   (samples global base ticks)
> ```

## Design & Key Invariants

### Lucid Synchrone / Heptagon Mapping & EMSOFT 2005 Glossary

| Lucid Synchrone / Heptagon | Psyre | Meaning |
|---|---|---|
| `unless c then S2` | `state(S1, unless(c, S2, reset=True))` | Strong transition evaluated **before** `S1`'s body on the enclosing clock (`reset=True` is the default); enters `S2` fresh on the current tick. |
| `unless c continue S2` | `state(S1, unless(c, S2, reset=False))` | Strong history transition; resumes `S2`'s retained local state on the current tick. |
| `until d then S2` | `until(d, S2, reset=True)` inside `with state(S1):` | Weak transition evaluated **during** `S1`'s body on `S1`'s active clock; resets `S2` on the *next* enclosing tick. |
| `until d continue S2` | `until(d, S2, reset=False)` inside `with state(S1):` | Weak history transition; resumes `S2` on the *next* enclosing tick. |

Why does `unless(...)` sit in `state(tag, ...)`'s header while `until(...)` sits
inside the body? Strong transitions determine *which* state executes on the
current tick, so their guards must live on the **enclosing clock** before any
state body's subclock (`s_stream == tag`) is opened. Weak transitions may read
streams computed inside `state(tag)`'s body and take effect on the *next* tick.

Compiled graphs retain the textbook Colaço, Pagano & Pouzet (EMSOFT 2005)
internal node names so schematics map directly back to the paper:

| Internal Node Name | Paper Symbol | Role |
|---|---|---|
| `pns` | `pns` | Previous next-state register (`fby(init, state_ns)` on the enclosing clock). |
| `pnr` | `pnr` | Previous weak-reset register (`fby(False, state_nr)`; elided when no `until` can reset). |
| `state_s` | `s` | Active state for the **current** tick (after strong `unless` dispatch). |
| `state_r` | `r` | Active reset pulse for the **current** tick (fed into every state body's `reset`). |
| `state_ns` | `ns` | Next-tick state produced by weak `until` transitions merged on `state_s`. |
| `state_nr` | `nr` | Next-tick reset pulse produced by weak `until` transitions merged on `state_s`. |

### Two-Phase Strong/Weak Transition Lowering

Every `automaton(init=..., name=...)` block pushes a hierarchy prefix
(`name` or `fsm_<id>`) and compiles to the standard Colaço-Pagano-Pouzet
two-phase Moore/Mealy encoding:

1. **State & reset registers on the enclosing clock**:
   - `pns = fby(init_state, lambda: ctx.ns_stream, name='pns')` (previous
     next-state register; defaults `init_state` to the first declared `state()`
     tag if `init` is omitted).
   - `pnr = fby(False, lambda: ctx.nr_stream, name='pnr')` (previous weak-reset
     register; omitted and folded to constant `False` when no `until()` clause
     can reset).
2. **Strong transitions (`unless`, evaluated *before* the current state step)**:
   - Strong `unless(cond, target, reset=...)` clauses are passed as arguments to
     `state(tag, unless(...), ...)` and evaluated on the **enclosing clock** via
     same-clock `switch(pns, ..., lookup=MergeSelector(is_boolean=False, ...))`
     to produce the active-tick state `s_stream` (`state_s`) and reset
     `r_stream` (`state_r`).
   - Using an explicit non-boolean `MergeSelector` keyed by `tag_key(tag)`
     ensures `0`/`False` and `1`/`True` state tags never collide.
   - When no `unless()` clauses exist, `s_stream = pns` and `r_stream = pnr`
     with zero extra `switch` nodes.
3. **State bodies & scoped reset**:
   - Each `with state(tag, ...):` pushes both `ArmScope(selector=...)` (clocked
     on `s_stream == tag`) and `push_reset(lambda: ctx.r_stream)`, so stateful
     nodes and non-1-periodic static streams inside the state reset cleanly on
     `reset=True` transitions and resume retained state on `reset=False`
     (history) transitions.
   - Shared inter-state memory uses [`last(...)`](match.md#shared-inter-arm--lowering-helpers)
     (re-exported from `psyre`, `psyre.automaton`, and `psyre.match`) on the
     enclosing clock; pass `handle=outer` inside nested blocks to read an outer
     automaton's or `match`'s clock and reset scope.
4. **Weak transitions (`until`, evaluated *after* the current state step)**:
   - Registered inside a `state()` body via `until(cond, target, reset=...)`,
     folded inside the state's arm and reset scope, and merged on `s_stream` via
     [`match.merge_arm_outputs`](match.md#shared-inter-arm--lowering-helpers) to
     produce `ns_stream` (`state_ns`) and `nr_stream` (`state_nr`).
   - When no `until()` clauses exist, `ns_stream = s_stream` directly (skipping
     `state_ns` / `state_nr` nodes).
5. **Named output merging & `handle.state`**: Finalized via
   `match.finalize_named_outputs(ctx, s_stream, arms)`, supporting optional
   block-level default outputs assigned on `handle` before the first `state()`
   and enforcing consistent output names and matching shapes across all states
   (zero-output control automata are also valid). Once finalized, read-only
   `handle.state` exposes the active-tick state stream `s_stream` (`state_s`);
   `'state'` is reserved against assignment on `automaton()` handles and is
   excluded from `Mapping` iteration (`handle.keys()`).

### Constant Folding, Priority & Scope Preservation

- **Prioritized evaluation (`_fold_transitions`)**: Clauses are evaluated in
  declaration order; the first truthy condition wins. Constant-`False` guards
  are elided, constant-`True` guards short-circuit remaining clauses (while
  still eagerly validating unreachable targets and reset values), and identical
  `then`/`else` branches or boolean-reset conditions (`ifthenelse(c, True,
  False) -> c`, `ifthenelse(c, False, True) -> ~c`) fold immediately.
- **Stateless-target, acyclic, and per-state reset elision**: After eagerly
  validating `trans.reset`, static reset constants targeting a discrete state
  that is provably stateless (`GraphBuilder.arm_is_stateless`) **or**
  non-reenterable (no directed cycle back to itself in the effective transition
  graph, ignoring `reset=False` self-loops that never reset local state) are
  treated as don't-cares, omitting dead `pnr`/`state_nr`/`state_r` wiring. In
  addition, each state binds its own `ArmRecord.reset_stream` (`ctx.r_stream`
  only if at least one non-trivial incoming transition can reset that state,
  else `Stream(False)`), decoupling history-only states from sibling resets
  (dynamic `Stream`/thunk targets fall back conservatively).
- **Captured environments on unconditional transitions**: Every `_Transition`
  captures its `CapturedEnv`. Even when a guard is constant `True`, target and
  reset thunks (and non-1-periodic literal lists) are bound to `trans.env` so
  inner `with reset(...)` and `@psyre_node` prefix scopes are preserved.
- **Validation guards**:
  - Rejects non-`str` `name`, duplicate state tags, invalid/non-matching target
    or `init` tags, missing `Enum`/`bool` states (`validate_exhaustiveness`),
    array-valued transition conditions or resets (`TypeError`), `unless()`
    called inside a `state()` body, unconsumed `unless()` clauses, or `unless()`
    clauses reused across states or different automata (`RuntimeError`).

## Public API Reference

The `automaton` submodule is kept as a submodule at top level (`from psyre
import automaton`), while `state`, `unless`, `until`, and `last` are re-exported
both from `psyre.automaton` (`__all__ = ('automaton', 'last', 'state', 'unless',
'until')`) and from top-level `psyre`.

### `automaton`

```python
@contextlib.contextmanager
def automaton(init: Any = UNSET, name: str = '') -> Iterator[BlockHandle]
```

Opens a stateful hierarchical automaton block (pushing prefix `name` or
`fsm_<id>`) and yields a `BlockHandle` for binding per-state outputs and reading
merged output streams after the block exits. Requires at least one `state()`
(`ValueError`).

### `state`

```python
@contextlib.contextmanager
def state(tag: Any, *unless_clauses: _Transition) -> Iterator[Stream]
```

Declares a discrete state inside `with automaton(...)` with optional prioritized
strong `unless(...)` transition clauses evaluated before entering the state
body. Yields the downsampled active-state `Stream`.

### `unless`

```python
def unless(cond: Any, target: Any, *, reset: Any = True) -> _Transition
```

Constructs a strong transition clause to be passed directly to
`state(tag, unless(...), ...)`. When `cond` is truthy on entry to `tag`,
immediately switches to `target` for the current tick, resetting `target`'s
local state if `reset` is truthy (or resuming history if `reset=False`).

### `until`

```python
def until(cond: Any, target: Any, *, reset: Any = True) -> None
```

Registers a weak transition inside the active `state()` body. Evaluated during
the current tick's state execution; if `cond` is truthy, transitions to `target`
on the *next* enclosing tick (resetting or resuming according to `reset`).

## See Also

- [`psyre.match`](match.md) — Shared `last()`, exhaustiveness checks, arm confinement, and lowering
- [`psyre.builder`](builder.md#lower_resets) — Compilation of modular resets across `SYNC` and `KAHN`
- [`psyre.visualize`](visualize.md) — Collapsible automaton cluster visualization
