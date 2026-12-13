# `psyre.sync_scott_primitives`

Synchronous (`Timing.SYNC`) Stage-2 primitive step functions of the Scott
domain (`Domain.SCOTT`): a `post` that computes each tick on its own.

## Overview & Role

`psyre.sync_scott_primitives` holds the primitives whose step function
differs under `Domain.SCOTT`, namely `post`, and registers itself at import
time via
`register_domain_primitives(Timing.SYNC, Domain.SCOTT, sys.modules[__name__])`
(top-level `psyre` and `psyre.builder` import it). Under `Timing.SYNC` +
`Domain.SCOTT`, the
[primitive dispatchers](common.md#execution-settings-timing--domain) look a
name up here first, then in [`psyre.sync_primitives`](sync_primitives.md),
when the graph is built. Under `Domain.KAHN`, nothing here is used.

Run by the [Scott-domain engine](scott.md), this `post` lets a stream be
defined through `post` of itself.

## Design & Key Invariants

### Per-Tick `post` (`any_order`)

`post` is an async generator decorated with
`@psyre_loop(prepare=prepare_post, any_order=True)`, so the engine runs it
per tick ([`psyre.scott`](scott.md#two-ways-to-run-a-node-_runs_per_tick)):
at tick `k`, one generator on ports at `k`, whose one `yield` receives the
flag of `k` ([Start Flag](scott.md#start-flag-of-step-functions-with-memory)).

- **Inactive tick** (`Absent`): Pushes `Absent`.
- **Active tick** (`True`): Sets `i_stream.index` to
  `await nth_active_tick(o_stream, n)`, the `n`-th tick after `k` at which
  the node is active
  ([Active Ticks](scott.md#active-ticks-nth_active_tick)), and pushes
  `await pull(i_stream)`.
- **What it reads**: Its resets at `k`, and its input at that one later tick
  only, never at `k` nor at the ticks it skips.
- **Values**: The node is active exactly where its input is present, so its
  value at `k` is the `n`-th present value of the input after `k`, as for
  the [`post` of `sync_primitives`](sync_primitives.md#lookahead-post--one-time-priming).
  Every value that `sync_primitives.post` gives in a `Domain.KAHN` run is
  given, and equal, by this `post` in a `Domain.SCOTT` run, which may give
  more. `post(x, n)` has a value wherever `n` chained `post(x)` have one.
- **Near the horizon**: An active tick whose `n`-th next active tick is at or
  past the horizon has no value: over 6 ticks, `post(5, n=2)` gives
  `[5, 5, 5, 5, Bottom, Bottom]`, as under `Domain.KAHN`.

### Registration Under `(Timing.SYNC, Domain.SCOTT)`

`post` calls `nth_active_tick`, and is registered for `Domain.SCOTT` only,
in the [primitive registry](common.md#execution-settings-timing--domain);
under `Domain.KAHN`, `post` is that of `sync_primitives`. `nth_active_tick`
raises `RuntimeError` in a `Domain.KAHN` run
(`'nth_active_tick() requires a Domain.SCOTT run.'`).

### Recurrences Through `post`

A recurrence through `post` defines a stream through `post` of itself. The
recursive `backfill` of bidirectional reactive programming (Potop-Butucaru et
al., arXiv:2311.16977) gives, at each tick, the value of `i` at the first
tick from there on where `bp` holds:

```python
o = merge(bp, when(bp, i), whennot(bp, post(lambda: o)))
```

With `i = [2, 6, 8, 5, 1, 4]` and
`bp = [False, False, True, True, False, True]`, a `Domain.SCOTT` run gives
`[8, 8, 8, 5, 4, 4]`.

- **Causality**: Under `Domain.SCOTT`, the data input of `post` breaks
  cycles ([`psyre.analysis`](analysis.md#which-edges-break-cycles)), so
  `check_causality` accepts a recurrence through `post`; under
  `Domain.KAHN` it raises `CausalityError`.
- **Cutting the cycle**: Among the primitives, only `merge`, `when`, and
  `whennot` cut a cycle through `post`, as they read only the input they
  select ([cursor discipline](sync_primitives.md#rate-changing--multiplexing-cursor-discipline));
  `ifthenelse`, `switch`, and `@psyre_comb` functions read all their inputs.
  A cycle that nothing cuts, such as `o = ifthenelse(c, i, post(lambda: o))`
  or `o = post(lambda: o) + 1`, gives only `Bottom`, and
  `Scheduler.truncated` is set.

If a cycle goes through a `fby` and contains more `post` than `fby`, some of
its values are not computed: they are `Bottom`, and `Scheduler.deadlocked` is
set. The same holds for any lifted function that is not declared pure via
`pure=True`, the default being `False` for user callables.

## Public API Reference

`psyre.sync_scott_primitives` is not re-exported from top-level `psyre`: it
is imported for its registration, and `psyre.post` dispatches to it under
`Domain.SCOTT`.

- **Per-tick loops (`@psyre_loop(..., any_order=True)`, Stage-1 user
  signature first)**:
  - `post(i, n=1, *, name='')`: At an active tick, the input value at the
    `n`-th active tick after it; at an inactive tick, `Absent`. *(Stage-2
    kernel: `(o_stream, i_stream, *, n=1)`)*

## See Also

- [`psyre.sync_primitives`](sync_primitives.md) — Every other `Timing.SYNC` primitive, and the `post` of `Domain.KAHN`
- [`psyre.scott`](scott.md#active-ticks-nth_active_tick) — Per-tick computations and the answers of `nth_active_tick`
- [`psyre.common`](common.md#execution-settings-timing--domain) — Primitive registry, `psyre_loop(..., any_order=True)`, and `nth_active_tick`
- [`psyre.analysis`](analysis.md#which-edges-break-cycles) — Instantaneous edges of `check_causality`
