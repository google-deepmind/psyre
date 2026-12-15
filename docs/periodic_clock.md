# Dependent & Polymorphic Periodic Clocks

Run-length-encoded periodic clock algebra (`psyre.periodic_clock`), source-level
clock combinators and constraints (`psyre.clock_expr`), dependent/polymorphic
n-synchronous inference (`psyre.clock_solver`), and Stage-1/Stage-2 buffer
execution and lowering (`psyre.clock_lowering`).

## Overview & Role

Psyre extends classical synchronous Colaço-Pouzet clock unification
([`psyre.clock`](clock.md)) with **dependent and polymorphic periodic
n-synchronous clocks** (inspired by n-Synchronous Kahn Networks and dependent
periodic clock calculi):

- **Periodic boolean words (`psyre.periodic_clock`)**: Run-length-encoded
  eventually periodic boolean sequences `u(v)*` / `uv*` (`PeriodicWord`,
  `P('...')`), supporting exact subsampling composition (`flatten`), inverse
  subsampling (`left_unify`, `right_unify`), exact asymptotic rate
  (`same_asymptotic_rate`), minimum causal delay (`min_causal_shift`), and
  universal bounded buffer sizing (`max_clock_delay`, `universal_buffer_cap`,
  `is_strict_moore`).
- **Pythonic clock expressions & constraints (`psyre.clock_expr`)**: Direct
  Python combinators (`ClockVar`, `ClockSym`, `clk`, `clock_on` /
  `clock_expr.clock`, `>>`, `~`) paired with `P('...')` literals, stream
  annotations (`with_clock`, `check_clock`, `Stream(..., clock=...)`, and PEP
  526 annotations in [`psyre.equations`](equations.md)), and clock constraints
  (`clock_eq`, `assume_exclusive`, `check_exclusive`, `check_partition`).
- **Dependent & polymorphic solver (`psyre.clock_solver`)**: Four-priority
  unification (`P1`–`P4`) with automatic `RIGHT_DRAIN` / `LEFT_DRAIN` stream
  unifiers, a five-rule compositional exclusivity and partition prover, Tarjan
  SCC condensation with Bellman–Ford left-shift propagation, and automatic
  sizing of explicit clock-adapting `buffer(...)` sites (`wire`, `shift_reg`, or
  `moore`/`mealy` FIFO).
- **Direct Stage-2 execution & Stage-1 lowering (`psyre.clock_lowering`)**:
  `build_graph` keeps abstract `buffer(...)` nodes intact and
  [`Scheduler.run_graph`](scheduler.md) executes them directly from
  `ClockAnalysis.buffer_plan(node)` (automatically invoking
  `materialize_unifiers` only when `clocks.unifiers` is non-empty), while
  `lower_buffers(graph, clocks)` provides an explicit Stage-1 graph-to-graph
  lowering pass for IR inspection, visualization, and downstream tools.

## Syntax & Combinators (`psyre.periodic_clock` & `psyre.clock_expr`)

### Periodic Words and `P` Literals

Periodic boolean words use Psyre's caret-free clock notation (`t`/`f` or
`1`/`0`, optional `()` around single characters, finite repeats `k`, infinite
period `*`, parenthesized repeated digits `(0)k`/`(1)k`, and `.` before
concatenated digits such as `0.1` or `(0)4.1*`; `[]` brackets are reserved for
static streams):

```python
from psyre import P, PeriodicWord, always, burst, delay, every, never

w_even = P('(tf)*')         # 1, 0, 1, 0, ...  (rate 1/2); also P('(1.0)*')
w_odd = P('(ft)*')          # 0, 1, 0, 1, ...  (rate 1/2); also P('(0.1)*')
w_delay2 = P('f2t*')        # 0, 0, 1, 1, ...  == delay(2); also P('(0)2.1*')
w_burst = burst(2, 4)       # P('(t2f2)*'), rate 1/2
w_every = every(3, phase=1) # P('(ftf)*'), rate 1/3
w_never = never()           # P('f*') (or P('(f)*'), P('0*')), rate 0
w_always = always()         # P('t*') (or P('(t)*'), P('1*'), P('base')), rate 1
```

`PeriodicWord` stores canonicalized run-length-encoded `(prefix, period)` tuples
so operations such as `delay(1000)` and `flatten(w1, w2)` stay compact even for
large repeat counts, and converts directly to a symbolic
[`StaticSequence`](static_stream.md) via `word.to_static_sequence()`.

### Clock Expressions, Annotations & Constraints

```python
from psyre import (
    BASE_CLOCK_EXPR,
    ClockSym,
    ClockVar,
    P,
    Stream,
    assume_exclusive,
    buffer,
    build_graph,
    check_clock,
    check_exclusive,
    check_partition,
    clk,
    clock_eq,
    clock_on,
    shift_reg,
    when,
    with_clock,
)

# Concrete dependent + periodic refinement (`>>` chains outer-to-inner
# left-to-right: `clock_on(c) >> P('(tf)*')`,
# `P('ft*') >> clk(on_c) >> P('(ft)*')`). Note that a leading literal
# `delay(k) >> E` / `P('fkt*') >> E` shifts `E` left in time by `k` cycles,
# whereas general `p >> q` refines `p` by subclock `q`. (The `clock` submodule
# stays unshadowed at top level; `from psyre.clock_expr import clock` is also
# available directly.)
def prog():
  c = Stream([True, False, True, True], name='c')
  on_c = when(c, Stream([1, 2, 3, 4]))
  in_s = when(P('(tf)*'), on_c)
  out_s = buffer(in_s, to=P('ft*') >> clk(on_c) >> P('(ft)*'))

  # Polymorphic variables and explicit unification / verification constraints:
  m, s = ClockVar('m'), ClockVar('s')
  is_in = Stream([False, True, False, True], period=[False], name='is_in', clock=m)
  in_stream = when(is_in, Stream([0, 3, 0, 5], period=[0], clock=m))
  clock_eq(clk(in_stream), s >> P('(tf)*'))
  return out_s, in_stream

graph = build_graph(prog)
```

- **`with_clock(stream, expr)`** (and `Stream(..., clock=expr)`): Constrains
  `stream` to match `expr`. Annotating a static `Stream` makes it monomorphic
  on `expr` (advancing only on `expr`'s active ticks).
- **`check_clock(stream, expr)`**: Post-inference assertion verifying that
  `stream`'s inferred clock equals `expr` modulo solved unifiers without adding
  a binding constraint.
- **`clock_eq(lhs, rhs)`**: Unifies two clock expressions (accepts zero-arg
  `lambda:` thunks for forward references).
- **`assume_exclusive(*clocks)` / `check_exclusive(*clocks)` /
  `check_partition(parent, *clocks)`**: Records or verifies pairwise mutual
  exclusivity and exhaustive partitioning of subclock expressions.

In [`psyre.equations`](equations.md), PEP 526 annotations whose evaluated value
is a `ClockExpr`, `PeriodicWord`, or `Clock` are translated automatically into
`with_clock(stream, expr)` (note: PEP 526 annotations require runtime
evaluation; modules using `from __future__ import annotations` stringify
annotations and should use `with_clock(...)` or `Stream(..., clock=...)`
explicitly):

```python
from psyre import P, Stream, when
from psyre.equations import psyre_equations

with psyre_equations() as prog:
  class Paced:
    x: P('(tf)*') = when(P('(tf)*'), Stream([1, 2, 3, 4]))
    __output__ = x
```

## Clock-Adapting `buffer(...)` & `shift_reg(...)`

Automatic delay and bounded FIFO sizing runs **only at explicit abstract
`buffer(...)` sites** (`buffer(x, *, to=..., delay=..., max_size=None,
ordering='auto')`), keeping all implicit stream equations strictly synchronous:

| Buffer Form | Inferred `BufferPlan` | Semantics & Causality |
|---|---|---|
| `in_clock == out_clock` | `kind='wire'`, `size=0` | Zero-delay pass-through (elided by `lower_buffers`). |
| Same periodic word, `out_left_shift > in_left_shift` (and `max_size` allows) | `kind='shift_reg'`, `stages=k`, `ordering='moore'` | `k`-stage synchronous shift register (`Absent`-preserving under `SYNC`, presence-tracked under `KAHN`). **Cycle-breaking** (`stages >= 1`). |
| Different periodic words on a shared dependent base spine `B` (equal asymptotic rate) | `kind='fifo'`, `size=L`, `ordering='moore' \| 'mealy'` | Bounded lossless FIFO sized by the universal buffer theorem. `'moore'` dequeues before enqueuing (**cycle-breaking**); `'mealy'` bypasses directly when empty (**instantaneous** on bypass ticks). |

Explicit **`shift_reg(i, stages=1)`** shifts any stream (including strictly
subclocked streams) by `stages` ticks of its execution clock (`base` outside
arm scopes, or the enclosing arm clock inside `match`/`automaton`), prepending
`delay(stages)` (`f<stages>t*`) to the stream's clock and flushing in-flight
slots to `Absent` on reset.

## Stream Unifiers (`RIGHT_DRAIN` / `LEFT_DRAIN`) & Lowering

When unifying a dependent subclock on one polymorphic variable against an
infinitely active periodic word on another (`?m >> clock(u) == ?s >> V`), the
solver synthesizes a **`StreamUnifier`** introducing a shared supersampling
base `?b` and two boolean control symbols `(usup, vsup)`:

- **`RIGHT_DRAIN`**: `?m := ?b >> clock(usup)`, `?s := ?b >> clock(vsup)`, with
  the equational law `?b >> clock(usup) >> clock(u) == ?b >> clock(vsup) >> V`
  and universal exclusivity `exclusive(?b >> clock(usup), ?b >> clock(vsup) >>
  ~V)`.
- **`LEFT_DRAIN`**: Symmetric controller when the periodic word appears on the
  left-hand side.

### Solver & Step Types (Re-Exported from `psyre`)

- **`PeriodicStep(word, reset_scope=(), selector=None, negated=False)`**:
  Concrete periodic refinement step carrying an RLE `PeriodicWord` and its
  enclosing reset scope.
- **`ClockSymStep(name, uid, negated=False)`**: Abstract boolean clock symbol
  step produced by user `ClockSym`s or synthesized stream unifiers.
- **`BufferPlan`**: Frozen plan (`kind`, `size`, `stages`, `ordering`,
  `base_clock`, `in_clock`, `out_clock`, `in_word`, `out_word`,
  `in_left_shift`, `out_left_shift`, `reset_scope`, `is_cycle_breaking`)
  attached per abstract `buffer` node on `ClockAnalysis.buffer_plan(node)`.
- **`StreamUnifier`**: Frozen specification of a synthesized `RIGHT_DRAIN` or
  `LEFT_DRAIN` supersampling controller (`lhs_sup`, `rhs_sup`, `dep_steps`,
  `periodic_word`, `base_var`, `parent_prefix`).
- **`ClockContext`**: Unification and equational prover context exposed via
  `ClockAnalysis.clock_context`.

### Stage-1 Lowering API (`psyre.clock_lowering`)

- **`stream_unifier_controller(u_stream, word, *, kind='RIGHT_DRAIN',
  name='') -> tuple[Stream, Stream]`**: Emits the concrete 3-equation (4-node)
  Moore supersampling controller (`usup = fby(V[0], v_next)`, `vsup =
  merge(usup, u_pred, True)`, `v_next = merge(vsup, V[1:], whennot(vsup,
  usup))`) directly in Stage 1.
- **`materialize_unifiers(graph, clocks, *, sym_streams=None) -> Graph`**:
  Replaces every synthesized `StreamUnifier` in `clocks.unifiers` with its
  concrete controller, instantiates unifier-scoped monomorphic static streams,
  and inserts domain-crossing `merge`/`when` bridges. Returns `graph` unchanged
  when `clocks.unifiers` is empty. Pass `sym_streams` (mapping `ClockSym` or
  symbol name to concrete boolean `Stream`) to bind user-defined abstract
  `ClockSym`s.
- **`lower_buffers(graph, clocks, *, sym_streams=None) -> Graph`**: First
  materializes any unifiers, then rewrites every abstract `buffer` node into a
  wire alias, concrete `shift_reg`, or concrete 3-arg `buffer(x, i_p, o_p,
  size=L, ordering=...)`. Returns `graph` unchanged when already concrete.

### Direct Stage-2 Simulation

`Scheduler.run` and `Scheduler.run_graph` do **not** require calling
`lower_buffers` first: `Scheduler._execute` invokes `materialize_unifiers`
automatically only when `clocks.unifiers` is non-empty, executes abstract
`buffer` nodes directly from `ClockAnalysis.buffer_plan(node)` under
`Domain.KAHN` (tracking dependent/periodic base clocks via an internal
`_ClockTracker`) or lowers them automatically before `ScottEngine` execution
under `Domain.SCOTT`, and produces bit-for-bit identical traces to
`lower_buffers(graph, clocks)` across `Timing.SYNC` (`Domain.KAHN` and
`Domain.SCOTT`) and `Timing.ASYNC`.

## See Also

- [`psyre.clock`](clock.md) — Core synchronous clock calculus, `Clock`,
  `ClockAnalysis`, and `@psyre_node` signature dumps
- [`psyre.analysis`](analysis.md) — Causality checking with cycle-breaking
  Moore buffers and `shift_reg`
- [`psyre.sync_primitives`](sync_primitives.md) &
  [`psyre.async_primitives`](async_primitives.md) — Stage-2 `shift_reg` and
  `moore`/`mealy` `buffer` kernels
- [`psyre.equations`](equations.md) — PEP 526 stream clock annotations
- [`psyre.visualize`](visualize.md) — Rendering `shift_reg` and inferred
  `BufferPlan` schematics
