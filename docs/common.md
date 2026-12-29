# `psyre.common`

Shared runtime infrastructure bridging Stage-1 graph elaboration and Stage-2
execution: sentinels, `Timing` and `Domain` enums, tag/selector algebra, Stage-1
scope stacks, node decorators, structural step equivalence, suspension helpers
(`pull`, `pull_all`, `nth_active_tick`, `wait_horizon`), and the 23 core
primitive dispatchers.

## Overview & Role

`psyre.common` is the shared contract layer sitting directly above
[`psyre.payload`](payload.md). Both Stage-1 modules (`stream`, `graph`,
`builder`, `match`, `automaton`, `clock`, `optimization`) and Stage-2 modules
(`sync_primitives`, `async_primitives`, `scheduler`,
`scott`) depend on `psyre.common`, while `psyre.common` avoids circular
imports back into `stream`, `graph`, or `scheduler` by communicating through
`ContextVar` slots (`active_builder`, `active_scheduler`) and internal
protocols.

## Design & Key Invariants

### Sentinels: `Absent`, `Bottom`, `None`, `UNSET`, and `UNREADY`

Psyre separates five distinct concepts so ordinary Python `None` remains a
first-class payload value on every stream:

| Value | Role & Contract |
|---|---|
| `Absent` | Synchronous clock-absence marker emitted on inactive subclock ticks under `Timing.SYNC` (never emitted under `Timing.ASYNC`). Forbidden in static streams, `RingBuffer`, and as a return/yield value from `@psyre_comb`/`@psyre_sequ` (`TypeError`). |
| `Bottom` | Undefined/uninitialized slot marker (empty `RingBuffer` slots, uninitialized internal primitive state, and unfilled `Timing.SYNC` trace slots below `horizon` that may refine to concrete values or `Absent` on `resume()`). Never written to a [`SlotChannel`](stream.md#slotchannel) (`push(Bottom)` raises `TypeError`; observing `Bottom` on `pull()` raises `RuntimeError`). |
| `None` | Ordinary valid stream payload value (e.g., `pre` initial values, `current` default, valid buffered element). |
| `UNSET` | Internal marker distinguishing omitted optional arguments (such as `default=UNSET` in `merge`/`switch`) from explicit `default=None`. |
| `UNREADY` | Returned synchronously by [`StreamPort.try_pull_ready()`](stream.md#streamport) when a dynamic slot has not been filled yet. |

`Absent` and `Bottom` are singleton instances of `_Sentinel` (`__bool__ ->
False`, `__eq__ -> False` even for `x == x`, `__hash__ = None`). Always test
them with identity (`is Absent` / `is Bottom`).

### Execution Settings: `Timing` & `Domain`

Two independent enums configure graph construction and execution. A
[`Graph`](graph.md#execution-settings-timing-domain) stores both;
`GraphBuilder` and `Scheduler` expose them as `timing` and `domain`:

- **`Timing`** (whether streams carry `Absent`): `Timing.SYNC` streams are
  synchronous (Lustre-style), slot `k` being tick `k` on every stream and
  holding `Absent` where the stream's clock is inactive; `Timing.ASYNC` streams
  are asynchronous (Kahn Process Network-style) and hold their present values
  only.
- **`Domain`** (in which order the values of a stream are computed):
  `Domain.KAHN` (the default) computes them in index order, value `k + 1` after
  value `k`; `Domain.SCOTT` computes them slot by slot, in any order, value `k`
  possibly waiting for value `k + 1`.
- **Primitive registry by timing**: `primitives_registry` maps each `Timing` to
  a primitives module (`sync_primitives` registers under `Timing.SYNC`,
  `async_primitives` under `Timing.ASYNC`). Each `make_primitive` dispatcher
  takes the active `GraphBuilder`'s timing (an unspecified `None` timing
  dispatches as `Timing.SYNC`), looks the name up under `timing`, and raises
  `RuntimeError` (`'<name> is not supported under Timing.<X>.'`) when no
  implementation is registered. Under `Domain.SCOTT`, Stage-2 execution
  dispatches built-in `post` nodes to the per-tick kernel in
  [`psyre.scott`](scott.md), so any Stage-1 `Graph` can execute under either
  domain. `unwrap_inst_func` (on a primitive dispatcher) and the optimizer's
  in-place rewrites to `switch` / `ifthenelse` look the name up by timing
  (`_registered_primitive` / `get_primitive_step_func`).
  `require_sync_semantics` likewise tests the timing.
- **All four `(Timing, Domain)` combinations implemented**: Both `Domain.KAHN`
  and `Domain.SCOTT` run under both `Timing.SYNC` and `Timing.ASYNC` on the
  unified event-loop-free [`RuntimeEngine`](scott.md#runtimeengine).
- **Type checks on entry**: `require_timing_and_domain(caller, timing, domain,
  ...)` raises `TypeError` (naming `caller`, the argument, and the enum's
  members) unless `timing` is a `Timing` and `domain` a `Domain`. `Graph`,
  `GraphBuilder`, `build_graph`, `Scheduler`, `Scheduler.open`,
  `Scheduler.run`, `Scheduler.run_graph`, and `RuntimeEngine` call it on entry;
  `Graph`, `GraphBuilder`, `build_graph`, `Scheduler.open`, and `Scheduler.run`
  accept `timing=None` (an unspecified timing, which runs as `Timing.SYNC`),
  while `Scheduler`, `Scheduler.run_graph`, and `RuntimeEngine` require an
  explicit `Timing`. For `build_graph`, `Scheduler.open`, and `Scheduler.run`
  (`forwards_kwargs=True`), the message adds that `timing=` and `domain=` are
  arguments of the entry point itself and are not passed on to the program's
  `**kwargs`.

### Type-Disambiguated Tag & Selector Algebra

Python equates `True == 1` and `False == 0`, which would corrupt discrete tag
dispatch when `bool` and `int` tags mix. `psyre.common` prevents collisions via:

- `tag_key(tag) -> (is_bool, normalized_tag)`: normalizes NumPy `np.bool_` and
  0-D boolean `np.ndarray` to Python `bool`, separating `(True, True)` from
  `(False, 1)`.
- `WhenSelector` (frozen dataclass): inspectable tag predicate (`is_boolean`,
  `values: frozenset[TagKey]`, `negated`) driving `when`, `ClockStep`, and
  optimizer simplifications. `normalize_when_selector` folds boolean-domain
  tagged selectors against `BOOL_DOMAIN = {(True, True), (True, False)}`.
- `MergeSelector` (frozen dataclass): inspectable branch-index lookup
  (`is_boolean`, frozen `MappingProxyType` `arms`, optional `default_index`).
  Raises `KeyError` on unhandled discrete tags when `default_index is None`, and
  derives each arm's `WhenSelector` via `arm_selector(arm_index)`.

### Stage-1 Scope Stacks

Stage-1 constructs track lexical nesting via `ContextVar` tuples:

- `reset_stack`: enclosing `with reset(r):` condition streams.
- `prefix_stack`: enclosing `@psyre_node(name)` / `automaton(name=...)` segments
  stored as `(segment_name, reset_depth)` pairs so inner resets know their
  enclosing hierarchy.
- `node_scope_stack`: enclosing `@psyre_node` invocation IDs stored as
  `(scope_id, reset_depth)` pairs so every created `Node` records its lexical
  [`NodeScope`](graph.md#nodescope) ancestry and entry reset depth.
- `arm_stack`: enclosing `ArmScope` tokens (compared by object identity,
  `eq=False`, storing `cond`, `selector`, `reset_depth`, `prefixes`, and
  `node_scopes`).
- `CapturedEnv.capture()` / `.restore()` snapshots and restores all four stacks
  around deferred Stage-1 thunks and `match`/`automaton` arm outputs.

### Single-Step `Thunk` & `force_thunk`

Forward references use either a strictly zero-argument Python function
(`lambda: ...`) or a [`Thunk`](#thunks-tags--validation) instance/subclass
(such as the internal forward-reference proxy in
[`psyre.equations`](equations.md)).
`Thunk` accepts any synchronous callable taking no required arguments
(including `lambda i=i: ...` and `functools.partial(...)`), snapshots
`CapturedEnv`, memoizes its result, detects cycles (`RecursionError`,
overridable via `_cycle_error_cls`), and unwraps chained concrete `Thunk`s
when forced. `force_thunk(val)` performs one forcing step and rejects nested
thunks or returned callables with `TypeError`, enforcing first-order streams and
preventing double-thunk escape bugs.

### Node Decorators & Cache-Free Structural CSE (`same_step_func`)

- `@psyre_loop(step_func, *, prepare=None, stateful=False, any_order=False)`:
  registers a low-level coroutine or async-generator primitive. Explicit
  `stateful=True` is used for factories like `fby`/`pre` that return an async
  generator without being `async def` generator functions themselves.
  `any_order=True` (read by `is_any_order_step_func`) declares that the step
  function keeps nothing between ticks, neither in variables nor in the
  cursors of its ports. Under `Domain.SCOTT` it runs
  [per tick](scott.md#two-ways-to-run-a-node); under
  `Domain.KAHN` the mark is ignored. Only the Scott-domain engine and
  `Scheduler` read it: a marked async generator stays stateful
  (`Node.is_stateful`) for the clock checker, `lower_resets`, and the
  optimizer.
- `@psyre_comb(..., nout=None, static_argnums=(), static_argnames=(), static_literals=True)`:
  lifts a pure stateless Python function into a Stage-1 node (always pure and
  eligible for clock-preserving CSE; use `@psyre_sequ` for stateful or impure
  operations). Arities 0, 1, and 2 on flat inputs take an unrolled inline fast
  path using `StreamPort.try_pull_ready()`; nested PyTrees or static arguments
  compile into a [`CombCallPlan`](payload.md#pytree-registry--combcallplan).
  Always pulls all inputs before checking `Absent` so port cursors and EOF
  barriers remain aligned under `SYNC`.
- `@psyre_sequ(...)`: lifts a Python generator function into a resettable
  stateful async-generator node. Instantiates and primes (`next(gen)`) the
  generator on `start`, feeds subsequent ticks via `gen.send(...)`, skips
  `Absent` ticks without advancing or resetting the generator, closes previous
  generators cleanly on reset and task exit (`gen.close()`), and rejects dynamic
  leaves inside `kwargs` (`TypeError`, since `send()` only carries positional
  values).
- **Step-function identity (`same_step_func`)**: Rather than matching nodes by
  string `node.op` names (which fails when user functions collide with built-in
  names) or caching closure factories with `lru_cache`, `same_step_func(a, b)`
  compares `make_comb_step_func` closures structurally: identical code object,
  equivalent `_psyre_inst_func` (including bound Python methods and bound C
  methods like `np.add.reduce` compared by `__self__` identity without invoking
  user `__eq__`), and pointer-identical `__dict__` metadata tags (`_psyre_pure`,
  `_psyre_returns_scalar`, `_psyre_jax_backend`, `_psyre_jax_primitive`).
- **Logging hygiene**: `logger = logging.getLogger('psyre')` sets
  `propagate = False` and attaches a handler without mutating the root logger.

### Later Active Ticks (`nth_active_tick`)

`await nth_active_tick(port, n)` returns the `n`-th tick after the cursor of
`port` at which `port`'s node is active. Like `pull` and `wait_horizon`, it
reaches the active [`RuntimeEngine`](scott.md#active-ticks-nth_active_tick)
directly through the ambient scheduler, which answers it only under
`Domain.SCOTT` and only for the output port of an async generator marked
`any_order`. It raises `RuntimeError` otherwise:
`'nth_active_tick() requires an active Scheduler run.'` when there is no active
scheduler, `'nth_active_tick() requires a Domain.SCOTT run.'` under
`Domain.KAHN`, and a message naming `@psyre_loop(any_order=True)` for any other
port. In a `Domain.SCOTT` run, an `n` that is not an integer >= 1 raises
`ValueError` (`'n must be an integer >= 1, got <n>.'`). `post` calls it when
executed under `Domain.SCOTT` in [`psyre.scott`](scott.md).

## Public API Reference

### Sentinels, Enum, Logger & Registries

- `Absent`, `Bottom`: Singleton `_Sentinel` markers *(re-exported from `psyre`)*.
- `UNSET`, `UNREADY`: Internal sentinel objects.
- `Timing`: `Enum` with members `Timing.SYNC` and `Timing.ASYNC`; `Domain`:
  `Enum` with members `Domain.KAHN` and `Domain.SCOTT` *(both re-exported from
  `psyre`; see [Execution Settings](#execution-settings-timing--domain))*.
- `require_timing_and_domain(caller: str, timing: Any, domain: Any, *, timing_may_be_none: bool = False, forwards_kwargs: bool = False) -> None`.
- `logger`: Module logger `'psyre'` *(re-exported from `psyre`)*.
- `BOOL_PRODUCER_OPS`, `BOOL_BINARY_OPS`, `BOOL_DOMAIN`, `TagKey`, `PrepareFn`,
  `primitives_registry: dict[Timing, dict[str, Any]]`.
- `register_primitives(timing: Timing, module: Any) -> None`
  *(re-exported from `psyre`)*.

### Thunks, Tags & Validation

- `class Thunk(fn, *, desc='<thunk>', env=None, allow_literal=True)`
  *(re-exported from `psyre`)*: Concrete, memoized, cycle-checked,
  `CapturedEnv`-capturing Stage-1 deferred thunk (exposing `__psyre_force__()`
  and `is_resolved`; subclasses may also override `__psyre_force__` directly).
- `is_thunk(val: Any) -> bool`, `force_thunk(val: Any) -> Any` *(re-exported
  from `psyre`)*.
- `reject_sentinel(value: Any, *, label: str = 'Stream value') -> None`.
- `tag_key(tag: Any) -> TagKey`,
  `normalize_tag_keys(values: Any, label: str) -> tuple[tuple[Any, ...],
  frozenset[TagKey]]`,
  `matches_tag(selector_value: Any, target_tag: Any) -> bool`,
  `format_tag(value: Any, max_len: int | None = None) -> str` (balances open
  delimiters/quotes on truncation),
  `tag_sort_key(item: TagKey) -> tuple[str, str]`.
- `callable_name(fn, default='') -> str`, `unwrap_inst_func(fn) -> Callable`,
  `prepare_iterated_n(n: int, op_name: str = 'iterated op') -> int`.
- `class WhenSelector(is_boolean=True, values=frozenset(), negated=False)` with
  `__call__(tag) -> bool`; helpers `normalize_when_selector`,
  `selector_from_norm`, `is_tautological_selector`,
  `when_selector_matches_const`.
- `class MergeSelector(is_boolean, arms=..., default_index=None)` with
  `__call__(tag) -> int` and `arm_selector(arm_index) -> WhenSelector`.
- `prepare_*` argument normalizers: `prepare_when`, `prepare_whennot`,
  `prepare_merge`, `prepare_switch`, `prepare_fby`, `prepare_pre`,
  `prepare_morph`, `prepare_post`, `prepare_buffer`, `prepare_auto`,
  `prepare_shift`,
  `prepare_current`, `prepare_counter`, `prepare_prefix_sum`, `prepare_scan`.

### Stage-1 Contexts, Scopes & Control Records

- `ContextVar`s: `active_builder`, `active_scheduler`, `reset_stack`,
  `prefix_stack`, `node_scope_stack`, `arm_stack`.
- Scope managers: `push_reset(r_stream)` (aliased as `reset`, *re-exported from
  `psyre`*), `push_prefix(prefix)`, `push_node_scope(scope_id)`,
  `push_arm(arm)`.
- Data classes & helpers: `ArmScope`, `remap_arm_scopes`, `CapturedEnv`
  (`.capture()`, `.restore()`).
- Phase/semantics guards: `is_building() -> bool`, `require_builder()`,
  `require_sync_semantics(construct: str = '') -> None` *(re-exported from
  `psyre`)*.

### Runtime Execution & Decorators

- `async def pull(stream: StreamPort) -> Any`,
  `async def pull_all(*args: StreamPort) -> tuple[Any, ...]`.
- `async def nth_active_tick(port: StreamPort, n: int) -> int`: The `n`-th
  tick after the cursor of `port` at which its node is active, under
  `Domain.SCOTT` only (see
  [Later Active Ticks](#later-active-ticks-nth_active_tick)).
- `async def wait_horizon(index: int) -> None`: Suspends until the active
  scheduler's horizon exceeds `index`.
- Decorators *(re-exported from `psyre`)*:
  - `psyre_loop(step_func=None, *, prepare=None, stateful=False, any_order=False)`
  - `psyre_comb(func=None, *, prepare=None, nout=None, static_argnums=(), static_argnames=(), static_literals=True)`
  - `psyre_sequ(inst_func=None, *, prepare=None, nout=None, static_argnums=(), static_argnames=(), static_literals=True)`
  - `psyre_node(name: str | Callable = '')` (usable bare as `@psyre_node`,
    defaulting the prefix to `fn.__name__`, or parameterized as
    `@psyre_node('prefix')`; records a [`NodeScope`](graph.md#nodescope) on the
    active `GraphBuilder` with bound formal inputs and return leaves)
- Step-function helpers & predicates: `make_comb_step_func` (always pure),
  `make_sequ_step_func` (stateful wrapper for impure callables),
  `same_step_func`, `emit_comb_node`, `is_pure_step_func` *(re-exported)*,
  `is_sequ_call_step_func`, `is_side_effect_step_func`,
  `is_builtin_scalar_step_func`, `mark_builtin_scalar_op`,
  `is_stateful_step_func`, `is_any_order_step_func`, `is_step_of`,
  `is_builtin_primitive_step`, `make_primitive`, `emit_when`.

### Primitive Dispatchers (Re-Exported from `psyre`)

All 23 built-in stream combinators expose attached `inspect.Signature` objects
matching their Stage-1 keyword parameter names and dispatch dynamically to the
active `GraphBuilder`'s registered `Timing` implementation (`sync_primitives`
or `async_primitives`):

`auto`, `buffer`, `counter`, `current`, `fby`, `ifthenelse`, `is_`, `is_not`,
`merge`, `morph`, `pack_stream`, `post`, `pre`, `prefix_sum`, `scan`,
`shift`, `switch`, `to_bool`, `to_float`, `to_int`, `unpack_stream`, `when`,
`whennot`.

## See Also

- [`psyre.payload`](payload.md) — First-order payload validation and `CombCallPlan`
- [`psyre.sync_primitives`](sync_primitives.md) and [`psyre.async_primitives`](async_primitives.md) — Stage-2 kernel implementations
- [`psyre.builder`](builder.md) — Stage-1 `GraphBuilder` and `lower_resets`
- [`psyre.scott`](scott.md) — Unified `RuntimeEngine` dispatching per-tick `post` and answering `nth_active_tick` and `wait_horizon`
