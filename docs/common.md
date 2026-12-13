# `psyre.common`

Shared runtime infrastructure bridging Stage-1 graph elaboration and Stage-2
execution: sentinels, `Timing` and `Domain` enums (with the former `Semantics`
spelling), tag/selector algebra, Stage-1 scope stacks, node decorators,
`RingBuffer`, structural step equivalence, the start-flag rule of stateful
nodes, the request for later active ticks, and the 21 core primitive
dispatchers.

## Overview & Role

`psyre.common` is the shared contract layer sitting directly above
[`psyre.payload`](payload.md). Both Stage-1 modules (`stream`, `graph`,
`builder`, `match`, `automaton`, `clock`, `optimization`) and Stage-2 modules
(`sync_primitives`, `kahn_primitives`, `sync_scott_primitives`, `scheduler`,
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
| `Absent` | Synchronous clock-absence marker emitted on inactive subclock ticks under `Semantics.SYNC` (never emitted under `Semantics.KAHN`). Forbidden in static streams, `RingBuffer`, and as a return/yield value from `@psyre_comb`/`@psyre_sequ` (`TypeError`). |
| `Bottom` | Undefined/uninitialized slot marker (empty `RingBuffer` slots, uninitialized internal primitive state, post-horizon EOF trace padding, and slots a [`Domain.SCOTT`](scott.md) run leaves unfilled). Never written to `Stream.seq` (`Stream.push(Bottom)` raises `TypeError`; observing `Bottom` on `pull()` raises `RuntimeError`). |
| `None` | Ordinary valid stream payload value (e.g., `pre` initial values, `current` default, valid buffered element). |
| `UNSET` | Internal marker distinguishing omitted optional arguments (such as `default=UNSET` in `merge`/`switch`) from explicit `default=None`. |
| `UNREADY` | Returned synchronously by `StreamPort.try_pull_ready()` when a dynamic slot has not been pushed yet (and by [`ScottPort.try_pull_ready()`](scott.md#scottport) when it has not been filled yet). |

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
- **Primitive registry by timing and domain**: `primitives_registry` maps each
  `Timing` to a primitives module (`sync_primitives` registers under
  `Timing.SYNC`, `kahn_primitives` under `Timing.ASYNC`), and a
  `(Timing, Domain)` pair to a module whose primitives replace those of the
  timing in that domain only (`register_domain_primitives`;
  [`sync_scott_primitives`](sync_scott_primitives.md), holding `post`,
  registers under `(Timing.SYNC, Domain.SCOTT)`). Each `make_primitive`
  dispatcher takes the active `GraphBuilder`'s timing (an unspecified `None`
  timing dispatches as `Timing.SYNC`) and domain, looks the name up under
  `(timing, domain)` first, then under `timing`, so the step function is
  chosen when the graph is built, and raises `RuntimeError` (`'<name> is not
  supported under Timing.<X>.'`) when no implementation is registered.
  `unwrap_inst_func` (on a primitive dispatcher) and the optimizer's in-place
  rewrites to `switch` / `ifthenelse` look the name up in the same way, with
  the builder's or the graph's timing and domain (`_registered_primitive`).
  `require_sync_semantics` likewise tests the timing.
- **`Domain.SCOTT` under `Timing.SYNC` only**:
  `require_implemented_domain(timing, domain)` raises `NotImplementedError` for
  `Domain.SCOTT` under `Timing.ASYNC`; under `Timing.SYNC` (or an unspecified
  timing), a `Domain.SCOTT` graph runs on the
  [Scott-domain engine](scott.md). It is called by `GraphBuilder.__init__`
  (on the `Graph` it builds or extends, hence by `build_graph`,
  `Scheduler.run`, and standalone `psyre_equations`), by `Scheduler.__init__`
  (hence by `Scheduler.run_graph`), and on assignment of
  `Scheduler.semantics`. A `Graph` itself may hold `Domain.SCOTT` under either
  timing.
- **Type checks on entry**: `require_timing_and_domain(caller, timing, domain,
  ...)` raises `TypeError` (naming `caller`, the argument, and the enum's
  members) unless `timing` is a `Timing` and `domain` a `Domain`. `Graph`,
  `GraphBuilder`, `build_graph`, `Scheduler`, and `Scheduler.run` call it on
  entry; all of them but `Scheduler` accept `timing=None` (an unspecified
  timing, which runs as `Timing.SYNC`). For `build_graph` and `Scheduler.run`
  (`forwards_kwargs=True`), the message adds that `timing=` and `domain=` are
  arguments of the entry point itself and are not passed on to the program's
  `**kwargs`.

### Former `Semantics` Spelling (`accepts_semantics`)

`Semantics` is the former single switch, kept for compatibility:
`Semantics.SYNC` stands for `Timing.SYNC` and `Semantics.KAHN` for
`Timing.ASYNC`, both in `Domain.KAHN`. `semantics_of(timing)` and
`timing_of(semantics, label)` translate between the two spellings (`timing_of`
raises `TypeError` on a non-`Semantics` value). Psyre itself tests only
`Timing` and `Domain`; the former spelling enters through two adapters:

- **`@accepts_semantics`** wraps `Graph.__init__`, `Graph.mark_resets_lowered`,
  `Graph.is_resets_lowered_for`, `GraphBuilder.__init__`, `build_graph`,
  `Scheduler.__init__`, `Scheduler.run`, `psyre_equations`, and
  `register_primitives`. A `semantics=s` keyword, or a `Semantics` member passed
  positionally where `timing` goes, reaches the function as the timing `s`
  stands for, plus `domain=Domain.KAHN` when the function has a `domain`
  parameter; `semantics=None` reaches it as `timing=None`. Passing `semantics`
  together with `timing` or `domain` raises `TypeError`, as does a `semantics`
  value that is not a `Semantics` member.
- **`semantics` attributes**: `Graph.semantics`, `GraphBuilder.semantics`, and
  `Scheduler.semantics` return `semantics_of(timing)`. Assigning
  `Graph.semantics` or `Scheduler.semantics` sets the timing the value stands
  for and leaves the domain unchanged (`TypeError` on a non-`Semantics` value;
  only `Graph.semantics` accepts `None`). `GraphBuilder.semantics` is read-only.

### Strict Lossless `RingBuffer`

`RingBuffer(size)` backs the `buffer` primitive in both `SYNC` and `KAHN`:

- Initializes `slots = [Bottom] * size` with write cursor `pull_idx = 0` and
  read cursor `push_idx = 0`.
- Using `Bottom` for empty/drained slots allows `None` to be buffered safely and
  distinguishes full (`slots[pull_idx] is not Bottom`) from empty
  (`slots[push_idx] is Bottom`) in `O(1)` time without a length counter.
- `enqueue(val)` (compatibility alias `pull(val)`, pulling from `i_stream`)
  rejects `Absent`/`Bottom` (`TypeError`) and raises `BufferError` on overflow
  without mutating indices or slots.
- `dequeue()` (compatibility alias `push()`, pushing to `o_stream`) raises
  `BufferError` on underflow without advancing `push_idx`, and resets each
  popped slot back to `Bottom`.
- `buffer` executes `enqueue` before `dequeue`, so simultaneous write and read
  passes through instantaneously on a non-full buffer (and raises `BufferError`
  on a full buffer).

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

### Stage-1 Scope Stacks & `BlockHandle`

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
- `active_block` + `BlockHandle(Mapping)`: collects optional block-level
  default outputs (before the first arm) and per-arm named outputs during
  `match`/`automaton` construction (rejecting reads before finalization,
  post-arm top-level writes, reserved `Mapping` names, and writes to `'state'`
  on `automaton()` handles), and exposes read-only merged `Stream` outputs
  (plus read-only `handle.state` on `automaton()` handles) once finalized.

### Single-Step `LazyThunk` & `force_thunk`

Forward references use either a strictly zero-argument Python function
(`lambda: ...`) or a [`LazyThunk`](#thunks-tags--validation) subclass (such as
[`psyre.equations.Thunk`](equations.md#thunk)). `force_thunk(val)` performs one
forcing step and rejects nested thunks or returned callables with `TypeError`,
enforcing first-order streams and preventing double-thunk escape bugs.

### Node Decorators & Cache-Free Structural CSE (`same_step_func`)

- `@psyre_loop(step_func, *, prepare=None, stateful=False, any_order=False)`:
  registers a low-level coroutine or async-generator primitive. Explicit
  `stateful=True` is used for factories like `fby`/`pre` that return an async
  generator without being `async def` generator functions themselves.
  `any_order=True` (read by `is_any_order_step_func`) declares that the step
  function keeps nothing between ticks, neither in variables nor in the
  cursors of its ports. Under `Domain.SCOTT` it runs
  [per tick](scott.md#two-ways-to-run-a-node-_runs_per_tick); under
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

### Start Flag of Stateful Nodes (`next_start_flag`)

`next_start_flag(pending, reset_values)` derives the `start` flag that a
stateful step function receives at each tick (see
[`sync_primitives`](sync_primitives.md#inactive-tick--reset-protocol)). Both
`Scheduler._run_node` and the [Scott-domain engine](scott.md) read the values
of the node's reset ports at the tick themselves and call it with them,
starting from `pending = True`:

- If any reset value is `Absent`, it returns `(Absent, pending)`: the tick is
  inactive, and a pending start (the tick-0 start, or a true reset seen on an
  inactive tick, such as an unlowered constant `True` sibling reset) is kept
  until the next active tick. Since `lower_resets()` lowers every
  non-1-periodic reset onto the node's clock, a reset is `Absent` exactly on
  the node's inactive ticks.
- Otherwise, any truthy reset value sets `pending`, and it returns
  `(pending, False)`: `True` restarts the step function, `False` continues
  it, and the pending start is consumed. With no reset ports, the flag is
  `True` at tick `0` and `False` afterwards.

### Later Active Ticks (`nth_active_tick`)

`await nth_active_tick(port, n)` returns the `n`-th tick after the cursor of
`port` at which `port`'s node is active. Like `pull`, it reaches the engine
through the active scheduler (`Scheduler.nth_active_tick`), but only the
[Scott-domain engine](scott.md#active-ticks-nth_active_tick) answers it, from
the node's clock, and only for the output port of an async generator marked
`any_order`. It raises
`RuntimeError` otherwise: `'nth_active_tick() requires an active Scheduler
run.'` when there is no active scheduler, `'nth_active_tick() requires a
Domain.SCOTT run.'` when it runs no Scott engine, and a message naming
`@psyre_loop(any_order=True)` for any other port. In a `Domain.SCOTT` run, an
`n` that is not an integer >= 1 raises `ValueError`
(`'n must be an integer >= 1, got <n>.'`). `post` calls it, and is registered
for `Domain.SCOTT` only
([`sync_scott_primitives`](sync_scott_primitives.md)).

## Public API Reference

### Sentinels, Enum, Logger & Registries

- `Absent`, `Bottom`: Singleton `_Sentinel` markers *(re-exported from `psyre`)*.
- `UNSET`, `UNREADY`: Internal sentinel objects.
- `Timing`: `Enum` with members `Timing.SYNC` and `Timing.ASYNC`; `Domain`:
  `Enum` with members `Domain.KAHN` and `Domain.SCOTT` *(both re-exported from
  `psyre`; see [Execution Settings](#execution-settings-timing--domain))*.
- `Semantics`: `Enum` with members `Semantics.KAHN` and `Semantics.SYNC`
  *(re-exported from `psyre`; former spelling, see
  [`accepts_semantics`](#former-semantics-spelling-accepts_semantics))*.
- `require_implemented_domain(timing: Timing | None, domain: Domain) -> None`,
  `require_timing_and_domain(caller: str, timing: Any, domain: Any, *, timing_may_be_none: bool = False, forwards_kwargs: bool = False) -> None`.
- `semantics_of(timing: Timing | None) -> Semantics | None`,
  `timing_of(semantics: Semantics, label: str) -> Timing`,
  `accepts_semantics(fn: Callable[..., Any]) -> Callable[..., Any]`.
- `logger`: Module logger `'psyre'` *(re-exported from `psyre`)*.
- `BOOL_PRODUCER_OPS`, `BOOL_BINARY_OPS`, `BOOL_DOMAIN`, `TagKey`, `PrepareFn`,
  `primitives_registry: dict[Timing | tuple[Timing, Domain], dict[str, Any]]`.
- `register_primitives(timing: Timing, module: Any) -> None`
  *(re-exported from `psyre`; also accepts the former `semantics=`)*.
- `register_domain_primitives(timing: Timing, domain: Domain, module: Any) -> None`:
  Registers `module` under `(timing, domain)`; its primitives replace those
  registered for `timing`, in `domain` only.

### Thunks, Tags & Validation

- `class LazyThunk(abc.ABC)` *(re-exported from `psyre`)*: Abstract base class
  for non-lambda Stage-1 deferred proxies requiring
  `@abc.abstractmethod def __psyre_force__(self) -> Any`.
- `is_thunk(val: Any) -> bool`, `force_thunk(val: Any) -> Any` *(re-exported
  from `psyre`)*.
- `reject_sentinel(value: Any, *, label: str = 'Stream value') -> None`.
- `tag_key(tag: Any) -> TagKey`, `matches_tag(selector_value: Any, target_tag: Any) -> bool`,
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
  `prepare_morph`, `prepare_post`, `prepare_buffer`, `prepare_current`,
  `prepare_counter`, `prepare_prefix_sum`, `prepare_scan`.

### Stage-1 Contexts, Scopes & Control Records

- `ContextVar`s: `active_builder`, `active_scheduler`, `reset_stack`,
  `prefix_stack`, `node_scope_stack`, `arm_stack`, `active_block`.
- Scope managers: `push_reset(r_stream)` (aliased as `reset`, *re-exported from
  `psyre`*), `push_prefix(prefix)`, `push_node_scope(scope_id)`,
  `push_arm(arm)`, `activate_block_context(ctx)`,
  `require_open_arm_context(expected_kind, caller)`.
- Data classes & helpers: `ArmScope`, `remap_arm_scopes`, `CapturedEnv`
  (`.capture()`, `.restore()`), `MatchArm`, `ArmRecord`, `BlockContext`,
  `BlockHandle(Mapping)`.
- Phase/semantics guards: `is_building() -> bool`, `require_builder()`,
  `require_sync_semantics(construct: str = '') -> None` *(re-exported from
  `psyre`)*.

### Runtime Execution & Decorators

- `class RingBuffer(size: int = 1)` with `enqueue(val)` and `dequeue() -> Any`
  (plus backwards-compatible aliases `pull = enqueue` and `push = dequeue`).
- `async def pull(stream: StreamPort) -> Any`,
  `async def pull_all(*args: StreamPort) -> tuple[Any, ...]`.
- `async def nth_active_tick(port: StreamPort, n: int) -> int`: The `n`-th
  tick after the cursor of `port` at which its node is active, under
  `Domain.SCOTT` only (see
  [Later Active Ticks](#later-active-ticks-nth_active_tick)).
- `next_start_flag(pending: bool, reset_values: Iterable[Any]) -> tuple[bool | object, bool]`:
  Returns `(flag, pending)` for one tick of a stateful node (see
  [Start Flag](#start-flag-of-stateful-nodes-next_start_flag)).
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

All 21 built-in stream combinators expose attached `inspect.Signature` objects
matching their Stage-1 keyword parameter names and dispatch dynamically to the
active `GraphBuilder`'s registered `Timing` implementation (`sync_primitives`
or `kahn_primitives`; `post` from `sync_scott_primitives` under
`Timing.SYNC` + `Domain.SCOTT`):

`buffer`, `counter`, `current`, `fby`, `ifthenelse`, `is_`, `is_not`, `merge`,
`morph`, `pack_stream`, `post`, `pre`, `prefix_sum`, `scan`, `switch`,
`to_bool`, `to_float`, `to_int`, `unpack_stream`, `when`, `whennot`.

## See Also

- [`psyre.payload`](payload.md) — First-order payload validation and `CombCallPlan`
- [`psyre.sync_primitives`](sync_primitives.md) and [`psyre.kahn_primitives`](kahn_primitives.md) — Stage-2 kernel implementations
- [`psyre.sync_scott_primitives`](sync_scott_primitives.md) — The `post` of `Timing.SYNC` + `Domain.SCOTT`, registered by domain
- [`psyre.builder`](builder.md) — Stage-1 `GraphBuilder` and `lower_resets`
- [`psyre.scott`](scott.md) — Scott-domain engine for `Timing.SYNC` + `Domain.SCOTT`, which answers `nth_active_tick`
