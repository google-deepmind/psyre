# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stage-1 Psyre dataflow Graph builder, independent of Stage-2 Scheduler.

Implements two-stage elaboration (`GraphBuilder` / `build_graph`) and
reset/clock alignment lowering (`lower_resets`), instantiating clock-polymorphic
static streams (`Colaço & Pouzet`, EMSOFT 2003), latching ancestor modular
resets across subclocks (`Hamon & Pouzet`, PPDP 2000; mechanized compilation in
`Bourke, Brun & Pouzet`, POPL 2020), and lifting subclocked `current()` inputs
under Kahn Process Network semantics (`Halbwachs et al.`, *Proc. IEEE* 1991;
`Caspi & Pouzet`, ICFP 1996; `Potop-Butucaru, Cohen, Plotkin & Pompougnac`,
2023, arXiv:2311.16977).
"""

import collections
from collections.abc import (
    AsyncGenerator,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
import contextlib
import dataclasses
import itertools
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre import async_primitives as _async_primitives  # pylint: disable=unused-import
from psyre import sync_primitives as _sync_primitives  # pylint: disable=unused-import
from psyre.arm_lowering import finalize_arms
from psyre.clock import (
    BASE_CLOCK,
    Clock,
    ClockAnalysis,
    ClockError,
    ClockStepLike,
    ground_clock_var,
    ground_polymorphic_clock,
    needs_extended_solver,
    node_reset_scope,
    resolve_clock_selector,
    validate_clock_analysis,
)
from psyre.clock_expr import (
    BASE_CLOCK_EXPR,
    ChainClockExpr,
    ClockAnnotation,
    ClockConstraint,
    ClockEqConstraint,
    ClockExpr,
    ClockVar,
    ExclusiveConstraint,
    PeriodicClockExpr,
    StreamStepExpr,
    as_clock_expr,
    chain_clocks,
    iter_clock_expr_streams,
    iter_constraint_exprs,
    remap_clock_annotation,
    remap_clock_constraint,
    resolve_clock_expr,
)
from psyre.clock_predicates import (
    PredicateDirective,
    clock_spec_to_predicate,
    remap_predicate_directive,
)
from psyre.clock_solver import (
    ClockSymStep,
    PeriodicStep,
    shift_concrete_steps,
    try_shift_concrete_steps,
)
from psyre.common import (
    Absent,
    ArmScope,
    CapturedEnv,
    Domain,
    MergeSelector,
    PrepareFn,
    Thunk,
    Timing,
    WhenSelector,
    active_builder,
    active_scheduler,
    arm_stack,
    callable_name,
    emit_mux_step,
    emit_when,
    force_thunk,
    get_primitive_step_func,
    ifthenelse,
    is_namedtuple,
    is_stateful_step_func,
    is_thunk,
    merge,
    node_scope_stack,
    prefix_stack,
    pull_all,
    require_timing_and_domain,
    reset_stack,
    shift,
    when_selector_matches_const,
)
from psyre.graph import Graph, Node, NodeScope
from psyre.optimization import optimize_graph
from psyre.payload import (
    BUILTIN_SCALAR_TYPES,
    decompose_registered_pytree,
    is_array_object,
    is_block_handle_obj,
)
from psyre.periodic_clock import delay
from psyre.static_stream import StaticSequence, StaticWord, static_stream
from psyre.stream import Stream, StreamPort, resolve_stream

# pylint: enable=g-importing-member,g-multiple-import


async def _reset_latch_step(
    o_stream: StreamPort,
    curr_stream: StreamPort,
    sel_stream: StreamPort,
    *,
    selector: WhenSelector,
) -> AsyncGenerator[None, Any]:
  """Holds an ancestor reset until the next tick matching `selector`."""
  # Replaces the 4-node expansion (`fby`, `ifthenelse`, `ifthenelse`, predicate)
  # with one 1-bit stateful register:
  #   held         = True if curr else pending
  #   next_pending = False if selector(sel) else held
  # Marked `_psyre_standard_reader=True` so Stage-2 sliding-window eviction
  # tracks its monotonic `StreamPort` cursors without retaining full history.
  pending = False
  while True:
    start = yield
    if start is Absent:
      curr_stream.skip_absent()
      sel_stream.skip_absent()
      o_stream.push(Absent)
      continue
    if start:
      pending = False
    c_val, s_val = await pull_all(curr_stream, sel_stream)
    if c_val is Absent or s_val is Absent:
      o_stream.push(Absent)
      continue
    held = True if c_val else pending
    pending = False if selector(s_val) else held
    o_stream.push(held)


setattr(_reset_latch_step, '_psyre_standard_reader', True)
setattr(_reset_latch_step, '_psyre_reset_latch', True)


def _dedup_mux_arms(
    node: Node, inputs: tuple[Stream, ...]
) -> tuple[Stream, ...]:
  """Deduplicates shared resolved arm `Stream`s on non-boolean `merge`/`switch`."""
  # Dict-mapped `merge(s, {0: x, 1: x})` shares one input port for tags routed
  # to the same resolved `Stream` (`s in {0, 1}`). Skip when `merge_arms` is
  # set so `match()`/`automaton()` keep distinct per-arm `StreamPort` cursors
  # on polymorphic static `Stream`s.
  if (
      node.merge_arms is not None
      or len(inputs) < 2
      or not node.is_primitive('merge', 'switch')
  ):
    return inputs
  lookup = node.kwargs.get('lookup')
  if not isinstance(lookup, MergeSelector) or lookup.is_boolean:
    return inputs
  unique_arms: dict[int, tuple[int, Stream]] = {}
  old_to_new: list[int] = []
  for arm in inputs[1:]:
    entry = unique_arms.get(arm.id)
    if entry is None:
      entry = (len(unique_arms), arm)
      unique_arms[arm.id] = entry
    old_to_new.append(entry[0])
  if len(unique_arms) == len(inputs) - 1:
    return inputs
  node.kwargs['lookup'] = MergeSelector(
      is_boolean=False,
      arms={k: old_to_new[idx] for k, idx in lookup.arms.items()},
      default_index=(
          None
          if lookup.default_index is None
          else old_to_new[lookup.default_index]
      ),
  )
  return (inputs[0], *(arm for _, arm in unique_arms.values()))


def _is_non_one_periodic_literal(val: Any) -> bool:
  """Returns True when wrapping `val` via `Stream(val)` emits a stateful node."""
  if isinstance(val, StaticSequence):
    return not val.is_one_periodic
  if isinstance(val, StaticWord):
    return val.length > 1 and not val.uniform_value()[0]
  if isinstance(val, list) and val:
    try:
      return not StaticSequence.from_value(val).is_one_periodic
    except (TypeError, ValueError):
      return True
  return False


def _may_materialize_state(val: Any, seen: set[int] | None = None) -> bool:
  """Returns True when `val` embeds a deferred thunk or non-1-periodic literal."""
  if is_thunk(val):
    return True
  if isinstance(val, Stream) or type(val) in BUILTIN_SCALAR_TYPES:
    return False
  if _is_non_one_periodic_literal(val):
    return True
  if isinstance(val, slice):
    items: Iterable[Any] = (val.start, val.stop, val.step)
  elif isinstance(val, (tuple, list)):
    items = val
  elif isinstance(val, Mapping):
    items = val.values()
  elif (decomposed := decompose_registered_pytree(val)) is not None:
    items = decomposed[1]
  else:
    return False
  active = set() if seen is None else seen
  obj_id = id(val)
  if obj_id in active:
    return False
  active.add(obj_id)
  try:
    return any(_may_materialize_state(item, active) for item in items)
  finally:
    active.discard(obj_id)


@dataclasses.dataclass
class _PendingNodeScope:
  """Unresolved `@psyre_node` invocation record held until `finalize()`."""

  id: int
  func_name: str
  name: str
  prefixes: tuple[str, ...]
  parent_id: int | None
  raw_inputs: tuple[tuple[str, Any, bool], ...]
  raw_resets: tuple[Any, ...]
  raw_outputs: tuple[tuple[str, Any, bool], ...] = ()
  completed: bool = False


def _extract_scope_leaves(
    value: Any,
    prefix: str,
    *,
    is_output: bool = False,
    from_block_handle: bool = False,
    seen: set[int] | None = None,
) -> list[tuple[str, Any, bool]]:
  """Flattens `Stream` and thunk leaves in a `@psyre_node` arg/return tree."""
  if value is None:
    return []
  if isinstance(value, Stream) or is_thunk(value):
    label = prefix or 'out'
    return [(label, value, from_block_handle if not is_output else not prefix)]
  if is_block_handle_obj(value) and (
      ctx := getattr(value, '_ctx', None)
  ) is not None:
    if not ctx.finalized:
      return []
    leaves: list[tuple[str, Any, bool]] = []
    for key, item in value.items():
      sub = f'{prefix}.{key}' if prefix else str(key)
      leaves.extend(
          _extract_scope_leaves(
              item, sub, is_output=is_output, from_block_handle=True, seen=seen
          )
      )
    if ctx.kind == 'automaton' and ctx.s_stream is not None:
      sub = f'{prefix}.state' if prefix else 'state'
      leaves.append((sub, ctx.s_stream, True))
    return leaves
  reg = decompose_registered_pytree(value)
  if reg is None and not isinstance(value, (tuple, list, Mapping)):
    return []
  active = set() if seen is None else seen
  obj_id = id(value)
  if obj_id in active:
    return []
  active.add(obj_id)
  try:
    out: list[tuple[str, Any, bool]] = []
    if is_namedtuple(value):
      for field_name, item in zip(value._fields, value):
        sub = f'{prefix}.{field_name}' if prefix else field_name
        out.extend(
            _extract_scope_leaves(
                item,
                sub,
                is_output=is_output,
                from_block_handle=from_block_handle,
                seen=active,
            )
        )
    elif reg is not None:
      base = prefix or 'out'
      for idx, item in enumerate(reg[1]):
        out.extend(
            _extract_scope_leaves(
                item,
                f'{base}[{idx}]',
                is_output=is_output,
                from_block_handle=from_block_handle,
                seen=active,
            )
        )
    elif isinstance(value, Mapping):
      for key, item in value.items():
        key_str = str(key)
        sub = f'{prefix}.{key_str}' if prefix else key_str
        out.extend(
            _extract_scope_leaves(
                item,
                sub,
                is_output=is_output,
                from_block_handle=from_block_handle,
                seen=active,
            )
        )
    else:
      base = prefix or 'out'
      is_anon_root = is_output and not prefix
      for idx, item in enumerate(value):
        sub = f'{base}[{idx}]'
        if is_anon_root and (isinstance(item, Stream) or is_thunk(item)):
          out.append((sub, item, True))
        else:
          out.extend(
              _extract_scope_leaves(
                  item,
                  sub,
                  is_output=is_output,
                  from_block_handle=from_block_handle,
                  seen=active,
              )
          )
    return out
  finally:
    active.discard(obj_id)


class GraphBuilder:
  """Stage-1 builder constructing and finalizing a Psyre dataflow Graph."""

  resolve_stream = staticmethod(resolve_stream)

  def __init__(
      self,
      timing: Timing | None = None,
      *,
      domain: Domain = Domain.KAHN,
      graph: Graph | None = None,
  ):
    """Initializes a fresh Stage-1 GraphBuilder.

    Args:
      timing: Timing of a new Graph (`None` runs as `Timing.SYNC`).
      domain: Domain of a new Graph.
      graph: Existing Graph to extend; its own `timing` and `domain` apply, and
        the two arguments above are ignored.

    Raises:
      TypeError: If `timing` is neither a `Timing` nor `None`, or `domain` is
        not a `Domain`.
    """
    require_timing_and_domain(
        'GraphBuilder', timing, domain, timing_may_be_none=True
    )
    self._graph = (
        Graph(timing=timing, domain=domain) if graph is None else graph
    )
    self._pending: dict[int, tuple[tuple[Any, ...], tuple[Any, ...]]] = {}
    self._pending_lazy: collections.deque[
        tuple[Stream, Thunk, CapturedEnv]
    ] = collections.deque()
    self._pending_scopes: list[_PendingNodeScope] = []
    self._scope_by_id: dict[int, _PendingNodeScope] = {}
    self._next_scope_id = 0
    self._resolved_thunks: dict[int, tuple[Any, Stream]] = {}
    self._pending_clock_annotations: list[
        tuple[ClockAnnotation, CapturedEnv]
    ] = []
    self._pending_clock_constraints: list[
        tuple[ClockConstraint, CapturedEnv]
    ] = []
    self._pending_clock_predicates: list[
        tuple[PredicateDirective, CapturedEnv]
    ] = []
    self._pending_stream_clock_thunks: list[tuple[Stream, Any, CapturedEnv]] = (
        []
    )
    self._next_fsm_id = 0
    self.scoped_lasts: list[tuple[Stream, tuple[ArmScope, ...]]] = []

  @classmethod
  def current(cls) -> 'GraphBuilder | None':
    """Returns the currently active Stage-1 GraphBuilder, or None."""
    return active_builder.get()

  @classmethod
  def is_building(cls) -> bool:
    """Returns True while a Stage-1 Graph build is active."""
    return active_builder.get() is not None

  @property
  def graph(self) -> Graph:
    """The Graph being constructed by this builder."""
    return self._graph

  @property
  def timing(self) -> Timing | None:
    """Timing configured on the Graph under construction."""
    return self._graph.timing

  @property
  def domain(self) -> Domain:
    """Domain configured on the Graph under construction."""
    return self._graph.domain

  def next_fsm_id(self) -> int:
    """Allocates and returns the next zero-based automaton ID."""
    fsm_id = self._next_fsm_id
    self._next_fsm_id += 1
    return fsm_id

  def add_clock_annotation(self, annotation: ClockAnnotation) -> None:
    """Queues a Stage-1 stream clock annotation resolved at `finalize()`."""
    self._pending_clock_annotations.append((annotation, CapturedEnv.capture()))

  def add_clock_constraint(self, constraint: ClockConstraint) -> None:
    """Queues a Stage-1 clock constraint resolved at `finalize()`."""
    self._pending_clock_constraints.append((constraint, CapturedEnv.capture()))

  def record_clock_predicate(self, directive: PredicateDirective) -> None:
    """Queues a Stage-1 `assume(...)` / `check(...)` directive until finalize."""
    self._pending_clock_predicates.append((directive, CapturedEnv.capture()))

  def record_stream_clock_thunk(self, stream: Stream, thunk: Any) -> None:
    """Queues a deferred `Stream(..., clock=thunk)` annotation for finalize."""
    self._pending_stream_clock_thunks.append(
        (stream, thunk, CapturedEnv.capture())
    )

  def add_stream(
      self, stream: Stream, *, created_here: bool = False
  ) -> Stream:
    """Registers a Stream in the underlying Graph and returns it."""
    if created_here and not self._graph.has_stream(stream):
      if scopes := tuple(sid for sid, _ in node_scope_stack.get()):
        self._graph.set_stream_node_scopes(stream, scopes)
    return self._graph.add_stream(stream)

  def add_lazy_stream(self, thunk: Thunk, *, name: str = '') -> Stream:
    """Registers a deferred placeholder `Stream` resolved at `finalize()`."""
    if self._graph.is_finalized:
      raise RuntimeError('Cannot add lazy streams to a finalized Graph.')
    if not isinstance(thunk, Thunk) or not isinstance(name, str):
      raise TypeError('add_lazy_stream expects a Thunk and str name.')
    placeholder = Stream._new_detached(name=name)  # pylint: disable=protected-access
    self.add_stream(placeholder)
    env = getattr(thunk, '_env', None)
    if env is None:
      env = CapturedEnv.capture()
    self._pending_lazy.append((placeholder, thunk, env))
    return placeholder

  def begin_node_scope(
      self,
      *,
      func_name: str,
      name: str,
      bound_inputs: Sequence[tuple[str, Any]],
  ) -> int:
    """Starts tracking a `@psyre_node` call and returns its unique scope ID."""
    scope_id = self._next_scope_id
    self._next_scope_id += 1
    enclosing_pfxs = tuple(p for p, _ in prefix_stack.get())
    enclosing_scopes = node_scope_stack.get()
    parent_id = enclosing_scopes[-1][0] if enclosing_scopes else None
    raw_inputs: list[tuple[str, Any, bool]] = []
    for param_name, val in bound_inputs:
      raw_inputs.extend(_extract_scope_leaves(val, param_name))
    pending = _PendingNodeScope(
        id=scope_id,
        func_name=func_name,
        name=name,
        prefixes=(*enclosing_pfxs, name),
        parent_id=parent_id,
        raw_inputs=tuple(raw_inputs),
        raw_resets=reset_stack.get(),
    )
    self._pending_scopes.append(pending)
    self._scope_by_id[scope_id] = pending
    return scope_id

  def end_node_scope(self, scope_id: int, output: Any) -> None:
    """Records the return value of a completed `@psyre_node` scope."""
    pending = self._scope_by_id.get(scope_id)
    if pending is None:
      return
    pending.raw_outputs = tuple(
        _extract_scope_leaves(output, '', is_output=True)
    )
    pending.completed = True

  def abort_node_scope(self, scope_id: int) -> None:
    """Discards an aborted `@psyre_node` scope after an exception."""
    pending = self._scope_by_id.pop(scope_id, None)
    if pending is not None and pending in self._pending_scopes:
      self._pending_scopes.remove(pending)

  def add_loop_node(
      self,
      step_func: Callable[..., Any],
      *args: Any,
      _prepare: PrepareFn | None = None,
      **kwargs: Any,
  ) -> Stream:
    """Registers a primitive Node in this build and returns its Stream."""
    if active_builder.get() is not self:
      raise RuntimeError('Psyre nodes can only be instantiated during Stage 1.')
    op = callable_name(step_func)
    name = kwargs.pop('name', op)
    o_stream = kwargs.pop('o_stream', None)
    if _prepare is not None:
      args, kwargs = _prepare(*args, **kwargs)
    if o_stream is None:
      o_stream = Stream(name='' if name == '<lambda>' else name)
    elif not isinstance(o_stream, Stream):
      raise TypeError(
          f'o_stream must be a Stream, got {type(o_stream).__name__}.'
      )
    elif o_stream.static:
      raise TypeError(
          f'o_stream cannot be a static Stream, got {o_stream}.'
      )
    is_stateful = is_stateful_step_func(step_func)
    arms = arm_stack.get()
    prefixes = prefix_stack.get()
    node_scopes = node_scope_stack.get()
    if prefixes and name:
      prefix = '/'.join(p for p, _ in prefixes)
      if not name.startswith(f'{prefix}/'):
        raw_name = name
        name = f'{prefix}/{raw_name}'
        if o_stream.name == raw_name:
          o_stream.name = name
    node = self._graph.add_node(
        op=op,
        name=name,
        output=o_stream,
        step_func=step_func,
        kwargs=kwargs,
        is_stateful=is_stateful,
        arms=arms,
        prefixes=prefixes,
        node_scopes=node_scopes,
    )
    self._pending[node.id] = (args, reset_stack.get())
    return o_stream

  def add_static_stream_node(
      self,
      output: Stream,
      source: Stream,
      *,
      name: str = '',
      clock_polymorphic: bool = False,
  ) -> Stream:
    """Registers a resettable `static_stream` node populating `output`."""
    raw_name = name or 'static_stream'
    output.name = raw_name
    extra = {'clock_polymorphic': True} if clock_polymorphic else {}
    return self.add_loop_node(
        static_stream, o_stream=output, source=source, name=raw_name, **extra
    )

  def _node_args(self, node: Node) -> Sequence[Any]:
    if node.is_resolved:
      return node.inputs
    pending = self._pending.get(node.id)
    return pending[0] if pending is not None else ()

  def is_bool_stream(self, stream: Stream) -> bool:
    """Returns True when stream is statically guaranteed to emit booleans."""
    return self._graph.is_bool_stream(stream, args_fn=self._node_args)

  def arm_is_stateless(
      self,
      arm_scope: ArmScope,
      *,
      extra_values: Iterable[Any] = (),
  ) -> bool:
    """Returns True when `arm_scope` has no stateful nodes, thunks, or sequences."""
    if any(_may_materialize_state(val) for val in extra_values) or any(
        arm_scope in env.arms for _, _, env in self._pending_lazy
    ):
      return False
    for node in self._graph.nodes:
      if arm_scope not in node.arms:
        continue
      if node.is_stateful:
        return False
      pending = self._pending.get(node.id)
      if pending is None:
        continue
      raw_args, _ = pending
      if any(_may_materialize_state(arg) for arg in raw_args):
        return False
    return True

  @contextlib.contextmanager
  def _enter_thunk(
      self,
      node: Node,
      raw_resets: tuple[Any, ...],
      reset_index: int | None = None,
  ) -> Iterator[None]:
    """Restores a node's (or reset entry's) Stage-1 scope stacks."""
    env = node.captured_env(raw_resets)
    if reset_index is not None:
      env = env.at_reset(reset_index)
    with env.restore():
      yield

  def bind_output(self, output: Any) -> None:
    """Validates, normalizes, and registers streams in the Stage-1 output."""
    self._graph.set_output(output)

  def _get_cached_thunk(self, raw: Any) -> Stream | None:
    """Returns the memoized `Stream` for `raw` if cached by identity."""
    cached = self._resolved_thunks.get(id(raw))
    return cached[1] if cached is not None and cached[0] is raw else None

  def _force_clock_thunk(self, raw: Any) -> Any:
    """Forces a Stage-1 thunk for clock metadata, reusing `_resolved_thunks`."""
    if (cached := self._get_cached_thunk(raw)) is not None:
      return cached
    val = force_thunk(raw)
    if isinstance(val, Stream):
      self._resolved_thunks[id(raw)] = (raw, val)
    return val

  def _resolve_cached_stream(
      self, raw: Any, resolve_fn: Callable[[Any], Stream]
  ) -> Stream:
    """Resolves a stream or thunk, memoizing thunks in `_resolved_thunks`."""
    if is_thunk(raw):
      if (res := self._get_cached_thunk(raw)) is None:
        env = getattr(raw, '_env', None) if isinstance(raw, Thunk) else None
        with env.restore() if env is not None else contextlib.nullcontext():
          res = resolve_fn(raw)
        self._resolved_thunks[id(raw)] = (raw, res)
    else:
      res = resolve_fn(raw)
    return self._graph.resolve_stream(res)

  def _resolve_clock_stream(
      self, raw: Any, resolve_fn: Callable[[Any], Stream]
  ) -> Stream:
    """Resolves a stream/thunk for clock metadata and registers it on Graph."""
    s = self._resolve_cached_stream(raw, resolve_fn)
    self._graph.add_stream(s)
    return s

  def resolve_pending_nodes(
      self, start_idx: int, resolve_fn: Callable[[Any], Stream]
  ) -> int:
    """Resolves all pending nodes from start_idx onward and returns next idx."""
    idx = start_idx
    while True:
      nodes = self._graph.nodes
      if idx >= len(nodes):
        return idx
      for node in nodes[idx:]:
        idx += 1
        if not node.is_resolved:
          raw_inputs, raw_resets = self._pending.pop(node.id, ((), ()))
          with self._enter_thunk(node, raw_resets):
            resolved_in = [
                self._resolve_cached_stream(raw_s, resolve_fn)
                for raw_s in raw_inputs
            ]
            inputs = _dedup_mux_arms(node, tuple(resolved_in))
            if node.is_auto() and 'to' in node.kwargs:
              node.kwargs['to'] = resolve_clock_expr(
                  node.kwargs['to'],
                  lambda raw: self._resolve_clock_stream(raw, resolve_fn),
                  force_fn=self._force_clock_thunk,
              )
          if node.is_stateful and raw_resets:
            resolved_resets: list[Stream] = []
            for r_idx, raw_r in enumerate(raw_resets):
              with self._enter_thunk(node, raw_resets, r_idx):
                resolved_resets.append(
                    self._resolve_cached_stream(raw_r, resolve_fn)
                )
            resets = tuple(resolved_resets)
          else:
            resets = ()
          self._graph.rewire_node(node, inputs=inputs, resets=resets)

  def _resolve_pending_and_lazy(
      self, start_idx: int, resolve_fn: Callable[[Any], Stream]
  ) -> int:
    """Alternates pending-node and lazy-stream resolution to a fixed point."""
    idx = start_idx
    try:
      idx = self.resolve_pending_nodes(idx, resolve_fn)
      while self._pending_lazy:
        placeholder, thunk, env = self._pending_lazy.popleft()
        with env.restore():
          target = self._resolve_cached_stream(thunk, resolve_fn)
        if target is placeholder:
          raise RecursionError(
              'Instantaneous circular lazy stream reference while resolving '
              f'{placeholder.name or placeholder!r}.'
          )
        self._graph._replace_stream(placeholder, target)  # pylint: disable=protected-access
        self._graph._discard_stream_entry(placeholder.id)  # pylint: disable=protected-access
        idx = self.resolve_pending_nodes(idx, resolve_fn)
      return idx
    finally:
      self._pending_lazy.clear()

  def _resolve_scope_stream(self, raw_val: Any) -> Stream | None:
    """Resolves a recorded scope stream or thunk without creating new nodes."""
    if isinstance(raw_val, Stream):
      return self._graph.resolve_stream(raw_val)
    if not is_thunk(raw_val):
      return None
    if (cached := self._get_cached_thunk(raw_val)) is not None:
      return self._graph.resolve_stream(cached)
    # Probe without an active builder so side-effecting thunks cannot emit
    # duplicate Stage-1 nodes; pure references (e.g. `lambda: ctrl.fetch_job`)
    # and memoized `Thunk`s resolve safely.
    token = active_builder.set(None)
    try:
      forced = (
          raw_val.__psyre_force__()
          if isinstance(raw_val, Thunk)
          else force_thunk(raw_val)
      )
    except Exception:  # pylint: disable=broad-exception-caught
      return None
    finally:
      active_builder.reset(token)
    if isinstance(forced, Stream):
      return self._graph.resolve_stream(forced)
    return None

  def _finalize_node_scopes(self) -> None:
    """Resolves pending `@psyre_node` scope records onto `self._graph`."""
    try:
      if not self._pending_scopes:
        return
      explicit_names = self._graph.explicit_stream_names()
      consumed_by_scope: dict[int, set[int]] = {}
      has_nodes_by_scope: set[int] = set()
      for node in self._graph.nodes:
        if not node.node_scopes:
          continue
        node_reads: set[int] = {s.id for s in (*node.inputs, *node.resets)}
        for arm in node.arms:
          if isinstance(arm.cond, Stream):
            node_reads.add(self._graph.resolve_stream(arm.cond).id)
        for sid, _ in node.node_scopes:
          has_nodes_by_scope.add(sid)
          consumed_by_scope.setdefault(sid, set()).update(node_reads)

      for pending in self._pending_scopes:
        if not pending.completed:
          continue
        scope_has_nodes = pending.id in has_nodes_by_scope
        scope_reads = consumed_by_scope.get(pending.id, set())
        inputs: list[tuple[str, Stream]] = []
        for port_name, raw_val, from_handle in pending.raw_inputs:
          resolved = self._resolve_scope_stream(raw_val)
          if resolved is None:
            continue
          if from_handle and scope_has_nodes and resolved.id not in scope_reads:
            continue
          inputs.append((port_name, resolved))

        raw_resolved_outs: list[tuple[str, Stream, bool]] = []
        for port_name, raw_val, is_anon in pending.raw_outputs:
          resolved = self._resolve_scope_stream(raw_val)
          if resolved is None:
            continue
          raw_resolved_outs.append((port_name, resolved, is_anon))

        anon_leaf_names: list[str] = []
        for _, resolved, is_anon in raw_resolved_outs:
          if (
              is_anon
              and (exp_nm := explicit_names.get(resolved.id)) is not None
          ):
            anon_leaf_names.append(exp_nm.rsplit('/', 1)[-1])
          else:
            anon_leaf_names.append('')
        used_names = {
            p_name for p_name, _, is_anon in raw_resolved_outs if not is_anon
        }
        outputs: list[tuple[str, Stream]] = []
        for idx, (port_name, resolved, is_anon) in enumerate(raw_resolved_outs):
          leaf = anon_leaf_names[idx]
          if (
              is_anon
              and leaf
              and leaf not in used_names
              and anon_leaf_names.count(leaf) == 1
          ):
            final_name = leaf
            used_names.add(leaf)
          else:
            final_name = port_name
          outputs.append((final_name, resolved))

        resets: list[Stream] = []
        seen_resets: set[int] = set()
        for raw_r in pending.raw_resets:
          resolved_r = self._resolve_scope_stream(raw_r)
          if resolved_r is not None and resolved_r.id not in seen_resets:
            seen_resets.add(resolved_r.id)
            resets.append(resolved_r)

        self._graph.add_node_scope(
            NodeScope(
                id=pending.id,
                func_name=pending.func_name,
                name=pending.name,
                prefixes=pending.prefixes,
                parent_id=pending.parent_id,
                inputs=tuple(inputs),
                outputs=tuple(outputs),
                resets=tuple(resets),
            )
        )
    finally:
      self._pending_scopes.clear()
      self._scope_by_id.clear()
      self._resolved_thunks.clear()

  def _finalize_clock_metadata(
      self, resolve_fn: Callable[[Any], Stream]
  ) -> None:
    """Resolves pending clock annotations and constraints onto `self._graph`."""
    try:
      for stream, thunk, env in self._pending_stream_clock_thunks:
        with env.restore():
          spec = self._force_clock_thunk(thunk)
          pred = clock_spec_to_predicate(
              stream,
              spec,
              allow_stream=True,
              label='Stream(clock=thunk) thunk',
          )
          self._graph.add_stream(stream)
          resolved_s = self._graph.resolve_stream(stream)
          if resolved_s.static:
            self._graph.mark_clock_annotated(resolved_s)
          self._pending_clock_predicates.append((
              PredicateDirective(
                  kind='assume',
                  predicate=pred,
                  arms=env.arms,
                  resets=env.resets,
                  label='stream_clock',
              ),
              env,
          ))

      def _res_stream(raw: Any) -> Stream:
        return self._resolve_clock_stream(raw, resolve_fn)

      def _make_reset_resolver(
          env: CapturedEnv,
      ) -> Callable[[int, Any], Stream]:
        def _res_reset(r_idx: int, raw_r: Any) -> Stream:
          with env.at_reset(r_idx).restore():
            return _res_stream(raw_r)

        return _res_reset

      for ann, env in self._pending_clock_annotations:
        with env.restore():
          remapped = remap_clock_annotation(
              ann,
              _res_stream,
              resolve_reset_fn=_make_reset_resolver(env),
              force_fn=self._force_clock_thunk,
          )
        if remapped is not None:
          self._graph.add_clock_annotation(remapped)
      for con, env in self._pending_clock_constraints:
        with env.restore():
          remapped = remap_clock_constraint(
              con,
              _res_stream,
              resolve_reset_fn=_make_reset_resolver(env),
              force_fn=self._force_clock_thunk,
          )
        if remapped is not None:
          self._graph.add_clock_constraint(remapped)
      arm_cache: dict[int, ArmScope] = {}
      for directive, env in self._pending_clock_predicates:
        with env.restore():
          # Resolve `ArmScope.cond` in place (matching `arm_lowering`) so
          # directives keep `ArmScope` identity with `Node.arms` instead of
          # cloning a separate scope when `_deferred_selector` thunks unwrap.
          for scope in directive.arms:
            if is_thunk(scope.cond):
              raw_c = self._force_clock_thunk(scope.cond)
              scope.cond = (
                  _res_stream(raw_c) if isinstance(raw_c, Stream) else raw_c
              )
            elif isinstance(scope.cond, Stream):
              scope.cond = _res_stream(scope.cond)
          remapped = remap_predicate_directive(
              directive,
              _res_stream,
              resolve_reset_fn=_make_reset_resolver(env),
              force_fn=self._force_clock_thunk,
              arm_cache=arm_cache,
          )
        if remapped is not None:
          self._graph.add_clock_predicate(remapped)
    finally:
      self._pending_clock_annotations.clear()
      self._pending_clock_constraints.clear()
      self._pending_stream_clock_thunks.clear()
      self._pending_clock_predicates.clear()

  def finalize(
      self, resolve_fn: Callable[[Any], Stream] = resolve_stream
  ) -> Graph:
    """Resolves deferred thunks, lowers arm scopes, and locks the Graph."""
    idx = self._resolve_pending_and_lazy(0, resolve_fn)
    self._finalize_clock_metadata(resolve_fn)
    idx = self._resolve_pending_and_lazy(idx, resolve_fn)
    finalize_arms(self)
    self._resolve_pending_and_lazy(idx, resolve_fn)
    self._finalize_node_scopes()
    self._graph.mark_finalized()
    return self._graph


def lazy(fn: Callable[[], Any] | Thunk, *, name: str = '') -> Any:
  """Returns a deferred placeholder `Stream` (in Stage 1) or a `Thunk`.

  During `GraphBuilder.finalize()`, the placeholder is forced once in its
  captured Stage-1 environment and aliased directly onto its target `Stream`
  without adding a node (forwarding `name` when non-empty).

  Args:
    fn: Existing `Thunk` or synchronous callable taking no required args.
    name: Optional diagnostic and alias name for the deferred stream.
  """
  if not isinstance(name, str):
    raise TypeError(f'lazy(name=...) must be a str, got {type(name).__name__}.')
  thunk = fn if isinstance(fn, Thunk) else Thunk(fn, desc=name or '<lazy>')
  if (builder := active_builder.get()) is not None:
    return builder.add_lazy_stream(thunk, name=name)
  return thunk


def _needs_static_input_lowering(
    node: Node, idx: int, src: Stream, timing: Timing
) -> bool:
  """Returns True when polymorphic static port `(node, idx)` needs lowering."""
  return (
      (
          idx == 0
          and node.is_primitive('merge', 'when', 'whennot', 'post', 'auto')
      )
      or (idx in (1, 2) and node.is_primitive('buffer'))
      or (timing is Timing.SYNC and not src.is_one_periodic)
  )


def requires_clock_analysis(graph: Graph) -> bool:
  """Conservative check for subclocked ASYNC graphs needing `lower_resets()`.

  Used by `Scheduler` under `Timing.ASYNC` when `clocks=None`
  (`clock_calculus=False`) to reject graphs whose execution depends on
  `lower_resets()` — subclocked stateful resets (which may need ancestor
  latching or a `static_stream` activation carrier), subclocked `current()`
  data inputs, and subclocked polymorphic static inputs that require
  `static_stream` instantiation. Graphs without those dependencies can run
  under `Timing.ASYNC` without static clock analysis (e.g. co-active
  subclocks such as `clock(c1) >> clock(c2)` vs `clock(c2) >> clock(c1)`, or
  deliberately clock-mismatched streams illustrating token drift). Under
  `Timing.SYNC`, static clock analysis (`check_clocks`) and `lower_resets()`
  are mandatory.

  Args:
    graph: Finalized Psyre `Graph`.

  Returns:
    True when executing `graph` under `Timing.ASYNC` without `lower_resets()`
    may skip required reset latching, `current()` lifting, or `static_stream`
    instantiation.
  """
  if needs_extended_solver(graph):
    return True
  if graph.is_resets_lowered_for(Timing.ASYNC):
    return False
  if any(n.is_positive_shift() for n in graph.nodes):
    return True
  has_subclocks = any(
      n.is_primitive('when', 'whennot', 'buffer', 'merge') or n.arms
      for n in graph.nodes
  )
  if not has_subclocks:
    return False

  backward_subclocked: set[int] = set()
  for node in graph.nodes:
    if node.is_primitive('merge') and len(node.inputs) >= 2:
      lookup = node.kwargs.get('lookup')
      for idx, arm_s in enumerate(node.inputs[1:]):
        if graph.is_polymorphic_static(arm_s):
          continue
        arm_sel = lookup.arm_selector(idx) if lookup is not None else None
        if not graph.is_always_active_when(node.inputs[0], arm_sel):
          backward_subclocked.add(arm_s.id)
    elif node.is_primitive('buffer') and len(node.inputs) >= 2:
      in_s = node.inputs[0]
      if not graph.is_polymorphic_static(in_s) and not graph.const_bool(
          node.inputs[1]
      ):
        backward_subclocked.add(in_s.id)

  bwd_changed = bool(backward_subclocked)
  while bwd_changed:
    bwd_changed = False
    for node in graph.nodes:
      if (
          node.output.id in backward_subclocked
          and not node.is_primitive('when', 'whennot', 'buffer')
      ):
        for s in node.rate_inputs():
          if (
              not graph.is_polymorphic_static(s)
              and s.id not in backward_subclocked
          ):
            backward_subclocked.add(s.id)
            bwd_changed = True

  subclocked_streams: set[int] = set(backward_subclocked)
  subclocked_nodes: set[int] = {
      n.id
      for n in graph.nodes
      if n.output.id in backward_subclocked
      and not n.is_primitive('when', 'whennot', 'buffer')
  }
  changed = True
  while changed:
    changed = False
    for node in graph.nodes:
      if node.id not in subclocked_nodes:
        in_sub = bool(node.arms) or any(
            s.id in subclocked_streams
            for s in (*node.rate_inputs(), *node.resets)
        )
        if in_sub:
          subclocked_nodes.add(node.id)
          subclocked_streams.add(node.output.id)
          changed = True
      if node.output.id not in subclocked_streams:
        if node.is_primitive('when', 'whennot') and len(node.inputs) >= 2:
          if not graph.is_always_active_when(
              node.inputs[0], node.kwargs.get('selector'), op=node.op
          ):
            subclocked_streams.add(node.output.id)
            changed = True
        elif node.is_primitive('buffer') and len(node.inputs) >= 3:
          if not graph.const_bool(node.inputs[2]):
            subclocked_streams.add(node.output.id)
            changed = True

  if any(
      n.is_primitive('current')
      and len(n.inputs) >= 2
      and n.inputs[1].id in subclocked_streams
      for n in graph.nodes
  ):
    return True
  if any(
      n.is_primitive('buffer')
      and len(n.inputs) >= 3
      and (
          n.inputs[1].id in subclocked_streams
          or n.inputs[2].id in subclocked_streams
      )
      for n in graph.nodes
  ):
    return True

  for node in graph.nodes:
    if node.id not in subclocked_nodes:
      continue
    if any(
        graph.is_polymorphic_static(src)
        and _needs_static_input_lowering(node, idx, src, Timing.ASYNC)
        for idx, src in enumerate(node.inputs)
    ):
      return True
    if (
        not node.is_stateful
        and node.inputs
        and all(graph.is_polymorphic_static(src) for src in node.inputs)
    ):
      return True
    if (
        node.is_stateful
        and node.resets
        and (
            any(not r.is_one_periodic for r in node.resets)
            or all(graph.is_polymorphic_static(r) for r in node.resets)
        )
    ):
      return True
  return False


def _expr_has_clock_var(expr: ClockExpr) -> bool:
  """Returns True when `expr` contains a `ClockVar` leaf."""
  if isinstance(expr, ClockVar):
    return True
  if isinstance(expr, ChainClockExpr):
    return any(_expr_has_clock_var(part) for part in expr.parts)
  return False


def _shift_grounded_expr(expr: ClockExpr, shift_k: int) -> ClockExpr:
  """Shifts `absolute_offset` concrete stream steps in `expr` by `+shift_k`."""
  if shift_k <= 0:
    return expr
  if isinstance(expr, StreamStepExpr) and expr.absolute_offset:
    return dataclasses.replace(expr, delay_offset=expr.delay_offset + shift_k)
  if isinstance(expr, ChainClockExpr):
    return chain_clocks(
        *(_shift_grounded_expr(part, shift_k) for part in expr.parts)
    )
  return expr


def _ground_clock_expr(expr: ClockExpr, clocks: ClockAnalysis) -> ClockExpr:
  """Substitutes `ClockVar` leaves with their grounded concrete clocks."""
  if isinstance(expr, ClockVar):
    return as_clock_expr(ground_clock_var(expr, clocks))
  if isinstance(expr, ChainClockExpr):
    grounded_parts: list[ClockExpr] = []
    lead_k = 0
    in_lead_delay = True
    for part in expr.parts:
      had_var = _expr_has_clock_var(part)
      g_part = _ground_clock_expr(part, clocks)
      if had_var and lead_k > 0:
        g_part = _shift_grounded_expr(g_part, lead_k)
      grounded_parts.append(g_part)
      if in_lead_delay:
        sub_parts = (
            g_part.parts if isinstance(g_part, ChainClockExpr) else (g_part,)
        )
        for sub in sub_parts:
          if (
              isinstance(sub, PeriodicClockExpr)
              and (pk := sub.word.pure_left_shift) is not None
          ):
            lead_k += pk
          else:
            in_lead_delay = False
            break
    return chain_clocks(*grounded_parts)
  return expr


def _constraint_has_clock_var(con: ClockConstraint) -> bool:
  """Returns True when `con` references any `ClockVar`."""
  return any(_expr_has_clock_var(c) for c in iter_constraint_exprs(con))


def _ground_lowered_clock_metadata(
    graph: Graph, lowered: Graph, clocks: ClockAnalysis
) -> None:
  """Grounds `ClockVar` metadata on `lowered` consistently with lowering."""
  has_buf_to_var = any(
      n.is_auto()
      and 'to' in n.kwargs
      and _expr_has_clock_var(n.kwargs['to'])
      for n in graph.nodes
  )
  if not (
      has_buf_to_var
      or any(_expr_has_clock_var(ann.expr) for ann in graph.clock_annotations)
      or any(_constraint_has_clock_var(con) for con in graph.clock_constraints)
  ):
    return
  if has_buf_to_var:
    for nd in lowered.nodes:
      if (
          nd.is_auto()
          and 'to' in nd.kwargs
          and _expr_has_clock_var(nd.kwargs['to'])
      ):
        nd.kwargs['to'] = _ground_clock_expr(nd.kwargs['to'], clocks)
  new_anns: list[ClockAnnotation] = []
  seen_ann_streams: set[int] = set()
  for ann in graph.clock_annotations:
    if ann.check_only:
      if not _expr_has_clock_var(ann.expr):
        new_anns.append(ann)
      continue
    s = graph.resolve_stream(ann.stream)
    if graph.is_polymorphic_static(s):
      continue
    if _expr_has_clock_var(ann.expr):
      if s.id in seen_ann_streams:
        continue
      s_clk = ground_polymorphic_clock(clocks.stream_clock(s))
      new_anns.append(
          ClockAnnotation(
              stream=s,
              expr=as_clock_expr(s_clk),
              resets=ann.resets,
              scope_depth=ann.scope_depth,
              check_only=False,
          )
      )
    else:
      new_anns.append(ann)
    seen_ann_streams.add(s.id)

  new_cons: list[ClockConstraint] = []
  for con in graph.clock_constraints:
    if not _constraint_has_clock_var(con):
      new_cons.append(con)
      continue
    if isinstance(con, ClockEqConstraint):
      for raw_s in (
          *iter_clock_expr_streams(con.lhs),
          *iter_clock_expr_streams(con.rhs),
      ):
        rs = graph.resolve_stream(raw_s)
        if (
            graph.producer(rs) is None
            and not graph.is_polymorphic_static(rs)
            and rs.id not in seen_ann_streams
        ):
          s_clk = ground_polymorphic_clock(clocks.stream_clock(rs))
          if s_clk != BASE_CLOCK:
            new_anns.append(
                ClockAnnotation(
                    stream=rs,
                    expr=as_clock_expr(s_clk),
                    resets=con.resets,
                    scope_depth=con.scope_depth,
                    check_only=False,
                )
            )
            seen_ann_streams.add(rs.id)
    elif isinstance(con, ExclusiveConstraint) and con.assumed:
      grounded = tuple(_ground_clock_expr(c, clocks) for c in con.clocks)
      if len(set(grounded)) == len(grounded) and not all(
          c == BASE_CLOCK_EXPR for c in grounded
      ):
        new_cons.append(
            ExclusiveConstraint(
                clocks=grounded,
                resets=con.resets,
                scope_depth=con.scope_depth,
                assumed=True,
            )
        )
  lowered.replace_clock_metadata(new_anns, new_cons)


def when_selector_predicate_stream(
    sel: Stream, selector: WhenSelector
) -> Stream:
  """Builds a boolean predicate `Stream` on `sel`'s clock testing `selector`."""
  if sel.is_one_periodic:
    const_match = when_selector_matches_const(selector, sel.const_value)
    if const_match is not None:
      return Stream(const_match)
  if not selector.is_boolean and not selector.values:
    return Stream(selector.negated)
  if selector.is_boolean:
    return merge(sel, False, True) if selector.negated else sel
  return emit_mux_step(sel, selector, True, False)


def emit_static_stream_node(
    graph: Graph,
    src: Stream,
    *,
    resets: tuple[Stream, ...],
    arms: tuple[ArmScope, ...],
    name: str = 'static_stream',
) -> tuple[Stream, Node]:
  """Emits a lowered `static_stream` node reading `src` with `resets`/`arms`."""
  aligned_s = Stream()
  s_node = graph.add_node(
      op='static_stream',
      name=name,
      output=aligned_s,
      step_func=static_stream,
      kwargs={'source': src},
      is_stateful=True,
      arms=arms,
      is_lowered_synth=True,
      lowered_origin=src,
  )
  graph.rewire_node(s_node, inputs=(), resets=resets)
  return aligned_s, s_node


def lower_resets(graph: Graph, clocks: ClockAnalysis) -> Graph:
  """Lowers ancestor resets and subclocked static ports onto clocks.

  Every unpinned static `Stream` is clock-polymorphic (`∀ ?a. ?a`) and
  instantiated independently per `(stream, target_clock)` consumer port:

  * Any reset stream whose scope clock (`clocks.reset_clock(node, r_idx)`) is
    a strict prefix of `clocks.node_clock(node)` is lowered across the
    intervening `ClockStep`s: constant `False`/`True` resets become activation
    `when` chains, and non-constant resets are latched via a compact stateful
    `reset_latch` + `when`/`whennot` (bypassing the latch when `sel` is a
    constant or an `fby` reset directly by `curr` whose initial tag matches the
    step).
  * Under `Timing.SYNC`, every subclocked polymorphic static `Stream` input
    or reset on `target_clk != BASE_CLOCK` is lowered to a gated
    `static_stream` emitter producing its dense `prefix`/`period` values on
    active ticks and `Absent` on inactive ticks (avoiding wrappers for
    1-periodic constants unless a `merge`/`when`/`whennot`/`post` port 0, a
    `buffer` predicate port 1 or 2, a stateless node with only static inputs, or
    a stateful node with only static resets needs an explicit `Absent` clock
    carrier).
  * Under `Timing.ASYNC`, `static_stream` caps port 0 of subclocked
    `merge`/`when`/`whennot`/`post` nodes, predicate ports 1 and 2 of subclocked
    `buffer` nodes, stateless nodes whose inputs are all polymorphic static, and
    stateful nodes whose resets are all polymorphic static; any `current` node
    whose dynamic data input port 1 lives on a strict subclock of
    `clocks.node_clock(node)` is lowered via nested `merge` + presence-gated
    control back to `node_clock`; and any `buffer` node whose dynamic predicate
    port 1 (`i_p_stream`) or 2 (`o_p_stream`) lives on a strict subclock of
    `clocks.node_clock(node)` is lifted back to `node_clock` via nested
    `merge(..., False)`, ensuring finite-horizon token counts match `SYNC` under
    `Absent`/`Bottom` elision (`present_values`).

  Leaves `graph` unmodified, returning it directly when no lowering is needed.
  Calling `lower_resets(lowered, check_clocks(lowered))` on the result is a
  no-op returning `lowered`.

  Args:
    graph: Finalized Psyre `Graph` to lower.
    clocks: `ClockAnalysis` inferred for `graph`.

  Returns:
    Either `graph` unchanged when all resets and subclocked static ports are
    already aligned, or a newly finalized `Graph` sharing existing dynamic
    `Stream`s with lowered resets and `static_stream` emitters.
  """
  graph.require_finalized()
  validate_clock_analysis(graph, clocks)
  timing = graph.timing or Timing.SYNC
  if graph.is_resets_lowered_for(timing):
    return graph

  def _nclk(node: Node) -> Clock:
    return ground_polymorphic_clock(clocks.node_clock(node))

  def _sclk(stream: Stream) -> Clock:
    return ground_polymorphic_clock(clocks.stream_clock(stream))

  def _iclk(node: Node, idx: int) -> Clock:
    return ground_polymorphic_clock(clocks.input_clock(node, idx))

  def _rclk(node: Node, r_idx: int) -> Clock:
    return ground_polymorphic_clock(clocks.reset_clock(node, r_idx))

  def _needs_subclock_step(base_clk: Clock, sub_clk: Clock) -> bool:
    if base_clk == sub_clk:
      return False
    rel = base_clk.relative_steps(sub_clk)
    return rel is None or bool(rel)

  def static_input_ports(node: Node) -> frozenset[int]:
    node_clk = _nclk(node)
    ports: set[int] = set()
    for idx, src in enumerate(node.inputs):
      if not graph.is_polymorphic_static(src):
        continue
      if _iclk(node, idx) == BASE_CLOCK:
        continue
      if _needs_static_input_lowering(node, idx, src, timing):
        ports.add(idx)
    if (
        not ports
        and not node.is_stateful
        and node_clk != BASE_CLOCK
        and node.inputs
        and all(graph.is_polymorphic_static(src) for src in node.inputs)
    ):
      ports.add(0)
    return frozenset(ports)

  def static_reset_ports(node: Node) -> frozenset[int]:
    if not node.is_stateful or not node.resets:
      return frozenset()
    node_clk = _nclk(node)
    if node_clk == BASE_CLOCK:
      return frozenset()
    ports: set[int] = set()
    if timing is Timing.SYNC:
      ports = {
          r_idx
          for r_idx, r_s in enumerate(node.resets)
          if graph.is_polymorphic_static(r_s)
          and not r_s.is_one_periodic
          and not _needs_subclock_step(_rclk(node, r_idx), node_clk)
      }
    if not ports and all(
        graph.is_polymorphic_static(r_s)
        and not _needs_subclock_step(_rclk(node, r_idx), node_clk)
        for r_idx, r_s in enumerate(node.resets)
    ):
      ports.add(0)
    return frozenset(ports)

  node_static_inputs = {
      n.id: p for n in graph.nodes if (p := static_input_ports(n))
  }
  node_static_resets = {
      n.id: p for n in graph.nodes if (p := static_reset_ports(n))
  }
  needs_reset_lowering = any(
      node.is_stateful
      and any(
          _needs_subclock_step(_rclk(node, r_idx), _nclk(node))
          for r_idx in range(len(node.resets))
      )
      for node in graph.nodes
  )
  subclock_currents = {
      n.id
      for n in graph.nodes
      if timing is Timing.ASYNC
      and n.is_primitive('current')
      and len(n.inputs) >= 2
      and not graph.is_polymorphic_static(n.inputs[1])
      and _needs_subclock_step(_nclk(n), _iclk(n, 1))
  }
  subclock_buffers: dict[int, tuple[bool, bool]] = {}
  if timing is Timing.ASYNC:
    for n in graph.nodes:
      if n.is_primitive('buffer') and len(n.inputs) >= 3:
        n_clk = _nclk(n)
        lift_ip = (
            not graph.is_polymorphic_static(n.inputs[1])
            and _needs_subclock_step(n_clk, _sclk(n.inputs[1]))
        )
        lift_op = (
            not graph.is_polymorphic_static(n.inputs[2])
            and _needs_subclock_step(n_clk, _sclk(n.inputs[2]))
        )
        if lift_ip or lift_op:
          subclock_buffers[n.id] = (lift_ip, lift_op)
  arm_cond_ids: set[int] = set()
  for owner in itertools.chain(graph.nodes, graph.clock_predicates):
    for arm in owner.arms:
      if isinstance(arm.cond, Stream):
        arm_cond_ids.add(graph.resolve_stream(arm.cond).id)
  output_ids = {graph.resolve_stream(s).id for s in graph.output_streams()}
  monomorphic_statics: dict[int, Clock] = {}
  for s in graph.streams:
    if (
        s.static
        and graph.resolve_stream(s) is s
        and graph.producer(s) is None
        and not graph.is_polymorphic_static(s)
        and (
            graph.consumers(s)
            or s.id in arm_cond_ids
            or s.id in output_ids
            or bool(graph.stream_names(s))
        )
    ):
      s_clk = _sclk(s)
      if s_clk != BASE_CLOCK:
        monomorphic_statics[s.id] = s_clk
  subclock_shifts: set[int] = set()
  if timing is Timing.ASYNC:
    for n in graph.nodes:
      if (
          n.is_positive_shift()
          and not n.arms
          and len(n.inputs) == 1
          and not graph.is_polymorphic_static(n.inputs[0])
      ):
        i_clk = _sclk(n.inputs[0])
        if i_clk != BASE_CLOCK:
          subclock_shifts.add(n.id)
  def _advance_directive_arm_clk(
      base_clk: Clock, cond_s: Stream, selector: WhenSelector | None
  ) -> Clock:
    """Advances `base_clk` past a directive-only `ArmScope`."""

    def _can_unwrap_when(prod: Node) -> bool:
      payload = prod.inputs[1]
      if graph.is_polymorphic_static(payload) and not payload.is_one_periodic:
        return False
      return _sclk(prod.output).is_prefix_of(base_clk)

    def _can_unwrap_node(prod: Node) -> bool:
      return _nclk(prod).is_prefix_of(base_clk)

    def _can_unwrap_poly(sel_s: Stream, prod: Node) -> bool:
      if not graph.is_polymorphic_static(sel_s) or sel_s.is_one_periodic:
        return True
      return _nclk(prod) == base_clk

    step = resolve_clock_selector(
        graph,
        cond_s,
        selector,
        lambda s: s.name or f'S_{s.id}',
        can_unwrap_when=_can_unwrap_when,
        can_unwrap_node=_can_unwrap_node,
        can_unwrap_poly=_can_unwrap_poly,
        base_steps=BASE_CLOCK.relative_steps(base_clk) or (),
    )
    return base_clk if step is None else base_clk.on(step)

  scope_after_clk: dict[int, Clock] = {}
  directive_poly_arms: list[tuple[Stream, Clock]] = []
  if graph.clock_predicates:
    for n in graph.nodes:
      if not n.arms:
        continue
      p_clks = tuple(
          ground_polymorphic_clock(p) for p in clocks.arm_prefix_clocks(n)
      )
      for idx in range(len(p_clks) - 1):
        scope_after_clk.setdefault(id(n.arms[idx]), p_clks[idx + 1])
      arms_clk = clocks.arms_clock(n)
      if arms_clk is not None:
        scope_after_clk.setdefault(
            id(n.arms[-1]), ground_polymorphic_clock(arms_clk)
        )
    for directive in graph.clock_predicates:
      cur_clk = BASE_CLOCK
      for scope in directive.arms:
        cond_s = (
            graph.resolve_stream(scope.cond)
            if isinstance(scope.cond, Stream)
            else None
        )
        if cond_s is not None:
          if graph.is_polymorphic_static(cond_s):
            if cur_clk != BASE_CLOCK:
              directive_poly_arms.append((cond_s, cur_clk))
          else:
            cond_clk = _sclk(cond_s)
            if cur_clk.is_prefix_of(cond_clk):
              cur_clk = cond_clk
        after_clk = scope_after_clk.get(id(scope))
        if after_clk is not None:
          cur_clk = after_clk
        elif cond_s is not None:
          cur_clk = _advance_directive_arm_clk(cur_clk, cond_s, scope.selector)

  if not (
      needs_reset_lowering
      or node_static_inputs
      or node_static_resets
      or monomorphic_statics
      or subclock_currents
      or subclock_buffers
      or subclock_shifts
      or directive_poly_arms
  ):
    graph.mark_resets_lowered(timing)
    return graph

  lowered = graph.clone_unfinalized()
  builder = GraphBuilder(graph=lowered)
  start_idx = len(lowered.nodes)
  derived: dict[tuple[bool, int, Clock], Stream] = {}
  base_bool_consts: dict[bool, Stream] = {}
  static_map: dict[tuple[int, Clock], Stream] = {}
  synth_scope_cache: dict[tuple[Clock, Any], ArmScope] = {}
  unmapped_synth_scopes: list[tuple[ArmScope, int, Clock]] = []
  synth_clk: dict[int, Clock] = {}
  stream_by_id: dict[int, Stream] = {s.id: s for s in lowered.streams}
  periodic_sel_cache: dict[tuple[Any, tuple[int, ...], Clock], Stream] = {}
  shifted_sel_cache: dict[tuple[int, int, tuple[int, ...]], Stream] = {}

  def _require_concrete_step(step: Any) -> None:
    if isinstance(step, ClockSymStep):
      raise ClockError(
          f'Cannot lower abstract ClockSym clock step {step}; instantiate '
          'abstract clock symbols to concrete streams before lowering.'
      )

  def step_selector_stream(
      step: Any, curr_clk: Clock
  ) -> tuple[Stream, WhenSelector]:
    _require_concrete_step(step)
    d_off = getattr(step, 'delay_offset', 0)
    if d_off > 0:
      ws = step.to_when_selector()
      curr_steps = BASE_CLOCK.relative_steps(curr_clk) or ()
      lead_delays: list[tuple[int, tuple[int, ...]]] = []
      rem_d = d_off
      tail_idx = 0
      rem_first_step: PeriodicStep | None = None
      for idx, st in enumerate(curr_steps):
        if rem_d <= 0 or not isinstance(st, PeriodicStep):
          break
        k_st = st.word.pure_left_shift
        if k_st is None or k_st <= 0:
          break
        take = min(rem_d, k_st)
        lead_delays.append((take, st.reset_scope))
        rem_d -= take
        tail_idx = idx + 1
        if take < k_st:
          rem_first_step = PeriodicStep(
              delay(k_st - take), reset_scope=st.reset_scope
          )
          break
      if rem_d > 0:
        lead_delays.append((rem_d, ()))
      shifted_sel = getattr(step, 'shifted_selector', None)
      if (
          shifted_sel is not None
          and lowered.has_stream(shifted_sel)
          and len(lead_delays) == 1
      ):
        sh_prod = lowered.producer(shifted_sel)
        if (
            sh_prod is not None
            and node_reset_scope(lowered, sh_prod) == lead_delays[0][1]
        ):
          return shifted_sel, ws
      curr_s = step.selector
      if curr_s.id in monomorphic_statics:
        curr_s = get_static(curr_s, monomorphic_statics[curr_s.id])
      elif lowered.is_polymorphic_static(curr_s):
        after_lead = (
            (rem_first_step,) if rem_first_step is not None else ()
        ) + tuple(curr_steps[tail_idx:])
        unshifted_steps = try_shift_concrete_steps(after_lead, -d_off)
        if unshifted_steps:
          if all(not rst for _, rst in lead_delays):
            return curr_s, ws
          curr_s = get_static(curr_s, Clock(steps=unshifted_steps))
      sel_prod = lowered.producer(curr_s)
      if sel_prod is not None and sel_prod.id in synth_clk:
        curr_s_clk = synth_clk[sel_prod.id]
      elif lowered.is_polymorphic_static(curr_s):
        curr_s_clk = BASE_CLOCK
      else:
        curr_s_clk = _sclk(curr_s)
      for stage_k, stage_rst in reversed(lead_delays):
        s_key = (curr_s.id, stage_k, stage_rst)
        cached_sr = shifted_sel_cache.get(s_key)
        if cached_sr is None:
          sr_resets = tuple(
              stream_by_id[rid] for rid in stage_rst if rid in stream_by_id
          )
          prev_len = len(lowered.nodes)
          with CapturedEnv(resets=sr_resets).restore():
            if (
                timing is Timing.ASYNC
                and curr_s_clk != BASE_CLOCK
                and not curr_s_clk.is_polymorphic
            ):
              lifted_sel, pres_sel = lift_subclock_stream(
                  curr_s, BASE_CLOCK, curr_s_clk
              )
              cached_sr = Stream()
              sr_step = get_primitive_step_func(Timing.ASYNC, 'shift')
              sr_nd = lowered.add_node(
                  op='shift',
                  name='shift',
                  output=cached_sr,
                  step_func=sr_step,
                  kwargs={'stages': stage_k},
                  is_stateful=True,
                  is_lowered_synth=True,
              )
              lowered.rewire_node(
                  sr_nd, inputs=(lifted_sel, pres_sel), resets=sr_resets
              )
            else:
              cached_sr = shift(curr_s, stages=stage_k)
          tag_synth(prev_len, BASE_CLOCK)
          sr_prod = lowered.producer(cached_sr)
          if sr_prod is not None:
            lead_step = PeriodicStep(delay(stage_k), reset_scope=stage_rst)
            if curr_s_clk == BASE_CLOCK or curr_s_clk.is_polymorphic:
              synth_clk[sr_prod.id] = Clock(steps=(lead_step,))
            else:
              sel_steps = BASE_CLOCK.relative_steps(curr_s_clk) or ()
              shifted = shift_concrete_steps(sel_steps, stage_k)
              if (
                  shifted
                  and isinstance(shifted[0], PeriodicStep)
                  and shifted[0].reset_scope == stage_rst
                  and (k0 := shifted[0].word.pure_left_shift) is not None
              ):
                fused = PeriodicStep(delay(stage_k + k0), reset_scope=stage_rst)
                synth_clk[sr_prod.id] = Clock(steps=(fused, *shifted[1:]))
              else:
                synth_clk[sr_prod.id] = Clock(steps=(lead_step, *shifted))
          shifted_sel_cache[s_key] = cached_sr
        curr_s = cached_sr
        sr_prod = lowered.producer(curr_s)
        if sr_prod is not None and sr_prod.id in synth_clk:
          curr_s_clk = synth_clk[sr_prod.id]
      return curr_s, ws
    sel = getattr(step, 'selector', None)
    if isinstance(step, PeriodicStep):
      if sel is not None and (
          (lowered.is_polymorphic_static(sel) and not step.reset_scope)
          or (not lowered.is_polymorphic_static(sel) and _sclk(sel) == curr_clk)
      ):
        return sel, step.to_when_selector()
      pos_ws = WhenSelector(is_boolean=True, negated=False)
      rst_scope = step.reset_scope
      if rst_scope:
        key = (step.word, rst_scope, curr_clk)
        cached = periodic_sel_cache.get(key)
        if cached is None:
          src = Stream(step.word.to_static_sequence())
          lowered.add_stream(src)
          aligned_rsts = tuple(
              align(
                  stream_by_id[rid],
                  curr_clk,
                  latch=True,
                  src_clk=clocks.resolve_reset_stream_clock(
                      stream_by_id[rid],
                      owner_stream=sel,
                      enclosing_clock=curr_clk,
                  ),
              )
              for rid in rst_scope
              if rid in stream_by_id
          )
          if curr_clk != BASE_CLOCK and not aligned_rsts:
            aligned_rsts = (activation_const(curr_clk, False),)
          aligned_s, s_node = emit_static_stream_node(
              lowered, src, resets=aligned_rsts, arms=clock_arms(curr_clk)
          )
          synth_clk[s_node.id] = curr_clk
          periodic_sel_cache[key] = aligned_s
          cached = aligned_s
        return cached, pos_ws
      key = (step.word, (), BASE_CLOCK)
      cached = periodic_sel_cache.get(key)
      if cached is None:
        cached = Stream(step.word.to_static_sequence())
        lowered.add_stream(cached)
        periodic_sel_cache[key] = cached
      return cached, pos_ws
    return sel, step.to_when_selector()

  def tag_synth(
      prev_len: int,
      clk: Clock,
      *,
      origin_stream: Stream | None = None,
      origin: Stream | None = None,
  ) -> None:
    for nd in lowered.nodes[prev_len:]:
      nd.is_lowered_synth = True
      synth_clk.setdefault(nd.id, clk)
    if origin_stream is not None and origin is not None:
      prod = lowered.producer(origin_stream)
      if prod is not None and prod.id >= start_idx:
        prod.lowered_origin = origin

  def clock_arms(clk: Clock) -> tuple[ArmScope, ...]:
    scopes: list[ArmScope] = []
    curr_clk = BASE_CLOCK
    clk_steps = (
        BASE_CLOCK.relative_steps(clk) if clk.var is None else clk.steps
    ) or ()
    for step in clk_steps:
      _require_concrete_step(step)
      orig_sel, ws = step_selector_stream(step, curr_clk)
      key = (curr_clk, step)
      scope = synth_scope_cache.get(key)
      if scope is None:
        cond = static_map.get((orig_sel.id, curr_clk), orig_sel)
        scope = ArmScope(cond=cond, selector=ws)
        synth_scope_cache[key] = scope
        if cond is orig_sel and lowered.is_polymorphic_static(orig_sel):
          unmapped_synth_scopes.append((scope, orig_sel.id, curr_clk))
      else:
        mapped = static_map.get((orig_sel.id, curr_clk))
        if mapped is not None and scope.cond is not mapped:
          scope.cond = mapped
      scopes.append(scope)
      curr_clk = curr_clk.on(step)
    return tuple(scopes)

  lifted_currents: dict[tuple[int, Clock], tuple[Stream, Stream]] = {}

  def _require_relative_steps(
      base_clk: Clock, sub_clk: Clock
  ) -> tuple[ClockStepLike, ...]:
    steps = base_clk.relative_steps(sub_clk)
    if steps is None:
      raise ClockError(
          f'Cannot lower clock {sub_clk} relative to {base_clk} '
          '(clocks are not syntactically aligned; materialize unifiers or '
          'ground polymorphic variables first).'
      )
    for step in steps:
      _require_concrete_step(step)
    return steps

  def _is_never_step_chain(steps: tuple[ClockStepLike, ...]) -> bool:
    return any(
        not (ws := step.to_when_selector()).is_boolean
        and not ws.values
        and not ws.negated
        for step in steps
    )

  def _walk_subclock_steps_bottom_up(
      target_clk: Clock,
      steps: tuple[ClockStepLike, ...],
  ) -> list[tuple[Clock, Stream, WhenSelector]]:
    prefixes: list[Clock] = [target_clk]
    for step in steps[:-1]:
      prefixes.append(prefixes[-1].on(step))
    out: list[tuple[Clock, Stream, WhenSelector]] = []
    for parent_clk, step in reversed(list(zip(prefixes, steps))):
      raw_sel, ws = step_selector_stream(step, parent_clk)
      sel = align(raw_sel, parent_clk, latch=False)
      out.append((parent_clk, sel, ws))
    return out

  def lift_subclock_stream(
      src: Stream, target_clk: Clock, src_clk: Clock
  ) -> tuple[Stream, Stream]:
    """Lifts `src` from `src_clk` to ancestor `target_clk` under ASYNC."""
    # Walks intervening `ClockStep`s bottom-up (`src_clk` -> `target_clk`),
    # nesting complementary `merge` nodes returning `(lifted, present)` where
    # `present` is truthy iff every intervening step activates and `lifted`
    # holds `src` (with a `None` placeholder otherwise). Under finite-horizon
    # `post` EOF on an inactive subclock tick, `ASYNC` gates `b` by `present`
    # (skipping the dead `lifted` stream and holding), whereas `SYNC` pulls
    # expecting `Absent` and observes `Bottom`.
    key = (src.id, target_clk)
    cached = lifted_currents.get(key)
    if cached is not None:
      return cached
    if src_clk.is_never:
      result = (
          Stream(None),
          Stream(False)
          if target_clk == BASE_CLOCK
          else activation_const(target_clk, False),
      )
      lifted_currents[key] = result
      return result
    steps = _require_relative_steps(target_clk, src_clk)
    if _is_never_step_chain(steps):
      result = (
          Stream(None),
          Stream(False)
          if target_clk == BASE_CLOCK
          else activation_const(target_clk, False),
      )
      lifted_currents[key] = result
      return result
    lifted = src
    present: Stream | None = None
    for parent_clk, sel, ws in _walk_subclock_steps_bottom_up(
        target_clk, steps
    ):
      prev_lifted = lifted
      prev_len = len(lowered.nodes)
      with CapturedEnv(arms=clock_arms(parent_clk)).restore():
        lifted = emit_mux_step(sel, ws, lifted, None)
        if present is None:
          present = when_selector_predicate_stream(sel, ws)
        else:
          present = emit_mux_step(sel, ws, present, False)
          lowered.mark_lifted_bool_merge(present)
      tag_synth(prev_len, parent_clk, origin_stream=lifted, origin=prev_lifted)
    assert present is not None
    result = (lifted, present)
    lifted_currents[key] = result
    return result

  lifted_bools: dict[tuple[int, Clock], Stream] = {}

  def lift_subclock_bool(
      src: Stream, target_clk: Clock, src_clk: Clock
  ) -> Stream:
    """Lifts predicate `src` from `src_clk` to `target_clk` (False absent)."""
    key = (src.id, target_clk)
    cached = lifted_bools.get(key)
    if cached is not None:
      return cached
    if src_clk.is_never:
      res = (
          Stream(False)
          if target_clk == BASE_CLOCK
          else activation_const(target_clk, False)
      )
      lifted_bools[key] = res
      return res
    steps = _require_relative_steps(target_clk, src_clk)
    if _is_never_step_chain(steps):
      res = (
          Stream(False)
          if target_clk == BASE_CLOCK
          else activation_const(target_clk, False)
      )
      lifted_bools[key] = res
      return res
    lifted = src
    for parent_clk, sel, ws in _walk_subclock_steps_bottom_up(
        target_clk, steps
    ):
      prev_lifted = lifted
      prev_len = len(lowered.nodes)
      with CapturedEnv(arms=clock_arms(parent_clk)).restore():
        lifted = emit_mux_step(sel, ws, lifted, False)
      tag_synth(prev_len, parent_clk, origin_stream=lifted, origin=prev_lifted)
      lowered.mark_lifted_bool_merge(lifted)
    lifted_bools[key] = lifted
    return lifted

  def activation_const(clk: Clock, value: bool = False) -> Stream:
    base = base_bool_consts.get(value)
    if base is None:
      base = Stream(value)
      lowered.pin_base_clock(base)
      base_bool_consts[value] = base
    return align(base, clk, latch=False, src_clk=BASE_CLOCK)

  def get_static(src: Stream, target_clk: Clock) -> Stream:
    if target_clk == BASE_CLOCK:
      return src
    key = (src.id, target_clk)
    cached = static_map.get(key)
    if cached is not None:
      return cached
    act_stream = activation_const(target_clk, False)
    aligned_s, s_node = emit_static_stream_node(
        lowered,
        src,
        resets=(act_stream,),
        arms=clock_arms(target_clk),
        name=f'static_stream({src.name})' if src.name else 'static_stream',
    )
    synth_clk[s_node.id] = target_clk
    static_map[key] = aligned_s
    return aligned_s

  def needs_reset_latch(
      curr: Stream, sel: Stream, selector: WhenSelector, is_const_bool: bool
  ) -> bool:
    # Bypass the latch when `sel` is constant or `curr` is a constant boolean
    # (possibly under `when`/`whennot` gates), where held == curr on every tick.
    if sel.is_one_periodic or is_const_bool:
      return False
    # Initial-state bypass: if `sel` is an `fby` reset directly by `curr` whose
    # constant initial tag matches `selector`, `step` is guaranteed active on
    # every tick where `curr` fires, so no pending latch register is needed.
    sel_prod = lowered.producer(sel)
    if (
        sel_prod is not None
        and sel_prod.is_primitive('fby')
        and sel_prod.inputs
        and sel_prod.inputs[0].is_one_periodic
        and any(r is curr for r in sel_prod.resets)
        and bool(
            when_selector_matches_const(
                selector, sel_prod.inputs[0].const_value
            )
        )
    ):
      return False
    return True

  def make_latch(
      curr: Stream,
      sel: Stream,
      selector: WhenSelector,
      act_rst: Stream | None,
      curr_clk: Clock,
  ) -> Stream:
    # Compositional 1-step reset latch: holds an ancestor reset firing on an
    # inactive tick until the very next tick where `selector` is active.
    held = Stream()
    latch_node = lowered.add_node(
        op='reset_latch',
        name='reset_latch',
        output=held,
        step_func=_reset_latch_step,
        kwargs={'selector': selector},
        is_stateful=True,
        arms=clock_arms(curr_clk),
    )
    lowered.rewire_node(
        latch_node,
        inputs=(curr, sel),
        resets=(act_rst,) if act_rst is not None else (),
    )
    return emit_when(sel, held, selector)

  def align(
      src: Stream,
      target_clk: Clock,
      *,
      latch: bool,
      src_clk: Clock | None = None,
  ) -> Stream:
    if lowered.is_polymorphic_static(src):
      if not latch:
        if target_clk != BASE_CLOCK:
          return get_static(src, target_clk)
        return src
      start_clk = BASE_CLOCK if src_clk is None else src_clk
      if src.is_one_periodic:
        if is_array_object(src.const_value):
          raise TypeError(
              'Reset stream constant must be a scalar truth value, got '
              f'{type(src.const_value).__name__}.'
          )
        const_val = bool(src.const_value)
        act_out = activation_const(target_clk, const_val)
        if const_val:
          prod = lowered.producer(act_out)
          if prod is not None and prod.id >= start_idx:
            prod.lowered_origin = base_bool_consts[True]
        return act_out
      curr = get_static(src, start_clk) if start_clk != BASE_CLOCK else src
      curr_clk = start_clk
    elif src.id in monomorphic_statics:
      curr_clk = monomorphic_statics[src.id]
      curr = get_static(src, curr_clk)
    else:
      curr = src
      if src_clk is not None:
        curr_clk = src_clk
      else:
        src_prod = lowered.producer(src)
        if src_prod is not None and src_prod.id in synth_clk:
          curr_clk = synth_clk[src_prod.id]
        else:
          curr_clk = _sclk(src)
    if curr_clk == target_clk:
      return curr
    # Compute once before stepping: emitted `when` nodes keep empty `inputs`
    # until `resolve_pending_nodes()`, so step 2+ cannot re-unwrap `curr`.
    is_const_bool = False
    if latch:
      is_const_curr, const_curr_val = lowered.const_value(curr)
      is_const_bool = is_const_curr and isinstance(const_curr_val, bool)
    rel_steps = _require_relative_steps(curr_clk, target_clk)
    for step in rel_steps:
      next_clk = curr_clk.on(step)
      key = (latch, curr.id, next_clk)
      out = derived.get(key)
      if out is None:
        raw_sel, ws = step_selector_stream(step, curr_clk)
        sel = align(raw_sel, curr_clk, latch=False)
        need_latch = latch and needs_reset_latch(curr, sel, ws, is_const_bool)
        act_rst = (
            activation_const(curr_clk, False)
            if need_latch and curr_clk != BASE_CLOCK
            else None
        )
        prev_len = len(lowered.nodes)
        with CapturedEnv(arms=clock_arms(curr_clk)).restore():
          if need_latch:
            out = make_latch(curr, sel, ws, act_rst, curr_clk)
          else:
            out = emit_when(sel, curr, ws)
        tag_synth(
            prev_len,
            curr_clk,
            origin_stream=out if latch else None,
            origin=curr if latch else None,
        )
        derived[key] = out
      curr = out
      curr_clk = next_clk
    return curr

  token = active_builder.set(builder)
  try:
    with CapturedEnv().restore():
      orig_cloned = list(lowered.nodes)
      for s_id, m_clk in monomorphic_statics.items():
        if s_id in arm_cond_ids:
          get_static(stream_by_id[s_id], m_clk)

      def _lower_node_input(
          orig_nd: Node, idx: int, src: Stream, in_ports: frozenset[int] | None
      ) -> Stream:
        if src.id in monomorphic_statics:
          return get_static(src, monomorphic_statics[src.id])
        if in_ports and idx in in_ports:
          return get_static(src, _iclk(orig_nd, idx))
        return src

      for orig_node, cloned_node in zip(graph.nodes, orig_cloned):
        in_ports = node_static_inputs.get(orig_node.id)
        if in_ports or any(
            src.id in monomorphic_statics for src in cloned_node.inputs
        ):
          new_inputs = tuple(
              _lower_node_input(orig_node, idx, src, in_ports)
              for idx, src in enumerate(cloned_node.inputs)
          )
          inputs_changed = True
        else:
          new_inputs = cloned_node.inputs
          inputs_changed = False
        if orig_node.id in subclock_shifts:
          src_i = new_inputs[0]
          i_clk = _sclk(orig_node.inputs[0])
          lifted_i, present = lift_subclock_stream(src_i, BASE_CLOCK, i_clk)
          new_inputs = (lifted_i, present)
          inputs_changed = True
        if orig_node.id in subclock_currents:
          node_clk = _nclk(orig_node)
          src_i = new_inputs[1]
          i_clk = _iclk(orig_node, 1)
          lifted_i, present = lift_subclock_stream(src_i, node_clk, i_clk)
          b_port = new_inputs[0]
          with CapturedEnv(arms=clock_arms(node_clk)).restore():
            b_const = lowered.const_bool(b_port)
            if b_const or b_port is present:
              eff_b = present
            elif b_const is not None:
              eff_b = b_port
            else:
              prev_len = len(lowered.nodes)
              eff_b = ifthenelse(b_port, present, False)
              tag_synth(
                  prev_len, node_clk, origin_stream=eff_b, origin=b_port
              )
          new_inputs = (eff_b, lifted_i, *new_inputs[2:])
          inputs_changed = True
        if orig_node.id in subclock_buffers:
          node_clk = _nclk(orig_node)
          lift_ip, lift_op = subclock_buffers[orig_node.id]
          eff_ip = new_inputs[1]
          if lift_ip:
            eff_ip = lift_subclock_bool(
                eff_ip, node_clk, _sclk(orig_node.inputs[1])
            )
          eff_op = new_inputs[2]
          if lift_op:
            eff_op = lift_subclock_bool(
                eff_op, node_clk, _sclk(orig_node.inputs[2])
            )
          new_inputs = (new_inputs[0], eff_ip, eff_op, *new_inputs[3:])
          inputs_changed = True

        new_resets = cloned_node.resets
        resets_changed = False
        if orig_node.is_stateful and orig_node.resets:
          node_clk = _nclk(orig_node)
          rst_ports = node_static_resets.get(orig_node.id, frozenset())
          aligned_resets: list[Stream] = []
          for r_idx, r_stream in enumerate(orig_node.resets):
            r_clk = _rclk(orig_node, r_idx)
            if _needs_subclock_step(r_clk, node_clk):
              aligned = align(r_stream, node_clk, latch=True, src_clk=r_clk)
            elif r_idx in rst_ports or r_stream.id in monomorphic_statics:
              aligned = get_static(r_stream, node_clk)
            else:
              aligned = r_stream
            aligned_resets.append(aligned)
            if aligned is not r_stream:
              resets_changed = True
          new_resets = tuple(aligned_resets)

        if inputs_changed or resets_changed:
          lowered.rewire_node(
              cloned_node, inputs=new_inputs, resets=new_resets
          )
      for cond_s, p_clk in directive_poly_arms:
        get_static(cond_s, p_clk)
      if static_map:
        arm_scope_cache: dict[tuple[int, int], ArmScope] = {}
        remapped_by_scope: dict[int, ArmScope] = {}

        def _remap_arm_scope(scope: ArmScope, mapped: Stream) -> ArmScope:
          cache_key = (id(scope), mapped.id)
          remapped = arm_scope_cache.get(cache_key)
          if remapped is None:
            remapped = dataclasses.replace(scope, cond=mapped)
            arm_scope_cache[cache_key] = remapped
          remapped_by_scope.setdefault(id(scope), remapped)
          return remapped

        for orig_node, cloned_node in zip(graph.nodes, orig_cloned):
          if not orig_node.arms:
            continue
          prefix_clks = tuple(
              ground_polymorphic_clock(p)
              for p in clocks.arm_prefix_clocks(orig_node)
          )
          updated_arms: list[ArmScope] = []
          arms_changed = False
          for scope, prefix_clk in zip(orig_node.arms, prefix_clks):
            cond_s = graph.resolve_stream(scope.cond)
            mapped = static_map.get((cond_s.id, prefix_clk))
            if mapped is not None:
              updated_arms.append(_remap_arm_scope(scope, mapped))
              arms_changed = True
            else:
              updated_arms.append(scope)
          if arms_changed:
            cloned_node.arms = tuple(updated_arms)
        if lowered.clock_predicates:
          updated_preds: list[PredicateDirective] = []
          preds_changed = False
          for directive in lowered.clock_predicates:
            if not directive.arms:
              updated_preds.append(directive)
              continue
            d_arms: list[ArmScope] = []
            d_changed = False
            cur_clk = BASE_CLOCK
            for scope in directive.arms:
              cond_s = (
                  graph.resolve_stream(scope.cond)
                  if isinstance(scope.cond, Stream)
                  else None
              )
              cached_scope = remapped_by_scope.get(id(scope))
              if cached_scope is not None:
                d_arms.append(cached_scope)
                d_changed = True
              elif cond_s is not None:
                if not graph.is_polymorphic_static(cond_s):
                  cond_clk = _sclk(cond_s)
                  if cur_clk.is_prefix_of(cond_clk):
                    cur_clk = cond_clk
                mapped = static_map.get((cond_s.id, cur_clk))
                if mapped is not None:
                  d_arms.append(_remap_arm_scope(scope, mapped))
                  d_changed = True
                else:
                  d_arms.append(scope)
              else:
                d_arms.append(scope)
              after_clk = scope_after_clk.get(id(scope))
              if after_clk is not None:
                cur_clk = after_clk
              elif cond_s is not None:
                cur_clk = _advance_directive_arm_clk(
                    cur_clk, cond_s, scope.selector
                )
            if d_changed:
              updated_preds.append(
                  dataclasses.replace(directive, arms=tuple(d_arms))
              )
              preds_changed = True
            else:
              updated_preds.append(directive)
          if preds_changed:
            lowered.replace_clock_predicates(updated_preds)
        for scope, sel_id, prefix_clk in unmapped_synth_scopes:
          mapped = static_map.get((sel_id, prefix_clk))
          if mapped is not None:
            scope.cond = mapped
      if monomorphic_statics:
        mono_repl = {
            s_id: get_static(stream_by_id[s_id], m_clk)
            for s_id, m_clk in monomorphic_statics.items()
        }
        lowered.alias_streams(mono_repl, source_graph=graph)
      builder.resolve_pending_nodes(start_idx, resolve_stream)
      for nd in lowered.nodes[start_idx:]:
        nd.is_lowered_synth = True
      if lowered.node_scopes and len(lowered.nodes) > start_idx:
        scope_by_id = {sc.id: sc for sc in graph.node_scopes}
        orig_scope_clk: dict[int, Clock] = {}
        for sc in graph.node_scopes:
          sc_nodes = graph.scope_nodes(sc, recursive=True)
          clocked = [n for n in sc_nodes if n.inputs or n.resets] or list(
              sc_nodes
          )
          if clocked:
            step_lists = [
                BASE_CLOCK.relative_steps(_nclk(n)) or () for n in clocked
            ]
            common_steps = tuple(
                col[0]
                for col in itertools.takewhile(
                    lambda c: len(set(c)) == 1,
                    zip(*step_lists),
                )
            )
            orig_scope_clk[sc.id] = Clock(steps=common_steps)
          else:
            orig_scope_clk[sc.id] = BASE_CLOCK
        arm_consumers: dict[int, list[Node]] = {}
        for nd in lowered.nodes:
          for arm in nd.arms:
            if isinstance(arm.cond, Stream):
              arm_consumers.setdefault(
                  lowered.resolve_stream(arm.cond).id, []
              ).append(nd)
        for u in reversed(lowered.nodes[start_idx:]):
          cons = list(lowered.consumers(u.output))
          if arm_c := arm_consumers.get(u.output.id):
            cons.extend(arm_c)
          if not cons:
            continue
          u_clk = synth_clk.get(u.id, BASE_CLOCK)
          common_sids = tuple(
              col[0]
              for col in itertools.takewhile(
                  lambda c: len(set(c)) == 1,
                  zip(*(tuple(sid for sid, _ in c.node_scopes) for c in cons)),
              )
          )
          kept_list: list[int] = []
          for sid in common_sids:
            if not orig_scope_clk.get(sid, BASE_CLOCK).is_prefix_of(u_clk):
              break
            kept_list.append(sid)
          kept_sids = tuple(kept_list)
          u.node_scopes = tuple((sid, 0) for sid in kept_sids)
          common_pfxs = tuple(
              col[0]
              for col in itertools.takewhile(
                  lambda c: len(set(c)) == 1,
                  zip(*(tuple(seg for seg, _ in c.prefixes) for c in cons)),
              )
          )
          if len(kept_sids) < len(common_sids):
            max_pfx = (
                scope_by_id[kept_sids[-1]].prefixes if kept_sids else ()
            )
            common_pfxs = common_pfxs[: len(max_pfx)]
          u.prefixes = tuple((seg, 0) for seg in common_pfxs)
      _ground_lowered_clock_metadata(graph, lowered, clocks)
      lowered.mark_finalized()
      lowered.mark_resets_lowered(timing)
  finally:
    active_builder.reset(token)
  return lowered


def build_graph(
    main_func: Callable[..., Any],
    *args: Any,
    timing: Timing = Timing.SYNC,
    domain: Domain = Domain.KAHN,
    optimize: bool = True,
    extra_roots: Iterable[Any] | None = None,
    cross_scope_cse: bool = True,
    **kwargs: Any,
) -> Graph:
  """Executes Stage 1 to construct, finalize, and optionally optimize a Graph.

  Args:
    main_func: Stage-1 Python callable instantiating Psyre streams and nodes.
    *args: Positional arguments forwarded to `main_func`.
    timing: Whether streams carry `Absent` (`Timing.SYNC` or `Timing.ASYNC`).
    domain: In which order stream values are computed (`Domain.KAHN` or
      `Domain.SCOTT`).
    optimize: When `True` (default), runs `optimize_graph` after finalization.
    extra_roots: Optional iterable of additional root streams, nodes, or names
      to retain during optimization / dead-code elimination.
    cross_scope_cse: Forwarded to `optimize_graph` when `optimize=True`. Set to
      `False` to confine pure CSE within each `@psyre_node` / `push_prefix`
      scope instead of hoisting shared ops to common ancestor scopes.
    **kwargs: Keyword arguments forwarded to `main_func`; `timing` and
      `domain` are arguments of `build_graph` and are not forwarded.

  Returns:
    The finalized (and optionally optimized) Stage-1 `Graph`.

  Raises:
    TypeError: If `timing` is neither a `Timing` nor `None`, or `domain` is
      not a `Domain`.
    RuntimeError: If called re-entrantly inside an active Stage-1 graph build
      or Stage-2 `Scheduler` execution.
  """
  require_timing_and_domain(
      'build_graph',
      timing,
      domain,
      timing_may_be_none=True,
      forwards_kwargs=True,
  )
  if active_builder.get() is not None:
    raise RuntimeError(
        'Re-entrant build_graph() inside an active Stage-1 graph build is not '
        'allowed.'
    )
  curr_sched = active_scheduler.get()
  if curr_sched is not None and curr_sched.is_active_run():
    raise RuntimeError(
        'build_graph() cannot be called inside an active Stage-2 execution.'
    )
  builder = GraphBuilder(timing=timing, domain=domain)
  token = active_builder.set(builder)
  try:
    with CapturedEnv().restore():
      output = main_func(*args, **kwargs)
      builder.bind_output(output)
      graph = builder.finalize()
  finally:
    active_builder.reset(token)
  if optimize:
    optimize_graph(
        graph,
        extra_roots=extra_roots,
        cross_scope_cse=cross_scope_cse,
    )
  return graph
