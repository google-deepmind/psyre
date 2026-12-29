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
"""Explicit whole-program Psyre dataflow graph IR.

Represents reactive stream equations as a single-assignment whole-program
graph decoupled from Stage-2 execution, supporting both synchronous
Lustre-style execution (Caspi et al., POPL 1987; Halbwachs et al., *Proc.
IEEE*, 1991) and asynchronous Kahn Process Network execution (Kahn, IFIP 1974;
Kahn & MacQueen, IFIP 1977).
"""

from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set as AbstractSet,
)
import dataclasses
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_expr import (
    ClockAnnotation,
    ClockConstraint,
    remap_clock_annotation,
    remap_clock_constraint,
    resolve_clock_expr,
)
from psyre.clock_predicates import (
    PredicateDirective,
    remap_predicate_directive,
)
from psyre.common import (
    ArmScope,
    BOOL_BINARY_OPS,
    BOOL_PRODUCER_OPS,
    CapturedEnv,
    Domain,
    MergeSelector,
    TagKey,
    Timing,
    WhenSelector,
    is_builtin_primitive_step,
    is_builtin_scalar_step_func,
    is_namedtuple,
    is_stateful_step_func,
    is_step_of,
    is_tautological_selector,
    normalize_when_selector,
    require_timing_and_domain,
    when_selector_matches_const,
)
from psyre.payload import (
    BUILTIN_SCALAR_TYPES,
    CALL_PLAN_KWARG,
    decompose_registered_pytree,
    is_builtin_scalar_value,
)
from psyre.static_stream import is_static_stream_step
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


_SCALAR_STREAM_OPS = (
    frozenset({
        '__add__', '__radd__', '__sub__', '__rsub__', '__mul__', '__rmul__',
        '__truediv__', '__rtruediv__', '__floordiv__', '__rfloordiv__',
        '__mod__', '__rmod__', '__pow__', '__rpow__',
        '__lshift__', '__rlshift__', '__rshift__', '__rrshift__',
        '__pos__', '__neg__', '__invert__', '__abs__',
        'max', 'min', 'sum',
    })
    | BOOL_PRODUCER_OPS
    | BOOL_BINARY_OPS
)


# Slice into `node.inputs` carrying values that flow directly to `node.output`
# (`is_bool_stream`, `_is_builtin_scalar_stream`, and optimization tag-domain
# propagation share this table).
_VALUE_FORWARD_PORTS: dict[str, tuple[slice, int]] = {
    'auto': (slice(0, 1), 1),
    'buffer': (slice(0, 1), 1),
    'shift': (slice(0, 1), 1),
    'when': (slice(1, 2), 2),
    'whennot': (slice(1, 2), 2),
    'post': (slice(0, 1), 1),
    'fby': (slice(0, 2), 2),
    'morph': (slice(0, 2), 2),
    'current': (slice(1, 3), 3),
    'ifthenelse': (slice(1, 3), 3),
    'merge': (slice(1, None), 2),
    'switch': (slice(1, None), 2),
}

# Non-forwarding builtin primitives whose data inputs share output domain.
_EXTRA_DATA_PORTS: dict[str, slice] = {
    'pre': slice(0, 1),
    'scan': slice(0, 1),
    'prefix_sum': slice(0, 2),
}

# Fixed boolean control input slices `(port_slice, min_len)` for builtins.
_BOOL_CTRL_PORTS: dict[str, tuple[slice, int]] = {
    'whennot': (slice(0, 1), 1),
    'ifthenelse': (slice(0, 1), 3),
    'current': (slice(0, 1), 3),
    'counter': (slice(1, 2), 2),
    'buffer': (slice(1, 3), 3),
}


_UNRESOLVED_INDICATOR = object()


def logical_positional_args(
    prod: 'Node', args: Sequence[Any] | None = None
) -> Sequence[Any] | None:
  """Returns positional operands (with `CombCallPlan` literals), or None."""
  seq = prod.inputs if args is None else args
  plan = prod.kwargs.get(CALL_PLAN_KWARG)
  if plan is not None:
    return None if plan.kwargs_template else plan.materialize(seq)[0]
  return None if prod.kwargs else seq


def _unique_streams(streams: Iterable[Stream]) -> tuple[Stream, ...]:
  """Returns unique Streams in first-seen order."""
  return tuple({s.id: s for s in streams}.values())


def map_output_leaves(
    fn: Callable[[Stream], Any], value: Any, seen: set[int] | None = None
) -> Any:
  """Recursively applies fn to Stream leaves in a Psyre output PyTree."""
  if value is None:
    return None
  if isinstance(value, Stream):
    return fn(value)
  reg = decompose_registered_pytree(value)
  if reg is None and not isinstance(value, (tuple, list, Mapping)):
    raise TypeError(
        'Psyre output must be None, a Stream, or a tuple/list/dict/'
        f'registered PyTree of them, got {type(value).__name__}.'
    )
  active = set() if seen is None else seen
  obj_id = id(value)
  if obj_id in active:
    raise ValueError('Cyclic container detected in Psyre output.')
  active.add(obj_id)
  try:
    if reg is not None:
      _, children, aux, unflatten_fn = reg
      return unflatten_fn(
          aux, tuple(map_output_leaves(fn, item, active) for item in children)
      )
    if isinstance(value, tuple):
      mapped = (map_output_leaves(fn, item, active) for item in value)
      if is_namedtuple(value):
        return type(value)(*mapped)
      return tuple(mapped)
    if isinstance(value, list):
      return [map_output_leaves(fn, item, active) for item in value]
    return {k: map_output_leaves(fn, v, active) for k, v in value.items()}
  finally:
    active.discard(obj_id)


def iter_output_leaves(
    value: Any, seen: set[int] | None = None
) -> Iterator[Stream]:
  """Yields all Stream leaves in an already validated Psyre output PyTree."""
  if value is None:
    return
  if isinstance(value, Stream):
    yield value
    return
  reg = decompose_registered_pytree(value)
  if reg is None and not isinstance(value, (tuple, list, Mapping)):
    return
  active = set() if seen is None else seen
  obj_id = id(value)
  if obj_id in active:
    raise ValueError('Cyclic container detected in Psyre output.')
  active.add(obj_id)
  try:
    children = (
        reg[1]
        if reg is not None
        else (value.values() if isinstance(value, Mapping) else value)
    )
    for item in children:
      yield from iter_output_leaves(item, active)
  finally:
    active.discard(obj_id)


@dataclasses.dataclass(frozen=True)
class NodeScope:
  """Metadata recorded for a single `@psyre_node` invocation in a `Graph`.

  Attributes:
    id: Zero-based instantiation index unique within the owning `Graph`.
    func_name: Name of the decorated Python callable (e.g. `'systolic_pe'`).
    name: Scope label segment passed to `@psyre_node` or overridden via
      `name=...` (e.g. `'pe_0_0'`).
    prefixes: Full hierarchical prefix path enclosing this scope, ending with
      `name` (e.g. `('systolic_array', 'pe_0_0')`).
    parent_id: Enclosing `@psyre_node` scope `id`, or `None` for top-level
      calls.
    inputs: Ordered `(port_name, Stream)` pairs for stream inputs passed to the
      call (flattened across PyTree arguments).
    outputs: Ordered `(port_name, Stream)` pairs for stream outputs returned by
      the call (flattened across PyTree return values).
    resets: Enclosing `with reset(r):` `Stream`s active when the call began.
  """

  id: int
  func_name: str
  name: str
  prefixes: tuple[str, ...]
  parent_id: int | None = None
  inputs: tuple[tuple[str, Stream], ...] = ()
  outputs: tuple[tuple[str, Stream], ...] = ()
  resets: tuple[Stream, ...] = ()

  @property
  def path(self) -> str:
    """Slash-joined hierarchical prefix path for this `@psyre_node` scope."""
    return '/'.join(self.prefixes)


class Node:
  """Single primitive operator instance in a Psyre dataflow Graph.

  Attributes:
    id: Zero-based contiguous index in `Graph.nodes`.
    op: Primitive or operator name (e.g., `'fby'`, `'merge'`, `'__add__'`).
    name: Hierarchical node label prefixed by enclosing `@psyre_node` /
      `automaton()` scopes.
    output: Dynamic `Stream` populated by this node.
    step_func: Underlying Stage-2 coroutine or async-generator factory.
    kwargs: Static keyword metadata bound at Stage 1 (e.g., `lookup`,
      `selector`, `n`, or `_psyre_call_plan`).
    inputs: Resolved positional input `Stream` ports (empty until `resolve()`).
    resets: Enclosing `with reset(r):` `Stream` ports for stateful nodes,
      ordered outermost-to-innermost.
    is_stateful: True for async-generator operators carrying cross-tick state.
    arms: Enclosing `match()`/`automaton()` `ArmScope` stack active at creation;
      each scope's `reset_depth` records `len(reset_stack)` at entry so reset
      port `r_idx` sees scopes with `reset_depth <= r_idx`.
    prefixes: Enclosing hierarchy stack of `(segment_name, reset_depth)` pairs.
    node_scopes: Enclosing `@psyre_node` stack of `(scope_id, reset_depth)`
      pairs.
    merge_arms: Transient per-arm `ArmScope` stack attached to `merge` nodes by
      `match.merge_arm_outputs` during Stage 1 and cleared to `None` once
      `match._lower_arms` finishes.
    is_lowered_synth: True for synthetic helper nodes inserted by
      `lower_resets()`.
    lowered_origin: Underlying user `Stream` wrapped by a `lower_resets()`
      synthetic node (or `None` for pure clock/activation helpers).
    cse_scope_ids: `@psyre_node` scope IDs from which this node was hoisted
      during cross-scope pure combinational CSE.
  """

  id: int
  op: str
  name: str
  output: Stream
  step_func: Callable[..., Any]
  kwargs: dict[str, Any]
  inputs: tuple[Stream, ...]
  resets: tuple[Stream, ...]
  is_stateful: bool
  arms: tuple[ArmScope, ...]
  prefixes: tuple[tuple[str, int], ...]
  node_scopes: tuple[tuple[int, int], ...]
  merge_arms: tuple[tuple[ArmScope, ...], ...] | None
  is_lowered_synth: bool
  lowered_origin: Stream | None
  cse_scope_ids: frozenset[int]

  def __init__(
      self,
      *,
      node_id: int,
      op: str,
      name: str,
      output: Stream,
      step_func: Callable[..., Any],
      kwargs: dict[str, Any],
      is_stateful: bool = False,
      arms: tuple[ArmScope, ...] = (),
      prefixes: tuple[tuple[str, int], ...] = (),
      node_scopes: tuple[tuple[int, int], ...] = (),
      is_lowered_synth: bool = False,
      lowered_origin: Stream | None = None,
      cse_scope_ids: frozenset[int] = frozenset(),
  ):
    """Initializes an unresolved primitive Node."""
    self.id = node_id
    self.op = op
    self.name = name
    self.output = output
    self.step_func = step_func
    self.kwargs = dict(kwargs)
    self.is_stateful = is_stateful
    self.inputs = ()
    self.resets = ()
    self.arms = arms
    self.prefixes = prefixes
    self.node_scopes = node_scopes
    self.merge_arms = None
    self.is_lowered_synth = is_lowered_synth
    self.lowered_origin = lowered_origin
    self.cse_scope_ids = cse_scope_ids
    self._resolved = False

  @property
  def is_resolved(self) -> bool:
    """True once all input and reset streams are bound."""
    return self._resolved

  def resolve(
      self,
      *,
      inputs: tuple[Stream, ...],
      resets: tuple[Stream, ...] = (),
  ) -> None:
    """Binds resolved streams for Stage-2 execution and analysis."""
    self.inputs = inputs
    self.resets = resets if self.is_stateful else ()
    self._resolved = True

  def _require_resolved(self) -> None:
    if not self._resolved:
      raise RuntimeError('Node stream inputs have not been resolved yet.')

  def input_streams(self) -> tuple[Stream, ...]:
    """Returns all unique Streams read by this node across ports and resets."""
    self._require_resolved()
    return _unique_streams((*self.inputs, *self.resets))

  def rate_inputs(self) -> tuple[Stream, ...]:
    """Returns input streams whose clocks determine this node's execution clock.

    For `buffer(i_stream, i_p_stream, o_p_stream)`, returns `(i_p_stream,
    o_p_stream)`; those predicates may live on independent subclocks, in which
    case the buffer's execution clock is their longest common prefix.
    """
    self._require_resolved()
    if self.is_primitive('merge'):
      return self.inputs[:1]
    if self.is_primitive('buffer'):
      return self.inputs[1:3]
    if self.is_primitive('current') and len(self.inputs) >= 3:
      return (self.inputs[0], self.inputs[2])
    return self.inputs

  def is_primitive(self, *ops: str) -> bool:
    """Returns True when this node is a registered builtin primitive in `ops`."""
    return self.op in ops and is_builtin_primitive_step(self.op, self.step_func)

  def is_stream_op(self, *ops: str) -> bool:
    """Returns True for a plain (kwarg-free) `Stream` operator in `ops`."""
    return (
        (not ops or self.op in ops)
        and not self.kwargs
        and is_step_of(Stream, self.op, self.step_func)
    )

  def is_concrete_moore_buffer(self) -> bool:
    """True for a concrete 3-arg `buffer(..., ordering='moore')` node."""
    return (
        self.is_primitive('buffer')
        and self.kwargs.get('ordering') == 'moore'
    )

  def is_static_stream(self) -> bool:
    """Returns True when this node is a builtin `static_stream` emitter."""
    return self.is_stateful and is_static_stream_step(self.step_func)

  def is_reset_latch(self) -> bool:
    """Returns True when this node is a builtin `reset_latch` emitter."""
    return self.is_stateful and bool(
        getattr(self.step_func, '_psyre_reset_latch', False)
    )

  def builtin_op(self) -> str | None:
    """Returns canonical builtin op name (`'static_stream'` or primitive)."""
    if self.is_static_stream():
      return 'static_stream'
    if self.is_reset_latch():
      return 'reset_latch'
    if is_builtin_primitive_step(self.op, self.step_func):
      return self.op
    return None

  def comb_func(self) -> Callable[..., Any] | None:
    """Returns the Python callable wrapped by a stateless `@psyre_comb` node."""
    if is_stateful_step_func(self.step_func):
      return None
    return getattr(self.step_func, '_psyre_inst_func', None)

  def arms_at_reset(self, reset_index: int) -> tuple[ArmScope, ...]:
    """Returns `self.arms` entries opened at or before `resets[reset_index]`."""
    return tuple(a for a in self.arms if a.reset_depth <= reset_index)

  def captured_env(self, resets: tuple[Any, ...] = ()) -> CapturedEnv:
    """Returns a `CapturedEnv` snapshot of this node's scope stacks."""
    return CapturedEnv(
        arms=self.arms,
        prefixes=self.prefixes,
        resets=resets,
        node_scopes=self.node_scopes,
    )

  def env_at_reset(self, reset_index: int) -> CapturedEnv:
    """Returns this node's `CapturedEnv` sliced at `resets[reset_index]`."""
    return self.captured_env(self.resets).at_reset(reset_index)

  def value_forward_args(
      self, args: Sequence[Any] | None = None
  ) -> Sequence[Any] | None:
    """Returns input args flowing directly to `output`, or `None` if opaque."""
    spec = _VALUE_FORWARD_PORTS.get(self.op)
    if spec is None or self.builtin_op() != self.op:
      return None
    port_slice, min_len = spec
    seq = self.inputs if args is None else args
    return seq[port_slice] if len(seq) >= min_len else ()

  def data_input_args(
      self, args: Sequence[Any] | None = None
  ) -> tuple[Any, ...] | None:
    """Returns same-domain data input args for builtin ops, or `None`."""
    fwd = self.value_forward_args(args)
    if fwd is not None:
      return tuple(fwd)
    op = self.builtin_op()
    if op is None:
      return None
    seq = self.inputs if args is None else args
    if (port_slice := _EXTRA_DATA_PORTS.get(op)) is not None:
      return tuple(seq[port_slice])
    if op == 'counter':
      return (seq[0], *seq[2:4]) if seq else ()
    return None

  def bool_control_args(
      self, args: Sequence[Any] | None = None
  ) -> tuple[Any, ...]:
    """Returns boolean control input args for builtin primitives."""
    op = self.builtin_op()
    seq = self.inputs if args is None else args
    if op is None or not seq:
      return ()
    if (spec := _BOOL_CTRL_PORTS.get(op)) is not None:
      port_slice, min_len = spec
      return tuple(seq[port_slice]) if len(seq) >= min_len else ()
    if op in ('when', 'merge', 'switch'):
      meta = self.kwargs.get('selector' if op == 'when' else 'lookup')
      return (seq[0],) if meta is None or meta.is_boolean else ()
    return ()

  def is_auto(self) -> bool:
    """Returns True when this node is an explicit clock-adapting `auto` site."""
    return self.is_primitive('auto')

  def is_positive_shift(self) -> bool:
    """Returns True for a stateful `shift(..., stages >= 1)` node."""
    return self.is_primitive('shift') and int(self.kwargs.get('stages', 1)) >= 1

  def instantaneous_data_inputs(
      self, domain: Domain = Domain.KAHN
  ) -> tuple[Stream, ...]:
    """Returns positional input Streams read instantaneously by this node."""
    self._require_resolved()
    if self.is_primitive('pre') or self.is_positive_shift():
      return ()
    if self.is_primitive('fby'):
      return self.inputs[:1]
    if self.is_concrete_moore_buffer():
      return self.inputs[1:]
    if domain is Domain.SCOTT and self.is_primitive('post'):
      return ()
    return self.inputs

  def instantaneous_input_streams(
      self, domain: Domain = Domain.KAHN
  ) -> tuple[Stream, ...]:
    """Returns unique Streams needed instantaneously at the current step.

    For `fby(i_stream, j_stream)`, only the initial value stream `i_stream`
    (`inputs[0]`) and enclosing `resets` are needed before the node emits its
    current output; the next-state stream `j_stream` (`inputs[1]`) is buffered
    for the following step and breaks instantaneous cycles. Similarly,
    `pre(i_stream)` and `shift(i_stream, stages >= 1)` emit their held
    state before reading `i_stream`, so only their enclosing `resets` are
    instantaneous. Under `Domain.SCOTT`, the data input of `post(i_stream)`
    breaks instantaneous cycles too; its `resets` do not. All other primitives
    (including `buffer` for now) treat every input and reset stream as
    instantaneous.

    Args:
      domain: Domain whose order of computation the classification follows.
    """
    return _unique_streams(
        (*self.instantaneous_data_inputs(domain), *self.resets)
    )

  def delayed_input_streams(self) -> tuple[Stream, ...]:
    """Returns unique Streams connected to unit-delayed input ports."""
    self._require_resolved()
    if self.is_primitive('pre'):
      return self.inputs[:1]
    if self.is_positive_shift():
      return _unique_streams(self.inputs)
    if self.is_concrete_moore_buffer():
      return self.inputs[:1]
    if self.is_primitive('fby'):
      return _unique_streams(self.inputs[1:])
    return ()

  def __str__(self) -> str:
    return f'{self.name or self.op}#{self.id}'

  def __repr__(self) -> str:
    return f'Node(id={self.id}, op={self.op!r}, name={self.name!r})'


class Graph:
  """Whole-program Psyre graph of primitive nodes and connecting streams."""

  timing: Timing | None
  domain: Domain

  def __init__(
      self, timing: Timing | None = None, *, domain: Domain = Domain.KAHN
  ):
    """Initializes an empty Psyre Graph.

    Args:
      timing: Whether streams carry `Absent`; `None` leaves it unspecified,
        which runs as `Timing.SYNC`.
      domain: In which order stream values are computed.

    Raises:
      TypeError: If `timing` is neither a `Timing` nor `None`, or `domain` is
        not a `Domain`.
    """
    require_timing_and_domain('Graph', timing, domain, timing_may_be_none=True)
    self.timing = timing
    self.domain = domain
    self._output: Any = None
    self._nodes: list[Node] = []
    self._node_scopes: list[NodeScope] = []
    self._node_scope_by_id: dict[int, NodeScope] = {}
    self._streams: dict[int, Stream] = {}
    self._stream_node_scopes: dict[int, tuple[int, ...]] = {}
    self._extra_names: dict[int, list[str]] = {}
    self._forwarded_names: dict[int, set[str]] = {}
    self._producer: dict[int, Node] = {}
    self._consumers: dict[int, list[Node]] = {}
    self._stream_aliases: dict[int, Stream] = {}
    self._base_clock_streams: set[int] = set()
    self._clock_annotated_streams: set[int] = set()
    self._lifted_bool_merge_streams: set[int] = set()
    self._lowered_timings: set[Timing] = set()
    self._arm_remap_cache: dict[int, ArmScope] = {}
    self._clock_annotations: list[ClockAnnotation] = []
    self._clock_constraints: list[ClockConstraint] = []
    self._clock_predicates: list[PredicateDirective] = []
    self._finalized = False

  @property
  def output(self) -> Any:
    """Structured Stage-1 output PyTree returned by main_func."""
    return self._output

  @property
  def nodes(self) -> tuple[Node, ...]:
    """All primitive nodes in instantiation order."""
    return tuple(self._nodes)

  @property
  def node_scopes(self) -> tuple[NodeScope, ...]:
    """All recorded `@psyre_node` scopes in instantiation order."""
    return tuple(self._node_scopes)

  def add_node_scope(self, scope: NodeScope) -> NodeScope:
    """Records a `@psyre_node` scope on this Graph before finalization."""
    if self._finalized:
      raise RuntimeError(
          'Cannot add node scopes to an already finalized Graph.'
      )
    if not isinstance(scope, NodeScope):
      raise TypeError(f'Expected NodeScope, got {type(scope).__name__}.')
    self._node_scopes.append(scope)
    self._node_scope_by_id[scope.id] = scope
    return scope

  def find_node_scopes(
      self, name: str | None = None
  ) -> tuple[NodeScope, ...]:
    """Returns `@psyre_node` scopes matching `path`, `name`, or `func_name`.

    When `name` is `None`, returns all recorded `@psyre_node` scopes in
    instantiation order. Otherwise exact hierarchical `path` matches take
    precedence over leaf `name` or `func_name` matches.

    Args:
      name: Optional scope path, leaf name, or function name to filter by.

    Returns:
      Matching `NodeScope` records in instantiation order.
    """
    self.require_finalized()
    if name is None:
      return tuple(self._node_scopes)
    if not isinstance(name, str) or not name:
      raise ValueError(f'Scope name must be a non-empty str, got {name!r}.')
    by_path = tuple(s for s in self._node_scopes if s.path == name)
    if by_path:
      return by_path
    return tuple(
        s for s in self._node_scopes if s.name == name or s.func_name == name
    )

  def resolve_node_scope(self, scope: NodeScope | str) -> NodeScope:
    """Validates a `NodeScope` or resolves a unique `@psyre_node` scope name."""
    self.require_finalized()
    if isinstance(scope, NodeScope):
      if self._node_scope_by_id.get(scope.id) is scope:
        return scope
      raise ValueError(f'NodeScope {scope.path!r} does not belong to Graph.')
    if not isinstance(scope, str) or not scope:
      raise TypeError(
          'scope must be a NodeScope or non-empty str, got '
          f'{type(scope).__name__}.'
      )
    matches = self.find_node_scopes(scope)
    if not matches:
      raise KeyError(f'Unknown @psyre_node scope {scope!r} in Graph.')
    if len(matches) > 1:
      paths = ', '.join(m.path for m in matches)
      raise ValueError(
          f'Ambiguous @psyre_node scope {scope!r} matches {len(matches)} '
          f'scopes ({paths}); pass a full path or NodeScope instance.'
      )
    return matches[0]

  def scope_nodes(
      self,
      scope: NodeScope | str,
      *,
      recursive: bool = True,
  ) -> tuple[Node, ...]:
    """Returns live `Node`s belonging to `scope` in instantiation order."""
    target = self.resolve_node_scope(scope)
    if recursive:
      return tuple(
          n
          for n in self._nodes
          if any(sid == target.id for sid, _ in n.node_scopes)
      )
    return tuple(
        n
        for n in self._nodes
        if n.node_scopes and n.node_scopes[-1][0] == target.id
    )

  def scope_inputs(
      self,
      scope: NodeScope | str,
      *,
      live_only: bool = True,
  ) -> tuple[tuple[str, Stream], ...]:
    """Returns resolved formal `(port_name, Stream)` inputs of `scope`."""
    target = self.resolve_node_scope(scope)
    out: list[tuple[str, Stream]] = []
    for port_name, raw_s in target.inputs:
      resolved = self.resolve_stream(raw_s)
      if live_only and not self.has_stream(resolved):
        continue
      out.append((port_name, resolved))
    return tuple(out)

  def scope_outputs(
      self,
      scope: NodeScope | str,
      *,
      live_only: bool = True,
  ) -> tuple[tuple[str, Stream], ...]:
    """Returns resolved formal `(port_name, Stream)` outputs of `scope`."""
    target = self.resolve_node_scope(scope)
    out: list[tuple[str, Stream]] = []
    for port_name, raw_s in target.outputs:
      resolved = self.resolve_stream(raw_s)
      if live_only and not self.has_stream(resolved):
        continue
      out.append((port_name, resolved))
    return tuple(out)

  def set_stream_node_scopes(
      self, stream: Stream, scope_ids: tuple[int, ...]
  ) -> None:
    """Records enclosing `@psyre_node` scope IDs where `stream` was created."""
    if scope_ids and stream.id not in self._stream_node_scopes:
      self._stream_node_scopes[stream.id] = scope_ids

  def is_const_false_reset(self, stream: Stream) -> bool:
    """Returns True for constant `False` or `when(..., False)` cadence anchors."""
    s = self.resolve_stream(stream)
    seen: set[int] = set()
    while s.id not in seen:
      seen.add(s.id)
      cb = self.const_bool(s)
      if cb is not None and not cb:
        return True
      prod = self._producer.get(s.id)
      if (
          prod is not None
          and prod.is_primitive('when', 'whennot')
          and len(prod.inputs) >= 2
      ):
        s = self.resolve_stream(prod.inputs[1])
      else:
        return False
    return False

  def _scope_entry_reset_depth(self, node: Node, scope_id: int) -> int | None:
    for sid, r_depth in node.node_scopes:
      if sid == scope_id:
        return r_depth
    return None

  def _unwrap_lowered_origin(
      self, stream: Stream
  ) -> tuple[Stream | None, bool]:
    """Unwraps `lower_resets()` synthetic nodes back to their origin stream."""
    curr = self.resolve_stream(stream)
    prod = self._producer.get(curr.id)
    if prod is None or not prod.is_lowered_synth:
      return curr, False
    seen: set[int] = set()
    unwrapped = False
    while curr.id not in seen:
      seen.add(curr.id)
      prod = self._producer.get(curr.id)
      if prod is None or not prod.is_lowered_synth:
        return curr, unwrapped
      unwrapped = True
      if prod.lowered_origin is None:
        return None, True
      curr = self.resolve_stream(prod.lowered_origin)
    return curr, unwrapped

  def _scope_resets_from_members(
      self,
      target: NodeScope,
      members: Sequence[Node],
      member_ids: AbstractSet[int],
      *,
      include_const_false: bool = False,
  ) -> tuple[Stream, ...]:
    """Computes entry reset streams for `target` from precomputed `members`."""
    seen: set[int] = set()
    resets: list[Stream] = []

    def add_reset(raw_r: Stream) -> None:
      r = self.resolve_stream(raw_r)
      if r.id in seen or not self.has_stream(r):
        return
      if not include_const_false and self.is_const_false_reset(r):
        return
      prod = self._producer.get(r.id)
      if prod is not None and prod.id in member_ids:
        return
      seen.add(r.id)
      resets.append(r)

    for node in members:
      if node.is_lowered_synth or not node.is_stateful or not node.resets:
        continue
      entry_depth = self._scope_entry_reset_depth(node, target.id)
      if entry_depth is None or entry_depth <= 0:
        continue
      for r_idx in range(min(entry_depth, len(node.resets))):
        raw_r = node.resets[r_idx]
        orig_r, was_synth = self._unwrap_lowered_origin(raw_r)
        if was_synth:
          if orig_r is not None:
            add_reset(orig_r)
        else:
          add_reset(raw_r)
    return tuple(resets)

  def scope_resets(
      self,
      scope: NodeScope | str,
      *,
      include_const_false: bool = False,
  ) -> tuple[Stream, ...]:
    """Returns unique live enclosing reset `Stream`s active on entry to `scope`."""
    target = self.resolve_node_scope(scope)
    members = self.scope_nodes(target, recursive=True)
    member_ids = {n.id for n in members}
    return self._scope_resets_from_members(
        target,
        members,
        member_ids,
        include_const_false=include_const_false,
    )

  def _is_arm_projection_of(
      self,
      stream: Stream,
      arm_cond_ids: AbstractSet[int],
      known_ids: AbstractSet[int],
      member_ids: AbstractSet[int],
  ) -> bool:
    """Returns True if `stream` is a `match`-inserted arm projection of `known_ids`."""
    if not arm_cond_ids:
      return False
    curr = self.resolve_stream(stream)
    seen: set[int] = set()
    unwrapped = False
    while curr.id not in seen:
      seen.add(curr.id)
      prod = self._producer.get(curr.id)
      if (
          prod is None
          or prod.id in member_ids
          or not prod.is_primitive('when', 'whennot')
          or len(prod.inputs) < 2
      ):
        break
      sel_id = self.resolve_stream(prod.inputs[0]).id
      if sel_id not in arm_cond_ids:
        break
      curr = self.resolve_stream(prod.inputs[1])
      unwrapped = True
      if curr.id in known_ids:
        return True
    return unwrapped and curr.id in known_ids

  def _scope_captured_inputs_from_members(
      self,
      target: NodeScope,
      members: Sequence[Node],
      member_ids: AbstractSet[int],
  ) -> tuple[Stream, ...]:
    """Computes live captured external streams from precomputed `members`."""
    if not members:
      return ()
    known_ids = {s.id for _, s in self.scope_inputs(target, live_only=True)}
    known_ids.update(
        r.id
        for r in self._scope_resets_from_members(
            target, members, member_ids, include_const_false=True
        )
    )
    captured: list[Stream] = []
    seen: set[int] = set()
    visited_cse_no_arms: set[int] = set()

    def check_stream(
        raw_s: Stream,
        arm_cond_ids: AbstractSet[int],
        visited_cse: set[int],
    ) -> None:
      s, was_synth = self._unwrap_lowered_origin(raw_s)
      if was_synth and s is None:
        return
      assert s is not None
      if s.id in known_ids or s.id in seen or not self.has_stream(s):
        return
      prod = self._producer.get(s.id)
      if prod is not None and prod.id in member_ids:
        return
      if self._is_arm_projection_of(s, arm_cond_ids, known_ids, member_ids):
        return
      if prod is not None and target.id in prod.cse_scope_ids:
        if prod.id in visited_cse:
          return
        visited_cse.add(prod.id)
        for inp in prod.inputs:
          check_stream(inp, arm_cond_ids, visited_cse)
        return
      if (
          prod is None
          and s.static
          and (
              self.explicit_stream_name(s) is None
              or target.id in self._stream_node_scopes.get(s.id, ())
          )
      ):
        return
      seen.add(s.id)
      captured.append(s)

    for node in members:
      if node.is_lowered_synth:
        continue
      if node.arms:
        arm_cond_ids: AbstractSet[int] = {
            self.resolve_stream(arm.cond).id
            for arm in node.arms
            if isinstance(arm.cond, Stream)
        }
      else:
        arm_cond_ids = frozenset()
      ext_streams: list[Stream] = list(node.inputs)
      if node.is_stateful and node.resets:
        entry_depth = self._scope_entry_reset_depth(node, target.id) or 0
        for r in node.resets[entry_depth:]:
          if not self.is_const_false_reset(r):
            ext_streams.append(r)
      visited_cse = set() if arm_cond_ids else visited_cse_no_arms
      for raw_s in ext_streams:
        check_stream(raw_s, arm_cond_ids, visited_cse)
    return tuple(captured)

  def scope_captured_inputs(
      self,
      scope: NodeScope | str,
  ) -> tuple[Stream, ...]:
    """Returns live external streams read inside `scope` not passed as args."""
    target = self.resolve_node_scope(scope)
    members = self.scope_nodes(target, recursive=True)
    if not members:
      return ()
    member_ids = {n.id for n in members}
    return self._scope_captured_inputs_from_members(target, members, member_ids)

  def scope_streams(
      self,
      scope: NodeScope | str,
      *,
      recursive: bool = True,
  ) -> tuple[Stream, ...]:
    """Returns unique live `Stream`s touched by `scope` in discovery order."""
    target = self.resolve_node_scope(scope)
    ordered: list[Stream] = []
    seen: set[int] = set()

    def record(raw_s: Stream) -> None:
      s = self.resolve_stream(raw_s)
      if s.id not in seen and self.has_stream(s):
        seen.add(s.id)
        ordered.append(s)

    for _, s in target.inputs:
      record(s)
    for r in self.scope_resets(target, include_const_false=False):
      record(r)
    for node in self.scope_nodes(target, recursive=recursive):
      for s in node.inputs:
        record(s)
      for r in node.resets:
        record(r)
      record(node.output)
    for _, s in target.outputs:
      record(s)
    return tuple(ordered)

  def format_subgraph(
      self,
      scope: NodeScope | str | None = None,
      *,
      recursive: bool = True,
      indent: str = '',
  ) -> str:
    """Formats a clock-free structural summary of a `@psyre_node` or Graph."""
    self.require_finalized()
    explicit = self.explicit_stream_names()
    input_idx = {s.id: i for i, s in enumerate(self.input_streams())}

    def stream_label(s: Stream, scope_prefix: str = '') -> str:
      s = self.resolve_stream(s)
      if (nm := explicit.get(s.id)) is not None:
        if scope_prefix and nm.startswith(f'{scope_prefix}/'):
          return nm[len(scope_prefix) + 1 :]
        return nm
      prod = self._producer.get(s.id)
      if prod is not None:
        local = prod.name or prod.op
        if scope_prefix and local.startswith(f'{scope_prefix}/'):
          local = local[len(scope_prefix) + 1 :]
        return f'{local}#{prod.id}'
      if s.static and s.static_sequence is not None:
        return s.static_sequence.format_compact()
      if s.id in input_idx:
        return f'in#{input_idx[s.id]}'
      return f'S_{s.id}'

    if scope is None:
      header = f'{indent}graph ({len(self._nodes)} nodes)'
      scope_pfx = ''
      nodes = self._nodes
      streams = tuple(
          s
          for s in self._streams.values()
          if s.id not in self._stream_aliases
      )
    else:
      target = self.resolve_node_scope(scope)
      scope_pfx = target.path
      fn_tag = (
          f' [{target.func_name}]' if target.func_name != target.name else ''
      )
      in_parts = ', '.join(
          p_name for p_name, _ in self.scope_inputs(target, live_only=False)
      )
      out_parts = ', '.join(
          p_name for p_name, _ in self.scope_outputs(target, live_only=False)
      )
      header = (
          f'{indent}@psyre_node {target.path}{fn_tag}'
          f'({in_parts}) -> ({out_parts})'
      )
      nodes = self.scope_nodes(target, recursive=recursive)
      streams = self.scope_streams(target, recursive=recursive)

    lines = [header]
    lines.append(f'{indent}  streams ({len(streams)}):')
    for s in streams:
      lbl = stream_label(s, scope_pfx)
      prod = self._producer.get(s.id)
      meta = (
          f'producer=#{prod.id}'
          if prod is not None
          else ('static' if s.static else 'input')
      )
      lines.append(f'{indent}    {lbl} ({meta})')
    lines.append(f'{indent}  nodes ({len(nodes)}):')
    for node in nodes:
      kind = 'stateful' if node.is_stateful else 'comb'
      n_lbl = node.name or node.op
      if scope_pfx and n_lbl.startswith(f'{scope_pfx}/'):
        n_lbl = n_lbl[len(scope_pfx) + 1 :]
      ins = ', '.join(stream_label(s, scope_pfx) for s in node.inputs)
      out_lbl = stream_label(node.output, scope_pfx)
      if node.resets:
        rst_items = ', '.join(stream_label(r, scope_pfx) for r in node.resets)
        rst_str = f' resets=[{rst_items}]'
      else:
        rst_str = ''
      lines.append(
          f'{indent}    #{node.id} [{kind}] {n_lbl} = '
          f'{node.op}({ins}){rst_str} -> {out_lbl}'
      )
    return '\n'.join(lines)

  @property
  def streams(self) -> tuple[Stream, ...]:
    """All registered static and dynamic Streams in registration order."""
    return tuple(self._streams.values())

  @property
  def is_finalized(self) -> bool:
    """True once Stage-1 thunk resolution and edge wiring have completed."""
    return self._finalized

  def has_stream(self, stream: Stream) -> bool:
    """Returns True if `stream` is registered in this Graph."""
    return stream.id in self._streams

  @property
  def clock_annotations(self) -> tuple[ClockAnnotation, ...]:
    """Stream-level clock annotations recorded on this Graph."""
    return tuple(self._clock_annotations)

  @property
  def clock_constraints(self) -> tuple[ClockConstraint, ...]:
    """Clock equality, exclusivity, and partition constraints on this Graph."""
    return tuple(self._clock_constraints)

  def add_clock_annotation(self, annotation: ClockAnnotation) -> None:
    """Records a resolved `ClockAnnotation` on this Graph."""
    self._clock_annotations.append(annotation)
    if not annotation.check_only:
      self._clock_annotated_streams.add(
          self.resolve_stream(annotation.stream).id
      )
    self._lowered_timings.clear()

  def add_clock_constraint(self, constraint: ClockConstraint) -> None:
    """Records a resolved `ClockConstraint` on this Graph."""
    self._clock_constraints.append(constraint)
    self._lowered_timings.clear()

  def replace_clock_metadata(
      self,
      annotations: Sequence[ClockAnnotation],
      constraints: Sequence[ClockConstraint] = (),
  ) -> None:
    """Replaces clock annotations and constraints and refreshes indexes."""
    old_ann_ids = {
        self.resolve_stream(ann.stream).id
        for ann in self._clock_annotations
        if not ann.check_only
    }
    standalone = {
        sid
        for sid in self._clock_annotated_streams
        if sid not in old_ann_ids and sid in self._streams
    }
    self._clock_annotations = list(annotations)
    self._clock_constraints = list(constraints)
    self._clock_annotated_streams = standalone | {
        self.resolve_stream(ann.stream).id
        for ann in self._clock_annotations
        if not ann.check_only
    }
    self._lowered_timings.clear()

  @property
  def clock_predicates(self) -> tuple[PredicateDirective, ...]:
    """Scoped `assume(...)` and `check(...)` clock predicates on this Graph."""
    return tuple(self._clock_predicates)

  def add_clock_predicate(self, directive: PredicateDirective) -> None:
    """Records a resolved `PredicateDirective` on this Graph."""
    self._clock_predicates.append(directive)
    self._lowered_timings.clear()

  def replace_clock_predicates(
      self, directives: Sequence[PredicateDirective]
  ) -> None:
    """Replaces all recorded clock predicate directives on this Graph."""
    self._clock_predicates = list(directives)
    self._lowered_timings.clear()

  def pin_base_clock(self, stream: Stream) -> None:
    """Marks a synthetic static stream (e.g., `base_false`) as base-clocked."""
    self._base_clock_streams.add(stream.id)
    self._lowered_timings.clear()

  def mark_clock_annotated(self, stream: Stream) -> None:
    """Marks an explicitly clock-annotated static `stream` as monomorphic."""
    self._clock_annotated_streams.add(stream.id)
    self._lowered_timings.clear()

  def is_base_clock_pinned(self, stream: Stream) -> bool:
    """Returns True if `stream` is pinned to the base clock `.`."""
    return stream.id in self._base_clock_streams

  def is_clock_annotated(self, stream: Stream) -> bool:
    """Returns True if `stream` is marked clock-annotated (monomorphic)."""
    return stream.id in self._clock_annotated_streams

  def mark_lifted_bool_merge(self, stream: Stream) -> None:
    """Marks a synthetic ASYNC-lifted `merge(..., False)` predicate stream."""
    self._lifted_bool_merge_streams.add(stream.id)

  def is_lifted_bool_merge(self, stream: Stream) -> bool:
    """Returns True if `stream` is a synthetic lifted boolean `merge`."""
    return stream.id in self._lifted_bool_merge_streams

  def mark_resets_lowered(self, timing: Timing) -> None:
    """Records that `lower_resets()` already aligned this Graph for timing."""
    self._lowered_timings.add(timing)

  def is_resets_lowered_for(self, timing: Timing) -> bool:
    """Returns True if this Graph has already passed `lower_resets()`."""
    return timing in self._lowered_timings

  def is_polymorphic_static(self, stream: Stream) -> bool:
    """Returns True for unpinned producer-less static streams (`∀ ?a. ?a`)."""
    return (
        stream.static
        and stream.id not in self._producer
        and stream.id not in self._base_clock_streams
        and stream.id not in self._clock_annotated_streams
    )

  def add_stream_name(
      self, stream: Stream, name: str, *, forwarded: bool = False
  ) -> None:
    """Associates an additional lookup alias `name` with `stream`."""
    if not name or name == stream.name:
      return
    bucket = self._extra_names.setdefault(stream.id, [])
    if name not in bucket:
      bucket.append(name)
      if forwarded:
        self._forwarded_names.setdefault(stream.id, set()).add(name)
    elif not forwarded:
      if (fwd := self._forwarded_names.get(stream.id)) is not None:
        fwd.discard(name)

  def is_forwarded_stream_name(self, stream: Stream, name: str) -> bool:
    """Returns True when `name` was only forwarded onto `stream` by aliasing."""
    return name in self._forwarded_names.get(stream.id, ())

  def stream_names(self, stream: Stream) -> tuple[str, ...]:
    """Returns all primary and alias names associated with `stream`."""
    names: list[str] = []
    if stream.name:
      names.append(stream.name)
    for alias in self._extra_names.get(stream.id, ()):
      if alias and alias not in names:
        names.append(alias)
    return tuple(names)

  def is_explicit_stream_name(self, stream: Stream, name: str) -> bool:
    """Returns True if `name` is user-assigned rather than a default op name."""
    prod = self._producer.get(stream.id)
    return prod is None or name.rsplit('/', 1)[-1] != prod.op

  def explicit_stream_name(self, stream: Stream) -> str | None:
    """Returns the first explicit user-assigned name for `stream`, or `None`."""
    for s_name in self.stream_names(stream):
      if self.is_explicit_stream_name(stream, s_name):
        return s_name
    return None

  def has_explicit_name(
      self, stream: Stream, *, include_forwarded: bool = True
  ) -> bool:
    """Returns True when `stream` carries any explicit user-assigned name."""
    resolved = self.resolve_stream(stream)
    fwd = (
        ()
        if include_forwarded
        else self._forwarded_names.get(resolved.id, ())
    )
    return any(
        nm not in fwd and self.is_explicit_stream_name(resolved, nm)
        for nm in self.stream_names(resolved)
    )

  def explicit_stream_names(self) -> dict[int, str]:
    """Maps stream IDs to explicit user-assigned names (ignoring op names)."""
    names: dict[int, str] = {}
    for stream in self._streams.values():
      if (exp_name := self.explicit_stream_name(stream)) is not None:
        names[stream.id] = exp_name
    return names

  def static_source(self, stream: Stream) -> Stream | None:
    """Returns the backing static `Stream` for static or `static_stream` output."""
    s = self.resolve_stream(stream)
    if s.static:
      return s
    prod = self._producer.get(s.id)
    if prod is not None and prod.is_static_stream():
      src = prod.kwargs.get('source')
      if isinstance(src, Stream) and src.static:
        return src
    return None

  def one_periodic_stream(self, stream: Stream) -> Stream | None:
    """Returns `stream`'s underlying 1-periodic static `Stream`, or `None`."""
    # Does not unwrap `when`/`whennot` gates (unlike `const_value()`), keeping
    # clock and EOF-sensitive checks intact.
    src = self.static_source(stream)
    return src if src is not None and src.is_one_periodic else None

  def const_bool(self, stream: Stream) -> bool | None:
    """Returns `bool(v)` for a direct 1-periodic static `Stream`, or `None`."""
    const_s = self.one_periodic_stream(stream)
    if const_s is None:
      return None
    return when_selector_matches_const(None, const_s.const_value)

  def unwrap_when(
      self,
      stream: Stream,
      *,
      can_unwrap: Callable[[Node], bool] | None = None,
  ) -> Stream:
    """Walks backward through `when`/`whennot` payload chains (cycle-safe)."""
    curr = self.resolve_stream(stream)
    seen: set[int] = set()
    while curr.id not in seen:
      seen.add(curr.id)
      prod = self._producer.get(curr.id)
      if (
          prod is not None
          and prod.is_primitive('when', 'whennot')
          and len(prod.inputs) >= 2
          and (can_unwrap is None or can_unwrap(prod))
      ):
        curr = self.resolve_stream(prod.inputs[1])
        continue
      break
    return curr

  def const_value(self, stream: Stream) -> tuple[bool, Any]:
    """Returns `(True, val)` if `stream` is 1-periodic under `when` gates."""
    # Walks backward through `when`/`whennot` chains via `unwrap_when()`.
    const_s = self.one_periodic_stream(self.unwrap_when(stream))
    if const_s is None:
      return False, None
    return True, const_s.const_value

  def normalize_when_selector(
      self,
      selector_stream: Stream,
      selector: WhenSelector | None = None,
      *,
      op: str = 'when',
  ) -> tuple[bool, frozenset[TagKey], bool]:
    """Returns canonical `(is_boolean, values, negated)` for a when/whennot."""
    return normalize_when_selector(
        selector, is_bool=self.is_bool_stream(selector_stream), op=op
    )

  def is_always_active_when(
      self,
      selector_stream: Stream,
      selector: WhenSelector | None = None,
      *,
      op: str = 'when',
      norm: tuple[bool, frozenset[TagKey], bool] | None = None,
  ) -> bool:
    """Returns True when `when`/`whennot` statically selects every parent tick."""
    if norm is None:
      norm = self.normalize_when_selector(selector_stream, selector, op=op)
    if is_tautological_selector(norm):
      return True
    const_s = self.one_periodic_stream(selector_stream)
    if const_s is None:
      return False
    return bool(
        when_selector_matches_const(selector, const_s.const_value, op=op)
    )

  def resolve_clock_selector_step(
      self,
      cond_s: Stream,
      selector: WhenSelector | None = None,
      *,
      op: str = 'when',
      can_unwrap_when: Callable[[Node], bool] | None = None,
      can_unwrap_node: Callable[[Node], bool] | None = None,
      can_unwrap_poly: Callable[[Stream, Node], bool] | None = None,
  ) -> tuple[Stream, tuple[bool, frozenset[TagKey], bool], bool] | None:
    """Resolves a `when`/`whennot` selector to `(stream, norm, is_const_false)`.

    Unwraps `when`/`whennot` chains, boolean `__invert__`, and boolean-constant
    indicator `merge` nodes subject to caller rate guards.

    Args:
      cond_s: Selector stream evaluated at the `when`/`whennot` site.
      selector: Optional `WhenSelector` describing matching values/negation.
      op: Primitive name (`'when'` or `'whennot'`).
      can_unwrap_when: Optional guard returning True when a `when`/`whennot`
        producer may be unwrapped onto the caller's base clock.
      can_unwrap_node: Optional guard returning True when a boolean invert or
        indicator `merge` producer may be unwrapped.
      can_unwrap_poly: Optional guard checking whether a polymorphic static
        selector stream may be unwrapped across a producer node.

    Returns:
      `(canonical_stream, normalized_selector, is_const_false)`, or `None` when
      the selector is statically always active (tautological or matching
      constant).
    """
    if op == 'whennot':
      selector = WhenSelector(is_boolean=True, negated=True)

    def _indicator_merge(
        prod: Node, expected: bool, seen: set[int]
    ) -> tuple[Stream, tuple[bool, frozenset[TagKey], bool], bool] | None | Any:
      lookup = prod.kwargs.get('lookup')
      if not isinstance(lookup, MergeSelector):
        return _UNRESOLVED_INDICATOR
      arm_bools: list[bool] = []
      for arm_stream in prod.inputs[1:]:
        val = self.const_bool(arm_stream)
        if val is None:
          return _UNRESOLVED_INDICATOR
        arm_bools.append(val)
      sel_stream = self.unwrap_when(prod.inputs[0], can_unwrap=can_unwrap_when)
      if lookup.is_boolean:
        if arm_bools[0] == arm_bools[1]:
          if arm_bools[0] == expected:
            return None
          return (
              prod.output,
              (True, frozenset({(True, expected)}), False),
              False,
          )
        if can_unwrap_poly is not None and not can_unwrap_poly(
            sel_stream, prod
        ):
          return _UNRESOLVED_INDICATOR
        return _refine_bool(sel_stream, arm_bools[0] == expected, seen)
      default_idx = lookup.default_index
      negated = (
          default_idx is not None and arm_bools[default_idx] == expected
      )
      tags = frozenset(
          key
          for key, idx in lookup.arms.items()
          if (arm_bools[idx] == expected) != negated
      )
      if not negated and not tags:
        return (
            prod.output,
            (True, frozenset({(True, expected)}), False),
            False,
        )
      norm = self.normalize_when_selector(
          sel_stream,
          WhenSelector(is_boolean=False, values=tags, negated=negated),
      )
      if is_tautological_selector(norm):
        return None
      if can_unwrap_poly is not None and not can_unwrap_poly(sel_stream, prod):
        return _UNRESOLVED_INDICATOR
      if norm[0] and len(norm[1]) == 1:
        ((_, raw_truth),) = tuple(norm[1])
        return _refine_bool(sel_stream, raw_truth != norm[2], seen)
      return (sel_stream, norm, False)

    def _refine_bool(
        cond: Stream, truth: bool, seen: set[int]
    ) -> tuple[Stream, tuple[bool, frozenset[TagKey], bool], bool] | None:
      curr = self.resolve_stream(cond)
      expected = truth
      while curr.id not in seen:
        seen.add(curr.id)
        unwrapped = self.unwrap_when(curr, can_unwrap=can_unwrap_when)
        if unwrapped is not curr:
          curr = unwrapped
          if curr.id in seen:
            break
          seen.add(curr.id)
        cb = self.const_bool(curr)
        if cb is not None:
          if cb == expected:
            return None
          return (curr, (True, frozenset({(True, expected)}), False), True)
        prod = self._producer.get(curr.id)
        if prod is None:
          break
        if (
            prod.is_stream_op('__invert__')
            and len(prod.inputs) == 1
            and (can_unwrap_node is None or can_unwrap_node(prod))
            and self.is_bool_stream(prod.inputs[0])
            and (
                can_unwrap_poly is None
                or can_unwrap_poly(prod.inputs[0], prod)
            )
        ):
          curr = self.resolve_stream(prod.inputs[0])
          expected = not expected
          continue
        if prod.is_primitive('merge') and (
            can_unwrap_node is None or can_unwrap_node(prod)
        ):
          indicator = _indicator_merge(prod, expected, seen)
          if indicator is not _UNRESOLVED_INDICATOR:
            return indicator
        break
      return (curr, (True, frozenset({(True, expected)}), False), False)

    if selector is None or selector.is_boolean:
      truth = True if selector is None else not selector.negated
      return _refine_bool(cond_s, truth, set())
    sel_s = self.unwrap_when(cond_s, can_unwrap=can_unwrap_when)
    norm = self.normalize_when_selector(sel_s, selector)
    is_bool, vals, _ = norm
    if is_bool and len(vals) == 1:
      ((_, truth),) = tuple(vals)
      return _refine_bool(cond_s, truth, set())
    if self.is_always_active_when(sel_s, selector, norm=norm):
      return None
    return (sel_s, norm, False)

  def require_finalized(self) -> None:
    """Raises RuntimeError unless mark_finalized() has completed."""
    if not self._finalized:
      raise RuntimeError('Graph has not been finalized; call finalize() first.')

  def mark_finalized(self) -> None:
    """Marks this Graph finalized after verifying all nodes are resolved."""
    if any(not node.is_resolved for node in self._nodes):
      raise RuntimeError('Cannot finalize a Graph with unresolved nodes.')
    self._finalized = True

  def empty_like(self) -> 'Graph':
    """Returns an empty Graph with the same `timing` and `domain` as this one.

    Every copy of a Graph starts from here, so that no copy falls back to the
    default timing or domain.
    """
    return Graph(timing=self.timing, domain=self.domain)

  def clone_unfinalized(self) -> 'Graph':
    """Returns an unfinalized shallow copy sharing existing `Stream`s."""
    self.require_finalized()
    cloned = self.empty_like()
    for stream in self._streams.values():
      cloned.add_stream(stream)
    for sid, aliases in self._extra_names.items():
      cloned._extra_names[sid] = list(aliases)  # pylint: disable=protected-access
    for sid, fwd_set in self._forwarded_names.items():
      cloned._forwarded_names[sid] = set(fwd_set)  # pylint: disable=protected-access
    cloned._stream_node_scopes.update(self._stream_node_scopes)  # pylint: disable=protected-access
    for node in self._nodes:
      node_copy = cloned.add_node(
          op=node.op,
          name=node.name,
          output=node.output,
          step_func=node.step_func,
          kwargs=dict(node.kwargs),
          is_stateful=node.is_stateful,
          arms=node.arms,
          prefixes=node.prefixes,
          node_scopes=node.node_scopes,
          is_lowered_synth=node.is_lowered_synth,
          lowered_origin=node.lowered_origin,
          cse_scope_ids=node.cse_scope_ids,
      )
      cloned.rewire_node(
          node_copy,
          inputs=node.inputs,
          resets=node.resets,
      )
    for scope in self._node_scopes:
      cloned.add_node_scope(scope)
    cloned._stream_aliases.update(self._stream_aliases)  # pylint: disable=protected-access
    cloned._base_clock_streams.update(self._base_clock_streams)  # pylint: disable=protected-access
    cloned._clock_annotated_streams.update(self._clock_annotated_streams)  # pylint: disable=protected-access
    cloned._lifted_bool_merge_streams.update(self._lifted_bool_merge_streams)  # pylint: disable=protected-access
    cloned._clock_annotations.extend(self._clock_annotations)  # pylint: disable=protected-access
    cloned._clock_constraints.extend(self._clock_constraints)  # pylint: disable=protected-access
    cloned._clock_predicates.extend(self._clock_predicates)  # pylint: disable=protected-access
    if self._output is not None:
      cloned.set_output(self._output)
    return cloned

  def clone_streams(
      self, *, exclude_ids: AbstractSet[int] = frozenset()
  ) -> tuple['Graph', dict[int, Stream]]:
    """Returns a fresh unfinalized `Graph` with cloned dynamic `Stream`s.

    Static `Stream`s are shared (read-only); dynamic `Stream`s are freshly
    allocated so the returned graph can be executed independently of `self`.
    Preserves stream aliases and base-clock pins.

    Args:
      exclude_ids: Optional set of stream IDs omitted from the cloned graph
        (for example, internal streams hidden inside a fused subgraph island).

    Returns:
      `(new_graph, stream_map)` mapping original `stream.id` to the stream
      registered in `new_graph`.
    """
    self.require_finalized()
    new_graph = self.empty_like()
    stream_map: dict[int, Stream] = {}
    for stream in self._streams.values():
      if stream.id in exclude_ids or stream.id in self._stream_aliases:
        continue
      if stream.static:
        stream_map[stream.id] = stream
        new_graph.add_stream(stream)
      else:
        dup = Stream._new_detached(name=stream.name)  # pylint: disable=protected-access
        stream_map[stream.id] = dup
        new_graph.add_stream(dup)
      for alias in self.stream_names(stream):
        if alias and alias != stream.name:
          new_graph.add_stream_name(
              stream_map[stream.id],
              alias,
              forwarded=self.is_forwarded_stream_name(stream, alias),
          )
      if self.is_base_clock_pinned(stream):
        new_graph.pin_base_clock(stream_map[stream.id])
      if stream.id in self._clock_annotated_streams:
        new_graph.mark_clock_annotated(stream_map[stream.id])
      if self.is_lifted_bool_merge(stream):
        new_graph.mark_lifted_bool_merge(stream_map[stream.id])
      if s_scopes := self._stream_node_scopes.get(stream.id):
        new_graph.set_stream_node_scopes(stream_map[stream.id], s_scopes)
    for old_id, target in self._stream_aliases.items():
      resolved = self.resolve_stream(target)
      mapped = stream_map.get(resolved.id)
      if mapped is not None:
        stream_map[old_id] = mapped
    for scope in self._node_scopes:
      remapped_inputs = tuple(
          (
              p_name,
              stream_map.get(
                  (res := self.resolve_stream(raw_s)).id,
                  res,
              ),
          )
          for p_name, raw_s in scope.inputs
      )
      remapped_outputs = tuple(
          (
              p_name,
              stream_map.get(
                  (res := self.resolve_stream(raw_s)).id,
                  res,
              ),
          )
          for p_name, raw_s in scope.outputs
      )
      remapped_resets = tuple(
          mapped
          for raw_r in scope.resets
          if (mapped := stream_map.get(self.resolve_stream(raw_r).id))
          is not None
      )
      new_graph.add_node_scope(
          NodeScope(
              id=scope.id,
              func_name=scope.func_name,
              name=scope.name,
              prefixes=scope.prefixes,
              parent_id=scope.parent_id,
              inputs=remapped_inputs,
              outputs=remapped_outputs,
              resets=remapped_resets,
          )
      )

    def _remap_stream(s: Stream) -> Stream:
      res = self.resolve_stream(s)
      return stream_map.get(res.id, res)

    for ann in self._clock_annotations:
      remapped = remap_clock_annotation(
          ann, _remap_stream, is_live=new_graph.has_stream
      )
      if remapped is not None:
        new_graph.add_clock_annotation(remapped)
    for con in self._clock_constraints:
      remapped = remap_clock_constraint(
          con, _remap_stream, is_live=new_graph.has_stream
      )
      if remapped is not None:
        new_graph.add_clock_constraint(remapped)
    for pred_dir in self._clock_predicates:
      remapped = remap_predicate_directive(
          pred_dir,
          _remap_stream,
          is_live=new_graph.has_stream,
          arm_cache=new_graph._arm_remap_cache,  # pylint: disable=protected-access
      )
      if remapped is not None:
        if pred_dir.arms:
          remapped = dataclasses.replace(
              remapped, arms=new_graph.remap_arms(pred_dir.arms, stream_map)
          )
        new_graph.add_clock_predicate(remapped)
    return new_graph, stream_map

  def collect_root_streams(
      self,
      extra_roots: Iterable[Any] | None = None,
      *,
      include_output: bool = True,
  ) -> list[Stream]:
    """Collects unique root Streams from `output` and optional `extra_roots`."""
    roots: list[Stream] = list(self.output_streams()) if include_output else []
    seen: set[int] = {s.id for s in roots}

    def add_unique(stream: Stream) -> None:
      if stream.id not in seen:
        seen.add(stream.id)
        roots.append(stream)

    if extra_roots is not None:
      if isinstance(extra_roots, str):
        raise TypeError(
            'extra_roots must be an iterable of streams/nodes/names, not a '
            'bare str.'
        )
      named_roots: list[str] = []
      for item in extra_roots:
        if isinstance(item, str):
          named_roots.append(item)
        elif isinstance(item, Node):
          self.validate_node(item)
          add_unique(self.resolve_stream(item.output))
        elif isinstance(item, Stream):
          add_unique(self.resolve_stream(item))
        else:
          raise TypeError(
              'extra_roots elements must be Stream, Node, or str, got '
              f'{type(item).__name__}.'
          )
      if named_roots:
        for stream in self.resolve_named_streams(named_roots).values():
          add_unique(stream)
    return roots

  def remap_arms(
      self,
      scopes: tuple[ArmScope, ...],
      stream_map: Mapping[int, Stream],
  ) -> tuple[ArmScope, ...]:
    """Remaps `ArmScope` tokens, preserving per-scope identity across `self`."""
    if not scopes:
      return ()
    out: list[ArmScope] = []
    cache = self._arm_remap_cache
    for sc in scopes:
      mapped = cache.get(id(sc))
      if mapped is None:
        cond = (
            stream_map.get(sc.cond.id, sc.cond)
            if isinstance(sc.cond, Stream)
            else sc.cond
        )
        mapped = dataclasses.replace(sc, cond=cond)
        cache[id(sc)] = mapped
      out.append(mapped)
    return tuple(out)

  def copy_node_into(
      self,
      node: Node,
      stream_map: Mapping[int, Stream],
      *,
      step_func: Callable[..., Any] | None = None,
      kwargs: Mapping[str, Any] | None = None,
  ) -> Node:
    """Appends a remapped copy of `node` into `self` using `stream_map`."""
    remapped_arms = self.remap_arms(node.arms, stream_map)
    remapped_origin = (
        stream_map.get(node.lowered_origin.id, node.lowered_origin)
        if node.lowered_origin is not None
        else None
    )
    node_kwargs = dict(node.kwargs if kwargs is None else kwargs)
    if node.is_auto() and 'to' in node_kwargs:
      node_kwargs['to'] = resolve_clock_expr(
          node_kwargs['to'], lambda s: stream_map.get(s.id, s)
      )
    copy_nd = self.add_node(
        op=node.op,
        name=node.name,
        output=stream_map[node.output.id],
        step_func=node.step_func if step_func is None else step_func,
        kwargs=node_kwargs,
        is_stateful=node.is_stateful,
        arms=remapped_arms,
        prefixes=node.prefixes,
        node_scopes=node.node_scopes,
        is_lowered_synth=node.is_lowered_synth,
        lowered_origin=remapped_origin,
        cse_scope_ids=node.cse_scope_ids,
    )
    self.rewire_node(
        copy_nd,
        inputs=tuple(stream_map.get(s.id, s) for s in node.inputs),
        resets=tuple(stream_map.get(r.id, r) for r in node.resets),
    )
    return copy_nd

  def validate_node(self, node: Node) -> None:
    """Verifies that this Graph is finalized and owns node."""
    self.require_finalized()
    if (
        node.id < 0
        or node.id >= len(self._nodes)
        or self._nodes[node.id] is not node
    ):
      raise ValueError(f'Node {node!r} does not belong to this Graph.')

  def set_output(self, output: Any) -> None:
    """Validates, normalizes, and registers streams in the Graph output."""
    if self._finalized:
      raise RuntimeError('Cannot set output on an already finalized Graph.')

    self._output = map_output_leaves(self.add_stream, output)

  def resolve_named_streams(self, names: Iterable[str]) -> dict[str, Stream]:
    """Resolves explicit stream names to unique Streams in this Graph."""
    self.require_finalized()
    if isinstance(names, str):
      raise TypeError(
          'streams must be an iterable of stream names, not a bare str.'
      )
    by_name: dict[str, dict[int, Stream]] = {}
    by_leaf: dict[str, dict[int, Stream]] = {}
    for stream in self._streams.values():
      if stream.id in self._stream_aliases:
        continue
      for s_name in self.stream_names(stream):
        for index, key in (
            (by_name, s_name),
            (by_leaf, s_name.rsplit('/', 1)[-1]),
        ):
          bucket = index.setdefault(key, {})
          bucket.setdefault(stream.id, stream)
    resolved: dict[str, Stream] = {}
    for name in names:
      if not isinstance(name, str) or not name:
        raise ValueError(f'Stream name must be a non-empty str, got {name!r}.')
      matches = tuple(by_name.get(name, {}).values())
      if not matches and '/' not in name:
        matches = tuple(by_leaf.get(name, {}).values())
      if not matches:
        raise KeyError(f'Unknown stream name {name!r} in Graph.')
      if len(matches) > 1:
        raise ValueError(
            f'Ambiguous stream name {name!r} matches {len(matches)} streams '
            'in Graph.'
        )
      resolved[name] = matches[0]
    return resolved

  def add_stream(self, stream: Stream) -> Stream:
    """Registers a Stream in the graph if absent and returns it."""
    if not isinstance(stream, Stream):
      raise TypeError(f'Expected Stream, got {type(stream).__name__}.')
    if stream.id not in self._streams:
      self._streams[stream.id] = stream
      self._consumers.setdefault(stream.id, [])
    return stream

  def add_node(
      self,
      *,
      op: str,
      name: str,
      output: Stream,
      step_func: Callable[..., Any],
      kwargs: dict[str, Any],
      is_stateful: bool = False,
      arms: tuple[ArmScope, ...] = (),
      prefixes: tuple[tuple[str, int], ...] = (),
      node_scopes: tuple[tuple[int, int], ...] = (),
      is_lowered_synth: bool = False,
      lowered_origin: Stream | None = None,
      cse_scope_ids: frozenset[int] = frozenset(),
  ) -> Node:
    """Appends a new primitive Node and registers its output stream."""
    if self._finalized:
      raise RuntimeError('Cannot add nodes to an already finalized Graph.')
    if not isinstance(output, Stream):
      raise TypeError(
          f'Node output must be a Stream, got {type(output).__name__}.'
      )
    if output.static:
      raise TypeError(
          f'Node output stream {output} cannot be a static Stream.'
      )
    if output.id in self._producer:
      raise ValueError(
          f'Stream {output} already has producer {self._producer[output.id]}.'
      )
    self.add_stream(output)
    node = Node(
        node_id=len(self._nodes),
        op=op,
        name=name,
        output=output,
        step_func=step_func,
        kwargs=kwargs,
        is_stateful=is_stateful,
        arms=arms,
        prefixes=prefixes,
        node_scopes=node_scopes,
        is_lowered_synth=is_lowered_synth,
        lowered_origin=lowered_origin,
        cse_scope_ids=cse_scope_ids,
    )
    self._nodes.append(node)
    self._producer[output.id] = node
    self._lowered_timings.clear()
    return node

  def rewire_node(
      self,
      node: Node,
      *,
      inputs: tuple[Stream, ...],
      resets: tuple[Stream, ...] = (),
  ) -> None:
    """Updates resolved input and reset streams of node and refreshes edges."""
    for stream in (*inputs, *resets):
      if not isinstance(stream, Stream):
        raise TypeError(
            f'Expected Stream in rewire_node, got {type(stream).__name__}.'
        )
    if node.is_resolved:
      for stream in node.input_streams():
        cons = self._consumers.get(stream.id)
        if cons is not None and node in cons:
          cons.remove(node)
    node.resolve(inputs=inputs, resets=resets)
    for stream in (*node.inputs, *node.resets):
      self.add_stream(stream)
    for stream in node.input_streams():
      self._consumers[stream.id].append(node)
    self._lowered_timings.clear()

  def resolve_stream(self, stream: Stream) -> Stream:
    """Follows replacement aliases with path compression and returns target."""
    if not isinstance(stream, Stream):
      raise TypeError(f'Expected Stream, got {type(stream).__name__}.')
    curr = stream
    aliases = self._stream_aliases
    nxt = aliases.get(curr.id)
    if nxt is None:
      return curr
    if nxt.id not in aliases:
      return nxt
    seen: set[int] = {curr.id}
    path: list[int] = [curr.id]
    curr = nxt
    while (nxt := aliases.get(curr.id)) is not None and curr.id not in seen:
      seen.add(curr.id)
      path.append(curr.id)
      curr = nxt
    if len(path) > 1 and curr.id not in seen:
      for src_id in path[:-1]:
        aliases[src_id] = curr
    return curr

  def resolve_stream_id(self, stream_id: int) -> Stream | None:
    """Resolves a live or replaced stream ID to its active Stream, if any."""
    if isinstance(stream_id, bool) or not isinstance(stream_id, int):
      return None
    curr = self._stream_aliases.get(stream_id)
    if curr is None:
      return self._streams.get(stream_id)
    return self.resolve_stream(curr)

  def replace_stream(
      self,
      old_stream: Stream,
      new_stream: Stream,
  ) -> None:
    """Rewires all consumers and outputs from old_stream to new_stream."""
    self.require_finalized()
    self._replace_stream(old_stream, new_stream)

  def _replace_stream(
      self,
      old_stream: Stream,
      new_stream: Stream,
  ) -> None:
    """Unchecked `replace_stream` shared with `GraphBuilder.finalize()`."""
    if not isinstance(old_stream, Stream) or not isinstance(new_stream, Stream):
      raise TypeError('replace_stream expects Stream arguments.')
    if old_stream.id in self._stream_aliases:
      prev = self.resolve_stream(old_stream)
      raise ValueError(
          f'Stream {old_stream} has already been replaced by {prev}; '
          'replace the active alias target instead.'
      )
    new_s = self.resolve_stream(new_stream)
    if old_stream is new_s:
      return
    self.add_stream(new_s)

    old_prod = self._producer.get(old_stream.id)
    is_shared_target = any(
        c is not old_prod for c in self._consumers.get(new_s.id, ())
    ) or any(leaf is new_s for leaf in iter_output_leaves(self._output))
    if not is_shared_target:
      for n in self._nodes:
        if any(
            isinstance(a.cond, Stream) and self.resolve_stream(a.cond) is new_s
            for a in n.arms
        ):
          is_shared_target = True
          break

    def remap(streams: tuple[Stream, ...]) -> tuple[Stream, ...]:
      return tuple(new_s if s is old_stream else s for s in streams)

    for consumer in list(self._consumers.get(old_stream.id, ())):
      self.rewire_node(
          consumer,
          inputs=remap(consumer.inputs),
          resets=remap(consumer.resets),
      )
    if self._output is not None:
      self._output = map_output_leaves(
          lambda leaf: new_s if leaf is old_stream else leaf, self._output
      )
    for s_name in self.stream_names(old_stream):
      if self.is_explicit_stream_name(old_stream, s_name):
        self.add_stream_name(
            new_s,
            s_name,
            forwarded=is_shared_target
            or self.is_forwarded_stream_name(old_stream, s_name),
        )
    if self.is_polymorphic_static(new_s):
      if self._clock_annotations:
        self._clock_annotations = [
            ann
            for ann in self._clock_annotations
            if ann.check_only
            or self.resolve_stream(ann.stream) is not old_stream
        ]
    elif old_stream.id in self._clock_annotated_streams:
      self._clock_annotated_streams.add(new_s.id)
    self._stream_aliases[old_stream.id] = new_s
    self._lowered_timings.clear()

  def _is_builtin_scalar_arg(
      self,
      arg: Any,
      seen: set[int],
      args_fn: Callable[[Node], Sequence[Any]] | None,
      *,
      strict_builtin: bool = False,
  ) -> bool:
    """Returns True if `arg` is a built-in scalar literal or scalar `Stream`."""
    if isinstance(arg, Stream):
      return self._is_builtin_scalar_stream(
          arg, seen, args_fn=args_fn, strict_builtin=strict_builtin
      )
    return (
        type(arg) in BUILTIN_SCALAR_TYPES
        if strict_builtin
        else is_builtin_scalar_value(arg)
    )

  def is_builtin_scalar_stream(
      self,
      stream: Stream,
      *,
      strict_builtin: bool = False,
  ) -> bool:
    """Returns True when `stream` only emits built-in Python scalar values."""
    return self._is_builtin_scalar_stream(
        stream, set(), strict_builtin=strict_builtin
    )

  def _is_builtin_scalar_stream(
      self,
      stream: Stream,
      seen: set[int],
      *,
      args_fn: Callable[[Node], Sequence[Any]] | None = None,
      strict_builtin: bool = False,
  ) -> bool:
    """Returns True if `stream` only emits built-in Python scalars."""
    s = self.resolve_stream(stream)
    # Coinductive (greatest-fixed-point) cycle guard: sound with a shared
    # non-backtracking `seen` set only because all recursive checks below
    # combine strictly via short-circuiting `all(...)`.
    if s.id in seen:
      return True
    seen.add(s.id)
    src = self.static_source(s)
    if src is not None and src.static_sequence is not None:
      return all(
          type(v) in BUILTIN_SCALAR_TYPES
          if strict_builtin
          else is_builtin_scalar_value(v)
          for v in src.static_sequence.iter_atoms()
      )
    prod = self._producer.get(s.id)
    if prod is None:
      return False
    if is_builtin_scalar_step_func(prod.step_func):
      return True
    raw_args = prod.inputs if args_fn is None else args_fn(prod)
    pos_args = logical_positional_args(prod, raw_args)
    args: Sequence[Any] = raw_args if pos_args is None else pos_args
    child_strict = strict_builtin
    if prod.is_primitive('counter', 'prefix_sum', 'pre'):
      check_args: Sequence[Any] | None = prod.data_input_args(args)
    elif prod.op in _SCALAR_STREAM_OPS and prod.is_stream_op():
      check_args = args
      if prod.op not in BOOL_PRODUCER_OPS:
        child_strict = True
    else:
      check_args = prod.value_forward_args(args)
    if not check_args:
      return False
    child_seen = set() if child_strict and not strict_builtin else seen
    return all(
        self._is_builtin_scalar_arg(
            arg, child_seen, args_fn, strict_builtin=child_strict
        )
        for arg in check_args
    )

  def is_bool_stream(
      self,
      stream: Stream,
      seen: set[int] | None = None,
      *,
      args_fn: Callable[[Node], Sequence[Any]] | None = None,
  ) -> bool:
    """Returns True when stream is statically guaranteed to emit Python `bool`s.

    Conservatively disables the unconditional scalar-bool assumption on rich
    comparison operators (`==`, `!=`, `<`, `<=`, `>`, `>=`): comparisons are
    only treated as boolean streams when both operands are statically proven to
    carry built-in Python scalar types (`bool`, `int`, `float`, `complex`,
    `str`, `bytes`, `bytearray`, `None`, or standard `enum.Enum`). Array
    comparisons (`np.ndarray`, `jax.Array`) and custom objects overloading rich
    comparisons return `False`.

    Args:
      stream: Target `Stream` to classify.
      seen: Optional cycle-detection set of already-visited stream IDs.
      args_fn: Optional callback providing unresolved pending node inputs
        during Stage-1 construction.

    Returns:
      `True` if every emitted non-`Absent` value of `stream` is guaranteed to
      be a Python `bool`.
    """
    s = self.resolve_stream(stream)
    active_seen = set() if seen is None else seen
    # Coinductive (greatest-fixed-point) cycle guard; sound with a shared
    # non-backtracking `active_seen` set only because all recursive checks
    # combine strictly via short-circuiting `all(...)`.
    if s.id in active_seen:
      return True
    active_seen.add(s.id)
    src = self.static_source(s)
    if src is not None and src.static_sequence is not None:
      return src.static_sequence.is_bool()
    prod = self._producer.get(s.id)
    if prod is None:
      return False
    if prod.is_primitive('is_', 'is_not', 'to_bool') or prod.is_reset_latch():
      return True
    raw_args = prod.inputs if args_fn is None else args_fn(prod)
    pos_args = logical_positional_args(prod, raw_args)
    args: Sequence[Any] = raw_args if pos_args is None else pos_args
    if prod.op in BOOL_PRODUCER_OPS and prod.is_stream_op():
      return len(args) == 2 and all(
          self._is_builtin_scalar_arg(arg, set(), args_fn) for arg in args
      )
    if prod.is_stream_op('__invert__'):
      check_args: Sequence[Any] | None = args[:1]
    elif prod.op in BOOL_BINARY_OPS and prod.is_stream_op():
      check_args = args[:2] if len(args) >= 2 else ()
    else:
      check_args = prod.value_forward_args(args)
    if not check_args:
      return False
    return all(
        isinstance(arg, bool)
        or (
            isinstance(arg, Stream)
            and self.is_bool_stream(arg, active_seen, args_fn=args_fn)
        )
        for arg in check_args
    )

  def input_streams(self) -> tuple[Stream, ...]:
    """Returns unique external dynamic input Streams in first-seen order."""
    return tuple(
        s
        for s in self._streams.values()
        if not s.static
        and s.id not in self._producer
        and s.id not in self._stream_aliases
    )

  def output_streams(self) -> tuple[Stream, ...]:
    """Returns unique Stream leaves in self.output in first-seen order."""
    return _unique_streams(iter_output_leaves(self._output))

  def alias_streams(
      self,
      replacements: Mapping[int, Stream],
      *,
      source_graph: 'Graph | None' = None,
  ) -> None:
    """Aliases stream IDs to replacement streams and remaps `output`."""
    if not replacements:
      return
    name_src = source_graph if source_graph is not None else self
    for old_id, new_s in replacements.items():
      self._stream_aliases[old_id] = new_s
      src_s = name_src.resolve_stream_id(old_id)
      if src_s is not None:
        for s_name in name_src.stream_names(src_s):
          self.add_stream_name(
              new_s,
              s_name,
              forwarded=name_src.is_forwarded_stream_name(src_s, s_name),
          )
    if self._output is not None:
      self.set_output(
          map_output_leaves(
              lambda leaf: replacements.get(leaf.id, leaf), self._output
          )
      )

  def _discard_stream_entry(self, stream_id: int) -> None:
    """Drops a dead or replaced stream ID from graph tables (keeping aliases)."""
    self._producer.pop(stream_id, None)
    self._consumers.pop(stream_id, None)
    self._streams.pop(stream_id, None)
    self._stream_node_scopes.pop(stream_id, None)
    self._extra_names.pop(stream_id, None)
    self._forwarded_names.pop(stream_id, None)
    self._base_clock_streams.discard(stream_id)
    self._clock_annotated_streams.discard(stream_id)
    self._lifted_bool_merge_streams.discard(stream_id)

  def retain_nodes(self, live_nodes: Iterable[Node]) -> int:
    """Retains only live_nodes in instantiation order and renumbers node IDs.

    Args:
      live_nodes: Iterable of `Node`s belonging to this finalized `Graph` to
        keep.

    Returns:
      The number of dead nodes removed from this `Graph`.
    """
    self.require_finalized()
    keep_ids: set[int] = set()
    for node in live_nodes:
      self.validate_node(node)
      keep_ids.add(node.id)
    removed_count = len(self._nodes) - len(keep_ids)
    if removed_count == 0:
      return 0
    retained = [node for node in self._nodes if node.id in keep_ids]
    dead_output_ids = {
        node.output.id for node in self._nodes if node.id not in keep_ids
    }
    stale = [
        src_id
        for src_id, dst in list(self._stream_aliases.items())
        if self.resolve_stream(dst).id in dead_output_ids
    ]
    for src_id in stale:
      self._stream_aliases.pop(src_id, None)
    drop_ids = dead_output_ids | {
        src_id for src_id in stale if src_id not in self._producer
    }
    for sid in drop_ids:
      self._discard_stream_entry(sid)
    for sid, cons_list in list(self._consumers.items()):
      self._consumers[sid] = [c for c in cons_list if c.id in keep_ids]
    for new_id, node in enumerate(retained):
      node.id = new_id
    self._nodes = retained
    self.prune_node_scopes()
    self.prune_clock_metadata()
    self._lowered_timings.clear()
    return removed_count

  def prune_clock_metadata(self) -> None:
    """Resolves aliases and drops clock metadata referencing pruned streams."""
    if self._clock_annotations:
      self._clock_annotations = [
          remapped
          for ann in self._clock_annotations
          if (
              remapped := remap_clock_annotation(
                  ann, self.resolve_stream, is_live=self.has_stream
              )
          )
          is not None
      ]
    self._clock_annotated_streams = {
        sid for sid in self._clock_annotated_streams if sid in self._streams
    } | {
        self.resolve_stream(ann.stream).id
        for ann in self._clock_annotations
        if not ann.check_only
    }
    if self._clock_constraints:
      self._clock_constraints = [
          remapped
          for con in self._clock_constraints
          if (
              remapped := remap_clock_constraint(
                  con, self.resolve_stream, is_live=self.has_stream
              )
          )
          is not None
      ]
    if self._clock_predicates:
      arm_cache: dict[int, ArmScope] = {}
      self._clock_predicates = [
          remapped
          for pred_dir in self._clock_predicates
          if (
              remapped := remap_predicate_directive(
                  pred_dir,
                  self.resolve_stream,
                  is_live=self.has_stream,
                  arm_cache=arm_cache,
              )
          )
          is not None
      ]
    for node in self._nodes:
      if node.is_auto() and 'to' in node.kwargs:
        node.kwargs['to'] = resolve_clock_expr(
            node.kwargs['to'], self.resolve_stream
        )

  def prune_node_scopes(self) -> None:
    """Drops `@psyre_node` scopes with no surviving nodes, outputs, or kids."""
    if not self._node_scopes:
      return
    live_scope_ids: set[int] = set()
    for node in self._nodes:
      for sid, _ in node.node_scopes:
        live_scope_ids.add(sid)
    for scope in reversed(self._node_scopes):
      has_live_out = any(
          self.has_stream(self.resolve_stream(s)) for _, s in scope.outputs
      )
      if scope.id in live_scope_ids or has_live_out:
        live_scope_ids.add(scope.id)
        if scope.parent_id is not None:
          live_scope_ids.add(scope.parent_id)
    self._node_scopes = [
        scope for scope in self._node_scopes if scope.id in live_scope_ids
    ]
    self._node_scope_by_id = {scope.id: scope for scope in self._node_scopes}

  def producer(self, stream: Stream) -> Node | None:
    """Returns the Node producing stream, or None for static/input streams."""
    if not isinstance(stream, Stream):
      raise TypeError(f'Expected Stream, got {type(stream).__name__}.')
    return self._producer.get(stream.id)

  def consumers(self, stream: Stream) -> tuple[Node, ...]:
    """Returns all Nodes reading stream in instantiation order."""
    if not isinstance(stream, Stream):
      raise TypeError(f'Expected Stream, got {type(stream).__name__}.')
    return tuple(self._consumers.get(stream.id, ()))

  def predecessors(
      self, node: Node, *, instantaneous_only: bool = False
  ) -> tuple[Node, ...]:
    """Returns producer Nodes feeding node (all or instantaneous-only).

    Instantaneous inputs are classified in the domain of this Graph.
    """
    self.validate_node(node)
    streams = (
        node.instantaneous_input_streams(self.domain)
        if instantaneous_only
        else node.input_streams()
    )
    return tuple(
        prod for s in streams if (prod := self._producer.get(s.id)) is not None
    )

  def successors(
      self, node: Node, *, instantaneous_only: bool = False
  ) -> tuple[Node, ...]:
    """Returns consumer Nodes reading node's output stream.

    Instantaneous inputs are classified in the domain of this Graph.
    """
    self.validate_node(node)
    out_id = node.output.id
    consumers = self._consumers.get(out_id, ())
    if not instantaneous_only:
      return tuple(consumers)
    return tuple(
        c
        for c in consumers
        if any(
            s.id == out_id
            for s in c.instantaneous_input_streams(self.domain)
        )
    )
