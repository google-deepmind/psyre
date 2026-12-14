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
"""Synchronous Lustre-style clock representation, inference, and checking.

Every stream in a finalized Psyre `Graph` is assigned a synchronous clock:

* **Base clock (`base` / `BASE_CLOCK`)**: ticks once on every global
  activation.
* **Subclock (`clock(<pred>)` / `<ck1> >> <ck2>`)**: ticks strictly on the
  subset of parent ticks where the selector stream satisfies `<pred>` (boolean
  `clock(c)` / `clock(~c)`, tagged `clock(s == v)` / `clock(s in {...})` /
  negated forms, or anonymous periodic boolean words `u(v)*`), chained with
  `>>` with leading `base >>` omitted.
* **Polymorphic clock (`?a`, `?b`, ...)**: a universally quantified clock
  variable (`∀ ?a. ?a`) attached to **all** unpinned static `Stream`s — both
  1-periodic constants such as `Stream(5)` and finite/periodic sequences such
  as `Stream([10, 20, 30])` or `Stream.periodic(prefix, period)`.

Polymorphism means a static `Stream` is **not** bound to a single fixed clock
(and `match`/`automaton` lowering never inserts `when(...)` downsampling nodes
around it). Instead, every consumer port (and every `with reset(r):` scope)
instantiates the static stream independently on its own local clock:

* A single static stream `s = Stream([10, 20, 30])` may be consumed both on
  the base clock `base` (e.g. `s + 1`) and on subclocks (e.g. inside `match(c)`
  or `merge(c, s, s)`). Each distinct `(stream, target_clock)` instantiation
  consumes `s`'s dense values `s[0], s[1], s[2], ...` starting from index `0`
  on *its own* active ticks.
* Under `Timing.SYNC`, `builder.lower_resets` realizes every subclocked
  polymorphic static stream instantiation with a gated `static_stream` node
  that emits `s[0], s[1], ...` on active ticks and `Absent` on inactive ticks.
* Under `Timing.ASYNC`, each consumer port's `StreamPort` cursor advances
  only on that consumer's active ticks (so no `Absent` insertion is needed),
  and `builder.lower_resets` inserts `static_stream` emitters where required
  to bound finite-horizon token counts (subclocked `merge`/`when`/`whennot`/
  `post` port 0, all-static stateless nodes, and all-static stateful resets).
* When a non-1-periodic static `Stream` is instantiated *inside* an active
  `with reset(r):` or `automaton` `state(...)` scope, Stage 1 emits it directly
  as a resettable stateful `static_stream` node (monomorphic to that scope's
  clock) whose index resets to `0` whenever an enclosing reset fires.
* For a static reset stream `r` in `with reset(r):`, its instantiation clock is
  determined by the enclosing `match`/`automaton` arms visible where `reset(r)`
  was entered (`reset_depth <= reset_index`). If `with reset(r):` wraps outside
  a `match`/`automaton`, `r` runs on that outer clock and is latched across the
  intervening `ClockStep`s down to the inner stateful node's clock.
* By contrast, *dynamic* streams (produced by a `Node` or unbound dynamic
  `Stream()`) and internal base-clock-pinned anchors (`Graph.pin_base_clock`)
  have concrete monomorphic clocks and *must* match their consumers' clocks
  (via explicit `when`/`whennot` or `match`/`automaton` lowering). To feed a
  global base-clock timed waveform into a `match`/`automaton` so inactive arms
  skip ticks (as in testbenches like ABRO or cruise control), anchor it with
  `when(Stream(True), seq)`: `match`/`automaton` inserts the per-arm `when`
  gates against that base-clock dynamic node before `optimize_graph` eliminates
  the outer `when(Stream(True), ...)` wrapper.

References:
  * Halbwachs et al., *The synchronous data flow programming language LUSTRE*,
    Proc. IEEE 79(9), 1991 (`when`/`current` hierarchical clocks).
  * Caspi & Pouzet, *Synchronous Kahn networks*, ICFP 1996.
  * Colaço & Pouzet, *Clocks as first class abstract types*, EMSOFT 2003
    (polymorphic clock calculus `∀ 'a. 'a` and `on` sampling).
  * Gaudelier, Cohen & Potop-Butucaru, *Relaxed activation analysis of dataflow
    networks — A clock calculus for machine learning and real-time scheduling*,
    FDL 2026 (arXiv:2607.21797).
"""

import collections
from collections.abc import Iterable, Iterator, Mapping, Sequence
import dataclasses

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import (
    causal_node_order,
)
from psyre.clock_expr import (
    BASE_CLOCK_EXPR,
    ClockExpr,
    ClockVar,
    StreamStepExpr,
    as_clock_expr,
    chain_clocks,
)
from psyre.common import (
    ArmScope,
    MergeSelector,
    TagKey,
    WhenSelector,
    format_tag,
    is_tautological_selector,
    tag_sort_key,
)
from psyre.graph import (
    Graph,
    Node,
    NodeScope,
    iter_output_leaves,
)
from psyre.periodic_clock import (
    PeriodicWord,
    format_periodic_tokens,
    format_periodic_word_str,
)
from psyre.static_stream import (
    ConcatWord,
    LiteralWord,
    RepeatWord,
    StaticSequence,
    StaticWord,
)
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


@dataclasses.dataclass(frozen=True)
class ClockStep:
  """Single subclock sampling refinement (`clock(<pred>)`)."""

  selector: Stream = dataclasses.field(compare=False)
  values: frozenset[TagKey]
  negated: bool = False
  is_boolean: bool = False
  selector_label: str = dataclasses.field(default='', compare=False)
  selector_id: int = dataclasses.field(init=False, repr=False)

  def __post_init__(self) -> None:
    object.__setattr__(self, 'selector_id', self.selector.id)
    if self.is_boolean and self.negated and len(self.values) == 1:
      ((is_b, truth),) = tuple(self.values)
      if is_b and isinstance(truth, bool):
        object.__setattr__(self, 'values', frozenset({(True, not truth)}))
        object.__setattr__(self, 'negated', False)

  def _to_clock_expr(self) -> ClockExpr:
    """Converts this `ClockStep` into a `StreamStepExpr`."""
    return StreamStepExpr(
        self.selector,
        self.values,
        negated=self.negated,
        is_boolean=self.is_boolean,
    )

  def __rshift__(self, other: object) -> ClockExpr:
    if isinstance(other, (ClockExpr, PeriodicWord, Clock, ClockStep)):
      return chain_clocks(self._to_clock_expr(), as_clock_expr(other))
    return NotImplemented

  def __rrshift__(self, other: object) -> ClockExpr:
    if isinstance(other, (ClockExpr, PeriodicWord, Clock, ClockStep)):
      return chain_clocks(as_clock_expr(other), self._to_clock_expr())
    return NotImplemented

  def __str__(self) -> str:
    if not self.is_boolean and not self.values:
      return 'base' if self.negated else 'f*'
    sel = self.selector_label or f'S_{self.selector.id}'
    if self.is_boolean and not self.negated and len(self.values) == 1:
      ((_, truth),) = tuple(self.values)
      return f'clock({sel})' if truth else f'clock(~{sel})'
    formatted = [
        format_tag(val) for _, val in sorted(self.values, key=tag_sort_key)
    ]
    if len(formatted) == 1:
      op = '!=' if self.negated else '=='
      return f'clock({sel} {op} {formatted[0]})'
    vals = ', '.join(formatted)
    op = 'not in' if self.negated else 'in'
    return f'clock({sel} {op} {{{vals}}})'

  def to_when_selector(self) -> WhenSelector:
    """Converts this `ClockStep` into the equivalent `WhenSelector`."""
    if self.is_boolean:
      if self.values == frozenset({(True, True)}):
        return WhenSelector(is_boolean=True, negated=self.negated)
      if self.values == frozenset({(True, False)}):
        return WhenSelector(is_boolean=True, negated=not self.negated)
    return WhenSelector(
        is_boolean=False,
        values=self.values,
        negated=self.negated,
    )


@dataclasses.dataclass(frozen=True)
class Clock:
  """Synchronous stream or node clock (`base`, `?a`, or `<step1> >> ...`).

  A `Clock` is either:
  * Concrete (`var is None`): rooted at the global base clock `base`
    (`BASE_CLOCK`) followed by zero or more `ClockStep` sampling refinements
    joined by `>>` (omitting leading `base >>` when refined).
  * Polymorphic (`var is not None`, e.g. `?a`, `?b`): the universally
    quantified clock assigned to unpinned static `Stream`s. Each consumer port
    instantiates a polymorphic static stream at the port's own concrete clock.
  """

  steps: tuple[ClockStep, ...] = ()
  var: str | None = None

  def __post_init__(self) -> None:
    if self.var is not None:
      raw = self.var.lstrip("?'")
      if not raw:
        raise ValueError(f'Invalid polymorphic clock variable {self.var!r}.')
      norm = f'?{raw}'
      if self.var != norm:
        object.__setattr__(self, 'var', norm)

  @classmethod
  def polymorphic(cls, var: int | str = 0) -> 'Clock':
    """Creates a polymorphic clock variable (e.g. `?a`, `?b`)."""
    if isinstance(var, int):
      if var < 0:
        raise ValueError(f'Clock variable index must be >= 0, got {var}.')
      letter = chr(ord('a') + (var % 26))
      cycle = var // 26
      name = f'?{letter}' if cycle == 0 else f'?{letter}{cycle}'
    else:
      name = var
    return cls(steps=(), var=name)

  @property
  def is_base(self) -> bool:
    """True when this clock is the root base clock `base`."""
    return self.var is None and not self.steps

  @property
  def is_polymorphic(self) -> bool:
    """True when rooted at a polymorphic clock variable such as `?a`."""
    return self.var is not None

  def on(self, step: ClockStep) -> 'Clock':
    """Returns a subclock refined by appending `step`."""
    return Clock(steps=self.steps + (step,), var=self.var)

  def is_prefix_of(self, target: 'Clock') -> bool:
    """Returns True when this clock is an ancestor or equal clock of target."""
    return (
        self.var == target.var
        and len(self.steps) <= len(target.steps)
        and target.steps[: len(self.steps)] == self.steps
    )

  def __len__(self) -> int:
    return len(self.steps)

  def __iter__(self) -> Iterator[ClockStep]:
    return iter(self.steps)

  def __bool__(self) -> bool:
    # Keep BASE_CLOCK truthy even though len(BASE_CLOCK) == 0.
    return True

  def _to_clock_expr(self) -> ClockExpr:
    """Converts this concrete/polymorphic `Clock` into a `ClockExpr`."""
    parts: list[ClockExpr] = []
    if self.var is not None:
      parts.append(ClockVar(self.var))
    for step in self.steps:
      parts.append(
          StreamStepExpr(
              step.selector,
              step.values,
              negated=step.negated,
              is_boolean=step.is_boolean,
          )
      )
    return chain_clocks(*parts) if parts else BASE_CLOCK_EXPR

  def __rshift__(self, other: object) -> ClockExpr:
    if isinstance(other, (ClockExpr, PeriodicWord, Clock, ClockStep)):
      return chain_clocks(self._to_clock_expr(), as_clock_expr(other))
    return NotImplemented

  def __rrshift__(self, other: object) -> ClockExpr:
    if isinstance(other, (ClockExpr, PeriodicWord, Clock, ClockStep)):
      return chain_clocks(as_clock_expr(other), self._to_clock_expr())
    return NotImplemented

  def __str__(self) -> str:
    parts: list[str] = []
    if self.var is not None:
      parts.append(self.var)
    for step in self.steps:
      step_str = str(step)
      if step_str == 'f*':
        return 'f*'
      if step_str == 'base':
        continue
      parts.append(step_str)
    if not parts:
      return 'base'
    return ' >> '.join(parts)


BASE_CLOCK = Clock()


def _next_poly_var_name(index: int) -> str:
  """Formats zero-based polymorphic clock variable index as `?a`, `?b`, ..."""
  letter = chr(ord('a') + (index % 26))
  cycle = index // 26
  return f'?{letter}' if cycle == 0 else f'?{letter}{cycle}'


def _collect_bool_word_tokens(
    word: StaticWord,
    *,
    negated: bool,
    out: list[tuple[str, int]],
) -> None:
  """Appends run-length-compressed `(token, count)` entries for a bool word."""

  def emit(tok: str, count: int) -> None:
    if count <= 0:
      return
    if out and out[-1][0] == tok:
      out[-1] = (tok, out[-1][1] + count)
    else:
      out.append((tok, count))

  if isinstance(word, LiteralWord):
    for item in word.items:
      emit('t' if (bool(item) != negated) else 'f', 1)
  elif isinstance(word, RepeatWord):
    inner_tokens: list[tuple[str, int]] = []
    _collect_bool_word_tokens(word.inner, negated=negated, out=inner_tokens)
    if len(inner_tokens) == 1:
      tok, cnt = inner_tokens[0]
      emit(tok, cnt * word.count_n)
    else:
      inner_str = _render_bool_tokens(inner_tokens)
      emit(f'({inner_str})', word.count_n)
  elif isinstance(word, ConcatWord):
    for part in word.parts:
      _collect_bool_word_tokens(part, negated=negated, out=out)


def _render_bool_tokens(tokens: Sequence[tuple[str, int]]) -> str:
  """Renders `(token, count)` entries in compact periodic word notation."""
  return format_periodic_tokens(tokens)


def _format_bool_static_sequence(
    seq: StaticSequence, *, negated: bool = False
) -> str:
  """Formats a boolean `StaticSequence` as `base`, `f*`, or `u(v)*` / `uv*`."""
  if seq.is_one_periodic:
    return 'base' if (bool(seq.const_value) != negated) else 'f*'
  u_ok, u_val = seq.period.uniform_value()
  if u_ok:
    per_str = 't' if (bool(u_val) != negated) else 'f'
  else:
    per_tokens: list[tuple[str, int]] = []
    _collect_bool_word_tokens(seq.period, negated=negated, out=per_tokens)
    per_str = _render_bool_tokens(per_tokens)
  if seq.prefix.length == 0:
    return format_periodic_word_str('', per_str)
  pfx_tokens: list[tuple[str, int]] = []
  _collect_bool_word_tokens(seq.prefix, negated=negated, out=pfx_tokens)
  pfx_str = _render_bool_tokens(pfx_tokens)
  return format_periodic_word_str(pfx_str, per_str)


def _has_explicit_selector_name(graph: Graph, stream: Stream) -> bool:
  """Returns True if `stream` carries an explicit user-assigned name."""
  resolved = graph.resolve_stream(stream)
  return any(
      graph.is_explicit_stream_name(resolved, nm)
      for nm in graph.stream_names(resolved)
  )


def _selector_expr_label(
    step: ClockStep, graph: Graph | None = None
) -> str:
  """Returns a deterministic selector label for extended clock formatting."""
  raw_label = step.selector_label
  fallback_id_label = f'S_{step.selector.id}'
  if raw_label and raw_label != fallback_id_label:
    return raw_label
  if graph is not None:
    resolved = graph.resolve_stream(step.selector)
    if (exp_nm := graph.explicit_stream_name(resolved)) is not None:
      return exp_nm
    prod = graph.producer(resolved)
    if prod is not None:
      return f'{prod.name or prod.op}#{prod.id}'
  return raw_label or fallback_id_label


def format_clock_step_expr(
    step: ClockStep, *, graph: Graph | None = None
) -> str:
  """Formats a `ClockStep` in dependent/n-synchronous clock syntax.

  Examples:
    * Positive boolean stream `c`: `'clock(c)'`
    * Negated boolean stream `c`: `'clock(~c)'`
    * Tagged selector `s == Mode.WS`: `'clock(s == Mode.WS)'`
    * Anonymous periodic boolean static stream: `'f5(f4t)3f*'`, `'(tf)*'`,
      `'f*'`, `'base'`

  Args:
    step: `ClockStep` refinement to format.
    graph: Optional finalized `Graph` used to recognize anonymous boolean
      `StaticSequence` selectors as periodic words and to resolve deterministic
      producer labels. Resettable `static_stream` selectors also format as
      periodic words, understood as "periodic up to the next reset" (clock
      checking still compares distinct selector stream IDs so differently-reset
      sequences never unify).

  Returns:
    Formatted clock step string.
  """
  if not step.is_boolean and not step.values:
    return 'base' if step.negated else 'f*'
  if step.is_boolean and not step.negated and len(step.values) == 1:
    ((_, truth),) = tuple(step.values)
    raw_lbl = step.selector_label
    if raw_lbl.startswith(('False (S_', 'True (S_')):
      return 'f*'
    if graph is not None:
      resolved = graph.resolve_stream(step.selector)
      static_src = graph.static_source(resolved)
      if (
          static_src is not None
          and static_src.static_sequence is not None
          and static_src.static_sequence.is_bool()
          and not _has_explicit_selector_name(graph, resolved)
      ):
        return _format_bool_static_sequence(
            static_src.static_sequence, negated=not truth
        )
    sel = _selector_expr_label(step, graph=graph)
    return f'clock({sel})' if truth else f'clock(~{sel})'
  sel = _selector_expr_label(step, graph=graph)
  formatted = [
      format_tag(val) for _, val in sorted(step.values, key=tag_sort_key)
  ]
  if len(formatted) == 1:
    op = '!=' if step.negated else '=='
    return f'clock({sel} {op} {formatted[0]})'
  vals = ', '.join(formatted)
  op = 'not in' if step.negated else 'in'
  return f'clock({sel} {op} {{{vals}}})'


def format_clock_expr(
    clk: Clock,
    *,
    graph: Graph | None = None,
    var_map: dict[str, str] | None = None,
) -> str:
  """Formats `clk` in dependent & polymorphic n-synchronous clock syntax.

  Follows the associative right-chaining spine notation:
    * Base clock `BASE_CLOCK` -> `'base'`
    * Empty / never-active clock -> `'f*'`
    * Polymorphic clock variable `?a` -> `'?a'` (locally renumbered via
      `var_map` when provided)
    * Chained refinements -> `'clock(c1)'`, `'clock(~c1)'`,
      `'clock(s == Mode.WS) >> clock(c1)'`, `'f5(f4t)3f*'`,
      `'?a >> clock(c1)'`

  Args:
    clk: `Clock` to format.
    graph: Optional finalized `Graph` for periodic boolean word formatting and
      deterministic unnamed selector labels.
    var_map: Optional mutable dict mapping source polymorphic variable names
      (e.g. `'?g'`) to normalized local names (`'?a'`, `'?b'`, ...).

  Returns:
    Clock expression string.
  """
  parts: list[str] = []
  if clk.var is not None:
    if var_map is not None:
      mapped = var_map.get(clk.var)
      if mapped is None:
        mapped = _next_poly_var_name(len(var_map))
        var_map[clk.var] = mapped
      parts.append(mapped)
    else:
      parts.append(clk.var)
  for step in clk.steps:
    step_str = format_clock_step_expr(step, graph=graph)
    if step_str == 'f*':
      return 'f*'
    if step_str == 'base':
      continue
    parts.append(step_str)
  if not parts:
    return 'base'
  return ' >> '.join(parts)


@dataclasses.dataclass(frozen=True)
class PortClock:
  """Clocked boundary port of a `@psyre_node` signature.

  Attributes:
    name: Port parameter, field, or stream label.
    stream: Resolved `Stream` bound to this port.
    clock: Inferred `Clock` of `stream`, or `None` when pruned/absent from the
      finalized `Graph`.
    clock_expr: Clock expression string (e.g. `'base'`, `'clock(c1)'`, `'?a'`,
      or `'<pruned>'`).
    is_live: `True` when `stream` is live in the analyzed `Graph`.
    static_repr: Compact static sequence/constant representation when `stream`
      is static, else `''`.
  """

  name: str
  stream: Stream
  clock: Clock | None
  clock_expr: str
  is_live: bool = True
  static_repr: str = ''


@dataclasses.dataclass(frozen=True)
class SubgraphStreamInfo:
  """Stream entry in a `@psyre_node` or `Graph` subgraph dump.

  Attributes:
    label: Deterministic display label for the stream relative to the scope.
    stream: Resolved `Stream` instance.
    role: Role within the subgraph (`'input'`, `'reset'`, `'captured'`,
      `'internal'`, or `'output'`).
    clock: Inferred `Clock` of `stream`, or `None` if unavailable.
    clock_expr: Extended clock expression string.
    producer_id: `Node.id` of the producing node, or `None` for external/static
      streams.
    static_repr: Compact static value/periodic-word summary for static streams.
  """

  label: str
  stream: Stream
  role: str
  clock: Clock | None
  clock_expr: str
  producer_id: int | None = None
  static_repr: str = ''


@dataclasses.dataclass(frozen=True)
class SubgraphNodeInfo:
  """Primitive `Node` entry in a `@psyre_node` or `Graph` subgraph dump.

  Attributes:
    node: Stage-1 `Node` instance.
    label: Node name stripped of the enclosing scope prefix.
    op: Primitive or operator name.
    clock: Execution `Clock` of `node`.
    clock_expr: Extended execution clock expression of `node`.
    input_labels: Deterministic labels for `node.inputs`.
    input_clocks: Extended clock expressions for `node.inputs` (per-port
      expected clocks).
    output_label: Deterministic label for `node.output`.
    output_clock_expr: Extended clock expression of `node.output`.
    reset_labels: Deterministic labels for `node.resets`.
    reset_clocks: Extended clock expressions for `node.resets`.
    is_stateful: `True` for stateful nodes.
    detail: Optional concise op parameter annotation (e.g. `'size=4'`,
      `'n=2'`).
  """

  node: Node
  label: str
  op: str
  clock: Clock
  clock_expr: str
  input_labels: tuple[str, ...]
  input_clocks: tuple[str, ...]
  output_label: str
  output_clock_expr: str
  reset_labels: tuple[str, ...] = ()
  reset_clocks: tuple[str, ...] = ()
  is_stateful: bool = False
  detail: str = ''


@dataclasses.dataclass(frozen=True)
class NodeSignature:
  """Clocked I/O signature of a `@psyre_node` invocation in a `Graph`.

  Attributes:
    scope: Underlying Stage-1 `NodeScope`.
    inputs: Ordered formal stream input `PortClock`s.
    outputs: Ordered formal stream output `PortClock`s.
    resets: External enclosing reset `PortClock`s active on this scope.
    captured: External streams read inside the scope not passed as formal args.
    base_clock: Longest common execution `Clock` across member nodes, or `None`
      for node-less scopes.
    base_clock_expr: Clock expression for `base_clock` (default `'base'`).
    node_count: Total live primitive nodes inside `scope` (recursively).
    direct_node_count: Live primitive nodes owned directly by `scope`.
    child_scopes: Paths of direct child `@psyre_node` scopes nested in `scope`.
  """

  scope: NodeScope
  inputs: tuple[PortClock, ...]
  outputs: tuple[PortClock, ...]
  resets: tuple[PortClock, ...] = ()
  captured: tuple[PortClock, ...] = ()
  base_clock: Clock | None = None
  base_clock_expr: str = 'base'
  node_count: int = 0
  direct_node_count: int = 0
  child_scopes: tuple[str, ...] = ()

  def format_compact(self, *, include_header: bool = True) -> str:
    """Formats this signature on a single line in extended clock syntax."""
    in_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.inputs)
    out_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.outputs)
    clauses: list[str] = []
    if self.resets:
      rst_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.resets)
      clauses.append(f'[reset: {rst_str}]')
    if self.captured:
      cap_str = ', '.join(f'{p.name}: {p.clock_expr}' for p in self.captured)
      clauses.append(f'[captured: {cap_str}]')
    extra = f" {' '.join(clauses)}" if clauses else ''
    body = f'({in_str}){extra} -> ({out_str})'
    if not include_header:
      return body
    fn_tag = (
        f' [{self.scope.func_name}]'
        if self.scope.func_name != self.scope.name
        else ''
    )
    return f'@psyre_node {self.scope.path}{fn_tag}{body}'


@dataclasses.dataclass(frozen=True)
class SubgraphInfo:
  """Complete clocked signature, streams, and nodes for a `@psyre_node` scope.

  Attributes:
    signature: Clocked `NodeSignature` for the scope.
    streams: Ordered `SubgraphStreamInfo` entries for boundary and internal
      streams.
    nodes: Ordered `SubgraphNodeInfo` entries for primitive nodes in the scope.
  """

  signature: NodeSignature
  streams: tuple[SubgraphStreamInfo, ...]
  nodes: tuple[SubgraphNodeInfo, ...]


class ClockError(RuntimeError):  # pylint: disable=g-bad-exception-name
  """Raised when a Psyre Graph violates static synchronous clock rules."""

  node: Node | None

  def __init__(self, message: str, *, node: Node | None = None):
    """Initializes ClockError with a diagnostic message and optional Node."""
    self.node = node
    prefix = f'Clock error at {node}: ' if node is not None else 'Clock error: '
    super().__init__(f'{prefix}{message}')


class ClockAnalysis:
  """Inferred node, stream, port, and reset clocks for a finalized `Graph`.

  Unpinned static `Stream`s appear as distinct polymorphic clock variables
  (`?a`, `?b`, ...) in `stream_clock(stream)`. Concrete instantiation clocks
  for each consumer port and reset scope are available via `input_clock` and
  `reset_clock`.
  """

  def __init__(
      self,
      graph: Graph,
      node_clocks: Mapping[int, Clock],
      stream_clocks: Mapping[int, Clock],
      *,
      port_clocks: Mapping[tuple[int, int], Clock] | None = None,
      reset_clocks: Mapping[tuple[int, int], Clock] | None = None,
      arm_prefix_clocks: Mapping[int, tuple[Clock, ...]] | None = None,
      arm_clocks: Mapping[int, Clock] | None = None,
  ):
    """Initializes ClockAnalysis from inferred clock tables."""
    self._graph = graph
    self._node_clocks = dict(node_clocks)
    self._stream_clocks = dict(stream_clocks)
    self._port_clocks = {} if port_clocks is None else dict(port_clocks)
    self._reset_clocks = {} if reset_clocks is None else dict(reset_clocks)
    self._arm_prefix_clocks = (
        {} if arm_prefix_clocks is None else dict(arm_prefix_clocks)
    )
    self._arm_clocks = {} if arm_clocks is None else dict(arm_clocks)

  @property
  def graph(self) -> Graph:
    """Finalized Graph analyzed by this ClockAnalysis."""
    return self._graph

  def covers(self, graph: Graph) -> bool:
    """Returns True if this analysis belongs to `graph` and covers all IR."""
    return (
        self._graph is graph
        and all(n.id in self._node_clocks for n in graph.nodes)
        and all(
            graph.resolve_stream(s).id in self._stream_clocks
            for s in graph.streams
        )
    )

  def stream_clock(self, stream: Stream) -> Clock:
    """Returns the inferred `Clock` of `stream`.

    Unpinned static streams return polymorphic clocks (`?a`, `?b`, ...).
    Dynamic streams and base-clock-pinned synthetic anchors return concrete
    clocks rooted at `BASE_CLOCK` (`base`).

    Args:
      stream: `Stream` belonging to `self.graph` (aliases are resolved).

    Returns:
      The inferred `Clock` for `stream`.

    Raises:
      ValueError: If `stream` does not belong to `self.graph`.
    """
    self._graph.require_finalized()
    resolved = self._graph.resolve_stream(stream)
    if resolved.id not in self._stream_clocks:
      raise ValueError(f'Stream {resolved!r} does not belong to this Graph.')
    return self._stream_clocks[resolved.id]

  def node_clock(self, node: Node) -> Clock:
    """Returns `node`'s execution `Clock`."""
    self._graph.validate_node(node)
    return self._node_clocks[node.id]

  def input_clock(self, node: Node, port_index: int) -> Clock:
    """Returns the expected execution `Clock` at `node.inputs[port_index]`.

    For same-clock inputs this equals `node_clock(node)`. For `merge` arms,
    `buffer`'s data input (`0`) and strictly subclocked predicate ports
    (`1`/`2`), and `current`'s subclocked data input (`1`), this returns the
    concrete clock on which that port is consumed (and on which a polymorphic
    static input is instantiated).

    Args:
      node: `Node` belonging to `self.graph`.
      port_index: Zero-based index into `node.inputs`.

    Returns:
      The concrete `Clock` expected at input `port_index`.

    Raises:
      IndexError: If `port_index` is outside `[0, len(node.inputs))`.
    """
    self._graph.validate_node(node)
    if port_index < 0 or port_index >= len(node.inputs):
      raise IndexError(
          f'Input port index {port_index} out of range for {node} '
          f'({len(node.inputs)} inputs).'
      )
    return self._port_clocks.get(
        (node.id, port_index), self._node_clocks[node.id]
    )

  def reset_clock(self, node: Node, reset_index: int) -> Clock:
    """Returns the scope `Clock` of `node.resets[reset_index]`.

    For a polymorphic static reset stream, this is the clock implied by the
    enclosing `match`/`automaton` arm scopes visible when that `reset(...)`
    context was opened (`scope.reset_depth <= reset_index`). For a dynamic or
    pinned reset stream, this equals its `stream_clock`.

    Args:
      node: `Node` belonging to `self.graph`.
      reset_index: Zero-based index into `node.resets`.

    Returns:
      The concrete `Clock` of the reset scope at `reset_index`.

    Raises:
      IndexError: If `reset_index` is outside `[0, len(node.resets))`.
    """
    self._graph.validate_node(node)
    if reset_index < 0 or reset_index >= len(node.resets):
      raise IndexError(
          f'Reset index {reset_index} out of range for {node} '
          f'({len(node.resets)} resets).'
      )
    if (node.id, reset_index) in self._reset_clocks:
      return self._reset_clocks[(node.id, reset_index)]
    return self.stream_clock(node.resets[reset_index])

  def arm_prefix_clocks(self, node: Node) -> tuple[Clock, ...]:
    """Returns the selector evaluation clock for each `ArmScope` on `node`."""
    self._graph.validate_node(node)
    return self._arm_prefix_clocks.get(node.id, ())

  def arms_clock(self, node: Node) -> Clock | None:
    """Returns the combined subclock implied by `node.arms`, or `None`."""
    self._graph.validate_node(node)
    return self._arm_clocks.get(node.id)

  def node_activity_clocks(self, node: Node) -> tuple[Clock, ...]:
    """Returns prefix Clocks from base/root up to node's execution Clock."""
    self._graph.validate_node(node)
    node_clk = self._node_clocks[node.id]
    return tuple(
        Clock(steps=node_clk.steps[:i], var=node_clk.var)
        for i in range(len(node_clk.steps) + 1)
    )

  def stream_clocks(
      self, streams: Mapping[str, Stream] | None = None
  ) -> dict[str, Clock]:
    """Maps names in `streams` (default `graph.output`) to `stream_clock`."""
    self._graph.require_finalized()
    target = self._graph.output if streams is None else streams
    if not isinstance(target, Mapping):
      raise TypeError(
          'stream_clocks() requires a Mapping of streams, got '
          f'{type(target).__name__}.'
      )
    result: dict[str, Clock] = {}
    for name, stream_obj in target.items():
      if not isinstance(stream_obj, Stream):
        raise TypeError(
            f'stream_clocks() entry {name!r} must be a Stream, got '
            f'{type(stream_obj).__name__}.'
        )
      result[str(name)] = self.stream_clock(stream_obj)
    return result

  def format_clocks(
      self,
      streams: Mapping[str, Stream] | None = None,
      *,
      indent: str = '  ',
  ) -> str:
    """Formats aligned `name : clock` lines for `streams`."""
    resolved = self.stream_clocks(streams)
    if not resolved:
      return ''
    width = max(len(name) for name in resolved)
    return '\n'.join(
        f'{indent}{name:<{width}} : {self.format_clock(clk)}'
        for name, clk in resolved.items()
    )

  def format_clock(self, clk: Clock) -> str:
    """Formats `clk` in extended dependent/n-synchronous clock syntax."""
    return format_clock_expr(clk, graph=self._graph)

  def _static_repr(self, stream: Stream) -> str:
    """Returns compact static sequence/word representation, or `''`."""
    src = self._graph.static_source(stream)
    if src is None or src.static_sequence is None:
      return ''
    seq = src.static_sequence
    if seq.is_bool() and not seq.is_one_periodic:
      return _format_bool_static_sequence(seq)
    return seq.format_compact()

  def _deterministic_stream_label(
      self,
      stream: Stream,
      *,
      scope_prefix: str = '',
      explicit_names: Mapping[int, str] | None = None,
      input_indices: Mapping[int, int] | None = None,
  ) -> str:
    """Returns a deterministic, human-readable stream label within `graph`."""
    s = self._graph.resolve_stream(stream)
    nm = (
        self._graph.explicit_stream_name(s)
        if explicit_names is None
        else explicit_names.get(s.id)
    )
    if nm is not None:
      if scope_prefix and nm.startswith(f'{scope_prefix}/'):
        return nm[len(scope_prefix) + 1 :]
      return nm
    prod = self._graph.producer(s)
    if prod is not None:
      local = prod.name or prod.op
      if scope_prefix and local.startswith(f'{scope_prefix}/'):
        local = local[len(scope_prefix) + 1 :]
      return f'{local}#{prod.id}'
    if s.static:
      return self._static_repr(s) or f'S_{s.id}'
    idx_map = (
        {inp.id: i for i, inp in enumerate(self._graph.input_streams())}
        if input_indices is None
        else input_indices
    )
    if s.id in idx_map:
      return f'in#{idx_map[s.id]}'
    return f'S_{s.id}'

  def _node_detail(self, node: Node) -> str:
    """Returns concise op-specific metadata for subgraph node listings."""
    parts: list[str] = []
    if node.is_primitive('buffer') and 'size' in node.kwargs:
      parts.append(f"size={node.kwargs['size']}")
    if node.is_primitive('fby', 'pre', 'post', 'morph'):
      n_val = node.kwargs.get('n', 1)
      if isinstance(n_val, int) and not isinstance(n_val, bool) and n_val > 1:
        parts.append(f'n={n_val}')
    if node.is_primitive('when'):
      sel = node.kwargs.get('selector')
      if isinstance(sel, WhenSelector) and not sel.is_boolean:
        tags = [
            format_tag(v) for _, v in sorted(sel.values, key=tag_sort_key)
        ]
        if not tags:
          parts.append('match=*' if sel.negated else 'match=∅')
        elif len(tags) == 1:
          parts.append(f"match={'!=' if sel.negated else '=='}{tags[0]}")
        else:
          op = 'not in' if sel.negated else 'in'
          parts.append(f"match {op} {{{', '.join(tags)}}}")
    if node.is_static_stream():
      src = node.kwargs.get('source')
      if isinstance(src, Stream):
        if s_repr := self._static_repr(src):
          parts.append(f'values={s_repr}')
    return ', '.join(parts)

  def _common_clock(self, nodes: Sequence[Node]) -> Clock | None:
    """Returns longest common concrete prefix `Clock` across `nodes`."""
    if not nodes:
      return None
    clocked = [n for n in nodes if n.inputs or n.resets] or list(nodes)
    first = self._node_clocks[clocked[0].id]
    steps = first.steps
    var = first.var
    for member in clocked[1:]:
      m_clk = self._node_clocks[member.id]
      if m_clk.var != var:
        return BASE_CLOCK
      lim = min(len(steps), len(m_clk.steps))
      lcp = next((i for i in range(lim) if steps[i] != m_clk.steps[i]), lim)
      steps = steps[:lcp]
    return Clock(steps=steps, var=var)

  def format_node_op_signature(
      self,
      node: Node,
      *,
      include_op: bool = True,
      include_const_false_resets: bool = False,
  ) -> str:
    """Formats a primitive `Node`'s port-to-output extended clock signature."""
    self._graph.validate_node(node)
    in_clks = [
        format_clock_expr(self.input_clock(node, idx), graph=self._graph)
        for idx in range(len(node.inputs))
    ]
    out_clk = format_clock_expr(
        self.stream_clock(node.output), graph=self._graph
    )
    rst_clks: list[str] = []
    if node.is_stateful and node.resets:
      for r_idx, r_s in enumerate(node.resets):
        if (
            not include_const_false_resets
            and self._graph.is_const_false_reset(r_s)
        ):
          continue
        rst_clks.append(
            format_clock_expr(self.reset_clock(node, r_idx), graph=self._graph)
        )
    rst_part = f" [reset: {', '.join(rst_clks)}]" if rst_clks else ''
    prefix = node.op if include_op else ''
    return f"{prefix}({', '.join(in_clks)}){rst_part} -> {out_clk}"

  def _make_port_clock(
      self,
      name: str,
      raw_stream: Stream,
      var_map: dict[str, str],
  ) -> PortClock:
    """Builds a `PortClock` entry for `raw_stream`, handling pruned ports."""
    resolved = self._graph.resolve_stream(raw_stream)
    is_live = self._graph.has_stream(resolved) and (
        resolved.id in self._stream_clocks
    )
    if is_live:
      clk = self._stream_clocks[resolved.id]
      clk_expr = format_clock_expr(clk, graph=self._graph, var_map=var_map)
    else:
      clk = None
      clk_expr = '<pruned>'
    return PortClock(
        name=name,
        stream=resolved,
        clock=clk,
        clock_expr=clk_expr,
        is_live=is_live,
        static_repr=self._static_repr(resolved) if resolved.static else '',
    )

  def _build_scope_index(
      self,
  ) -> tuple[
      dict[int, tuple[Node, ...]],
      dict[int, tuple[Node, ...]],
      dict[int, tuple[str, ...]],
      dict[int, int],
  ]:
    """Indexes per-scope nodes, child paths, and input positions in O(N + S)."""
    rec_lists: dict[int, list[Node]] = {}
    dir_lists: dict[int, list[Node]] = {}
    for node in self._graph.nodes:
      if not node.node_scopes:
        continue
      for sid, _ in node.node_scopes:
        rec_lists.setdefault(sid, []).append(node)
      dir_lists.setdefault(node.node_scopes[-1][0], []).append(node)
    child_lists: dict[int, list[str]] = {}
    for sc in self._graph.node_scopes:
      if sc.parent_id is not None:
        child_lists.setdefault(sc.parent_id, []).append(sc.path)
    input_idx = {s.id: i for i, s in enumerate(self._graph.input_streams())}
    return (
        {sid: tuple(ns) for sid, ns in rec_lists.items()},
        {sid: tuple(ns) for sid, ns in dir_lists.items()},
        {pid: tuple(ps) for pid, ps in child_lists.items()},
        input_idx,
    )

  def _node_signature_with_index(
      self,
      target: NodeScope,
      *,
      var_map: dict[str, str] | None = None,
      all_nodes: tuple[Node, ...] | None = None,
      direct_nodes: tuple[Node, ...] | None = None,
      children: tuple[str, ...] | None = None,
      input_idx: Mapping[int, int] | None = None,
  ) -> NodeSignature:
    """Computes `NodeSignature` reusing pre-indexed scope membership."""
    local_vars: dict[str, str] = {} if var_map is None else var_map
    if all_nodes is None:
      all_nodes = self._graph.scope_nodes(target, recursive=True)
    if direct_nodes is None:
      direct_nodes = tuple(
          n
          for n in all_nodes
          if n.node_scopes and n.node_scopes[-1][0] == target.id
      )
    member_ids = {n.id for n in all_nodes}
    # pylint: disable=protected-access
    raw_resets = self._graph._scope_resets_from_members(
        target, all_nodes, member_ids, include_const_false=False
    )
    raw_captured = self._graph._scope_captured_inputs_from_members(
        target, all_nodes, member_ids
    )
    # pylint: enable=protected-access
    if input_idx is None and (raw_resets or raw_captured):
      input_idx = {s.id: i for i, s in enumerate(self._graph.input_streams())}

    inputs = tuple(
        self._make_port_clock(p_name, s, local_vars)
        for p_name, s in target.inputs
    )
    resets = tuple(
        self._make_port_clock(
            self._deterministic_stream_label(r, input_indices=input_idx),
            r,
            local_vars,
        )
        for r in raw_resets
    )
    captured = tuple(
        self._make_port_clock(
            self._deterministic_stream_label(c, input_indices=input_idx),
            c,
            local_vars,
        )
        for c in raw_captured
    )
    outputs = tuple(
        self._make_port_clock(p_name, s, local_vars)
        for p_name, s in target.outputs
    )
    base_clk = self._common_clock(all_nodes)
    base_expr = (
        format_clock_expr(base_clk, graph=self._graph, var_map=local_vars)
        if base_clk is not None
        else 'base'
    )
    if children is None:
      children = tuple(
          s.path for s in self._graph.node_scopes if s.parent_id == target.id
      )
    return NodeSignature(
        scope=target,
        inputs=inputs,
        outputs=outputs,
        resets=resets,
        captured=captured,
        base_clock=base_clk,
        base_clock_expr=base_expr,
        node_count=len(all_nodes),
        direct_node_count=len(direct_nodes),
        child_scopes=children,
    )

  def node_signature(
      self,
      scope: NodeScope | str,
      *,
      var_map: dict[str, str] | None = None,
  ) -> NodeSignature:
    """Computes the clocked I/O `NodeSignature` of a `@psyre_node` scope.

    Args:
      scope: `NodeScope` instance or unique `@psyre_node` scope path/name.
      var_map: Optional shared polymorphic clock-variable renumbering map.

    Returns:
      A frozen `NodeSignature` describing formal inputs, resets, captured
      inputs, outputs, base clock, and nested scope summary.
    """
    target = self._graph.resolve_node_scope(scope)
    return self._node_signature_with_index(target, var_map=var_map)

  def node_signatures(
      self,
      scopes: Iterable[NodeScope | str] | None = None,
  ) -> tuple[NodeSignature, ...]:
    """Returns clocked `NodeSignature`s for all (or selected) `@psyre_node`s."""
    self._graph.require_finalized()
    targets = (
        self._graph.node_scopes
        if scopes is None
        else tuple(self._graph.resolve_node_scope(sc) for sc in scopes)
    )
    if not targets:
      return ()
    if len(targets) == 1:
      return (self._node_signature_with_index(targets[0]),)
    rec_by_sid, dir_by_sid, children_by_pid, input_idx = (
        self._build_scope_index()
    )
    return tuple(
        self._node_signature_with_index(
            sc,
            all_nodes=rec_by_sid.get(sc.id, ()),
            direct_nodes=dir_by_sid.get(sc.id, ()),
            children=children_by_pid.get(sc.id, ()),
            input_idx=input_idx,
        )
        for sc in targets
    )

  def _build_subgraph_entries(
      self,
      *,
      nodes: Sequence[Node],
      streams: Sequence[Stream],
      scope_prefix: str,
      input_ids: Mapping[int, str],
      reset_ids: frozenset[int],
      captured_ids: frozenset[int],
      output_ids: Mapping[int, str],
      var_map: dict[str, str],
  ) -> tuple[tuple[SubgraphStreamInfo, ...], tuple[SubgraphNodeInfo, ...]]:
    """Builds `SubgraphStreamInfo` and `SubgraphNodeInfo` tuples."""
    explicit = self._graph.explicit_stream_names()
    in_idx = {s.id: i for i, s in enumerate(self._graph.input_streams())}

    def label_for(stream: Stream) -> str:
      s = self._graph.resolve_stream(stream)
      if s.id in input_ids:
        return input_ids[s.id]
      if s.id in output_ids:
        return output_ids[s.id]
      return self._deterministic_stream_label(
          s,
          scope_prefix=scope_prefix,
          explicit_names=explicit,
          input_indices=in_idx,
      )

    stream_infos: list[SubgraphStreamInfo] = []
    for raw_s in streams:
      s = self._graph.resolve_stream(raw_s)
      if s.id in output_ids:
        role = 'output'
      elif s.id in input_ids:
        role = 'input'
      elif s.id in reset_ids:
        role = 'reset'
      elif s.id in captured_ids:
        role = 'captured'
      else:
        role = 'internal'
      clk = self._stream_clocks.get(s.id)
      clk_expr = (
          format_clock_expr(clk, graph=self._graph, var_map=var_map)
          if clk is not None
          else '<pruned>'
      )
      prod = self._graph.producer(s)
      stream_infos.append(
          SubgraphStreamInfo(
              label=label_for(s),
              stream=s,
              role=role,
              clock=clk,
              clock_expr=clk_expr,
              producer_id=prod.id if prod is not None else None,
              static_repr=self._static_repr(s) if s.static else '',
          )
      )

    node_infos: list[SubgraphNodeInfo] = []
    for node in nodes:
      n_clk = self._node_clocks[node.id]
      n_clk_expr = format_clock_expr(
          n_clk, graph=self._graph, var_map=var_map
      )
      n_lbl = node.name or node.op
      if scope_prefix and n_lbl.startswith(f'{scope_prefix}/'):
        n_lbl = n_lbl[len(scope_prefix) + 1 :]
      in_lbls = tuple(label_for(s) for s in node.inputs)
      in_clks = tuple(
          format_clock_expr(
              self.input_clock(node, idx), graph=self._graph, var_map=var_map
          )
          for idx in range(len(node.inputs))
      )
      out_lbl = label_for(node.output)
      out_clk_expr = format_clock_expr(
          self.stream_clock(node.output), graph=self._graph, var_map=var_map
      )
      rst_lbls = tuple(label_for(r) for r in node.resets)
      rst_clks = tuple(
          format_clock_expr(
              self.reset_clock(node, r_idx), graph=self._graph, var_map=var_map
          )
          for r_idx in range(len(node.resets))
      )
      node_infos.append(
          SubgraphNodeInfo(
              node=node,
              label=n_lbl,
              op=node.op,
              clock=n_clk,
              clock_expr=n_clk_expr,
              input_labels=in_lbls,
              input_clocks=in_clks,
              output_label=out_lbl,
              output_clock_expr=out_clk_expr,
              reset_labels=rst_lbls,
              reset_clocks=rst_clks,
              is_stateful=node.is_stateful,
              detail=self._node_detail(node),
          )
      )
    return tuple(stream_infos), tuple(node_infos)

  def scope_subgraph(
      self,
      scope: NodeScope | str,
      *,
      recursive: bool = True,
  ) -> SubgraphInfo:
    """Returns full clocked signature, streams, and nodes for `scope`."""
    target = self._graph.resolve_node_scope(scope)
    var_map: dict[str, str] = {}
    sig = self.node_signature(target, var_map=var_map)
    nodes = self._graph.scope_nodes(target, recursive=recursive)
    streams = self._graph.scope_streams(target, recursive=recursive)
    input_ids = {p.stream.id: p.name for p in sig.inputs if p.is_live}
    reset_ids = frozenset(p.stream.id for p in sig.resets if p.is_live)
    captured_ids = frozenset(p.stream.id for p in sig.captured if p.is_live)
    output_ids = {p.stream.id: p.name for p in sig.outputs if p.is_live}
    stream_infos, node_infos = self._build_subgraph_entries(
        nodes=nodes,
        streams=streams,
        scope_prefix=target.path,
        input_ids=input_ids,
        reset_ids=reset_ids,
        captured_ids=captured_ids,
        output_ids=output_ids,
        var_map=var_map,
    )
    return SubgraphInfo(
        signature=sig,
        streams=stream_infos,
        nodes=node_infos,
    )

  def _format_subgraph_body(
      self,
      stream_infos: Sequence[SubgraphStreamInfo],
      node_infos: Sequence[SubgraphNodeInfo],
      *,
      child_scopes: Sequence[str] = (),
      indent: str = '',
  ) -> list[str]:
    """Formats aligned `children:`, `streams:`, and `nodes:` sections."""
    lines: list[str] = []
    if child_scopes:
      lines.append(
          f"{indent}  children ({len(child_scopes)}): "
          f"{', '.join(child_scopes)}"
      )
    lines.append(f'{indent}  streams ({len(stream_infos)}):')
    if stream_infos:
      role_w = max(len(s.role) + 2 for s in stream_infos)
      lbl_w = max(len(s.label) for s in stream_infos)
      for s_info in stream_infos:
        role_tag = f'[{s_info.role}]'
        suffix_parts: list[str] = []
        if s_info.static_repr and s_info.static_repr != s_info.label:
          suffix_parts.append(f'={s_info.static_repr}')
        if s_info.producer_id is not None:
          suffix_parts.append(f'producer=#{s_info.producer_id}')
        suffix = f"  ({', '.join(suffix_parts)})" if suffix_parts else ''
        lines.append(
            f'{indent}    {role_tag:<{role_w}} {s_info.label:<{lbl_w}} : '
            f'{s_info.clock_expr}{suffix}'
        )
    lines.append(f'{indent}  nodes ({len(node_infos)}):')
    if node_infos:
      id_w = max(len(f'#{n.node.id}') for n in node_infos)
      for n_info in node_infos:
        id_tag = f'#{n_info.node.id}'
        kind = '[stateful]' if n_info.is_stateful else '[comb]    '
        args: list[str] = []
        for in_lbl, in_clk in zip(n_info.input_labels, n_info.input_clocks):
          if in_clk != n_info.clock_expr:
            args.append(f'{in_lbl} : {in_clk}')
          else:
            args.append(in_lbl)
        if n_info.detail:
          args.append(n_info.detail)
        rst_str = ''
        if n_info.reset_labels:
          rst_items = [
              f'{r_lbl} : {r_clk}'
              for r_lbl, r_clk in zip(
                  n_info.reset_labels, n_info.reset_clocks
              )
          ]
          rst_str = f" resets=[{', '.join(rst_items)}]"
        out_str = f'{n_info.output_label} : {n_info.output_clock_expr}'
        lines.append(
            f'{indent}    {id_tag:<{id_w}} {kind} {n_info.label} = '
            f"{n_info.op}({', '.join(args)}){rst_str} -> {out_str}  "
            f'at {n_info.clock_expr}'
        )
    return lines

  def format_node_signature(
      self,
      scope: NodeScope | str,
      *,
      include_subgraph: bool = False,
      recursive: bool = True,
      compact: bool = False,
      indent: str = '',
  ) -> str:
    """Formats the clocked signature (and optional subgraph) of a `@psyre_node`.

    Args:
      scope: `NodeScope` instance or unique `@psyre_node` scope path/name.
      include_subgraph: When `True`, appends aligned `streams:` and `nodes:`
        sections describing the subgraph inside `scope`.
      recursive: When `include_subgraph=True`, whether to include streams and
        nodes from nested child `@psyre_node` calls (`True` by default).
      compact: When `True`, forces a single-line signature header regardless of
        line length.
      indent: Leading indentation string prepended to every output line.

    Returns:
      Formatted signature (and optional subgraph) string.
    """
    if include_subgraph:
      sub = self.scope_subgraph(scope, recursive=recursive)
      sig = sub.signature
    else:
      sub = None
      sig = self.node_signature(scope)
    one_line = f'{indent}{sig.format_compact(include_header=True)}'
    if compact or len(one_line) <= 88:
      header_lines = [one_line]
    else:
      fn_tag = (
          f' [{sig.scope.func_name}]'
          if sig.scope.func_name != sig.scope.name
          else ''
      )
      header_lines = [f'{indent}@psyre_node {sig.scope.path}{fn_tag}(']
      for port in sig.inputs:
        header_lines.append(f'{indent}  {port.name}: {port.clock_expr},')
      clauses: list[str] = []
      if sig.resets:
        rst_s = ', '.join(f'{p.name}: {p.clock_expr}' for p in sig.resets)
        clauses.append(f'[reset: {rst_s}]')
      if sig.captured:
        cap_s = ', '.join(f'{p.name}: {p.clock_expr}' for p in sig.captured)
        clauses.append(f'[captured: {cap_s}]')
      extra = f" {' '.join(clauses)}" if clauses else ''
      if not sig.outputs:
        header_lines.append(f'{indent}){extra} -> ()')
      elif len(sig.outputs) == 1:
        only = sig.outputs[0]
        header_lines.append(
            f'{indent}){extra} -> ({only.name}: {only.clock_expr})'
        )
      else:
        header_lines.append(f'{indent}){extra} -> (')
        for port in sig.outputs:
          header_lines.append(f'{indent}  {port.name}: {port.clock_expr},')
        header_lines.append(f'{indent})')
    if sub is None:
      return '\n'.join(header_lines)
    body_lines = self._format_subgraph_body(
        sub.streams,
        sub.nodes,
        child_scopes=sig.child_scopes if not recursive else (),
        indent=indent,
    )
    return '\n'.join((*header_lines, *body_lines))

  def format_node_signatures(
      self,
      scopes: Iterable[NodeScope | str] | None = None,
      *,
      include_subgraphs: bool = False,
      recursive: bool = False,
      compact: bool = False,
      indent: str = '',
  ) -> str:
    """Formats signatures for all (or selected) `@psyre_node` scopes in Graph.

    Args:
      scopes: Optional iterable of `NodeScope`s or scope names/paths. Defaults
        to every `@psyre_node` scope in `self.graph.node_scopes`.
      include_subgraphs: When `True`, appends each scope's streams and nodes.
      recursive: When `include_subgraphs=True`, whether parent scopes repeat
        nodes owned by nested child `@psyre_node` scopes (`False` by default so
        each node appears once under its innermost `@psyre_node` scope).
      compact: When `True`, formats every signature header on a single line.
      indent: Leading indentation string prepended to every output line.

    Returns:
      Formatted multi-scope report (empty string when no scopes are present).
    """
    self._graph.require_finalized()
    targets = self._graph.node_scopes if scopes is None else tuple(scopes)
    if not targets:
      return ''
    blocks = [
        self.format_node_signature(
            sc,
            include_subgraph=include_subgraphs,
            recursive=recursive,
            compact=compact,
            indent=indent,
        )
        for sc in targets
    ]
    sep = '\n\n' if include_subgraphs else '\n'
    return sep.join(blocks)

  def format_subgraph(
      self,
      scope: NodeScope | str | None = None,
      *,
      recursive: bool = True,
      indent: str = '',
  ) -> str:
    """Formats a clocked subgraph dump for `scope`, or the full `Graph`."""
    if scope is not None:
      return self.format_node_signature(
          scope,
          include_subgraph=True,
          recursive=recursive,
          indent=indent,
      )
    self._graph.require_finalized()
    var_map: dict[str, str] = {}
    explicit = self._graph.explicit_stream_names()
    in_streams = self._graph.input_streams()
    in_idx = {s.id: i for i, s in enumerate(in_streams)}
    input_ids = {
        s.id: self._deterministic_stream_label(
            s, explicit_names=explicit, input_indices=in_idx
        )
        for s in in_streams
    }
    out_streams = tuple(iter_output_leaves(self._graph.output))
    output_ids = {
        self._graph.resolve_stream(s).id: self._deterministic_stream_label(
            s, explicit_names=explicit, input_indices=in_idx
        )
        for s in out_streams
    }
    live_streams = tuple(
        s
        for s in self._graph.streams
        if self._graph.resolve_stream(s) is s
    )
    stream_infos, node_infos = self._build_subgraph_entries(
        nodes=self._graph.nodes,
        streams=live_streams,
        scope_prefix='',
        input_ids=input_ids,
        reset_ids=frozenset(),
        captured_ids=frozenset(),
        output_ids=output_ids,
        var_map=var_map,
    )
    in_hdr = ', '.join(
        f'{input_ids[s.id]}: '
        f'{format_clock_expr(self.stream_clock(s), graph=self._graph, var_map=var_map)}'
        for s in in_streams
    )
    out_hdr = ', '.join(
        f'{output_ids[self._graph.resolve_stream(s).id]}: '
        f'{format_clock_expr(self.stream_clock(s), graph=self._graph, var_map=var_map)}'
        for s in out_streams
    )
    header = f'{indent}graph({in_hdr}) -> ({out_hdr})'
    top_scopes = tuple(
        s.path for s in self._graph.node_scopes if s.parent_id is None
    )
    body = self._format_subgraph_body(
        stream_infos,
        node_infos,
        child_scopes=top_scopes,
        indent=indent,
    )
    return '\n'.join((header, *body))


class _ClockVar:
  """Mutable union-find clock variable (`α`) for Colaço-Pouzet unification."""

  __slots__ = ('link',)

  def __init__(self):
    self.link: '_ClockTerm | None' = None


class _BaseTerm:
  """Singleton representing the global base clock (`base`)."""

  __slots__ = ()


_BASE_TERM = _BaseTerm()
_TRUE_SELECTOR = WhenSelector(is_boolean=True, negated=False)


class _OnTerm:
  """Lazy subclock refinement `base >> clock(cond, selector)`."""

  __slots__ = ('base', 'cond', 'selector', 'owner_id')

  def __init__(
      self,
      base: '_ClockTerm',
      cond: Stream,
      selector: WhenSelector | None,
      owner_id: int | None = None,
  ):
    self.base = base
    self.cond = cond
    self.selector = selector
    self.owner_id = owner_id


_ClockTerm = _BaseTerm | _ClockVar | _OnTerm
_RootTerm = _BaseTerm | _ClockVar
_Decomposed = tuple[_RootTerm, tuple[ClockStep, ...], tuple[_ClockTerm, ...]]


def _dec_is_prefix(a: _Decomposed, b: _Decomposed) -> bool:
  """Returns True when decomposed clock term `a` is a prefix of `b`."""
  r1, s1, _ = a
  r2, s2, _ = b
  if r1 is _BASE_TERM and not s1:
    # Every concrete clock is rooted at `.`, so `.` prefixes every clock term.
    return True
  return r1 is r2 and len(s1) <= len(s2) and s2[: len(s1)] == s1


def _dec_is_equal(a: _Decomposed, b: _Decomposed) -> bool:
  """Returns True when decomposed clock terms `a` and `b` are equal."""
  return a[0] is b[0] and a[1] == b[1]


class _ClockAnalyzer:
  """Infers and validates Lustre-style clocks via Colaço-Pouzet unification."""

  def __init__(self, graph: Graph):
    self._graph = graph
    self._all_vars: list[_ClockVar] = []
    self._node_terms: dict[int, _ClockTerm] = {}
    self._stream_terms: dict[int, _ClockTerm] = {}
    self._buffer_pred_terms: dict[tuple[int, int], _ClockTerm] = {}
    self._node_clocks: dict[int, Clock] = {}
    self._stream_clocks: dict[int, Clock] = {}
    self._port_clocks: dict[tuple[int, int], Clock] = {}
    self._reset_clocks: dict[tuple[int, int], Clock] = {}
    self._arm_prefix_clocks: dict[int, tuple[Clock, ...]] = {}
    self._arm_clocks: dict[int, Clock] = {}
    self._selector_labels: dict[int, str] = self._compute_selector_labels()

  def _fresh_var(self) -> _ClockVar:
    var = _ClockVar()
    self._all_vars.append(var)
    return var

  def _compute_selector_labels(self) -> dict[int, str]:
    """Computes human-readable selector labels from explicit stream names."""
    explicit_by_id = self._graph.explicit_stream_names()
    name_counts = collections.Counter(explicit_by_id.values())
    labels: dict[int, str] = {}
    for stream in self._graph.streams:
      name = explicit_by_id.get(stream.id)
      if name is None:
        labels[stream.id] = f'S_{stream.id}'
      elif name_counts[name] > 1:
        labels[stream.id] = f'{name}_{stream.id}'
      else:
        labels[stream.id] = name
    return labels

  def _label(self, stream: Stream) -> str:
    """Returns the disambiguated human-readable label for stream."""
    return self._selector_labels.get(stream.id, f'S_{stream.id}')

  def _find(self, term: _ClockTerm) -> _ClockTerm:
    """Follows union-find links with path compression."""
    if isinstance(term, _ClockVar) and term.link is not None:
      root = self._find(term.link)
      term.link = root
      return root
    return term

  def _resolve_step(
      self,
      base_dec: _Decomposed,
      cond_s: Stream,
      selector: WhenSelector | None,
      owner_id: int | None,
      resolving: frozenset[int],
  ) -> ClockStep | None:
    """Canonicalizes `(cond_s, selector)` on `base_dec`, or None if trivial."""
    inner_resolving = (
        resolving | {owner_id} if owner_id is not None else resolving
    )

    def can_unwrap_when(prod: Node) -> bool:
      if prod.id in inner_resolving:
        return False
      curr_term = self._stream_terms.get(prod.output.id)
      if curr_term is None:
        return False
      payload = prod.inputs[1]
      if (
          self._graph.is_polymorphic_static(payload)
          and not payload.is_one_periodic
      ):
        return False
      curr_dec = self._decompose(curr_term, inner_resolving | {prod.id})
      return _dec_is_prefix(curr_dec, base_dec)

    def can_unwrap_node(prod: Node) -> bool:
      if prod.id in inner_resolving:
        return False
      prod_term = self._node_terms.get(prod.id)
      if prod_term is None:
        return False
      prod_dec = self._decompose(prod_term, inner_resolving | {prod.id})
      return _dec_is_prefix(prod_dec, base_dec)

    def can_unwrap_poly(sel_s: Stream, prod: Node) -> bool:
      # A non-1-periodic polymorphic static stream on a strict ancestor clock
      # `prod_clk < base` advances on `prod_clk`'s ticks, *not* on `base`'s
      # ticks; collapsing across `prod` onto `sel_s` would lose that rate.
      if (
          not self._graph.is_polymorphic_static(sel_s)
          or sel_s.is_one_periodic
      ):
        return True
      if prod.id in inner_resolving:
        return False
      prod_term = self._node_terms.get(prod.id)
      if prod_term is None:
        return False
      prod_dec = self._decompose(prod_term, inner_resolving | {prod.id})
      return _dec_is_equal(prod_dec, base_dec)

    resolved = self._graph.resolve_clock_selector_step(
        cond_s,
        selector,
        can_unwrap_when=can_unwrap_when,
        can_unwrap_node=can_unwrap_node,
        can_unwrap_poly=can_unwrap_poly,
    )
    if resolved is None:
      return None
    sel_stream, norm, is_const_false = resolved
    if is_tautological_selector(norm):
      return None
    label: str | None = None
    if is_const_false:
      cur_label = self._label(sel_stream)
      if cur_label == f'S_{sel_stream.id}':
        label = f'{self._graph.const_bool(sel_stream)!r} (S_{sel_stream.id})'
    is_bool, vals, neg = norm
    return ClockStep(
        sel_stream,
        vals,
        negated=neg,
        is_boolean=is_bool,
        selector_label=self._label(sel_stream) if label is None else label,
    )

  def _expand_lifted_bool_merge(
      self,
      term: _OnTerm,
      base_dec: _Decomposed,
      resolving: frozenset[int],
  ) -> _Decomposed | None:
    """Expands `base on merge(s, p, False)` into `base on (s == ...) on p`."""
    sel = term.selector
    if sel is not None:
      is_pos_bool = sel.is_boolean and not sel.negated
      is_tagged_true = (
          not sel.is_boolean
          and not sel.negated
          and sel.values == frozenset({(True, True)})
      )
      if not (is_pos_bool or is_tagged_true):
        return None
    inner_resolving = (
        resolving | {term.owner_id} if term.owner_id is not None else resolving
    )
    curr = self._graph.resolve_stream(term.cond)
    if not self._graph.is_lifted_bool_merge(curr):
      return None
    prod = self._graph.producer(curr)
    if (
        prod is None
        or prod.id in inner_resolving
        or not prod.is_primitive('merge')
        or len(prod.inputs) < 2
    ):
      return None
    lookup = prod.kwargs.get('lookup')
    if not isinstance(lookup, MergeSelector):
      return None
    prod_term = self._node_terms.get(prod.id)
    if prod_term is None:
      return None
    next_resolving = inner_resolving | {prod.id}
    prod_dec = self._decompose(prod_term, next_resolving)
    if not _dec_is_prefix(prod_dec, base_dec):
      return None
    non_false: list[tuple[int, Stream]] = []
    all_const_bool = True
    for idx, arm_stream in enumerate(prod.inputs[1:]):
      cb = self._graph.const_bool(arm_stream)
      if cb is None:
        all_const_bool = False
        non_false.append((idx, arm_stream))
      elif cb:
        non_false.append((idx, arm_stream))
    if all_const_bool or len(non_false) != 1:
      return None
    active_idx, active_arm = non_false[0]
    sel_stream = prod.inputs[0]
    for candidate in (sel_stream, active_arm):
      if (
          self._graph.is_polymorphic_static(candidate)
          and not candidate.is_one_periodic
          and not _dec_is_equal(prod_dec, base_dec)
      ):
        return None
    mid_term = _OnTerm(
        term.base,
        sel_stream,
        lookup.arm_selector(active_idx),
        owner_id=term.owner_id,
    )
    next_term = _OnTerm(
        mid_term,
        active_arm,
        _TRUE_SELECTOR,
        owner_id=term.owner_id,
    )
    return self._decompose(next_term, next_resolving)

  def _decompose(
      self,
      term: _ClockTerm,
      resolving: frozenset[int] = frozenset(),
  ) -> _Decomposed:
    """Reduces `term` lazily to `(root, steps, prefix_terms)`."""
    t = self._find(term)
    if isinstance(t, (_BaseTerm, _ClockVar)):
      return (t, (), (t,))
    base_dec = self._decompose(t.base, resolving)
    expanded = self._expand_lifted_bool_merge(t, base_dec, resolving)
    if expanded is not None:
      return expanded
    step = self._resolve_step(
        base_dec, t.cond, t.selector, t.owner_id, resolving
    )
    if step is None:
      return base_dec
    root, steps, prefixes = base_dec
    return (root, steps + (step,), prefixes + (t,))

  def _materialize(self, term: _ClockTerm) -> Clock:
    """Converts a grounded `_ClockTerm` into a concrete `Clock`."""
    _, steps, _ = self._decompose(term)
    return Clock(steps=steps)

  def _raise_mismatch(
      self,
      s1: tuple[ClockStep, ...],
      s2: tuple[ClockStep, ...],
      node: Node,
      mismatch: tuple[str, Stream] | None,
      *,
      r1: _ClockTerm | None = None,
      r2: _ClockTerm | None = None,
  ) -> None:
    """Raises a descriptive `ClockError` for incompatible clock step chains."""
    var_names: dict[int, str] = {}

    def _root_var(root: _ClockTerm | None) -> str | None:
      if not isinstance(root, _ClockVar):
        return None
      key = id(root)
      if key not in var_names:
        var_names[key] = Clock.polymorphic(len(var_names)).var or '?a'
      return var_names[key]

    c1 = Clock(steps=s1, var=_root_var(r1))
    c2 = Clock(steps=s2, var=_root_var(r2))
    if mismatch is not None:
      desc, stream = mismatch
      raise ClockError(
          f'{desc} {self._label(stream)} has clock {c1}, expected {c2}.',
          node=node,
      )
    if not node.arms or c1.is_prefix_of(c2) or c2.is_prefix_of(c1):
      suffix = ''
    else:
      suffix = ' (incompatible with enclosing activity clock)'
    raise ClockError(
        f'incompatible input clocks {c1} vs {c2}{suffix}.',
        node=node,
    )

  def _unify(
      self,
      t1: _ClockTerm,
      t2: _ClockTerm,
      *,
      node: Node,
      mismatch: tuple[str, Stream] | None = None,
      is_output: bool = False,
  ) -> None:
    """Unifies two `_ClockTerm`s with lazy step reduction and occurs check."""
    r1, s1, p1 = self._decompose(t1)
    r2, s2, p2 = self._decompose(t2)
    m, n = len(s1), len(s2)
    while m > 0 and n > 0:
      if s1[m - 1] != s2[n - 1]:
        self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)
      m -= 1
      n -= 1
    if m == 0 and n == 0:
      if r1 is r2:
        return
      if isinstance(r1, _ClockVar):
        r1.link = r2
      elif isinstance(r2, _ClockVar):
        r2.link = r1
      return
    root, target = (r1, p2[n]) if m == 0 else (r2, p1[m])
    if r1 is r2:
      if is_output or node.is_primitive('fby', 'pre'):
        c_root = Clock(var='?a') if isinstance(r1, _ClockVar) else BASE_CLOCK
        c_sub = Clock(steps=s2 if m == 0 else s1, var=c_root.var)
        raise ClockError(
            f'cyclic clock dependency did not converge '
            f'(cannot unify {c_root} with subclock {c_sub}).',
            node=node,
        )
      self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)
    if isinstance(root, _ClockVar):
      root.link = target
      return
    self._raise_mismatch(s1, s2, node, mismatch, r1=r1, r2=r2)

  def _trace_arms_terms(
      self, arms: Sequence[ArmScope]
  ) -> tuple[_ClockTerm, tuple[_ClockTerm, ...]]:
    """Computes symbolic subclock and per-arm selector evaluation terms."""
    term: _ClockTerm = _BASE_TERM
    prefixes: list[_ClockTerm] = []
    for scope in arms:
      cond_s = self._graph.resolve_stream(scope.cond)
      if not self._graph.is_polymorphic_static(cond_s):
        cond_term = self._stream_terms[cond_s.id]
        if _dec_is_prefix(self._decompose(term), self._decompose(cond_term)):
          term = cond_term
      prefixes.append(term)
      term = _OnTerm(term, cond_s, scope.selector)
    return term, tuple(prefixes)

  def _has_arm_scope(self, node: Node) -> bool:
    """True when `node`'s default clock inherits enclosing `ArmScope`s."""
    # Zero-input stateless nodes (e.g. `random_stream()`) have no input carrying
    # `Absent`, so they stay on `BASE_CLOCK` and are sampled by `when` later.
    return bool(node.arms and (node.is_stateful or node.inputs))

  def _default_node_term(self, node: Node) -> _ClockTerm:
    """Computes default scope clock term from enclosing `arms` / `resets`."""
    arms_term = (
        self._trace_arms_terms(node.arms)[0]
        if self._has_arm_scope(node)
        else None
    )
    if node.is_stateful and node.resets:
      reset_items: list[tuple[_ClockTerm, _Decomposed]] = []
      arms_dec = (
          self._decompose(arms_term) if arms_term is not None else None
      )
      for r in node.resets:
        if self._graph.is_polymorphic_static(r):
          continue
        r_term = self._stream_terms[r.id]
        r_dec = self._decompose(r_term)
        if arms_dec is None or _dec_is_prefix(arms_dec, r_dec):
          reset_items.append((r_term, r_dec))
      if reset_items:
        return max(
            reset_items,
            key=lambda item: (
                len(item[1][1]),
                isinstance(item[1][0], _ClockVar),
            ),
        )[0]
    if arms_term is not None:
      return arms_term
    return _BASE_TERM

  def _has_free_scope_var(self, node: Node) -> bool:
    """True if `node`'s scope default depends on an unresolved `_ClockVar`."""
    streams: list[Stream] = []
    if node.is_stateful:
      streams.extend(node.resets)
    if len(node.arms) > 1:
      streams.extend(
          self._graph.resolve_stream(scope.cond) for scope in node.arms[1:]
      )
    return any(
        not self._graph.is_polymorphic_static(s)
        and isinstance(self._decompose(self._stream_terms[s.id])[0], _ClockVar)
        for s in streams
    )

  def _buffer_pred_term(self, node: Node, port_idx: int) -> _ClockTerm:
    """Returns the clock term governing `buffer` predicate port `1` or `2`."""
    pred = node.inputs[port_idx]
    if not self._graph.is_polymorphic_static(pred):
      return self._stream_terms[pred.id]
    key = (node.id, port_idx)
    term = self._buffer_pred_terms.get(key)
    if term is None:
      term = self._fresh_var()
      self._buffer_pred_terms[key] = term
    return term

  def _subclock_port_terms(
      self, node: Node, node_term: _ClockTerm
  ) -> list[tuple[int, Stream, _ClockTerm, str]]:
    """Returns `(port_idx, stream, expected_term, desc)` for subclock ports."""
    if node.is_primitive('merge'):
      s_stream = node.inputs[0]
      lookup: MergeSelector = node.kwargs['lookup']
      return [
          (
              1 + idx,
              arm_stream,
              _OnTerm(node_term, s_stream, lookup.arm_selector(idx)),
              f'merge arm {idx}',
          )
          for idx, arm_stream in enumerate(node.inputs[1:])
      ]
    if node.is_primitive('buffer'):
      return [(
          0,
          node.inputs[0],
          _OnTerm(
              self._buffer_pred_term(node, 1),
              node.inputs[1],
              _TRUE_SELECTOR,
          ),
          'buffer input',
      )]
    return []

  def run(self) -> ClockAnalysis:
    """Computes node and stream clocks across the finalized Graph."""
    order = causal_node_order(self._graph)
    causal_pos = {node.id: idx for idx, node in enumerate(order)}

    # Phase 0 (Elaboration): polymorphic static streams have no shared var
    # (each use instantiates a fresh variable), base-pinned streams get
    # `_BASE_TERM`, unbound dynamic `Stream()`s get a shared `_ClockVar`, and
    # every node gets a `_ClockVar` (plus an output var for clock-changing ops).
    for stream in self._graph.streams:
      if self._graph.producer(stream) is None:
        if self._graph.is_polymorphic_static(stream):
          continue
        self._stream_terms[stream.id] = (
            _BASE_TERM
            if self._graph.is_base_clock_pinned(stream)
            else self._fresh_var()
        )
    for node in order:
      node_var = self._fresh_var()
      self._node_terms[node.id] = node_var
      self._stream_terms[node.output.id] = (
          self._fresh_var()
          if node.is_primitive('when', 'whennot', 'buffer')
          else node_var
      )

    # Phase 1a: unify `rate_inputs()`, clock-changing outputs, and un-scoped
    # input-free nodes (anchored to `_BASE_TERM`).
    scoped_defaults: list[Node] = []
    buffer_nodes: list[Node] = []
    for node in order:
      node_term = self._node_terms[node.id]
      if node.is_primitive('buffer'):
        if node.is_abstract_buffer():
          raise ClockError(
              'Abstract clock-adapting buffer requires extended clock '
              'inference.',
              node=node,
          )
        buffer_nodes.append(node)
        self._buffer_pred_term(node, 1)
        op_term = self._buffer_pred_term(node, 2)
        self._unify(
            self._stream_terms[node.output.id],
            _OnTerm(
                op_term,
                node.inputs[2],
                _TRUE_SELECTOR,
                owner_id=node.id,
            ),
            node=node,
            is_output=True,
        )
        continue
      dyn_ins = [
          s
          for s in node.rate_inputs()
          if not self._graph.is_polymorphic_static(s)
      ]
      for s in dyn_ins:
        self._unify(node_term, self._stream_terms[s.id], node=node)
      if not dyn_ins:
        has_dyn_resets = node.is_stateful and any(
            not self._graph.is_polymorphic_static(r) for r in node.resets
        )
        if self._has_arm_scope(node) or has_dyn_resets:
          scoped_defaults.append(node)
        else:
          self._unify(node_term, _BASE_TERM, node=node)
      if node.is_primitive('when', 'whennot'):
        sel = (
            WhenSelector(is_boolean=True, negated=True)
            if node.op == 'whennot'
            else node.kwargs.get('selector')
        )
        self._unify(
            self._stream_terms[node.output.id],
            _OnTerm(node_term, node.inputs[0], sel, owner_id=node.id),
            node=node,
            is_output=True,
        )

    # Phase 1b: anchor input-free scoped nodes whose scope terms are already
    # determined (ordered by arm nesting depth, then causal order).
    scoped_defaults.sort(key=lambda n: (len(n.arms), causal_pos[n.id]))
    deferred_scoped: list[Node] = []
    for node in scoped_defaults:
      if self._has_free_scope_var(node):
        deferred_scoped.append(node)
      else:
        self._unify(
            self._node_terms[node.id],
            self._default_node_term(node),
            node=node,
        )

    # Phase 1c: unify subclocked input ports (`merge` arms, `buffer` input 0).
    for node in order:
      node_term = self._node_terms[node.id]
      for _, port_stream, expected_term, desc in self._subclock_port_terms(
          node, node_term
      ):
        if not self._graph.is_polymorphic_static(port_stream):
          self._unify(
              self._stream_terms[port_stream.id],
              expected_term,
              node=node,
              mismatch=(desc, port_stream),
          )

    # Phase 1d: anchor input-free scoped nodes whose dynamic resets/nested arms
    # depended on constraints resolved in Phase 1c.
    for node in deferred_scoped:
      self._unify(
          self._node_terms[node.id],
          self._default_node_term(node),
          node=node,
      )

    # Phase 2 (Grounding): default any still-free clock variables to their
    # enclosing scope default, deepest `current` consumer, or `_BASE_TERM`,
    # then anchor `buffer` nodes to the longest common prefix of their
    # `i_p_stream` and `o_p_stream` clocks.
    buffer_node_ids = {n.id for n in buffer_nodes}
    scoped_nodes = [
        n
        for n in order
        if n.id not in buffer_node_ids
        and (self._has_arm_scope(n) or (n.is_stateful and n.resets))
    ]
    scoped_nodes.sort(
        key=lambda n: (
            -len(self._decompose(self._default_node_term(n))[1]),
            -len(n.arms),
            causal_pos[n.id],
        )
    )
    for node in scoped_nodes:
      if isinstance(self._find(self._node_terms[node.id]), _ClockVar):
        default_term = self._default_node_term(node)
        default_root, default_steps, _ = self._decompose(default_term)
        if default_root is not _BASE_TERM or default_steps:
          self._unify(self._node_terms[node.id], default_term, node=node)
    current_nodes = [
        n
        for n in order
        if n.is_primitive('current')
        and len(n.inputs) >= 2
        and not self._graph.is_polymorphic_static(n.inputs[1])
    ]
    current_nodes.sort(
        key=lambda n: len(self._decompose(self._node_terms[n.id])[1]),
        reverse=True,
    )
    for node in current_nodes:
      node_term = self._node_terms[node.id]
      i_root, i_steps, _ = self._decompose(
          self._stream_terms[node.inputs[1].id]
      )
      n_root, n_steps, n_prefixes = self._decompose(node_term)
      if isinstance(i_root, _ClockVar) and i_root is not n_root:
        overlap = 0
        max_k = min(len(n_steps), len(i_steps))
        for k in range(max_k, 0, -1):
          if i_steps[:k] == n_steps[len(n_steps) - k :]:
            overlap = k
            break
        self._unify(i_root, n_prefixes[len(n_steps) - overlap], node=node)
    # Ground free polymorphic static `buffer` predicate vars: inherit from a
    # dynamic sibling predicate when present, otherwise from enclosing scope.
    for node in buffer_nodes:
      for poly_idx, dyn_idx in ((1, 2), (2, 1)):
        pred_var = self._buffer_pred_terms.get((node.id, poly_idx))
        if (
            pred_var is not None
            and isinstance(self._find(pred_var), _ClockVar)
            and not self._graph.is_polymorphic_static(node.inputs[dyn_idx])
        ):
          self._unify(
              pred_var,
              self._stream_terms[node.inputs[dyn_idx].id],
              node=node,
          )
    for node in buffer_nodes:
      if not (self._has_arm_scope(node) or (node.is_stateful and node.resets)):
        continue
      default_term = self._default_node_term(node)
      default_root, default_steps, _ = self._decompose(default_term)
      if default_root is _BASE_TERM and not default_steps:
        continue
      for poly_idx in (1, 2):
        pred_var = self._buffer_pred_terms.get((node.id, poly_idx))
        if pred_var is not None and isinstance(self._find(pred_var), _ClockVar):
          self._unify(pred_var, default_term, node=node)
    deferred_buf_vars = {id(self._node_terms[n.id]) for n in buffer_nodes}
    for var in self._all_vars:
      if id(var) in deferred_buf_vars:
        continue
      root = self._find(var)
      if isinstance(root, _ClockVar) and id(root) not in deferred_buf_vars:
        root.link = _BASE_TERM
    for node in buffer_nodes:
      _, s1, p1 = self._decompose(self._buffer_pred_term(node, 1))
      _, s2, _ = self._decompose(self._buffer_pred_term(node, 2))
      common_len = 0
      limit = min(len(s1), len(s2))
      while common_len < limit and s1[common_len] == s2[common_len]:
        common_len += 1
      self._unify(self._node_terms[node.id], p1[common_len], node=node)

    # Phase 3 (Materialization & Validation): convert grounded terms into
    # concrete `Clock`s and validate prefix/reset/scope constraints.
    poly_idx = 0
    for stream in self._graph.streams:
      if self._graph.producer(stream) is None:
        if self._graph.is_polymorphic_static(stream):
          self._stream_clocks[stream.id] = Clock.polymorphic(poly_idx)
          poly_idx += 1
        else:
          self._stream_clocks[stream.id] = self._materialize(
              self._stream_terms[stream.id]
          )
    for node in order:
      self._node_clocks[node.id] = self._materialize(self._node_terms[node.id])
      self._stream_clocks[node.output.id] = self._materialize(
          self._stream_terms[node.output.id]
      )
    for node in order:
      self._validate_node_clocks(node)
    return ClockAnalysis(
        self._graph,
        self._node_clocks,
        self._stream_clocks,
        port_clocks=self._port_clocks,
        reset_clocks=self._reset_clocks,
        arm_prefix_clocks=self._arm_prefix_clocks,
        arm_clocks=self._arm_clocks,
    )

  def _validate_node_clocks(self, node: Node) -> None:
    """Validates all instantaneous, subclock, current, and reset clocks."""
    if node.arms:
      arms_term, prefix_terms = self._trace_arms_terms(node.arms)
      self._arm_clocks[node.id] = self._materialize(arms_term)
      self._arm_prefix_clocks[node.id] = tuple(
          self._materialize(t) for t in prefix_terms
      )
    node_clk = self._node_clocks[node.id]
    if node.is_primitive('buffer'):
      for pred_idx in (1, 2):
        if pred_idx >= len(node.inputs):
          continue
        pred_s = node.inputs[pred_idx]
        if self._graph.is_polymorphic_static(pred_s):
          pred_clk = self._materialize(
              self._buffer_pred_terms[(node.id, pred_idx)]
          )
          if pred_clk != node_clk:
            if pred_idx == 1:
              expected_in = self._materialize(
                  _OnTerm(self._node_terms[node.id], pred_s, _TRUE_SELECTOR)
              )
              in_s = node.inputs[0]
              in_clk = self._stream_clocks[in_s.id]
              self._raise_mismatch(
                  in_clk.steps,
                  expected_in.steps,
                  node,
                  ('buffer input', in_s),
              )
            expected_out = self._materialize(
                _OnTerm(
                    self._node_terms[node.id],
                    pred_s,
                    _TRUE_SELECTOR,
                    owner_id=node.id,
                )
            )
            out_clk = self._stream_clocks[node.output.id]
            self._raise_mismatch(
                out_clk.steps,
                expected_out.steps,
                node,
                ('buffer output', node.output),
            )
          continue
        pred_clk = self._stream_clocks[pred_s.id]
        if not node_clk.is_prefix_of(pred_clk):
          self._raise_mismatch(
              node_clk.steps,
              pred_clk.steps,
              node,
              (f'buffer predicate {pred_idx}', pred_s),
          )
        if pred_clk != node_clk:
          self._port_clocks[(node.id, pred_idx)] = pred_clk
    else:
      for stream in node.rate_inputs():
        if self._graph.is_polymorphic_static(stream):
          continue
        eff_clk = self._stream_clocks[stream.id]
        if eff_clk != node_clk:
          self._raise_mismatch(node_clk.steps, eff_clk.steps, node, None)
    for port_idx, port_stream, expected_term, desc in self._subclock_port_terms(
        node, self._node_terms[node.id]
    ):
      expected_clk = self._materialize(expected_term)
      if expected_clk != node_clk:
        self._port_clocks[(node.id, port_idx)] = expected_clk
      if not self._graph.is_polymorphic_static(port_stream):
        eff_clk = self._stream_clocks[port_stream.id]
        if eff_clk != expected_clk:
          self._raise_mismatch(
              eff_clk.steps, expected_clk.steps, node, (desc, port_stream)
          )
    if node.is_primitive('current') and len(node.inputs) >= 2:
      i_stream = node.inputs[1]
      if not self._graph.is_polymorphic_static(i_stream):
        i_clk = self._stream_clocks[i_stream.id]
        if not node_clk.is_prefix_of(i_clk):
          raise ClockError(
              f'current input {self._label(i_stream)} has clock {i_clk}, '
              f'expected {node_clk} or a subclock of it.',
              node=node,
          )
        if i_clk != node_clk:
          self._port_clocks[(node.id, 1)] = i_clk
    self._check_node_resets(node)

  def _check_node_resets(self, node: Node) -> None:
    """Checks reset stream clocks and activation scopes."""
    node_clk = self._node_clocks[node.id]
    for r_idx, r_stream in enumerate(node.resets):
      if self._graph.is_polymorphic_static(r_stream):
        r_arms = node.arms_at_reset(r_idx)
        r_clk = (
            self._materialize(self._trace_arms_terms(r_arms)[0])
            if r_arms
            else BASE_CLOCK
        )
      else:
        r_clk = self._stream_clocks[r_stream.id]
      if not r_clk.is_prefix_of(node_clk):
        raise ClockError(
            f'reset stream {self._label(r_stream)} on clock {r_clk} is '
            f'incompatible with reset scope clock {node_clk}.',
            node=node,
        )
      self._reset_clocks[(node.id, r_idx)] = r_clk
    if node.is_stateful and node_clk != BASE_CLOCK and not node.resets:
      raise ClockError(
          f'stateful node executes on subclock {node_clk} outside a matching '
          f'activation scope (expected {BASE_CLOCK}; wrap in '
          '`with reset(False):`, `match()`, or `automaton()`).',
          node=node,
      )


def check_clocks(graph: Graph) -> ClockAnalysis:
  """Infers and validates synchronous clocks across graph.

  Static `Stream`s without a producer (and not base-clock-pinned) receive
  polymorphic clocks (`?a`, `?b`, ...), regardless of whether they are
  1-periodic constants or multi-element periodic sequences. Each consumer port
  instantiates them at the port's own inferred clock (`input_clock` /
  `reset_clock`).

  Args:
    graph: Finalized Psyre `Graph` to analyze.

  Returns:
    A `ClockAnalysis` containing inferred node, stream, port, reset, and
    activity clocks.

  Raises:
    RuntimeError: If `graph` has not been finalized.
    ClockError: If any node, port, activity, or reset violates clock rules.
  """
  graph.require_finalized()
  return _ClockAnalyzer(graph).run()
