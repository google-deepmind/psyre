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
"""Stage-1 clock lowering passes: stream unifier materialization and buffers.

Provides two optional Stage-1 graph-to-graph transformations on finalized
Psyre `Graph`s analyzed by `psyre.clock.check_clocks`:

* `materialize_unifiers(graph, clocks)`: lowers synthesized `RIGHT_DRAIN` and
  `LEFT_DRAIN` `StreamUnifier`s into concrete 3-equation (4-node) Psyre
  controllers (`usup = fby(v_0, v_next)`, `vsup = merge(usup, u, True)`,
  `v_next = merge(vsup, v_tail, whennot(vsup, usup))`) plus domain-crossing
  `merge`/`when` bridges, yielding standard well-clocked Psyre IR with zero
  remaining abstract unifiers.
* `lower_buffers(graph, clocks)`: lowers explicit clock-adapting `buffer(...)`
  nodes into plain wires, `shift_reg(..., stages=k)`, or concrete 3-arg
  `buffer(..., i_p, o_p, size=L, ordering=...)` nodes according to
  `ClockAnalysis.buffer_plan(node)`.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import inspect
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.builder import (
    GraphBuilder,
    emit_static_stream_node,
    when_selector_predicate_stream,
)
from psyre.clock import (
    BASE_CLOCK,
    Clock,
    ClockAnalysis,
    ClockStep,
    ClockStepLike,
    NEVER_CLOCK,
    check_clocks,
    ground_polymorphic_clock,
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
    ClockSym,
    ClockVar,
    ExclusiveConstraint,
    PeriodicClockExpr,
    StreamClockRef,
    StreamStepExpr,
    as_clock_expr,
    chain_clocks,
    iter_clock_expr_streams,
)
from psyre.clock_solver import (
    ClockContext,
    ClockSymStep,
    DepSpine,
    PeriodicStep,
    StreamUnifier,
    VarRef,
    lcp_len,
    leading_pure_shift,
    shift_concrete_steps,
    try_shift_concrete_steps,
)
from psyre.common import (
    ArmScope,
    CapturedEnv,
    Domain,
    Timing,
    WhenSelector,
    active_builder,
    emit_mux_step,
    emit_when,
    fby,
    get_primitive_step_func,
    merge,
    shift_reg,
    whennot,
)
from psyre.graph import Graph, Node
from psyre.periodic_clock import (
    PeriodicWord,
    delay,
    parse_periodic,
)
from psyre.static_stream import static_stream
from psyre.stream import Stream, resolve_stream

# pylint: enable=g-importing-member,g-multiple-import


def _first_clock_sym_name(
    clk: Clock, ignore_uids: frozenset[int] = frozenset()
) -> str | None:
  """Returns the first `ClockSymStep` name in `clk`, or `None`."""
  for st in (*clk.left_steps, *clk.steps):
    if isinstance(st, ClockSymStep) and st.uid not in ignore_uids:
      return st.name
  return None


def find_unmaterialized_clock_sym(
    graph: Graph,
    clocks: ClockAnalysis,
    *,
    ignore_unifiers: bool = False,
) -> str | None:
  """Returns the first unmaterialized `ClockSymStep` name in `clocks`, or None."""
  ignore_uids_set: set[int] = set()
  if ignore_unifiers:
    for u in clocks.unifiers:
      ignore_uids_set.add(u.lhs_sup.uid)
      ignore_uids_set.add(u.rhs_sup.uid)
  ignore_uids = frozenset(ignore_uids_set)
  for s in graph.streams:
    if (
        name := _first_clock_sym_name(clocks.stream_clock(s), ignore_uids)
    ) is not None:
      return name
  for nd in graph.nodes:
    if (
        name := _first_clock_sym_name(clocks.node_clock(nd), ignore_uids)
    ) is not None:
      return name
    plan = clocks.buffer_plan(nd)
    if plan is not None:
      for c in (plan.base_clock, plan.in_clock, plan.out_clock):
        if (name := _first_clock_sym_name(c, ignore_uids)) is not None:
          return name
  return None


def _drop_first_bit(word: PeriodicWord) -> PeriodicWord:
  """Returns the O(|runs|) tail `w[1:]` of an active `PeriodicWord`."""
  if not word.is_infinitely_active:
    raise ValueError(
        f'Stream unifier periodic word must be infinitely active, got {word}.'
    )
  if word.prefix:
    b0, c0 = word.prefix[0]
    new_prefix = (
        ((b0, c0 - 1), *word.prefix[1:]) if c0 > 1 else word.prefix[1:]
    )
    return PeriodicWord(new_prefix, word.period)
  b0, c0 = word.period[0]
  if c0 > 1:
    new_period = ((b0, c0 - 1), *word.period[1:], (b0, 1))
  else:
    new_period = (*word.period[1:], (b0, 1))
  return PeriodicWord((), new_period)


def _coerce_periodic_word(
    word: PeriodicWord | PeriodicClockExpr | str,
) -> PeriodicWord:
  """Normalizes a `PeriodicWord`, `PeriodicClockExpr`, or pattern `str`."""
  if isinstance(word, PeriodicWord):
    return word
  if isinstance(word, PeriodicClockExpr):
    return word.word
  if isinstance(word, str):
    return parse_periodic(word)
  raise TypeError(
      'Expected PeriodicWord, PeriodicClockExpr, or str, got '
      f'{type(word).__name__}.'
  )


def _bool_clock_step(
    stream: Stream, *, negated: bool = False, delay_offset: int = 0
) -> ClockStep:
  """Constructs a positive or negated boolean `ClockStep` for `stream`."""
  return ClockStep(
      selector=stream,
      selector_label=stream.name or f'S_{stream.id}',
      is_boolean=True,
      values=frozenset({(True, not negated)}),
      negated=False,
      delay_offset=delay_offset,
  )


def _make_holder_thunk(holder: list[Stream]) -> Callable[[], Stream]:
  """Returns a zero-arg Stage-1 thunk closing over `holder` (loop-safe)."""
  return lambda: holder[0]


def _unifier_sup_pair(u: StreamUnifier) -> tuple[ClockSymStep, ClockSymStep]:
  """Returns `(u_sup_sym, v_sup_sym)` as `(dependent_side, periodic_side)`."""
  if u.kind == 'RIGHT_DRAIN':
    return u.lhs_sup, u.rhs_sup
  return u.rhs_sup, u.lhs_sup


def stream_unifier_controller(
    u_stream: Stream | Callable[..., Stream],
    word: PeriodicWord | PeriodicClockExpr | str,
    *,
    kind: str = 'RIGHT_DRAIN',
    name: str = '',
) -> tuple[Stream, Stream]:
  """Emits a 3-equation (4-node) priority-draining unifier controller.

  Constructs the Moore/combinational supersampling pair `(usup, vsup)` on the
  current Stage-1 clock scope for dependent boolean predicate `u_stream`
  (evaluated on `clock(usup)`) and infinitely active periodic word `V`:

  * `usup = fby(V[0], v_next)` (zero-gate Moore wire `v_cur`).
  * `vsup = merge(usup, u_on_usup, True)` (exact `(v_cur & u) | ~v_cur`,
    pausing the `U`-side whenever `usup == False`).
  * `v_next = merge(vsup, V[1:], whennot(vsup, usup))` (advances `V` only on
    `vsup == True`, holding `v_cur` otherwise).

  Returns `(usup, vsup)` for `kind='RIGHT_DRAIN'` and `(vsup, usup)` for
  `kind='LEFT_DRAIN'`.

  Args:
    u_stream: Boolean `Stream` evaluated on `clock(usup)` (for example a
      polymorphic static stream or a dynamic stream gated by `usup`), or a
      callable `fn(usup) -> Stream` constructing the predicate on `clock(usup)`.
    word: Infinitely active periodic word `V` (`PeriodicWord`, `P(...)`, or
      pattern string such as `'(tf)*'`).
    kind: `'RIGHT_DRAIN'` (default) or `'LEFT_DRAIN'`.
    name: Optional prefix for naming the emitted `usup` / `vsup` streams.

  Returns:
    `(lhs_sup, rhs_sup)` boolean `Stream` pair on the active parent clock.

  Raises:
    RuntimeError: If called outside an active Stage-1 `GraphBuilder`.
    TypeError: If `word` is not a `PeriodicWord`, `PeriodicClockExpr`, or `str`.
    ValueError: If `kind` is invalid or `word` is not infinitely active.
  """
  if active_builder.get() is None:
    raise RuntimeError(
        'stream_unifier_controller() requires an active Stage-1 GraphBuilder.'
    )
  if kind not in ('RIGHT_DRAIN', 'LEFT_DRAIN'):
    raise ValueError(
        f"kind must be 'RIGHT_DRAIN' or 'LEFT_DRAIN', got {kind!r}."
    )
  p_word = _coerce_periodic_word(word)
  v_0 = p_word.value_at(0)
  v_tail_word = _drop_first_bit(p_word)
  v_next_ref: list[Stream] = []
  usup = fby(v_0, _make_holder_thunk(v_next_ref))
  if name:
    usup.name = f'{name}_usup'
  if callable(u_stream) and not isinstance(u_stream, Stream):
    sig = inspect.signature(u_stream)
    u_pred = u_stream() if not sig.parameters else u_stream(usup)
  else:
    u_pred = u_stream
  vsup = merge(usup, u_pred, Stream(True))
  if name:
    vsup.name = f'{name}_vsup'
  # `v_tail` stays outside a manual `ArmScope` (keeping `arm_stack` valid for
  # arm-confinement checks); inside `with reset(r):`, its `static_stream` node
  # unifies onto `clock(vsup)` via `merge(vsup, v_tail, ...)` and inherits `r`
  # at the enclosing reset scope.
  v_tail = Stream(v_tail_word)
  v_next = merge(vsup, v_tail, whennot(vsup, usup))
  v_next_ref.append(v_next)
  return (usup, vsup) if kind == 'RIGHT_DRAIN' else (vsup, usup)


class _LoweringHelper:
  """Shared Stage-1 clock lowering utilities on an unfinalized `Graph`."""

  __slots__ = (
      'act_cache',
      'align_cache',
      'base_false',
      'bridge_fn',
      'clocks',
      'graph',
      'lowered',
      'materialize_clock_fn',
      'periodic_sel_cache',
      'poly_shift_src_cache',
      'record_clock_fn',
      'scope_cache',
      'shifted_sel_cache',
      'static_repl',
      'stream_by_id',
      'stream_clock_fn',
  )

  def __init__(
      self,
      graph: Graph,
      lowered: Graph,
      clocks: ClockAnalysis,
      *,
      stream_clock_fn: Callable[[Stream], Clock | None] | None = None,
      static_repl: Mapping[int, Stream] | None = None,
      bridge_fn: Callable[[Stream, Clock, Clock], Stream] | None = None,
      materialize_clock_fn: Callable[[Clock], Clock] | None = None,
      record_clock_fn: Callable[[Stream, Clock], None] | None = None,
  ):
    self.graph = graph
    self.lowered = lowered
    self.clocks = clocks
    self.stream_clock_fn = stream_clock_fn
    self.static_repl = {} if static_repl is None else static_repl
    self.bridge_fn = bridge_fn
    self.materialize_clock_fn = materialize_clock_fn
    self.record_clock_fn = record_clock_fn
    self.stream_by_id: dict[int, Stream] = {s.id: s for s in lowered.streams}
    self.base_false: Stream | None = None
    self.act_cache: dict[Clock, Stream] = {}
    self.shifted_sel_cache: dict[tuple[int, int, tuple[int, ...]], Stream] = {}
    self.poly_shift_src_cache: dict[tuple[int, Clock], Stream] = {}
    self.periodic_sel_cache: dict[
        tuple[PeriodicWord, tuple[int, ...], Clock], Stream
    ] = {}
    self.scope_cache: dict[tuple[Clock, ClockStepLike], ArmScope] = {}
    self.align_cache: dict[tuple[int, Clock], Stream] = {}

  def get_base_false(self) -> Stream:
    if self.base_false is None:
      s = Stream(False)
      self.lowered.pin_base_clock(s)
      self.base_false = s
    return self.base_false

  def resolve_reset_streams(
      self, reset_scope: tuple[int, ...]
  ) -> tuple[Stream, ...]:
    """Resolves reset stream IDs from `reset_scope` in `lowered`."""
    out: list[Stream] = []
    for rid in reset_scope:
      rs = self.static_repl.get(rid) or self.stream_by_id.get(rid)
      if rs is not None:
        out.append(rs)
    return tuple(out)

  @staticmethod
  def _leading_reset_scope(curr_clk: Clock) -> tuple[int, ...]:
    curr_steps = BASE_CLOCK.relative_steps(curr_clk) or ()
    if curr_steps and isinstance(curr_steps[0], PeriodicStep):
      return curr_steps[0].reset_scope
    return ()

  @staticmethod
  def _poly_unshift_clk(curr_clk: Clock, delay_offset: int) -> Clock | None:
    curr_steps = BASE_CLOCK.relative_steps(curr_clk) or ()
    unshifted = try_shift_concrete_steps(curr_steps[1:], -delay_offset)
    return Clock(steps=unshifted) if unshifted else None

  def step_selector_stream(
      self,
      step: ClockStepLike,
      curr_clk: Clock,
  ) -> tuple[Stream, WhenSelector]:
    """Returns `(selector_stream, when_selector)` realizing `step`."""
    if isinstance(step, ClockSymStep):
      raise ValueError(
          f'Cannot lower unmaterialized ClockSymStep {step.name!r}.'
      )
    if isinstance(step, PeriodicStep):
      if (
          step.selector is not None
          and self.lowered.has_stream(step.selector)
          and (
              (
                  self.lowered.is_polymorphic_static(step.selector)
                  and not step.reset_scope
              )
              or (
                  not self.lowered.is_polymorphic_static(step.selector)
                  and self.known_stream_clock(step.selector) == curr_clk
              )
          )
      ):
        return (
            self.static_repl.get(step.selector.id, step.selector),
            step.to_when_selector(),
        )
      return (
          self.periodic_stream(step.word, curr_clk, step.reset_scope),
          WhenSelector(is_boolean=True, negated=False),
      )
    ws = step.to_when_selector()
    if step.delay_offset > 0:
      eff_rst = self._leading_reset_scope(curr_clk)
      if step.shifted_selector is not None and self.lowered.has_stream(
          step.shifted_selector
      ):
        sh_sel = self.static_repl.get(
            step.shifted_selector.id, step.shifted_selector
        )
        sh_prod = self.lowered.producer(sh_sel)
        if (
            sh_prod is not None
            and node_reset_scope(self.lowered, sh_prod) == eff_rst
        ):
          return sh_sel, ws
      sel_s = self.static_repl.get(step.selector.id, step.selector)
      if self.lowered.is_polymorphic_static(sel_s):
        parent_clk = self._poly_unshift_clk(curr_clk, step.delay_offset)
        if parent_clk is not None:
          if not eff_rst:
            return sel_s, ws
          p_key = (sel_s.id, parent_clk)
          mat_sel = self.poly_shift_src_cache.get(p_key)
          if mat_sel is None:
            mat_sel, _ = emit_static_stream_node(
                self.lowered,
                sel_s,
                resets=(self.activation_false(parent_clk),),
                arms=self.clock_arms(parent_clk),
            )
            self.poly_shift_src_cache[p_key] = mat_sel
          sel_s = mat_sel
      key = (sel_s.id, step.delay_offset, eff_rst)
      cached = self.shifted_sel_cache.get(key)
      if cached is None:
        sr_resets = self.resolve_reset_streams(eff_rst)
        with CapturedEnv(resets=sr_resets).restore():
          cached = shift_reg(sel_s, stages=step.delay_offset)
        self.shifted_sel_cache[key] = cached
      return cached, ws
    return self.static_repl.get(step.selector.id, step.selector), ws

  def known_stream_clock(self, stream: Stream) -> Clock | None:
    """Returns the known concrete clock of `stream` in `lowered`, or None."""
    if self.stream_clock_fn is not None:
      return self.stream_clock_fn(stream)
    if self.graph.has_stream(stream):
      return ground_polymorphic_clock(self.clocks.stream_clock(stream))
    return None

  def aligned_step_selector(
      self,
      step: ClockStepLike,
      curr_clk: Clock,
  ) -> tuple[Stream, WhenSelector]:
    """Returns `(selector_stream, when_selector)` aligned onto `curr_clk`."""
    sel, ws = self.step_selector_stream(step, curr_clk)
    if self.lowered.is_polymorphic_static(sel):
      return sel, ws
    if isinstance(step, ClockStep) and step.delay_offset > 0:
      eff_rst = self._leading_reset_scope(curr_clk)
      orig_sel = self.static_repl.get(step.selector.id, step.selector)
      if self.lowered.is_polymorphic_static(orig_sel):
        base_sel_clk = (
            self._poly_unshift_clk(curr_clk, step.delay_offset) or BASE_CLOCK
        )
      else:
        base_sel_clk = self.known_stream_clock(orig_sel) or BASE_CLOCK
      if eff_rst:
        base_steps = BASE_CLOCK.relative_steps(base_sel_clk) or ()
        sel_clk = Clock(
            steps=(
                PeriodicStep(delay(step.delay_offset), reset_scope=eff_rst),
                *shift_concrete_steps(base_steps, step.delay_offset),
            )
        )
      else:
        sel_clk = base_sel_clk.shift_left(step.delay_offset)
    else:
      sel_clk = self.known_stream_clock(sel)
    if sel_clk is not None and sel_clk != curr_clk:
      if sel_clk.relative_steps(curr_clk) is not None:
        return self.align_stream(sel, sel_clk, curr_clk), ws
      if self.bridge_fn is not None:
        return self.bridge_fn(sel, sel_clk, curr_clk), ws
    return sel, ws

  def periodic_stream(
      self,
      word: PeriodicWord,
      curr_clk: Clock,
      reset_scope: tuple[int, ...] = (),
  ) -> Stream:
    """Returns a polymorphic static or resettable `static_stream` for `word`."""
    if not reset_scope:
      key = (word, (), BASE_CLOCK)
      cached = self.periodic_sel_cache.get(key)
      if cached is None:
        cached = Stream(word.to_static_sequence())
        self.lowered.add_stream(cached)
        self.periodic_sel_cache[key] = cached
      return cached
    key = (word, reset_scope, curr_clk)
    cached = self.periodic_sel_cache.get(key)
    if cached is not None:
      return cached
    src = Stream(word.to_static_sequence())
    self.lowered.add_stream(src)
    resets = self.resolve_reset_streams(reset_scope)
    if curr_clk != BASE_CLOCK and not resets:
      resets = (self.activation_false(curr_clk),)
      arms = self.clock_arms(curr_clk)
    else:
      r_clks: list[Clock] = []
      for rs in resets:
        if self.graph.is_polymorphic_static(rs):
          r_clk = self.clocks.resolve_reset_stream_clock(
              rs, enclosing_clock=curr_clk
          )
          if self.materialize_clock_fn is not None:
            r_clk = self.materialize_clock_fn(r_clk)
          r_clks.append(r_clk)
        else:
          r_clks.append(self.known_stream_clock(rs) or BASE_CLOCK)
      arms = self.clock_arms_with_reset_clocks(curr_clk, r_clks, resets=resets)
    out, _ = emit_static_stream_node(
        self.lowered,
        src,
        resets=resets,
        arms=arms,
    )
    if self.record_clock_fn is not None:
      self.record_clock_fn(out, curr_clk)
    self.periodic_sel_cache[key] = out
    return out

  def clock_arms_with_reset_clocks(
      self,
      clk: Clock,
      reset_clocks: Sequence[Clock],
      *,
      resets: Sequence[Stream] = (),
  ) -> tuple[ArmScope, ...]:
    """Builds `ArmScope`s for `clk` preserving `reset_depth` per reset."""
    base_arms = self.clock_arms(clk)
    if not base_arms or not reset_clocks:
      return base_arms
    steps = BASE_CLOCK.relative_steps(clk) or ()
    return tuple(
        dataclasses.replace(
            arm,
            reset_depth=max(
                (
                    i + 1
                    for i, rc in enumerate(reset_clocks)
                    if (
                        not resets
                        or i >= len(resets)
                        or self.lowered.is_polymorphic_static(resets[i])
                    )
                    and not Clock(steps=steps[: idx + 1]).is_prefix_of(rc)
                ),
                default=0,
            ),
        )
        for idx, arm in enumerate(base_arms)
    )

  def clock_arms(self, clk: Clock) -> tuple[ArmScope, ...]:
    """Builds `ArmScope` chain matching concrete `clk`."""
    if clk.is_base or clk.is_never:
      return ()
    steps = BASE_CLOCK.relative_steps(clk)
    if not steps:
      return ()
    scopes: list[ArmScope] = []
    curr_clk = BASE_CLOCK
    for step in steps:
      key = (curr_clk, step)
      scope = self.scope_cache.get(key)
      if scope is None:
        sel, ws = self.step_selector_stream(step, curr_clk)
        if (
            self.bridge_fn is not None
            and not self.lowered.is_polymorphic_static(sel)
        ):
          sel_clk = self.known_stream_clock(sel)
          if (
              sel_clk is not None
              and sel_clk != curr_clk
              and sel_clk.relative_steps(curr_clk) is None
          ):
            sel = self.bridge_fn(sel, sel_clk, curr_clk)
        scope = ArmScope(cond=sel, selector=ws)
        self.scope_cache[key] = scope
      scopes.append(scope)
      curr_clk = curr_clk.on(step)
    return tuple(scopes)

  def align_stream(
      self,
      src: Stream,
      src_clk: Clock,
      dst_clk: Clock,
  ) -> Stream:
    """Downsamples `src` from `src_clk` to subclock `dst_clk` via `when`."""
    if src_clk == dst_clk or self.lowered.is_polymorphic_static(src):
      return src
    key = (src.id, dst_clk)
    cached = self.align_cache.get(key)
    if cached is not None:
      return cached
    rel_steps = src_clk.relative_steps(dst_clk)
    assert rel_steps is not None, (src_clk, dst_clk)
    curr = src
    curr_clk = src_clk
    for step in rel_steps:
      sel, ws = self.aligned_step_selector(step, curr_clk)
      with CapturedEnv(arms=self.clock_arms(curr_clk)).restore():
        curr = emit_when(sel, curr, ws)
      curr_clk = curr_clk.on(step)
      if self.record_clock_fn is not None:
        self.record_clock_fn(curr, curr_clk)
      self.align_cache[(src.id, curr_clk)] = curr
    return curr

  def fold_steps_bottom_up(
      self,
      start_clk: Clock,
      steps: Sequence[ClockStepLike],
      init: Stream | None,
      *,
      inactive_value: Any,
      mark_bool_merge: bool = False,
  ) -> Stream:
    """Folds `steps` bottom-up from `start_clk` via `emit_mux_step`."""
    prefixes: list[Clock] = [start_clk]
    for st in steps[:-1]:
      prefixes.append(prefixes[-1].on(st))
    curr = init
    for p_clk, st in reversed(list(zip(prefixes, steps))):
      sel, ws = self.aligned_step_selector(st, p_clk)
      with CapturedEnv(arms=self.clock_arms(p_clk)).restore():
        if curr is None:
          curr = when_selector_predicate_stream(sel, ws)
        else:
          curr = emit_mux_step(sel, ws, curr, inactive_value)
          if mark_bool_merge:
            self.lowered.mark_lifted_bool_merge(curr)
    assert curr is not None
    return curr

  def activation_false(self, clk: Clock) -> Stream:
    """Returns a constant `False` activation carrier stream on `clk`."""
    if clk == BASE_CLOCK:
      return self.get_base_false()
    cached = self.act_cache.get(clk)
    if cached is not None:
      return cached
    out = self.align_stream(self.get_base_false(), BASE_CLOCK, clk)
    self.act_cache[clk] = out
    return out


def _order_unifier_phases(
    unifiers: Sequence[StreamUnifier],
    ctx: ClockContext,
    clocks: ClockAnalysis,
) -> list[tuple[StreamUnifier, bool]]:
  """Topologically orders `(unifier, is_vsup)` emission phases across chains."""
  by_sym_uid: dict[int, tuple[int, bool]] = {}
  for idx, u in enumerate(unifiers):
    u_sup, v_sup = _unifier_sup_pair(u)
    by_sym_uid[u_sup.uid] = (idx, False)
    by_sym_uid[v_sup.uid] = (idx, True)
  stream_by_id = {s.id: s for s in clocks.graph.streams}
  visited: set[tuple[int, bool]] = set()
  ordered: list[tuple[StreamUnifier, bool]] = []

  def visit(key: tuple[int, bool]) -> None:
    if key in visited:
      return
    visited.add(key)
    idx, is_vsup = key
    u = unifiers[idx]
    seen_streams: set[int] = set()

    def visit_step(st: Any) -> None:
      if isinstance(st, ClockSymStep):
        dep = by_sym_uid.get(st.uid)
        if dep is not None and dep != key:
          visit(dep)
        return
      sel = getattr(st, 'selector', None)
      if (
          sel is not None
          and sel.id not in seen_streams
          and clocks.graph.has_stream(sel)
      ):
        seen_streams.add(sel.id)
        s_clk = clocks.stream_clock(sel)
        for sub in (*s_clk.left_steps, *s_clk.steps):
          visit_step(sub)
      if isinstance(st, PeriodicStep):
        for rid in st.reset_scope:
          if rid not in seen_streams and rid in stream_by_id:
            seen_streams.add(rid)
            r_clk = clocks.stream_clock(stream_by_id[rid])
            for sub in (*r_clk.left_steps, *r_clk.steps):
              visit_step(sub)

    if not is_vsup:
      sp = ctx.apply(DepSpine((*u.parent_prefix, u.base_var)))
      for part in sp.parts:
        visit_step(part)
    else:
      visit((idx, False))
      for st in u.dep_steps:
        visit_step(st)
    ordered.append((u, is_vsup))

  for idx in range(len(unifiers)):
    visit((idx, False))
    visit((idx, True))
  return ordered


def materialize_unifiers(
    graph: Graph,
    clocks: ClockAnalysis,
    *,
    sym_streams: Mapping[str | ClockSym, Stream] | None = None,
) -> Graph:
  """Materializes `RIGHT_DRAIN`/`LEFT_DRAIN` stream unifiers into Psyre IR.

  Replaces each synthesized `StreamUnifier` in `clocks.unifiers` with its
  concrete 3-equation (4-node) Psyre controller (`usup`, `vsup`, `v_next`),
  instantiates unifier-scoped monomorphic static streams onto their supersampled
  clocks, and inserts `merge`/`when` domain-crossing bridges wherever a stream
  crosses between the two unified domains (`?b >> usup >> U` <->
  `?b >> vsup >> V`).

  Leaves `graph` unchanged (returning it directly when `clocks.unifiers` is
  empty and no user `ClockSym`s need grounding). The returned finalized `Graph`
  passes `check_clocks()` with zero remaining unifiers.

  Args:
    graph: Finalized Psyre `Graph` to materialize.
    clocks: `ClockAnalysis` inferred for `graph`.
    sym_streams: Optional mapping grounding user-defined abstract `ClockSym`s
      (keyed by `ClockSym` or symbol `str` name) to concrete boolean `Stream`s.

  Returns:
    Either `graph` unchanged when no stream unifiers or user `ClockSym`s need
    materialization, or a newly finalized `Graph` with concrete controllers and
    bridges.

  Raises:
    TypeError: If `clocks` is not a `ClockAnalysis`, or `sym_streams` has
      invalid key/value types.
    ValueError: If `clocks` belongs to a different `Graph`, or if an abstract
      `ClockSym` cannot be grounded from `sym_streams`.
  """
  graph.require_finalized()
  validate_clock_analysis(graph, clocks)
  needs_mat = bool(clocks.unifiers) or (
      sym_streams is not None
      and find_unmaterialized_clock_sym(graph, clocks) is not None
  )
  if not needs_mat:
    return graph
  ctx = clocks.clock_context
  if clocks.unifiers and ctx is None:
    raise ValueError('ClockAnalysis has unifiers without a ClockContext.')

  user_sym_by_uid: dict[int, Stream] = {}
  user_sym_by_name: dict[str, Stream] = {}
  if sym_streams is not None:
    for key, val in sym_streams.items():
      if not isinstance(val, Stream):
        raise TypeError(
            f'sym_streams values must be Stream, got {type(val).__name__}.'
        )
      if isinstance(key, ClockSym):
        user_sym_by_uid[key.uid] = val
        user_sym_by_name[key.name] = val
      elif isinstance(key, str):
        user_sym_by_name[key] = val
      else:
        raise TypeError(
            'sym_streams keys must be ClockSym or str, got '
            f'{type(key).__name__}.'
        )

  mat = graph.clone_unfinalized()
  builder = GraphBuilder(graph=mat)
  start_idx = len(mat.nodes)
  orig_cloned = list(mat.nodes)
  cloned_by_orig_id = {
      orig.id: cloned for orig, cloned in zip(graph.nodes, orig_cloned)
  }

  sym_to_stream: dict[int, Stream] = {}
  static_repl: dict[int, Stream] = {}
  mat_stream_clocks: dict[int, Clock] = {}
  poly_reset_cache: dict[tuple[int, Clock], Stream] = {}
  step1_done = False
  resolved_idx = start_idx

  def resolve_sym_stream(step: ClockSymStep) -> Stream:
    s = sym_to_stream.get(step.uid)
    if s is not None:
      return s
    s = user_sym_by_uid.get(step.uid)
    if s is None:
      s = user_sym_by_name.get(step.name)
    if s is not None:
      if not mat.has_stream(s):
        mat.add_stream(s)
        helper.stream_by_id[s.id] = s
      return s
    raise ValueError(
        f'Cannot materialize abstract ClockSym {step.name!r} without a '
        'concrete Stream in sym_streams.'
    )

  def substitute_step(
      step: ClockStepLike, *, lead_k: int = 0
  ) -> ClockStepLike:
    if isinstance(step, ClockSymStep):
      sym_s = resolve_sym_stream(step)
      sym_clk = _known_mat_clk(sym_s)
      if sym_clk is not None:
        sym_lead_k = leading_pure_shift(
            BASE_CLOCK.relative_steps(sym_clk) or (), allow_reset=True
        )
      else:
        sym_lead_k = 0
      return _bool_clock_step(
          sym_s,
          negated=step.negated,
          delay_offset=max(0, lead_k - sym_lead_k),
      )
    if isinstance(step, ClockStep):
      rep = static_repl.get(step.selector.id)
      if rep is not None:
        return dataclasses.replace(
            step,
            selector=rep,
            selector_label=rep.name or step.selector_label,
            shifted_selector=None,
        )
      if (
          step.shifted_selector is not None
          and step.shifted_selector.id in static_repl
      ):
        return dataclasses.replace(
            step, shifted_selector=static_repl[step.shifted_selector.id]
        )
      return step
    if (
        isinstance(step, PeriodicStep)
        and step.selector is not None
        and step.selector.id in static_repl
    ):
      return dataclasses.replace(step, selector=static_repl[step.selector.id])
    return step

  def materialize_clock(clk: Clock) -> Clock:
    if clk.is_base or clk.is_never:
      return clk
    # Ground any unbound top-level polymorphic clock variable (`?b`) to `base`.
    raw_steps: list[ClockStepLike] = []
    if (lp := clk.leading_periodic) is not None:
      raw_steps.append(PeriodicStep(lp))
    raw_steps.extend(clk.left_steps)
    raw_steps.extend(clk.steps)
    lead_k = leading_pure_shift(raw_steps, allow_reset=True)
    return Clock(
        steps=tuple(substitute_step(st, lead_k=lead_k) for st in raw_steps)
    )

  def materialize_spine(sp: DepSpine) -> Clock:
    assert ctx is not None
    applied = ctx.apply(sp)
    if applied.is_never:
      return NEVER_CLOCK
    if applied.is_base:
      return BASE_CLOCK
    lead_k = leading_pure_shift(applied.parts, allow_reset=True)
    steps: list[ClockStepLike] = []
    for part in applied.parts:
      if isinstance(part, VarRef):
        # Ground unbound polymorphic root variable (`?b`) to `base`.
        continue
      steps.append(substitute_step(part, lead_k=lead_k))
    return Clock(steps=tuple(steps))

  def _known_mat_clk(s: Stream) -> Clock | None:
    if s.id in mat_stream_clocks:
      return mat_stream_clocks[s.id]
    if graph.has_stream(s) and not graph.is_polymorphic_static(s):
      return materialize_clock(clocks.stream_clock(s))
    return None

  helper = _LoweringHelper(
      graph,
      mat,
      clocks,
      stream_clock_fn=_known_mat_clk,
      static_repl=static_repl,
      materialize_clock_fn=materialize_clock,
      record_clock_fn=lambda s, c: mat_stream_clocks.setdefault(s.id, c),
  )

  def ensure_static_on_clock(src: Stream, target_clk: Clock) -> Stream:
    if src.id in static_repl:
      return static_repl[src.id]
    if target_clk == BASE_CLOCK:
      return src
    act = helper.activation_false(target_clk)
    out, _ = emit_static_stream_node(
        mat,
        src,
        resets=(act,),
        arms=helper.clock_arms(target_clk),
        name=f'static_stream({src.name})' if src.name else 'static_stream',
    )
    for s_name in graph.stream_names(src):
      mat.add_stream_name(out, s_name)
    static_repl[src.id] = out
    mat_stream_clocks[out.id] = target_clk
    return out

  def _sym_is_ready(st: ClockSymStep) -> bool:
    return (
        st.uid in sym_to_stream
        or st.uid in user_sym_by_uid
        or st.name in user_sym_by_name
    )

  def materialize_ready_statics(target_uids: set[int] | None) -> None:
    """Materializes monomorphic static streams whose clock symbols are ready."""
    for s in graph.streams:
      if (
          not s.static
          or graph.producer(s) is not None
          or graph.is_polymorphic_static(s)
          or s.id in static_repl
      ):
        continue
      raw_clk = clocks.stream_clock(s)
      syms = [
          st
          for st in (*raw_clk.left_steps, *raw_clk.steps)
          if isinstance(st, ClockSymStep)
      ]
      if not syms:
        continue
      if (
          target_uids is None or any(st.uid in target_uids for st in syms)
      ) and all(_sym_is_ready(st) for st in syms):
        ensure_static_on_clock(s, materialize_clock(raw_clk))

  def build_dep_predicate(
      dep_steps: Sequence[ClockStepLike], domain_clk: Clock
  ) -> Stream:
    """Synthesizes a boolean predicate on `domain_clk` for `dep_steps`."""
    mat_steps = [substitute_step(st) for st in dep_steps]
    return helper.fold_steps_bottom_up(
        domain_clk,
        mat_steps,
        None,
        inactive_value=False,
        mark_bool_merge=True,
    )

  bridge_cache: dict[tuple[int, Clock], Stream] = {}

  def bridge_stream(src: Stream, src_clk: Clock, dst_clk: Clock) -> Stream:
    """Bridges `src` from `src_clk` to unified `dst_clk` via `merge`/`when`."""
    nonlocal resolved_idx
    if src_clk == dst_clk:
      return src
    key = (src.id, dst_clk)
    cached = bridge_cache.get(key)
    if cached is not None:
      return cached
    if step1_done and resolved_idx < len(mat.nodes):
      resolved_idx = builder.resolve_pending_nodes(resolved_idx, resolve_stream)
    prod = mat.producer(src)
    if (
        prod is not None
        and prod.is_stream_op('__invert__')
        and len(prod.inputs) == 1
        and _known_mat_clk(prod.inputs[0]) == src_clk
    ):
      inner = bridge_stream(prod.inputs[0], src_clk, dst_clk)
      with CapturedEnv(arms=helper.clock_arms(dst_clk)).restore():
        bridged = ~inner
      mat_stream_clocks[bridged.id] = dst_clk
      bridge_cache[key] = bridged
      return bridged
    src_steps = BASE_CLOCK.relative_steps(src_clk) or ()
    dst_steps = BASE_CLOCK.relative_steps(dst_clk) or ()
    lcp = lcp_len(src_steps, dst_steps)
    lcp_clk = Clock(steps=src_steps[:lcp])
    lift_steps = src_steps[lcp:]
    if lift_steps:
      filler = False if mat.is_bool_stream(src) else None
      lifted = helper.fold_steps_bottom_up(
          lcp_clk,
          lift_steps,
          src,
          inactive_value=filler,
          mark_bool_merge=False,
      )
    else:
      lifted = src
    mat_stream_clocks[lifted.id] = lcp_clk
    bridged = helper.align_stream(lifted, lcp_clk, dst_clk)
    mat_stream_clocks[bridged.id] = dst_clk
    bridge_cache[key] = bridged
    return bridged

  helper.bridge_fn = bridge_stream

  phase_order = (
      _order_unifier_phases(clocks.unifiers, ctx, clocks)
      if clocks.unifiers and ctx is not None
      else []
  )

  token = active_builder.set(builder)
  try:
    with CapturedEnv().restore():
      # Step 1: emit `(u, False)` (Moore `usup = fby(v_0, ...)`) and
      # `(u, True)` (`u_pred`, `vsup`, `v_next`) in fine-grained topological
      # order so arbitrarily chained or nested unifiers decouple cleanly.
      ctrl_state: dict[
          int, tuple[Clock, ClockSymStep, ClockSymStep, Stream, list[Stream]]
      ] = {}
      unifier_clock_pairs: list[tuple[Clock, Clock]] = []
      for u, is_vsup in phase_order:
        if not is_vsup:
          parent_clk = materialize_spine(
              DepSpine((*u.parent_prefix, u.base_var))
          )
          u_sup_sym, v_sup_sym = _unifier_sup_pair(u)
          ctrl_resets = (
              (helper.activation_false(parent_clk),)
              if parent_clk != BASE_CLOCK
              else ()
          )
          v_0 = u.periodic_word.value_at(0)
          v_next_ref: list[Stream] = []
          with CapturedEnv(
              arms=helper.clock_arms(parent_clk), resets=ctrl_resets
          ).restore():
            usup = fby(v_0, _make_holder_thunk(v_next_ref))
          usup.name = u_sup_sym.name
          mat_stream_clocks[usup.id] = parent_clk
          sym_to_stream[u_sup_sym.uid] = usup
          ctrl_state[id(u)] = (
              parent_clk,
              u_sup_sym,
              v_sup_sym,
              usup,
              v_next_ref,
          )
        else:
          parent_clk, u_sup_sym, v_sup_sym, usup, v_next_ref = ctrl_state[id(u)]
          materialize_ready_statics(set(sym_to_stream))
          u_domain_clk = parent_clk.on(_bool_clock_step(usup))
          u_pred = build_dep_predicate(u.dep_steps, u_domain_clk)
          # Keep `v_tail` polymorphic static outside any reset context so
          # `merge(vsup, v_tail, ...)` instantiates it cleanly on `clock(vsup)`.
          v_tail = Stream(_drop_first_bit(u.periodic_word).to_static_sequence())
          with CapturedEnv(arms=helper.clock_arms(parent_clk)).restore():
            vsup = merge(usup, u_pred, Stream(True))
            vsup.name = v_sup_sym.name
            mat_stream_clocks[vsup.id] = parent_clk
            sym_to_stream[v_sup_sym.uid] = vsup
            v_next = merge(vsup, v_tail, whennot(vsup, usup))
            v_next_ref.append(v_next)
          u_mat = u_domain_clk
          for st in u.dep_steps:
            u_mat = u_mat.on(substitute_step(st))
          v_mat = parent_clk.on(_bool_clock_step(vsup)).on(
              PeriodicStep(u.periodic_word)
          )
          unifier_clock_pairs.append((u_mat, v_mat))

      # Resolve Step-1 controller nodes before Step 3 so `mat.is_bool_stream`
      # recognizes `usup`/`vsup` boolean outputs during bridging.
      resolved_idx = builder.resolve_pending_nodes(resolved_idx, resolve_stream)
      step1_done = True

      # Step 2: Materialize any remaining monomorphic static streams whose
      # solved clocks reference unifier or user `ClockSym` symbols.
      materialize_ready_statics(None)

      # Step 3: Rewire original nodes (static replacements + cross-domain
      # bridges + remapped arm selectors and abstract buffer `to=` targets).
      def _resolve_actual_step(
          base_mat: Clock,
          prod: Node,
          sel: Stream,
          ws: WhenSelector | None,
          op: str,
          *,
          use_mat: bool = False,
      ) -> Clock:
        base_steps = BASE_CLOCK.relative_steps(base_mat) or ()
        if use_mat:
          def _can_unwrap_mat_when(w_nd: Node) -> bool:
            payload = w_nd.inputs[1]
            if (
                mat.is_polymorphic_static(payload)
                and not payload.is_one_periodic
            ):
              return False
            w_clk = _known_mat_clk(w_nd.output)
            return w_clk is not None and w_clk.is_prefix_of(base_mat)

          def _can_unwrap_mat_node(m_nd: Node) -> bool:
            m_clk = _known_mat_clk(m_nd.output)
            return m_clk is not None and m_clk.is_prefix_of(base_mat)

          step = resolve_clock_selector(
              mat,
              sel,
              ws,
              lambda s: s.name or f'S_{s.id}',
              op=op,
              can_unwrap_when=_can_unwrap_mat_when,
              can_unwrap_node=_can_unwrap_mat_node,
              base_steps=base_steps,
          )
          return base_mat if step is None else base_mat.on(step)

        def _can_unwrap_when(w_nd: Node) -> bool:
          payload = w_nd.inputs[1]
          if (
              graph.is_polymorphic_static(payload)
              and not payload.is_one_periodic
          ):
            return False
          return clocks.stream_clock(w_nd.output).is_prefix_of(
              clocks.node_clock(prod)
          )

        def _can_unwrap_poly(sel_cand: Stream, cand_prod: Node) -> bool:
          if (
              not graph.is_polymorphic_static(sel_cand)
              or sel_cand.is_one_periodic
          ):
            return True
          return clocks.node_clock(cand_prod) == clocks.node_clock(prod)

        step = resolve_clock_selector(
            graph,
            sel,
            ws,
            lambda s: s.name or f'S_{s.id}',
            op=op,
            can_unwrap_when=_can_unwrap_when,
            can_unwrap_poly=_can_unwrap_poly,
            base_steps=base_steps,
        )
        if step is None:
          return base_mat
        return base_mat.on(substitute_step(step))

      def actual_stream_clock(
          stream: Stream, *, post_bridge: bool = False
      ) -> Clock:
        """Returns the true materialized production clock of `stream`."""
        s = graph.resolve_stream(stream)
        prod = graph.producer(s)
        if (
            prod is not None
            and prod.is_primitive('when', 'whennot')
            and len(prod.inputs) >= 2
        ):
          p_mat = materialize_clock(clocks.node_clock(prod))
          ws = (
              WhenSelector(is_boolean=True, negated=True)
              if prod.op == 'whennot'
              else prod.kwargs.get('selector')
          )
          sel_in = prod.inputs[0]
          use_mat = False
          if post_bridge:
            c_sel = cloned_by_orig_id[prod.id].inputs[0]
            if c_sel is not sel_in and c_sel is not static_repl.get(sel_in.id):
              sel_in = c_sel
              use_mat = True
          return _resolve_actual_step(
              p_mat, prod, sel_in, ws, prod.op, use_mat=use_mat
          )
        if (
            prod is not None
            and prod.is_primitive('buffer')
            and not prod.is_abstract_buffer()
            and len(prod.inputs) >= 3
        ):
          o_p = prod.inputs[2]
          o_p_mat = (
              materialize_clock(clocks.node_clock(prod))
              if graph.is_polymorphic_static(o_p)
              else actual_stream_clock(o_p, post_bridge=post_bridge)
          )
          sel_in = o_p
          use_mat = False
          if post_bridge:
            c_op = cloned_by_orig_id[prod.id].inputs[2]
            if c_op is not o_p and c_op is not static_repl.get(o_p.id):
              sel_in = c_op
              use_mat = True
          return _resolve_actual_step(
              o_p_mat,
              prod,
              sel_in,
              WhenSelector(is_boolean=True),
              'buffer',
              use_mat=use_mat,
          )
        if prod is not None and prod.is_primitive('shift_reg'):
          stages = int(prod.kwargs.get('stages', 1))
          if stages == 0:
            return materialize_clock(clocks.node_clock(prod))
          rst_scope = node_reset_scope(graph, prod)
          if prod.arms:
            return materialize_clock(clocks.node_clock(prod)).on(
                PeriodicStep(delay(stages), reset_scope=rst_scope)
            )
          in_s = prod.inputs[0]
          in_mat = (
              BASE_CLOCK
              if graph.is_polymorphic_static(in_s)
              else actual_stream_clock(in_s, post_bridge=post_bridge)
          )
          in_steps = BASE_CLOCK.relative_steps(in_mat) or ()
          return Clock(
              steps=(
                  PeriodicStep(delay(stages), reset_scope=rst_scope),
                  *shift_concrete_steps(in_steps, stages),
              )
          )
        return materialize_clock(clocks.stream_clock(s))

      def _shift_clock_with_rst(
          clk: Clock, k: int, rst: tuple[int, ...]
      ) -> Clock:
        if k <= 0:
          return clk
        c_steps = BASE_CLOCK.relative_steps(clk) or ()
        return Clock(
            steps=(
                PeriodicStep(delay(k), reset_scope=rst),
                *shift_concrete_steps(c_steps, k),
            )
        )

      def _find_reset_bridge_target(
          r_mat: Clock, n_mat: Clock
      ) -> Clock | None:
        """BFS over unifier pairs (and shifted copies) to align `r_mat`."""
        if not unifier_clock_pairs:
          return None
        max_depth = len(unifier_clock_pairs) + 1
        queue: collections.deque[tuple[Clock, int]] = collections.deque(
            [(r_mat, 0)]
        )
        seen: set[Clock] = {r_mat}
        while queue:
          cur_clk, depth = queue.popleft()
          if depth >= max_depth:
            continue
          cur_steps = BASE_CLOCK.relative_steps(cur_clk) or ()
          cur_k = leading_pure_shift(cur_steps, allow_reset=True)
          cur_rst = (
              cur_steps[0].reset_scope
              if cur_k > 0 and isinstance(cur_steps[0], PeriodicStep)
              else ()
          )
          for u_mat, v_mat in unifier_clock_pairs:
            candidates = [(u_mat, v_mat), (v_mat, u_mat)]
            if cur_k > 0:
              u_sh = _shift_clock_with_rst(u_mat, cur_k, cur_rst)
              v_sh = _shift_clock_with_rst(v_mat, cur_k, cur_rst)
              candidates.extend(((u_sh, v_sh), (v_sh, u_sh)))
            for src_dom, dst_dom in candidates:
              rel = src_dom.relative_steps(cur_clk)
              if rel is None:
                continue
              rew = dst_dom
              for st in rel:
                rew = rew.on(st)
              if rew.is_prefix_of(n_mat):
                return rew
              if rew not in seen:
                seen.add(rew)
                queue.append((rew, depth + 1))
        return None

      for orig_node, cloned_node in zip(graph.nodes, orig_cloned):
        new_inputs = list(cloned_node.inputs)
        changed = False
        plan = (
            clocks.buffer_plan(orig_node)
            if orig_node.is_abstract_buffer()
            else None
        )
        for idx, orig_in in enumerate(orig_node.inputs):
          cur_in = new_inputs[idx]
          if cur_in.id in static_repl:
            cur_in = static_repl[cur_in.id]
            new_inputs[idx] = cur_in
            changed = True
          if graph.is_polymorphic_static(orig_in):
            continue
          s_mat = actual_stream_clock(orig_in)
          exp_raw = (
              plan.in_clock
              if (plan is not None and idx == 0)
              else clocks.input_clock(orig_node, idx)
          )
          exp_mat = materialize_clock(exp_raw)
          if s_mat != exp_mat:
            if orig_node.is_primitive('current') and idx == 1:
              n_mat = materialize_clock(clocks.node_clock(orig_node))
              if not n_mat.is_prefix_of(s_mat):
                new_inputs[idx] = bridge_stream(cur_in, s_mat, exp_mat)
                changed = True
            elif plan is not None and idx == 0:
              new_inputs[idx] = bridge_stream(cur_in, s_mat, exp_mat)
              changed = True
            elif (
                not s_mat.is_prefix_of(exp_mat)
                and not exp_mat.is_prefix_of(s_mat)
            ):
              new_inputs[idx] = bridge_stream(cur_in, s_mat, exp_mat)
              changed = True

        new_resets = list(cloned_node.resets)
        if orig_node.is_stateful and orig_node.resets:
          n_mat = materialize_clock(clocks.node_clock(orig_node))
          for r_idx, orig_r in enumerate(orig_node.resets):
            cur_r = new_resets[r_idx]
            if cur_r.id in static_repl:
              cur_r = static_repl[cur_r.id]
              new_resets[r_idx] = cur_r
              changed = True
            if graph.is_polymorphic_static(orig_r):
              if not orig_r.is_one_periodic:
                r_mat = materialize_clock(clocks.reset_clock(orig_node, r_idx))
                if r_mat != BASE_CLOCK and not r_mat.is_never:
                  r_arms = orig_node.arms_at_reset(r_idx)
                  if not r_arms:
                    arms_mat = BASE_CLOCK
                  elif len(r_arms) < len(orig_node.arms):
                    arms_mat = materialize_clock(
                        clocks.arm_prefix_clocks(orig_node)[len(r_arms)]
                    )
                  else:
                    arms_mat = materialize_clock(
                        clocks.arms_clock(orig_node) or BASE_CLOCK
                    )
                  if arms_mat != r_mat:
                    pr_key = (orig_r.id, r_mat)
                    mat_r = poly_reset_cache.get(pr_key)
                    if mat_r is None:
                      mat_r, _ = emit_static_stream_node(
                          mat,
                          orig_r,
                          resets=(helper.activation_false(r_mat),),
                          arms=helper.clock_arms(r_mat),
                      )
                      mat_stream_clocks[mat_r.id] = r_mat
                      poly_reset_cache[pr_key] = mat_r
                    new_resets[r_idx] = mat_r
                    changed = True
              continue
            r_mat = actual_stream_clock(orig_r)
            if not r_mat.is_prefix_of(n_mat):
              target_r = _find_reset_bridge_target(r_mat, n_mat)
              if target_r is not None:
                new_resets[r_idx] = bridge_stream(cur_r, r_mat, target_r)
                changed = True
        elif orig_node.is_stateful and not orig_node.is_abstract_buffer():
          n_mat = materialize_clock(clocks.node_clock(orig_node))
          if n_mat != BASE_CLOCK and not n_mat.is_never:
            new_resets = [helper.activation_false(n_mat)]
            changed = True

        if changed:
          mat.rewire_node(
              cloned_node,
              inputs=tuple(new_inputs),
              resets=tuple(new_resets),
          )
        if cloned_node.arms:
          prefix_clks = clocks.arm_prefix_clocks(orig_node)
          updated_arms: list[ArmScope] = []
          for arm, pfx_clk in zip(cloned_node.arms, prefix_clks):
            cond = arm.cond
            if isinstance(cond, Stream):
              orig_cond = cond
              if cond.id in static_repl:
                cond = static_repl[cond.id]
              if not graph.is_polymorphic_static(orig_cond):
                c_mat = actual_stream_clock(orig_cond)
                pfx_mat = materialize_clock(pfx_clk)
                if c_mat != pfx_mat:
                  if c_mat.relative_steps(pfx_mat) is not None:
                    cond = helper.align_stream(cond, c_mat, pfx_mat)
                  else:
                    cond = bridge_stream(cond, c_mat, pfx_mat)
            updated_arms.append(
                dataclasses.replace(arm, cond=cond)
                if cond is not arm.cond
                else arm
            )
          cloned_node.arms = tuple(updated_arms)
        if orig_node.is_abstract_buffer() and 'to' in cloned_node.kwargs:
          out_mat = materialize_clock(clocks.stream_clock(orig_node.output))
          cloned_node.kwargs['to'] = as_clock_expr(out_mat)

      # Remap graph output and stream aliases for materialized static streams.
      if static_repl:
        mat.alias_streams(static_repl, source_graph=graph)

      # Resolve newly emitted bridges before Step 4 inspects `mat`.
      resolved_idx = builder.resolve_pending_nodes(resolved_idx, resolve_stream)

      def _materialize_clock_expr(expr: ClockExpr) -> ClockExpr:
        if isinstance(expr, ClockVar):
          if ctx is not None and expr.uid in ctx.bindings:
            return as_clock_expr(materialize_spine(ctx.bindings[expr.uid]))
          return BASE_CLOCK_EXPR
        if isinstance(expr, ClockSym):
          return as_clock_expr(
              _bool_clock_step(
                  resolve_sym_stream(ClockSymStep(expr.name, expr.uid))
              )
          )
        if isinstance(expr, StreamClockRef):
          return as_clock_expr(
              actual_stream_clock(expr.stream, post_bridge=True)
          )
        if isinstance(expr, StreamStepExpr):
          if isinstance(expr.selector, Stream):
            rs = graph.resolve_stream(expr.selector)
            if rs.id in static_repl:
              return StreamStepExpr(
                  static_repl[rs.id],
                  expr.values,
                  negated=expr.negated,
                  is_boolean=expr.is_boolean,
                  delay_offset=expr.delay_offset,
                  absolute_offset=expr.absolute_offset,
              )
          return expr
        if isinstance(expr, ChainClockExpr):
          return chain_clocks(
              *(_materialize_clock_expr(part) for part in expr.parts)
          )
        return expr

      # Step 4: Replace already-discharged annotations/constraints with
      # concrete materialized stream clocks and assumed exclusivity so
      # `check_clocks(mat)` succeeds with zero unifiers.
      new_anns: list[ClockAnnotation] = []
      seen_ann_streams: set[int] = set()
      for ann in graph.clock_annotations:
        if ann.check_only:
          continue
        s = graph.resolve_stream(ann.stream)
        if s.id in static_repl or s.id in seen_ann_streams:
          continue
        if graph.is_polymorphic_static(s):
          continue
        s_mat = actual_stream_clock(s, post_bridge=True)
        remapped_rsts = tuple(static_repl.get(r.id, r) for r in ann.resets)
        new_anns.append(
            ClockAnnotation(
                stream=s,
                expr=as_clock_expr(s_mat),
                resets=remapped_rsts,
                scope_depth=ann.scope_depth,
                check_only=False,
            )
        )
        seen_ann_streams.add(s.id)

      new_cons: list[ClockConstraint] = []
      for con in graph.clock_constraints:
        if isinstance(con, ClockEqConstraint):
          for raw_s in (
              *iter_clock_expr_streams(con.lhs),
              *iter_clock_expr_streams(con.rhs),
          ):
            rs = graph.resolve_stream(raw_s)
            if (
                graph.producer(rs) is None
                and not graph.is_polymorphic_static(rs)
                and rs.id not in static_repl
                and rs.id not in seen_ann_streams
            ):
              s_mat = actual_stream_clock(rs, post_bridge=True)
              if s_mat != BASE_CLOCK:
                remapped_rsts = tuple(
                    static_repl.get(r.id, r) for r in con.resets
                )
                new_anns.append(
                    ClockAnnotation(
                        stream=rs,
                        expr=as_clock_expr(s_mat),
                        resets=remapped_rsts,
                        scope_depth=con.scope_depth,
                        check_only=False,
                    )
                )
                seen_ann_streams.add(rs.id)
        elif isinstance(con, ExclusiveConstraint) and con.assumed:
          mat_clks = tuple(_materialize_clock_expr(c) for c in con.clocks)
          if len(set(mat_clks)) == len(mat_clks) and not all(
              c == BASE_CLOCK_EXPR for c in mat_clks
          ):
            remapped_rsts = tuple(static_repl.get(r.id, r) for r in con.resets)
            new_cons.append(
                ExclusiveConstraint(
                    clocks=mat_clks,
                    resets=remapped_rsts,
                    scope_depth=con.scope_depth,
                    assumed=True,
                )
            )
      mat.replace_clock_metadata(new_anns, new_cons)

      builder.resolve_pending_nodes(resolved_idx, resolve_stream)
      for nd in mat.nodes[start_idx:]:
        nd.is_lowered_synth = True
      mat.mark_finalized()
  finally:
    active_builder.reset(token)
  return mat


def lower_buffers(
    graph: Graph,
    clocks: ClockAnalysis,
    *,
    sym_streams: Mapping[str | ClockSym, Stream] | None = None,
) -> Graph:
  """Lowers abstract clock-adapting `buffer(...)` nodes into concrete Psyre IR.

  If `clocks.unifiers` is non-empty (or `sym_streams` grounds user `ClockSym`s),
  first runs `materialize_unifiers()` and re-checks clocks so all concrete
  buffer plans are grounded on concrete streams. Then replaces every abstract
  `buffer` node according to `clocks.buffer_plan(node)`:

  * `'wire'` -> removes the buffer node and aliases its output to its input
    (or emits a `static_stream` when adapting a polymorphic static stream onto
    a strict subclock).
  * `'shift_reg'` -> rewrites into a concrete `shift_reg(in_s, stages=k)` node.
  * `'fifo'` -> rewrites into a concrete 3-arg
    `buffer(in_s, i_p, o_p, size=L, ordering=...)` node with synthesized
    periodic/shifted predicate streams `i_p` and `o_p`.

  Leaves `graph` unmodified, returning it directly when no abstract `buffer`
  nodes, unifiers, or user `ClockSym`s need lowering.

  Args:
    graph: Finalized Psyre `Graph` to lower.
    clocks: `ClockAnalysis` inferred for `graph`.
    sym_streams: Optional mapping grounding abstract `ClockSym`s if
      `materialize_unifiers()` is invoked.

  Returns:
    Finalized `Graph` containing zero abstract `buffer` nodes and zero
    unmaterialized stream unifiers.

  Raises:
    TypeError: If `clocks` is not a `ClockAnalysis`, or `sym_streams` has
      invalid key/value types.
    ValueError: If `clocks` belongs to a different `Graph`, or if an abstract
      `ClockSym` cannot be grounded from `sym_streams`.
  """
  graph.require_finalized()
  validate_clock_analysis(graph, clocks)
  if clocks.unifiers or (
      sym_streams is not None
      and find_unmaterialized_clock_sym(graph, clocks) is not None
  ):
    graph = materialize_unifiers(graph, clocks, sym_streams=sym_streams)
    clocks = check_clocks(graph)

  abstract_ids = {n.id for n in graph.nodes if n.is_abstract_buffer()}
  if not abstract_ids:
    return graph

  timing = graph.timing or Timing.SYNC
  domain = graph.domain or Domain.KAHN
  lowered = graph.clone_unfinalized()
  builder = GraphBuilder(graph=lowered)
  start_idx = len(lowered.nodes)
  orig_cloned = list(lowered.nodes)
  helper = _LoweringHelper(graph, lowered, clocks)

  conc_buf_step = get_primitive_step_func(timing, 'buffer', domain)
  conc_sr_step = get_primitive_step_func(timing, 'shift_reg', domain)

  def _resolve_pred_on(
      target_clk: Clock,
      base_clk: Clock,
      full_clk: Clock,
  ) -> Stream | None:
    """Builds a named-step predicate on `target_clk` when `full_clk` has one."""
    rel = target_clk.relative_steps(full_clk)
    if (
        rel
        and any(isinstance(st, ClockStep) for st in rel)
        and all(
            not isinstance(st, ClockStep)
            or st.delay_offset == 0
            or not lowered.is_polymorphic_static(st.selector)
            or base_clk == BASE_CLOCK
            for st in rel
        )
    ):
      return helper.fold_steps_bottom_up(
          target_clk, rel, None, inactive_value=False, mark_bool_merge=True
      )
    return None

  def make_shifted_pred(
      left_k: int,
      base_clk: Clock,
      full_clk: Clock,
      word: PeriodicWord,
      reset_scope: tuple[int, ...],
  ) -> Stream:
    """Synthesizes a `BASE_CLOCK` predicate for `fk >> base >> word`."""
    if left_k > 0:
      lead_clk = (
          Clock(steps=(PeriodicStep(delay(left_k), reset_scope=reset_scope),))
          if reset_scope
          else Clock(left_shift=left_k)
      )
    else:
      lead_clk = BASE_CLOCK

    if base_clk == BASE_CLOCK:
      named = _resolve_pred_on(lead_clk, base_clk, full_clk)
      if named is None:
        return helper.periodic_stream(
            word.prepend_false(left_k), BASE_CLOCK, reset_scope
        )
      pred = named
    else:
      raw_steps = BASE_CLOCK.relative_steps(base_clk)
      assert raw_steps is not None
      eff_steps = shift_concrete_steps(raw_steps, left_k)
      word_clk = lead_clk
      for st in eff_steps:
        word_clk = word_clk.on(st)
      pred = _resolve_pred_on(word_clk, base_clk, full_clk)
      if pred is None:
        pred = helper.periodic_stream(word, word_clk, reset_scope)
      pred = helper.fold_steps_bottom_up(
          lead_clk,
          eff_steps,
          pred,
          inactive_value=False,
          mark_bool_merge=True,
      )

    if left_k > 0:
      lead_sel = helper.periodic_stream(delay(left_k), BASE_CLOCK, reset_scope)
      with CapturedEnv().restore():
        pred = merge(lead_sel, pred, False)
        lowered.mark_lifted_bool_merge(pred)
    return pred

  def _attach_base_arms_and_resets(
      orig_node: Node,
      cloned_node: Node,
      base_clk: Clock,
      *,
      inputs: tuple[Stream, ...] | None = None,
  ) -> None:
    orig_r_clks = [
        ground_polymorphic_clock(clocks.reset_clock(orig_node, i))
        for i in range(len(orig_node.resets))
    ]
    cloned_node.arms = helper.clock_arms_with_reset_clocks(
        base_clk, orig_r_clks, resets=cloned_node.resets
    )
    resets = cloned_node.resets
    if base_clk != BASE_CLOCK and not resets:
      resets = (helper.activation_false(base_clk),)
    if inputs is not None or resets is not cloned_node.resets:
      lowered.rewire_node(
          cloned_node,
          inputs=cloned_node.inputs if inputs is None else inputs,
          resets=resets,
      )

  wire_nodes: list[tuple[Node, Stream]] = []
  token = active_builder.set(builder)
  try:
    with CapturedEnv().restore():
      for orig_node, cloned_node in zip(graph.nodes, orig_cloned):
        if orig_node.id not in abstract_ids:
          continue
        plan = clocks.buffer_plan(orig_node)
        assert plan is not None
        in_s = cloned_node.inputs[0]
        base_clk = ground_polymorphic_clock(plan.base_clock)
        in_clk = ground_polymorphic_clock(plan.in_clock)
        out_clk = ground_polymorphic_clock(plan.out_clock)
        if plan.kind == 'wire':
          if lowered.is_polymorphic_static(in_s) and out_clk != BASE_CLOCK:
            cloned_node.op = 'static_stream'
            cloned_node.step_func = static_stream
            cloned_node.kwargs = {'source': in_s}
            cloned_node.is_stateful = True
            cloned_node.arms = helper.clock_arms(out_clk)
            # Polymorphic static streams created outside `with reset(r):` do
            # not rewind on `r`; anchor strictly with `activation_false`.
            lowered.rewire_node(
                cloned_node,
                inputs=(),
                resets=(helper.activation_false(out_clk),),
            )
          else:
            wire_nodes.append((cloned_node, in_s))
          continue

        if plan.kind == 'shift_reg':
          cloned_node.op = 'shift_reg'
          cloned_node.step_func = conc_sr_step
          cloned_node.kwargs = {'stages': plan.stages}
          cloned_node.is_stateful = True
          if plan.out_left_shift > plan.in_left_shift:
            cloned_node.arms = ()
            if lowered.is_polymorphic_static(in_s) and in_clk != BASE_CLOCK:
              mat_in, _ = emit_static_stream_node(
                  lowered,
                  in_s,
                  resets=(helper.activation_false(in_clk),),
                  arms=helper.clock_arms(in_clk),
              )
              lowered.rewire_node(
                  cloned_node, inputs=(mat_in,), resets=cloned_node.resets
              )
          else:
            _attach_base_arms_and_resets(orig_node, cloned_node, base_clk)
          continue

        # `plan.kind == 'fifo'`: rewrite to concrete 3-arg `buffer`.
        cloned_node.op = 'buffer'
        cloned_node.step_func = conc_buf_step
        cloned_node.kwargs = {'size': plan.size, 'ordering': plan.ordering}
        cloned_node.is_stateful = True
        if plan.in_left_shift == 0 and plan.out_left_shift == 0:
          i_p = _resolve_pred_on(base_clk, base_clk, in_clk)
          if i_p is None:
            i_p = helper.periodic_stream(
                plan.in_word, base_clk, plan.reset_scope
            )
          o_p = _resolve_pred_on(base_clk, base_clk, out_clk)
          if o_p is None:
            o_p = helper.periodic_stream(
                plan.out_word, base_clk, plan.reset_scope
            )
          _attach_base_arms_and_resets(
              orig_node, cloned_node, base_clk, inputs=(in_s, i_p, o_p)
          )
        else:
          i_p = make_shifted_pred(
              plan.in_left_shift,
              base_clk,
              in_clk,
              plan.in_word,
              plan.reset_scope,
          )
          o_p = make_shifted_pred(
              plan.out_left_shift,
              base_clk,
              out_clk,
              plan.out_word,
              plan.reset_scope,
          )
          cloned_node.arms = ()
          lowered.rewire_node(
              cloned_node, inputs=(in_s, i_p, o_p), resets=cloned_node.resets
          )

      builder.resolve_pending_nodes(start_idx, resolve_stream)
      for nd in lowered.nodes[start_idx:]:
        nd.is_lowered_synth = True
      lowered.mark_finalized()
  finally:
    active_builder.reset(token)

  if wire_nodes:
    for wire_node, target_in in wire_nodes:
      lowered.replace_stream(
          wire_node.output, lowered.resolve_stream(target_in)
      )
    wire_ids = {wn.id for wn, _ in wire_nodes}
    lowered.retain_nodes([n for n in lowered.nodes if n.id not in wire_ids])
  return lowered
