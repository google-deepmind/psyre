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
"""Psyre hierarchical state-machine (automaton) context managers.

Lowers hierarchical mode automata with strong (`unless`) and weak (`until`)
guarded transitions and reset vs. history re-entry (`reset=True`/`False`) into
core synchronous dataflow operators (`fby`, `switch`, `merge`, `when`, `reset`):

  * Mode automata and strong/weak transitions: Maraninchi & Rémond, *Mode-
    automata: About modes and states for reactive systems*, ESOP 1998 / *SCP*
    46(3), 2003.
  * Conservative extension with shared `last` memory: Colaço, Pagano & Pouzet,
    *A conservative extension of synchronous data-flow with state machines*,
    EMSOFT 2005.
  * Modular reset compilation: Hamon & Pouzet, PPDP 2000; mechanized compilation
    of automata and resets in Bourke, Brun & Pouzet (POPL 2020) and Bourke,
    Pesin & Pouzet (*ACM TECS*, 2023).
"""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import itertools
import types
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.builder import GraphBuilder
from psyre.common import (
    ArmScope,
    CapturedEnv,
    MergeSelector,
    TagKey,
    UNSET,
    fby,
    ifthenelse,
    is_thunk,
    matches_tag,
    push_arm,
    push_prefix,
    push_reset,
    require_builder,
    switch,
    tag_key,
    when,
)
from psyre.match import (
    ArmRecord,
    BlockContext,
    BlockHandle,
    MatchArm,
    activate_block_context,
    active_block,
    bind_thunk_env,
    finalize_named_outputs,
    last,
    make_arm_selector,
    merge_arm_outputs,
    require_open_arm_context,
    validate_discrete_tag,
    validate_exhaustiveness,
)
from psyre.payload import is_array_object, is_dynamic_leaf
from psyre.static_stream import StaticSequence
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

__all__ = (
    'automaton',
    'last',
    'state',
    'unless',
    'until',
)


@dataclasses.dataclass(slots=True)
class _Transition:
  """Guarded state transition specification (for unless() and until())."""

  cond: Any
  target: Any
  reset: Any
  env: CapturedEnv = dataclasses.field(default_factory=CapturedEnv.capture)
  consumed: bool = False
  owner: BlockContext | None = None


def until(
    cond: Any, target: Any, *, reset: Any = True  # pylint: disable=redefined-outer-name
) -> None:
  """Registers a weak transition evaluated after the current state step."""
  ctx = active_block.get()
  if ctx is None or ctx.kind != 'automaton' or ctx.active_arm is None:
    raise RuntimeError(
        'until() can only be called directly inside a state() block of '
        'automaton() (weak transitions run on the active state clock after '
        'its step; use unless(...) in the state() header for strong '
        'enclosing-clock transitions).'
    )
  ctx.active_arm.weak_transitions.append(
      _Transition(cond=cond, target=target, reset=reset)
  )


def unless(
    cond: Any, target: Any, *, reset: Any = True  # pylint: disable=redefined-outer-name
) -> _Transition:
  """Creates a strong transition clause for `state(tag, unless(...), ...)`."""
  ctx = active_block.get()
  if ctx is None or ctx.kind != 'automaton':
    raise RuntimeError(
        'unless() can only be used in state(tag, unless(...)) inside '
        'automaton().'
    )
  if ctx.active_arm is not None:
    raise RuntimeError(
        'unless() cannot be called inside a state() body; pass unless(...) '
        'directly to state(tag, unless(...)) because strong transitions are '
        'evaluated on the enclosing clock before the state body runs.'
    )
  clause = _Transition(cond=cond, target=target, reset=reset, owner=ctx)
  ctx.unconsumed_unless.append(clause)
  return clause


def _validate_tag_in_arms(
    target_tag: Any,
    arms: Sequence[MatchArm],
    *,
    role: str = 'Transition target',
) -> None:
  """Validates that a discrete state tag matches at least one arm."""
  if is_dynamic_leaf(target_tag):
    return
  if any(matches_tag(target_tag, arm.values[0]) for arm in arms):
    return
  raise ValueError(
      f'{role} {target_tag!r} does not match any state in automaton().'
  )


def _static_const_value(val: Any) -> tuple[bool, Any]:
  """Returns (True, scalar) if val is a static constant, else (False, None)."""
  if is_thunk(val):
    return False, None
  if isinstance(val, Stream):
    return (True, val.const_value) if val.is_one_periodic else (False, None)
  spec = StaticSequence.from_value(val)
  return (True, spec.const_value) if spec.is_one_periodic else (False, None)


def _scalar_bool(val: Any, role: str) -> bool:
  """Converts a scalar constant to `bool`, rejecting array objects."""
  if is_array_object(val):
    raise TypeError(
        f'automaton() {role} must be a scalar truth value, got '
        f'{type(val).__name__}.'
    )
  return bool(val)


def _is_static_false(val: Any) -> bool:
  """Returns True when val is a statically constant, falsy reset."""
  is_const, c_val = _static_const_value(val)
  return is_const and not _scalar_bool(c_val, 'reset')


def _select_transition_value(
    cond: Any,
    then_val: Any,
    else_val: Any,
    *,
    is_reset: bool = False,
) -> Any:
  """Selects between then_val and else_val under cond with constant folding."""
  if then_val is else_val:
    return then_val
  t_const, t_val = _static_const_value(then_val)
  e_const, e_val = _static_const_value(else_val)
  if t_const and e_const:
    if matches_tag(t_val, e_val):
      return then_val
    if is_reset:
      t_b = _scalar_bool(t_val, 'reset')
      e_b = _scalar_bool(e_val, 'reset')
      if t_b == e_b:
        return t_b
      if (
          isinstance(cond, Stream)
          and (curr_builder := GraphBuilder.current()) is not None
          and curr_builder.is_bool_stream(cond)
      ):
        return cond if t_b else ~cond
  return ifthenelse(cond, then_val, else_val)


def _bind_transition_value(val: Any, env: CapturedEnv) -> Any:
  """Binds a transition target/reset to `env` so `reset(...)` scopes apply."""
  if is_thunk(val):
    return bind_thunk_env(val, env)
  if isinstance(val, Stream) or not env.resets:
    return val
  is_const, _ = _static_const_value(val)
  if is_const:
    # Keep 1-periodic constants raw so `_is_static_false` can fold them.
    return val
  # Non-1-periodic literals (e.g. `[False, True, False]`) must be wrapped inside
  # `env.restore()` so enclosing `with reset(r):` scopes make them resettable.
  with env.restore():
    return Stream(val)


def _static_target_key(val: Any) -> TagKey | None:
  """Returns hashable `TagKey` for a static transition target, or `None`."""
  if is_dynamic_leaf(val):
    return None
  try:
    key = tag_key(val)
    # Verify hashability before using `key` in adjacency/reset tag sets.
    _ = hash(key)
    return key
  except (TypeError, ValueError):
    return None


def _is_dont_care_reset(
    trans: _Transition,
    r_const: bool,
    stateless_tags: frozenset[TagKey],
) -> bool:
  """Returns True when `trans.reset` targets a provably stateless arm."""
  if not r_const or not stateless_tags:
    return False
  tgt_k = _static_target_key(trans.target)
  return tgt_k is not None and tgt_k in stateless_tags


def _arm_extra_values(
    rec: ArmRecord,
    default_outputs: Mapping[str, Any] = types.MappingProxyType({}),
) -> tuple[Any, ...]:
  """Collects output, inherited default, and weak-transition expressions."""
  # Include un-overridden block defaults so a non-1-periodic list/thunk default
  # (which materializes a stateful `static_stream` or deferred node in this
  # arm) never gets misclassified as stateless by reset elision.
  values: list[Any] = list(rec.outputs.values())
  for key, val in default_outputs.items():
    if key not in rec.outputs:
      values.append(val)
  for trans in rec.weak_transitions:
    values.extend((trans.cond, trans.target, trans.reset))
  return tuple(values)


def _effective_transitions(
    transitions: Sequence[_Transition],
) -> Iterator[_Transition]:
  """Yields active transitions up to the first constant-True guard."""
  for trans in transitions:
    is_const, c_val = _static_const_value(trans.cond)
    if not is_const:
      yield trans
      continue
    if _scalar_bool(c_val, 'transition condition'):
      yield trans
      return


def _iter_effective_transitions(
    records: Sequence[ArmRecord],
) -> Iterator[tuple[TagKey, _Transition, TagKey | None]]:
  """Yields `(src_key, trans, static_tgt_key)` for active clauses."""
  for rec in records:
    src_k = tag_key(rec.arm.values[0])
    for trans in itertools.chain(
        _effective_transitions(rec.strong_transitions),
        _effective_transitions(rec.weak_transitions),
    ):
      yield src_k, trans, _static_target_key(trans.target)


def _find_non_reenterable_tags(
    records: Sequence[ArmRecord],
) -> frozenset[TagKey]:
  """Returns state tags that cannot reach themselves via any directed cycle."""
  # A state that can never reach itself in the effective transition graph
  # executes at most once per enclosing reset activation, so any transition
  # `reset` flag targeting it is a don't-care. History self-loops (`src == tgt`
  # with static `reset=False`) do not trigger a reset and are omitted; dynamic
  # `Stream`/thunk targets fall back conservatively to `frozenset()`.
  adj: dict[TagKey, set[TagKey]] = {
      tag_key(rec.arm.values[0]): set() for rec in records
  }
  for src_k, trans, tgt_k in _iter_effective_transitions(records):
    if tgt_k is None:
      return frozenset()
    if tgt_k in adj and (src_k != tgt_k or not _is_static_false(trans.reset)):
      adj[src_k].add(tgt_k)
  non_reenterable: set[TagKey] = set()
  for start_k, neighbors in adj.items():
    seen = set(neighbors)
    stack = list(neighbors)
    reaches_self = start_k in seen
    while stack and not reaches_self:
      curr = stack.pop()
      for nxt in adj[curr]:
        if nxt == start_k:
          reaches_self = True
          break
        if nxt not in seen:
          seen.add(nxt)
          stack.append(nxt)
    if not reaches_self:
      non_reenterable.add(start_k)
  return frozenset(non_reenterable)


def _find_states_needing_reset(
    records: Sequence[ArmRecord],
    stateless_tags: frozenset[TagKey],
    dont_care_reset_tags: frozenset[TagKey],
) -> frozenset[TagKey]:
  """Returns stateful state tags with at least one non-trivial incoming reset."""
  # States outside this set (e.g., history-only `reset=False` targets or
  # non-reenterable states) bind `ArmRecord.reset_stream = Stream(False)` rather
  # than `ctx.r_stream`, avoiding spurious reset wiring and latches from
  # unrelated transitions targeting sibling states.
  needed: set[TagKey] = set()
  all_stateful = {
      tag_key(rec.arm.values[0]) for rec in records
  } - stateless_tags
  for _, trans, tgt_k in _iter_effective_transitions(records):
    if _is_static_false(trans.reset):
      continue
    if tgt_k is None:
      return frozenset(all_stateful)
    if tgt_k not in dont_care_reset_tags:
      needed.add(tgt_k)
  return frozenset(needed)


def _fold_transitions(
    transitions: Sequence[_Transition],
    fallback_mode: Any,
    fallback_reset: Any,
    arms: Sequence[MatchArm],
    *,
    stateless_tags: frozenset[TagKey] = frozenset(),
) -> tuple[Any, Any]:
  """Folds prioritized transitions into (mode, reset) streams or values."""
  guarded: list[tuple[_Transition, bool]] = []
  mode_acc = fallback_mode
  reset_acc = fallback_reset
  reached_const_true = False
  for trans in transitions:
    _validate_tag_in_arms(trans.target, arms)
    is_const, c_val = _static_const_value(trans.cond)
    # Validate `trans.reset` eagerly even for unreachable clauses after a
    # constant-True guard (rejects sentinels, callables, empty lists, arrays).
    r_const, r_val = _static_const_value(trans.reset)
    if r_const:
      _scalar_bool(r_val, 'reset')
    dont_care = _is_dont_care_reset(trans, r_const, stateless_tags)
    if is_const:
      cond_bool = _scalar_bool(c_val, 'transition condition')
    else:
      cond_bool = False
    if reached_const_true:
      continue
    if is_const:
      if cond_bool:
        mode_acc = _bind_transition_value(trans.target, trans.env)
        if not dont_care:
          reset_acc = _bind_transition_value(trans.reset, trans.env)
        reached_const_true = True
    else:
      guarded.append((trans, dont_care))
  for trans, dont_care in reversed(guarded):
    with trans.env.restore():
      cond_val = (
          trans.cond if is_dynamic_leaf(trans.cond) else Stream(trans.cond)
      )
      mode_acc = _select_transition_value(cond_val, trans.target, mode_acc)
      if not dont_care:
        reset_acc = _select_transition_value(
            cond_val, trans.reset, reset_acc, is_reset=True
        )
  return mode_acc, reset_acc


def _analyze_automaton_resets(
    curr_builder: GraphBuilder,
    ctx: BlockContext,
    arms: Sequence[MatchArm],
) -> tuple[frozenset[TagKey], frozenset[TagKey], bool]:
  """Computes `(dont_care_reset_tags, states_needing_reset, has_weak_reset)`."""
  stateless_tags = frozenset(
      tag_key(rec.arm.values[0])
      for rec in ctx.arm_records
      if curr_builder.arm_is_stateless(
          rec.arm_scope,
          extra_values=_arm_extra_values(rec, ctx.default_outputs),
      )
  )
  dont_care_reset_tags = stateless_tags | _find_non_reenterable_tags(
      ctx.arm_records
  )
  states_needing_reset = _find_states_needing_reset(
      ctx.arm_records, stateless_tags, dont_care_reset_tags
  )
  has_weak_reset = False
  for rec in ctx.arm_records:
    for trans in rec.weak_transitions:
      _validate_tag_in_arms(trans.target, arms)
    for trans in _effective_transitions(rec.weak_transitions):
      is_const_rst, rst_val = _static_const_value(trans.reset)
      if not _is_dont_care_reset(
          trans, is_const_rst, dont_care_reset_tags
      ) and not (is_const_rst and not _scalar_bool(rst_val, 'reset')):
        has_weak_reset = True
  return dont_care_reset_tags, states_needing_reset, has_weak_reset


def _lower_strong_transitions(
    records: Sequence[ArmRecord],
    arms: Sequence[MatchArm],
    pns_stream: Any,
    pnr_stream: Any,
    dont_care_reset_tags: frozenset[TagKey],
) -> tuple[Any, Any]:
  """Lowers strong `unless` clauses into `(s_stream, r_stream)`."""
  strong_arms: dict[TagKey, int] = {}
  strong_states: list[Any] = []
  strong_resets: list[Any] = []
  for idx, rec in enumerate(records):
    tag = rec.arm.values[0]
    strong_arms[tag_key(tag)] = idx
    st_val, rst_val = _fold_transitions(
        rec.strong_transitions,
        tag,
        pnr_stream,
        arms,
        stateless_tags=dont_care_reset_tags,
    )
    strong_states.append(st_val)
    strong_resets.append(rst_val)
  strong_lookup = MergeSelector(is_boolean=False, arms=strong_arms)
  s_stream = switch(
      pns_stream, *strong_states, lookup=strong_lookup, name='state_s'
  )
  if all(_is_static_false(v) for v in strong_resets):
    r_stream: Any = False
  elif all(v is pnr_stream for v in strong_resets):
    r_stream = pnr_stream
  else:
    r_stream = switch(
        pns_stream, *strong_resets, lookup=strong_lookup, name='state_r'
    )
  return s_stream, r_stream


def _lower_weak_transitions(
    ctx: BlockContext,
    arms: Sequence[MatchArm],
    s_stream: Any,
    states_needing_reset: frozenset[TagKey],
    dont_care_reset_tags: frozenset[TagKey],
    *,
    has_weak: bool,
    has_weak_reset: bool,
) -> None:
  """Binds per-state scopes/resets and lowers weak `until` merges onto `ctx`."""
  weak_scopes: list[ArmScope] = []
  weak_envs: list[CapturedEnv] = []
  weak_states: list[Any] = []
  weak_resets: list[Any] = []
  for rec in ctx.arm_records:
    rec.arm_scope.cond = s_stream
    tk = tag_key(rec.arm.values[0])
    rec.reset_stream = (
        ctx.r_stream if tk in states_needing_reset else Stream(False)
    )
    weak_scopes.append(rec.arm_scope)
    if has_weak:
      with push_arm(rec.arm_scope):
        with push_reset(rec.reset_thunk):
          weak_envs.append(CapturedEnv.capture())
          ns_next, nr_next = _fold_transitions(
              rec.weak_transitions,
              rec.arm.values[0],
              False,
              arms,
              stateless_tags=dont_care_reset_tags,
          )
      weak_states.append(ns_next)
      weak_resets.append(nr_next)

  if has_weak:
    ctx.ns_stream = merge_arm_outputs(
        s_stream,
        arms,
        weak_states,
        name='state_ns',
        arm_scopes=weak_scopes,
        arm_envs=weak_envs,
    )
  else:
    ctx.ns_stream = s_stream
  if has_weak_reset:
    ctx.nr_stream = merge_arm_outputs(
        s_stream,
        arms,
        weak_resets,
        name='state_nr',
        arm_scopes=weak_scopes,
        arm_envs=weak_envs,
    )


@contextlib.contextmanager
def automaton(
    init: Any = UNSET,
    name: str = '',
) -> Iterator[BlockHandle]:
  """Context manager for stateful hierarchical automata with transitions."""
  if not isinstance(name, str):
    raise TypeError(
        f'automaton(name=...) must be a str, got {type(name).__name__}.'
    )
  if init is not UNSET and not is_dynamic_leaf(init):
    validate_discrete_tag(init, 'automaton(init=...)')
  curr_builder = require_builder()
  fsm_prefix = name if name else f'fsm_{curr_builder.next_fsm_id()}'
  with push_prefix(fsm_prefix):
    enclosing_env = CapturedEnv.capture()
    ctx = BlockContext(
        kind='automaton',
        enclosing_env=enclosing_env,
        init=init,
    )
    with activate_block_context(ctx) as handle:
      yield handle

    if any(not clause.consumed for clause in ctx.unconsumed_unless):
      raise RuntimeError(
          'unless() clause must be passed directly to state(tag, unless(...)).'
      )
    if not ctx.arm_records:
      raise ValueError('automaton() requires at least one state().')

    arms = [rec.arm for rec in ctx.arm_records]
    if ctx.init is UNSET:
      init_state = arms[0].values[0]
    else:
      init_state = ctx.init
      _validate_tag_in_arms(init_state, arms, role='Initial state')
    validate_exhaustiveness(arms, construct='automaton')

    # Two-phase Moore/Mealy encoding (Colaço, Pagano & Pouzet, EMSOFT 2005):
    #   pns = fby(init, ns)   pnr = fby(False, nr)   (prev next-state / reset)
    #   s_stream / r_stream = strong `unless` switch on `pns` (this tick)
    #   state bodies + `last()` run on `(s_stream == tag)` reset by `r_stream`
    #   ns_stream / nr_stream = weak `until` merge on `s_stream` (next tick)
    dont_care_reset_tags, states_needing_reset, has_weak_reset = (
        _analyze_automaton_resets(curr_builder, ctx, arms)
    )
    has_strong = any(rec.strong_transitions for rec in ctx.arm_records)
    has_weak = any(rec.weak_transitions for rec in ctx.arm_records)

    pns_stream = fby(init_state, lambda: ctx.ns_stream, name='pns')
    pnr_stream: Any = (
        fby(False, lambda: ctx.nr_stream, name='pnr')
        if has_weak_reset
        else False
    )
    if has_strong:
      s_stream, r_stream = _lower_strong_transitions(
          ctx.arm_records, arms, pns_stream, pnr_stream, dont_care_reset_tags
      )
    else:
      s_stream, r_stream = pns_stream, pnr_stream

    ctx.s_stream = s_stream
    ctx.r_stream = Stream(r_stream)
    _lower_weak_transitions(
        ctx,
        arms,
        s_stream,
        states_needing_reset,
        dont_care_reset_tags,
        has_weak=has_weak,
        has_weak_reset=has_weak_reset,
    )
    finalize_named_outputs(ctx, s_stream, arms)


@contextlib.contextmanager
def state(
    tag: Any,
    *unless_clauses: _Transition,
) -> Iterator[Stream]:
  """Context manager declaring a discrete state inside `with automaton(...)`."""
  ctx = require_open_arm_context('automaton', 'state()')
  validate_discrete_tag(tag, 'state()')
  if any(matches_tag(tag, existing) for existing in ctx.claimed_tags):
    raise ValueError(f'Duplicate state {tag!r} in automaton().')
  for clause in unless_clauses:
    if not isinstance(clause, _Transition):
      raise TypeError(
          'Extra arguments to state() must be unless(...) clauses, got '
          f'{type(clause).__name__}.'
      )
    if clause.owner is not ctx:
      raise RuntimeError(
          'unless() clause cannot be passed to a state() of a different '
          'automaton().'
      )
    if clause.consumed:
      raise RuntimeError(
          'unless() clause cannot be reused across multiple states.'
      )

  arm = MatchArm(values=(tag,), is_wildcard=False)
  arm_scope = ArmScope(selector=make_arm_selector(arm))
  arm_record = ArmRecord(
      arm=arm,
      arm_scope=arm_scope,
      strong_transitions=list(unless_clauses),
  )
  def reset_thunk() -> Stream:
    return (
        arm_record.reset_stream
        if arm_record.reset_stream is not None
        else ctx.r_stream
    )

  arm_record.reset_thunk = reset_thunk
  sampled = when(
      lambda: ctx.s_stream,
      lambda: ctx.s_stream,
      selector=arm_scope.selector,
      name='state',
  )
  ctx.active_arm = arm_record
  try:
    with push_arm(arm_scope):
      with push_reset(reset_thunk):
        arm_record.arm_env = CapturedEnv.capture()
        yield sampled
  finally:
    ctx.active_arm = None
  for clause in unless_clauses:
    clause.consumed = True
  ctx.claimed_tags.append(tag)
  ctx.arm_records.append(arm_record)
