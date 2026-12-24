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
"""Unit tests for `psyre.clock_observer`."""

from collections.abc import Mapping, Sequence
from typing import Any

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_observer import ClockContractObserver
from psyre.clock_predicates import (
    ClockContractError,
    EqPredicate,
    PeriodicPredicate,
    PredicateDirective,
    SynchronizablePredicate,
    assume,
    clock,
    on,
    record_directive,
    when_selector_to_clock_ref,
)
from psyre.common import (
    Absent,
    ArmScope,
    Bottom,
    WhenSelector,
    tag_key,
)
from psyre.periodic_clock import P
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


def _on_tag(stream: Stream, *values: Any):
  return when_selector_to_clock_ref(
      stream,
      WhenSelector(
          is_boolean=False, values=frozenset(tag_key(v) for v in values)
      ),
  )


def _static_lookup(*streams: Stream):
  """Returns a `static_lookup` callback serving polymorphic `streams`."""
  by_id = {s.id: s for s in streams}
  return lambda sid, idx: (
      by_id[sid].static_sequence.value_at(idx) if sid in by_id else Bottom
  )


def _verify_traces(
    obs: ClockContractObserver,
    traces: Mapping[int, Sequence[Any]],
    *,
    horizon: int | None = None,
    static_lookup=None,
) -> None:
  """Batch-checks recorded per-stream-ID traces up to `horizon`."""
  if horizon is None:
    horizon = min((len(tr) for tr in traces.values()), default=0)

  def _lookup(sid: int, tick: int) -> Any:
    tr = traces.get(sid)
    return Bottom if tr is None or tick >= len(tr) else tr[tick]

  obs.advance(horizon, _lookup, static_lookup=static_lookup)


def _verify(
    spec,
    traces,
    *,
    horizon: int | None = None,
    static_lookup=None,
) -> ClockContractObserver:
  """Builds and runs a `ClockContractObserver` against `traces`."""
  if isinstance(spec, PredicateDirective):
    dirs = (spec,)
  elif isinstance(spec, tuple):
    dirs = tuple(
        d
        if isinstance(d, PredicateDirective)
        else record_directive('assume', d)
        for d in spec
    )
  else:
    dirs = (record_directive('assume', spec),)
  obs = ClockContractObserver(dirs)
  _verify_traces(obs, traces, horizon=horizon, static_lookup=static_lookup)
  return obs


class ClockContractObserverTest(absltest.TestCase):

  def test_observers_pass_and_catch_violations_for_all_predicates(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')

    _verify(
        assume.eq(on(a), on(b)),
        {a.id: [True, False, True], b.id: [True, False, True]},
    )
    with self.assertRaisesRegex(ClockContractError, 'tick 1'):
      _verify(
          assume.eq(on(a), on(b)), {a.id: [True, True], b.id: [True, False]}
      )

    with self.assertRaisesRegex(ClockContractError, 'tick 1'):
      _verify(
          assume.exclusive(on(a), on(b)),
          {a.id: [True, True], b.id: [False, True]},
      )
    with self.assertRaisesRegex(ClockContractError, 'tick 0'):
      _verify(assume.exclusive(on(a), on(a)), {a.id: [True]})
    mode = Stream('A', name='mode')
    _verify(
        assume.exclusive(_on_tag(mode, 'A'), _on_tag(mode, 'B')),
        {mode.id: ['A', 'B', 'C', 'A']},
    )

    _verify(
        assume.synchronizable(on(a), on(b)),
        {a.id: [True, False], b.id: [True, False]},
    )
    with self.assertRaisesRegex(ClockContractError, 'tick 0'):
      _verify(
          assume.synchronizable(on(a), on(b)), {a.id: [False], b.id: [True]}
      )
    with self.assertRaisesRegex(ClockContractError, 'tick 0'):
      _verify(
          assume.synchronizable(on(a), on(b), strict=True),
          {a.id: [True, False], b.id: [True, False]},
      )

    # Incremental resume across `Bottom` slots.
    obs_sync = _verify(
        assume.synchronizable(on(a), on(b), bound=2, strict=True),
        {
            a.id: [True, True, Bottom, Bottom],
            b.id: [False, True, Bottom, Bottom],
        },
        horizon=4,
    )
    with self.assertRaisesRegex(ClockContractError, 'tick 3.*backlog 3'):
      _verify_traces(
          obs_sync,
          {
              a.id: [True, True, True, True],
              b.id: [False, True, False, False],
          },
          horizon=4,
      )

    d_per = assume.periodic(on(a), P('(tf)*'))
    _verify(d_per, {a.id: [True, False, True, False]})
    with self.assertRaisesRegex(ClockContractError, 'tick 2'):
      _verify(d_per, {a.id: [True, False, False]})
    _verify(
        assume.eq(clock(a), on(b)),
        {a.id: [10, Absent, 20], b.id: [True, False, True]},
    )

  def test_resets_repeated_refs_and_within_periodic(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    en = Stream(True, name='en')
    r = Stream(False, name='r')

    with self.assertRaisesRegex(ClockContractError, 'parent clock inactive'):
      _verify(
          assume.periodic(on(a), P('(tf)*'), within=on(en)),
          {en.id: [False], a.id: [True]},
      )

    # Outer reset firing on inactive `within` tick flushes periodic phase.
    d_per_rst = PredicateDirective(
        kind='assume',
        predicate=PeriodicPredicate(on(a), P('(tff)*'), within=on(en)),
        resets=(r,),
    )
    _verify(
        d_per_rst,
        {
            en.id: [True, True, False, True],
            r.id: [False, False, True, False],
            a.id: [True, False, False, True],
        },
    )

    # Repeated `ClockRef` increments polymorphic-static counter once per tick.
    en2 = Stream(True, name='en2')
    alt = Stream([True, False], period=[True, False], name='alt')
    obs_rep = _verify(
        assume.eq(on(en2) >> on(alt), on(en2) >> on(alt)),
        {en2.id: [True, True, False, True, True]},
        static_lookup=_static_lookup(alt),
    )
    self.assertEqual(obs_rep._observers[0].counts, {(0, 1): 4})  # pylint: disable=protected-access

    # Resetting synchronizable flushes both n1 and n2 (`n1=1, n2=1` -> `0, 0`).
    d_sync_rst = PredicateDirective(
        kind='assume',
        predicate=SynchronizablePredicate(on(a), on(b), bound=1),
        resets=(r,),
    )
    _verify(
        d_sync_rst,
        {
            r.id: [False, True, False],
            a.id: [True, True, False],
            b.id: [True, False, True],
        },
    )

  def test_reset_arm_selectors_and_base_static_lookups(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    arm_c = Stream(False, name='arm_c')
    r_poly = Stream([False, True], period=[False], name='r_poly')
    slookup = _static_lookup(r_poly)

    # Negated boolean arm (`whennot`): active when `arm_c == False`.
    directive = PredicateDirective(
        kind='assume',
        predicate=SynchronizablePredicate(on(a), on(b), bound=1, strict=True),
        arms=(
            ArmScope(
                cond=arm_c,
                selector=WhenSelector(is_boolean=True, negated=True),
                reset_depth=0,
            ),
        ),
        resets=(r_poly,),
    )
    traces = {
        arm_c.id: [False, True, False, False],
        # t=0: active, r_poly[0]=F, n1=1, n2=0.
        # t=1: inactive, skipped (r_poly idx stays 1).
        # t=2: active, r_poly[1]=T resets n1=n2=0 before a=T, b=F.
        # t=3: active, r_poly[2]=F, a=F, b=T.
        a.id: [True, Absent, True, False],
        b.id: [False, Absent, False, True],
    }
    obs = _verify(directive, traces, static_lookup=slookup)
    self.assertEqual(obs._observers[0].counts, {('rst', 0): 3})  # pylint: disable=protected-access

    # Standalone base step and chained `parts[0]` advance with static_lookup.
    dyn = Stream(True, name='dyn')
    alt = Stream([True, False], period=[True, False], name='alt')
    arm0 = Stream([True, False], period=[True, False], name='arm0')
    slookup2 = _static_lookup(alt, arm0, r_poly)
    obs_ref = _verify(
        (assume.eq(on(alt), on(dyn)), assume.eq(on(alt) >> on(dyn), on(dyn))),
        {dyn.id: [True, False, True, False]},
        static_lookup=slookup2,
    )
    self.assertEqual([o.next_tick for o in obs_ref._observers], [4, 4])  # pylint: disable=protected-access

    d_unarmed = PredicateDirective(
        kind='assume',
        predicate=SynchronizablePredicate(on(a), on(b), bound=1),
        resets=(r_poly,),
    )
    obs_u = _verify(
        d_unarmed,
        {a.id: [True, True, False], b.id: [False, False, True]},
        static_lookup=slookup2,
    )
    self.assertEqual(obs_u._observers[0].counts, {('rst', 0): 3})  # pylint: disable=protected-access

    d_arm0 = PredicateDirective(
        kind='assume',
        predicate=SynchronizablePredicate(on(a), on(b), bound=1),
        arms=(ArmScope(cond=arm0, selector=None, reset_depth=0),),
        resets=(r_poly,),
    )
    obs_a = _verify(
        d_arm0,
        {a.id: [True, Absent, False], b.id: [False, Absent, False]},
        static_lookup=slookup2,
    )
    self.assertEqual(obs_a._observers[0].counts, {('rst', 0): 2})  # pylint: disable=protected-access

  def test_negated_non_bool_steps_and_none_static_payloads(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    mode = Stream('A', name='mode')
    en = Stream(True, name='en')

    _verify(assume.eq(on(a), ~on(b)), {a.id: [2, 0, 1], b.id: [0, 3, False]})
    with self.assertRaisesRegex(ClockContractError, 'tick 1'):
      _verify(assume.eq(on(a), ~on(b)), {a.id: [1, 1], b.id: [0, 1]})
    _verify(
        assume.eq(~_on_tag(mode, 'A'), on(b)),
        {mode.id: ['A', 'B', 'C'], b.id: [False, True, True]},
    )

    s_none = Stream([None, 'A'], period=[None, 'A'], name='s_none')
    c = Stream(True, name='c')
    obs = _verify(
        (
            assume.eq(clock(s_none), on(b)),
            assume.eq(_on_tag(s_none, None), on(c)),
            assume.eq(on(en) >> _on_tag(s_none, None), on(a)),
        ),
        {
            en.id: [True, False, True, True],
            a.id: [True, False, False, True],
            b.id: [True, True, True, True],
            c.id: [True, False, True, False],
        },
        static_lookup=_static_lookup(s_none),
    )
    self.assertEqual([o.next_tick for o in obs._observers], [4, 4, 4])  # pylint: disable=protected-access

  def test_arm_gating_outer_reset_and_literal_bool_resets(self):
    arm = Stream(True, name='arm')
    r_out = Stream(False, name='r_out')
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    alt = Stream([True, False], period=[True, False], name='alt')
    slookup = _static_lookup(alt)

    d_per = PredicateDirective(
        kind='assume',
        predicate=PeriodicPredicate(on(a), P('(tf)*')),
        arms=(ArmScope(cond=arm, selector=None, reset_depth=0),),
    )
    d_eq_static = PredicateDirective(
        kind='assume',
        predicate=EqPredicate(on(a), on(alt)),
        arms=(ArmScope(cond=arm, selector=None, reset_depth=0),),
    )
    # Outer reset flushes synchronizable state on an inactive arm tick.
    d_sync_outer = PredicateDirective(
        kind='assume',
        predicate=SynchronizablePredicate(on(a), on(b), bound=1),
        arms=(ArmScope(cond=arm, selector=None, reset_depth=1),),
        resets=(r_out,),
    )
    traces = {
        arm.id: [True, False, True, False, True],
        r_out.id: [False, True, False, False, False],
        a.id: [True, Absent, False, Absent, True],
        b.id: [False, Absent, False, Absent, False],
    }
    obs = ClockContractObserver((d_per, d_eq_static, d_sync_outer))
    _verify_traces(
        obs,
        {**traces, arm.id: [True, Bottom, Bottom, Bottom, Bottom]},
        static_lookup=slookup,
    )
    self.assertEqual([o.next_tick for o in obs._observers], [1, 1, 1])  # pylint: disable=protected-access
    _verify_traces(obs, traces, static_lookup=slookup)
    self.assertEqual([o.next_tick for o in obs._observers], [5, 5, 5])  # pylint: disable=protected-access
    self.assertEqual([o.arm_active_ticks for o in obs._observers], [3, 3, 3])  # pylint: disable=protected-access

    # Literal bool resets + inner reset ignored when enclosing arm is inactive.
    for rst_val, a_tr, b_tr in (
        (False, [True, False], [False, True]),
        (True, [True, True], [False, False]),
    ):
      _verify(
          PredicateDirective(
              kind='assume',
              predicate=PeriodicPredicate(on(a), P('(tf)*')),
              resets=(rst_val,),
          ),
          {a.id: a_tr, b.id: b_tr},
      )
    d_rst_inner = PredicateDirective(
        kind='assume',
        predicate=PeriodicPredicate(on(a), P('(tf)*')),
        arms=(ArmScope(cond=arm, selector=None, reset_depth=0),),
        resets=(r_out,),
    )
    _verify(
        d_rst_inner,
        {
            arm.id: [True, False, True],
            r_out.id: [False, True, False],
            a.id: [True, Absent, False],
        },
    )

  def test_multi_observer_tick_order_and_nonblocking_stall(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    c = Stream(True, name='c')
    d = Stream(True, name='d')

    with self.assertRaisesRegex(ClockContractError, 'tick 1'):
      _verify(
          (assume.eq(on(a), on(b)), assume.eq(on(c), on(d))),
          {
              a.id: [True, True, True],
              b.id: [True, True, False],
              c.id: [True, True, True],
              d.id: [True, False, True],
          },
      )

    obs = ClockContractObserver((
        assume.eq(on(a), on(b), label='first'),
        assume.eq(on(c), on(d), label='second'),
    ))
    _verify_traces(
        obs,
        {
            a.id: [Bottom, Bottom, Bottom],
            b.id: [Bottom, Bottom, Bottom],
            c.id: [True, False, True],
            d.id: [True, False, True],
        },
    )
    self.assertEqual([o.next_tick for o in obs._observers], [0, 3])  # pylint: disable=protected-access
    with self.assertRaisesRegex(ClockContractError, 'first.*tick 1'):
      _verify_traces(
          obs,
          {
              a.id: [True, True, True, True],
              b.id: [True, False, True, True],
              c.id: [True, False, True, True],
              d.id: [True, False, True, False],
          },
      )


if __name__ == '__main__':
  absltest.main()
