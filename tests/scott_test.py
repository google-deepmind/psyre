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
"""Tests for the Scott-domain engine (`Timing.SYNC`, `Domain.SCOTT`).

Most tests run one program under both domains and check, slot by slot, that
every value the Kahn engine computes is computed by the Scott engine and is
equal (`assert_scott_matches_kahn`). This holds when the program has no
impure operator and no operator raises on the additional slots: the Scott
engine computes slots that the Kahn engine never reaches, and an error on one
of them fails the Scott run (`test_error_on_a_slot_kahn_never_reaches`). The
programs use explicit parameters, not the global random generator: the two
engines call operators in a different order, so random draws land on different
slots. Recurrences through `post` run under `Domain.SCOTT` only, where the
causality check accepts them (`tests/scott_causality_test.py`).
"""

import asyncio
from collections.abc import Callable, Iterator, Mapping
import functools
import math
import random
from typing import Any
from unittest import mock
import unittest

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre import scott
from psyre import sync_primitives
from psyre.analysis import CausalityError
from psyre.automaton import automaton, state, unless, until
from psyre.builder import build_graph
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    Timing,
    buffer,
    counter,
    current,
    fby,
    ifthenelse,
    is_any_order_step_func,
    merge,
    nth_active_tick,
    post,
    prefix_sum,
    psyre_comb,
    psyre_loop,
    psyre_node,
    psyre_sequ,
    pull,
    reset,
    wait_horizon,
    when,
    whennot,
)
from psyre.match import case, last, match
from psyre.math import random_stream, tanh
from psyre.scheduler import Scheduler
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


def _same_value(kahn_val: Any, scott_val: Any) -> bool:
  """Returns True when two slot values are the same value."""
  if kahn_val is scott_val:
    return True
  if kahn_val is Absent or kahn_val is Bottom:
    return False
  if type(kahn_val) is not type(scott_val):
    return False
  if hasattr(kahn_val, 'shape') and hasattr(kahn_val, 'tolist'):
    return (
        kahn_val.shape == scott_val.shape
        and kahn_val.tolist() == scott_val.tolist()
    )
  return bool(kahn_val == scott_val)


def _trace_leaves(
    structure: Any, kahn: Any, scott_out: Any, path: str = 'out'
) -> Iterator[tuple[str, list[Any], list[Any]]]:
  """Yields `(path, kahn_trace, scott_trace)` per `Stream` of `structure`."""
  if structure is None:
    return
  if isinstance(structure, Stream):
    yield path, kahn, scott_out
  elif isinstance(structure, (tuple, list)):
    for idx, item in enumerate(structure):
      yield from _trace_leaves(
          item, kahn[idx], scott_out[idx], f'{path}[{idx}]'
      )
  elif isinstance(structure, Mapping):
    for key, item in structure.items():
      yield from _trace_leaves(
          item, kahn[key], scott_out[key], f'{path}[{key!r}]'
      )
  else:
    raise TypeError(f'Unexpected output node {type(structure).__name__}.')


def assert_scott_matches_kahn(
    test_case: unittest.TestCase,
    prog: Callable[..., Any],
    horizon: int,
    *args: Any,
    **kwargs: Any,
) -> Any:
  """Asserts that `Domain.SCOTT` computes every value `Domain.KAHN` computes.

  Runs `prog` under `Timing.SYNC` in both domains. For every output stream and
  every tick where the Kahn trace holds a value (not `Bottom`), the Scott trace
  holds the same value. Scott traces always have `horizon` slots and may hold
  values where the Kahn trace holds `Bottom` or ends early. This holds when
  `prog` has no impure operator and no operator raises on the additional
  slots.

  Args:
    test_case: Test case reporting failures.
    prog: Program to run.
    horizon: Number of ticks.
    *args: Positional arguments of `prog`.
    **kwargs: Keyword arguments of `Scheduler.run` and `prog`.

  Returns:
    The Scott traces, shaped like the program's output.
  """
  kahn = Scheduler.run(
      prog, *args, horizon=horizon, domain=Domain.KAHN, **kwargs
  )
  structure = Scheduler.graph.output
  scott_out = Scheduler.run(
      prog, *args, horizon=horizon, domain=Domain.SCOTT, **kwargs
  )
  test_case.assertIs(Scheduler.domain, Domain.SCOTT)
  test_case.assertFalse(Scheduler.deadlocked)
  compared = 0
  for path, k_trace, s_trace in _trace_leaves(structure, kahn, scott_out):
    test_case.assertLen(s_trace, horizon, path)
    test_case.assertLessEqual(len(k_trace), horizon, path)
    for tick, k_val in enumerate(k_trace):
      if k_val is Bottom:
        continue
      compared += 1
      test_case.assertTrue(
          _same_value(k_val, s_trace[tick]),
          f'{path}[{tick}]: Kahn {k_val!r}, Scott {s_trace[tick]!r}',
      )
  test_case.assertGreater(compared, 0, 'No value computed by Kahn.')
  return scott_out


# --- Idioms of `notebooks/simple_colab.ipynb` --------------------------------


def _lustre_basics() -> dict[str, Stream]:
  """Rising edge, and node `two(m)`: a `fby` cycle through `when`/`merge`."""
  b = Stream([False, True, True, False, True, False, True, True])
  m = Stream([True, True, False, True, False, False, True, False])
  edge = b & ~fby(False, b)
  o = fby(0, lambda: x)
  x = merge(m, when(m, o) + 1, whennot(m, o) + 2)
  return {'edge': edge, 'o': o, 'x': x}


def _up_down_automaton() -> dict[str, Stream]:
  """Automaton with `last`, `until`, `unless` and per-state counters."""
  toggle = when(
      Stream(True),
      Stream([False, False, True, False, False, True, False, False, False]),
  )
  clear = Stream([False] * 7 + [True, False])
  with automaton(init='UP', name='up_down') as fsm:
    prev_v = last(lambda: fsm.v, init=0)
    with state('UP', unless(clear, 'UP')):
      fsm.mode = 'UP'
      up_v = prev_v + 2
      fsm.v = up_v
      fsm.ticks = counter(start=1)
      until(toggle | (up_v >= 6), 'DOWN')
    with state('DOWN', unless(clear, 'UP')):
      fsm.mode = 'DOWN'
      down_v = prev_v - 1
      fsm.v = down_v
      fsm.ticks = counter(start=1)
      until(toggle | (down_v <= 0), 'UP')
  return {'mode': fsm.mode, 'v': fsm.v, 'ticks': fsm.ticks}


_ABRO_A = [False, True, False, False, True, False, True, False, True, True]
_ABRO_B = [False, False, True, False, True, False, False, False, False, True]
_ABRO_R = [False, False, False, True, False, False, False, True, False, False]


def _abro_inputs() -> tuple[Stream, Stream, Stream]:
  return (
      when(Stream(True), Stream(_ABRO_A)),
      when(Stream(True), Stream(_ABRO_B)),
      Stream(_ABRO_R),
  )


def _abro_automata() -> dict[str, Stream]:
  """Two communicating automata with strong preemption by `unless`."""
  a, b, r = _abro_inputs()

  def waiter(sig: Stream, name: str) -> Any:
    with automaton(init='WAIT', name=name) as fsm:
      with state('WAIT', unless(r, 'WAIT')):
        fsm.tag = 'WAIT'
        fsm.seen = sig
        fsm.just_seen = sig
        until(sig, 'DONE')
      with state('DONE', unless(r, 'WAIT')):
        fsm.tag = 'DONE'
        fsm.seen = True
        fsm.just_seen = False
    return fsm

  fsm_a = waiter(a, 'await_a')
  fsm_b = waiter(b, 'await_b')
  o = (fsm_a.seen & fsm_b.just_seen) | (fsm_b.seen & fsm_a.just_seen)
  return {'state_a': fsm_a.tag, 'state_b': fsm_b.tag, 'o': o}


def _abro_dataflow() -> dict[str, Stream]:
  """The same ABRO as a dataflow equation under `with reset(r)`."""
  a, b, r = _abro_inputs()
  with reset(r):
    seen_a = fby(False, lambda: seen_a) | a
    seen_b = fby(False, lambda: seen_b) | b
    both = seen_a & seen_b
    o = both & ~fby(False, both)
  return {'o': o}


def _cruise_control() -> dict[str, Stream]:
  """Four-state automaton with `prefix_sum` inside a state."""

  def wave(values: list[Any]) -> Stream:
    return when(Stream(True), Stream(values))

  off = [False] * 10
  on_off = wave([True] + off[:8] + [True])
  set_speed = wave([False, True] + off[:8])
  brake = wave(off[:5] + [True] + off[:4])
  resume = wave(off[:7] + [True] + off[:2])
  quick_accel = wave(off[:3] + [True] + off[:6])
  speed = wave([90.0, 100.0, 96.0, 98.0, 101.0, 95.0, 90.0, 92.0, 97.0, 100.0])
  with automaton(init='OFF', name='cruise') as cc:
    prev_target = last(lambda: cc.v_target, init=0.0)
    with state('OFF'):
      cc.mode = 'OFF'
      cc.v_target = 0.0
      cc.throttle = 0.0
      until(on_off, 'STANDBY')
    with state('STANDBY', unless(on_off, 'OFF')):
      cc.mode = 'STANDBY'
      cc.v_target = ifthenelse(set_speed, speed, prev_target)
      cc.throttle = 0.0
      until(set_speed & ~brake, 'CRUISING')
    with state('CRUISING', unless(on_off, 'OFF'), unless(brake, 'BRAKING')):
      cc.mode = 'CRUISING'
      v_target = ifthenelse(
          set_speed,
          speed,
          ifthenelse(quick_accel, prev_target + 2.0, prev_target),
      )
      cc.v_target = v_target
      err = v_target - speed
      integ = prefix_sum(err, start=0.0)
      cc.throttle = (1.5 * err + 0.5 * integ).max(0.0)
    with state('BRAKING', unless(on_off, 'OFF')):
      cc.mode = 'BRAKING'
      cc.v_target = prev_target
      cc.throttle = 0.0
      until(~brake & resume, 'CRUISING')
  return {'mode': cc.mode, 'v_target': cc.v_target, 'throttle': cc.throttle}


def _nat_plus_odd() -> dict[str, Stream]:
  """Subclock `. on is_odd`, and `current` holding it on the base clock."""
  nat = counter()
  is_odd = (nat % 2) == 1
  odd = when(is_odd, nat)
  held_odd = current(is_odd, odd, default=0)
  return {
      'odd': odd,
      'sum_base': nat + held_odd,
      'sum_sub': when(is_odd, nat) + odd,
  }


def _simple_net() -> dict[str, Stream]:
  """`match`/`case` around a training cycle through `fby` (FDL 2026, Fig. 3)."""
  train = Stream([False, True, True, False, True, True, False, True])
  inp = Stream([1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 2.0, 2.0])
  wi = Stream(0.5)
  y = when(train, Stream([0.0, 4.0, 2.0, 0.0, 4.0, 2.0, 0.0, 4.0]))
  x = inp * (lambda: net.k)
  gx = 2.0 * (when(train, x) - y)
  gw = gx * when(train, inp)
  with match(train) as net:
    with case(True):
      wr_state = fby(wi, lambda: wr_state - 0.1 * gw)
      net.k = wr_state
    with case(False):
      net.k = wi
  return {'k': net.k, 'x': x, 'gx': gx, 'wr': when(train, net.k)}


def _gated_net() -> dict[str, Stream]:
  """Nested subclocks of `when`/`merge` (FDL 2026, Fig. 4, canonical)."""
  inp = Stream([1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 0.5])
  gate = Stream([True, False, True, True, False, True, False, True])
  train = Stream([False, False, True, True, True, False, True, True])
  target = when(train, Stream([0.0, 0.0, 4.0, 6.0, 1.0, 0.0, 0.0, 2.0]))
  ic = when(gate, inp)
  x = merge(gate, Stream(1.5) * ic, 0.0)
  gx = 2.0 * (when(train, x) - target)
  active = gate & train
  ga = when(active, merge(train, gx, 0.0))
  it = when(active, merge(gate, ic, 0.0))
  return {'x': x, 'ga': ga, 'it': it, 'gw': ga * it}


@psyre_node('backfill')
def _backfill(i: Stream, bp: Stream, *, max_span: int = 2) -> Stream:
  """`backfill` unrolled through `post` (arXiv:2311.16977, Fig. 16)."""
  o = i
  for _ in range(max_span):
    o = merge(bp, when(bp, i), whennot(bp, post(o)))
  return o


@psyre_node('fby_end')
def _fby_end(end: Stream, init: Any, i: Any) -> Stream:
  """Forward recurrence reset after `end` (arXiv:2311.16977, Fig. 18)."""
  with reset(fby(False, end)):
    return fby(init, i)


def _backfill_and_fby_end() -> dict[str, Stream]:
  end = Stream([False, False, True, True, False, True])
  i = Stream([2, 6, 8, 5, 1, 4])
  init = Stream([1, 0, 9, 3, 5, 8])
  return {'backfill': _backfill(i, end), 'fby_end': _fby_end(end, init, i)}


_BATCH_END = [False, False, True, True, False, True, False, True]
_BATCH_X = [2.0, 5.0, 8.0, 4.0, 1.0, 5.0, 10.0, 14.0]


def _batch_norm(
    backfill: Callable[..., Stream] = _backfill,
    batch_ends: list[bool] | None = None,
) -> dict[str, Stream]:
  """Batch normalization with two `backfill`s (arXiv:2311.16977, Fig. 17)."""
  batch_end = Stream(_BATCH_END if batch_ends is None else batch_ends)
  x = Stream(_BATCH_X)
  cnt = 1 + _fby_end(batch_end, 0, lambda: cnt)
  batch_sum = x + _fby_end(batch_end, 0.0, lambda: batch_sum)
  mean = backfill(batch_sum / cnt, batch_end, name='mean')
  var_sum = (x - mean) * (x - mean) + _fby_end(
      batch_end, 0.0, lambda: var_sum
  )
  var = backfill(var_sum / cnt, batch_end, name='var')
  return {'mean': mean, 'var': var, 'y': (x - mean) / ((var + 1e-5) ** 0.5)}


def _buffers() -> dict[str, Stream]:
  """`buffer` on the base clock and inside a `match` arm."""
  base = buffer(
      [10, 20, 30, 40],
      [True, True, False, False, True, False, True],
      [False, False, True, True, False, True, True],
      size=2,
  )
  c = Stream([True, True, False, True, True, False, True])
  with match(c) as m:
    with case(True):
      x = counter(start=0)
      q = fby(True, post(x) >= 0)
      m.buf = merge(q, buffer(when(q, x), q, q), -3)
      m.cur = current(q, fby(10, x), default=-1)
    with case(False):
      m.buf = -1
      m.cur = -2
  return {'base': base, 'buf': m.buf, 'cur': m.cur}


class ScottMatchesKahnTest(absltest.TestCase):
  """Every value computed under `Domain.KAHN` is computed under SCOTT.

  This holds when the program has no impure operator and no operator raises on
  the additional slots.
  """

  def test_notebook_idioms(self):
    for prog, horizon in (
        (_lustre_basics, 8),
        (_up_down_automaton, 9),
        (_abro_automata, 10),
        (_abro_dataflow, 10),
        (_cruise_control, 10),
        (_nat_plus_odd, 10),
        (_simple_net, 8),
        (_gated_net, 8),
        (_backfill_and_fby_end, 6),
        (_batch_norm, 8),
        (_buffers, 7),
    ):
      with self.subTest(prog=prog.__name__):
        assert_scott_matches_kahn(self, prog, horizon)

  def test_notebook_expected_values(self):
    basics = assert_scott_matches_kahn(self, _lustre_basics, 8)
    self.assertEqual(basics['x'], [1, 2, 4, 5, 7, 9, 10, 12])
    bf = assert_scott_matches_kahn(self, _backfill_and_fby_end, 6)
    self.assertEqual(bf['backfill'], [8, 8, 8, 5, 4, 4])
    self.assertEqual(bf['fby_end'], [1, 2, 6, 3, 5, 1])
    bn = assert_scott_matches_kahn(self, _batch_norm, 8)
    self.assertEqual(bn['mean'], [5.0, 5.0, 5.0, 4.0, 3.0, 3.0, 12.0, 12.0])
    self.assertEqual(bn['var'], [6.0, 6.0, 6.0, 0.0, 4.0, 4.0, 4.0, 4.0])

  def test_inputs_shorter_than_horizon(self):
    def prog() -> Stream:
      return prefix_sum(Stream([1, 2, 3])) + fby(0, Stream([5, 6]))

    self.assertEqual(
        assert_scott_matches_kahn(self, prog, 5), [1, 8, 12, 15, 18]
    )

  def test_in_place_write_without_post(self):
    # With no `post`, nothing waits across ticks.
    def prog() -> tuple[Stream, Stream, Stream]:
      mem = Stream.constant([0, 0, 0])
      idx = Stream([0, 0, 1, 0])
      prev = mem[idx]
      mem[idx] = prev + 1
      return prev, mem[0], mem[1]

    self.assertEqual(
        assert_scott_matches_kahn(self, prog, 4),
        ([0, 1, 0, 2], [0, 1, 2, 2], [0, 0, 0, 1]),
    )

  def test_error_on_a_slot_kahn_never_reaches(self):
    # The Kahn engine waits at tick 0 for the `post` of an arm active at tick
    # 0 only, and never reaches ticks 1 to 3 of `y`, where `10 // 0` raises.
    # The Scott engine computes them, and its run fails with that error.
    def prog() -> dict[str, Stream]:
      x = counter()
      with match(Stream([True, False, False, False])) as m:
        with case(True):
          m.f = post(x)
        with case(False):
          m.f = x * 0
      return {'x': x, 'y': 10 // m.f}

    self.assertEqual(
        Scheduler.run(prog, horizon=4), {'x': [0, 1, 2, 3], 'y': [Bottom] * 4}
    )
    with self.assertRaises(ExceptionGroup) as ctx:
      Scheduler.run(prog, horizon=4, domain=Domain.SCOTT)
    self.assertLen(ctx.exception.exceptions, 1)
    self.assertIsInstance(ctx.exception.exceptions[0], ZeroDivisionError)


def _post_cycle() -> Stream:
  """`backfill` written as a cycle through `post`."""
  c = Stream([False, False, True])
  i = Stream([1, 2, 3])
  o = merge(c, when(c, i), whennot(c, post(lambda: o)))
  return o


class ScottEngineTest(absltest.TestCase):
  """Behaviour of the Scott engine itself."""

  def test_domain_runs_under_both_timings(self):
    for timing in Timing:
      with self.subTest(timing=timing):
        graph = build_graph(_lustre_basics, timing=timing, domain=Domain.SCOTT)
        self.assertEqual((graph.timing, graph.domain), (timing, Domain.SCOTT))
        traces = Scheduler.run_graph(graph, horizon=8)
        self.assertIs(Scheduler.timing, timing)
        self.assertIs(Scheduler.domain, Domain.SCOTT)
        self.assertEqual(traces['o'], [0, 1, 2, 4, 5, 7, 9, 10])

  def test_requested_internal_streams(self):
    def prog() -> Stream:
      m = Stream([True, False, True, True])
      o = fby(0, lambda: x, name='o')
      x = merge(m, when(m, o) + 1, whennot(m, o) + 2, name='x')
      return x

    for domain in Domain:
      with self.subTest(domain=domain):
        self.assertEqual(
            Scheduler.run(prog, horizon=4, domain=domain, streams=('o',)),
            {'o': [0, 1, 3, 4]},
        )

  def test_step_func_error_is_raised_as_under_kahn(self):
    @psyre_comb
    def fail_at_two(v):
      if v == 2:
        raise ValueError('boom at 2')
      return v

    for domain in Domain:
      with self.subTest(domain=domain):
        with self.assertRaises(ExceptionGroup) as ctx:
          Scheduler.run(
              lambda: fail_at_two(counter()), horizon=4, domain=domain
          )
        self.assertLen(ctx.exception.exceptions, 1)
        self.assertIsInstance(ctx.exception.exceptions[0], ValueError)
        self.assertIn('boom at 2', str(ctx.exception.exceptions[0]))

  def test_error_before_the_engine_runs_leaves_scheduler_reusable(self):
    with mock.patch(
        'psyre.scheduler.RuntimeEngine', side_effect=ValueError('no engine')
    ):
      with self.assertRaisesRegex(ValueError, 'no engine'):
        Scheduler.run(_lustre_basics, horizon=8, domain=Domain.SCOTT)
    for domain in Domain:
      with self.subTest(domain=domain):
        traces = Scheduler.run(_lustre_basics, horizon=8, domain=domain)
        self.assertEqual(traces['o'], [0, 1, 2, 4, 5, 7, 9, 10])

  def test_step_func_awaiting_other_than_pull(self):
    @psyre_loop
    async def sleepy(o_port, i_port):
      await asyncio.sleep(0)
      o_port.push(await pull(i_port))

    for domain in Domain:
      with self.subTest(domain=domain):
        with self.assertRaises(ExceptionGroup) as ctx:
          Scheduler.run(
              lambda: sleepy(counter()), horizon=3, domain=domain
          )
        self.assertIsInstance(ctx.exception.exceptions[0], RuntimeError)
        self.assertRegex(
            str(ctx.exception.exceptions[0]), 'sleepy.*may only await'
        )

  def test_plain_step_func_with_unknown_cursor_rules_runs_in_order(self):
    # A plain `@psyre_loop` step function that rewinds its input cursor between
    # ticks runs in tick order on ports kept for the whole run, as under Kahn.
    @psyre_loop
    async def replay_first(o_port, i_port):
      o_port.push(await pull(i_port))
      if i_port.index >= 4:
        i_port.index = 0

    self.assertEqual(
        assert_scott_matches_kahn(self, lambda: replay_first(counter(10)), 10),
        [10, 11, 12, 13, 10, 11, 12, 13, 10, 11],
    )

  def test_post_cycle_runs_and_run_terminates(self):
    engines: list[scott.RuntimeEngine] = []
    advance = scott.RuntimeEngine.advance

    def spy(engine: scott.RuntimeEngine, target_horizon: int) -> None:
      engines.append(engine)
      advance(engine, target_horizon)

    with mock.patch.object(scott.RuntimeEngine, 'advance', spy):
      trace = Scheduler.run(_post_cycle, horizon=3, domain=Domain.SCOTT)
    self.assertEqual(trace, [3, 3, 3])
    self.assertFalse(Scheduler.deadlocked)
    (engine,) = engines
    # Under pull-on-demand per-slot evaluation, `merge@2` selects the `True`
    # arm (`when(c, i)`) and never demands `whennot(c, post(o))@2`, so no
    # computation remains suspended at the end of the run.
    self.assertEqual(engine.suspended(), [])
    # Without the causality check, the same run.
    self.assertEqual(
        Scheduler.run(
            _post_cycle,
            horizon=3,
            domain=Domain.SCOTT,
            causality_analysis=False,
        ),
        [3, 3, 3],
    )

  def test_end_of_trace_scott_computes_more(self):
    def prog() -> Stream:
      c = Stream([False, True, True, False, True, False])
      with match(c) as m:
        with case(True):
          m.out = post(counter(start=1) * 2)
        with case(False):
          m.out = -1
      return when(c, m.out)

    kahn = Scheduler.run(prog, horizon=6)
    scott_trace = assert_scott_matches_kahn(self, prog, 6)
    self.assertEqual(kahn, [Absent, 4, 6, Absent, Bottom, Bottom])
    self.assertEqual(scott_trace, [Absent, 4, 6, Absent, Bottom, Absent])

  def test_in_order_wait_horizon_suspends_cleanly(self):
    # A stateful operator that awaits `wait_horizon()` suspends cleanly once
    # its lookahead reaches the horizon under both `Domain.KAHN` and
    # `Domain.SCOTT`, without stopping its generator.
    @psyre_loop
    async def static_lookahead(o_port, i_port, *, n: int = 2):
      primed = False
      while True:
        if (yield) is Absent:
          o_port.push(Absent)
          continue
        if not primed:
          await wait_horizon(i_port.index + n)
          primed = True
          i_port.index += n
        else:
          await wait_horizon(i_port.index)
        o_port.push(await pull(i_port))

    engines: list[scott.RuntimeEngine] = []
    advance = scott.RuntimeEngine.advance

    def spy(engine: scott.RuntimeEngine, target_horizon: int) -> None:
      engines.append(engine)
      advance(engine, target_horizon)

    def prog(op: Callable[..., Stream]) -> dict[str, Stream]:
      p = op(5, n=2)
      return {'p': p, 'q': p + 1}

    for domain, op in (
        (Domain.KAHN, post),
        (Domain.SCOTT, post),
        (Domain.KAHN, static_lookahead),
        (Domain.SCOTT, static_lookahead),
    ):
      with self.subTest(domain=domain, op=op.__name__):
        with mock.patch.object(scott.RuntimeEngine, 'advance', spy):
          traces = Scheduler.run(prog, horizon=6, domain=domain, op=op)
        self.assertEqual(traces['p'], [5, 5, 5, 5, Bottom, Bottom])
        self.assertEqual(traces['q'], [6, 6, 6, 6, Bottom, Bottom])
        self.assertFalse(Scheduler.deadlocked)
        self.assertTrue(Scheduler.truncated)
    engine = engines[-1]
    suspended = engine.suspended()
    # The driver suspends at tick 4 waiting for horizon > 6, while downstream
    # `p + 1` per-tick computations at ticks 4 and 5 wait for `p@4` and `p@5`.
    self.assertLen(suspended, 3)
    (driver_comp,) = [c for c in suspended if c.node.op == 'static_lookahead']
    add_comps = sorted(
        (c for c in suspended if c.node.op != 'static_lookahead'),
        key=lambda c: c.tick,
    )
    self.assertEqual(driver_comp.tick, 4)
    self.assertEqual(driver_comp.waiting, (driver_comp.node.output.id, 6))
    self.assertEqual([c.tick for c in add_comps], [4, 5])
    self.assertEqual(
        [c.waiting for c in add_comps],
        [(driver_comp.node.output.id, 4), (driver_comp.node.output.id, 5)],
    )
    # Resuming the custom `wait_horizon()` operator incrementally resolves
    # earlier `Bottom` slots cleanly under `Domain.SCOTT`.
    with Scheduler.open(prog, domain=Domain.SCOTT, op=static_lookahead) as s:
      t4 = s.resume(horizon=4)
      self.assertEqual(t4['p'], [5, 5, Bottom, Bottom])
      t6 = s.resume(horizon=6)
      self.assertEqual(t6['p'], [5, 5, 5, 5, Bottom, Bottom])
      t8 = s.resume(horizon=8)
      self.assertEqual(t8['q'], [6, 6, 6, 6, 6, 6, Bottom, Bottom])

  def test_other_generator_that_stops_fails_the_run(self):
    @psyre_loop
    async def stops_after_two_ticks(o_port, i_port):
      for _ in range(2):
        _ = yield
        o_port.push(await pull(i_port))

    for domain in Domain:
      with self.subTest(domain=domain):
        with self.assertRaises(ExceptionGroup) as ctx:
          Scheduler.run(
              lambda: stops_after_two_ticks(counter()),
              horizon=4,
              domain=domain,
          )
        self.assertLen(ctx.exception.exceptions, 1)
        self.assertIsInstance(ctx.exception.exceptions[0], RuntimeError)
        self.assertIn(
            'stopped unexpectedly', str(ctx.exception.exceptions[0])
        )

  def test_order_of_work_is_tick_by_tick(self):
    saved = random.getstate()
    try:
      random.seed(0)
      draws = [random.random() for _ in range(6)]
      traces = []
      for _ in range(2):
        random.seed(0)
        traces.append(
            Scheduler.run(
                lambda: (random_stream(), random_stream()),
                horizon=3,
                domain=Domain.SCOTT,
            )
        )
    finally:
      random.setstate(saved)
    self.assertEqual(traces[0], traces[1])
    self.assertEqual(traces[0], (draws[0::2], draws[1::2]))

  def test_step_funcs_unwound_when_run_ends(self):
    closed: list[Any] = []

    @psyre_sequ
    def running_sum(v):
      total = 0
      try:
        while True:
          total += v
          v = yield total
      finally:
        closed.append(total)

    # At the last tick `post` waits for a slot beyond the horizon.
    self.assertEqual(
        Scheduler.run(
            lambda: running_sum(post(counter())), horizon=4, domain=Domain.SCOTT
        ),
        [1, 3, 6, Bottom],
    )
    self.assertEqual(closed, [6])

    @psyre_comb
    def fail_at_three(v):
      if v == 3:
        raise ValueError('boom')
      return v

    closed.clear()
    with self.assertRaises(ExceptionGroup):
      Scheduler.run(
          lambda: fail_at_three(running_sum(counter())),
          horizon=4,
          domain=Domain.SCOTT,
      )
    self.assertEqual(closed, [3])

  def test_errors_while_closing_follow_the_run_error(self):
    closed: list[str] = []

    @psyre_loop
    async def awaits_when_closed(o_port, i_port):
      try:
        while True:
          _ = yield
          o_port.push(await pull(i_port))
      finally:
        closed.append('awaits_when_closed')
        await pull(i_port)

    @psyre_loop
    async def closes(o_port, i_port):
      try:
        while True:
          _ = yield
          o_port.push(await pull(i_port))
      finally:
        closed.append('closes')

    # At the last tick, both step functions wait for a slot beyond the horizon.
    def prog(fail: bool) -> dict[str, Stream]:
      c = counter()
      out = {'a': awaits_when_closed(post(c)), 'b': closes(post(c))}
      if fail:
        out['d'] = 10 // (c - 2)
      return out

    for fail in (False, True):
      with self.subTest(fail=fail):
        closed.clear()
        with self.assertRaises(ExceptionGroup) as ctx:
          Scheduler.run(prog, horizon=4, domain=Domain.SCOTT, fail=fail)
        errors = ctx.exception.exceptions
        self.assertEqual(
            [type(e) for e in errors],
            [ZeroDivisionError, RuntimeError] if fail else [RuntimeError],
        )
        self.assertIn('awaited while its run was being closed', str(errors[-1]))
        self.assertEqual(closed, ['awaits_when_closed', 'closes'])

  def test_error_while_closing_fails_the_run_as_under_kahn(self):
    @psyre_loop
    async def raises_when_closed(o_port, i_port):
      try:
        while True:
          _ = yield
          o_port.push(await pull(i_port))
      finally:
        raise ValueError('raised while closing')

    for domain in Domain:
      with self.subTest(domain=domain):
        with self.assertRaises(ExceptionGroup) as ctx:
          Scheduler.run(
              lambda: raises_when_closed(post(counter())),
              horizon=3,
              domain=domain,
          )
        self.assertLen(ctx.exception.exceptions, 1)
        self.assertIsInstance(ctx.exception.exceptions[0], ValueError)


# --- Recurrences through `post` ----------------------------------------------


def _run_scott(prog: Callable[..., Any], horizon: int, **kwargs: Any) -> Any:
  """Runs `prog` under `Domain.SCOTT`, with the default checks."""
  return Scheduler.run(prog, horizon=horizon, domain=Domain.SCOTT, **kwargs)


@psyre_node('backfill')
def _backfill_cycle(i: Stream, bp: Stream) -> Stream:
  """`backfill` as the paper writes it, a recurrence through `post`."""
  o = merge(bp, when(bp, i), whennot(bp, post(lambda: o)))
  return o


_CELL = (0.25, 0.5, 0.1)  # wxh, whh, bh
_CELL_X = [1.0, 2.0, -1.0, 0.5, 0.3]
_CELL_DY = [0.3, -0.2, 0.5, 0.1, 1.0]


def _rnn_single_cell() -> dict[str, Stream]:
  """One RNN cell on a cycle, and its reverse pass.

  The forward cycle goes through `fby`, the reverse one through `post`:
  `dz = (dy + whh * post(dz)) * (1 - h * h)`, cut at the last tick. `dy` is
  the gradient of the loss with respect to `h`.

  Returns:
    `h`, `dz`, and the running sums of the parameter gradients.
  """
  wxh, whh, bh = _CELL
  x = Stream(_CELL_X)
  last_tick = Stream([False] * (len(_CELL_X) - 1) + [True])
  h_prev = fby(0.0, lambda: h)
  h = tanh(wxh * x + whh * h_prev + bh)
  dh = Stream(_CELL_DY) + merge(
      last_tick, 0.0, whennot(last_tick, whh * post(lambda: dz))
  )
  dz = dh * (1.0 - h * h)
  return {
      'h': h,
      'dz': dz,
      'dwxh': prefix_sum(dz * x),
      'dwhh': prefix_sum(dz * h_prev),
      'dbh': prefix_sum(dz),
  }


def _rnn_single_cell_reference() -> dict[str, list[float]]:
  """`_rnn_single_cell` as a Python loop, gradients summed over the run."""
  wxh, whh, bh = _CELL
  hs, h = [], 0.0
  for x in _CELL_X:
    h = math.tanh(wxh * x + whh * h + bh)
    hs.append(h)
  dzs, dz = [], 0.0
  for t in reversed(range(len(_CELL_X))):
    dz = (_CELL_DY[t] + whh * dz) * (1.0 - hs[t] ** 2)
    dzs.insert(0, dz)
  h_prevs = [0.0, *hs[:-1]]
  return {
      'h': hs,
      'dz': dzs,
      'dwxh': sum(d * x for d, x in zip(dzs, _CELL_X)),
      'dwhh': sum(d * p for d, p in zip(dzs, h_prevs)),
      'dbh': sum(dzs),
  }


def _post_variants() -> dict[str, Stream]:
  """`post` on the base clock, subclocks and static inputs, `n` > 1, chained."""
  c = Stream([False, True, True, False, True, False, True, True, False, True])
  # Resets at active ticks 2, 6 and 9.
  r = Stream([False] * 2 + [True] + [False] * 3 + [True] + [False] * 2 + [True])
  i = counter(start=1)
  x = when(c, i)
  with reset(when(c, r)):
    sub = post(x)
    sub_n2 = post(x, n=2)
    sub_chained = post(post(x))
  with match(c) as m:
    with case(True):
      m.arm_static = post(Stream([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]))
      m.arm_n3 = post(counter(start=1), n=3)
    with case(False):
      m.arm_static = -1
      m.arm_n3 = -2
  return {
      'n1': post(i),
      'n2': post(i, n=2),
      'chained': post(post(i)),
      'static': post(Stream([5, 6, 7])),
      'static_n2': post(5, n=2),
      'static_n3': post(Stream([1, 2, 3, 4, 5, 6, 7, 8]), n=3),
      'sub': sub,
      'sub_n2': sub_n2,
      'sub_chained': sub_chained,
      'arm_static': m.arm_static,
      'arm_n3': m.arm_n3,
  }


class PostCycleTest(absltest.TestCase):
  """Recurrences through `post` under `Domain.SCOTT`."""

  def test_backfill_cycle(self):
    def prog() -> Stream:
      return _backfill_cycle(
          Stream([2, 6, 8, 5, 1, 4]),
          Stream([False, False, True, True, False, True]),
      )

    self.assertEqual(_run_scott(prog, 6), [8, 8, 8, 5, 4, 4])

  def test_backfill_cycle_with_open_last_segment(self):
    def prog() -> Stream:
      return _backfill_cycle(
          Stream([1, 2, 3, 4, 5, 6, 7]),
          Stream([False, False, True, False, True, False, False]),
      )

    self.assertEqual(_run_scott(prog, 7), [3, 3, 3, 5, 5, Bottom, Bottom])

  def test_batch_norm_with_backfill_cycles_equals_unrolled(self):
    unrolled = Scheduler.run(_batch_norm, horizon=8)
    cycles = _run_scott(_batch_norm, 8, backfill=_backfill_cycle)
    self.assertEqual(cycles, unrolled)
    self.assertEqual(cycles['mean'], [5.0, 5.0, 5.0, 4.0, 3.0, 3.0, 12.0, 12.0])
    self.assertEqual(cycles['var'], [6.0, 6.0, 6.0, 0.0, 4.0, 4.0, 4.0, 4.0])
    # A batch of 6 ticks: the unrolled version needs `max_span=5`, the cycle
    # needs nothing.
    long_batch = [False] * 5 + [True, False, True]
    unrolled = Scheduler.run(
        _batch_norm,
        horizon=8,
        backfill=functools.partial(_backfill, max_span=5),
        batch_ends=long_batch,
    )
    cycles = _run_scott(
        _batch_norm, 8, backfill=_backfill_cycle, batch_ends=long_batch
    )
    self.assertEqual(cycles, unrolled)
    self.assertEqual(cycles['mean'], [25.0 / 6] * 6 + [12.0] * 2)

  def test_rnn_single_cell_gradients(self):
    traces = _run_scott(_rnn_single_cell, len(_CELL_X))
    expected = _rnn_single_cell_reference()
    for name in ('h', 'dz'):
      with self.subTest(name=name):
        for tick, value in enumerate(expected[name]):
          self.assertAlmostEqual(traces[name][tick], value, places=12)
    for name in ('dwxh', 'dwhh', 'dbh'):
      with self.subTest(name=name):
        self.assertAlmostEqual(traces[name][-1], expected[name], places=12)

  def test_ifthenelse_does_not_cut_a_post_cycle(self):
    # `ifthenelse` reads both branches, so `post(o)` at tick k waits for `o`
    # at k + 1, which waits for `post(o)` at k + 1, up to the horizon. Only
    # `merge`, `when` and `whennot` skip the input they do not select.
    def prog() -> Stream:
      c = Stream([False, False, True, True, False, True])
      o = ifthenelse(c, Stream([2, 6, 8, 5, 1, 4]), post(lambda: o))
      return o

    self.assertEqual(_run_scott(prog, 6), [Bottom] * 6)

  def test_non_productive_cycle_terminates(self):
    def prog() -> Stream:
      o = post(lambda: o) + 1
      return o

    self.assertEqual(_run_scott(prog, 4), [Bottom] * 4)

  def test_post_variants_match_kahn(self):
    traces = assert_scott_matches_kahn(self, _post_variants, 10)
    self.assertEqual(traces['n2'], [3, 4, 5, 6, 7, 8, 9, 10, Bottom, Bottom])
    self.assertEqual(
        traces['sub'], [Absent, 3, 5, Absent, 7, Absent, 8, 10, Absent, Bottom]
    )
    self.assertEqual(
        traces['sub_n2'],
        [Absent, 5, 7, Absent, 8, Absent, 10, Bottom, Absent, Bottom],
    )
    self.assertEqual(traces['sub_chained'], traces['sub_n2'])
    self.assertEqual(traces['static'], [6, 7, 7, 7, 7, 7, 7, 7, 7, Bottom])
    self.assertEqual(traces['static_n2'], [5] * 8 + [Bottom] * 2)
    self.assertEqual(
        traces['static_n3'], [4, 5, 6, 7, 8, 8, 8, Bottom, Bottom, Bottom]
    )

  def test_stage2_dispatches_scott_post_independently_of_graph_domain(self):
    kahn_step_func = getattr(sync_primitives.post, '_psyre_step_func')
    self.assertFalse(is_any_order_step_func(kahn_step_func))
    for timing, domain in (
        (Timing.SYNC, Domain.KAHN),
        (Timing.ASYNC, Domain.KAHN),
        (Timing.SYNC, Domain.SCOTT),
        (Timing.ASYNC, Domain.SCOTT),
    ):
      with self.subTest(timing=timing, domain=domain):
        graph = build_graph(
            lambda: post(fby(0, counter())), timing=timing, domain=domain
        )
        by_op = {node.op: node for node in graph.nodes}
        # Stage-1 Graph always records the timing-indexed `post` step_func.
        self.assertIs(by_op['post'].step_func, kahn_step_func)
        self.assertTrue(by_op['post'].is_primitive('post'))
        self.assertTrue(by_op['post'].is_stateful)
        # Stage-2 `scott.step_func_for` dispatches built-in `post` to an
        # `any_order` per-tick kernel while leaving other primitives intact.
        self.assertTrue(
            is_any_order_step_func(scott.step_func_for(by_op['post']))
        )
        self.assertIs(
            scott.step_func_for(by_op['fby']),
            getattr(sync_primitives.fby, '_psyre_step_func'),
        )


def _post_n(x: Any, n: int, chained: bool) -> Stream:
  """Returns `post(x, n)`, or `n` chained `post(x)` written by hand."""
  if not chained:
    return post(x, n=n)
  for _ in range(n):
    x = post(x)
  return x


def _post_n_inputs(n: int) -> dict[str, Stream]:
  """`post(x, n)` on three inputs, outside any recurrence.

  On the base clock, on a subclock in a reset scope, and on an input with an
  unfilled slot.
  """
  c = Stream([False, True, True, False, True, False, True, True, False, True])
  r = Stream([False] * 2 + [True] + [False] * 3 + [True] + [False] * 2 + [True])
  i = counter(start=1)
  with reset(when(c, r)):
    sub = post(when(c, i), n=n)
  return {'base': post(i, n=n), 'sub': sub, 'hole': post(_with_hole(i), n=n)}


def _with_hole(i: Stream) -> Stream:
  """Returns `i` (on the base clock) with an unfilled slot at tick 2.

  The arm is active at tick 2 only, so its `post` has no next value.
  """
  with match(Stream([False, False, True] + [False] * 7)) as m:
    with case(True):
      m.hole = post(i)
    with case(False):
      m.hole = i
  return m.hole


def _recurrence(c: Any, i: Any, n: int, chained: bool) -> Stream:
  """`o = merge(c, when(c, i), whennot(c, post(o, n)))`, maybe chained."""
  o = merge(c, when(c, i), whennot(c, _post_n(lambda: o, n, chained)))
  return o


def _recurrence_on_base(n: int, chained: bool) -> Stream:
  c = Stream([False, False, False, True, False, False, False, True])
  return _recurrence(c, Stream(list(range(10, 18))), n, chained)


def _recurrence_in_reset_scope(n: int, chained: bool) -> Stream:
  a = Stream([True, True, False, True, True, False, True, True])
  c = when(a, Stream([False, False, True, False, True, False, False, True]))
  i = when(a, Stream(list(range(10, 18))))
  with reset(when(a, Stream([False, True, False, False, True] + [False] * 3))):
    return _recurrence(c, i, n, chained)


def _recurrence_in_match_arm(n: int, chained: bool) -> Stream:
  # Dynamic streams, sampled at the ticks where the arm is active.
  c = (counter() % 4) == 3
  i = counter(start=10)
  with match((counter() % 4) != 1) as m:
    with case(True):
      m.o = _recurrence(c, i, n, chained)
    with case(False):
      m.o = -1
  return m.o


def _recurrence_in_automaton_state(n: int, chained: bool) -> Stream:
  # `until` moves to the other state at the next tick: 'A' at 0 to 3, 'B'
  # at 4 to 8 (`flip` holds at 3 and 8), 'A' at 9.
  flip = (counter() % 5) == 3
  c = (counter() % 3) == 0
  i = counter(start=10)
  with automaton(init='A', name='mode') as mode:
    with state('A'):
      mode.v = _recurrence(c, i, n, chained)
      until(flip, 'B')
    with state('B'):
      mode.v = -1
      until(flip, 'A')
  return mode.v


def _recurrence_on_unfilled_input_slot(n: int, chained: bool) -> Stream:
  c = Stream([False, False, True, False, False, True] + [False] * 3 + [True])
  return _recurrence(c, _with_hole(counter(start=1)), n, chained)


def _post_under_dynamic_resets(n: int) -> dict[str, Stream]:
  """`post` in reset scopes whose resets are dynamic."""
  late = post(counter() > 100)
  with reset((counter() % 4) == 3):
    static = post(5, n=n)
  x = counter(start=10)
  with reset(late):
    base = post(x, n=n)
  c = Stream([True, False, True, True, False, True])
  x_sub = when(c, x)
  with reset(when(c, late)):
    sub = post(x_sub, n=n)
  return {'static': static, 'base': base, 'sub': sub}


_POST_N_STATIC_INPUTS: dict[str, Callable[[], Any]] = {
    'constant': lambda: 5,
    'sequence': lambda: Stream([1, 2, 3, 4, 5, 6, 7, 8]),
    'periodic': lambda: Stream.periodic([1], [2, 3]),
    # Static once the optimizer folds `when(True, ...)`.
    'folded': lambda: when(Stream(True), Stream([1, 2, 3, 4, 5, 6, 7, 8])),
}


class PostNTest(absltest.TestCase):
  """`post(x, n)` under `Domain.SCOTT`: one node, as under `Domain.KAHN`."""

  def test_static_inputs_equal_kahn(self):
    def prog(source: str, n: int) -> Stream:
      return post(_POST_N_STATIC_INPUTS[source](), n=n)

    # Each input below the horizon of 6 ticks. `post` at k gives the input at
    # k + n, and `Bottom` where k + n is at or past the horizon.
    below_horizon = {
        'constant': [5] * 6,
        'sequence': [1, 2, 3, 4, 5, 6],
        'periodic': [1, 2, 3, 2, 3, 2],
        'folded': [1, 2, 3, 4, 5, 6],
    }
    for source in _POST_N_STATIC_INPUTS:
      for n in (1, 2, 3):
        with self.subTest(source=source, n=n):
          kahn = Scheduler.run(prog, horizon=6, source=source, n=n)
          scott = Scheduler.run(
              prog, horizon=6, domain=Domain.SCOTT, source=source, n=n
          )
          self.assertEqual(scott, kahn)
          self.assertEqual(scott, below_horizon[source][n:] + [Bottom] * n)
          (post_node,) = [
              node for node in Scheduler.graph.nodes if node.op == 'post'
          ]
          self.assertTrue(post_node.inputs[0].static)
    # One node and a chain of two give the same values.
    for domain in Domain:
      with self.subTest(domain=domain):
        for prog_n in (lambda: post(5, n=2), lambda: post(post(5))):
          self.assertEqual(
              Scheduler.run(prog_n, horizon=6, domain=domain),
              [5, 5, 5, 5, Bottom, Bottom],
          )
        self.assertEqual(
            Scheduler.run(
                lambda: post([10, 20, 30, 40]), horizon=4, domain=domain
            ),
            [20, 30, 40, Bottom],
        )

  def test_scott_matches_kahn_outside_recurrences(self):
    a, b = Absent, Bottom
    # `hole` is 1, 2, ..., 10 with tick 2 unknown. On the base clock,
    # `post(hole, n)` at k is `hole[k + n]`, read without the slots in
    # between: unknown at k = 2 - n and past the horizon only.
    for n, expected in (
        (
            2,
            {
                'base': [3, 4, 5, 6, 7, 8, 9, 10, b, b],
                'sub': [a, 5, 7, a, 8, a, 10, b, a, b],
                'hole': [b, 4, 5, 6, 7, 8, 9, 10, b, b],
            },
        ),
        (
            3,
            {
                'base': [4, 5, 6, 7, 8, 9, 10, b, b, b],
                'sub': [a, 7, 8, a, 10, a, b, b, a, b],
                'hole': [4, 5, 6, 7, 8, 9, 10, b, b, b],
            },
        ),
    ):
      with self.subTest(n=n):
        self.assertEqual(
            assert_scott_matches_kahn(self, _post_n_inputs, 10, n=n), expected
        )

  def test_single_node_does_not_read_the_slots_it_skips(self):
    # `o[2] = 12`, and `o[0] = post(o, n=2)[0] = o[2]`. The node finds tick 2
    # from its clock and does not read `o[1] = o[3] = o[5]`, which is past
    # the horizon. Two chained `post` do not read it either.
    def cycle(chained: bool) -> Stream:
      c = Stream([False, False, True, False])
      i = Stream([10, 11, 12, 13])
      o = merge(c, when(c, i), whennot(c, _post_n(lambda: o, 2, chained)))
      return o

    # `hole` is 1, 2, ..., 10 with tick 2 unknown: `post(hole, n=2)` at k is
    # `hole[k + 2]`, unknown at k = 0 only.
    def hole(chained: bool) -> Stream:
      return _post_n(_with_hole(counter(start=1)), 2, chained)

    for chained in (False, True):
      with self.subTest(chained=chained):
        self.assertEqual(
            _run_scott(cycle, 4, chained=chained), [12, Bottom, 12, Bottom]
        )
        self.assertEqual(
            _run_scott(hole, 10, chained=chained)[:3], [Bottom, 4, 5]
        )

  def test_equals_chained_posts_in_recurrences(self):
    # Each program is `o = merge(c, when(c, i), whennot(c, post(o, n)))` on
    # some clock. At an active tick, `o` is `i` where `c` holds, else `o` at
    # the `n`-th active tick after it (`Bottom` past the horizon); the
    # expected traces below follow that rule, the active ticks being listed
    # for each program.
    a, b = Absent, Bottom
    cases = {
        # Active everywhere; `c` holds at 3 and 7.
        'base': (
            _recurrence_on_base,
            8,
            {
                2: [b, 13, b, 13, b, 17, b, 17],
                3: [13, 17, b, 13, 17, b, b, 17],
            },
        ),
        # Active at 0, 1, 3, 4, 6, 7; `c` holds at 4 and 7 among them.
        'reset_scope': (
            _recurrence_in_reset_scope,
            8,
            {
                2: [b, 14, a, b, 14, a, b, 17],
                3: [14, b, a, 17, 14, a, b, 17],
            },
        ),
        # Arm active at 0, 2, 3, 4, 6, 7, 8, 10, 11 (`-1` elsewhere); `c`
        # holds at 3, 7 and 11.
        'match_arm': (
            _recurrence_in_match_arm,
            12,
            {
                2: [13, -1, 17, 13, 17, -1, 21, 17, 21, -1, b, 21],
                3: [b, -1, b, 13, b, -1, b, 17, b, -1, b, 21],
            },
        ),
        # State 'A' at 0 to 3 and at 9 (`-1` elsewhere); `c` holds at 0, 3
        # and 9.
        'automaton_state': (
            _recurrence_in_automaton_state,
            10,
            {
                2: [10, 13, 19, 13, -1, -1, -1, -1, -1, 19],
                3: [10, 19, b, 13, -1, -1, -1, -1, -1, 19],
            },
        ),
        # Active everywhere; `c` holds at 2, 5 and 9, where `i` is unknown,
        # 6 and 10.
        'unfilled_input_slot': (
            _recurrence_on_unfilled_input_slot,
            10,
            {
                2: [b, 6, b, 6, b, 6, b, 10, b, 10],
                3: [10, b, b, 10, b, 6, 10, b, b, 10],
            },
        ),
    }
    for name, (prog, horizon, expected) in cases.items():
      for n in (2, 3):
        with self.subTest(prog=name, n=n):
          single = _run_scott(prog, horizon, n=n, chained=False)
          chained = _run_scott(prog, horizon, n=n, chained=True)
          self.assertEqual(single, expected[n])
          self.assertEqual(chained, expected[n])

  def test_dynamic_resets_match_kahn(self):
    # Over 6 ticks, `late` is False and then unknown at tick 5. At tick k the
    # node needs to know whether it is active at the ticks after k, not the
    # values of its resets there.
    a, b = Absent, Bottom
    for n, expected in (
        (
            1,
            {
                # The constant has no value where k + n is at or past the
                # horizon, as under Kahn.
                'static': [5, 5, 5, 5, 5, b],
                # Counter from 10: `post` at k is the value at k + 1.
                'base': [11, 12, 13, 14, 15, b],
                # Active at 0, 2, 3, 5, where the counter is 10, 12, 13, 15.
                'sub': [12, a, 13, 15, a, b],
            },
        ),
        (
            2,
            {
                'static': [5, 5, 5, 5, b, b],
                'base': [12, 13, 14, 15, b, b],
                'sub': [13, a, 15, b, a, b],
            },
        ),
    ):
      with self.subTest(n=n):
        self.assertEqual(
            assert_scott_matches_kahn(self, _post_under_dynamic_resets, 6, n=n),
            expected,
        )

  def test_n_is_validated(self):
    for domain in Domain:
      with self.subTest(domain=domain):
        with self.assertRaisesRegex(ValueError, 'post n'):
          build_graph(lambda: post(counter(), n=0), domain=domain)


def _post_in_nested_match(conditions: list[Stream]) -> Stream:
  """`post(counter())` in nested `match`, where every condition holds.

  Args:
    conditions: The condition of each `match`, outermost first. Where the
      condition of level `i` (from 1) does not hold, the arm gives `-i`.

  Returns:
    The output of the outermost `match`.
  """
  c = counter()

  def level(depth: int) -> Stream:
    with match(conditions[depth]) as m:
      with case(True):
        if depth == len(conditions) - 1:
          m.o = post(c)
        else:
          m.o = level(depth + 1)
      with case(False):
        m.o = -(depth + 1)
    return m.o

  return level(0)


class PostInNestedMatchTest(absltest.TestCase):
  """`post` on a clock of several steps: active where every condition holds.

  Conditions computed outside the `match` are on the base clock, and the clock
  checker names the steps by them: the condition of an inner step can then
  hold at a tick where an outer one does not.
  """

  def test_two_levels_match_kahn(self):
    # Active at 0, 1, 2, 3, 5 and 7. `post` at 5 is the counter at 7: at 6
    # the inner condition holds, but not the outer one.
    def prog() -> Stream:
      return _post_in_nested_match([counter() != 6, counter() != 4])

    self.assertEqual(
        assert_scott_matches_kahn(self, prog, 8),
        [1, 2, 3, 5, -2, 7, -1, Bottom],
    )

  def test_three_levels_match_kahn(self):
    # Active at 0, 1, 2, 5 and 7: the middle condition does not hold at 3,
    # the inner one at 4, the outer one at 6. `post` at 2 is the counter at
    # 5: at 3 the inner condition holds, but not the middle one.
    def prog() -> Stream:
      return _post_in_nested_match(
          [counter() != 6, counter() != 3, counter() != 4]
      )

    self.assertEqual(
        assert_scott_matches_kahn(self, prog, 8),
        [1, 2, 5, -2, -3, 7, -1, Bottom],
    )

  def test_static_middle_condition(self):
    # The static middle condition is read at the ticks where the outer one
    # holds (0, 2, 3, ...), and holds at 0 and 2 only. Active at 0 only, so
    # `post` at 0 has no value, although the inner condition holds at 1.
    # Under Kahn, the `match` waits at 0 for that value and gives only
    # `Bottom`.
    def prog() -> Stream:
      return _post_in_nested_match(
          [counter() != 1, Stream([True, True, False]), counter() != 2]
      )

    self.assertEqual(
        Scheduler.run(prog, horizon=8, domain=Domain.SCOTT),
        [Bottom, -1, -3, -2, -2, -2, -2, -2],
    )
    self.assertEqual(Scheduler.run(prog, horizon=8), [Bottom] * 8)


class AnyOrderTest(absltest.TestCase):
  """The `any_order` keyword of `@psyre_loop`."""

  def test_keyword_defaults_to_false(self):
    @psyre_loop
    async def plain(o_port, i_port):
      o_port.push(await pull(i_port))

    @psyre_loop(stateful=True)
    def with_memory(o_port, i_port):
      return sync_primitives.fby_step_1(o_port, None, i_port)

    @psyre_loop(any_order=True)
    async def per_tick(o_port, i_port):
      o_port.push(await pull(i_port))

    for wrapper, marked in (
        (plain, False),
        (with_memory, False),
        (per_tick, True),
        *((getattr(sync_primitives, op), False) for op in ('fby', 'when')),
    ):
      with self.subTest(op=wrapper.__name__):
        step_func = getattr(wrapper, '_psyre_step_func')
        self.assertIs(is_any_order_step_func(step_func), marked)

  def test_plain_step_func_runs_per_tick_under_scott_only(self):
    ports: list[Any] = []

    @psyre_loop(any_order=True)
    async def next_value(o_port, i_port):
      ports.append(o_port)
      i_port.index = o_port.index + 1
      o_port.push(await pull(i_port))

    traces = {}
    for domain in Domain:
      ports.clear()
      traces[domain] = Scheduler.run(
          lambda: next_value(counter()), horizon=4, domain=domain
      )
      # Under Scott each tick gets its own output port, starting at its tick;
      # under Kahn one port serves the whole run, in tick order.
      self.assertLen(
          {id(port) for port in ports}, 4 if domain is Domain.SCOTT else 1
      )
    self.assertEqual(traces[Domain.KAHN], [1, 2, 3, Bottom])
    self.assertEqual(traces[Domain.SCOTT], traces[Domain.KAHN])

    # Computed per tick, it can also close a cycle, as `post` does. The
    # causality check only knows that the input of the builtin `post` is not
    # instantaneous, so such a cycle runs with the check switched off.
    def cycle() -> Stream:
      c = Stream([False, False, True, True, False, True])
      o = merge(
          c,
          when(c, Stream([2, 6, 8, 5, 1, 4])),
          whennot(c, next_value(lambda: o)),
      )
      return o

    with self.assertRaises(CausalityError):
      _run_scott(cycle, 6)
    self.assertEqual(
        _run_scott(cycle, 6, causality_analysis=False), [8, 8, 8, 5, 4, 4]
    )

  def test_generator_step_func_runs_per_tick_under_scott_only(self):
    log: list[tuple[str, int, Any]] = []

    @psyre_loop(any_order=True)
    async def lookahead(o_port, i_port):
      """A user `post`: the next present value of the input."""
      created_at = o_port.index
      log.append(('create', created_at, None))
      try:
        while True:
          start = yield
          log.append(('step', o_port.index, start))
          if start is Absent:
            o_port.push(Absent)
            continue
          i_port.index = o_port.index + 1
          while (value := await pull(i_port)) is Absent:
            pass
          o_port.push(value)
      finally:
        log.append(('close', created_at, None))

    def prog() -> Stream:
      c = Stream([False, True, True, False, True, False])
      x = when(c, counter(start=1))
      with reset(when(c, Stream(False))):
        return lookahead(x)

    def entries(kind: str) -> list[tuple[int, Any]]:
      return [(tick, value) for k, tick, value in log if k == kind]

    kahn = Scheduler.run(prog, horizon=6)
    self.assertEqual(kahn, [Absent, 3, 5, Absent, Bottom, Bottom])
    # In order: one generator, restarted at its first active tick only.
    self.assertEqual(entries('create'), [(0, None)])
    self.assertEqual(
        entries('step'),
        [(0, Absent), (1, True), (2, False), (3, Absent), (4, False)],
    )
    self.assertEqual(entries('close'), [(0, None)])

    log.clear()
    scott_trace = Scheduler.run(prog, horizon=6, domain=Domain.SCOTT)
    # The same values, and the slot after the end of the trace.
    self.assertEqual(scott_trace, [Absent, 3, 5, Absent, Bottom, Absent])
    # Per tick: one generator per tick, stepped once with `True` or `Absent`,
    # and closed, including the one still waiting at tick 4 when the run ends.
    self.assertEqual(
        sorted(entries('step')),
        [(0, Absent), (1, True), (2, True), (3, Absent), (4, True),
         (5, Absent)],
    )
    self.assertEqual(sorted(entries('create')), [(k, None) for k in range(6)])
    self.assertEqual(sorted(entries('close')), sorted(entries('create')))

  def test_generator_step_func_asks_for_a_later_active_tick(self):
    log: list[tuple[int, int]] = []
    closed: list[int] = []

    @psyre_loop(any_order=True)
    async def next_two(o_port, i_port):
      """At an active tick, the two active ticks after it."""
      del i_port  # Only puts the node on the clock of its input.
      tick = o_port.index
      try:
        if (yield) is Absent:
          o_port.push(Absent)
          return
        first = await nth_active_tick(o_port, 1)
        log.append((tick, first))
        o_port.push((first, await nth_active_tick(o_port, 2)))
      finally:
        closed.append(tick)

    # On the base clock every tick is active, but a tick at or past the horizon
    # is never known: at ticks 2 and 3 the generator asks for one, and waits.
    self.assertEqual(
        Scheduler.run(
            lambda: next_two(counter()), horizon=4, domain=Domain.SCOTT
        ),
        [(1, 2), (2, 3), Bottom, Bottom],
    )
    self.assertCountEqual(log, [(0, 1), (1, 2), (2, 3)])
    self.assertCountEqual(closed, range(4))

    # On the clock of `c` = F, T, T, F, T, T. At ticks 4 and 5 the generator
    # asks for a tick past the horizon, and waits.
    def sub() -> Stream:
      c = (counter() % 3) != 0
      x = when(c, counter())
      with reset(when(c, (counter() % 2) == 0)):
        return next_two(x)

    log.clear()
    closed.clear()
    self.assertEqual(
        Scheduler.run(sub, horizon=6, domain=Domain.SCOTT),
        [Absent, (2, 4), (4, 5), Absent, Bottom, Bottom],
    )
    self.assertCountEqual(log, [(1, 2), (2, 4), (4, 5)])
    self.assertCountEqual(closed, range(6))

  def test_nth_active_tick_raises_under_kahn(self):
    @psyre_loop(any_order=True)
    async def next_active(o_port, i_port):
      del i_port  # Only puts the node on the clock of its input.
      while True:
        if (yield) is Absent:
          o_port.push(Absent)
          continue
        o_port.push(await nth_active_tick(o_port, 1))

    self.assertEqual(
        Scheduler.run(
            lambda: next_active(counter()), horizon=3, domain=Domain.SCOTT
        ),
        [1, 2, Bottom],
    )
    with self.assertRaises(ExceptionGroup) as ctx:
      Scheduler.run(lambda: next_active(counter()), horizon=3)
    self.assertLen(ctx.exception.exceptions, 1)
    self.assertIsInstance(ctx.exception.exceptions[0], RuntimeError)
    self.assertIn(
        'nth_active_tick() requires a Domain.SCOTT run',
        str(ctx.exception.exceptions[0]),
    )

  def test_nth_active_tick_raises_without_an_any_order_generator(self):
    # The engine knows the clock of the node of an async generator marked
    # `any_order` only: any other step function that asks raises, whether it
    # runs per tick (`plain`) or in tick order (`unmarked`).
    @psyre_loop(any_order=True)
    async def plain(o_port, i_port):
      del i_port  # Only puts the node on the clock of its input.
      o_port.push(await nth_active_tick(o_port, 1))

    @psyre_loop
    async def unmarked(o_port, i_port):
      del i_port  # Only puts the node on the clock of its input.
      while True:
        if (yield) is Absent:
          o_port.push(Absent)
          continue
        o_port.push(await nth_active_tick(o_port, 1))

    def error_of(op: Callable[..., Stream]) -> Exception:
      with self.assertRaises(ExceptionGroup) as ctx:
        Scheduler.run(lambda: op(counter()), horizon=3, domain=Domain.SCOTT)
      self.assertLen(ctx.exception.exceptions, 1)
      return ctx.exception.exceptions[0]

    for op in (plain, unmarked):
      with self.subTest(op=op.__name__):
        error = error_of(op)
        self.assertIsInstance(error, RuntimeError)
        self.assertRegex(str(error), r'nth_active_tick\(\).*any_order=True')

  def test_nth_active_tick_validates_n(self):
    @psyre_loop(any_order=True)
    async def ask(o_port, i_port, *, n):
      del i_port  # Only puts the node on the clock of its input.
      if (yield) is Absent:
        o_port.push(Absent)
        return
      o_port.push(await nth_active_tick(o_port, n))

    def prog(n: int, on_subclock: bool) -> Stream:
      x = counter()
      with reset(False):
        return ask(when(x % 2 == 0, x) if on_subclock else x, n=n)

    for n in (0, -1):
      for on_subclock in (False, True):
        with self.subTest(n=n, on_subclock=on_subclock):
          with self.assertRaises(ExceptionGroup) as ctx:
            Scheduler.run(
                prog,
                horizon=4,
                domain=Domain.SCOTT,
                n=n,
                on_subclock=on_subclock,
            )
          self.assertLen(ctx.exception.exceptions, 1)
          error = ctx.exception.exceptions[0]
          self.assertIsInstance(error, ValueError)
          self.assertEqual(str(error), f'n must be an integer >= 1, got {n}.')

  def test_per_tick_generators_closed_when_run_fails(self):
    created: list[int] = []
    closed: list[int] = []

    @psyre_loop(any_order=True)
    async def lookahead(o_port, i_port, *, offset: int = 1):
      tick = o_port.index
      created.append(tick)
      try:
        while True:
          if (yield) is Absent:
            o_port.push(Absent)
            continue
          i_port.index = o_port.index + offset
          o_port.push(await pull(i_port))
      finally:
        closed.append(tick)

    @psyre_comb
    def fail_at_three(v):
      if v == 3:
        raise ValueError('boom')
      return v

    # Under pull-on-demand, `fail_at_three` fails at tick 2 before tick 3 of
    # `lookahead` is demanded; every created generator is closed.
    with self.assertRaises(ExceptionGroup) as ctx:
      Scheduler.run(
          lambda: fail_at_three(lookahead(counter())),
          horizon=5,
          domain=Domain.SCOTT,
      )
    self.assertIsInstance(ctx.exception.exceptions[0], ValueError)
    self.assertEqual(created, [0, 1, 2])
    self.assertCountEqual(closed, created)

    # Suspended per-tick generators waiting past the horizon are also unwound
    # when a sibling output fails.
    created.clear()
    closed.clear()

    def prog_with_suspended() -> dict[str, Stream]:
      c = counter()
      return {'stuck': lookahead(c, offset=5), 'fail': fail_at_three(c)}

    with self.assertRaises(ExceptionGroup) as ctx:
      Scheduler.run(prog_with_suspended, horizon=5, domain=Domain.SCOTT)
    self.assertIsInstance(ctx.exception.exceptions[0], ValueError)
    self.assertEqual(created, [0, 1, 2, 3])
    self.assertCountEqual(closed, created)


if __name__ == '__main__':
  absltest.main()
