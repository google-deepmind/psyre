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
slots.
"""

import asyncio
from collections.abc import Callable, Iterator, Mapping
import random
from typing import Any
from unittest import mock
import unittest

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre import scott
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
    merge,
    post,
    prefix_sum,
    psyre_comb,
    psyre_loop,
    psyre_node,
    psyre_sequ,
    pull,
    reset,
    when,
    whennot,
)
from psyre.match import case, last, match
from psyre.math import random_stream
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


def _batch_norm() -> dict[str, Stream]:
  """Batch normalization with two `backfill`s (arXiv:2311.16977, Fig. 17)."""
  batch_end = Stream([False, False, True, True, False, True, False, True])
  x = Stream([2.0, 5.0, 8.0, 4.0, 1.0, 5.0, 10.0, 14.0])
  cnt = 1 + _fby_end(batch_end, 0, lambda: cnt)
  batch_sum = x + _fby_end(batch_end, 0.0, lambda: batch_sum)
  mean = _backfill(batch_sum / cnt, batch_end, name='mean')
  var_sum = (x - mean) * (x - mean) + _fby_end(
      batch_end, 0.0, lambda: var_sum
  )
  var = _backfill(var_sum / cnt, batch_end, name='var')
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
  """`backfill` written as a cycle through `post`: stays undefined."""
  c = Stream([False, False, True])
  i = Stream([1, 2, 3])
  o = merge(c, when(c, i), whennot(c, post(lambda: o)))
  return o


class ScottEngineTest(absltest.TestCase):
  """Behaviour of the Scott engine itself."""

  def test_domain_guard(self):
    with self.assertRaisesRegex(NotImplementedError, 'Timing.ASYNC'):
      Scheduler.run(_lustre_basics, timing=Timing.ASYNC, domain=Domain.SCOTT)
    with self.assertRaisesRegex(NotImplementedError, 'Timing.ASYNC'):
      build_graph(_lustre_basics, timing=Timing.ASYNC, domain=Domain.SCOTT)
    with self.assertRaisesRegex(NotImplementedError, 'Timing.ASYNC'):
      Scheduler(Timing.ASYNC, domain=Domain.SCOTT)
    graph = build_graph(_lustre_basics, domain=Domain.SCOTT)
    self.assertIs(graph.domain, Domain.SCOTT)
    traces = Scheduler.run_graph(graph, horizon=8)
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
        'psyre.scheduler.ScottEngine', side_effect=ValueError('no engine')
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

    self.assertEqual(
        Scheduler.run(lambda: sleepy(counter()), horizon=3), [0, 1, 2]
    )
    with self.assertRaises(ExceptionGroup) as ctx:
      Scheduler.run(lambda: sleepy(counter()), horizon=3, domain=Domain.SCOTT)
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

  def test_post_cycle_stays_undefined_and_run_terminates(self):
    engines: list[scott.ScottEngine] = []
    run = scott.ScottEngine.run

    def spy(engine: scott.ScottEngine) -> None:
      engines.append(engine)
      run(engine)

    with mock.patch.object(scott.ScottEngine, 'run', spy):
      trace = Scheduler.run(
          _post_cycle,
          horizon=3,
          domain=Domain.SCOTT,
          causality_analysis=False,
      )
    # `post` runs its ticks in order: at tick 0 it waits for `o` at 0.
    self.assertEqual(trace, [Bottom, Bottom, 3])
    self.assertFalse(Scheduler.deadlocked)
    (engine,) = engines
    by_op = {(comp.node.op, comp.tick): comp for comp in engine.suspended()}
    self.assertCountEqual(
        by_op,
        [('post', 0), ('whennot', 0), ('merge', 0), ('whennot', 1),
         ('merge', 1)],
    )
    merge_out = by_op['merge', 0].node.output.id
    self.assertEqual(by_op['post', 0].waiting, (merge_out, 0))
    for comp in engine.suspended():
      self.assertIsNotNone(comp.waiting)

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

  def test_post_generator_that_stops_ends_cleanly(self):
    # `post` stops its generator when its static input reaches the horizon.
    # Its remaining slots stay unfilled, and only the computations that read
    # them stay suspended.
    engines: list[scott.ScottEngine] = []
    run = scott.ScottEngine.run

    def spy(engine: scott.ScottEngine) -> None:
      engines.append(engine)
      run(engine)

    def prog() -> dict[str, Stream]:
      p = post(5, n=2)
      return {'p': p, 'q': p + 1}

    for domain in Domain:
      with self.subTest(domain=domain):
        with mock.patch.object(scott.ScottEngine, 'run', spy):
          traces = Scheduler.run(prog, horizon=6, domain=domain)
        self.assertEqual(traces['p'], [5, 5, 5, 5, Bottom, Bottom])
        self.assertEqual(traces['q'], [6, 6, 6, 6, Bottom, Bottom])
        self.assertFalse(Scheduler.deadlocked)
    (engine,) = engines
    suspended = engine.suspended()
    self.assertEqual([comp.tick for comp in suspended], [4, 5])
    for comp in suspended:
      self.assertFalse(comp.node.is_primitive('post'))
      self.assertEqual(comp.waiting, (comp.node.inputs[0].id, comp.tick))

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


if __name__ == '__main__':
  absltest.main()
