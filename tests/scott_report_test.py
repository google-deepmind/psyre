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
"""Tests for the report of unknown values after a `Domain.SCOTT` run.

A slot of a requested output that is still unfilled when the run ends is either
cut by the horizon (`Scheduler.truncated`) or caught in a circular wait
(`Scheduler.deadlocked`), as `psyre.scott.RuntimeEngine.unfinished` tells.
Programs run under `Timing.SYNC` and `Domain.SCOTT` with the default arguments
of `Scheduler.run` unless stated.
"""

# pylint: disable=undefined-variable,used-before-assignment

from collections.abc import Callable
import logging
from typing import Any
from unittest import mock

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre import scott, sync_primitives
from psyre.analysis import CausalityError, causal_node_order
from psyre.builder import build_graph, lower_resets
from psyre.clock import check_clocks
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    Timing,
    active_scheduler,
    counter,
    fby,
    ifthenelse,
    logger,
    merge,
    post,
    prefix_sum,
    psyre_comb,
    psyre_loop,
    pull,
    wait_horizon,
    when,
    whennot,
)
from psyre.match import case, match
from psyre.scheduler import Scheduler
from psyre.scott import Verdict
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


def _run(prog: Callable[[], Any], horizon: int, **kwargs: Any) -> Any:
  """Runs `prog` under `Domain.SCOTT`."""
  return Scheduler.run(prog, horizon=horizon, domain=Domain.SCOTT, **kwargs)


def _run_with_engine(
    prog: Callable[[], Any], horizon: int, **kwargs: Any
) -> tuple[Any, scott.RuntimeEngine]:
  """Runs `prog` under `Domain.SCOTT`; returns its traces and its engine."""
  engines: list[scott.RuntimeEngine] = []
  advance = scott.RuntimeEngine.advance

  def spy(engine: scott.RuntimeEngine, target_horizon: int) -> None:
    engines.append(engine)
    advance(engine, target_horizon)

  with mock.patch.object(scott.RuntimeEngine, 'advance', spy):
    traces = _run(prog, horizon, **kwargs)
  (engine,) = engines
  return traces, engine


def _output_stream() -> Stream:
  """Returns the output stream of the last run."""
  graph = Scheduler.graph
  return graph.resolve_stream(graph.output)


_REPORTS = ('Deadlock detected', 'Truncated by the horizon')


def _reports(records: list[logging.LogRecord]) -> list[str]:
  """Returns the report lines among `records`."""
  return [
      msg for rec in records if (msg := rec.getMessage()).startswith(_REPORTS)
  ]


@psyre_comb
def _plus_one(v):
  return v + 1


def _post_plus_one_cycle() -> Stream:
  """`o = post(o) + 1`: well delayed, but no value is ever defined."""
  o = post(lambda: o) + 1
  return o


def _post_fby_cycle() -> Stream:
  """`o = post(fby(0, o))`: each value waits for itself."""
  o = post(fby(0, lambda: o))
  return o


def _backfill(i: list[int], c: list[bool]) -> Callable[[], Stream]:
  """The recursive `backfill` of the paper, on inputs `i` and `c`."""

  def prog() -> Stream:
    bp = Stream(c)
    o = merge(bp, when(bp, Stream(i)), whennot(bp, post(lambda: o)))
    return o

  return prog


# On the paper's inputs.
_paper_backfill = _backfill(
    [2, 6, 8, 5, 1, 4], [False, False, True, True, False, True]
)


def _look_ahead() -> dict[str, Stream]:
  """A plain `post(x)`, and `x` itself."""
  x = counter(name='x')
  return {'p': post(x), 'x': x}


def _post_in_match_arm() -> Stream:
  """`post(counter(), n=2)` in an arm of a `match`, on a subclock."""
  c = Stream([True, False, True, True, False, True])
  with match(c) as m:
    with case(True):
      m.out = post(counter(), n=2)
    with case(False):
      m.out = -1
  return m.out


def _stopping_post() -> dict[str, Stream]:
  """The `post` of `sync_primitives` on a constant, and a reader of it."""
  p = sync_primitives.post(5, n=2)
  return {'p': p, 'q': p + 1}


def _ifthenelse_post_cycle() -> Stream:
  """`o = ifthenelse(c, i, post(o))`."""
  c = Stream([False, False, True, True, False, True])
  o = ifthenelse(c, Stream([2, 6, 8, 5, 1, 4]), post(lambda: o))
  return o


def _increment_cycle() -> Stream:
  """`o = o + 1`: a cycle with no delay."""
  o = _plus_one(lambda: o)
  return o


def _prefix_sum_cycle() -> Stream:
  """`o = prefix_sum(o)`: a cycle with no delay through a memory node."""
  o = prefix_sum(lambda: o)
  return o


# The programs of `tests/analysis_test.py` and `tests/sync_test.py` that
# deadlock under `Domain.KAHN` when the causality check is off.


def _cyclic_sync_or_kahn() -> Stream:
  a = ifthenelse(True, lambda: b, 0)
  b = a + 1
  return a


def _instantaneous_cycle_with_progress() -> tuple[Stream, Stream, Stream]:
  a = ifthenelse(True, lambda: b, 0)
  b = a + 1
  healthy = prefix_sum(counter(start=1))
  return a, b, healthy


def _delayed_cycle() -> Stream:
  trigger = Stream([False, False, True, False, False])
  x = merge(
      trigger,
      when(trigger, lambda: x + 1),
      whennot(trigger, counter(start=10)),
  )
  return x


class VerdictTest(absltest.TestCase):
  """Why slots of the requested outputs are unfilled, and the flags."""

  def test_non_productive_cycle_is_cut_by_the_horizon(self):
    # A finite horizon cannot tell this cycle from one that needs a longer
    # horizon: `post` at tick k waits for tick k + 1, up to the horizon.
    with self.assertLogs(logger, level=logging.DEBUG) as logs:
      self.assertEqual(_run(_post_plus_one_cycle, 4), [Bottom] * 4)
    self.assertFalse(Scheduler.deadlocked)
    self.assertTrue(Scheduler.truncated)
    self.assertEqual(
        _reports(logs.records),
        [
            'Truncated by the horizon: 4 unfilled slot(s) of the requested '
            'outputs wait for ticks at or beyond the horizon (4)'
        ],
    )

  def test_cycle_through_fby_and_post_is_circular(self):
    with self.assertLogs(logger, level=logging.DEBUG) as logs:
      traces, engine = _run_with_engine(_post_fby_cycle, 4)
    self.assertEqual(traces, [Bottom] * 4)
    self.assertTrue(Scheduler.deadlocked)
    self.assertTrue(Scheduler.truncated)
    deadlock, truncation = _reports(logs.records)
    self.assertRegex(
        deadlock,
        r'^Deadlock detected: 3 unfilled slot\(s\) of the requested outputs: '
        r'circular wait fby#\d+ -> post#\d+ -> fby#\d+ \(fby#\d+ runs its '
        r'ticks in order and sits on a backward cycle\)$',
    )
    self.assertEqual(
        truncation,
        'Truncated by the horizon: 1 unfilled slot(s) of the requested '
        'outputs wait for ticks at or beyond the horizon (4)',
    )
    # Every slot but the last: `post` at tick 3 has its next active tick at
    # the horizon, so it waits for its own slot there, which is never
    # computed.
    stream = _output_stream()
    whys = engine.unfinished(stream)
    self.assertEqual(sorted(whys), [0, 1, 2, 3])
    for tick in (0, 1, 2):
      self.assertIs(whys[tick].verdict, Verdict.CIRCULAR)
      self.assertIsNone(whys[tick].end)
      self.assertCountEqual(
          [(comp.node.op, comp.tick) for comp in whys[tick].cycle],
          [('fby', 0), ('post', 0)],
      )
    self.assertIs(whys[3].verdict, Verdict.HORIZON)
    self.assertEqual(whys[3].end, (stream.id, 4))

  def test_backfill_with_open_last_segment(self):
    prog = _backfill(
        [1, 2, 3, 4, 5, 6, 7], [False, False, True, False, True, False, False]
    )
    self.assertEqual(_run(prog, 7), [3, 3, 3, 5, 5, Bottom, Bottom])
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)

  def test_recursive_backfill_avoids_unselected_final_post(self):
    traces, engine = _run_with_engine(_paper_backfill, 6)
    self.assertEqual(traces, [8, 8, 8, 5, 4, 4])
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    # At tick 5, `c[5]` is True, so `merge@5` never demands the `False` arm's
    # `post@5` under pull-on-demand per-slot evaluation.
    self.assertEqual(engine.suspended(), [])
    self.assertEqual(engine.unfinished(_output_stream()), {})

  def test_demanded_internal_post_suspended_does_not_set_truncated(self):
    # `fby(0, post(counter()))` fills all 4 requested output slots (`[0, 1, 2,
    # 3]`) before pulling `post@3` for next tick's state; the suspended
    # internal `post@3` waits at the horizon without setting `truncated`.
    traces, engine = _run_with_engine(lambda: fby(0, post(counter())), 4)
    self.assertEqual(traces, [0, 1, 2, 3])
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    self.assertEqual(engine.unfinished(_output_stream()), {})
    (post_comp,) = [
        comp for comp in engine.suspended() if comp.node.op == 'post'
    ]
    self.assertEqual(post_comp.tick, 3)
    whys = engine.unfinished(post_comp.node.output)
    self.assertEqual(list(whys), [3])
    self.assertIs(whys[3].verdict, Verdict.HORIZON)
    self.assertEqual(whys[3].end, (post_comp.node.output.id, 4))

    # Same contract under `Domain.KAHN`: requesting only `'x'` ignores the
    # truncated unrequested `'p'` output.
    self.assertEqual(
        Scheduler.run(
            _look_ahead, horizon=4, domain=Domain.KAHN, streams=('x',)
        ),
        {'x': [0, 1, 2, 3]},
    )
    self.assertFalse(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)

  def test_in_order_wait_horizon_driver_reports_horizon_verdict(self):
    @psyre_loop
    async def wait_next_tick(o_port, i_port):
      while True:
        if (yield) is Absent:
          o_port.push(Absent)
          continue
        await wait_horizon(o_port.index + 1)
        o_port.push((await pull(i_port)) + 10)

    traces, engine = _run_with_engine(lambda: wait_next_tick(counter()), 3)
    self.assertEqual(traces, [10, 11, Bottom])
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)
    out = _output_stream()
    whys = engine.unfinished(out)
    self.assertEqual(list(whys), [2])
    self.assertIs(whys[2].verdict, Verdict.HORIZON)
    self.assertEqual(whys[2].end, (out.id, 3))
    self.assertIn('at or beyond the horizon', engine.describe(whys[2]))

  def test_look_ahead_counts_on_requested_outputs_only(self):
    traces = _run(_look_ahead, 4)
    self.assertEqual(traces, {'p': [1, 2, 3, Bottom], 'x': [0, 1, 2, 3]})
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)
    # The same program, `x` only: the slot of `post` is not requested.
    self.assertEqual(_run(_look_ahead, 4, streams=('x',)), {'x': [0, 1, 2, 3]})
    self.assertFalse(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)

  def test_post_at_the_horizon_is_cut_on_every_clock(self):
    # A tick at or past the horizon is never known, on the base clock as on a
    # subclock, for a constant input as for a computed one: a `post` whose
    # `n`-th next active tick is there waits for its own slot at the horizon.
    # The Kahn run ends cleanly.
    for name, prog, kahn, expected, unknown in (
        (
            'constant',
            lambda: post(5, n=2),
            [5, 5, 5, 5, Bottom, Bottom],
            [5, 5, 5, 5, Bottom, Bottom],
            [4, 5],
        ),
        (
            'counter',
            lambda: post(counter(), n=2),
            [2, 3, 4, 5, Bottom, Bottom],
            [2, 3, 4, 5, Bottom, Bottom],
            [4, 5],
        ),
        (
            'match arm',
            _post_in_match_arm,
            [2, -1, 3, Bottom, Bottom, Bottom],
            [2, -1, 3, Bottom, -1, Bottom],
            [3, 5],
        ),
    ):
      with self.subTest(prog=name):
        self.assertEqual(Scheduler.run(prog, horizon=6), kahn)
        self.assertFalse(Scheduler.deadlocked)
        traces, engine = _run_with_engine(prog, 6)
        self.assertEqual(traces, expected)
        self.assertTrue(Scheduler.truncated)
        self.assertFalse(Scheduler.deadlocked)
        (post_id,) = {
            comp.node.output.id
            for comp in engine.suspended()
            if comp.node.op == 'post'
        }
        whys = engine.unfinished(_output_stream())
        self.assertEqual(sorted(whys), unknown)
        for why in whys.values():
          self.assertIs(why.verdict, Verdict.HORIZON)
          self.assertEqual(why.end, (post_id, 6))

  def test_static_post_is_cut_by_the_horizon(self):
    # `sync_primitives.post` called directly is dispatched by Stage-2 Scott
    # execution just like `psyre.post`, suspending at the horizon without
    # stopping its generator.
    expected = {
        'p': [5, 5, 5, 5, Bottom, Bottom],
        'q': [6, 6, 6, 6, Bottom, Bottom],
    }
    self.assertEqual(Scheduler.run(_stopping_post, horizon=6), expected)
    self.assertFalse(Scheduler.deadlocked)
    self.assertTrue(Scheduler.truncated)
    with self.assertLogs(logger, level=logging.DEBUG) as logs:
      traces, engine = _run_with_engine(_stopping_post, 6)
    self.assertEqual(traces, expected)
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)
    self.assertEqual(
        _reports(logs.records),
        [
            'Truncated by the horizon: 4 unfilled slot(s) of the requested '
            'outputs wait for ticks at or beyond the horizon (6)'
        ],
    )
    graph = Scheduler.graph
    p, q = (graph.resolve_stream(graph.output[name]) for name in ('p', 'q'))
    for stream in (p, q):
      whys = engine.unfinished(stream)
      self.assertEqual(sorted(whys), [4, 5])
      for why in whys.values():
        self.assertIs(why.verdict, Verdict.HORIZON)
        self.assertEqual(why.end, (p.id, 6))
      self.assertRegex(
          engine.describe(whys[4]),
          r'^wait for S\w+@6, at or beyond the horizon$',
      )

  def test_ifthenelse_post_cycle_is_cut_by_the_horizon(self):
    # `ifthenelse` reads both branches, so `o` at tick k waits for `post(o)`
    # at k, which waits for `o` at k + 1. The waits go forward to the
    # horizon, never back to a computation already met: no value would come
    # with any longer horizon either, but as for `o = post(o) + 1` a finite
    # run cannot tell, and the verdict is "cut by the horizon".
    self.assertEqual(_run(_ifthenelse_post_cycle, 6), [Bottom] * 6)
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)

  def test_instantaneous_cycles_deadlock(self):
    with self.assertLogs(logger, level=logging.DEBUG) as logs:
      self.assertEqual(
          _run(_increment_cycle, 4, causality_analysis=False), [Bottom] * 4
      )
    self.assertTrue(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    self.assertRegex(
        _reports(logs.records)[0],
        r'4 unfilled slot\(s\) .*: circular wait _plus_one#(\d+) -> '
        r'_plus_one#\1$',
    )
    # A memory node on an instantaneous cycle is marked, the cycle is not
    # backward.
    with self.assertLogs(logger, level=logging.DEBUG) as logs:
      _run(_prefix_sum_cycle, 3, causality_analysis=False)
    self.assertTrue(Scheduler.deadlocked)
    self.assertRegex(
        _reports(logs.records)[0],
        r'\(prefix_sum#\d+ runs its ticks in order\)$',
    )

  def test_kahn_deadlocks_deadlock_under_scott(self):
    # The programs of `tests/analysis_test.py` and `tests/sync_test.py`. The
    # Kahn engine stops at the first stuck tick, the Scott engine computes
    # every other slot and leaves the stuck ones unfilled.
    with self.assertRaises(CausalityError):
      _run(_cyclic_sync_or_kahn, 3)
    self.assertEqual(
        _run(_cyclic_sync_or_kahn, 3, causality_analysis=False), [Bottom] * 3
    )
    self.assertTrue(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    self.assertEqual(
        _run(_instantaneous_cycle_with_progress, 5, causality_analysis=False),
        ([Bottom] * 5, [Bottom] * 5, [1, 3, 6, 10, 15]),
    )
    self.assertTrue(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    self.assertEqual(
        _run(_delayed_cycle, 5, causality_analysis=False),
        [10, 11, Bottom, 13, 14],
    )
    self.assertTrue(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)

  def test_slots_that_nothing_fills_deadlock(self):
    # A stream that no operator produces: a deadlock under Kahn as well.
    for domain in Domain:
      with self.subTest(domain=domain):
        Scheduler.run(lambda: Stream() + 1, horizon=3, domain=domain)
        self.assertTrue(Scheduler.deadlocked)
        self.assertFalse(Scheduler.truncated)
    with self.assertLogs(logger, level=logging.DEBUG) as logs:
      _run(lambda: Stream() + 1, 3)
    self.assertRegex(
        _reports(logs.records)[0],
        r'3 unfilled slot\(s\) .*: wait for S\w*, which no operator produces$',
    )

    # A step function that skips a slot instead of filling it.
    @psyre_loop(any_order=True)
    async def skip_one(o_port, i_port):
      value = await pull(i_port)
      if o_port.index != 1:
        o_port.push(value)

    with self.assertLogs(logger, level=logging.DEBUG) as logs:
      self.assertEqual(
          _run(lambda: skip_one(counter()) + 1, 3), [1, Bottom, 3]
      )
    self.assertTrue(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    self.assertRegex(
        _reports(logs.records)[0],
        r'1 unfilled slot\(s\) .*: wait for S\w+@1, which skip_one#\d+ did '
        r'not fill$',
    )

  def test_describe_names_a_clock_condition_outside_the_nodes(self):
    # The engine used directly, with a clock condition of `post` on a stream
    # that none of its nodes produces or reads: `post` at ticks 0 and 1 waits
    # on that stream, at tick 2 on its own slot at the horizon.
    graph = build_graph(lambda: post(counter()), domain=Domain.SCOTT)
    nodes = causal_node_order(lower_resets(graph, check_clocks(graph)))
    (post_node,) = (node for node in nodes if node.is_primitive('post'))
    other = build_graph(lambda: counter(name='c'), domain=Domain.SCOTT)
    cond = other.resolve_stream(other.output)
    engine = scott.RuntimeEngine(
        nodes,
        is_standard_reader=lambda node: True,
        clock_conditions={
            post_node.output.id: (scott.ClockCondition(cond, bool),)
        },
    )
    # The step functions reach the engine through the active Scheduler.
    sched = Scheduler(Timing.SYNC, graph=graph, domain=Domain.SCOTT)
    sched._engine = engine  # pylint: disable=protected-access
    token = active_scheduler.set(sched)
    try:
      engine.advance(3)
      engine.close()
    finally:
      active_scheduler.reset(token)
    whys = engine.unfinished(post_node.output)
    self.assertEqual(sorted(whys), [0, 1, 2])
    for tick in (0, 1):
      self.assertIs(whys[tick].verdict, Verdict.CIRCULAR)
      self.assertEqual(whys[tick].end, (cond.id, tick + 1))
      self.assertEqual(
          engine.describe(whys[tick]),
          f'wait for Sc_{cond.id}, which no operator produces',
      )
    self.assertIs(whys[2].verdict, Verdict.HORIZON)


class FlagsTest(absltest.TestCase):
  """How the flags are read, and the Kahn domain."""

  def test_flags_reset_between_runs(self):
    for prog, deadlocked, truncated in (
        (_post_fby_cycle, True, True),
        (_paper_backfill, False, False),
        (_post_plus_one_cycle, False, True),
        (_paper_backfill, False, False),
    ):
      with self.subTest(prog=prog.__name__):
        _run(prog, 6)
        sched = Scheduler.current()
        self.assertIs(sched.domain, Domain.SCOTT)
        self.assertIs(Scheduler.deadlocked, deadlocked)
        self.assertIs(Scheduler.truncated, truncated)
        self.assertIs(sched.deadlocked, deadlocked)
        self.assertIs(sched.truncated, truncated)
    # From a built graph, as from a program.
    Scheduler.run_graph(
        build_graph(_post_plus_one_cycle, domain=Domain.SCOTT), horizon=3
    )
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)

  def test_truncated_is_read_only(self):
    _run(_post_plus_one_cycle, 3)
    with self.assertRaises(AttributeError):
      Scheduler.current().truncated = False
    self.assertTrue(Scheduler.truncated)

  def test_kahn_and_scott_share_deadlocked_and_truncated_flags(self):
    self.assertEqual(
        Scheduler.run(lambda: post(counter()), horizon=4), [1, 2, 3, Bottom]
    )
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)
    for timing in Timing:
      with self.subTest(timing=timing):
        expected = [Bottom, Bottom, Bottom] if timing is Timing.SYNC else []
        self.assertEqual(
            Scheduler.run(
                _cyclic_sync_or_kahn,
                horizon=3,
                timing=timing,
                causality_analysis=False,
            ),
            expected,
        )
        self.assertTrue(Scheduler.deadlocked)
        self.assertFalse(Scheduler.truncated)
        Scheduler.run(_look_ahead, horizon=4, timing=timing)
        self.assertTrue(Scheduler.truncated)
        self.assertFalse(Scheduler.deadlocked)


class CrossDomainGraphExecutionTest(absltest.TestCase):
  """A single Stage-1 Graph can execute under either Domain.KAHN or SCOTT."""

  def test_scheduler_runs_graph_in_overridden_domain(self):
    for graph_domain in Domain:
      graph = build_graph(_look_ahead, domain=graph_domain)
      for exec_domain in Domain:
        with self.subTest(graph_domain=graph_domain, exec_domain=exec_domain):
          res = Scheduler.run_graph(graph, horizon=4, domain=exec_domain)
          self.assertEqual(res['x'], [0, 1, 2, 3])
          self.assertEqual(res['p'], [1, 2, 3, Bottom])
          self.assertIs(Scheduler.domain, exec_domain)
          self.assertTrue(Scheduler.truncated)
          self.assertFalse(Scheduler.deadlocked)
    # A `Domain.KAHN`-built `backfill` graph runs cleanly under `Domain.SCOTT`.
    kahn_backfill = build_graph(_paper_backfill, domain=Domain.KAHN)
    self.assertEqual(
        Scheduler.run_graph(kahn_backfill, horizon=6, domain=Domain.SCOTT),
        [8, 8, 8, 5, 4, 4],
    )
    self.assertIs(Scheduler.domain, Domain.SCOTT)
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    with self.assertRaisesRegex(
        TypeError, r'Scheduler\.run_graph\(domain=\.\.\.\) must be a Domain'
    ):
      Scheduler.run_graph(kahn_backfill, horizon=4, domain='SCOTT')  # type: ignore[arg-type]

  def test_entry_points_default_to_graph_domain(self):
    for domain in Domain:
      with self.subTest(domain=domain):
        graph = build_graph(_look_ahead, domain=domain)
        self.assertEqual(
            Scheduler.run_graph(graph, horizon=4)['x'], [0, 1, 2, 3]
        )
        self.assertIs(Scheduler.domain, domain)
        self.assertEqual(
            Scheduler.run(_look_ahead, horizon=4, domain=domain)['p'],
            [1, 2, 3, Bottom],
        )
        self.assertIs(Scheduler.domain, domain)


if __name__ == '__main__':
  absltest.main()
