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
"""Tests for incremental, resumable Stage-2 scheduling via `Scheduler`."""

from collections.abc import Callable, Sequence
import contextvars
from typing import Any

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.automaton import automaton, state, until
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
    merge,
    morph,
    post,
    pre,
    psyre_comb,
    psyre_loop,
    psyre_sequ,
    pull,
    shift_reg,
    wait_horizon,
    when,
    whennot,
)
from psyre.match import case, match
from psyre.periodic_clock import P
from psyre.scheduler import Scheduler
from psyre.scott import RuntimeEngine
from psyre.stream import SlotChannel, Stream, StreamPort
from psyre.trace import (
    format_chronogram,
    is_absent,
    is_bottom,
    is_present,
    present_values,
)

# pylint: enable=g-importing-member,g-multiple-import

_ALL_MODES = (
    (Timing.SYNC, Domain.KAHN),
    (Timing.SYNC, Domain.SCOTT),
    (Timing.ASYNC, Domain.KAHN),
    (Timing.ASYNC, Domain.SCOTT),
)


@psyre_comb
def _inc(v: int) -> int:
  return v + 1


def _prog_backfill() -> Stream:
  c = Stream([False, False, True, False, True, False])
  x = Stream([10, 20, 30, 40, 50, 60])
  o = merge(c, when(c, x), whennot(c, post(lambda: o)))
  return o


def _make_sequ_probe(
    events: list[str] | None = None,
    tag: str | None = None,
    *,
    offset: int = 0,
    fail_at: int | None = None,
    fail_exc: BaseException | None = None,
    close_exc: BaseException | None = None,
):
  """Returns a `@psyre_sequ` generator tracking/failing on step or close."""

  @psyre_sequ
  def probe(x: int):
    try:
      while True:
        if fail_at is not None and x == fail_at and fail_exc is not None:
          raise fail_exc
        x = yield x + offset
    finally:
      if events is not None and tag is not None:
        events.append(tag)
      if close_exc is not None:
        raise close_exc

  return probe


def _assert_monotonic_prefix(
    test: absltest.TestCase, earlier: Any, later: Any
) -> None:
  """Asserts every non-`Bottom` slot in `earlier` is preserved in `later`."""
  if isinstance(earlier, dict):
    test.assertEqual(set(earlier), set(later))
    for k in earlier:
      _assert_monotonic_prefix(test, earlier[k], later[k])
    return
  if isinstance(earlier, tuple):
    test.assertEqual(len(earlier), len(later))
    for a, b in zip(earlier, later):
      _assert_monotonic_prefix(test, a, b)
    return
  test.assertLessEqual(len(earlier), len(later))
  for idx, val in enumerate(earlier):
    if val is Bottom:
      continue
    if val is Absent:
      test.assertIs(
          later[idx],
          Absent,
          f'slot {idx} changed non-monotonically from Absent to '
          f'{later[idx]!r}',
      )
    else:
      test.assertEqual(
          later[idx],
          val,
          f'slot {idx} changed non-monotonically from {val!r} to '
          f'{later[idx]!r}',
      )


def _step_through_horizons(
    test: absltest.TestCase,
    prog: Callable[[], Any],
    horizons: Sequence[int],
    *,
    timing: Timing,
    domain: Domain,
) -> Any:
  """Runs `prog` incrementally across `horizons`, checking monotonicity."""
  prev = None
  with Scheduler.open(prog, timing=timing, domain=domain) as sched:
    test.assertTrue(sched.is_open)
    test.assertEqual(sched.horizon, 0)
    for h in horizons:
      cur = sched.resume(horizon=h)
      test.assertEqual(sched.horizon, h)
      test.assertEqual(sched.traces(), cur)
      if prev is not None:
        _assert_monotonic_prefix(test, prev, cur)
      prev = cur
  test.assertFalse(sched.is_open)
  return prev


class IncrementalEquivalenceTest(absltest.TestCase):
  """Incremental `resume()` matches one-shot `run()` across modes & graphs."""

  def test_core_primitives_match_one_shot_all_modes(self):
    def prog_fby_pre_morph() -> dict[str, Stream]:
      c = Stream([True, False, True, True, False, True])
      x = counter(1)
      sub = when(c, x)
      return {
          'fby': fby(10, x),
          'pre': fby(0, pre(x)),
          'morph': morph(0, x, 2),
          'current': current(c, sub, -1),
          'post': post(x),
      }

    def prog_buffer_and_shift() -> dict[str, Stream]:
      src = counter(1)
      w = Stream(P('(1.1.0)*'))
      r = Stream(P('0(1.1.0)*'))
      return {
          'buf_concrete': buffer(when(w, src), w, r, size=4),
          'buf_abstract': buffer(when(w, src), to=P('0(1.1.0)*')),
          'sreg': shift_reg(src, stages=2),
      }

    def prog_match_and_automaton() -> dict[str, Stream]:
      sel = Stream([True, False, True, False, False, True])
      with match(sel) as m:
        with case(True):
          m.out = counter(10)
        with case(False):
          m.out = counter(100)
      with automaton(init='up') as auto:
        with state('up'):
          cnt = counter(0)
          auto.out = cnt
          until(cnt >= 2, 'down')
        with state('down'):
          cnt = counter(10)
          auto.out = cnt
          until(cnt >= 11, 'up')
      return {'match': m.out, 'auto': auto.out}

    def prog_setitem() -> tuple[Stream, Stream]:
      @psyre_comb
      def make_box(v: int) -> list[int]:
        return [v, 0]

      box = make_box(counter(1))
      box[1] = counter(10)
      return box, box[1]

    partitions = (
        [0, 1, 2, 3, 6],
        [2, 5, 6],
        [1, 1, 4, 6],
        [1, 2, 3, 4, 5, 6],
    )
    programs = (
        ('fby_pre_morph', prog_fby_pre_morph),
        ('buffer_and_shift', prog_buffer_and_shift),
        ('match_and_automaton', prog_match_and_automaton),
        ('setitem', prog_setitem),
    )
    for name, prog in programs:
      for timing, domain in _ALL_MODES:
        expected = Scheduler.run(prog, horizon=6, timing=timing, domain=domain)
        if name == 'setitem':
          self.assertEqual(
              expected,
              ([[i + 1, i + 10] for i in range(6)], [i + 10 for i in range(6)]),
          )
        for part in partitions:
          with self.subTest(
              prog=name, timing=timing, domain=domain, horizons=part
          ):
            got = _step_through_horizons(
                self, prog, part, timing=timing, domain=domain
            )
            self.assertEqual(got, expected)

  def test_scott_backfill_patterns_match_one_shot(self):
    # Fig. 29: `sample_backfill` (`when` over a backward `post` cycle).
    def prog_sample_backfill() -> Stream:
      c = Stream([True, False, True, False, True, True])
      x = Stream([1, 2, 3, 4, 5, 6])
      y = when(c, x)
      z = merge(c, y, whennot(c, post(lambda: z)))
      return when(Stream([True, True, False, True, True, False]), z)

    # Fig. 30: `merge_backfill` (`merge` combining two backward streams).
    def prog_merge_backfill() -> Stream:
      c = Stream([False, True, False, True, False, True])
      a = merge(c, when(c, counter(1)), whennot(c, post(lambda: a)))
      b = merge(c, when(c, post(lambda: b)), whennot(c, counter(10)))
      return merge(c, when(c, a), whennot(c, b))

    for name, prog in (
        ('backfill', _prog_backfill),
        ('sample_backfill', prog_sample_backfill),
        ('merge_backfill', prog_merge_backfill),
    ):
      for timing in (Timing.SYNC, Timing.ASYNC):
        expected = Scheduler.run(
            prog, horizon=6, timing=timing, domain=Domain.SCOTT
        )
        for part in ([1, 2, 3, 4, 5, 6], [2, 4, 6], [0, 3, 3, 6]):
          with self.subTest(prog=name, timing=timing, horizons=part):
            got = _step_through_horizons(
                self, prog, part, timing=timing, domain=Domain.SCOTT
            )
            self.assertEqual(got, expected)

  def test_step_by_one_default_and_steps_kwarg(self):
    def prog() -> Stream:
      return fby(0, counter(1)) + post(counter(10))

    for timing, domain in _ALL_MODES:
      with self.subTest(timing=timing, domain=domain):
        expected = Scheduler.run(prog, horizon=5, timing=timing, domain=domain)
        with Scheduler.open(prog, timing=timing, domain=domain) as sched:
          sched.resume()  # Default: steps=1 -> horizon 1.
          self.assertEqual(sched.horizon, 1)
          sched.resume(steps=0)  # No-op -> horizon 1.
          self.assertEqual(sched.horizon, 1)
          sched.resume(steps=2)  # -> horizon 3.
          self.assertEqual(sched.horizon, 3)
          got = sched.resume(steps=2)  # -> horizon 5.
          self.assertEqual(sched.horizon, 5)
          self.assertEqual(got, expected)


class MonotonicRefinementTest(absltest.TestCase):
  """Unfilled `Bottom` slots refine monotonically to values or `Absent`."""

  def test_bottom_refines_to_value_in_backfill_and_post(self):
    with Scheduler.open(_prog_backfill, domain=Domain.SCOTT) as sched:
      for h, exp, trunc in (
          (2, [Bottom, Bottom], True),
          (3, [30, 30, 30], False),
          (4, [30, 30, 30, Bottom], True),
          (5, [30, 30, 30, 50, 50], False),
      ):
        self.assertEqual(sched.resume(horizon=h), exp)
        self.assertEqual(sched.truncated, trunc)
        self.assertFalse(sched.deadlocked)

  def test_bottom_refines_to_absent_when_clock_resolves_false(self):
    def prog() -> dict[str, Stream]:
      # `c[2]` waits for tick 3 (`False`), so at horizon 3 both `c[2]` and
      # `y[2]` are `Bottom`; at horizon 4, `c[2]` resolves to `False` and
      # `y[2]` refines monotonically from `Bottom` to `Absent`.
      c = post(Stream([True, False, True, False, True]))
      y = when(c, counter(10))
      return {'c': c, 'y': y}

    steps = (
        (3, [False, True, Bottom], [Absent, 11, Bottom]),
        (4, [False, True, False, Bottom], [Absent, 11, Absent, Bottom]),
        (
            5,
            [False, True, False, True, Bottom],
            [Absent, 11, Absent, 13, Bottom],
        ),
    )
    for domain in (Domain.KAHN, Domain.SCOTT):
      with self.subTest(domain=domain):
        with Scheduler.open(prog, timing=Timing.SYNC, domain=domain) as sched:
          for h, exp_c, exp_y in steps:
            got = sched.resume(horizon=h)
            self.assertEqual(got['c'], exp_c)
            self.assertEqual(got['y'], exp_y)
            self.assertTrue(sched.truncated)
            self.assertFalse(sched.deadlocked)

  def test_static_input_post_resumption(self):
    def prog() -> dict[str, Stream]:
      return {
          'seq': post(Stream([10, 20, 30, 40, 50]), n=2),
          'const': post(5, n=2),
      }

    sync_steps = (
        (1, [Bottom], [Bottom]),
        (2, [Bottom, Bottom], [Bottom, Bottom]),
        (3, [30, Bottom, Bottom], [5, Bottom, Bottom]),
        (4, [30, 40, Bottom, Bottom], [5, 5, Bottom, Bottom]),
        (6, [30, 40, 50, 50, Bottom, Bottom], [5, 5, 5, 5, Bottom, Bottom]),
    )
    for timing, domain in _ALL_MODES:
      with self.subTest(timing=timing, domain=domain):
        with Scheduler.open(prog, timing=timing, domain=domain) as sched:
          for h, exp_seq, exp_const in sync_steps:
            got = sched.resume(horizon=h)
            if timing is Timing.ASYNC:
              exp_seq = [v for v in exp_seq if v is not Bottom]
              exp_const = [v for v in exp_const if v is not Bottom]
            self.assertEqual(got['seq'], exp_seq)
            self.assertEqual(got['const'], exp_const)


class SessionApiAndLifecycleTest(absltest.TestCase):
  """Tests all 4 API forms, `traces()`, lifecycle guards, and `finally:`."""

  def test_all_four_api_forms(self):
    def prog(offset: int = 0) -> Stream:
      return counter(offset)

    # 1. Context manager over a built `Graph` (inherits timing/domain, supports
    #    explicit `domain=` override).
    g = build_graph(prog, 10, timing=Timing.SYNC, domain=Domain.KAHN)
    with Scheduler(graph=g) as sched:
      self.assertIs(sched.timing, Timing.SYNC)
      self.assertIs(sched.domain, Domain.KAHN)
      self.assertTrue(sched.is_open)
      self.assertEqual(sched.resume(horizon=2), [10, 11])
      self.assertEqual(sched.resume(horizon=4), [10, 11, 12, 13])
    self.assertFalse(sched.is_open)
    self.assertEqual(sched.horizon, 4)

    with Scheduler(graph=g, domain=Domain.SCOTT) as sched:
      self.assertIs(sched.domain, Domain.SCOTT)
      self.assertEqual(sched.resume(horizon=3), [10, 11, 12])

    # 2. `Scheduler.open(prog, *args, **kwargs)`.
    with Scheduler.open(prog, offset=20) as sched:
      self.assertTrue(sched.is_open)
      self.assertEqual(sched.resume(steps=2), [20, 21])
      self.assertEqual(sched.traces(since=1), [21])
    self.assertFalse(sched.is_open)

    # 3. Ambient `Scheduler.run(..., close=False)` -> `resume`/`traces`/`close`.
    self.addCleanup(Scheduler.close)
    t1 = Scheduler.run(prog, 30, horizon=2, close=False)
    self.assertEqual(t1, [30, 31])
    self.assertTrue(Scheduler.is_open)
    self.assertEqual(Scheduler.horizon, 2)
    t2 = Scheduler.resume(horizon=4)
    self.assertEqual(t2, [30, 31, 32, 33])
    self.assertEqual(Scheduler.traces(since=2), [32, 33])
    Scheduler.close()
    self.assertFalse(Scheduler.is_open)
    self.assertEqual(Scheduler.horizon, 4)
    Scheduler.close()  # Idempotent.

    # 4. Ambient `Scheduler.run_graph(..., close=False)`.
    t3 = Scheduler.run_graph(g, horizon=1, close=False)
    self.assertEqual(t3, [10])
    self.assertTrue(Scheduler.is_open)
    self.assertEqual(Scheduler.resume(steps=2), [10, 11, 12])
    Scheduler.close()
    self.assertFalse(Scheduler.is_open)

  def test_validation_and_lifecycle_error_guards(self):
    def prog() -> Stream:
      return counter(0)

    for bad_streams in ('x', b'x'):
      with self.assertRaisesRegex(TypeError, 'streams must be an iterable'):
        Scheduler.open(prog, streams=bad_streams)  # type: ignore[arg-type]

    with Scheduler.open(prog) as sched:
      sched.resume(horizon=3)
      self.assertEqual(sched.traces(since=3), [])
      self.assertEqual(sched.traces(since=5), [])
      for exc_type, regex, call in (
          (
              ValueError,
              'either horizon or steps',
              lambda: sched.resume(4, steps=1),
          ),
          (ValueError, 'backwards', lambda: sched.resume(horizon=2)),
          (ValueError, 'steps', lambda: sched.resume(steps=-1)),
          (ValueError, 'since', lambda: sched.traces(since=-1)),
          (
              TypeError,
              'streams must be an iterable',
              lambda: sched.traces(streams='x'),
          ),
          (KeyError, 'missing', lambda: sched.traces(streams=['missing'])),
      ):
        with self.assertRaisesRegex(exc_type, regex):
          call()
      for attr in ('timing', 'domain', 'graph', 'horizon', 'is_open'):
        with self.assertRaises(AttributeError):
          setattr(sched, attr, None)

    for call in (
        lambda: sched.resume(horizon=4),
        sched.traces,
        sched.__enter__,
    ):
      with self.assertRaisesRegex(RuntimeError, 'closed'):
        call()

    # Invalid `resume(steps=-1)` on an unopened session must not open it.
    g = build_graph(prog)
    unopened = Scheduler(graph=g)
    self.addCleanup(unopened.close)
    with self.assertRaisesRegex(ValueError, 'steps'):
      unopened.resume(steps=-1)
    self.assertFalse(unopened.is_open)

    # `traces(since=...)` under `Timing.ASYNC`.
    with Scheduler.open(prog, timing=Timing.ASYNC) as async_sched:
      async_sched.resume(horizon=4)
      self.assertEqual(async_sched.traces(since=2), [2, 3])
      self.assertEqual(async_sched.traces(since=4), [])

  def test_reentrant_calls_rejected_during_resume(self):
    def check_domain(domain: Domain) -> None:
      errors: dict[str, str] = {}
      other = Scheduler.open(lambda: counter(5), domain=domain)
      self.addCleanup(other.close)

      @psyre_comb
      def probe(x: int) -> int:
        for label, fn in (
            ('resume', lambda: Scheduler.resume(steps=1)),
            ('other_resume', lambda: other.resume(steps=1)),
            ('open', lambda: Scheduler.open(lambda: counter(0))),
            ('traces', Scheduler.traces),
            ('other_traces', other.traces),
            ('close', Scheduler.close),
            ('reset', lambda: Scheduler.current().reset_runtime_state()),
        ):
          try:
            fn()
          except RuntimeError as exc:
            errors[label] = str(exc)
        return x

      with Scheduler.open(lambda: probe(counter(0)), domain=domain) as sched:
        self.assertEqual(sched.resume(horizon=1), [0])
      self.assertIn('Re-entrant Scheduler', errors['resume'])
      self.assertIn('Re-entrant Scheduler', errors['other_resume'])
      self.assertIn('Re-entrant Scheduler', errors['open'])
      self.assertIn('Stage-2 step is active', errors['traces'])
      self.assertIn('Stage-2 step is active', errors['other_traces'])
      self.assertIn('while a step is actively running', errors['close'])
      self.assertIn('while a step is actively running', errors['reset'])

      # `traces()` inside Stage-1 `build_graph()` is also rejected.
      def bad_stage1() -> Stream:
        with self.assertRaisesRegex(RuntimeError, 'Stage 1'):
          other.traces()
        return counter(0)

      build_graph(bad_stage1)

    for domain in (Domain.KAHN, Domain.SCOTT):
      with self.subTest(domain=domain):
        check_domain(domain)

  def test_finally_unwinds_only_on_close_or_error(self):
    events: list[str] = []

    @psyre_sequ
    def watched_sequ(x: int):
      try:
        while True:
          events.append(f'sequ:{x}')
          x = yield x * 2
      finally:
        events.append('sequ:finally')

    @psyre_loop
    async def watched_loop(o_port, i_port):
      try:
        while True:
          if (yield) is Absent:
            o_port.push(Absent)
            continue
          v = await pull(i_port)
          events.append(f'loop:{v}')
          o_port.push(v + 1)
      finally:
        events.append('loop:finally')

    def prog() -> Stream:
      return watched_loop(watched_sequ(counter(1)))

    for domain in (Domain.KAHN, Domain.SCOTT):
      with self.subTest(domain=domain):
        events.clear()
        with Scheduler.open(prog, domain=domain) as sched:
          self.assertEqual(sched.resume(horizon=2), [3, 5])
          self.assertNotIn('sequ:finally', events)
          self.assertNotIn('loop:finally', events)
          self.assertEqual(sched.resume(horizon=4), [3, 5, 7, 9])
          self.assertNotIn('sequ:finally', events)
          self.assertNotIn('loop:finally', events)
        self.assertIn('sequ:finally', events)
        self.assertIn('loop:finally', events)

    # On unhandled error during `resume()`, `finally:` unwinds immediately and
    # the session transitions to closed in both `Domain.KAHN` and `SCOTT`.
    failing_sequ = _make_sequ_probe(
        events, 'fail:finally', fail_at=3, fail_exc=ValueError('boom at 3')
    )

    for domain in (Domain.KAHN, Domain.SCOTT):
      with self.subTest(failing_domain=domain):
        events.clear()
        sched = Scheduler.open(lambda: failing_sequ(counter(1)), domain=domain)
        self.addCleanup(sched.close)
        self.assertEqual(sched.resume(horizon=2), [1, 2])
        self.assertTrue(sched.is_open)
        self.assertEqual(events, [])
        with self.assertRaisesRegex(ExceptionGroup, 'unhandled errors') as ctx:
          sched.resume(horizon=4)
        self.assertLen(ctx.exception.exceptions, 1)
        self.assertIsInstance(ctx.exception.exceptions[0], ValueError)
        self.assertIn('boom at 3', str(ctx.exception.exceptions[0]))
        self.assertFalse(sched.is_open)
        self.assertFalse(sched.deadlocked)
        self.assertFalse(sched.truncated)
        self.assertEqual(events, ['fail:finally'])
        sched.close()  # Idempotent after failure.
        with self.assertRaisesRegex(RuntimeError, 'closed'):
          sched.resume(steps=1)

    # `BaseException` (e.g. `KeyboardInterrupt`) also unwinds and closes.
    interrupting_sequ = _make_sequ_probe(
        events, 'interrupt:finally', fail_at=3, fail_exc=KeyboardInterrupt()
    )
    events.clear()
    sched = Scheduler.open(lambda: interrupting_sequ(counter(1)))
    self.addCleanup(sched.close)
    self.assertEqual(sched.resume(horizon=2), [1, 2])
    with self.assertRaises(KeyboardInterrupt):
      sched.resume(horizon=5)
    self.assertFalse(sched.is_open)
    self.assertEqual(events, ['interrupt:finally'])

  def test_scheduler_without_context_manager_and_reset_runtime_state(self):
    events: list[str] = []
    tracked = _make_sequ_probe(events, 'closed', offset=10)

    def prog() -> dict[str, Stream]:
      a = tracked(counter(0))
      a.name = 'a'
      b = counter(100)
      b.name = 'b'
      return {'a': a, 'b': b}

    g = build_graph(prog)
    # Direct construction without `with`: pre-open `traces()` honors `streams=`.
    sched = Scheduler(graph=g, streams=('a',))
    self.addCleanup(sched.close)
    self.assertFalse(sched.is_open)
    self.assertEqual(sched.horizon, 0)
    self.assertEqual(sched.traces(), {'a': []})
    self.assertEqual(sched.resume(horizon=2), {'a': [10, 11]})
    self.assertTrue(sched.is_open)
    self.assertEqual(events, [])

    # `reset_runtime_state()` unwinds and allows clean restart from tick 0.
    sched.reset_runtime_state()
    self.assertEqual(events, ['closed'])
    self.assertFalse(sched.is_open)
    self.assertEqual(sched.horizon, 0)
    self.assertEqual(sched.resume(horizon=2), {'a': [10, 11]})
    sched.close()
    self.assertFalse(sched.is_open)

    # Restarting after `close()` via `reset_runtime_state()`.
    sched.reset_runtime_state()
    self.assertEqual(sched.resume(horizon=1), {'a': [10]})
    sched.close()

    # Closing before first `resume()` permanently closes the session.
    unused = Scheduler(graph=g)
    unused.close()
    with self.assertRaisesRegex(RuntimeError, 'closed'):
      unused.resume(horizon=1)

    # `reset_runtime_state()` cleans up even if a generator raises in `finally`.
    bad_close = _make_sequ_probe(close_exc=ValueError('close boom'))
    bad_sched = Scheduler.open(lambda: bad_close(counter(0)))
    self.addCleanup(bad_sched.close)
    bad_sched.resume(horizon=2)
    with self.assertRaisesRegex(ExceptionGroup, 'while closing'):
      bad_sched.reset_runtime_state()
    self.assertFalse(bad_sched.is_open)
    self.assertEqual(bad_sched.horizon, 0)
    self.assertEqual(bad_sched.resume(horizon=1), [0])
    with self.assertRaisesRegex(ExceptionGroup, 'while closing'):
      bad_sched.close()

  def test_with_exit_body_error_and_finally_error(self):
    events: list[str] = []
    clean_gen = _make_sequ_probe(events, 'clean')
    bad_finally_gen = _make_sequ_probe(
        events, 'bad', close_exc=ValueError('bad finally')
    )

    # Body exception unwinds generators and propagates.
    with self.assertRaisesRegex(KeyError, 'abort'):
      with Scheduler.open(lambda: clean_gen(counter(0))) as sched:
        sched.resume(horizon=2)
        raise KeyError('abort')
    self.assertFalse(sched.is_open)
    self.assertEqual(events, ['clean'])

    # `finally:` raising during normal `with` exit unwinds siblings and closes.
    events.clear()
    with self.assertRaisesRegex(ExceptionGroup, 'while closing') as ctx:
      with Scheduler.open(
          lambda: (bad_finally_gen(counter(0)), clean_gen(counter(0)))
      ) as sched:
        sched.resume(horizon=2)
    self.assertLen(ctx.exception.exceptions, 1)
    self.assertIsInstance(ctx.exception.exceptions[0], ValueError)
    self.assertFalse(sched.is_open)
    self.assertEqual(events, ['bad', 'clean'])
    sched.close()  # Idempotent; does not re-raise.

    # Ambient `Scheduler.run(..., close=False)` failing transitions to closed.
    @psyre_comb
    def fail_at_1(v: int) -> int:
      if v == 1:
        raise ValueError('boom')
      return v

    self.addCleanup(Scheduler.close)
    with self.assertRaisesRegex(ExceptionGroup, 'unhandled errors'):
      Scheduler.run(lambda: fail_at_1(counter(0)), horizon=2, close=False)
    self.assertFalse(Scheduler.is_open)

  def test_active_scheduler_contextvar_preserved_and_isolated(self):
    # Class-accessed methods resolve `Scheduler.current()` at call time, so
    # storing `Scheduler.close` before `Scheduler.run(..., close=False)` closes
    # the session opened afterwards.
    deferred_close = Scheduler.close
    self.addCleanup(deferred_close)
    Scheduler.run(lambda: counter(10), horizon=2, close=False)
    outer = Scheduler.current()
    self.assertTrue(outer.is_open)

    # Explicit sessions preserve the outer ambient `Scheduler.current()`.
    with Scheduler.open(lambda: counter(100)) as inner:
      self.assertEqual(inner.resume(horizon=2), [100, 101])
      self.assertIs(Scheduler.current(), outer)
    self.assertIs(Scheduler.current(), outer)
    self.assertEqual(Scheduler.resume(horizon=4), [10, 11, 12, 13])
    deferred_close()
    self.assertFalse(outer.is_open)

    # Independent `contextvars.Context` instances isolate ambient sessions.
    ctx1 = contextvars.copy_context()
    ctx2 = contextvars.copy_context()

    def step_ambient(start: int) -> list[int]:
      Scheduler.run(lambda: counter(start), horizon=2, close=False)
      return Scheduler.resume(horizon=3)

    try:
      r1 = ctx1.run(step_ambient, 1)
      r2 = ctx2.run(step_ambient, 50)
      self.assertEqual(r1, [1, 2, 3])
      self.assertEqual(r2, [50, 51, 52])
      self.assertEqual(ctx1.run(Scheduler.resume, 4), [1, 2, 3, 4])
      self.assertEqual(ctx2.run(Scheduler.resume, 4), [50, 51, 52, 53])
    finally:
      ctx1.run(Scheduler.close)
      ctx2.run(Scheduler.close)
    self.assertFalse(ctx1.run(lambda: Scheduler.is_open))
    self.assertFalse(ctx2.run(lambda: Scheduler.is_open))

  def test_engine_channel_and_moore_alias_validation(self):
    # `RuntimeEngine` validates `timing` and `domain`.
    with self.assertRaisesRegex(TypeError, 'RuntimeEngine'):
      RuntimeEngine(
          (), 0, is_standard_reader=lambda _: True, domain='SCOTT'  # type: ignore[arg-type]
      )
    # `SlotChannel.push` and `StreamPort.try_pull_ready` reject bool/float.
    ch = SlotChannel(Stream(), sparse=True)
    for bad_call in (
        lambda: ch.push(1, True),  # type: ignore[arg-type]
        lambda: ch.push(1, 1.5),  # type: ignore[arg-type]
        StreamPort(Stream(5), index=-1).try_pull_ready,
        StreamPort(Stream(5), index=False).try_pull_ready,  # type: ignore[arg-type]
    ):
      with self.assertRaisesRegex(ValueError, 'non-negative integer'):
        bad_call()

    # `wait_horizon` validates non-negative integer and active scheduler.
    async def bad_wh(val: Any) -> None:
      await wait_horizon(val)

    for bad_idx, exc_type, regex in (
        (-1, ValueError, 'non-negative integer'),
        (True, ValueError, 'non-negative integer'),
        (0, RuntimeError, 'active Scheduler'),
    ):
      coro = bad_wh(bad_idx)
      try:
        with self.assertRaisesRegex(exc_type, regex):
          coro.send(None)
      finally:
        coro.close()

    # `Timing.ASYNC` `ordering='moore'` buffer where `i_stream` aliases
    # `o_p_stream` still detects circular deadlock on `o_p_stream`.
    def prog_moore_alias() -> Stream:
      stuck = _inc(lambda: stuck)
      b = fby(False, stuck)
      return buffer(b, True, b, size=2, ordering='moore')

    for domain in (Domain.KAHN, Domain.SCOTT):
      with self.subTest(domain=domain):
        self.assertEqual(
            Scheduler.run(
                prog_moore_alias,
                horizon=2,
                timing=Timing.ASYNC,
                domain=domain,
                causality_analysis=False,
            ),
            [],
        )
        self.assertTrue(Scheduler.deadlocked)

  def test_kahn_eviction_across_resumes_and_retain_all(self):
    handles: dict[str, Stream] = {}

    def prog() -> Stream:
      a = counter(0)
      mid = a + 1
      mid.name = 'mid'
      handles['mid'] = mid
      return mid * 2

    # Default `retain_all=False`: intermediate `mid` is evicted as we step.
    with Scheduler.open(prog, domain=Domain.KAHN) as sched:
      for step in range(4):
        res = sched.resume(steps=50)
        self.assertLen(res, (step + 1) * 50)
        ch = sched.channel_of(handles['mid'])
        self.assertIsNotNone(ch)
        assert ch is not None
        self.assertLessEqual(ch.buffered_len, 2)
      with self.assertRaisesRegex(RuntimeError, 'evicted'):
        sched.traces(streams=['mid'])

    # `retain_all=True`: intermediate `mid` stays queryable via `traces()`.
    with Scheduler.open(prog, domain=Domain.KAHN, retain_all=True) as sched:
      sched.resume(steps=50)
      sched.resume(steps=50)
      got = sched.traces(since=95, streams=['mid'])
      self.assertEqual(got['mid'], [96, 97, 98, 99, 100])

  def test_paused_session_interop_trace_helpers_build_and_concurrency(self):
    def prog() -> dict[str, Stream]:
      p = post(counter(1))
      return {'p': p, 'c': counter(0)}

    g = build_graph(prog, timing=Timing.SYNC, domain=Domain.KAHN)
    with (
        Scheduler(graph=g, domain=Domain.KAHN) as s_kahn,
        Scheduler(graph=g, domain=Domain.SCOTT) as s_scott,
    ):
      k2 = s_kahn.resume(horizon=2)
      # Trace inspection helpers work while sessions are paused.
      self.assertTrue(is_present(k2['p'], 0))
      self.assertTrue(is_bottom(k2['p'], 1))
      self.assertFalse(is_absent(k2['p'], 1))
      self.assertEqual(present_values(k2['p']), [2])
      self.assertIn('p', format_chronogram('paused', k2))

      # Stage-1 `build_graph` works cleanly while sessions are paused.
      other = build_graph(lambda: counter(5))
      self.assertEqual(Scheduler.run_graph(other, horizon=2), [5, 6])

      # Interleaved stepping on independent sessions over the same `Graph`.
      s4 = s_scott.resume(horizon=4)
      self.assertEqual(s4['p'], [2, 3, 4, Bottom])
      self.assertEqual(s_kahn.horizon, 2)
      self.assertEqual(s_scott.horizon, 4)

      k4 = s_kahn.resume(horizon=4)
      self.assertEqual(k4, s4)

  def test_deadlocked_and_healthy_components_co_resume(self):
    def prog() -> dict[str, Stream]:
      bad = _inc(lambda: bad)
      return {'ok': counter(0), 'bad': bad}

    for domain in (Domain.KAHN, Domain.SCOTT):
      with self.subTest(domain=domain):
        with Scheduler.open(
            prog, domain=domain, causality_analysis=False
        ) as sched:
          t2 = sched.resume(horizon=2)
          self.assertEqual(t2['ok'], [0, 1])
          self.assertEqual(t2['bad'], [Bottom, Bottom])
          self.assertTrue(sched.deadlocked)
          self.assertFalse(sched.truncated)

          t5 = sched.resume(horizon=5)
          self.assertEqual(t5['ok'], [0, 1, 2, 3, 4])
          self.assertEqual(t5['bad'], [Bottom] * 5)
          self.assertTrue(sched.deadlocked)
          self.assertFalse(sched.truncated)


class PullOnDemandScottTest(absltest.TestCase):
  """Pull-on-demand per-slot evaluation of atomic slots in `Domain.SCOTT`."""

  def test_unselected_match_and_automaton_arms_never_run(self):
    calls: list[tuple[str, int]] = []

    @psyre_comb
    def record_a(v: int) -> int:
      calls.append(('a', v))
      return v + 10

    @psyre_comb
    def record_b(v: int) -> int:
      calls.append(('b', v))
      return v + 100

    def prog_match() -> Stream:
      # `b` is never selected on ticks 0..5.
      sel = Stream([True, True, True, True, True, True])
      x = counter(0)
      with match(sel) as m:
        with case(True):
          m.out = record_a(x)
        with case(False):
          m.out = record_b(x)
      return m.out

    with Scheduler.open(
        prog_match, timing=Timing.SYNC, domain=Domain.SCOTT
    ) as sched:
      self.assertEqual(sched.resume(horizon=3), [10, 11, 12])
      self.assertEqual(calls, [('a', 0), ('a', 1), ('a', 2)])
      self.assertEqual(sched.resume(horizon=6), [10, 11, 12, 13, 14, 15])
      self.assertEqual(
          calls,
          [('a', 0), ('a', 1), ('a', 2), ('a', 3), ('a', 4), ('a', 5)],
      )

    # Alternating selection: each pure arm runs only on its selected ticks.
    calls.clear()

    def prog_alternating() -> Stream:
      sel = Stream([True, False, True, False, True, False])
      x = counter(0)
      return merge(sel, record_a(when(sel, x)), record_b(whennot(sel, x)))

    with Scheduler.open(
        prog_alternating, timing=Timing.SYNC, domain=Domain.SCOTT
    ) as sched:
      self.assertEqual(sched.resume(horizon=4), [10, 101, 12, 103])
      self.assertEqual(calls, [('a', 0), ('b', 1), ('a', 2), ('b', 3)])
      self.assertEqual(sched.resume(horizon=6), [10, 101, 12, 103, 14, 105])
      self.assertEqual(
          calls,
          [('a', 0), ('b', 1), ('a', 2), ('b', 3), ('a', 4), ('b', 5)],
      )

    # Automaton: the unreached state's pure computations never execute.
    calls.clear()

    def prog_automaton() -> Stream:
      with automaton(init='stay') as auto:
        with state('stay'):
          auto.out = record_a(counter(0))
          until(Stream(False), 'unreachable')
        with state('unreachable'):
          auto.out = record_b(counter(0))
      return auto.out

    self.assertEqual(
        Scheduler.run(
            prog_automaton, horizon=4, timing=Timing.SYNC, domain=Domain.SCOTT
        ),
        [10, 11, 12, 13],
    )
    self.assertEqual(calls, [('a', 0), ('a', 1), ('a', 2), ('a', 3)])

  def test_atomic_tuple_slots_refine_and_skip_unselected_arms(self):
    pair_calls: list[int] = []

    @psyre_comb
    def make_pair(v: int) -> tuple[int, int]:
      pair_calls.append(v)
      return (v, v * 10)

    def prog() -> dict[str, Stream]:
      sel = Stream([True, False, True, False])
      x = counter(1)
      # Each slot of `selected_pair` is an atomic tuple; on False ticks,
      # `make_pair` is never demanded, and `post` slots transition atomically
      # from `Bottom` to the full tuple when the horizon advances.
      selected = merge(
          sel,
          make_pair(when(sel, x)),
          whennot(sel, Stream((-1, -1))),
      )
      return {'cur': selected, 'nxt': post(selected)}

    with Scheduler.open(prog, timing=Timing.SYNC, domain=Domain.SCOTT) as sched:
      t2 = sched.resume(horizon=2)
      self.assertEqual(t2['cur'], [(1, 10), (-1, -1)])
      self.assertEqual(t2['nxt'], [(-1, -1), Bottom])
      self.assertEqual(pair_calls, [1])

      t4 = sched.resume(horizon=4)
      self.assertEqual(t4['cur'], [(1, 10), (-1, -1), (3, 30), (-1, -1)])
      self.assertEqual(t4['nxt'], [(-1, -1), (3, 30), (-1, -1), Bottom])
      self.assertEqual(pair_calls, [1, 3])

  def test_custom_any_order_wait_past_horizon_resumes_cleanly(self):
    @psyre_loop(any_order=True)
    async def lookahead_one(o_port, i_port):
      if (yield) is Absent:
        o_port.push(Absent)
        return
      i_port.index = o_port.index + 1
      o_port.push(await pull(i_port))

    def prog() -> Stream:
      # `src` is a stateless per-tick node not returned directly; tick 2 of
      # `lookahead_one` awaits `src@3` past horizon 3 and must trigger demand
      # for `src@3` when the session resumes to horizon 4.
      src = counter(10) + 1
      return lookahead_one(src)

    with Scheduler.open(prog, timing=Timing.SYNC, domain=Domain.SCOTT) as sched:
      self.assertEqual(sched.resume(horizon=3), [12, 13, Bottom])
      self.assertTrue(sched.truncated)
      self.assertFalse(sched.deadlocked)
      self.assertEqual(sched.resume(horizon=4), [12, 13, 14, Bottom])
      self.assertTrue(sched.truncated)
      self.assertFalse(sched.deadlocked)

  def test_stateful_match_arms_never_and_late_selected(self):
    calls: list[tuple[str, int]] = []

    @psyre_sequ
    def acc_sequ(x: int):
      total = 0
      while True:
        calls.append(('sequ', x))
        total += x
        x = yield total

    @psyre_loop
    async def acc_loop(o_port, i_port):
      total = 0
      while True:
        if (yield) is Absent:
          i_port.skip_absent()
          o_port.push(Absent)
          continue
        v = await pull(i_port)
        calls.append(('loop', v))
        total += v
        o_port.push(total)

    def make_prog(sel_val: Any) -> Callable[[], Stream]:
      def prog() -> Stream:
        sel = Stream(sel_val)
        x = counter(1)
        with match(sel) as m:
          with case(True):
            m.out = x * 10
          with case(False):
            m.out = acc_loop(acc_sequ(x))
        return m.out

      return prog

    self.assertEqual(
        Scheduler.run(
            make_prog(True),
            horizon=4,
            timing=Timing.SYNC,
            domain=Domain.SCOTT,
        ),
        [10, 20, 30, 40],
    )
    self.assertEqual(calls, [])

    calls.clear()
    with Scheduler.open(
        make_prog([True, True, True, False, False, False]),
        timing=Timing.SYNC,
        domain=Domain.SCOTT,
    ) as sched:
      self.assertEqual(sched.resume(horizon=3), [10, 20, 30])
      self.assertEqual(calls, [])
      self.assertEqual(sched.resume(horizon=6), [10, 20, 30, 4, 13, 28])
      self.assertEqual(
          calls,
          [
              ('sequ', 4),
              ('loop', 4),
              ('sequ', 5),
              ('loop', 9),
              ('sequ', 6),
              ('loop', 15),
          ],
      )

  def test_side_effect_setitem_preserves_rbw_wbr_post_and_subclock_order(self):
    @psyre_comb
    def read_slot(buf: list[int]) -> int:
      return buf[0]

    def make_buf() -> Stream:
      shared = [0]

      @psyre_comb
      def get_buf(_: int) -> list[int]:
        return shared

      return get_buf(counter(0))

    # RBW: `r_before` reads `buf[0]` before `buf[0] = c`, while output comes
    # after `buf[0] = c` in causal order.
    def prog_rbw() -> Stream:
      buf = make_buf()
      r_before = read_slot(buf)
      buf[0] = counter(1)
      return (r_before + 10) + 1

    # WBR + `post`: `post(read_slot(buf))` at tick 0 must observe tick 1's
    # write rather than pulling `read_slot@1` before `buf[0] = c@1`.
    def prog_wbr_post() -> Stream:
      buf = make_buf()
      buf[0] = counter(10)
      return post(read_slot(buf))

    # Subclocked `Stream.__setitem__` inside a `match` arm.
    def prog_match_setitem() -> Stream:
      sel = Stream([True, False, True, False])
      buf = make_buf()
      c = counter(1)
      with match(sel) as m:
        with case(True):
          buf[0] = c
          m.out = read_slot(buf)
        with case(False):
          m.out = read_slot(buf) + 100
      return m.out

    for name, prog, h2, h4 in (
        ('rbw', prog_rbw, [11, 12], [11, 12, 13, 14]),
        ('wbr_post', prog_wbr_post, [11, Bottom], [11, 12, 13, Bottom]),
        ('match_setitem', prog_match_setitem, [1, 101], [1, 101, 3, 103]),
    ):
      with self.subTest(case=name):
        with Scheduler.open(
            prog, timing=Timing.SYNC, domain=Domain.SCOTT
        ) as sched:
          self.assertEqual(sched.resume(horizon=2), h2)
          self.assertEqual(sched.resume(horizon=4), h4)

  def test_subclocked_post_in_match_arm_resumes_incrementally(self):
    def prog() -> Stream:
      sel = Stream([False, False, True, False, True, False, True])
      x = counter(10)
      with match(sel) as m:
        with case(True):
          m.out = post(x)
        with case(False):
          m.out = -1
      return m.out

    with Scheduler.open(prog, timing=Timing.SYNC, domain=Domain.SCOTT) as sched:
      for h, exp, trunc in (
          (2, [-1, -1], False),
          (4, [-1, -1, Bottom, -1], True),
          (5, [-1, -1, 14, -1, Bottom], True),
          (7, [-1, -1, 14, -1, 16, -1, Bottom], True),
      ):
        self.assertEqual(sched.resume(horizon=h), exp)
        self.assertEqual(sched.truncated, trunc)
        self.assertFalse(sched.deadlocked)

  def test_traces_internal_streams_with_and_without_retain_all_and_unfinished(
      self,
  ):
    unused_calls: list[int] = []
    handles: dict[str, Stream] = {}

    @psyre_comb
    def track_unused(v: int) -> int:
      unused_calls.append(v)
      return v * 100

    def prog() -> dict[str, Stream]:
      sel = Stream([True, False, True, False])
      x = counter(1)
      arm_a = when(sel, x) + 10
      arm_a.name = 'arm_a'
      unused = track_unused(x)
      unused.name = 'unused'
      out = merge(sel, arm_a, whennot(sel, x))
      out.name = 'out'
      handles['arm_a'] = arm_a
      handles['unused'] = unused
      return {'out': out, 'unused': unused}

    # One-shot `Scheduler.run(..., streams=('out',))` skips unrequested output.
    self.assertEqual(
        Scheduler.run(
            prog,
            horizon=4,
            timing=Timing.SYNC,
            domain=Domain.SCOTT,
            streams=('out',),
        ),
        {'out': [11, 2, 13, 4]},
    )
    self.assertEqual(unused_calls, [])

    # Default `retain_all=False` uses pull-on-demand: undemanded internal slots
    # remain `Bottom`, `traces(streams=...)` does not trigger demand, and
    # `unfinished()` does not misclassify undemanded slots as circular.
    with Scheduler.open(
        prog, timing=Timing.SYNC, domain=Domain.SCOTT, streams=('out',)
    ) as sched:
      self.assertEqual(sched.resume(horizon=4), {'out': [11, 2, 13, 4]})
      snap = sched.traces(streams=('unused', 'arm_a'))
      self.assertEqual(snap['unused'], [Bottom, Bottom, Bottom, Bottom])
      self.assertEqual(snap['arm_a'], [11, Bottom, 13, Bottom])
      self.assertEqual(unused_calls, [])
      engine = sched._engine  # pylint: disable=protected-access
      self.assertIsNotNone(engine)
      assert engine is not None
      self.assertEqual(engine.unfinished(handles['unused']), {})
      self.assertEqual(engine.unfinished(handles['arm_a']), {})

    # `retain_all=True` disables pull-on-demand so arbitrary internal streams
    # are eagerly evaluated and inspectable via `traces(streams=...)`.
    unused_calls.clear()
    with Scheduler.open(
        prog,
        timing=Timing.SYNC,
        domain=Domain.SCOTT,
        streams=('out',),
        retain_all=True,
    ) as sched:
      self.assertEqual(sched.resume(horizon=4), {'out': [11, 2, 13, 4]})
      snap = sched.traces(streams=('unused', 'arm_a'))
      self.assertEqual(snap['unused'], [100, 200, 300, 400])
      self.assertEqual(snap['arm_a'], [11, Absent, 13, Absent])
      self.assertEqual(unused_calls, [1, 2, 3, 4])


if __name__ == '__main__':
  absltest.main()
