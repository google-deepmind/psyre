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
"""Tests for `Timing.ASYNC` + `Domain.SCOTT` execution and semantic boundaries.

Covers:
  - Per-token `post`, control/data-split `when`/`whennot`/`merge`, dynamic
    resets, `shift_reg`, concrete/abstract `buffer`, `describe()` diagnostics,
    and un-clocked (`clock_calculus=False`) runs under `(ASYNC, SCOTT)`.
  - Chronograms from Potop-Butucaru, Cohen, Plotkin & Pompougnac, *Bidirectional
    Reactive Programming for Machine Learning* (arXiv:2311.16977): Figs. 13–16,
    29 (`sample_backfill`), 30 (`merge_backfill`), and 31
    (`rec_merge_backfill`).
  - The semantic boundary between `(SYNC, SCOTT)` and `(ASYNC, SCOTT)`:
    forward-selector programs (Figs. 29, 30) match after eliding
    `Absent`/`Bottom`, whereas mutually recursive control/data cycles (Fig. 31)
    and interior `Bottom`s in selectors strictly diverge (deadlocking in
    `ASYNC`) because eliding `Absent` replaces global ticks with prefix-strict
    rank indices.
"""

from collections.abc import Callable
from typing import Any
from unittest import mock

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import CausalityError
from psyre.clock import ClockError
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
    post,
    psyre_node,
    reset,
    shift_reg,
    when,
    whennot,
)
from psyre.periodic_clock import P
from psyre.scheduler import Scheduler
from psyre.scott import RuntimeEngine
from psyre.stream import SlotChannel, Stream

# pylint: enable=g-importing-member,g-multiple-import

_T, _F = True, False
_UNK = Bottom


def _run_sync_scott(
    prog: Callable[..., Any], horizon: int, **kwargs: Any
) -> Any:
  return Scheduler.run(
      prog, horizon=horizon, timing=Timing.SYNC, domain=Domain.SCOTT, **kwargs
  )


@psyre_node('backfill')
def _backfill(i: Stream, bp: Stream) -> Stream:
  """`backfill` of Fig. 16."""
  o = merge(bp, when(bp, i), whennot(bp, post(lambda: o)))
  return o


def _sample_backfill() -> dict[str, Stream]:
  """`sample_backfill` of Fig. 29: backward-computed selector, no self-loop."""
  i = Stream([0, 1, 2, 3, 4, 5])
  bp = Stream([_F, _F, _T, _T, _F, _T])
  nh = fby(False, lambda: ~nh)
  c = merge(bp, when(bp, nh), whennot(bp, post(lambda: c)))
  return {'c': c, 'o': when(c, i, name='o')}


def _rec_merge_backfill() -> dict[str, Stream]:
  """`rec_merge_backfill` of Fig. 31: mutually recursive `c` and `o`."""
  bp = Stream([_F, _F, _T, _T, _F, _T])
  nh = fby(False, lambda: ~nh)
  post_o = post(lambda: o)
  c = merge(bp, when(bp, nh), whennot(bp, post_o))
  o = merge(c, when(c, nh), whennot(c, post_o))
  return {'c': c, 'o': o}


class AsyncScottTest(absltest.TestCase):
  """Tests `Timing.ASYNC` + `Domain.SCOTT` runtime, verdicts, and boundaries."""

  def _assert_async(
      self,
      prog: Callable[..., Any],
      horizon: int,
      expected: Any,
      *,
      truncated: bool = False,
      deadlocked: bool = False,
      **kwargs: Any,
  ) -> None:
    got = Scheduler.run(
        prog,
        horizon=horizon,
        timing=Timing.ASYNC,
        domain=Domain.SCOTT,
        **kwargs,
    )
    self.assertEqual(got, expected)
    self.assertEqual(Scheduler.truncated, truncated)
    self.assertEqual(Scheduler.deadlocked, deadlocked)

  def test_sparse_trace_elide_trailing_respects_horizon(self):
    ch = SlotChannel(Stream(name='s'), sparse=True)
    self.assertEqual(ch.trace(4, elide_trailing=True), [])
    ch.push('a', 0)
    ch.push('c', 2)
    ch.push('f', 5)
    self.assertEqual(ch.trace(4, elide_trailing=True), ['a', _UNK, 'c'])
    self.assertEqual(ch.trace(2, elide_trailing=True), ['a'])
    self.assertEqual(ch.trace(0, elide_trailing=True), [])
    self.assertEqual(
        ch.trace(6, elide_trailing=True), ['a', _UNK, 'c', _UNK, _UNK, 'f']
    )
    ch_late = SlotChannel(Stream(name='late'), sparse=True)
    ch_late.push('z', 5)
    self.assertEqual(ch_late.trace(4, elide_trailing=True), [])

  def test_post_and_diff_fby1_figs_13_14_15(self):
    # Fig. 13: `post` on a subclocked stream, plus `describe()` wording.
    def prog_fig13() -> dict[str, Stream]:
      present = Stream([_T, _T, _F, _T, _T, _T])
      x = when(present, Stream([4.3, 3.0, 0.0, 3.3, 1.9, 7.7]), name='x')
      with reset(when(present, False)):
        y = post(x)
      return {'x': x, 'y': y}

    engines: list[RuntimeEngine] = []
    orig_advance = RuntimeEngine.advance

    def spy(engine: RuntimeEngine, target_horizon: int) -> None:
      engines.append(engine)
      orig_advance(engine, target_horizon)

    with mock.patch.object(RuntimeEngine, 'advance', spy):
      self._assert_async(
          prog_fig13,
          6,
          {'x': [4.3, 3.0, 3.3, 1.9, 7.7], 'y': [3.0, 3.3, 1.9, 7.7]},
          truncated=True,
      )
    why_y = engines[0].unfinished(Scheduler.graph.output['y'])
    self.assertEqual(list(why_y), [4])
    self.assertIn(
        'past the 5 token(s) emitted by', engines[0].describe(why_y[4])
    )
    self._assert_async(
        prog_fig13, 6, {'x': [4.3, 3.0, 3.3, 1.9, 7.7]}, streams=('x',)
    )

    # Fig. 14: `diff_fby1` (subclocked `fby` + `post` + backward `merge`).
    def prog_fig14() -> dict[str, Stream]:
      active = Stream([_T, _T, _T, _F, _T, _T])
      i = when(active, Stream([10.0, 11.0, 12.0, 0.0, 14.0, 15.0]))
      bpo = when(active, Stream([_F, _F, _T, _F, _F, _T]))
      do = when(bpo, when(active, Stream([0.0, 0.0, 0.5, 0.0, 0.0, 0.25])))
      with reset(when(active, False)):
        o = fby(0.0, i)
        bpi = post(bpo)
        s = merge(bpo, do, whennot(bpo, post(lambda: s)))
        di = when(bpi, s)
      return {'o': o, 'bpi': bpi, 'di': di}

    self._assert_async(
        prog_fig14,
        6,
        {
            'o': [0.0, 10.0, 11.0, 12.0, 14.0],
            'bpi': [_F, _T, _F, _T],
            'di': [0.5, 0.25],
        },
        truncated=True,
    )

    # Fig. 15: `pcounter` waits on the future (`truncated`, not cyclic).
    def prog_fig15() -> dict[str, Stream]:
      o = post(lambda: u)
      u = o + 1
      return {'u': u, 'o': o}

    self._assert_async(prog_fig15, 6, {'u': [], 'o': []}, truncated=True)

  def test_backfill_fig16_and_partial_windows(self):
    def prog_fig16() -> Stream:
      return _backfill(
          Stream([2, 6, 8, 5, 1, 4]), Stream([_F, _F, _T, _T, _F, _T])
      )

    for horizon, want, want_trunc in (
        (2, [], True),
        (5, [8, 8, 8, 5], True),
        (6, [8, 8, 8, 5, 4, 4], False),
    ):
      with self.subTest(horizon=horizon):
        self._assert_async(prog_fig16, horizon, want, truncated=want_trunc)

    with self.assertRaises(CausalityError):
      Scheduler.run(
          prog_fig16, horizon=6, timing=Timing.ASYNC, domain=Domain.KAHN
      )

  def test_fig29_sample_backfill_and_fig30_merge_backfill_match(self):
    # Fig. 29 (`sample_backfill`): `c` resolves backward from total `bp`
    # without feeding back through `when(c, i)`. Matches `(SYNC, SCOTT)`.
    for horizon, want_o, want_trunc in (
        (3, [], False),
        (5, [3], True),
        (6, [3, 4, 5], False),
    ):
      with self.subTest(fig=29, horizon=horizon):
        self._assert_async(
            _sample_backfill,
            horizon,
            {'o': want_o},
            truncated=want_trunc,
            streams=('o',),
        )
    sync_o = _run_sync_scott(_sample_backfill, 6, streams=('o',))['o']
    self.assertEqual(
        [v for v in sync_o if v not in (Absent, Bottom)], [3, 4, 5]
    )

    # Fig. 30 (`merge_backfill`): backward-computed selector feeding `merge`.
    def prog_fig30() -> Stream:
      i = Stream([0, 1, 2, 3, 4, 5])
      c = _sample_backfill()['c']
      return merge(c, when(c, i), whennot(c, -i))

    self._assert_async(prog_fig30, 5, [0, -1, -2, 3], truncated=True)
    self._assert_async(prog_fig30, 6, [0, -1, -2, 3, 4, 5])

  def test_fig31_rec_merge_backfill_breaks_equivalence(self):
    # Fig. 31 (`rec_merge_backfill`): `(SYNC, SCOTT)` uses global tick
    # alignment to resolve all 6 values with zero `Absent` and zero `Bottom`.
    sync_res = _run_sync_scott(_rec_merge_backfill, 6)
    self.assertEqual(
        sync_res,
        {'c': [_T, _T, _F, _T, _T, _T], 'o': [_F, _T, _T, _T, _F, _T]},
    )
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)

    # Under `(ASYNC, SCOTT)`, rank indexing on `when`/`merge` makes selector
    # `c` prefix-strict: `o[3]` cannot know its rank without `c[0..1]`.
    self._assert_async(
        _rec_merge_backfill,
        6,
        {'c': [_UNK, _UNK, _F, _T, _UNK, _T], 'o': []},
        deadlocked=True,
    )

  def test_interior_bottom_in_data_vs_selector(self):
    # Interior `Bottom` in data under a total selector is preserved.
    def prog_data_bottom() -> Stream:
      bp = Stream([_F, _F, _T, _F, _F, _T])
      bad = fby(0, post(lambda: bad))
      sel = Stream([_T, _T, _T, _F, _F, _F])
      src = merge(
          sel, when(sel, bad), whennot(sel, Stream([0, 0, 0, 40, 50, 60]))
      )
      return _backfill(src, bp)

    self._assert_async(
        prog_data_bottom, 6, [_UNK, _UNK, _UNK, 60, 60, 60], deadlocked=True
    )

    # Interior `Bottom` in a selector resolves later ticks in `(SYNC, SCOTT)`
    # but deadlocks `(ASYNC, SCOTT)`.
    def prog_selector_bottom() -> Stream:
      sel_known = Stream([_T, _F, _F])
      dead_bool = fby(False, post(lambda: dead_bool))
      c = merge(
          sel_known,
          when(sel_known, post(dead_bool)),
          whennot(sel_known, Stream([_T, _T, _T])),
      )
      return when(c, Stream([10, 20, 30]))

    self.assertEqual(_run_sync_scott(prog_selector_bottom, 3), [_UNK, 20, 30])
    self._assert_async(prog_selector_bottom, 3, [], deadlocked=True)

  def test_unclocked_async_scott_runs_without_clock_calculus(self):
    def prog_backfill() -> Stream:
      return _backfill(
          Stream([2, 6, 8, 5, 1, 4]), Stream([_F, _F, _T, _T, _F, _T])
      )

    self._assert_async(
        prog_backfill, 6, [8, 8, 8, 5, 4, 4], clock_calculus=False
    )

    # Mismatched-rate un-clocked graph stops cleanly at the shorter stream.
    def prog_mismatched() -> Stream:
      a = when(Stream([_T, _F, _T, _F, _T, _F]), Stream([1, 2, 3, 4, 5, 6]))
      return a + Stream([10, 20, 30, 40, 50, 60])

    self._assert_async(prog_mismatched, 6, [11, 23, 35], clock_calculus=False)

    # Subclocked stateful resets still enforce `requires_clock_analysis`.
    def prog_needs_clocks() -> Stream:
      with reset(when(Stream([_T, _F, _T, _F]), False)):
        return counter(1)

    with self.assertRaises(ClockError):
      Scheduler.run(
          prog_needs_clocks,
          horizon=4,
          timing=Timing.ASYNC,
          domain=Domain.SCOTT,
          clock_calculus=False,
      )

  def test_dynamic_post_resets_and_static_post_horizon(self):
    # `post` under a truncated dynamic reset emits tick 4 without pulling
    # `late[5]`, matching `Domain.KAHN`.
    def prog_late_reset() -> dict[str, Stream]:
      late = post(counter() > 100)
      x = counter(start=10)
      with reset(late):
        base = post(x)
      c = Stream([_T, _F, _T, _T, _F, _T])
      with reset(when(c, late)):
        sub = post(when(c, x))
      return {'base': base, 'sub': sub}

    self._assert_async(
        prog_late_reset,
        6,
        {'base': [11, 12, 13, 14, 15], 'sub': [12, 13, 15]},
        truncated=True,
    )

    # `fby`-fed reset cycle on `post` does not deadlock (`o@k` depends on
    # `r@k`, never `r@(k+1)`).
    def prog_fby_reset_cycle() -> Stream:
      x = counter(start=1)
      with reset(lambda: r):
        o = post(x)
      r = fby(False, o > 0)
      return o

    self._assert_async(prog_fby_reset_cycle, 5, [2, 3, 4, 5], truncated=True)

    # Static `post` on a base clock (`n=2`) and inside a subclocked reset scope.
    def prog_static_posts() -> dict[str, Stream]:
      c = Stream([_T, _F, _T, _F, _T, _F])
      with reset(when(c, False)):
        sub_s = post(Stream(5))
      return {'base_n2': post(Stream(5), n=2), 'sub_s': sub_s}

    self._assert_async(
        prog_static_posts,
        6,
        {'base_n2': [5, 5, 5, 5], 'sub_s': [5, 5]},
        truncated=True,
    )

  def test_shift_reg_and_buffers_final_tick_and_lowering(self):
    # `shift_reg(stages>=1)` emits its final tick before pulling `i_stream`, so
    # trailing truncation or circularity on tick `horizon - 1` finishes cleanly.
    self._assert_async(
        lambda: shift_reg(post(counter()), stages=1), 4, [1, 2, 3]
    )

    def prog_circular_shift_reg() -> Stream:
      bad = fby(1, post(lambda: bad))
      return shift_reg(bad, stages=1)

    self._assert_async(prog_circular_shift_reg, 2, [1])

    # Earlier `post` truncation (`n=2`, `stages=2`) reports `Verdict.HORIZON`.
    self._assert_async(
        lambda: shift_reg(post(counter(), n=2), stages=2),
        4,
        [2],
        truncated=True,
    )

    # Moore `buffer` dequeues before pulling `i_stream` on tick `horizon - 1`;
    # empty-bypass Mealy `buffer` must still report truncation.
    self._assert_async(
        lambda: buffer(
            post(counter()),
            True,
            Stream([_F, _T, _F, _T]),
            size=2,
            ordering='moore',
        ),
        4,
        [1, 2],
    )
    self._assert_async(
        lambda: buffer(
            post(counter()), True, Stream([_T, _T]), size=1, ordering='mealy'
        ),
        2,
        [1],
        truncated=True,
    )

    # Abstract periodic `buffer` and `current` lower and run cleanly.
    def prog_abstract_buf_and_current() -> dict[str, Stream]:
      c = Stream([_T, _F, _T, _F, _T, _F])
      buf = buffer(when(P('(tf)*'), Stream([1, 2, 3, 4, 5, 6])), to=P('(ft)*'))
      return {
          'buf': buf,
          'cur': current(c, when(c, Stream([1, 2, 3, 4, 5, 6])), 0),
      }

    self._assert_async(
        prog_abstract_buf_and_current,
        6,
        {'buf': [1, 3, 5], 'cur': [1, 1, 3, 3, 5, 5]},
    )


if __name__ == '__main__':
  absltest.main()
