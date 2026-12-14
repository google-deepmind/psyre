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
"""Chronograms of the bidirectional reactive programming paper, in Psyre.

Potop-Butucaru, Cohen, Plotkin & Pompougnac, *Bidirectional Reactive
Programming for Machine Learning*, arXiv:2311.16977 (2023). Figure and section
numbers are those of the arXiv PDF; `body.tex:N` and `supplementary.tex:N` are
lines of its LaTeX sources. Each test writes a program of the paper in Psyre,
runs it under `Timing.SYNC` and `Domain.SCOTT` with the default checks (Fig. 28
under `Domain.KAHN`), and compares its streams with the values the paper
prints. The expected values are copied from the paper, where □ (absent) is
`Absent` and ⊥ (unknown) is `Bottom`. The one exception is batch normalization
(`BatchNormTest.test_batch_norm_fig17`), for which the paper prints no
chronogram.

The paper's `post` is unary, like Psyre's. Its other operators translate as
follows:

  paper                       Psyre
  e when c                    when(c, e)
  e when not c                whennot(c, e)
  merge c e1 e2               merge(c, e1, e2)
  e1 fby e2                   fby(e1, e2)
  if c then e1 else e2        ifthenelse(c, e1, e2)
  not e                       ~e
  x = ... x ...               x = ... (lambda: x) ...

An operator with memory (`fby`, `post`) on a subclock sits in an activation
scope, `with reset(when(c, False))`, as the clock calculus requires.

Figures 24 and 29 to 31 compute the fixed point window by window: window 0:m
knows cycles 0 to m - 1 only, which is a run with horizon m. Within a window
they print successive iterates; the expected rows are the last iterate printed.
"""

from collections.abc import Callable
from typing import Any

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import CausalityError
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    Timing,
    fby,
    ifthenelse,
    merge,
    post,
    psyre_node,
    reset,
    when,
    whennot,
)
from psyre.scheduler import Scheduler
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

# The paper's notation in the chronograms: T, F, □ and ⊥.
_T, _F = True, False
_ABS, _UNK = Absent, Bottom


def _run(prog: Callable[..., Any], horizon: int, **kwargs: Any) -> Any:
  """Runs `prog` under `Timing.SYNC` and `Domain.SCOTT`, with the checks on."""
  return Scheduler.run(
      prog,
      horizon=horizon,
      timing=Timing.SYNC,
      domain=Domain.SCOTT,
      **kwargs,
  )


@psyre_node('backfill')
def _backfill(i: Stream, bp: Stream) -> Stream:
  """`backfill` of Fig. 16 (body.tex:951-954)."""
  o = merge(bp, when(bp, i), whennot(bp, post(lambda: o)))
  return o


@psyre_node('fby_end')
def _fby_end(end: Stream, init: Any, i: Any) -> Stream:
  """`fby_end` of Fig. 17 (body.tex:1015-1017), for scalars.

  The paper's first argument, `shape`, only builds `zeros(shape)`, which is
  `0` here.

  Args:
    end: Last cycle of each segment.
    init: Output at the first cycle of each segment.
    i: Input, delayed by one cycle within a segment.

  Returns:
    `init` at the first cycle of a segment, `i` delayed by one cycle after.
  """
  i1 = ifthenelse(end, 0, i)
  return ifthenelse(fby(True, end), init, fby(init, i1))


class PostTest(absltest.TestCase):
  """The chronograms of §5 that show `post` itself."""

  def test_post_fig13(self):
    # Fig. 13, §5 (body.tex:756-779). The caption reads `x = post y`, but the
    # values and the arrows are those of `y = post x`, the form of the text
    # (body.tex:784-787): `y` at a present cycle is `x` at the next present
    # one.
    def prog() -> dict[str, Stream]:
      present = Stream([_T, _T, _F, _T, _T, _T])
      # The 0.0 at cycle 2 is dropped by `when`.
      x = when(present, Stream([4.3, 3.0, 0.0, 3.3, 1.9, 7.7]))
      with reset(when(present, False)):
        y = post(x)
      return {'x': x, 'y': y}

    traces = _run(prog, 6)
    self.assertEqual(traces['x'], [4.3, 3.0, _ABS, 3.3, 1.9, 7.7])  # :765
    # The figure ends with y = 1.9 at cycle 5, which is x at cycle 6, beyond
    # the figure; cycles 0 to 4 only.
    self.assertEqual(traces['y'][:5], [3.0, 3.3, _ABS, 1.9, 7.7])  # :766

  def test_diff_fby1_fig14(self):
    # Fig. 14, §5.1 (body.tex:809-845): a trace of node `diff_fby1` of Fig. 3
    # (body.tex:228-232). The figure's values are symbols; `i0` stands for
    # i_0 and `do2` for do_2. Every stream of the node is absent at cycle 3.
    i0, i1, i2, i4, i5 = 10.0, 11.0, 12.0, 14.0, 15.0
    do2, do5 = 0.5, 0.25

    def prog() -> dict[str, Stream]:
      active = Stream([_T, _T, _T, _F, _T, _T])
      # The 0.0 values are dropped by `when`.
      i = when(active, Stream([i0, i1, i2, 0.0, i4, i5]))
      bpo = when(active, Stream([_F, _F, _T, _F, _F, _T]))
      do = when(bpo, when(active, Stream([0.0, 0.0, do2, 0.0, 0.0, do5])))
      with reset(when(active, False)):
        o = fby(0.0, i)
        bpi = post(bpo)
        s = merge(bpo, do, whennot(bpo, post(lambda: s)))
        di = when(bpi, s)
      return {'i': i, 'o': o, 'bpo': bpo, 'do': do, 'bpi': bpi, 'di': di}

    traces = _run(prog, 6)
    self.assertEqual(traces['i'], [i0, i1, i2, _ABS, i4, i5])  # :818
    self.assertEqual(traces['o'], [0.0, i0, i1, _ABS, i2, i4])  # :819
    self.assertEqual(traces['bpo'], [_F, _F, _T, _ABS, _F, _T])  # :820
    self.assertEqual(traces['do'], [_ABS, _ABS, do2, _ABS, _ABS, do5])  # :821
    # At cycle 5 the figure shows bpi = F and di = □, which depend on bpo at
    # the next present cycle, beyond the figure; cycles 0 to 4 only.
    self.assertEqual(traces['bpi'][:5], [_F, _T, _F, _ABS, _T])  # :822
    self.assertEqual(traces['di'][:5], [_ABS, do2, _ABS, _ABS, do5])  # :823

  def test_pcounter_computes_nothing_fig15(self):
    # Fig. 15, §5.2 (body.tex:900-942): "the program can compute no output, as
    # all values depend on the infinite future" (body.tex:889-890).
    def prog() -> dict[str, Stream]:
      o = post(lambda: u)
      u = o + 1
      return {'u': u, 'o': o}

    self.assertEqual(_run(prog, 6), {'u': [_UNK] * 6, 'o': [_UNK] * 6})


def _backfill_rows() -> dict[str, Stream]:
  """`backfill` on the inputs of Fig. 24, with the rows the figure prints."""
  i = Stream([0, 1, 2, 3, 4, 5])
  bp = Stream([_F, _F, _T, _T, _F, _T])
  i_when_bp = when(bp, i)
  post_o = post(lambda: o)
  post_o_when_not_bp = whennot(bp, post_o)
  o = merge(bp, i_when_bp, post_o_when_not_bp)
  return {
      'i when bp': i_when_bp,
      'post o': post_o,
      '(post o) when not bp': post_o_when_not_bp,
      'o': o,
  }


class BackfillTest(absltest.TestCase):
  """`backfill` (Fig. 16) and the illustrations of its semantics."""

  def test_backfill_fig16(self):
    # Fig. 16, §5.2 (body.tex:944-988).
    def prog() -> Stream:
      end = Stream([_F, _F, _T, _T, _F, _T])  # :964
      i = Stream([2, 6, 8, 5, 1, 4])  # :965
      return _backfill(i, end)

    self.assertEqual(_run(prog, 6), [8, 8, 8, 5, 4, 4])  # :966

  def test_synchronous_semantics_fig24(self):
    # Fig. 24, §6.1 (body.tex:1444-1534), last iterate of window 0:3 (left
    # table) and of window 0:6 (right table).
    self.assertEqual(
        _run(_backfill_rows, 3),
        {
            'i when bp': [_ABS, _ABS, 2],  # :1469
            'post o': [2, 2, _UNK],  # :1478
            '(post o) when not bp': [2, 2, _ABS],  # :1479
            'o': [2, 2, 2],  # :1480
        },
    )
    self.assertEqual(
        _run(_backfill_rows, 6),
        {
            'i when bp': [_ABS, _ABS, 2, 3, _ABS, 5],  # :1510
            'post o': [2, 2, 3, 5, 5, _UNK],  # :1519
            '(post o) when not bp': [2, 2, _ABS, _ABS, 5, _ABS],  # :1516
            'o': [2, 2, 2, 3, 5, 5],  # :1517, :1524
        },
    )

  def test_output_in_each_window_fig24(self):
    expected = {
        1: [_UNK],  # body.tex:1458
        2: [_UNK, _UNK],  # :1465
        3: [2, 2, 2],  # :1480
        4: [2, 2, 2, 3],  # :1499
        5: [2, 2, 2, 3, _UNK],  # :1506
        6: [2, 2, 2, 3, 5, 5],  # :1517
    }
    for horizon, o in expected.items():
      with self.subTest(horizon=horizon):
        self.assertEqual(_run(_backfill_rows, horizon)['o'], o)

  def test_kahn_semantics_deadlocks_fig28(self):
    # Fig. 28, App. A (supplementary.tex:57-89): in the Kahn domain, without
    # `Absent`, `o` stays empty. Psyre rejects the cycle statically there; with
    # the check off, the run gives the figure's rows.
    with self.assertRaises(CausalityError):
      Scheduler.run(
          _backfill_rows, horizon=6, timing=Timing.ASYNC, domain=Domain.KAHN
      )
    traces = Scheduler.run(
        _backfill_rows,
        horizon=6,
        timing=Timing.ASYNC,
        domain=Domain.KAHN,
        causality_analysis=False,
    )
    self.assertEqual(
        traces,
        {
            'i when bp': [2, 3, 5],  # :78
            'post o': [],  # :79
            '(post o) when not bp': [],  # :80
            'o': [],  # :81, :84
        },
    )


class BatchNormTest(absltest.TestCase):
  """Batch normalization (Fig. 17) and its `fby_end` (Fig. 18)."""

  def test_fby_end_fig18(self):
    # Fig. 18, §5.2.1 (body.tex:1052-1078).
    def prog() -> Stream:
      end = Stream([_F, _F, _T, _T, _F, _T])  # :1061
      init = Stream([1, 0, 9, 3, 5, 8])  # :1062
      i = Stream([2, 6, 8, 5, 1, 4])  # :1063
      return _fby_end(end, init, i)

    self.assertEqual(_run(prog, 6), [1, 2, 6, 3, 5, 1])  # :1064

  def test_batch_norm_fig17(self):
    # Fig. 17, §5.2.1 (body.tex:1014-1035). The paper prints no chronogram for
    # it. The inputs are those of Fig. 18, so the batches are [2, 6, 8], [5]
    # and [1, 4]; the expected values are worked out by hand from the text
    # (body.tex:1080-1085): the mean and the variance (`var_sum / cnt`) of
    # each batch, broadcast to all its cycles, and `y` as the paper writes it,
    # divided by `var + epsilon`. The parameters `gamma` and `beta` keep their
    # initial values, 1 and 0.
    epsilon = 1e-5

    def prog() -> dict[str, Stream]:
      batch_end = Stream([_F, _F, _T, _T, _F, _T])
      x = Stream([2.0, 6.0, 8.0, 5.0, 1.0, 4.0])
      # Node `mean_var`.
      cnt = 1 + _fby_end(batch_end, 0, lambda: cnt)
      batch_sum = x + _fby_end(batch_end, 0.0, lambda: batch_sum)
      mean = _backfill(batch_sum / cnt, batch_end)
      var_sum = (x - mean) * (x - mean) + _fby_end(
          batch_end, 0.0, lambda: var_sum
      )
      var = _backfill(var_sum / cnt, batch_end)
      # Node `norm`.
      gamma = _fby_end(batch_end, 1.0, lambda: gamma)
      beta = _fby_end(batch_end, 0.0, lambda: beta)
      y = gamma * (x - mean) / (var + epsilon) + beta
      return {'cnt': cnt, 'mean': mean, 'var': var, 'y': y}

    traces = _run(prog, 6)
    self.assertEqual(traces['cnt'], [1, 2, 3, 1, 1, 2])
    self.assertSequenceAlmostEqual(
        traces['mean'], [16 / 3] * 3 + [5.0] + [5 / 2] * 2, places=12
    )
    self.assertSequenceAlmostEqual(
        traces['var'], [56 / 9] * 3 + [0.0] + [9 / 4] * 2, places=12
    )
    # Up to `epsilon`.
    self.assertSequenceAlmostEqual(
        traces['y'], [-15 / 28, 3 / 28, 3 / 7, 0.0, -2 / 3, 2 / 3], places=4
    )


def _sample_backfill() -> dict[str, Stream]:
  """`sample_backfill` of Fig. 29, with `backfill(nh, bp)` written inline."""
  i = Stream([0, 1, 2, 3, 4, 5])
  bp = Stream([_F, _F, _T, _T, _F, _T])
  nh = fby(False, lambda: ~nh)
  nh_when_bp = when(bp, nh)
  post_c = post(lambda: c)
  post_c_when_not_bp = whennot(bp, post_c)
  c = merge(bp, nh_when_bp, post_c_when_not_bp)
  o = when(c, i)
  return {
      'nh': nh,
      'nh when bp': nh_when_bp,
      'post c': post_c,
      '(post c) when not bp': post_c_when_not_bp,
      'c': c,
      'o': o,
  }


def _merge_backfill() -> dict[str, Stream]:
  """`merge_backfill` of Fig. 30, with `backfill(nh, bp)` written inline."""
  i = Stream([0, 1, 2, 3, 4, 5])
  bp = Stream([_F, _F, _T, _T, _F, _T])
  nh = fby(False, lambda: ~nh)
  nh_when_bp = when(bp, nh)
  post_c = post(lambda: c)
  post_c_when_not_bp = whennot(bp, post_c)
  c = merge(bp, nh_when_bp, post_c_when_not_bp)
  i_when_c = when(c, i)
  neg_i_when_not_c = whennot(c, -i)
  o = merge(c, i_when_c, neg_i_when_not_c)
  return {
      'nh': nh,
      'nh when bp': nh_when_bp,
      'post c': post_c,
      '(post c) when not bp': post_c_when_not_bp,
      'c': c,
      'i when c': i_when_c,
      '-i when not c': neg_i_when_not_c,
      'o': o,
  }


def _rec_merge_backfill() -> dict[str, Stream]:
  """`rec_merge_backfill` of Fig. 31, with `backfill(nh, c)` written inline.

  The `post o` inside `backfill(nh, c)` is `post` of the same `o`, so both
  uses share one `post`, as the single `post o` row of the figure does.

  Returns:
    The rows of the figure.
  """
  bp = Stream([_F, _F, _T, _T, _F, _T])
  nh = fby(False, lambda: ~nh)
  nh_when_bp = when(bp, nh)
  post_o = post(lambda: o)
  post_o_when_not_bp = whennot(bp, post_o)
  c = merge(bp, nh_when_bp, post_o_when_not_bp)
  nh_when_c = when(c, nh)
  post_o_when_not_c = whennot(c, post_o)
  o = merge(c, nh_when_c, post_o_when_not_c)
  return {
      'nh': nh,
      'nh when bp': nh_when_bp,
      'post o': post_o,
      '(post o) when not bp': post_o_when_not_bp,
      'c': c,
      'nh when c': nh_when_c,
      '(post o) when not c': post_o_when_not_c,
      'o': o,
  }


class SupplementaryTest(absltest.TestCase):
  """The cycle-by-cycle simulations of App. B (supplementary.tex:92-377)."""

  def _assert_rows(
      self,
      traces: dict[str, list[Any]],
      expected: dict[str, list[Any]],
  ) -> None:
    for name, row in expected.items():
      with self.subTest(row=name):
        self.assertEqual(traces[name], row)

  def _assert_windows(
      self,
      prog: Callable[[], dict[str, Stream]],
      expected: dict[int, list[Any]],
  ) -> None:
    for horizon, o in expected.items():
      with self.subTest(horizon=horizon):
        self.assertEqual(_run(prog, horizon)['o'], o)

  def test_sample_backfill_fig29(self):
    # Fig. 29 (supplementary.tex:100-189), last iterate of window 0:6. Rows
    # `post c` and `c` are left out: at cycle 3 the last `post c` printed is
    # still ⊥, and at cycle 2 the last `c` printed is T where every earlier
    # iterate, and `o`, say F.
    self._assert_rows(
        _run(_sample_backfill, 6),
        {
            'nh': [_F, _T, _F, _T, _F, _T],  # :115
            'nh when bp': [_ABS, _ABS, _F, _T, _ABS, _T],  # :169
            '(post c) when not bp': [_F, _F, _ABS, _ABS, _T, _ABS],  # :176
            'o': [_ABS, _ABS, _ABS, 3, 4, 5],  # :178, :182
        },
    )

  def test_sample_backfill_output_in_each_window_fig29(self):
    self._assert_windows(
        _sample_backfill,
        {
            1: [_UNK],  # supplementary.tex:123
            2: [_UNK, _UNK],  # :131
            3: [_ABS, _ABS, _ABS],  # :149
            4: [_ABS, _ABS, _ABS, 3],  # :157
            5: [_ABS, _ABS, _ABS, 3, _UNK],  # :165
            6: [_ABS, _ABS, _ABS, 3, 4, 5],  # :178
        },
    )

  def test_merge_backfill_fig30(self):
    # Fig. 30 (supplementary.tex:191-281), last iterate of window 0:6.
    self._assert_rows(
        _run(_merge_backfill, 6),
        {
            'nh': [_F, _T, _F, _T, _F, _T],  # :206
            'nh when bp': [_ABS, _ABS, _F, _T, _ABS, _T],  # :256
            'post c': [_F, _F, _T, _T, _T, _UNK],  # :271
            '(post c) when not bp': [_F, _F, _ABS, _ABS, _T, _ABS],  # :265
            'c': [_F, _F, _F, _T, _T, _T],  # :266
            'i when c': [_ABS, _ABS, _ABS, 3, 4, 5],  # :267
            '-i when not c': [0, -1, -2, _ABS, _ABS, _ABS],  # :268
            'o': [0, -1, -2, 3, 4, 5],  # :269, :275
        },
    )

  def test_merge_backfill_output_in_each_window_fig30(self):
    # The figure starts at window 0:3.
    self._assert_windows(
        _merge_backfill,
        {
            3: [0, -1, -2],  # supplementary.tex:230
            4: [0, -1, -2, 3],  # :240
            5: [0, -1, -2, 3, _UNK],  # :252
            6: [0, -1, -2, 3, 4, 5],  # :269
        },
    )

  def test_rec_merge_backfill_fig31(self):
    # Fig. 31 (supplementary.tex:283-377), last iterate of window 0:6. Rows
    # `(post o) when not bp` and `(post o) when not c` are left out: at cycle
    # 5, where `bp` and `c` are T, the figure prints ⊥ where the rule of
    # `when` (body.tex:1413) gives □.
    self._assert_rows(
        _run(_rec_merge_backfill, 6),
        {
            'nh': [_F, _T, _F, _T, _F, _T],  # :296
            'nh when bp': [_ABS, _ABS, _F, _T, _ABS, _T],  # :352
            'post o': [_T, _T, _T, _F, _T, _UNK],  # :367
            'c': [_T, _T, _F, _T, _T, _T],  # :362
            'nh when c': [_F, _T, _ABS, _T, _F, _T],  # :363
            'o': [_F, _T, _T, _T, _F, _T],  # :365, :371
        },
    )

  def test_rec_merge_backfill_output_in_each_window_fig31(self):
    # The figure starts at window 0:3.
    self._assert_windows(
        _rec_merge_backfill,
        {
            3: [_UNK, _UNK, _UNK],  # supplementary.tex:307
            4: [_F, _T, _T, _T],  # :338
            5: [_F, _T, _T, _T, _UNK],  # :348
            6: [_F, _T, _T, _T, _F, _T],  # :365
        },
    )


if __name__ == '__main__':
  absltest.main()
