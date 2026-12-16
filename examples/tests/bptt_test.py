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
"""Tests for the single-cell RNN of `bptt`, against a plain Python loop.

Each test runs a program of `bptt` under `Timing.SYNC` and `Domain.SCOTT` and
compares its traces, tick by tick, with backpropagation through time written
as a Python loop over the ticks of each pass, and checks the flags
`Scheduler.deadlocked` and `Scheduler.truncated` of the run. Floats are compared
with a relative and absolute tolerance of 1e-12.
"""

from collections.abc import Sequence
import functools
import logging
import math
from typing import Any

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import CausalityError
from psyre.builder import build_graph
from psyre.clock import check_clocks
from psyre.clock_lowering import lower_buffers
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    Timing,
    logger,
)
from examples.src import bptt
from psyre.scheduler import Scheduler
from psyre.stream import Stream
from psyre.trace import present_values

# pylint: enable=g-importing-member,g-multiple-import

_TOL = 1e-12
_SCOTT = {'timing': Timing.SYNC, 'domain': Domain.SCOTT}
_DIM = bptt.DIMENSION

_PARAMS = bptt.RnnParams(wxh=0.6, whh=-0.4, bh=0.05)
# Two passes of the layer, with a gradient `dy` at every tick.
_X = [0.5, -0.3, 0.8, 0.1, -0.6, -0.2, 0.7, -0.5, 0.9, 0.3]
_DY = [0.1, -0.25, 0.4, 0.15, -0.3, 0.2, 0.05, -0.1, 0.35, 1.0]
_SAMPLES = [
    ([0.5, -0.3, 0.8, 0.1, -0.6], 0.4),
    ([-0.2, 0.7, -0.5, 0.9, 0.3], -0.3),
]
_LR = 0.5
_PASSES = 4  # Each sample twice.


def _forward(
    x_seq: Sequence[float], params: bptt.RnnParams[float]
) -> tuple[list[float], list[float]]:
  """One pass of the cell: the states `h` and the states before them."""
  hs, h_prevs, h = [], [], 0.0
  for x in x_seq:
    h_prevs.append(h)
    h = math.tanh(params.wxh * x + params.whh * h + params.bh)
    hs.append(h)
  return hs, h_prevs


def _backward(
    hs: Sequence[float], dys: Sequence[float], whh: float
) -> list[float]:
  """One pass of the reverse cell, from the last tick back to the first."""
  dzs, dz = [0.0] * len(hs), 0.0
  for t in reversed(range(len(hs))):
    dz = (dys[t] + dz * whh) * (1.0 - hs[t] * hs[t])
    dzs[t] = dz
  return dzs


def _python_layer() -> dict[str, list[float]]:
  """`grad_rnn_layer` on `_X` and `_DY`, pass by pass."""
  out = {'h': [], 'dz': [], 'dwxh': [], 'dwhh': [], 'dbh': []}
  for begin in range(0, len(_X), _DIM):
    x_seq = _X[begin : begin + _DIM]
    hs, h_prevs = _forward(x_seq, _PARAMS)
    dzs = _backward(hs, _DY[begin : begin + _DIM], _PARAMS.whh)
    out['h'] += hs
    out['dz'] += dzs
    out['dwxh'] += [dz * x for dz, x in zip(dzs, x_seq)]
    out['dwhh'] += [dz * h for dz, h in zip(dzs, h_prevs)]
    out['dbh'] += dzs
  return out


def _python_training(num_passes: int) -> list[dict[str, Any]]:
  """`bptt.train` on `_SAMPLES`: for each pass, what it computes."""
  params, passes = _PARAMS, []
  for p in range(num_passes):
    x_seq, y = _SAMPLES[p % len(_SAMPLES)]
    hs, h_prevs = _forward(x_seq, params)
    err = hs[-1] - y
    dzs = _backward(hs, [0.0] * (_DIM - 1) + [2.0 * err], params.whh)
    grads = bptt.RnnParams(
        wxh=sum(dz * x for dz, x in zip(dzs, x_seq)),
        whh=sum(dz * h for dz, h in zip(dzs, h_prevs)),
        bh=sum(dzs),
    )
    updated = bptt.RnnParams(*(w - _LR * g for w, g in zip(params, grads)))
    passes.append({
        'h': hs,
        'loss': err * err,
        'grads': grads,
        'params': params,
        'updated': updated,
    })
    params = updated
  return passes


def _per_tick(passes: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
  """Repeats the parameter tree `key` of each pass at every tick of the pass."""
  per_tick = {field: [] for field in bptt.RnnParams._fields}
  for p in passes:
    for field, values in per_tick.items():
      values.extend([getattr(p[key], field)] * _DIM)
  return per_tick


def _layer() -> dict[str, Stream]:
  """`grad_rnn_layer` on `_X` and `_DY`, with `_PARAMS`."""
  h, dz, grads = bptt.grad_rnn_layer(
      Stream(_X),
      _PARAMS.map(Stream),
      Stream(_DY),
      start=bptt.pass_start(),
      end=bptt.pass_end(),
  )
  return {
      'h': h,
      'dz': dz,
      'dwxh': grads.wxh,
      'dwhh': grads.whh,
      'dbh': grads.bh,
  }


class BpttTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    logger.setLevel(logging.WARNING)

  def _assert_close(
      self, actual: Sequence[Any], expected: Sequence[float], label: str
  ) -> None:
    """Asserts two lists of floats are equal within `_TOL`, tick by tick."""
    self.assertLen(actual, len(expected), label)
    for tick, (act, exp) in enumerate(zip(actual, expected)):
      where = f'{label}[{tick}]: {act!r} != {exp!r}'
      self.assertIsInstance(act, float, where)
      self.assertTrue(math.isclose(act, exp, rel_tol=_TOL, abs_tol=_TOL), where)

  def test_layer_matches_python_loop(self):
    traces = Scheduler.run(_layer, horizon=len(_X), **_SCOTT)
    # Every requested value is known: each pass ends inside the run.
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    for name, values in _python_layer().items():
      with self.subTest(name=name):
        self._assert_close(traces[name], values, name)
    # One cell, whatever the length of a pass.
    graph = build_graph(_layer, **_SCOTT)
    ops = [
        node.op
        for node in graph.nodes
        if node.name.startswith('grad_rnn_layer/')
    ]
    for op in ('tanh', 'fby', 'post'):
      self.assertEqual(ops.count(op), 1, op)

  def test_training_matches_python_loop(self):
    out = Scheduler.run(
        bptt.train, _SAMPLES, _PARAMS, lr=_LR, horizon=_PASSES * _DIM, **_SCOTT
    )
    # Every requested value is known: each pass, and with it its update, ends
    # inside the run.
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    passes = _python_training(_PASSES)
    hs = []
    for p in passes:
      hs.extend(p['h'])
    self._assert_close(out.h, hs, 'h')
    for tick, loss in enumerate(out.loss):
      if tick % _DIM == _DIM - 1:
        self._assert_close([loss], [passes[tick // _DIM]['loss']], 'loss')
      else:
        self.assertIs(loss, Absent, f'loss[{tick}]')
    # The gradients of a pass, its parameters and the parameters after its
    # update, at every tick of the pass.
    for key in ('grads', 'params', 'updated'):
      for field, expected in _per_tick(passes, key).items():
        with self.subTest(key=key, field=field):
          self._assert_close(
              getattr(getattr(out, key), field), expected, f'{key}.{field}'
          )
    # The loss of each sample goes down from one epoch to the next.
    self.assertLess(passes[2]['loss'], passes[0]['loss'])
    self.assertLess(passes[3]['loss'], passes[1]['loss'])

  def test_pass_cut_by_the_horizon_is_truncated(self):
    horizon = 2 * _DIM + 3
    out = Scheduler.run(
        bptt.train, _SAMPLES, _PARAMS, lr=_LR, horizon=horizon, **_SCOTT
    )
    # The third pass ends at tick `2 * _DIM + 4`, past the horizon: its
    # gradients and its update need that tick, so they are unknown (`Bottom`),
    # and the run is `truncated`. No value waits on itself: not `deadlocked`.
    self.assertTrue(Scheduler.truncated)
    self.assertFalse(Scheduler.deadlocked)
    passes = _python_training(3)
    # The forward pass and the parameters of the third pass are known.
    hs = []
    for p in passes:
      hs.extend(p['h'])
    self._assert_close(out.h, hs[:horizon], 'h')
    for key in ('grads', 'params', 'updated'):
      for field, expected in _per_tick(passes, key).items():
        with self.subTest(key=key, field=field):
          actual = getattr(getattr(out, key), field)
          if key == 'params':
            self._assert_close(actual, expected[:horizon], field)
          else:
            self._assert_close(actual[: 2 * _DIM], expected[: 2 * _DIM], field)
            self.assertEqual(actual[2 * _DIM :], [Bottom] * 3)

  def test_incremental_resume_resolves_truncated_pass(self):
    expected = Scheduler.run(
        bptt.train, _SAMPLES, _PARAMS, lr=_LR, horizon=_PASSES * _DIM, **_SCOTT
    )
    with Scheduler.open(
        bptt.train, _SAMPLES, _PARAMS, lr=_LR, **_SCOTT
    ) as sched:
      mid = sched.resume(horizon=2 * _DIM + 3)
      self.assertTrue(sched.truncated)
      self.assertFalse(sched.deadlocked)
      self.assertEqual(mid.grads.wxh[2 * _DIM :], [Bottom] * 3)

      pass3 = sched.resume(horizon=3 * _DIM)
      self.assertFalse(sched.truncated)
      self.assertFalse(sched.deadlocked)
      self._assert_close(
          pass3.grads.wxh, expected.grads.wxh[: 3 * _DIM], 'grads.wxh'
      )

      full = sched.resume(horizon=_PASSES * _DIM)
      self.assertFalse(sched.truncated)
      self.assertFalse(sched.deadlocked)
      self._assert_close(full.h, expected.h, 'h')
      self._assert_close(full.grads.wxh, expected.grads.wxh, 'grads.wxh')
      self._assert_close(full.updated.wxh, expected.updated.wxh, 'updated.wxh')

  def test_train_auto_matches_python_loop_and_infers_o1_buffers(self):
    g = build_graph(bptt.train_auto, _SAMPLES, _PARAMS, lr=_LR, **_SCOTT)
    clks = check_clocks(g)
    self.assertFalse(any(n.name.startswith('backfill') for n in g.nodes))
    auto_plans = {
        n.name: (
            clks.buffer_plan(n).kind,
            clks.buffer_plan(n).size,
            clks.buffer_plan(n).ordering,
            clks.buffer_plan(n).is_cycle_breaking,
        )
        for n in g.nodes
        if n.is_auto()
    }
    self.assertEqual(
        auto_plans,
        {
            'params_auto_0': ('fifo', 1, 'moore', True),
            'params_auto_1': ('fifo', 1, 'moore', True),
            'params_auto_2': ('fifo', 1, 'moore', True),
        },
    )
    lowered = lower_buffers(g, clks)
    self.assertEmpty([n for n in lowered.nodes if n.is_auto()])
    self.assertLen(
        [
            n
            for n in lowered.nodes
            if n.op == 'buffer'
            and n.kwargs.get('size') == 1
            and n.kwargs.get('ordering') == 'moore'
        ],
        3,
    )

    out = Scheduler.run(
        bptt.train_auto,
        _SAMPLES,
        _PARAMS,
        lr=_LR,
        horizon=_PASSES * _DIM,
        **_SCOTT,
    )
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    low_out = Scheduler.run_graph(
        lowered, horizon=_PASSES * _DIM, clocks=check_clocks(lowered)
    )
    self.assertEqual(low_out, out)

    async_out = Scheduler.run(
        bptt.train_auto,
        _SAMPLES,
        _PARAMS,
        lr=_LR,
        horizon=_PASSES * _DIM,
        timing=Timing.ASYNC,
        domain=Domain.SCOTT,
    )
    self.assertFalse(Scheduler.deadlocked)
    self.assertFalse(Scheduler.truncated)
    self._assert_close(async_out.h, out.h, 'async.h')
    self._assert_close(
        async_out.loss, present_values(out.loss), 'async.loss'
    )
    for key in ('params', 'grads', 'updated'):
      for field in bptt.RnnParams._fields:
        self._assert_close(
            getattr(getattr(async_out, key), field),
            present_values(getattr(getattr(out, key), field)),
            f'async.{key}.{field}',
        )
    passes = _python_training(_PASSES)
    hs = []
    for p in passes:
      hs.extend(p['h'])
    self._assert_close(out.h, hs, 'h')
    for field, expected in _per_tick(passes, 'params').items():
      with self.subTest(key='params', field=field):
        self._assert_close(
            getattr(out.params, field), expected, f'params.{field}'
        )
    # `loss`, `grads`, and `updated` live strictly on pass-end ticks.
    for tick in range(_PASSES * _DIM):
      is_end = tick % _DIM == _DIM - 1
      pass_idx = tick // _DIM
      if is_end:
        self._assert_close([out.loss[tick]], [passes[pass_idx]['loss']], 'loss')
      else:
        self.assertIs(out.loss[tick], Absent, f'loss[{tick}]')
      for key in ('grads', 'updated'):
        for field in bptt.RnnParams._fields:
          val = getattr(getattr(out, key), field)[tick]
          if is_end:
            self._assert_close(
                [val],
                [getattr(passes[pass_idx][key], field)],
                f'{key}.{field}[{tick}]',
            )
          else:
            self.assertIs(val, Absent, f'{key}.{field}[{tick}]')

    # Multi-cut incremental `resume()` keeps `h` and `params` known and
    # pass-end outputs `Absent` until resumed past each pass end.
    with Scheduler.open(
        bptt.train_auto, _SAMPLES, _PARAMS, lr=_LR, **_SCOTT
    ) as sched:
      for cut in (2, _DIM, _DIM + 2, 2 * _DIM + 3, _PASSES * _DIM):
        step = sched.resume(horizon=cut)
        self.assertFalse(sched.deadlocked)
        self.assertFalse(sched.truncated)
        self._assert_close(step.h, out.h[:cut], f'cut{cut}.h')
        self.assertEqual(step.loss, out.loss[:cut])
        for key in ('params', 'grads', 'updated'):
          for field in bptt.RnnParams._fields:
            self.assertEqual(
                getattr(getattr(step, key), field),
                getattr(getattr(out, key), field)[:cut],
                f'cut{cut}.{key}.{field}',
            )
      self.assertEqual(step, out)

    # Also verifies `dimension == 1` (`every(1)` == `base`): `auto()` infers
    # 3 cycle-breaking `shift_reg(1)` nodes (0 FIFOs) and matches `bptt.train`.
    for label, d1_samples in (
        ('two_samples', [([0.5], 0.4), ([-0.2], -0.3)]),
        ('one_sample', [([0.5], 0.4)]),
    ):
      with self.subTest(dim1=label):
        g_d1 = build_graph(
            bptt.train_auto, d1_samples, _PARAMS, lr=_LR, **_SCOTT
        )
        c_d1 = check_clocks(g_d1)
        self.assertEqual(
            {
                n.name: (
                    c_d1.buffer_plan(n).kind,
                    c_d1.buffer_plan(n).stages,
                    c_d1.buffer_plan(n).is_cycle_breaking,
                )
                for n in g_d1.nodes
                if n.is_auto()
            },
            {
                'params_auto_0': ('shift_reg', 1, True),
                'params_auto_1': ('shift_reg', 1, True),
                'params_auto_2': ('shift_reg', 1, True),
            },
        )
        low_d1 = lower_buffers(g_d1, c_d1)
        self.assertEmpty([n for n in low_d1.nodes if n.is_auto()])
        self.assertEmpty([n for n in low_d1.nodes if n.op == 'buffer'])
        self.assertLen(
            [
                n
                for n in low_d1.nodes
                if n.op == 'shift_reg' and n.kwargs.get('stages') == 1
            ],
            3,
        )
        out_bf = Scheduler.run(
            bptt.train, d1_samples, _PARAMS, lr=_LR, horizon=4, **_SCOTT
        )
        out_auto = Scheduler.run_graph(g_d1, horizon=4, clocks=c_d1)
        out_low = Scheduler.run_graph(
            low_d1, horizon=4, clocks=check_clocks(low_d1)
        )
        self.assertEqual(out_low, out_auto)
        self._assert_close(out_auto.h, out_bf.h, f'{label}.h')
        self._assert_close(out_auto.loss, out_bf.loss, f'{label}.loss')
        for key in ('params', 'grads', 'updated'):
          for field in bptt.RnnParams._fields:
            self._assert_close(
                getattr(getattr(out_auto, key), field),
                getattr(getattr(out_bf, key), field),
                f'{label}.{key}.{field}',
            )

  def test_cycles_through_post_need_the_scott_domain(self):
    def backfill() -> Stream:
      return bptt.backfill(Stream([1, 2, 3]), Stream([False, False, True]))

    programs = {
        'layer': _layer,
        'backfill': backfill,
        'train': functools.partial(bptt.train, _SAMPLES, _PARAMS),
        'train_auto': functools.partial(bptt.train_auto, _SAMPLES, _PARAMS),
    }
    for name, program in programs.items():
      with self.subTest(program=name):
        with self.assertRaisesRegex(CausalityError, 'post'):
          Scheduler.run(program, horizon=_DIM)
    self.assertEqual(Scheduler.run(backfill, horizon=3, **_SCOTT), [3, 3, 3])


if __name__ == '__main__':
  absltest.main()
