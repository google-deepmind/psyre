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
"""Unit tests for sparsely-gated Mixture of Experts (GMoE) and looped RNN."""

from collections.abc import Sequence
import logging
import math
import random
from typing import Any

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import check_causality
from psyre.builder import build_graph
from psyre.clock import check_clocks
from psyre.clock_lowering import lower_buffers
from psyre.common import (
    Absent,
    Domain,
    Timing,
    counter,
    logger,
    switch,
    when,
)
from examples.src import gmoe
from psyre.match import (
    case,
    match,
)
from psyre.math import (
    grad_top2_softmax,
    top2_softmax,
)
from psyre.scheduler import Scheduler
from psyre.stream import Stream
from tests import test_utils
from psyre.trace import (
    is_absent,
    is_present,
    present_values,
)

# pylint: enable=g-importing-member,g-multiple-import

_LEARNING_STEPS = 12


def reference_rnn_perceptron(
    x_seq: Sequence[float],
    params: Any,
) -> float:
  """Exact Python reference for the looped 1-layer RNN + ReLU perceptron."""
  h_seq: list[float] = []
  h_prev = 0.0
  for x_val in x_seq:
    h_prev = math.tanh(
        params.rnn.wxh * x_val + params.rnn.whh * h_prev + params.rnn.bh
    )
    h_seq.append(h_prev)
  return max(0.0, params.per.bh[0] + math.sumprod(h_seq, params.per.wxh))


def _ref_top2_softmax(
    s0: float, s1: float, s2: float
) -> tuple[float, float, float]:
  """Exact Python reference for `_sparse_top2_softmax`."""
  drop2 = s2 <= s0 and s2 <= s1
  drop1 = (not drop2) and (s1 <= s0)
  drop0 = (not drop2) and (not drop1)
  active = (not drop0, not drop1, not drop2)
  scores = (s0, s1, s2)
  s_max = max(s for s, a in zip(scores, active, strict=True) if a)
  exps = tuple(
      math.exp(s - s_max) if a else 0.0
      for s, a in zip(scores, active, strict=True)
  )
  z = sum(exps)
  return (exps[0] / z, exps[1] / z, exps[2] / z)


def _ref_chained_gmoe_loss(
    x_seq: Sequence[float],
    y_target: float,
    params: gmoe.ChainedGmoeParamValues,
) -> tuple[float, float, tuple[float, float, float]]:
  """Exact Python reference for chained GMoE with looped RNN experts."""
  scores = tuple(
      params.gate.b[k] + math.sumprod(x_seq, params.gate.w[k])
      for k in range(3)
  )
  g = _ref_top2_softmax(*scores)
  out = 0.0
  for k in range(3):
    if g[k] != 0.0:
      out += g[k] * reference_rnn_perceptron(x_seq, params.experts[k])
  return out, (out - y_target) ** 2, g


def _initial_chained_params(gmoe_mod: Any = gmoe) -> Any:
  """Returns deterministic chained GMoE-RNN parameters for 3 experts."""
  return gmoe_mod.GmoeParams(
      gate=gmoe_mod.GateParams(
          w=(
              [1.2, -0.4, 0.3, -0.2, 0.1],
              [-0.3, 1.1, -0.5, 0.4, -0.2],
              [-0.8, -0.5, 1.3, 0.3, 0.6],
          ),
          b=(0.15, -0.05, 0.1),
      ),
      experts=(
          gmoe_mod.ModelParams(
              rnn=gmoe_mod.RnnParams(wxh=0.35, whh=-0.25, bh=0.1),
              per=gmoe_mod.PerceptronParams(
                  wxh=[0.3, 0.4, -0.2, 0.5, 0.35],
                  bh=[0.6, 0.0, 0.0, 0.0, 0.0],
              ),
          ),
          gmoe_mod.ModelParams(
              rnn=gmoe_mod.RnnParams(wxh=-0.3, whh=0.4, bh=0.15),
              per=gmoe_mod.PerceptronParams(
                  wxh=[0.45, -0.25, 0.35, 0.2, 0.5],
                  bh=[0.7, 0.0, 0.0, 0.0, 0.0],
              ),
          ),
          gmoe_mod.ModelParams(
              rnn=gmoe_mod.RnnParams(wxh=0.25, whh=0.3, bh=-0.1),
              per=gmoe_mod.PerceptronParams(
                  wxh=[0.2, 0.35, 0.45, -0.15, 0.4],
                  bh=[0.8, 0.0, 0.0, 0.0, 0.0],
              ),
          ),
      ),
  )


def _chained_slice_params(
    trace: Sequence[Any], pass_idx: int, gmoe_mod: Any = gmoe
) -> Any:
  """Extracts chained GMoE-RNN parameter values for `pass_idx`."""
  dim = gmoe_mod.DIMENSION
  start = pass_idx * dim
  end = start + dim
  return gmoe_mod.extract_chained_params(trace[start:end])


def _assert_no_post_nodes(test_case: absltest.TestCase, graph: Any) -> None:
  """Asserts a Stage-1 Psyre graph contains zero reverse-time `post` nodes."""
  post_nodes = [n.name for n in graph.nodes if n.is_primitive('post')]
  test_case.assertEmpty(
      post_nodes, f'Expected strictly causal graph without post: {post_nodes}'
  )


def _build_hierarchical_dataset() -> list[tuple[list[float], float]]:
  return [
      ([1.0, 0.2, -0.8, 0.1, -0.3], 2.0),
      ([-0.9, 0.8, 0.9, 0.5, 0.6], 1.5),
      ([0.8, -0.9, 0.9, -0.2, 0.4], 1.8),
      ([0.3, 0.4, -0.2, 0.6, 0.2], 1.7),
  ]


class GmoeTest(absltest.TestCase):

  GMOE: Any = gmoe

  def setUp(self):
    super().setUp()
    logger.setLevel(logging.WARNING)

  def test_fixed_moe_demo_matches_paper_chronogram_and_clocks(self):
    gmoe_mod = self.GMOE
    graph = build_graph(gmoe_mod.mixture_of_experts_demo)
    check_causality(graph)
    clocks = check_clocks(graph)
    _assert_no_post_nodes(self, graph)
    traces = Scheduler.run_graph(graph, horizon=8, clocks=clocks)

    self.assertEqual(str(clocks.stream_clock(graph.output['o1'])), 'clock(c1)')
    self.assertEqual(str(clocks.stream_clock(graph.output['o2'])), 'clock(c2)')
    self.assertEqual(str(clocks.stream_clock(graph.output['o3'])), 'clock(c3)')

    self.assertEqual(
        traces['o1'], [3.0, Absent, 7.0, Absent, 11.0, Absent, 5.0, Absent]
    )
    self.assertEqual(
        traces['o2'], [4.0, 3.0, Absent, Absent, Absent, -1.0, 3.0, Absent]
    )
    self.assertEqual(
        traces['o3'], [Absent, 2.0, 4.5, 8.0, Absent, 18.0, Absent, 8.0]
    )
    self.assertSequenceAlmostEqual(
        traces['o'], [3.4, 2.7, 5.75, 8.0, 11.0, 2.8, 3.8, 8.0], places=12
    )
    self.assertEqual(
        traces['e1_recurrent'], [1.0, 0.0, 4.0, 0.0, 9.0, 0.0, 11.0, 0.0]
    )

  def test_relu_and_hyperparams_guards(self):
    gmoe_mod = self.GMOE
    self.assertEqual(gmoe_mod.DIMENSION, 5)
    self.assertEqual(gmoe_mod.DEFAULT_MAX_STEPS, 3)
    default_hp = gmoe_mod.HyperParams()
    self.assertEqual(default_hp.lr, gmoe_mod.DEFAULT_LEARNING_RATE)
    self.assertEqual(default_hp.max_steps, gmoe_mod.DEFAULT_MAX_STEPS)
    self.assertEqual(default_hp.holdout_index, 0)
    with self.assertRaisesRegex(ValueError, 'max_steps must be >= 1'):
      gmoe_mod.HyperParams(max_steps=0)

    def run_relu():
      scalar_neg = gmoe_mod.relu(-2.5)
      scalar_pos = gmoe_mod.relu(1.75)
      self.assertIsInstance(scalar_neg, Stream)
      self.assertIsInstance(scalar_pos, Stream)
      cond = Stream([True, False, True, True])
      return (
          scalar_neg,
          scalar_pos,
          gmoe_mod.relu(Stream([-2.5, 0.0, 1.75, -0.5])),
          gmoe_mod.relu(when(cond, Stream([-2.5, 1.0, 1.75, 0.0]))),
      )

    scalar_neg, scalar_pos, y, sparse = Scheduler.run(run_relu, horizon=4)
    self.assertEqual(scalar_neg, [0.0] * 4)
    self.assertEqual(scalar_pos, [1.75] * 4)
    self.assertEqual(y, [0.0, 0.0, 1.75, 0.0])
    self.assertEqual(sparse, [0.0, Absent, 1.75, 0.0])

  def test_single_fby_rnn_perceptron_rtrl_matches_finite_diff_sync_and_kahn(
      self,
  ):
    gmoe_mod = self.GMOE
    dim = gmoe_mod.DIMENSION
    x_seq = [0.6, -0.4, 0.3, -0.2, 0.5]
    y_target = 1.75
    params = gmoe_mod.ModelParams(
        rnn=gmoe_mod.RnnParams(wxh=0.35, whh=-0.45, bh=0.12),
        per=gmoe_mod.PerceptronParams(
            wxh=[0.4, -0.3, 0.5, 0.25, 0.6],
            bh=[0.8, 0.0, 0.0, 0.0, 0.0],
        ),
    )

    def ref_loss(p):
      return (reference_rnn_perceptron(x_seq, p) - y_target) ** 2

    def circuit():
      p_s = gmoe_mod.periodic_param_stream(params)
      x_s = Stream.periodic(x_seq, [0.0])
      y_fwd = gmoe_mod.forward(x_s, p_s)
      y_bwd, loss_bwd, grads = gmoe_mod.grad_rnn_perceptron(
          x_s, y_target, p_s
      )
      return y_fwd, y_bwd, loss_bwd, grads

    # Pass 0 computes forward prediction/loss; pass 1 emits latched gradients.
    horizon = 2 * dim
    sync_out = Scheduler.run(circuit, horizon=horizon, timing=Timing.SYNC)
    assert Scheduler.graph is not None
    _assert_no_post_nodes(self, Scheduler.graph)
    fby_nodes = [
        n.name
        for n in Scheduler.graph.nodes
        if n.is_primitive('fby') and n.name.startswith('rnn_layer/')
    ]
    self.assertLen(fby_nodes, 1)

    kahn_out = Scheduler.run(circuit, horizon=horizon, timing=Timing.ASYNC)
    self.assertFalse(Scheduler.deadlocked)
    self.assertEqual(kahn_out, sync_out)

    y_fwd, y_bwd, loss_bwd, grad_traces = sync_out
    self.assertSequenceAlmostEqual(y_fwd[:dim], y_bwd[:dim], places=12)
    self.assertAlmostEqual(loss_bwd[dim - 1], ref_loss(params), places=12)

    eps = 1e-6
    for field in ('wxh', 'whh', 'bh'):
      base = getattr(params.rnn, field)
      p_plus = params._replace(rnn=params.rnn._replace(**{field: base + eps}))
      p_minus = params._replace(rnn=params.rnn._replace(**{field: base - eps}))
      fd = (ref_loss(p_plus) - ref_loss(p_minus)) / (2.0 * eps)
      for t in range(dim, 2 * dim):
        self.assertAlmostEqual(
            getattr(grad_traces[t].rnn, field), fd, places=6
        )

    for i in range(dim):
      wp, wm = list(params.per.wxh), list(params.per.wxh)
      wp[i] += eps
      wm[i] -= eps
      fd_w = (
          ref_loss(params._replace(per=params.per._replace(wxh=wp)))
          - ref_loss(params._replace(per=params.per._replace(wxh=wm)))
      ) / (2.0 * eps)
      self.assertAlmostEqual(grad_traces[dim + i].per.wxh, fd_w, places=6)

    bp = [params.per.bh[0] + eps] + list(params.per.bh[1:])
    bm = [params.per.bh[0] - eps] + list(params.per.bh[1:])
    fd_b = (
        ref_loss(params._replace(per=params.per._replace(bh=bp)))
        - ref_loss(params._replace(per=params.per._replace(bh=bm)))
    ) / (2.0 * eps)
    self.assertAlmostEqual(grad_traces[dim].per.bh, fd_b, places=6)
    self.assertEqual(
        [grad_traces[t].per.bh for t in range(dim + 1, 2 * dim)],
        [0.0] * (dim - 1),
    )

  def test_chained_gmoe_rnn_dispatch_clocks_and_causal_rtrl_gradients(self):
    gmoe_mod = self.GMOE
    params = _initial_chained_params(gmoe_mod)
    # 3 distinct sequences designed to drop experts 2, 0, and 1 respectively.
    sequences = [
        ([1.0, 0.2, -0.8, 0.1, -0.3], 1.8),
        ([-0.9, 0.8, 0.9, 0.5, 0.6], 1.4),
        ([0.8, -0.9, 0.9, -0.2, 0.4], 1.6),
    ]
    dim = gmoe_mod.DIMENSION
    # 2-pass causal pipeline: sample p's prediction lands in pass p + 1 and its
    # parameter gradients land in pass p + 2.
    horizon = (len(sequences) + 2) * dim

    def circuit():
      tick = counter()
      pass_idx = tick // dim
      in_pass = tick % dim
      pass_reset = in_pass == 0
      samples = gmoe_mod.dataset_streams(sequences, in_pass=in_pass)
      sample = gmoe_mod.LabeledStream(
          x=switch(
              pass_idx,
              {i: s.x for i, s in enumerate(samples)},
              default=0.0,
          ),
          y=switch(
              pass_idx,
              {i: s.y for i, s in enumerate(samples)},
              default=0.0,
          ),
      )
      p_s = gmoe_mod.periodic_chained_param_stream(params)
      fwd = gmoe_mod.chained_gmoe_forward(
          sample.x,
          p_s,
          in_pass=in_pass,
          pass_reset=pass_reset,
      )
      bwd = gmoe_mod.grad_chained_gmoe(
          sample.x,
          sample.y,
          p_s,
          in_pass=in_pass,
          pass_reset=pass_reset,
      )
      return fwd, bwd

    fwd_out, bwd_out = Scheduler.run(circuit, horizon=horizon)
    self.assertFalse(Scheduler.deadlocked)
    assert Scheduler.graph is not None
    _assert_no_post_nodes(self, Scheduler.graph)
    self.assertSequenceAlmostEqual(fwd_out.o, bwd_out.o, places=12)

    # Pass 0 is the silent gate warm-up pass: all experts stay Absent.
    for k in range(3):
      self.assertEqual(bwd_out.conds[k][:dim], [False] * dim)
      self.assertEqual(bwd_out.expert_outputs[k][:dim], [Absent] * dim)
      self.assertEqual(fwd_out.expert_outputs[k][:dim], [Absent] * dim)
    # Passes 0 and 1 emit zero parameter gradients while the pipeline fills.
    zero_frame = gmoe_mod.zero_chained_params()
    self.assertEqual(bwd_out.grads[: 2 * dim], [zero_frame] * (2 * dim))

    eps = 1e-6
    dropped_passes: set[int] = set()
    for p_idx, (x_seq, y_target) in enumerate(sequences):
      fwd_start = (p_idx + 1) * dim
      fwd_end = fwd_start + dim
      grad_start = (p_idx + 2) * dim
      grad_end = grad_start + dim
      with self.subTest(pass_idx=p_idx, x_seq=x_seq):
        ref_o, ref_l, ref_g = _ref_chained_gmoe_loss(x_seq, y_target, params)
        self.assertAlmostEqual(bwd_out.o[fwd_end - 1], ref_o, places=12)
        self.assertAlmostEqual(bwd_out.loss[fwd_end - 1], ref_l, places=12)

        def _chain_fd(p_plus, p_minus, xs=x_seq, yt=y_target):
          return (
              _ref_chained_gmoe_loss(xs, yt, p_plus)[1]
              - _ref_chained_gmoe_loss(xs, yt, p_minus)[1]
          ) / (2.0 * eps)

        # 1. All 15 gate weights + 3 gate biases (delayed to pass p + 2).
        for k in range(3):
          for i in range(dim):
            w_p = [list(v) for v in params.gate.w]
            w_m = [list(v) for v in params.gate.w]
            w_p[k][i] += eps
            w_m[k][i] -= eps
            fd_w = _chain_fd(
                params._replace(gate=params.gate._replace(w=tuple(w_p))),
                params._replace(gate=params.gate._replace(w=tuple(w_m))),
            )
            self.assertAlmostEqual(
                bwd_out.grads[grad_start + i].gate.w[k], fd_w, places=6
            )

          b_p, b_m = list(params.gate.b), list(params.gate.b)
          b_p[k] += eps
          b_m[k] -= eps
          fd_b = _chain_fd(
              params._replace(gate=params.gate._replace(b=tuple(b_p))),
              params._replace(gate=params.gate._replace(b=tuple(b_m))),
          )
          for t in range(grad_start, grad_end):
            self.assertAlmostEqual(
                bwd_out.grads[t].gate.b[k], fd_b, places=6
            )

        # 2. Dynamic dispatch presence (pass p + 1) & expert grads (pass p + 2).
        for k in range(3):
          exp_k = params.experts[k]
          pass_conds = bwd_out.conds[k][fwd_start:fwd_end]
          if ref_g[k] == 0.0:
            dropped_passes.add(k)
            self.assertEqual(pass_conds, [False] * dim)
            self.assertEqual(
                bwd_out.expert_outputs[k][fwd_start:fwd_end], [Absent] * dim
            )
            self.assertEqual(
                fwd_out.expert_outputs[k][fwd_start:fwd_end], [Absent] * dim
            )
            self.assertEqual(
                [
                    bwd_out.grads[t].experts[k]
                    for t in range(grad_start, grad_end)
                ],
                [zero_frame.experts[k]] * dim,
            )
            continue

          self.assertEqual(pass_conds, [True] * dim)
          for t in range(fwd_start, fwd_end):
            self.assertTrue(is_present(bwd_out.expert_outputs[k], t))
            self.assertTrue(is_present(fwd_out.expert_outputs[k], t))

          for field in ('wxh', 'whh', 'bh'):
            base_val = getattr(exp_k.rnn, field)
            exps_p, exps_m = list(params.experts), list(params.experts)
            exps_p[k] = exp_k._replace(
                rnn=exp_k.rnn._replace(**{field: base_val + eps})
            )
            exps_m[k] = exp_k._replace(
                rnn=exp_k.rnn._replace(**{field: base_val - eps})
            )
            fd_r = _chain_fd(
                params._replace(experts=tuple(exps_p)),
                params._replace(experts=tuple(exps_m)),
            )
            for t in range(grad_start, grad_end):
              self.assertAlmostEqual(
                  getattr(bwd_out.grads[t].experts[k].rnn, field),
                  fd_r,
                  places=6,
              )

          for i in range(dim):
            pw_p, pw_m = list(exp_k.per.wxh), list(exp_k.per.wxh)
            pw_p[i] += eps
            pw_m[i] -= eps
            exps_p, exps_m = list(params.experts), list(params.experts)
            exps_p[k] = exp_k._replace(per=exp_k.per._replace(wxh=pw_p))
            exps_m[k] = exp_k._replace(per=exp_k.per._replace(wxh=pw_m))
            fd_pw = _chain_fd(
                params._replace(experts=tuple(exps_p)),
                params._replace(experts=tuple(exps_m)),
            )
            self.assertAlmostEqual(
                bwd_out.grads[grad_start + i].experts[k].per.wxh,
                fd_pw,
                places=6,
            )

          pb_p = [exp_k.per.bh[0] + eps] + list(exp_k.per.bh[1:])
          pb_m = [exp_k.per.bh[0] - eps] + list(exp_k.per.bh[1:])
          exps_p, exps_m = list(params.experts), list(params.experts)
          exps_p[k] = exp_k._replace(per=exp_k.per._replace(bh=pb_p))
          exps_m[k] = exp_k._replace(per=exp_k.per._replace(bh=pb_m))
          fd_pb = _chain_fd(
              params._replace(experts=tuple(exps_p)),
              params._replace(experts=tuple(exps_m)),
          )
          self.assertAlmostEqual(
              bwd_out.grads[grad_start].experts[k].per.bh, fd_pb, places=6
          )
          self.assertEqual(
              [
                  bwd_out.grads[t].experts[k].per.bh
                  for t in range(grad_start + 1, grad_end)
              ],
              [0.0] * (dim - 1),
          )
    self.assertEqual(dropped_passes, {0, 1, 2})

    # Verify Absent-elision equivalence under ASYNC timing.
    k_fwd, k_bwd = Scheduler.run(
        circuit, horizon=horizon, timing=Timing.ASYNC
    )
    self.assertFalse(Scheduler.deadlocked)
    self.assertEqual(k_fwd.o, fwd_out.o)
    self.assertEqual(k_bwd.o, bwd_out.o)
    self.assertEqual(k_bwd.loss, bwd_out.loss)
    for k in range(3):
      test_utils.assert_absent_bottom_elision(
          self, bwd_out.expert_outputs[k], k_bwd.expert_outputs[k]
      )
    test_utils.assert_absent_bottom_elision(self, bwd_out.grads, k_bwd.grads)

  def test_chained_gmoe_rnn_training_converges_and_freezes_inactive_experts(
      self,
  ):
    gmoe_mod = self.GMOE
    initial = _initial_chained_params(gmoe_mod)
    dim = gmoe_mod.DIMENSION
    # Alternating sequences activating {0,1}, {1,2}, {0,2} cyclically —
    # every expert transitions active -> inactive -> active repeatedly.
    dataset = [
        ([1.0, 0.2, -0.8, 0.1, -0.3], 2.0),
        ([-0.9, 0.8, 0.9, 0.5, 0.6], 1.5),
        ([0.8, -0.9, 0.9, -0.2, 0.4], 1.8),
    ]
    num_steps = 12
    horizon = (num_steps + 2) * dim

    out = Scheduler.run(
        gmoe_mod.train_chained_gmoe,
        dataset,
        initial,
        lr=0.02,
        horizon=horizon,
    )
    self.assertFalse(Scheduler.deadlocked)
    assert Scheduler.graph is not None
    _assert_no_post_nodes(self, Scheduler.graph)
    train_clks = check_clocks(Scheduler.graph)
    train_plans = {
        n.name: (
            train_clks.buffer_plan(n).kind,
            train_clks.buffer_plan(n).stages,
            train_clks.buffer_plan(n).is_cycle_breaking,
        )
        for n in Scheduler.graph.nodes
        if n.is_auto()
    }
    self.assertEqual(train_plans, {'prev_params': ('shift_reg', dim, True)})
    low_train = lower_buffers(Scheduler.graph, train_clks)
    self.assertEmpty([n for n in low_train.nodes if n.is_auto()])
    self.assertEqual(
        [
            (n.name, n.kwargs.get('stages'))
            for n in low_train.nodes
            if n.op == 'shift_reg'
        ],
        [('prev_params', dim)],
    )
    low_train_out = Scheduler.run_graph(
        low_train, horizon=horizon, clocks=check_clocks(low_train)
    )
    self.assertEqual(low_train_out.loss, out.loss)
    self.assertEqual(low_train_out.params, out.params)

    # Losses emit at pass-end of every pass from pass 1 onward.
    train_losses = [float(v) for v in present_values(out.loss)]
    self.assertLen(train_losses, num_steps + 1)
    expected_ticks = {
        (pass_idx + 1) * dim - 1 for pass_idx in range(1, num_steps + 2)
    }
    for t in range(horizon):
      self.assertEqual(is_present(out.loss, t), t in expected_ticks)

    # Warm-up passes 0 and 1 leave parameters unchanged at `initial`.
    self.assertEqual(_chained_slice_params(out.params, 0, gmoe_mod), initial)
    self.assertEqual(_chained_slice_params(out.params, 1, gmoe_mod), initial)

    # Sample `step` runs experts on pass `step + 1` and updates on `step + 2`.
    skipped_counts = [0, 0, 0]
    for step in range(num_steps):
      fwd_start = (step + 1) * dim
      fwd_end = fwd_start + dim
      prev_p = _chained_slice_params(out.params, step + 1, gmoe_mod)
      next_p = _chained_slice_params(out.params, step + 2, gmoe_mod)
      for k in range(3):
        cond_slice = out.conds[k][fwd_start:fwd_end]
        if all(cond_slice):
          for t in range(fwd_start, fwd_end):
            self.assertTrue(is_present(out.expert_outputs[k], t))
        else:
          self.assertEqual(cond_slice, [False] * dim)
          skipped_counts[k] += 1
          self.assertEqual(
              out.expert_outputs[k][fwd_start:fwd_end], [Absent] * dim
          )
          self.assertEqual(next_p.experts[k], prev_p.experts[k])
    for k in range(3):
      self.assertGreater(skipped_counts[k], 0)

    trained = gmoe_mod.extract_chained_params(out.params)
    self.assertEqual(
        _chained_slice_params(out.params, num_steps + 1, gmoe_mod),
        trained,
    )

    # Verify ASYNC and SCOTT modes match SYNC under Absent elision.
    for timing, domain in (
        (Timing.ASYNC, Domain.KAHN),
        (Timing.SYNC, Domain.SCOTT),
        (Timing.ASYNC, Domain.SCOTT),
    ):
      with self.subTest(case='train_parity', timing=timing, domain=domain):
        m_out = Scheduler.run(
            gmoe_mod.train_chained_gmoe,
            dataset,
            initial,
            lr=0.02,
            horizon=horizon,
            timing=timing,
            domain=domain,
        )
        self.assertFalse(Scheduler.deadlocked)
        if timing is Timing.SYNC:
          self.assertEqual(m_out.loss, out.loss)
          self.assertEqual(m_out.params, out.params)
        else:
          test_utils.assert_absent_bottom_elision(self, out.loss, m_out.loss)
          for k in range(3):
            test_utils.assert_absent_bottom_elision(
                self, out.expert_outputs[k], m_out.expert_outputs[k]
            )
          test_utils.assert_absent_bottom_elision(
              self, out.params, m_out.params
          )

    # Evaluate trained model with `eval_chained_gmoe` (requires `(N + 1) * D`).
    eval_horizon = (len(dataset) + 1) * dim
    eval_trace = Scheduler.run(
        gmoe_mod.eval_chained_gmoe,
        dataset,
        trained,
        horizon=eval_horizon,
    )
    assert Scheduler.graph is not None
    self.assertEmpty(
        [
            n
            for n in Scheduler.graph.nodes
            if n.is_auto() or n.op in ('shift_reg', 'buffer')
        ]
    )
    self.assertLen(
        [
            n
            for n in Scheduler.graph.nodes
            if n.op == 'fby' and n.kwargs.get('n') == dim
        ],
        1,
    )
    eval_losses = [float(v) for v in present_values(eval_trace)]
    self.assertLen(eval_losses, len(dataset))
    ref_trained_losses = [
        _ref_chained_gmoe_loss(x_seq, y_target, trained)[1]
        for x_seq, y_target in dataset
    ]
    for actual, expected in zip(eval_losses, ref_trained_losses, strict=True):
      self.assertAlmostEqual(actual, expected, places=9)
    for domain in (Domain.KAHN, Domain.SCOTT):
      with self.subTest(case='eval_async', domain=domain):
        eval_async = Scheduler.run(
            gmoe_mod.eval_chained_gmoe,
            dataset,
            trained,
            horizon=eval_horizon,
            timing=Timing.ASYNC,
            domain=domain,
        )
        test_utils.assert_absent_bottom_elision(self, eval_trace, eval_async)

    ref_init_losses = [
        _ref_chained_gmoe_loss(x_seq, y_target, initial)[1]
        for x_seq, y_target in dataset
    ]
    self.assertLess(sum(eval_losses), sum(ref_init_losses))

  def test_hierarchical_training_random_init_leave_one_out_and_inference(self):
    gmoe_mod = self.GMOE
    dim = gmoe_mod.DIMENSION
    samples = _build_hierarchical_dataset()

    # 1 INIT + 2 pipeline warm-up + _LEARNING_STEPS updates + 2 extra passes.
    train_passes = 1 + 2 + _LEARNING_STEPS + 2
    train_horizon = train_passes * dim
    # 1 INIT + 1 gate warm-up + len(samples) eval passes + 1 extra pass.
    infer_passes = 1 + 1 + len(samples) + 1
    infer_horizon = infer_passes * dim

    def run_train_and_eval(ds):
      train_out = Scheduler.run(
          gmoe_mod.hierarchical_model,
          dataset=ds,
          initial_mode=gmoe_mod.Mode.TRAINING,
          train_init_state=gmoe_mod.TrainingState.INIT_RANDOM,
          hyperparams=gmoe_mod.HyperParams(
              lr=0.01,
              max_steps=_LEARNING_STEPS,
              holdout_index=3,
          ),
          horizon=train_horizon,
      )
      trained = gmoe_mod.normalize_chained_params(
          gmoe_mod.extract_chained_params(train_out.params)
      )
      infer_out = Scheduler.run(
          gmoe_mod.hierarchical_model,
          dataset=ds,
          params=trained,
          initial_mode=gmoe_mod.Mode.INFERENCE,
          horizon=infer_horizon,
      )
      return train_out, infer_out, trained

    saved_rng = random.getstate()
    try:
      random.seed(7)
      train_out, infer_out, saved_params = run_train_and_eval(samples)
    finally:
      random.setstate(saved_rng)

    self.assertEqual(train_out.mode, [gmoe_mod.Mode.TRAINING] * train_horizon)
    self.assertIsNone(train_out.eval_loss)
    assert train_out.train_loss is not None
    assert train_out.params is not None

    present_train_losses = [
        float(v) for v in present_values(train_out.train_loss)
    ]
    self.assertLen(present_train_losses, _LEARNING_STEPS)
    expected_train_ticks = {
        (step_idx + 3) * dim - 1 for step_idx in range(_LEARNING_STEPS)
    }
    for tick in range(train_horizon):
      self.assertEqual(
          is_present(train_out.train_loss, tick), tick in expected_train_ticks
      )
    self.assertLess(
        sum(present_train_losses[-3:]) / 3.0,
        sum(present_train_losses[:3]) / 3.0,
    )

    # Parameters stay frozen past pass `2 + _LEARNING_STEPS`.
    final_slice = _chained_slice_params(
        train_out.params, 2 + _LEARNING_STEPS, gmoe_mod
    )
    extra_1 = _chained_slice_params(
        train_out.params, 2 + _LEARNING_STEPS + 1, gmoe_mod
    )
    extra_2 = _chained_slice_params(
        train_out.params, 2 + _LEARNING_STEPS + 2, gmoe_mod
    )
    self.assertEqual(final_slice, extra_1)
    self.assertEqual(final_slice, extra_2)
    self.assertEqual(saved_params, final_slice)

    # Inference evaluates loss on every sample (including held-out index 3).
    self.assertEqual(infer_out.mode, [gmoe_mod.Mode.INFERENCE] * infer_horizon)
    self.assertIsNone(infer_out.params)
    self.assertIsNone(infer_out.train_loss)
    assert infer_out.eval_loss is not None
    expected_eval_ticks = {
        (idx + 3) * dim - 1 for idx in range(len(samples))
    }
    for tick in range(infer_horizon):
      self.assertEqual(
          is_present(infer_out.eval_loss, tick), tick in expected_eval_ticks
      )
    recorded_eval_losses = [
        float(v) for v in present_values(infer_out.eval_loss)
    ]
    expected_eval_losses = [
        _ref_chained_gmoe_loss(x_seq, y_target, saved_params)[1]
        for x_seq, y_target in samples
    ]
    for actual, expected in zip(
        recorded_eval_losses, expected_eval_losses, strict=True
    ):
      self.assertAlmostEqual(actual, expected, places=9)

    # Leave-one-out check: perturbing only held-out sample 3 leaves training
    # losses and trained parameters unchanged.
    perturbed = list(samples)
    perturbed[3] = (perturbed[3][0], 10.0)
    saved_rng = random.getstate()
    try:
      random.seed(7)
      alt_train, alt_infer, alt_params = run_train_and_eval(perturbed)
    finally:
      random.setstate(saved_rng)
    self.assertEqual(
        [float(v) for v in present_values(alt_train.train_loss)],
        present_train_losses,
    )
    self.assertEqual(alt_params, saved_params)
    alt_eval = [float(v) for v in present_values(alt_infer.eval_loss)]
    self.assertEqual(alt_eval[:3], recorded_eval_losses[:3])
    self.assertNotAlmostEqual(alt_eval[3], recorded_eval_losses[3])

  def test_hierarchical_mode_switch_and_load_init_state_sync_and_kahn(self):
    gmoe_mod = self.GMOE
    dim = gmoe_mod.DIMENSION
    samples = _build_hierarchical_dataset()
    initial_params = _initial_chained_params(gmoe_mod)

    infer_passes = 1 + 1 + len(samples)
    train_passes = 1 + 2 + gmoe_mod.DEFAULT_MAX_STEPS + 2
    infer_ticks = infer_passes * dim
    train_ticks = train_passes * dim
    total_horizon = infer_ticks + train_ticks

    def main():
      switch_s = when(Stream(True), Stream.once(infer_ticks - 1))
      out = gmoe_mod.hierarchical_model(
          dataset=samples,
          params=initial_params,
          initial_mode=gmoe_mod.Mode.INFERENCE,
          switch_mode=switch_s,
          train_init_state=gmoe_mod.TrainingState.INIT_LOAD,
          hyperparams=gmoe_mod.HyperParams(lr=0.02, holdout_index=0),
      )
      return out, switch_s

    out, switch_trace = Scheduler.run(main, horizon=total_horizon)
    self.assertFalse(Scheduler.deadlocked)
    assert Scheduler.graph is not None
    _assert_no_post_nodes(self, Scheduler.graph)
    self.assertLess(len(Scheduler.graph.nodes), 270)

    self.assertEqual(
        switch_trace, [t == infer_ticks - 1 for t in range(total_horizon)]
    )
    eval_done = {(idx + 3) * dim - 1 for idx in range(len(samples))}
    train_done = {
        infer_ticks + (idx + 3) * dim - 1
        for idx in range(gmoe_mod.DEFAULT_MAX_STEPS)
    }
    for t in range(total_horizon):
      self.assertEqual(is_present(out.eval_loss, t), t in eval_done)
      self.assertEqual(is_present(out.train_loss, t), t in train_done)
      self.assertEqual(is_absent(out.params, t), t < infer_ticks)

    self.assertEqual(
        out.mode,
        [gmoe_mod.Mode.INFERENCE] * infer_ticks
        + [gmoe_mod.Mode.TRAINING] * train_ticks,
    )

    pre_eval = [float(v) for v in present_values(out.eval_loss)]
    self.assertLen(pre_eval, len(samples))
    for actual, (x_seq, y_target) in zip(pre_eval, samples, strict=True):
      self.assertAlmostEqual(
          actual,
          _ref_chained_gmoe_loss(x_seq, y_target, initial_params)[1],
          places=9,
      )

    # INIT_LOAD loads `initial_params` on pass `infer_passes`, keeps them
    # through the 2 warm-up passes, then completes `DEFAULT_MAX_STEPS` updates.
    self.assertEqual(
        _chained_slice_params(out.params, infer_passes, gmoe_mod),
        initial_params,
    )
    trained_params = gmoe_mod.extract_chained_params(out.params)
    self.assertEqual(
        _chained_slice_params(
            out.params,
            infer_passes + 2 + gmoe_mod.DEFAULT_MAX_STEPS,
            gmoe_mod,
        ),
        trained_params,
    )
    self.assertEqual(
        _chained_slice_params(
            out.params,
            infer_passes + 2 + gmoe_mod.DEFAULT_MAX_STEPS + 1,
            gmoe_mod,
        ),
        trained_params,
    )
    self.assertNotEqual(trained_params, initial_params)
    pre_train_subset = [v for idx, v in enumerate(pre_eval) if idx != 0]
    post_train_subset = [
        _ref_chained_gmoe_loss(x_seq, y_target, trained_params)[1]
        for idx, (x_seq, y_target) in enumerate(samples)
        if idx != 0
    ]
    self.assertLess(sum(post_train_subset), sum(pre_train_subset))

    # Full hierarchical automaton SYNC == ASYNC Absent-elision equivalence.
    k_out, k_switch = Scheduler.run(
        main, horizon=total_horizon, timing=Timing.ASYNC
    )
    self.assertFalse(Scheduler.deadlocked)
    for k_tr in (k_out.mode, k_switch, k_out.train_loss, k_out.eval_loss):
      test_utils.assert_no_sentinels(self, k_tr)
    self.assertEqual(k_out.mode, out.mode)
    self.assertEqual(k_switch, switch_trace)
    self.assertEqual(k_out.train_loss, present_values(out.train_loss))
    self.assertEqual(k_out.eval_loss, pre_eval)
    test_utils.assert_absent_bottom_elision(self, out.params, k_out.params)

    # Switching TRAINING -> INFERENCE evaluates the newly trained weights.
    ti_train_ticks = (1 + 2 + gmoe_mod.DEFAULT_MAX_STEPS) * dim

    def train_then_infer():
      sw = when(Stream(True), Stream.once(ti_train_ticks - 1))
      return gmoe_mod.hierarchical_model(
          dataset=samples,
          params=initial_params,
          initial_mode=gmoe_mod.Mode.TRAINING,
          switch_mode=sw,
          train_init_state=gmoe_mod.TrainingState.INIT_LOAD,
          hyperparams=gmoe_mod.HyperParams(lr=0.02, holdout_index=0),
      )

    ti_out = Scheduler.run(
        train_then_infer, horizon=ti_train_ticks + infer_ticks
    )
    ti_eval = [float(v) for v in present_values(ti_out.eval_loss)]
    self.assertLen(ti_eval, len(samples))
    for actual, (x_seq, y_target) in zip(ti_eval, samples, strict=True):
      self.assertAlmostEqual(
          actual,
          _ref_chained_gmoe_loss(x_seq, y_target, trained_params)[1],
          places=9,
      )

  def test_normalize_extract_and_inference_guards(self):
    gmoe_mod = self.GMOE
    expert = gmoe_mod.ModelParams(
        rnn=gmoe_mod.RnnParams(wxh=0.25, whh=-0.1, bh=0.05),
        per=gmoe_mod.PerceptronParams(wxh=[0.1, 0.2, 0.3], bh=[0.4, 0.4, 0.4]),
    )
    expected = gmoe_mod.GmoeParams(
        gate=gmoe_mod.GateParams(
            w=([1.0, 2.0, 3.0], [0.5, 0.5, 0.5], [-1.0, 0.0, 1.0]),
            b=(0.1, 0.2, 0.3),
        ),
        experts=(expert, expert, expert),
    )
    frames = [
        gmoe_mod.GmoeParams(
            gate=gmoe_mod.GateParams(
                w=(
                    expected.gate.w[0][i],
                    expected.gate.w[1][i],
                    expected.gate.w[2][i],
                ),
                b=expected.gate.b,
            ),
            experts=tuple(
                gmoe_mod.ModelParams(
                    rnn=expert.rnn,
                    per=gmoe_mod.PerceptronParams(
                        wxh=expert.per.wxh[i], bh=expert.per.bh[i]
                    ),
                )
                for _ in range(3)
            ),
        )
        for i in range(3)
    ]
    self.assertEqual(
        gmoe_mod.extract_chained_params(frames, dimension=3), expected
    )

    # Verify `psyre.math.top2_softmax` and `grad_top2_softmax` tie-breaking/VJP.
    score_cases = [
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 2.0),
        (2.0, 1.0, 1.0),
        (1.0, 2.0, 1.0),
        (1.2, -0.3, 0.7),
    ]
    sm_out, gsm_out = Scheduler.run(
        lambda: (
            top2_softmax(Stream(score_cases)),
            grad_top2_softmax(
                top2_softmax(Stream([(1.2, -0.3, 0.7)])),
                Stream([(0.5, -1.0, 0.25)]),
            ),
        ),
        horizon=len(score_cases),
    )
    for got, triple_scores in zip(sm_out, score_cases, strict=True):
      self.assertSequenceAlmostEqual(
          got, _ref_top2_softmax(*triple_scores), places=12
      )
    self.assertAlmostEqual(gsm_out[0][1], 0.0, places=12)
    with self.assertRaises(ExceptionGroup) as cm_sm:
      Scheduler.run(lambda: top2_softmax(Stream([(1.0,)])), horizon=1)
    self.assertRegex(str(cm_sm.exception.exceptions[0]), 'at least 2')
    with self.assertRaises(ExceptionGroup) as cm_gsm:
      Scheduler.run(
          lambda: grad_top2_softmax(Stream([(0.5, 0.5)]), Stream([(1.0,)])),
          horizon=1,
      )
    self.assertRegex(str(cm_gsm.exception.exceptions[0]), 'length mismatch')

    p3 = gmoe_mod.ModelParams(
        rnn=gmoe_mod.RnnParams(wxh=0.2, whh=-0.1, bh=0.05),
        per=gmoe_mod.PerceptronParams(wxh=[0.1, 0.2, 0.3], bh=0.5),
    )
    self.assertEqual(
        gmoe_mod.normalize_params(p3, dimension=3).per.bh, [0.5, 0.5, 0.5]
    )
    with self.assertRaisesRegex(ValueError, 'Shared parameter'):
      gmoe_mod.normalize_params(
          p3._replace(rnn=gmoe_mod.RnnParams(wxh=[0.1] * 3, whh=0.0, bh=0.0)),
          dimension=3,
      )
    with self.assertRaisesRegex(TypeError, 'not bool'):
      gmoe_mod.normalize_params(
          p3._replace(rnn=gmoe_mod.RnnParams(wxh=True, whh=0.0, bh=0.0)),
          dimension=3,
      )
    with self.assertRaisesRegex(TypeError, 'not str'):
      gmoe_mod.normalize_params(
          p3._replace(per=gmoe_mod.PerceptronParams(wxh='abc', bh=0.0)),
          dimension=3,
      )
    with self.assertRaisesRegex(ValueError, 'could not convert|invalid'):
      gmoe_mod.dataset_streams([([0.0] * gmoe_mod.DIMENSION, 'bad')])

    def run_matched_inference_without_params():
      with match(True) as m:
        with case(True):
          m.out = gmoe_mod.inference_machine(
              dataset=_build_hierarchical_dataset(),
              params=None,
          )
        with case(False):
          m.out = 0
      return m.out

    with self.assertRaisesRegex(
        ValueError, 'params is required for inference_machine'
    ):
      Scheduler.run(
          run_matched_inference_without_params,
          horizon=gmoe_mod.DIMENSION,
      )
    with self.assertRaisesRegex(ValueError, 'dataset must be non-empty'):
      Scheduler.run(
          lambda: gmoe_mod.inference_machine(
              dataset=[], params=_initial_chained_params(gmoe_mod)
          ),
          horizon=gmoe_mod.DIMENSION,
      )

  def test_uniform_params_dim1_pass_coords_and_reentry(self):
    gmoe_mod = self.GMOE
    with self.assertRaisesRegex(ValueError, 'dimension must be >= 1'):
      gmoe_mod.pass_coords(0)
    with self.assertRaisesRegex(TypeError, 'dimension must be an int'):
      gmoe_mod.pass_coords(True)

    # Uniform (1-periodic) params and dimension=1 must not fail clock calculus.
    uniform_expert = gmoe_mod.ModelParams(
        rnn=gmoe_mod.RnnParams(wxh=0.2, whh=0.1, bh=0.05),
        per=gmoe_mod.PerceptronParams(wxh=0.3, bh=0.0),
    )
    uniform_params = gmoe_mod.GmoeParams(
        gate=gmoe_mod.GateParams(w=(0.4, -0.2, 0.1), b=(0.1, 0.0, -0.1)),
        experts=(uniform_expert, uniform_expert, uniform_expert),
    )
    ds_1d = [([1.0], 0.5), ([2.0], 1.0)]
    norm_1d = gmoe_mod.normalize_chained_params(uniform_params, dimension=1)
    ref_1d = [_ref_chained_gmoe_loss(xs, yt, norm_1d)[1] for xs, yt in ds_1d]
    for sem in (Timing.SYNC, Timing.ASYNC):
      eval_1d = Scheduler.run(
          lambda: gmoe_mod.eval_chained_gmoe(
              ds_1d,
              uniform_params,
              dimension=1,
          ),
          horizon=3,
          timing=sem,
      )
      got_1d = [float(v) for v in present_values(eval_1d)]
      self.assertLen(got_1d, 2)
      for act, exp in zip(got_1d, ref_1d, strict=True):
        self.assertAlmostEqual(act, exp, places=9)

    g_tr1 = build_graph(
        lambda: gmoe_mod.train_chained_gmoe(
            ds_1d, uniform_params, lr=0.02, dimension=1
        )
    )
    c_tr1 = check_clocks(g_tr1)
    self.assertEqual(
        {
            n.name: (
                c_tr1.buffer_plan(n).kind,
                c_tr1.buffer_plan(n).stages,
                c_tr1.buffer_plan(n).is_cycle_breaking,
            )
            for n in g_tr1.nodes
            if n.is_auto()
        },
        {'prev_params': ('shift_reg', 1, True)},
    )
    low_tr1 = lower_buffers(g_tr1, c_tr1)
    self.assertEqual(
        [
            (n.name, n.kwargs.get('stages'))
            for n in low_tr1.nodes
            if n.op == 'shift_reg'
        ],
        [('prev_params', 1)],
    )
    tr1_sync = Scheduler.run_graph(g_tr1, horizon=6, clocks=c_tr1)
    tr1_low = Scheduler.run_graph(
        low_tr1, horizon=6, clocks=check_clocks(low_tr1)
    )
    self.assertEqual(tr1_low.loss, tr1_sync.loss)
    tr1_async = Scheduler.run(
        lambda: gmoe_mod.train_chained_gmoe(
            ds_1d, uniform_params, lr=0.02, dimension=1
        ),
        horizon=6,
        timing=Timing.ASYNC,
    )
    test_utils.assert_absent_bottom_elision(self, tr1_sync.loss, tr1_async.loss)

    dim = gmoe_mod.DIMENSION
    samples = _build_hierarchical_dataset()
    initial_params = _initial_chained_params(gmoe_mod)

    def run_hier(switch_fn, horizon, **extra):
      return Scheduler.run(
          lambda: gmoe_mod.hierarchical_model(
              dataset=samples,
              params=initial_params,
              initial_mode=gmoe_mod.Mode.TRAINING,
              switch_mode=Stream.on_base(switch_fn()),
              train_init_state=gmoe_mod.TrainingState.INIT_LOAD,
              **extra,
          ),
          horizon=horizon,
      )

    # Mid-pass switch_mode is deferred to pass_end so INIT finishes populating
    # prev_params before entering INFERENCE.
    infer_ticks = (1 + 1 + len(samples)) * dim
    mid_out = run_hier(lambda: Stream.once(2), dim + infer_ticks)
    self.assertEqual(
        mid_out.mode,
        [gmoe_mod.Mode.TRAINING] * dim
        + [gmoe_mod.Mode.INFERENCE] * infer_ticks,
    )
    mid_eval = [float(v) for v in present_values(mid_out.eval_loss)]
    for actual, (x_seq, y_target) in zip(mid_eval, samples, strict=True):
      self.assertAlmostEqual(
          actual,
          _ref_chained_gmoe_loss(x_seq, y_target, initial_params)[1],
          places=9,
      )

    # TRAINING -> INFERENCE -> TRAINING re-entry preserves trained weights.
    train_passes = 1 + 2 + gmoe_mod.DEFAULT_MAX_STEPS
    train_ticks, pause_ticks = train_passes * dim, 2 * dim
    reentry_horizon = train_ticks + pause_ticks + dim
    re_out = run_hier(
        lambda: Stream.periodic(
            [
                t in (train_ticks - 1, train_ticks + pause_ticks - 1)
                for t in range(reentry_horizon)
            ],
            [False],
        ),
        reentry_horizon,
        hyperparams=gmoe_mod.HyperParams(lr=0.02, holdout_index=0),
    )
    trained_before = _chained_slice_params(
        re_out.params, train_passes - 1, gmoe_mod
    )
    self.assertNotEqual(trained_before, initial_params)
    self.assertEqual(
        _chained_slice_params(re_out.params, train_passes + 2, gmoe_mod),
        trained_before,
    )
    self.assertEmpty(
        [n.name for n in Scheduler.graph.nodes if '__getitem__' in n.name]
    )

  def test_stage1_node_signatures_and_subgraph_dumps(self):
    gmoe_mod = self.GMOE

    # 1. Fixed GMoE demo: zero-node `gating_network` + 3 subclocked experts.
    g_demo = build_graph(gmoe_mod.mixture_of_experts_demo)
    c_demo = check_clocks(g_demo)
    self.assertEqual(
        c_demo.format_node_signatures(),
        '\n'.join((
            (
                '@psyre_node gating_network [fixed_gating_network](x: ?a) -> '
                '(g1: ?b, g2: ?c, g3: ?d)'
            ),
            (
                '@psyre_node expert1 [demo_expert1](x_sub: clock(c1)) -> '
                '(o1: clock(c1))'
            ),
            (
                '@psyre_node expert2 [demo_expert2](x_sub: clock(c2)) -> '
                '(o2: clock(c2))'
            ),
            (
                '@psyre_node expert3 [demo_expert3](x_sub: clock(c3)) -> '
                '(o3: clock(c3))'
            ),
        )),
    )
    self.assertEqual(c_demo.node_signature('gating_network').node_count, 0)
    e1_dump = c_demo.format_node_signature('expert1', include_subgraph=True)
    self.assertIn('nodes (2):', e1_dump)
    self.assertIn('-> o1 : clock(c1)  at clock(c1)', e1_dump)

    # 2. Hierarchical TRAINING automaton: nested `GRAD_DESCENT >> clock(c{k})`.
    samples = _build_hierarchical_dataset()
    g_train = build_graph(
        lambda: gmoe_mod.hierarchical_model(
            dataset=samples,
            initial_mode=gmoe_mod.Mode.TRAINING,
            train_init_state=gmoe_mod.TrainingState.INIT_RANDOM,
        )
    )
    c_train = check_clocks(g_train)
    self.assertEqual(
        [s.path for s in g_train.node_scopes],
        [
            'train/pass_gating_network',
            'train/expert1/rnn_perceptron_rtrl',
            'train/expert2/rnn_perceptron_rtrl',
            'train/expert3/rnn_perceptron_rtrl',
            'train/grad_pass_gating_network',
        ],
    )
    gate_sig = c_train.node_signature('train/pass_gating_network')
    self.assertEmpty(gate_sig.resets)
    self.assertEmpty(gate_sig.captured)
    self.assertEqual(
        [(p.name, p.clock_expr) for p in gate_sig.outputs],
        [('gates', "clock(train/pns == 'GRAD_DESCENT')")],
    )
    for k in (1, 2, 3):
      e_sig = c_train.node_signature(f'train/expert{k}/rnn_perceptron_rtrl')
      clk = f"clock(train/pns == 'GRAD_DESCENT') >> clock(c{k})"
      self.assertEqual(
          [(p.name, p.clock_expr) for p in e_sig.inputs],
          [('x', clk), ('params', clk)],
      )
      self.assertEqual(
          [(p.name, p.clock_expr) for p in e_sig.resets],
          [(f'train/rst_e{k}', clk)],
      )
      self.assertEmpty(e_sig.captured)
      self.assertEqual([p.clock_expr for p in e_sig.outputs], [clk])

    # 3. Mode-switching hierarchical model: `gmoe_core` filters `BlockHandle`
    #    `top` to `(top.run, top.x, top.y)` and chains `clock(top/run) >> clock(c{k})`.
    init_p = _initial_chained_params(gmoe_mod)
    g_sw = build_graph(
        lambda: gmoe_mod.hierarchical_model(
            dataset=samples,
            params=init_p,
            initial_mode=gmoe_mod.Mode.INFERENCE,
            switch_mode=when(Stream(True), Stream.once(19)),
            train_init_state=gmoe_mod.TrainingState.INIT_LOAD,
        )
    )
    c_sw = check_clocks(g_sw)
    core_sig = c_sw.node_signature('gmoe_core')
    self.assertEqual(
        [(p.name, p.clock_expr) for p in core_sig.inputs],
        [
            ('top.run', 'base'),
            ('top.x', 'base'),
            ('top.y', 'base'),
            ('cur_params', 'base'),
        ],
    )
    self.assertEqual(
        [(p.name, p.clock_expr) for p in core_sig.outputs],
        [('loss', 'base'), ('updated', 'base')],
    )
    self.assertEqual(
        core_sig.child_scopes,
        (
            'gmoe_core/pass_gating_network',
            'gmoe_core/expert1/rnn_perceptron_rtrl',
            'gmoe_core/expert2/rnn_perceptron_rtrl',
            'gmoe_core/expert3/rnn_perceptron_rtrl',
            'gmoe_core/grad_pass_gating_network',
        ),
    )
    e1_sw = c_sw.node_signature('gmoe_core/expert1/rnn_perceptron_rtrl')
    self.assertEqual(
        [(p.name, p.clock_expr) for p in e1_sw.inputs],
        [
            ('x', 'clock(top/run) >> clock(c1)'),
            ('params', 'clock(top/run) >> clock(c1)'),
        ],
    )
    self.assertEqual(
        [p.clock_expr for p in e1_sw.resets],
        ['clock(top/run)', 'clock(top/run) >> clock(c1)'],
    )


if __name__ == '__main__':
  absltest.main()
