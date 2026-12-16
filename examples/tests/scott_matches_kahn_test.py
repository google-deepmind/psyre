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
"""Tests for the Scott-domain engine on the example programs.

Each program runs under both domains, and every value the Kahn engine computes
is computed by the Scott engine and is equal
(`scott_test.assert_scott_matches_kahn`). The parameters, samples and matrices
come from `gmoe_test` and `systolic_test`.
"""

from typing import Any

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import Domain, Timing
from examples.src import gmoe, systolic
from examples.tests import gmoe_test, systolic_test
from psyre.scheduler import Scheduler
from tests import scott_test

# pylint: enable=g-importing-member,g-multiple-import

# pylint: disable=protected-access
_A0, _A1, _A2 = systolic_test._A0, systolic_test._A1, systolic_test._A2
_B1, _W0, _W1 = systolic_test._B1, systolic_test._W0, systolic_test._W1
# pylint: enable=protected-access


def _systolic_weight_stationary() -> tuple[Any, int]:
  """Weight-stationary products with a weight reload, and its horizon."""
  ws = systolic.SystolicMode.WS
  jobs = [
      systolic.MatmulJob(ws, _A0, _W0),
      systolic.MatmulJob(ws, _A1, [list(row) for row in _W0]),
      systolic.MatmulJob(ws, _A2, _W1),
  ]

  def program() -> tuple[Any, ...]:
    s = systolic.systolic_system(jobs)
    return (
        s.drain.actual_matrix,
        s.verified,
        s.ctrl.control.load_weights,
        s.hw.output_valid,
        s.drain.matrix_ready,
    )

  return program, systolic.workload_horizon(jobs)


def _systolic_mode_switch() -> tuple[Any, int]:
  """Weight-stationary, output-stationary, then weight-stationary in one run."""
  ws = systolic.SystolicMode.WS
  jobs = [
      systolic.MatmulJob(ws, _A0, _W0),
      systolic.MatmulJob(systolic.SystolicMode.OS, _A1, _B1),
      systolic.MatmulJob(ws, _A2, _W0),
      systolic.MatmulJob(ws, _A0, _W0),
  ]

  def program() -> tuple[Any, ...]:
    s = systolic.systolic_system(jobs)
    return s.drain.actual_matrix, s.verified, s.ctrl.control.mode

  return program, systolic.workload_horizon(jobs)


class ScottMatchesKahnOnExamplesTest(absltest.TestCase):
  """Every value computed under `Domain.KAHN` is computed under SCOTT."""

  def test_gmoe(self):
    samples = gmoe_test._build_hierarchical_dataset()  # pylint: disable=protected-access
    scott_test.assert_scott_matches_kahn(self, gmoe.mixture_of_experts_demo, 8)
    scott_test.assert_scott_matches_kahn(
        self,
        gmoe.train_chained_gmoe,
        (1 + 3 + 1) * gmoe.DIMENSION,
        samples,
        gmoe_test._initial_chained_params(),  # pylint: disable=protected-access
        lr=0.02,
    )
    scott_test.assert_scott_matches_kahn(
        self,
        gmoe.eval_chained_gmoe,
        (len(samples) + 1) * gmoe.DIMENSION,
        samples,
        gmoe_test._initial_chained_params(),  # pylint: disable=protected-access
    )

  def test_systolic(self):
    for build in (_systolic_weight_stationary, _systolic_mode_switch):
      with self.subTest(program=build.__name__):
        program, horizon = build()
        scott_test.assert_scott_matches_kahn(self, program, horizon)

  def test_examples_incremental_resume_matches_one_shot(self):
    systolic_prog, systolic_horizon = _systolic_weight_stationary()
    cases = (
        ('gmoe_demo', gmoe.mixture_of_experts_demo, 8, (0, 3, 6, 8)),
        (
            'systolic_ws',
            systolic_prog,
            systolic_horizon,
            (4, systolic_horizon // 2, systolic_horizon),
        ),
    )
    for name, prog, horizon, steps in cases:
      for domain in (Domain.KAHN, Domain.SCOTT):
        with self.subTest(program=name, domain=domain):
          expected = Scheduler.run(
              prog, horizon=horizon, timing=Timing.SYNC, domain=domain
          )
          with Scheduler.open(
              prog, timing=Timing.SYNC, domain=domain
          ) as sched:
            got = None
            for h in steps:
              got = sched.resume(horizon=h)
          self.assertEqual(got, expected)


if __name__ == '__main__':
  absltest.main()
