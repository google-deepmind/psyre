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
"""Unit tests for the `psyre_equations`-based 4x4 systolic array."""

from absl.testing import absltest

from psyre.builder import build_graph
from psyre.clock import check_clocks
from psyre.equations.examples.src import systolic_equations
from examples.src import systolic
from examples.tests import systolic_test


class SystolicEquationsTest(systolic_test.SystolicTest):
  """Runs the shared systolic test suite against `systolic_equations`."""

  MOD = systolic_equations

  def test_node_signatures_match_core_systolic(self):
    jobs = [
        systolic.MatmulJob(
            systolic.SystolicMode.OS,
            systolic_test._A0,  # pylint: disable=protected-access
            systolic_test._B0,  # pylint: disable=protected-access
        )
    ]
    g_core = build_graph(lambda: systolic.systolic_system(jobs))
    g_eq = build_graph(lambda: systolic_equations.systolic_system(jobs))
    self.assertEqual(
        check_clocks(g_eq).format_node_signatures(),
        check_clocks(g_core).format_node_signatures(),
    )


if __name__ == '__main__':
  absltest.main()
