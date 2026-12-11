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
"""Unit tests for the decoupled HW/SW 4x4 systolic array in Psyre."""

import logging

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.builder import build_graph
from psyre.clock import BASE_CLOCK, check_clocks
from psyre.common import (
    Semantics,
    counter,
    fby,
    ifthenelse,
    logger,
    reset,
)
from examples.src import systolic
from psyre.scheduler import Scheduler
from psyre.stream import Stream
from psyre.trace import present_values

# pylint: enable=g-importing-member,g-multiple-import

_W0 = (
    (1.0, 2.0, -1.0, 0.5),
    (0.5, -1.5, 2.0, 1.0),
    (2.0, 0.25, 1.0, -0.5),
    (-1.0, 1.0, 0.5, 2.0),
)
_W1 = (
    (0.5, -0.5, 1.5, 2.0),
    (1.0, 2.0, -1.0, 0.25),
    (-1.5, 0.75, 0.5, 1.0),
    (2.0, 1.0, -0.25, -1.0),
)
_A0 = (
    (1.0, 2.0, 3.0, 4.0),
    (0.5, 1.5, -2.0, 1.0),
    (-1.0, 0.0, 2.5, -0.5),
    (2.0, -1.0, 0.5, 1.5),
)
_A1 = (
    (1.0 + 2**-7, 2**-5, -1.25, 0.75),
    (2.5, -0.5, 1.125, 3.0),
    (0.25, 1.75, -2.25, 0.5),
    (-1.5, 0.5, 2.0, -0.25),
)
_A2 = (
    (2.0, -1.0, 0.5, 3.0),
    (1.25, 2.5, -1.5, 0.5),
    (-0.5, 1.0, 2.0, -2.0),
    (3.0, 0.25, -1.0, 1.5),
)
_B0 = (
    (2.0, -1.0, 0.5, 1.0),
    (0.5, 1.5, -2.0, 0.25),
    (-1.0, 2.0, 1.0, -0.5),
    (1.5, -0.5, 0.75, 2.0),
)
_B1 = (
    (1.0, -0.5, 2.0, 0.25),
    (2**-5, 1.25, -0.75, 1.5),
    (2**-5, -1.5, 0.5, -2.0),
    (2**-5, 0.75, 1.25, 0.5),
)
_B2 = (
    (0.5, 1.0, -1.5, 2.0),
    (1.0, -2.0, 0.5, -0.5),
    (-0.5, 0.25, 1.0, 1.5),
    (2.0, 1.5, -0.25, 0.5),
)


class SystolicTest(absltest.TestCase):

  MOD = systolic

  def setUp(self):
    super().setUp()
    logger.setLevel(logging.WARNING)

  def test_skew_and_deskew_roundtrip(self):
    mod = self.MOD

    def program():
      raw_cols = [
          Stream([10.0 + j, 20.0 + j, 30.0 + j, 40.0 + j, 0.0, 0.0, 0.0])
          for j in range(mod.ARRAY_SIZE)
      ]
      skewed = mod.skew(raw_cols, pad=Stream(-1.0), prefix='test_skew')
      valid = counter(max_val=mod.ARRAY_SIZE - 1) >= (mod.ARRAY_SIZE - 1)
      return skewed, mod.deskew(skewed, valid=valid, prefix='test_deskew')

    skewed_tr, deskewed_tr = Scheduler.run(
        program, horizon=7, semantics=Semantics.SYNC
    )
    self.assertEmpty([n for n in Scheduler.graph.nodes if n.op == 'buffer'])
    self.assertLen([n for n in Scheduler.graph.nodes if n.op == 'fby'], 6)
    self.assertEqual(skewed_tr[0], [10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0])
    self.assertEqual(skewed_tr[3], [-1.0, -1.0, -1.0, 13.0, 23.0, 33.0, 43.0])
    self.assertEqual(
        [present_values(col) for col in deskewed_tr],
        [[10.0 + j, 20.0 + j, 30.0 + j, 40.0 + j] for j in range(4)],
    )

  def test_pe_phase_register_idle_return_and_reset(self):
    mod = self.MOD

    def program():
      row_in = Stream([2.0, 4.0, 1.5, 2.0, 9.0, 3.0, 1.0, 2.0])
      col_in = Stream([3.0, 5.0, 2.0, 0.5, 9.0, 3.0, 2.0, 4.0])
      mode = Stream(mod.SystolicMode.OS)
      wave_west = Stream([t in (0, 1, 2, 3, 5) for t in range(8)])
      with reset(Stream([t == 5 for t in range(8)])):
        pe = mod.systolic_pe(
            row_in,
            col_in,
            mode=mode,
            wave_west=wave_west,
            name='unit_pe',
        )
      return pe.acc, pe.row_out, pe.col_out, pe.phase, pe.valid

    acc_tr, row_tr, col_tr, phase_tr, valid_tr = Scheduler.run(
        program, horizon=8, semantics=Semantics.SYNC
    )
    self.assertEqual(acc_tr, [6.0, 26.0, 29.0, 30.0, 81.0, 9.0, 11.0, 19.0])
    self.assertEqual(row_tr, [0.0, 2.0, 4.0, 1.5, 2.0, 0.0, 3.0, 1.0])
    self.assertEqual(col_tr, [0.0, 3.0, 5.0, 2.0, 0.5, 0.0, 3.0, 2.0])
    self.assertEqual(phase_tr, [0, 3, 2, 1, 0, 0, 3, 2])
    self.assertEqual(valid_tr, [t == 3 for t in range(8)])
    self.assertLessEqual(len(Scheduler.graph.nodes), 24)
    self.assertCountEqual(
        [n.name for n in Scheduler.graph.nodes if n.op == 'fby'],
        [
            'unit_pe/acc_reg',
            'unit_pe/row_reg',
            'unit_pe/col_reg',
            'unit_pe/phase_reg',
        ],
    )

  def test_hardware_systolic_array_standalone_with_explicit_control(self):
    mod = self.MOD
    horizon = 4 + 4 + mod.DRAIN_CYCLES + 3

    def hw_only():
      row_lanes = [
          Stream(
              [0.0] * 4
              + [_A0[r][k] for r in range(4)]
              + [0.0] * (mod.DRAIN_CYCLES + 3)
          )
          for k in range(4)
      ]
      col_lanes = [
          Stream(
              [_W0[3 - s][j] for s in range(4)]
              + [0.0] * (4 + mod.DRAIN_CYCLES + 3)
          )
          for j in range(4)
      ]
      in_valid = Stream([4 <= t < 8 for t in range(horizon)])
      skewed_rows = mod.skew(row_lanes, prefix='row_skew')
      hw = mod.systolic_array(
          skewed_rows,
          col_lanes,
          mode=Stream(mod.SystolicMode.WS),
          load_weights=Stream([t < 4 for t in range(horizon)]),
          valid_inputs=in_valid,
      )
      return (
          mod.deskew(hw.col_outputs, valid=hw.output_valid, prefix='deskew'),
          hw.output_valid,
      )

    deskewed_tr, valid_tr = Scheduler.run(hw_only, horizon=horizon)
    hw_nodes = [
        n.name
        for n in Scheduler.graph.nodes
        if n.name.startswith('systolic_array/')
    ]
    self.assertFalse(any('skew' in name for name in hw_nodes))
    self.assertEqual(valid_tr, [10 <= t < 14 for t in range(horizon)])
    cols = [present_values(col) for col in deskewed_tr]
    actual = tuple(tuple(cols[j][i] for j in range(4)) for i in range(4))
    self.assertEqual(actual, mod.reference_matmul(_A0, _W0))

  def test_clock_hierarchy_and_empty_workload(self):
    mod = self.MOD
    g = build_graph(
        lambda: mod.systolic_system(
            [mod.MatmulJob(mod.SystolicMode.OS, _A0, _B0)]
        )
    )
    clocks = check_clocks(g)
    sys_out: systolic.SystemOutputs = g.output

    for pin in (
        sys_out.ctrl.control.mode,
        sys_out.ctrl.control.load_weights,
        sys_out.ctrl.input_valid,
        sys_out.hw.output_valid,
        *sys_out.feed.row_inputs,
        *sys_out.feed.col_inputs,
        *sys_out.hw.col_outputs,
    ):
      self.assertEqual(clocks.stream_clock(pin), BASE_CLOCK)

    self.assertIn(
        'fetch_job', str(clocks.stream_clock(sys_out.source.fetched_job))
    )
    self.assertIn(
        'job_launch', str(clocks.stream_clock(sys_out.source.expected_matrix))
    )
    mat_clk = clocks.stream_clock(sys_out.drain.actual_matrix)
    self.assertIn('matrix_ready', str(mat_clk))
    self.assertEqual(clocks.stream_clock(sys_out.verified), mat_clk)
    hw_names = [
        n.name for n in g.nodes if n.name.startswith('systolic_array/')
    ]
    self.assertFalse(any('skew' in name for name in hw_names))
    self.assertEmpty([n.name for n in g.nodes if '__getitem__' in n.name])
    all_ops = {n.op for n in g.nodes}
    self.assertNotIn('_orient_job', all_ops)
    self.assertNotIn('_job_expected', all_ops)
    self.assertFalse(hasattr(systolic, 'psyre_comb'))
    self.assertFalse(hasattr(systolic, '_orient_job'))
    self.assertFalse(hasattr(systolic, '_job_expected'))
    sw_ctrl_ops = {
        n.op for n in g.nodes if n.name.startswith('software_controller/')
    }
    self.assertNotIn('static_stream', sw_ctrl_ops)
    self.assertNotIn('__getitem__', sw_ctrl_ops)
    self.assertNotIn('current', sw_ctrl_ops)
    for scope in (
        'host_job_source/',
        'software_controller/',
        'software_feed/',
        'systolic_array/',
        'software_drain/',
        'host_verify/',
    ):
      self.assertTrue(
          any(n.name.startswith(scope) for n in g.nodes),
          f'Missing @psyre_node scope {scope!r}',
      )
    # Verify strict nearest-neighbor systolic topology on the unoptimized graph
    # (no nodes outside PEs), and verify that cross-scope CSE on the optimized
    # graph only hoists pure combinational shared nodes to `systolic_array/`
    # while keeping all stateful PE nodes and inter-PE edges strictly local and
    # nearest-neighbor.
    g_raw = build_graph(
        lambda: mod.systolic_system(
            [mod.MatmulJob(mod.SystolicMode.OS, _A0, _B0)]
        ),
        optimize=False,
    )
    hw_raw_names = [
        n.name for n in g_raw.nodes if n.name.startswith('systolic_array/')
    ]
    self.assertTrue(
        all(len(name.split('/')) >= 3 for name in hw_raw_names),
        f'Unexpected top-level unoptimized systolic nodes: {hw_raw_names}',
    )
    for n in g.nodes:
      if n.name.startswith('systolic_array/') and len(n.name.split('/')) < 3:
        self.assertFalse(
            n.is_stateful,
            f'Unexpected stateful top-level systolic_array node: {n.name}',
        )
        self.assertNotEmpty(
            n.cse_scope_ids,
            f'Unexpected non-CSE top-level systolic_array node: {n.name}',
        )
    boundary_in_ids = {
        s.id
        for s in (
            *sys_out.feed.row_inputs,
            *sys_out.feed.col_inputs,
            sys_out.ctrl.input_valid,
        )
    }
    row_in_ids = {s.id for s in sys_out.feed.row_inputs}
    col_in_ids = {s.id for s in sys_out.feed.col_inputs}
    valid_in_ids = {sys_out.ctrl.input_valid.id}
    for n in g.nodes:
      if not n.name.startswith('systolic_array/pe_'):
        continue
      _, pe_tag, _ = n.name.split('/', 2)
      _, r_str, c_str = pe_tag.split('_')
      r, c = int(r_str), int(c_str)
      for s in n.inputs:
        if s.id in row_in_ids or s.id in valid_in_ids:
          self.assertEqual(c, 0, f'{pe_tag} reads West boundary stream')
        if s.id in col_in_ids:
          self.assertEqual(r, 0, f'{pe_tag} reads North boundary stream')
        prod = g.producer(s)
        if prod is not None and prod.name.startswith('systolic_array/pe_'):
          _, p_tag, _ = prod.name.split('/', 2)
          if p_tag != pe_tag:
            _, pr, pc = p_tag.split('_')
            self.assertIn(
                (int(pr), int(pc)),
                {(r - 1, c), (r, c - 1)},
                f'{pe_tag} reads non-neighbor {p_tag}',
            )
        elif s.id in boundary_in_ids:
          self.assertTrue(r == 0 or c == 0)
      for cons in g.consumers(n.output):
        if not cons.name.startswith('systolic_array/pe_') and not (
            cons.name.startswith('systolic_array/') and cons.cse_scope_ids
        ):
          self.assertEqual(
              r,
              mod.ARRAY_SIZE - 1,
              f'Non-bottom PE {pe_tag} feeds outside node {cons.name}',
          )

    self.assertEqual(mod.workload_horizon([]), 0)
    empty_res = Scheduler.run(
        lambda: (
            (s := mod.systolic_system([])).source.job_launch,
            s.hw.output_valid,
            s.drain.matrix_ready,
        ),
        horizon=6,
    )
    self.assertEqual(empty_res, ([False] * 6, [False] * 6, [False] * 6))
    m5 = [[1.0] * 5 for _ in range(5)]
    m2 = [[1.0] * 2 for _ in range(2)]
    for bad in (m5, m2):
      with self.assertRaises(ValueError):
        mod.reference_matmul(bad, bad)
      with self.assertRaises(ValueError):
        build_graph(
            lambda m=bad: mod.systolic_system(
                [mod.MatmulJob(mod.SystolicMode.WS, m, m)]
            )
        )

  def test_weight_stationary_pipelined_products_and_weight_reload(self):
    mod = self.MOD
    ws = mod.SystolicMode.WS
    # Equal list copy of `_W0` verifies value-based zero-bubble weight reuse.
    w0_list = [list(row) for row in _W0]
    jobs = [
        mod.MatmulJob(ws, _A0, _W0),
        mod.MatmulJob(ws, _A1, w0_list),
        mod.MatmulJob(ws, _A2, _W1),
    ]
    horizon = mod.workload_horizon(jobs)
    self.assertEqual(horizon, 32)
    extra_idle = 5

    def program():
      s = mod.systolic_system(jobs)
      return (
          s.drain.actual_matrix,
          s.verified,
          s.ctrl.control.load_weights,
          s.hw.output_valid,
          s.drain.matrix_ready,
      )

    actual_tr, verified_tr, load_tr, out_valid_tr, mat_ready_tr = (
        Scheduler.run(program, horizon=horizon + extra_idle)
    )
    self.assertEqual(load_tr[:5], [True, True, True, True, False])
    self.assertEqual(load_tr[18:23], [True, True, True, True, False])
    self.assertEqual(out_valid_tr[horizon:], [False] * extra_idle)
    self.assertEqual(mat_ready_tr[horizon:], [False] * extra_idle)
    self.assertEqual(present_values(verified_tr), [True, True, True])
    self.assertEqual(
        present_values(actual_tr),
        [mod.reference_matmul(j.lhs, j.rhs) for j in jobs],
    )

  def test_output_stationary_pipelined_products(self):
    mod = self.MOD
    os_mode = mod.SystolicMode.OS
    jobs = [
        mod.MatmulJob(os_mode, _A0, _B0),
        mod.MatmulJob(os_mode, _A1, _B1),
        mod.MatmulJob(os_mode, _A2, _B2),
    ]
    horizon = mod.workload_horizon(jobs)
    self.assertEqual(horizon, 18)

    actual_tr, verified_tr = Scheduler.run(
        lambda: (
            (s := mod.systolic_system(jobs)).drain.actual_matrix,
            s.verified,
        ),
        horizon=horizon + 4,
    )
    self.assertEqual(present_values(verified_tr), [True, True, True])
    self.assertEqual(
        present_values(actual_tr),
        [mod.reference_matmul(j.lhs, j.rhs) for j in jobs],
    )

  def test_mode_switching_ws_os_ws_in_single_run(self):
    mod = self.MOD
    ws = mod.SystolicMode.WS
    os_mode = mod.SystolicMode.OS
    # Returning to WS with `_W0` after OS reloads weights automatically, while
    # the consecutive WS job with `_W0` pipelines with zero bubbles.
    jobs = [
        mod.MatmulJob(ws, _A0, _W0),
        mod.MatmulJob(os_mode, _A1, _B1),
        mod.MatmulJob(ws, _A2, _W0),
        mod.MatmulJob(ws, _A0, _W0),
    ]
    actual_tr, verified_tr, mode_tr = Scheduler.run(
        lambda: (
            (s := mod.systolic_system(jobs)).drain.actual_matrix,
            s.verified,
            s.ctrl.control.mode,
        ),
        horizon=mod.workload_horizon(jobs),
    )
    self.assertEqual(mode_tr, [ws] * 14 + [os_mode] * 10 + [ws] * 18)
    self.assertEqual(present_values(verified_tr), [True] * 4)
    self.assertEqual(
        present_values(actual_tr),
        [mod.reference_matmul(j.lhs, j.rhs) for j in jobs],
    )

  def test_global_single_cycle_reset_aborts_and_restarts_cleanly(self):
    mod = self.MOD
    jobs = [mod.MatmulJob(mod.SystolicMode.WS, _A0, _W0)]
    abort_ticks = 6

    def program():
      rst = Stream.once(abort_ticks)
      restarted: Stream
      restarted = fby(False, lambda: restarted | rst)
      clean = restarted | rst
      with reset(rst):
        source = mod.host_job_source(jobs, lambda: ctrl.fetch_job)
        feed = mod.software_feed(
            source.fetched_job,
            lambda: ctrl.fetch_job,
            lambda: ctrl.control.mode,
            lambda: ctrl.control.load_weights,
            lambda: ctrl.input_valid,
        )
        ctrl = mod.software_controller(feed.fetched_mode, feed.same_rhs)
        hw = mod.systolic_array(
            tuple(
                ifthenelse(clean, feed.row_inputs[i], Stream(99.0))
                for i in range(4)
            ),
            tuple(
                ifthenelse(clean, feed.col_inputs[j], Stream(77.0))
                for j in range(4)
            ),
            mode=ctrl.control.mode,
            load_weights=ctrl.control.load_weights,
            valid_inputs=ctrl.input_valid,
        )
        drain = mod.software_drain(hw.col_outputs, hw.output_valid)
        verified = mod.host_verify(
            drain.actual_matrix,
            drain.matrix_ready,
            source.expected_matrix,
            source.job_launch,
        )
      return (
          drain.actual_matrix,
          verified,
          ctrl.control.load_weights,
          hw.output_valid,
      )

    actual_tr, verified_tr, load_tr, out_valid_tr = Scheduler.run(
        program, horizon=abort_ticks + mod.workload_horizon(jobs)
    )
    self.assertTrue(load_tr[abort_ticks])
    self.assertEqual(
        out_valid_tr[: abort_ticks + 10], [False] * (abort_ticks + 10)
    )
    self.assertEqual(present_values(verified_tr), [True])
    self.assertEqual(
        present_values(actual_tr), [mod.reference_matmul(_A0, _W0)]
    )

  def test_kahn_semantics_matches_sync_results(self):
    mod = self.MOD
    jobs = (
        mod.MatmulJob(mod.SystolicMode.WS, _A0, _W0),
        mod.MatmulJob(mod.SystolicMode.OS, _A1, _W1),
    )
    horizon = mod.workload_horizon(jobs)

    def prog():
      sys_out = mod.systolic_system(jobs)
      return sys_out.drain.actual_matrix, sys_out.verified

    sync_act, sync_ver = Scheduler.run(
        prog, horizon=horizon, semantics=Semantics.SYNC
    )
    kahn_act, kahn_ver = Scheduler.run(
        prog, horizon=horizon, semantics=Semantics.KAHN
    )
    self.assertEqual(present_values(kahn_ver), present_values(sync_ver))
    self.assertEqual(present_values(kahn_act), present_values(sync_act))
    self.assertEqual(present_values(kahn_ver), [True, True])

  def test_stage1_node_signatures_and_subgraph_dumps(self):
    mod = self.MOD
    g = build_graph(
        lambda: mod.systolic_system(
            [mod.MatmulJob(mod.SystolicMode.OS, _A0, _B0)]
        )
    )
    clks = check_clocks(g)
    pe_paths: list[str] = []
    for i in range(mod.ARRAY_SIZE):
      for j in range(mod.ARRAY_SIZE):
        pe_paths.append(f'systolic_array/pe_{i}_{j}')
    self.assertEqual(
        [s.path for s in g.node_scopes],
        [
            'host_job_source',
            'software_feed',
            'software_controller',
            'systolic_array',
            *pe_paths,
            'software_drain',
            'host_verify',
        ],
    )

    # Top-level module boundary clocks in dependent clock syntax.
    src_sig = clks.node_signature('host_job_source')
    self.assertEqual(
        [(p.name, p.clock_expr) for p in src_sig.inputs],
        [('fetch_job', 'base')],
    )
    self.assertEqual(
        [(p.name, p.clock_expr) for p in src_sig.outputs],
        [
            ('fetched_job', 'clock(software_controller/fetch_job)'),
            ('job_launch', 'base'),
            ('expected_matrix', 'clock(host_job_source/job_launch)'),
        ],
    )
    self.assertEmpty(src_sig.captured)

    ctrl_sig = clks.node_signature('software_controller')
    self.assertEmpty(ctrl_sig.captured)
    self.assertEqual(
        [(p.name, p.clock_expr) for p in ctrl_sig.outputs],
        [
            ('control.mode', 'base'),
            ('control.load_weights', 'base'),
            ('input_valid', 'base'),
            ('fetch_job', 'base'),
        ],
    )

    drain_sig = clks.node_signature('software_drain')
    self.assertEqual(
        [(p.name, p.clock_expr) for p in drain_sig.outputs],
        [
            ('matrix_ready', 'base'),
            ('actual_matrix', 'clock(software_drain/matrix_ready)'),
        ],
    )

    ver_sig = clks.node_signature('host_verify')
    self.assertEqual(
        [(p.name, p.clock_expr) for p in ver_sig.inputs],
        [
            ('actual_matrix', 'clock(software_drain/matrix_ready)'),
            ('matrix_ready', 'base'),
            ('expected_on_launch', 'clock(host_job_source/job_launch)'),
            ('job_launch', 'base'),
        ],
    )
    self.assertEqual(
        [(p.name, p.clock_expr) for p in ver_sig.outputs],
        [('verified', 'clock(software_drain/matrix_ready)')],
    )

    # Corner PE `pe_3_3` has its unused East/South registers pruned by DCE.
    pe00 = clks.scope_subgraph('systolic_array/pe_0_0')
    pe33 = clks.scope_subgraph('systolic_array/pe_3_3')
    self.assertLen([n for n in pe00.nodes if n.op == 'fby'], 4)
    self.assertLen([n for n in pe33.nodes if n.op == 'fby'], 2)
    self.assertEqual(
        [(p.name, p.clock_expr) for p in pe33.signature.outputs[:2]],
        [('row_out', '<pruned>'), ('col_out', '<pruned>')],
    )

    # Subgraph dump of `host_verify` exposes its FIFO rate transition.
    ver_dump = clks.format_node_signature('host_verify', include_subgraph=True)
    self.assertIn('@psyre_node host_verify(', ver_dump)
    self.assertIn(
        'expected_fifo = buffer(expected_on_launch : '
        'clock(host_job_source/job_launch), job_launch, matrix_ready, size=4)',
        ver_dump,
    )
    self.assertIn(
        '-> verified : clock(software_drain/matrix_ready)  at '
        'clock(software_drain/matrix_ready)',
        ver_dump,
    )


if __name__ == '__main__':
  absltest.main()
