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
"""End-to-end execution and lowering tests for extended periodic clocks."""

import enum
from unittest import mock

from absl.testing import absltest
# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import CausalityError, check_causality
from psyre.builder import build_graph, lower_resets
from psyre.clock import ClockError, check_clocks
from psyre.clock_expr import (
    BASE_CLOCK_EXPR,
    ClockSym,
    ClockVar,
    assume_exclusive,
    check_clock,
    check_exclusive,
    check_partition,
    clk,
    clock,
    clock_eq,
    with_clock,
)
from psyre.clock_lowering import (
    lower_buffers,
    materialize_unifiers,
    stream_unifier_controller,
)
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    Timing,
    WhenSelector,
    buffer,
    counter,
    current,
    fby,
    merge,
    post,
    reset,
    shift_reg,
    tag_key,
    when,
    whennot,
)
from psyre.match import case, match
from psyre.optimization import optimize_graph
from psyre.periodic_clock import P
from psyre.scheduler import Scheduler
from psyre.stream import SlotChannel, Stream
from psyre.trace import present_values
# pylint: enable=g-importing-member,g-multiple-import


class _Tag(enum.Enum):
  A = 0
  B = 1


class ClockExecutionTest(absltest.TestCase):
  """Tests direct execution, `lower_buffers`, and `materialize_unifiers`."""

  def _assert_full_parity(
      self, prog, *, horizon: int, expected_sync=None, sym_streams=None
  ):
    """Checks SYNC/KAHN and direct/lower_buffers bit-for-bit parity."""
    g_sync = build_graph(prog, timing=Timing.SYNC)
    clk_sync = check_clocks(g_sync)
    if sym_streams is None:
      out_sync_direct = Scheduler.run_graph(
          g_sync, horizon=horizon, clocks=clk_sync
      )
      g_sync_low = lower_buffers(g_sync, clk_sync)
    else:
      mat_sync = materialize_unifiers(
          g_sync, clk_sync, sym_streams=sym_streams
      )
      mat_clk = check_clocks(mat_sync)
      out_sync_direct = Scheduler.run_graph(
          mat_sync, horizon=horizon, clocks=mat_clk
      )
      g_sync_low = lower_buffers(mat_sync, mat_clk)
    clk_sync_low = check_clocks(g_sync_low)
    self.assertEmpty(clk_sync_low.unifiers)
    self.assertFalse(any(n.is_abstract_buffer() for n in g_sync_low.nodes))
    self.assertIs(lower_buffers(g_sync_low, clk_sync_low), g_sync_low)
    out_sync_low = Scheduler.run_graph(
        g_sync_low, horizon=horizon, clocks=clk_sync_low
    )
    self.assertEqual(out_sync_direct, out_sync_low)
    if expected_sync is not None:
      self.assertEqual(out_sync_direct, expected_sync)

    g_scott = build_graph(prog, timing=Timing.SYNC, domain=Domain.SCOTT)
    clk_scott = check_clocks(g_scott)
    if sym_streams is None:
      out_scott = Scheduler.run_graph(
          g_scott, horizon=horizon, clocks=clk_scott
      )
    else:
      mat_scott = materialize_unifiers(
          g_scott, clk_scott, sym_streams=sym_streams
      )
      out_scott = Scheduler.run_graph(
          mat_scott, horizon=horizon, clocks=check_clocks(mat_scott)
      )
    self.assertEqual(out_scott, out_sync_direct)

    g_kahn = build_graph(prog, timing=Timing.ASYNC)
    clk_kahn = check_clocks(g_kahn)
    if sym_streams is None:
      out_kahn_direct = Scheduler.run_graph(
          g_kahn, horizon=horizon, clocks=clk_kahn
      )
      g_kahn_low = lower_buffers(g_kahn, clk_kahn)
    else:
      mat_kahn = materialize_unifiers(
          g_kahn, clk_kahn, sym_streams=sym_streams
      )
      mat_clk_k = check_clocks(mat_kahn)
      out_kahn_direct = Scheduler.run_graph(
          mat_kahn, horizon=horizon, clocks=mat_clk_k
      )
      g_kahn_low = lower_buffers(mat_kahn, mat_clk_k)
    clk_kahn_low = check_clocks(g_kahn_low)
    self.assertEmpty(clk_kahn_low.unifiers)
    self.assertFalse(any(n.is_abstract_buffer() for n in g_kahn_low.nodes))
    out_kahn_low = Scheduler.run_graph(
        g_kahn_low, horizon=horizon, clocks=clk_kahn_low
    )
    self.assertEqual(out_kahn_direct, out_kahn_low)
    def _strip_absent(tree):
      if isinstance(tree, tuple):
        return tuple(_strip_absent(item) for item in tree)
      return present_values(tree)

    self.assertEqual(_strip_absent(out_sync_direct), out_kahn_direct)
    return out_sync_direct, out_kahn_direct

  # 1. 4-stage polymorphic accumulator (sporadic, dense, dynamic valid)

  def test_four_stage_accumulator_sporadic_periodic(self):
    """Adapts sporadic `(tftffttf)*` into uniform `(ft)*` via Mealy FIFO."""
    def prog():
      data = Stream([1, 2, 3, 4, 5, 6, 7, 8], period=[9])
      x = when(P('(tftffttf)*'), data)
      # Rate 4/8 = 1/2 adapted to `(ft)*`: peak occupancy 1, Mealy bypass at
      # tick 5 where cumulative arrivals == departures == 3.
      y = buffer(x, to=P('(ft)*'))
      with reset(False):
        acc = fby(0, lambda: acc + y)
      return acc + y

    g = build_graph(prog, timing=Timing.SYNC)
    clocks = check_clocks(g)
    buf_node = next(n for n in g.nodes if n.is_abstract_buffer())
    plan = clocks.buffer_plan(buf_node)
    self.assertEqual(plan.kind, 'fifo')
    self.assertEqual(plan.size, 1)
    self.assertEqual(plan.ordering, 'mealy')

    # Present tokens entering `x` at ticks 0, 2, 5, 6 are [1, 3, 6, 7];
    # prefix sums on `(ft)*` ticks 1, 3, 5, 7 are [1, 4, 10, 17].
    self._assert_full_parity(
        prog,
        horizon=8,
        expected_sync=[Absent, 1, Absent, 4, Absent, 10, Absent, 17],
    )

  def test_four_stage_accumulator_dense_and_dynamic_valid(self):
    """Adapts `clock(valid) >> (t2 f2)*` to `clock(valid) >> (tf)*`."""
    for valid_pat in (
        (True, True, True, True, True, True, True, True),
        (True, False, True, True, False, True, True, True),
    ):
      with self.subTest(valid=valid_pat):
        def prog(pat=valid_pat):
          v = Stream(list(pat), period=[True], name='valid')
          src = Stream([10, 20, 30, 40, 50, 60, 70, 80], period=[90])
          on_v = when(v, src)
          with reset(False):
            burst = when(P('(t2f2)*'), on_v)
            paced = buffer(burst, to=clk(on_v) >> P('(tf)*'))
            acc = fby(0, lambda: acc + paced)
          return acc + paced

        g = build_graph(prog, timing=Timing.SYNC)
        clocks = check_clocks(g)
        buf_node = next(n for n in g.nodes if n.is_abstract_buffer())
        plan = clocks.buffer_plan(buf_node)
        self.assertEqual(plan.kind, 'fifo')
        self.assertEqual(plan.size, 1)
        self.assertEqual(plan.ordering, 'mealy')
        self._assert_full_parity(prog, horizon=8)

  def test_multi_slot_fifo_moore_and_mealy(self):
    """Adapts bursty periodic streams into multi-slot FIFOs (size >= 2)."""
    for in_w, out_w, ordering, expected_size, expected_sync in (
        (
            '(t3f3)*',
            '(ft)*',
            'mealy',
            2,
            [Absent, 1, Absent, 2, Absent, 3, Absent, 7, Absent, 8],
        ),
        (
            '(t3f3)*',
            '(ft)*',
            'moore',
            2,
            [Absent, 1, Absent, 2, Absent, 3, Absent, 7, Absent, 8],
        ),
        (
            '(t3f3)*',
            '(f3t3)*',
            'moore',
            3,
            [Absent, Absent, Absent, 1, 2, 3, Absent, Absent, Absent, 7],
        ),
    ):
      with self.subTest(in_w=in_w, out_w=out_w, ordering=ordering):
        def prog(iw=in_w, ow=out_w, ord_mode=ordering):
          data = Stream([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], period=[11])
          x = when(P(iw), data)
          return buffer(x, to=P(ow), ordering=ord_mode)

        g = build_graph(prog, timing=Timing.SYNC)
        clocks = check_clocks(g)
        buf_node = next(n for n in g.nodes if n.is_abstract_buffer())
        plan = clocks.buffer_plan(buf_node)
        self.assertEqual(plan.kind, 'fifo')
        self.assertEqual(plan.size, expected_size)
        self.assertEqual(plan.ordering, ordering)
        self._assert_full_parity(prog, horizon=10, expected_sync=expected_sync)

  # 2. 3-pump RIGHT_DRAIN accelerator + LEFT_DRAIN + non-(tf)* words

  def test_three_pump_right_drain_exact_trace(self):
    """Exact cycle-by-cycle 3-pump trace on [load=10, in=3, load=20, in=5]."""
    def three_pump():
      m = ClockVar('m')
      s = ClockVar('s')
      is_in = Stream(
          [False, True, False, True], period=[False], name='is_in', clock=m
      )
      is_load = ~is_in
      param_src = Stream([10, 0, 20, 0], period=[0], name='param_src', clock=m)
      in_src = Stream([0, 3, 0, 5], period=[0], name='in_src', clock=m)
      param = when(is_load, param_src)
      in_s = when(is_in, in_src)

      with reset(False):
        right1 = when(P('(ft)*'), param)

      # RIGHT_DRAIN unifies `?m >> clock(is_in) == ?s >> (tf)*`.
      clock_eq(clk(in_s), s >> P('(tf)*'))
      with reset(False):
        rep = with_clock(current(P('(tf)*'), in_s, 0), s)
      stutter = shift_reg(rep, stages=1)

      # 1-stage shift register aligns right1 with stutter's +1 delay.
      d_right1 = buffer(right1, delay=1)
      weight = current(Stream(True), d_right1, 0)
      return (stutter, d_right1, weight)

    g_sync = build_graph(three_pump, timing=Timing.SYNC)
    clk_sync = check_clocks(g_sync)
    self.assertLen(clk_sync.unifiers, 1)
    self.assertEqual(clk_sync.unifiers[0].kind, 'RIGHT_DRAIN')
    buf_node = next(n for n in g_sync.nodes if n.is_abstract_buffer())
    self.assertEqual(clk_sync.buffer_plan(buf_node).kind, 'shift_reg')
    self.assertEqual(clk_sync.buffer_plan(buf_node).stages, 1)

    stutter_s, d_right1_s, weight_s = Scheduler.run_graph(
        g_sync, horizon=7, clocks=clk_sync
    )
    self.assertEqual(stutter_s, [Absent, Absent, 3, 3, Absent, 5, 5])
    self.assertEqual(
        d_right1_s, [Absent, Absent, Absent, Absent, 20, Absent, Absent]
    )
    self.assertEqual(weight_s, [0, 0, 0, 0, 20, 20, 20])
    out1_s = [
        Absent if st is Absent else w + st for st, w in zip(stutter_s, weight_s)
    ]
    self.assertEqual(out1_s, [Absent, Absent, 3, 3, Absent, 25, 25])

    mat_sync = materialize_unifiers(g_sync, clk_sync)
    mat_clk = check_clocks(mat_sync)
    self.assertEmpty(mat_clk.unifiers)
    self.assertIs(materialize_unifiers(mat_sync, mat_clk), mat_sync)

    low_sync = lower_buffers(g_sync, clk_sync)
    self.assertEqual(
        Scheduler.run_graph(low_sync, horizon=7),
        (stutter_s, d_right1_s, weight_s),
    )

    g_kahn = build_graph(three_pump, timing=Timing.ASYNC)
    clk_kahn = check_clocks(g_kahn)
    stutter_k, d_right1_k, weight_k = Scheduler.run_graph(
        g_kahn, horizon=7, clocks=clk_kahn
    )
    self.assertEqual(stutter_k, [3, 3, 5, 5])
    self.assertEqual(d_right1_k, [20])
    self.assertEqual(weight_k, [0, 0, 0, 0, 20, 20, 20])
    low_kahn = lower_buffers(g_kahn, clk_kahn)
    self.assertEqual(
        Scheduler.run_graph(low_kahn, horizon=7, clocks=check_clocks(low_kahn)),
        (stutter_k, d_right1_k, weight_k),
    )

  def test_left_drain_and_general_periodic_words(self):
    """Verifies `LEFT_DRAIN`, `(t2 f)*`, and leading-false `f(tf)*`."""
    for word_str, is_left, expected_sync in (
        ('(t2f)*', False, [10, Absent, 30, 30, 40, Absent]),
        ('(t2f)*', True, [10, Absent, 30, 30, 40, Absent]),
        ('f(tf)*', False, [0, 10, 10, Absent, 30, 30]),
    ):
      with self.subTest(word=word_str, is_left=is_left):
        def prog(w_str=word_str, left=is_left):
          m = ClockVar('m')
          s = ClockVar('s')
          u_flag = Stream(
              [True, False, True, True, False],
              period=[False],
              name='u',
              clock=m,
          )
          data = Stream(
              [10, 20, 30, 40, 50], period=[60], name='data', clock=m
          )
          u_data = when(u_flag, data)
          if left:
            clock_eq(s >> P(w_str), clk(u_data))
          else:
            clock_eq(clk(u_data), s >> P(w_str))
          with reset(False):
            return with_clock(current(P(w_str), u_data, 0), s)

        g = build_graph(prog, timing=Timing.SYNC)
        clocks = check_clocks(g)
        self.assertLen(clocks.unifiers, 1)
        self.assertEqual(
            clocks.unifiers[0].kind, 'LEFT_DRAIN' if is_left else 'RIGHT_DRAIN'
        )
        self._assert_full_parity(prog, horizon=6, expected_sync=expected_sync)

  def test_stream_unifier_controller_helper(self):
    """Tests `stream_unifier_controller()` directly, with reset and errors."""
    def prog_right():
      u = Stream([False, True, False, True], period=[False])
      return stream_unifier_controller(u, P('(tf)*'), name='ctrl')

    usup_s, vsup_s = Scheduler.run(
        prog_right, horizon=6, timing=Timing.SYNC
    )
    self.assertEqual(usup_s, [True, True, False, True, True, False])
    self.assertEqual(vsup_s, [False, True, True, False, True, True])
    self.assertEqual(
        Scheduler.run(prog_right, horizon=6, timing=Timing.ASYNC),
        (usup_s, vsup_s),
    )

    def prog_left_callable():
      u = Stream([False, True, False, True], period=[False])
      return stream_unifier_controller(
          lambda: u, '(tf)*', kind='LEFT_DRAIN', name='ctrl_l'
      )

    self.assertEqual(
        Scheduler.run(prog_left_callable, horizon=6, timing=Timing.SYNC),
        (vsup_s, usup_s),
    )

    # Reset rewinds controller state and `v_tail` in lockstep.
    def prog_reset():
      r = Stream(
          [False, False, True, False, False, False], period=[False], name='r'
      )
      u = Stream([False, True, False, True, False, True], period=[False])
      with reset(r):
        return stream_unifier_controller(u, P('(tf)*'), name='ctrl_r')

    # Tick 0: usup=T, u=F -> vsup=F
    # Tick 1: usup=T, u=T -> vsup=T (advances v_tail -> next F)
    # Tick 2: reset! flushes controller to v0=T -> usup=T, u=F -> vsup=F
    # Tick 3: usup=T, u=T -> vsup=T
    # Tick 4: usup=F -> vsup=T (drain; `u` pauses at index 4)
    # Tick 5: usup=T, u[4]=F -> vsup=F
    expected_r = (
        [True, True, True, True, False, True],
        [False, True, False, True, True, False],
    )
    self.assertEqual(
        Scheduler.run(prog_reset, horizon=6, timing=Timing.SYNC),
        expected_r,
    )
    self.assertEqual(
        Scheduler.run(prog_reset, horizon=6, timing=Timing.ASYNC),
        expected_r,
    )

    # Error validation.
    def bad_kind():
      return stream_unifier_controller(Stream(True), P('(tf)*'), kind='OTHER')

    def bad_word():
      return stream_unifier_controller(Stream(True), P('f*'))

    with self.assertRaisesRegex(ValueError, 'RIGHT_DRAIN'):
      build_graph(bad_kind, timing=Timing.SYNC)
    with self.assertRaisesRegex(ValueError, 'infinitely active'):
      build_graph(bad_word, timing=Timing.SYNC)

  def test_materialize_unifiers_sym_streams_and_missing_sym(self):
    """Verifies `sym_streams` binding by `ClockSym` and name, and error."""
    sym_holder: list[ClockSym] = []
    u_holder: list[Stream] = []

    def prog():
      m = ClockVar('m')
      s = ClockVar('s')
      sym = ClockSym('ext_req')
      sym_holder[:] = [sym]
      u_s = Stream(
          [False, True, False, True], period=[False], name='u', clock=m
      )
      u_holder[:] = [u_s]
      x = with_clock(Stream([10, 20, 30], period=[40], name='x'), m >> sym)
      clock_eq(clk(x), s >> P('(tf)*'))
      with reset(False):
        return with_clock(current(P('(tf)*'), x, 0), s)

    g = build_graph(prog, timing=Timing.SYNC)
    clocks = check_clocks(g)
    self.assertLen(clocks.unifiers, 1)
    with self.assertRaisesRegex(ValueError, 'ext_req'):
      materialize_unifiers(g, clocks)

    # Bind by ClockSym object.
    mat_by_sym = materialize_unifiers(
        g, clocks, sym_streams={sym_holder[0]: u_holder[0]}
    )
    self.assertEqual(
        Scheduler.run_graph(mat_by_sym, horizon=6),
        [Absent, 10, 10, Absent, 20, 20],
    )
    # Bind by string name.
    mat_by_name = materialize_unifiers(
        g, clocks, sym_streams={'ext_req': u_holder[0]}
    )
    self.assertEqual(
        Scheduler.run_graph(mat_by_name, horizon=6),
        [Absent, 10, 10, Absent, 20, 20],
    )
    # `lower_buffers` forwards `sym_streams` cleanly too.
    low_by_name = lower_buffers(
        g, clocks, sym_streams={'ext_req': u_holder[0]}
    )
    self.assertEqual(
        Scheduler.run_graph(low_by_name, horizon=6),
        [Absent, 10, 10, Absent, 20, 20],
    )
    # Invalid `clocks=` / `sym_streams=` arguments raise TypeError / ValueError.
    with self.assertRaises(TypeError):
      lower_buffers(g, 'not_clocks')  # type: ignore[arg-type]
    with self.assertRaises(TypeError):
      materialize_unifiers(g, clocks, sym_streams={123: u_holder[0]})  # type: ignore[dict-item]
    with self.assertRaises(TypeError):
      materialize_unifiers(g, clocks, sym_streams={'ext_req': 42})  # type: ignore[dict-item]

  # 3. clock(fast) (1-stage) / clock(~fast) (3-stage) dynamic diamond + eviction

  def test_fast_slow_dynamic_diamond_and_eviction(self):
    """Balances `clock(fast)` (1-stage) vs `clock(~fast)` (3-stage)."""
    def prog():
      fast = Stream(
          [True, False, True, True, False, False], period=[True], name='fast'
      )
      x = Stream([1, 2, 3, 4, 5, 6], period=[7], name='x')
      fast_in = when(fast, x)
      slow_in = whennot(fast, x)
      fast_y = shift_reg(fast_in * 10, stages=1)
      slow_y = shift_reg(slow_in * 100, stages=3)
      fast_aligned = buffer(fast_y, delay=2)
      fast_d3 = shift_reg(fast, stages=3)
      return merge(fast_d3, fast_aligned, slow_y)

    g = build_graph(prog, timing=Timing.SYNC)
    clocks = check_clocks(g)
    buf_node = next(n for n in g.nodes if n.is_abstract_buffer())
    plan = clocks.buffer_plan(buf_node)
    self.assertEqual(plan.kind, 'shift_reg')
    self.assertEqual(plan.stages, 2)

    self._assert_full_parity(
        prog,
        horizon=8,
        expected_sync=[Absent, Absent, Absent, 10, 200, 30, 40, 500],
    )

    # Base-left-shift `shift_reg` under SYNC does not attach an extra reader
    # port to a dynamic `fast` stream, so `fast` evicts cleanly.
    observed_eviction: list[int] = []

    def dyn_fast_prog():
      fast = fby(True, lambda: ~fast)
      fast.name = 'dyn_fast'
      x = Stream([1, 2, 3, 4], period=[5], name='x')
      fast_y = shift_reg(when(fast, x) * 10, stages=1)
      slow_y = shift_reg(whennot(fast, x) * 100, stages=3)
      fast_aligned = buffer(fast_y, delay=2)
      return merge(shift_reg(fast, stages=3), fast_aligned, slow_y)

    g_dyn = build_graph(dyn_fast_prog, timing=Timing.SYNC)
    dyn_fast = g_dyn.resolve_named_streams(('dyn_fast',))['dyn_fast']
    orig_configure = SlotChannel.configure_eviction

    def spy_configure(ch, readers):
      if ch.stream is dyn_fast:
        observed_eviction.append(len(readers))
      orig_configure(ch, readers)

    with mock.patch.object(SlotChannel, 'configure_eviction', spy_configure):
      Scheduler.run_graph(g_dyn, horizon=12)
    # Only the 4 real graph consumers (`fby`, `when`, `whennot`, `shift_reg`),
    # with zero extra lowered clock reader from `fast_aligned`.
    self.assertEqual(observed_eviction, [4])
    # Caller's Stage-1 graph stays intact with its abstract buffer node.
    self.assertTrue(any(n.is_abstract_buffer() for n in g_dyn.nodes))

  # 4. Cyclic Moore buffers (with `fby` and pure Moore cycle without `fby`)

  def test_cyclic_moore_buffers_with_and_without_fby(self):
    """Tests both `fby`-seeded and pure Moore buffer cycles."""
    def with_fby():
      with reset(False):
        fb = fby(1, lambda: out_base)
        val = when(P('(tf)*'), fb)
        b_ft = buffer(val, to=P('(ft)*'), ordering='moore')
        out_base = current(P('(ft)*'), b_ft + 10, 1)
      return b_ft

    self._assert_full_parity(
        with_fby,
        horizon=6,
        expected_sync=[Absent, 1, Absent, 11, Absent, 21],
    )

    def pure_moore_cycle():
      sel_init = with_clock(Stream(P('tf*')), P('(tf)*'))
      x = merge(sel_init, Stream(1), lambda: back)
      b1 = buffer(x, to=P('(ft)*'), ordering='moore')
      back = buffer(b1 + 10, to=P('f2(tf)*'), ordering='moore')
      return b1

    g = build_graph(pure_moore_cycle, timing=Timing.SYNC)
    clocks = check_clocks(g)
    check_causality(g, clocks=clocks)
    self._assert_full_parity(
        pure_moore_cycle,
        horizon=6,
        expected_sync=[Absent, 1, Absent, 11, Absent, 21],
    )
    self.assertEqual(
        Scheduler.run(pure_moore_cycle, horizon=6, timing=Timing.SYNC),
        [Absent, 1, Absent, 11, Absent, 21],
    )
    self.assertEqual(
        Scheduler.run(pure_moore_cycle, horizon=6, timing=Timing.ASYNC),
        [1, 11, 21],
    )

  def test_cyclic_moore_buffer_instantaneous_base_selector_rejected(self):
    """Causality rejects a Moore buffer with cyclic `base_clock`."""
    def prog():
      # `b` is a Moore FIFO on `base_clock = clock(sel)`, where `sel` depends
      # instantaneously on `b` itself via `current`!
      sel = current(P('(ft)*'), lambda: b > 0, True)
      on_sel = when(sel, Stream([1, 2, 3, 4], period=[5]))
      with reset(False):
        x = when(P('(tf)*'), on_sel)
        b = buffer(x, to=clk(on_sel) >> P('(ft)*'), ordering='moore')
      return b

    g = build_graph(prog, timing=Timing.SYNC)
    clocks = check_clocks(g)
    with self.assertRaises(CausalityError):
      check_causality(g, clocks=clocks)

  # 5. Reset-scoped flushable auto-buffers & arm-local shift_reg

  def test_reset_scoped_flushable_auto_buffer(self):
    """`with reset(r):` flushes FIFO state and rewinds `w1`/`w2` in lockstep."""
    def prog():
      r = Stream(
          [False, False, False, True, False, False, False],
          period=[False],
          name='rst',
      )
      data = Stream([10, 20, 30, 40, 50, 60, 70], period=[80])
      with reset(r):
        x = when(P('(tf)*'), data)
        return buffer(x, to=P('(ft)*'))

    self._assert_full_parity(
        prog,
        horizon=7,
        expected_sync=[Absent, 10, Absent, Absent, 40, Absent, 60],
    )

  def test_reset_scoped_arm_local_shift_reg_buffer(self):
    """Arm-local `shift_reg` buffer under `with reset(r):`."""
    def prog():
      c = Stream([True, False, True, True, False, True, True, False], name='c')
      r = Stream(
          [False, False, False, True, False, False, False, False],
          period=[False],
          name='r',
      )
      on_c = when(c, Stream([10, 20, 30, 40, 50, 60, 70, 80]))
      with reset(r):
        return buffer(on_c, to=clk(on_c) >> P('ft*'))

    g = build_graph(prog, timing=Timing.SYNC)
    clocks = check_clocks(g)
    buf_node = next(n for n in g.nodes if n.is_abstract_buffer())
    plan = clocks.buffer_plan(buf_node)
    self.assertEqual(plan.kind, 'shift_reg')
    self.assertEqual(plan.out_left_shift, 0)
    self.assertEqual(plan.stages, 1)
    # `c` active at ticks 0(10), 2(30), 3(40, reset!), 5(60), 6(70).
    # Tick 0: out=Absent, push 10; Tick 2: out=10, push 30;
    # Tick 3 (reset!): flush 30, out=Absent, push 40;
    # Tick 5: out=40, push 60; Tick 6: out=60, push 70.
    self._assert_full_parity(
        prog,
        horizon=8,
        expected_sync=[Absent, Absent, 10, Absent, Absent, 40, 60, Absent],
    )

  def test_reset_scoped_shifted_dependent_fifo(self):
    """Reset-scoped shifted dependent FIFO flushes `shift_reg` preds."""
    def prog():
      c = Stream([True, False, True, True, False, True, True, False], name='c')
      r = Stream(
          [False, False, False, True, False, False, False, False],
          period=[False],
          name='r',
      )
      on_c = when(c, Stream([1, 2, 3, 4, 5, 6, 7, 8]))
      with reset(r):
        in_s = when(P('(tf)*'), on_c)
        return buffer(in_s, to=P('ft*') >> clk(on_c) >> P('(ft)*'))

    # Tick 0: c=T, raw_w=T, raw_r=F -> in_s=1; do_write=T (enq 1), do_read=F
    # Tick 1: c=F -> do_write=F, do_read=F
    # Tick 2: c=T, raw_w=F, raw_r=T -> out_q=[T]
    # Tick 3: r=T! Flushes FIFO and out_q, rewinds w1/w2!
    #   c=T, raw_w=T, raw_r=F -> do_write=T (enq 4), do_read=F (flushed!)
    # Tick 4: c=F
    # Tick 5: c=T, raw_w=F, raw_r=T -> out_q=[T]
    # Tick 6: c=T, raw_w=T, raw_r=F -> do_read=T (deq 4!), do_write=T (enq 7)
    self._assert_full_parity(
        prog,
        horizon=8,
        expected_sync=[
            Absent,
            Absent,
            Absent,
            Absent,
            Absent,
            Absent,
            4,
            Absent,
        ],
    )

  def test_static_reset_in_periodic_step_base_clock(self):
    """Handles static reset streams in `PeriodicStep` base clocks."""
    def prog():
      data = Stream([1, 2, 3, 4, 5, 6, 7, 8], period=[9])
      with reset(Stream([False, False, False, True], period=[False])):
        on_p = when(P('(t2f)*'), data)
        in_s = when(P('(tf)*'), on_p)
        return buffer(in_s, to=clk(on_p) >> P('(ft)*'))

    self._assert_full_parity(prog, horizon=8)

  # 6. Subclocked `shift_reg` & shifted dependent FIFOs

  def test_subclocked_shift_reg_kahn_sync_parity(self):
    """Base-clock `shift_reg` on subclocked inputs matches SYNC under KAHN."""
    cases = [
        (
            'bool_when',
            lambda: shift_reg(
                when(
                    Stream([True, False, True, False, True, False]),
                    Stream([1, 2, 3, 4, 5, 6]),
                ),
                stages=2,
            ),
            [Absent, Absent, 1, Absent, 3, Absent],
        ),
        (
            'bool_whennot',
            lambda: shift_reg(
                whennot(
                    Stream([True, False, True, False, True, False]),
                    Stream([1, 2, 3, 4, 5, 6]),
                ),
                stages=1,
            ),
            [Absent, Absent, 2, Absent, 4, Absent],
        ),
        (
            'tagged_enum',
            lambda: shift_reg(
                when(
                    Stream([_Tag.A, _Tag.B, _Tag.A, _Tag.B, _Tag.A, _Tag.B]),
                    Stream([10, 20, 30, 40, 50, 60]),
                    selector=WhenSelector(
                        is_boolean=False,
                        values=frozenset({tag_key(_Tag.A)}),
                    ),
                ),
                stages=3,
            ),
            [Absent, Absent, Absent, 10, Absent, 30],
        ),
        (
            'chained_shift_reg',
            lambda: shift_reg(
                shift_reg(Stream([1, 2, 3, 4, 5, 6]), stages=1), stages=2
            ),
            [Absent, Absent, Absent, 1, 2, 3],
        ),
        (
            'nested_subclock',
            lambda: (
                lambda c1, x: shift_reg(
                    when(
                        when(
                            c1,
                            Stream([True, False, True, True, False, True]),
                        ),
                        when(c1, x),
                    ),
                    stages=1,
                )
            )(
                Stream([True, False, True, True, False, True], name='c1'),
                Stream([1, 2, 3, 4, 5, 6], name='x'),
            ),
            [Absent, 1, Absent, 3, 4, Absent],
        ),
    ]
    for label, prog, expected_sync in cases:
      with self.subTest(case=label):
        out_sync = Scheduler.run(prog, horizon=6, timing=Timing.SYNC)
        self.assertEqual(out_sync, expected_sync)
        g_kahn = build_graph(prog, timing=Timing.ASYNC)
        clk_kahn = check_clocks(g_kahn)
        low_kahn = lower_resets(g_kahn, clk_kahn)
        clk_low = check_clocks(low_kahn)
        self.assertIs(lower_resets(low_kahn, clk_low), low_kahn)
        out_kahn = Scheduler.run_graph(g_kahn, horizon=6, clocks=clk_kahn)
        self.assertEqual(out_kahn, present_values(expected_sync))

  def test_subclocked_shift_reg_with_reset_and_monomorphic_selector(self):
    """Reset-scoped chained `shift_reg` & monomorphic static selector."""
    def prog_reset():
      r = Stream(
          [False, True, False, False, False, False], period=[False], name='r'
      )
      c = Stream([True, False, True, False, True, False], name='c')
      x = when(c, Stream([10, 20, 30, 40, 50, 60]))
      with reset(r):
        return shift_reg(x, stages=1)

    expected_sync = [Absent, Absent, Absent, 30, Absent, 50]
    self.assertEqual(
        Scheduler.run(prog_reset, horizon=6, timing=Timing.SYNC),
        expected_sync,
    )
    self.assertEqual(
        Scheduler.run(prog_reset, horizon=6, timing=Timing.ASYNC), [30, 50]
    )

    def prog_chained_reset():
      r = Stream(
          [False, False, True, False, False, False], period=[False], name='r'
      )
      c = Stream([True, False, True, True, False, True], name='c')
      x = when(c, Stream([10, 20, 30, 40, 50, 60]))
      with reset(r):
        s1 = shift_reg(x, stages=1)
        return shift_reg(s1, stages=1)

    self.assertEqual(
        present_values(
            Scheduler.run(
                prog_chained_reset, horizon=6, timing=Timing.SYNC
            )
        ),
        Scheduler.run(prog_chained_reset, horizon=6, timing=Timing.ASYNC),
    )

    def prog_mono_sel():
      en = Stream([True, False, True, True, False, True], name='en')
      sel = with_clock(
          Stream([True, False, True, True], period=[False], name='sel'),
          clock(en),
      )
      on_en = when(en, Stream([10, 20, 30, 40, 50, 60]))
      return shift_reg(when(sel, on_en), stages=1)

    out_s = Scheduler.run(prog_mono_sel, horizon=6, timing=Timing.SYNC)
    out_k = Scheduler.run(prog_mono_sel, horizon=6, timing=Timing.ASYNC)
    self.assertEqual(present_values(out_s), out_k)

  def test_shifted_dependent_fifo_parity_and_in_left_shift(self):
    """Shifted dependent FIFOs across k1=0/k1>0, VarRef, and nested clocks."""
    def prog_k2_only():
      c = Stream([True, False, True, True, False, True, True, False], name='c')
      on_c = when(c, Stream([1, 2, 3, 4, 5, 6, 7, 8]))
      with reset(False):
        in_s = when(P('(tf)*'), on_c)
      return buffer(in_s, to=P('ft*') >> clk(on_c) >> P('(ft)*'))

    g = build_graph(prog_k2_only, timing=Timing.SYNC)
    clocks = check_clocks(g)
    buf_node = next(n for n in g.nodes if n.is_abstract_buffer())
    plan = clocks.buffer_plan(buf_node)
    self.assertEqual(plan.kind, 'fifo')
    self.assertEqual(plan.out_left_shift, 1)
    self._assert_full_parity(
        prog_k2_only,
        horizon=8,
        expected_sync=[Absent, Absent, Absent, 1, Absent, Absent, 4, Absent],
    )

    # Dependent FIFO with `in_left_shift > 0` (`k1=1, k2=1`).
    def prog_k1_and_k2():
      c = Stream([True, False, True, True, False, True, True, False], name='c')
      on_c = when(c, Stream([1, 2, 3, 4, 5, 6, 7, 8]))
      with reset(False):
        in_s = shift_reg(when(P('(tf)*'), on_c), stages=1)
      return buffer(in_s, to=P('ft*') >> clk(on_c) >> P('(ft)*'))

    g1 = build_graph(prog_k1_and_k2, timing=Timing.SYNC)
    clk1 = check_clocks(g1)
    buf1 = next(n for n in g1.nodes if n.is_abstract_buffer())
    plan1 = clk1.buffer_plan(buf1)
    self.assertEqual(plan1.kind, 'fifo')
    self.assertEqual(plan1.in_left_shift, 1)
    self.assertEqual(plan1.out_left_shift, 1)
    self._assert_full_parity(
        prog_k1_and_k2,
        horizon=8,
        expected_sync=[Absent, Absent, Absent, 1, Absent, Absent, 4, Absent],
    )

    # Deferred `VarRef` under leading `ft*`.
    def prog_varref_shifted():
      v = ClockVar('v')
      c = Stream([True, False, True, True, False, True, True, False], name='c')
      on_c = when(c, Stream([1, 2, 3, 4, 5, 6, 7, 8]))
      clock_eq(v, clk(on_c))
      with reset(False):
        in_s = shift_reg(when(P('(tf)*'), on_c), stages=1)
      return buffer(in_s, to=P('ft*') >> v >> P('(ft)*'))

    self._assert_full_parity(
        prog_varref_shifted,
        horizon=8,
        expected_sync=[Absent, Absent, Absent, 1, Absent, Absent, 4, Absent],
    )

    # Nested `ClockStep` (`c1 >> c2`) shifted dependent FIFO.
    def prog_nested_shifted():
      c1 = Stream([True, False, True, True, True, True, False, True], name='c1')
      c2 = Stream([True, True, False, True, True, True, True, True], name='c2')
      on_c1 = when(c1, Stream([1, 2, 3, 4, 5, 6, 7, 8]))
      on_c2 = when(when(c1, c2), on_c1)
      with reset(False):
        in_s = when(P('(tf)*'), on_c2)
      return buffer(in_s, to=P('ft*') >> clk(on_c2) >> P('(ft)*'))

    self._assert_full_parity(prog_nested_shifted, horizon=8)

  def test_polymorphic_static_step_with_delay_offset(self):
    """Polymorphic static `ClockStep` with `delay_offset > 0`."""
    def prog_sr():
      c = Stream([True, False, True, False], name='c')
      x = shift_reg(when(c, Stream([10, 20, 30, 40, 50, 60])), stages=1)
      return buffer(x, delay=1)

    self._assert_full_parity(
        prog_sr,
        horizon=6,
        expected_sync=[Absent, Absent, 10, Absent, 30, Absent],
    )

    def prog_fifo_on_shifted_poly():
      c = Stream([True, False, True, True], name='c')
      on_c = when(c, Stream([10, 20, 30, 40, 50, 60, 70, 80]))
      with reset(False):
        in_s = shift_reg(when(P('(tf)*'), on_c), stages=1)
      return buffer(in_s, to=P('ft*') >> clk(on_c) >> P('(ft)*'))

    self._assert_full_parity(prog_fifo_on_shifted_poly, horizon=8)

  def test_shifted_dependent_fifo_fby_selector_and_named_static_words(self):
    """`fby`-driven selector & named static boolean clocks."""
    # Selector driven by an `fby` feedback loop.
    def prog_fby_sel():
      with reset(False):
        toggle = fby(True, lambda: ~toggle)
      on_t = when(toggle, Stream([1, 2, 3, 4, 5, 6, 7, 8]))
      with reset(False):
        in_s = when(P('(tf)*'), on_t)
      return buffer(in_s, to=P('ft*') >> clk(on_t) >> P('(ft)*'))

    self._assert_full_parity(prog_fby_sel, horizon=8)

    # Named static boolean clocks + tight `max_size=1` FIFO fallback.
    def prog_named_static_tight():
      named_c = Stream([True, False, True, True], name='named_c')
      on_c = when(named_c, Stream([1, 2, 3, 4, 5, 6, 7, 8]))
      with reset(False):
        x = when(P('(tf2)*'), on_c)
      return buffer(x, delay=2, max_size=1)

    g = build_graph(prog_named_static_tight, timing=Timing.SYNC)
    clocks = check_clocks(g)
    buf_node = next(n for n in g.nodes if n.is_abstract_buffer())
    plan = clocks.buffer_plan(buf_node)
    self.assertEqual(plan.kind, 'fifo')
    self.assertEqual(plan.size, 1)
    self._assert_full_parity(prog_named_static_tight, horizon=8)

  # 7. Unifier edge cases

  def test_unifier_under_en_and_shifted_buffer(self):
    """Unifier under non-base `en` and shifted output buffer."""
    def prog():
      en = Stream([True, False, True, True, False, True, True, True], name='en')
      m_sub = ClockVar('m_sub')
      s_sub = ClockVar('s_sub')
      m = clock(en) >> m_sub
      s = clock(en) >> s_sub
      u = Stream([False, True, False, True], period=[False], name='u', clock=m)
      d = Stream([10, 20, 30, 40], period=[50], name='d', clock=m)
      u_d = when(u, d)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      with reset(False):
        rep = with_clock(current(P('(tf)*'), u_d, 0), s)
      return shift_reg(rep, stages=1)

    self._assert_full_parity(prog, horizon=8)

  def test_multi_unifier_independent_and_chained(self):
    """Independent and chained unifiers in one graph."""
    def prog_independent():
      m1, s1 = ClockVar('m1'), ClockVar('s1')
      m2, s2 = ClockVar('m2'), ClockVar('s2')
      u1 = Stream(
          [False, True, False, True], period=[False], name='u1', clock=m1
      )
      d1 = Stream([1, 2, 3, 4], period=[5], name='d1', clock=m1)
      x1 = when(u1, d1)
      clock_eq(clk(x1), s1 >> P('(tf)*'))
      u2 = Stream(
          [True, False, True, False], period=[False], name='u2', clock=m2
      )
      d2 = Stream([10, 20, 30, 40], period=[50], name='d2', clock=m2)
      x2 = when(u2, d2)
      clock_eq(clk(x2), s2 >> P('(tf)*'))
      with reset(False):
        r1 = with_clock(current(P('(tf)*'), x1, 0), s1)
        r2 = with_clock(current(P('(tf)*'), x2, 0), s2)
      return (r1, r2)

    g = build_graph(prog_independent, timing=Timing.SYNC)
    clocks = check_clocks(g)
    self.assertLen(clocks.unifiers, 2)
    self._assert_full_parity(
        prog_independent,
        horizon=6,
        expected_sync=(
            [Absent, 2, 2, Absent, 4, 4],
            [10, 10, Absent, 30, 30, Absent],
        ),
    )

    def prog_chained():
      m, s, t = ClockVar('m'), ClockVar('s'), ClockVar('t')
      u = Stream([False, True, False, True], period=[False], name='u', clock=m)
      d = Stream([10, 20, 30, 40], period=[50], name='d', clock=m)
      u_d = when(u, d)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      with reset(False):
        r1 = with_clock(current(P('(tf)*'), u_d, 0), s)
      gate = Stream([True, False, True, True], period=[True], name='g', clock=s)
      g_r1 = when(gate, r1)
      clock_eq(clk(g_r1), t >> P('(tf)*'))
      with reset(False):
        r2 = with_clock(current(P('(tf)*'), g_r1, 0), t)
      return r2

    g_ch = build_graph(prog_chained, timing=Timing.SYNC)
    clk_ch = check_clocks(g_ch)
    self.assertLen(clk_ch.unifiers, 2)
    self._assert_full_parity(prog_chained, horizon=8)

  def test_unifier_multistep_negated_tagged_and_reset_annotation(self):
    """Multi-step `dep_steps`, `~c`, tagged selectors, and reset crossings."""
    # Multi-step dep_steps `a >> b` + negated `~b` + reset-scoped annotation.
    def prog_multistep():
      m, s = ClockVar('m'), ClockVar('s')
      a = Stream([True, True, False, True], period=[True], name='a', clock=m)
      b_src = Stream(
          [False, True, True, False], period=[False], name='b', clock=m
      )
      d = Stream([10, 20, 30, 40], period=[50], name='d', clock=m)
      on_a = when(a, d)
      on_b = whennot(when(a, b_src), on_a)
      clock_eq(clk(on_b), s >> P('(tf)*'))
      rst = Stream([False, False, True, False], period=[False], name='rst')
      with reset(rst):
        return with_clock(current(P('(tf)*'), on_b, 0), s)

    self._assert_full_parity(prog_multistep, horizon=6)

    # Tagged enum `WhenSelector` in `dep_steps`.
    def prog_tagged():
      m, s = ClockVar('m'), ClockVar('s')
      tag_s = Stream(
          [_Tag.B, _Tag.A, _Tag.B, _Tag.A],
          period=[_Tag.B],
          name='tag_s',
          clock=m,
      )
      d = Stream([10, 20, 30, 40], period=[50], name='d', clock=m)
      on_a = when(
          tag_s,
          d,
          selector=WhenSelector(
              is_boolean=False, values=frozenset({tag_key(_Tag.A)})
          ),
      )
      clock_eq(clk(on_a), s >> P('(tf)*'))
      with reset(False):
        return with_clock(current(P('(tf)*'), on_a, 0), s)

    self._assert_full_parity(
        prog_tagged, horizon=6, expected_sync=[Absent, 20, 20, Absent, 40, 40]
    )

    # Incompatible sibling-domain reset `u` on `s` raises ClockError,
    # whereas a reset on the unified clock `clk(u_d) == s >> (tf)*` cleanly
    # resets a stateful node on `s >> (tf)*` and its subclock across domains.
    def prog_bad_sibling_reset():
      m, s = ClockVar('m'), ClockVar('s')
      u = Stream([False, True, False, True], period=[False], name='u', clock=m)
      d = Stream([1, 2, 3, 4], period=[5], name='d', clock=m)
      u_d = when(u, d)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      with reset(u):
        return with_clock(current(P('(tf)*'), u_d, 0), s)

    with self.assertRaisesRegex(ClockError, 'incompatible with reset scope'):
      check_clocks(
          build_graph(prog_bad_sibling_reset, timing=Timing.SYNC)
      )

    def prog_cross_reset():
      m, s = ClockVar('m'), ClockVar('s')
      u = Stream([False, True, False, True], period=[False], name='u', clock=m)
      d = Stream([10, 20, 30, 40], period=[50], name='d', clock=m)
      r_src = Stream(
          [False, False, False, True], period=[False], name='r_src', clock=m
      )
      u_d = when(u, d)
      r_u = when(u, r_src)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      with reset(False):
        rep = with_clock(current(P('(tf)*'), u_d, 0), s)
        on_v = when(P('(tf)*'), rep)
        sub_v = when(P('(tf)*'), on_v)
      with reset(r_u):
        acc = fby(0, lambda: acc + sub_v)
      return acc + sub_v

    self._assert_full_parity(prog_cross_reset, horizon=8)

  # 8. Subclocked concrete buffer, monomorphic output, wire edge cases,
  #    and KAHN guard checks

  def test_subclocked_concrete_buffer_under_extended_solver(self):
    """Subclocked 3-arg concrete `buffer` with extended solver active."""
    def prog():
      c = Stream([True, False, True, True, False, True], name='c')
      on_c = when(c, Stream([10, 20, 30, 40, 50, 60]))
      check_clock(on_c, clock(c))
      with match(c) as m:
        with case(True):
          p_in = Stream([True, False], period=[True, False])
          p_out = Stream([False, True], period=[False, True])
          x = when(p_in, on_c)
          m.res = current(p_out, buffer(x, p_in, p_out, size=1), 0)
        with case(False):
          m.res = Stream(-1)
      return m.res

    self._assert_full_parity(
        prog,
        horizon=6,
        expected_sync=[0, -1, 10, 10, -1, 40],
    )

  def test_wire_buffer_and_monomorphic_static_outputs(self):
    """Wire elision, polymorphic static adaptation, and direct outputs."""
    def wire_prog():
      c = Stream([True, False, True, False], name='c')
      x = when(c, Stream([10, 20, 30, 40]))
      return buffer(x, name='w')

    self._assert_full_parity(
        wire_prog, horizon=4, expected_sync=[10, Absent, 30, Absent]
    )
    self.assertEqual(
        Scheduler.run(wire_prog, horizon=4, timing=Timing.SYNC, streams=('w',)),
        {'w': [10, Absent, 30, Absent]},
    )

    # Monomorphic static stream directly in output AND via `streams=`.
    def mono_static_direct():
      c = Stream([True, False, True, False, True, False], name='c')
      return with_clock(
          Stream([10, 20, 30], period=[40], name='s'), clock(c)
      )

    self._assert_full_parity(
        mono_static_direct,
        horizon=6,
        expected_sync=[10, Absent, 20, Absent, 30, Absent],
    )
    self.assertEqual(
        Scheduler.run(
            mono_static_direct,
            horizon=6,
            timing=Timing.SYNC,
            streams=('s',),
        ),
        {'s': [10, Absent, 20, Absent, 30, Absent]},
    )

    # Unifier with `streams=('is_in',)` resolves materialized static stream.
    def unifier_named_static():
      m, s = ClockVar('m'), ClockVar('s')
      is_in = Stream(
          [False, True, False, True], period=[False], name='is_in', clock=m
      )
      d = Stream([10, 20, 30, 40], period=[50], name='d', clock=m)
      u_d = when(is_in, d)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      with reset(False):
        return with_clock(current(P('(tf)*'), u_d, 0), s)

    self.assertEqual(
        Scheduler.run(
            unifier_named_static,
            horizon=6,
            timing=Timing.SYNC,
            streams=('is_in',),
        ),
        {'is_in': [False, True, Absent, False, True, Absent]},
    )

    # Wire buffer on outer polymorphic static inside `with reset(r):`
    # does NOT rewind the static sequence on `r`.
    def wire_poly_reset():
      c = Stream([True, False, True, True, False, True], name='c')
      r = Stream(
          [False, False, False, True, False, False], period=[False], name='r'
      )
      s = Stream([10, 20, 30, 40], period=[50])
      with reset(r):
        return buffer(s, to=clock(c))

    self._assert_full_parity(
        wire_poly_reset,
        horizon=6,
        expected_sync=[10, Absent, 20, 30, Absent, 40],
    )

    # Annotated wire buffer on polymorphic static shared with subclock.
    def wire_poly_shared():
      c = Stream([True, False, True, False], name='c')
      s = Stream([10, 20, 30, 40], period=[50])
      w = with_clock(buffer(s), clock(c))
      on_c = when(c, s)
      return w + on_c

    self._assert_full_parity(
        wire_poly_shared,
        horizon=4,
        expected_sync=[20, Absent, 50, Absent],
    )

  def test_kahn_clock_calculus_false_rejects_abstract_buffer(self):
    """Unclocked KAHN rejects abstract `buffer` even after lowering."""
    def prog():
      x = when(P('(tf)*'), Stream([1, 2, 3, 4]))
      return buffer(x, to=P('(ft)*'))

    with self.assertRaisesRegex(ClockError, 'requires clock analysis'):
      Scheduler.run(
          prog, horizon=4, timing=Timing.ASYNC, clock_calculus=False
      )

    # Even after `lower_resets` marks the graph lowered, running without
    # `clocks=` must still raise `ClockError` (not `TypeError`).
    g_kahn = build_graph(prog, timing=Timing.ASYNC)
    clk_kahn = check_clocks(g_kahn)
    low_kahn = lower_resets(g_kahn, clk_kahn)
    with self.assertRaisesRegex(ClockError, 'requires clock analysis'):
      Scheduler.run_graph(low_kahn, horizon=4)

  # 9. Lowering, optimizer, reset-stack, and direct-execution regressions

  def test_unifier_stateful_no_reset_nested_subclock_and_concrete_ops(self):
    """Covers unreset stateful nodes, nested subclocks, and bridged ops."""
    # Stateful `fby` on polymorphic `?m` with `resets == ()` receives an
    # activation carrier on `clock(isup)` during `materialize_unifiers`.
    def prog_stateful_no_reset():
      m, s = ClockVar('m'), ClockVar('s')
      u = Stream([False, True, False, True], period=[False], name='u', clock=m)
      d = Stream([10, 20, 30, 40], period=[50], name='d', clock=m)
      acc = fby(0, lambda: acc + d)
      u_acc = when(u, acc)
      clock_eq(clk(u_acc), s >> P('(tf)*'))
      with reset(False):
        return with_clock(current(P('(tf)*'), u_acc, 0), s)

    self._assert_full_parity(prog_stateful_no_reset, horizon=6)

    # Nested subclock `d` below unified domains bridges across domains cleanly.
    def prog_nested_unifier_subclock():
      m, s = ClockVar('m'), ClockVar('s')
      u = Stream([False, True, False, True], period=[False], name='u', clock=m)
      d_val = Stream([10, 20, 30, 40], period=[50], name='d_val', clock=m)
      u_d = when(u, d_val)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      gate = u_d > 15
      sub_m = when(gate, u_d)
      with reset(False):
        rep = with_clock(current(P('(tf)*'), u_d, 0), s)
        on_s = when(P('(tf)*'), rep)
      sub_s = when(gate, on_s)
      return sub_m + sub_s

    self._assert_full_parity(prog_nested_unifier_subclock, horizon=6)

    # `shift_reg` on unified domain bridges cleanly in `materialize_unifiers`.
    def prog_shift_reg_bridge():
      m, s = ClockVar('m'), ClockVar('s')
      u = Stream([False, True, False, True], period=[False], name='u', clock=m)
      d_val = Stream([1, 2, 3, 4], period=[5], name='d_val', clock=m)
      u_d = when(u, d_val)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      with reset(False):
        rep = with_clock(current(P('(tf)*'), u_d, 0), s)
      return shift_reg(u_d, stages=1) + shift_reg(
          when(P('(tf)*'), rep), stages=1
      )

    self._assert_full_parity(prog_shift_reg_bridge, horizon=6)

  def test_shifted_poly_selector_and_reset_scoped_base_fifo(self):
    """Shifted polymorphic static selector on subclock + reset-scoped FIFO."""
    # Named polymorphic static selector `c_poly` on subclock `clock(a)` shifted
    # by `shift_reg(..., 2)` must advance on `clock(a)`, not `BASE_CLOCK`.
    def prog_shifted_poly_subclock():
      a = Stream([True, False, True, True, False, True], name='a')
      c_poly = Stream([True, False, True, True], period=[False], name='c_poly')
      x = Stream([10, 20, 30, 40, 50, 60], name='x')
      return shift_reg(when(c_poly, when(a, x)), stages=2)

    self._assert_full_parity(
        prog_shifted_poly_subclock,
        horizon=6,
        expected_sync=[Absent, Absent, 10, Absent, Absent, 40],
    )

    # Reset-scoped shifted FIFO on `BASE_CLOCK` uses resettable `lead_sel`.
    def prog_reset_base_shifted_fifo():
      r = Stream(
          [False, False, False, True, False, False, False, False],
          period=[False],
          name='r',
      )
      x = Stream([1, 2, 3, 4, 5, 6, 7, 8], name='x')
      with reset(r):
        in_s = shift_reg(when(P('(tf)*'), x), stages=1)
        return buffer(in_s, to=P('ft*') >> P('(ft)*'))

    self._assert_full_parity(prog_reset_base_shifted_fifo, horizon=8)

    # Polymorphic static reset entered outside a subclock steps on `base`.
    def prog_poly_reset_subclock():
      r_poly = Stream([False, False, True, False], period=[False], name='r_p')
      c = Stream([True, False, True, True, False, True], name='c')
      x = Stream([1, 2, 3, 4, 5, 6], name='x')
      with reset(r_poly):
        on_c = when(c, x)
        in_s = when(P('(tf)*'), on_c)
        return buffer(in_s, to=clk(on_c) >> P('(ft)*'))

    self._assert_full_parity(prog_poly_reset_subclock, horizon=6)

    # Negated named static boolean predicate on a subclock lowers cleanly.
    def prog_negated_named_static_subclock():
      c = Stream([True, False, True, True, True, False], name='c')
      p = Stream([True, False], period=[True, False], name='p')
      on_c = when(c, Stream([1, 2, 3, 4, 5, 6]))
      return buffer(when(p, on_c), to=clk(on_c) >> ~clock(p))

    self._assert_full_parity(prog_negated_named_static_subclock, horizon=6)

  def test_unbound_clockvar_zero_token_kahn_and_delayed_feedback(self):
    """Unbound ClockVar grounding, KAHN 0-token buffer EOF, delayed feedback."""
    # Unbound top-level `ClockVar` grounds cleanly in direct run and lowering.
    def prog_unbound_var():
      a = ClockVar('a')
      s = Stream(
          [10, 20, 30, 40], period=[50], name='s', clock=a >> P('(tf)*')
      )
      return buffer(s, to=a >> P('(ft)*'))

    self._assert_full_parity(
        prog_unbound_var,
        horizon=6,
        expected_sync=[Absent, 10, Absent, 20, Absent, 30],
    )

    # Concrete `buffer` emitting 0 tokens within `horizon` under KAHN exits
    # cleanly without false `Scheduler.deadlocked`.
    def prog_zero_token_kahn():
      x = when(P('(tf)*'), Stream([1, 2, 3, 4]))
      return buffer(x, to=P('f4(tf)*')) + 1

    g_zk = build_graph(prog_zero_token_kahn, timing=Timing.ASYNC)
    clk_zk = check_clocks(g_zk)
    low_zk = lower_buffers(g_zk, clk_zk)
    out_zk = Scheduler.run_graph(
        low_zk, horizon=3, clocks=check_clocks(low_zk)
    )
    self.assertEqual(out_zk, [])
    self.assertFalse(Scheduler.deadlocked)

    # Causal feedback loop whose `base_clock` has `ClockStep(c, delay_offset=1)`
    # under fused `f(tf)*` runs directly without tick-0 deadlock.
    def prog_delayed_base_feedback():
      in_s = shift_reg(
          when(
              P('(tf)*'),
              when(lambda: c, Stream([10, 20, 30, 40, 50, 60])),  # pylint: disable=undefined-variable
          ),
          stages=1,
      )
      b = buffer(in_s, to=lambda: P('ft*') >> clock(c) >> P('(ft)*'))  # pylint: disable=undefined-variable
      cur = current(Stream(True), b, 0)
      c = cur == 0
      return cur

    self._assert_full_parity(prog_delayed_base_feedback, horizon=6)

  def test_optimizer_metadata_preservation_and_chained_wires(self):
    """`optimize_graph` keeps assertions/buffers sound and handles cycles."""
    # Chained wire buffers on polymorphic static do not poison it.
    def prog_chained_wires():
      c = Stream([True, False, True, False], name='c')
      s = Stream([10, 20, 30, 40], period=[50])
      w1 = with_clock(buffer(s), clock(c))
      w2 = buffer(w1)
      return w2 + when(c, s)

    self._assert_full_parity(
        prog_chained_wires, horizon=4, expected_sync=[20, Absent, 50, Absent]
    )

    # `Stream.on_base(...)` feeding `buffer(x, to=...)` is NOT folded back to
    # polymorphic static under `optimize=True`.
    def prog_on_base_buf():
      x = Stream.on_base([1, 2, 3, 4])
      return buffer(x, to=P('ft*'))

    g_opt = build_graph(prog_on_base_buf, optimize=True)
    clks_opt = check_clocks(g_opt)
    bn = next(n for n in g_opt.nodes if n.is_abstract_buffer())
    self.assertEqual(clks_opt.buffer_plan(bn).kind, 'shift_reg')
    self.assertEqual(
        Scheduler.run_graph(g_opt, horizon=4, clocks=clks_opt),
        [Absent, 1, 2, 3],
    )

    # DCE in `optimize_graph` keeps failing `check_clock` / `check_exclusive` /
    # `check_partition` / `clock_eq` assertions on non-output streams live.
    def prog_bad_dead_check():
      x = Stream([1, 2, 3, 4])
      bad = when(P('(tf)*'), x)
      check_clock(bad, P('(ft)*'))
      return x

    g_bad = build_graph(prog_bad_dead_check, optimize=True)
    with self.assertRaises(ClockError):
      check_clocks(g_bad)

    def prog_bad_partition_dead():
      c = Stream([True, False, True, False], name='c')
      check_partition(BASE_CLOCK_EXPR, clock(c), clock(c))
      return Stream([1, 2, 3, 4])

    g_bad_p = build_graph(prog_bad_partition_dead, optimize=True)
    with self.assertRaises(ClockError):
      check_clocks(g_bad_p)

    # `assume_exclusive` on non-output clocks survives `optimize_graph`.
    def prog_assume_excl_opt():
      c1 = Stream([True, False, True, False], name='c1')
      c2 = Stream([False, True, False, True], name='c2')
      assume_exclusive(clock(c1), clock(c2))
      check_exclusive(clock(c1), clock(c2))
      return Stream([1, 2, 3, 4])

    check_clocks(build_graph(prog_assume_excl_opt, optimize=True))

    # `optimize_graph` optimizes cyclic pure-Moore abstract buffer graphs.
    def prog_cyclic_moore_opt():
      sel_init = with_clock(Stream(P('tf*')), P('(tf)*'))
      loop_in = merge(sel_init, Stream(1), lambda: back)
      b1 = buffer(loop_in, to=P('(ft)*'), ordering='moore')
      dead_add = (b1 + 0) + (b1 + 0)
      back = buffer(b1 + 10, to=P('f2(tf)*'), ordering='moore')
      return (b1, dead_add)

    g_cyc = build_graph(prog_cyclic_moore_opt, optimize=False)
    n_before = len(g_cyc.nodes)
    optimize_graph(g_cyc)
    self.assertLess(len(g_cyc.nodes), n_before)
    self.assertEqual(
        Scheduler.run_graph(g_cyc, horizon=6)[0],
        [Absent, 1, Absent, 11, Absent, 21],
    )

  def test_lowering_and_tracker_ultra_review_regressions(self):
    """Regression coverage for ultra-review lowering and scheduler fixes."""
    # P0 #2: `whennot(unnamed_periodic, x)` on a subclock (and inside reset)
    # must not double-negate in `lower_buffers`.
    def prog_whennot_subclock():
      c = Stream([True, True, False, True, True, True], name='c')
      p = Stream(period=[False, True])
      x = whennot(p, when(c, counter(1)))
      return buffer(x, to=clock(c) >> P('(ft)*'))

    self._assert_full_parity(
        prog_whennot_subclock,
        horizon=6,
        expected_sync=[Absent, 1, Absent, Absent, 4, Absent],
    )

    def prog_whennot_reset_shifted():
      r = Stream([False, False, True, False, False, False], name='r')
      with reset(r):
        p = Stream(period=[False, True])
        x = whennot(p, counter(1))
        y = shift_reg(x, stages=1)
        return buffer(y, to=P('ft*') >> P('(ft)*'))

    self._assert_full_parity(prog_whennot_reset_shifted, horizon=6)

    # P0 #4: Shifted polymorphic static selector inside `with reset(r):` stays
    # synchronized across resets under `lower_buffers`.
    def prog_shifted_poly_reset():
      p = Stream(period=[True, False, False], name='p')
      r = Stream([False, False, True, False, False, False], name='r')
      x = when(p, counter(10))
      with reset(r):
        y = shift_reg(x, stages=1)
      return buffer(when(P('(tf)*'), y), to=clk(y) >> P('(ft)*'))

    self._assert_full_parity(
        prog_shifted_poly_reset,
        horizon=6,
        expected_sync=[Absent, Absent, Absent, Absent, 10, Absent],
    )

    # P0 #5: Unreset buffer on reset-scoped shifted clock derives `eff_rst`.
    def prog_unreset_buf_on_reset_shifted():
      r = Stream([False, False, True, False, False, False], name='r')
      c = Stream([True, True, False, True, True, True], name='c')
      with reset(r):
        y = shift_reg(when(c, counter(1)), stages=1)
      return buffer(Stream([10, 20, 30, 40]), to=clk(y))

    self._assert_full_parity(
        prog_unreset_buf_on_reset_shifted,
        horizon=6,
        expected_sync=[Absent, 10, Absent, Absent, 20, 30],
    )

    # P0 #6: `shift_reg`-planned buffer on polymorphic static with
    # `in_clk != BASE_CLOCK` materializes its input on `in_clk`.
    def prog_poly_static_shift_reg():
      c = Stream([True, False, True, False], name='c')
      s = Stream([10, 20, 30, 40])
      return buffer(s, to=P('ft*') >> clock(c))

    self._assert_full_parity(
        prog_poly_static_shift_reg,
        horizon=4,
        expected_sync=[Absent, 10, Absent, 20],
    )

    # P0 #8: Boolean stream bridged across unifier domains retains
    # `is_bool_stream` and `~b` unwrapping.
    def prog_bridge_bool_neg():
      m, s = ClockVar('m'), ClockVar('s')
      u = with_clock(Stream([False, True, False, True], name='u'), m)
      d = with_clock(Stream([1, -2, 3, -4], name='d'), m)
      u_d = when(u, d)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      b = u_d > 0
      # Use `b` and `~b` in the `s >> (tf)*` domain via a bridged consumer.
      v_s = with_clock(Stream([10, 20, 30, 40], name='v_s'), s)
      v_even = when(P('(tf)*'), v_s)
      return merge(b, when(b, v_even), when(~b, v_even * 10))

    self._assert_full_parity(
        prog_bridge_bool_neg,
        horizon=6,
        expected_sync=[Absent, 100, Absent, Absent, 300, Absent],
    )

    # P0 #9 + P1 #11: Named static selector under `with reset(r):` and shifted
    # named static selector both lower cleanly and survive `optimize_graph`.
    def prog_named_static_reset():
      r = Stream([False, False, True, False, False, False], name='r')
      with reset(r):
        p = Stream(period=[True, False], name='p')
        x = when(p, counter(1))
        return buffer(x, to=P('(ft)*'))

    self._assert_full_parity(
        prog_named_static_reset,
        horizon=6,
        expected_sync=[Absent, 1, Absent, 1, Absent, 3],
    )

    def prog_named_static_shifted():
      c = Stream([True, True, False, True, True, True], name='c')
      p = Stream(period=[True, True, False], name='p')
      x = when(p, when(c, counter(1)))
      return buffer(x, to=P('ft*') >> clock(c) >> P('(tft)*'))

    g_ns = build_graph(prog_named_static_shifted, optimize=False)
    low_ns = lower_buffers(g_ns, check_clocks(g_ns))
    check_clocks(low_ns)
    optimize_graph(low_ns)
    check_clocks(low_ns)
    self._assert_full_parity(prog_named_static_shifted, horizon=6)

    # P0 #10: `materialize_unifiers` preserves `assume_exclusive` and
    # `ClockEqConstraint`-pinned producer-less inputs.
    def prog_unifier_metadata_preserved():
      m, s = ClockVar('m'), ClockVar('s')
      u = with_clock(Stream([False, True, False, True], name='u'), m)
      a = with_clock(Stream([True, False, True, False], name='a'), m)
      b = with_clock(Stream([False, True, False, True], name='b'), m)
      assume_exclusive(clock(a), clock(b))
      check_exclusive(clock(a), clock(b))
      d = Stream([10, 20, 30, 40], name='d')
      clock_eq(clk(d), m)
      u_d = when(u, d)
      clock_eq(clk(u_d), s >> P('(tf)*'))
      with reset(False):
        return current(P('(tf)*'), u_d, 0)

    g_meta = build_graph(prog_unifier_metadata_preserved, optimize=False)
    mat_meta = materialize_unifiers(g_meta, check_clocks(g_meta))
    check_clocks(mat_meta)

    # P1 #14: Pure user `ClockSym` without unifiers grounds via `sym_streams`
    # (including external streams), while ungrounded execution raises
    # `ClockError`.
    c_ext = Stream([True, False, True, False], name='c_ext')

    def prog_pure_sym():
      c_sym = ClockSym('c_sym')
      x = Stream([1, 2, 3, 4], name='x', clock=c_sym >> P('(tf)*'))
      return buffer(x, to=c_sym >> P('(ft)*'))

    g_sym = build_graph(prog_pure_sym, optimize=False)
    clks_sym = check_clocks(g_sym)
    with self.assertRaises(ClockError):
      Scheduler.run_graph(g_sym, horizon=4, clocks=clks_sym)
    g_sym_scott = build_graph(
        prog_pure_sym, timing=Timing.SYNC, domain=Domain.SCOTT, optimize=False
    )
    with self.assertRaises(ClockError):
      Scheduler.run_graph(g_sym_scott, horizon=4)
    low_sym = lower_buffers(g_sym, clks_sym, sym_streams={'c_sym': c_ext})
    check_clocks(low_sym)

    # A graph with both a synthesized unifier and an ungrounded user `ClockSym`
    # raises `ClockError` (not `ValueError` from `materialize_unifiers`).
    def prog_unifier_and_ungrounded_sym():
      m, s = ClockVar('m'), ClockVar('s')
      c_sym = ClockSym('c_sym')
      u = with_clock(Stream([False, True, False, True], name='u'), m)
      cnt = with_clock(counter(1), m)
      u_c = when(u, cnt)
      clock_eq(clk(u_c), s >> P('(tf)*'))
      z = Stream([1, 2, 3, 4], name='z', clock=c_sym)
      return (current(P('(tf)*'), u_c, 0), z)

    g_usym = build_graph(prog_unifier_and_ungrounded_sym, optimize=False)
    clks_usym = check_clocks(g_usym)
    self.assertTrue(clks_usym.unifiers)
    with self.assertRaises(ClockError):
      Scheduler.run_graph(g_usym, horizon=4, clocks=clks_usym)
    g_usym_scott = build_graph(
        prog_unifier_and_ungrounded_sym,
        timing=Timing.SYNC,
        domain=Domain.SCOTT,
        optimize=False,
    )
    with self.assertRaises(ClockError):
      Scheduler.run_graph(g_usym_scott, horizon=4)

    # Chained `shift_reg` on a polymorphic `fby` clock checks cleanly under the
    # basic `_ClockAnalyzer` (without any abstract buffer or annotations).
    def prog_chained_poly_shift_reg():
      fast = fby(True, lambda: ~fast)
      x = Stream([1, 2, 3, 4], period=[5])
      fast_y = shift_reg(when(fast, x) * 10, stages=1)
      fast_aligned = shift_reg(fast_y, stages=2)
      slow_y = shift_reg(whennot(fast, x) * 100, stages=3)
      return merge(shift_reg(fast, stages=3), fast_aligned, slow_y)

    g_csr = build_graph(prog_chained_poly_shift_reg, timing=Timing.SYNC)
    check_clocks(g_csr)
    self.assertEqual(
        Scheduler.run_graph(g_csr, horizon=6),
        [Absent, Absent, Absent, 10, 200, 30],
    )

    # Chained `shift_reg` on `base` unifies with an equal-delay `shift_reg` on a
    # polymorphic root under the basic `_ClockAnalyzer`.
    def prog_chained_base_vs_poly_shift_reg():
      x = counter(1)
      s = fby(10, lambda: s + 10)
      return shift_reg(shift_reg(x, stages=1), stages=1) + shift_reg(
          s, stages=2
      )

    g_cbp = build_graph(prog_chained_base_vs_poly_shift_reg, timing=Timing.SYNC)
    check_clocks(g_cbp)
    self.assertEqual(
        Scheduler.run_graph(g_cbp, horizon=5),
        [Absent, Absent, 11, 22, 33],
    )

    # Nested `shift_reg`s under distinct `reset(...)` scopes over a polymorphic
    # root exercise recursive `_LeftShiftTerm` comparison, decomposition, and
    # selector unwrapping in `_ClockAnalyzer`.
    def prog_nested_reset_poly_shift_reg():
      r1 = Stream([False, False, True, False, False, False], period=[False])
      r2 = Stream([False, False, False, True, False, False], period=[False])
      fast = fby(True, lambda: ~fast)
      x = Stream([1, 2, 3, 4], period=[5])
      with reset(r1):
        f1 = shift_reg(fast, stages=1)
        a1 = shift_reg(when(fast, x) * 10, stages=1)
        b1 = shift_reg(whennot(fast, x) * 100, stages=1)
      with reset(r2):
        f2 = shift_reg(f1, stages=1)
        a2 = shift_reg(a1, stages=1)
        b2 = shift_reg(b1, stages=1)
        return merge(f2, a2, b2)

    g_nrp = build_graph(prog_nested_reset_poly_shift_reg, timing=Timing.SYNC)
    check_clocks(g_nrp)
    self.assertEqual(
        Scheduler.run_graph(g_nrp, horizon=6),
        [Absent, Absent, 10, Absent, 30, 400],
    )

    # P1 #16.2: Non-1-periodic polymorphic static reset on a unifier-grounded
    # stateful node preserves its reset cadence on `clock(usup)`.
    def prog_unifier_poly_reset():
      m, s = ClockVar('m'), ClockVar('s')
      u = with_clock(Stream([False, True, False, True], name='u'), m)
      with reset(Stream(period=[False, True])):
        cnt = with_clock(counter(1), m)
      u_c = when(u, cnt)
      clock_eq(clk(u_c), s >> P('(tf)*'))
      with reset(False):
        return current(P('(tf)*'), u_c, 0)

    self._assert_full_parity(prog_unifier_poly_reset, horizon=6)

  def test_scott_domain_periodic_post_and_abstract_buffer(self):
    """Tests `Domain.SCOTT` with periodic `post`, `shift_reg`, and buffers."""

    # 1. `post` on a periodic subclock (`P('(tf)*')`) + abstract buffer.
    def prog_periodic_post():
      x = Stream([10, 20, 30, 40, 50, 60], period=[70], name='x')
      ev = when(P('(tf)*'), x)
      with reset(False):
        nxt = post(ev, 1)
      return buffer(nxt, to=P('(ft)*'))

    out_kahn = Scheduler.run(prog_periodic_post, horizon=6, timing=Timing.SYNC)
    out_scott = Scheduler.run(
        prog_periodic_post, horizon=6, timing=Timing.SYNC, domain=Domain.SCOTT
    )
    self.assertEqual(out_kahn, [Absent, 30, Absent, 50, Absent, Bottom])
    self.assertEqual(out_scott, out_kahn)

    # 2. `post` on a shifted + reset-scoped clock (`shift_reg` inside `reset`).
    def prog_shifted_reset_post():
      r = Stream([False, False, False, True, False, False], name='r')
      x = Stream([1, 2, 3, 4, 5, 6], name='x')
      with reset(r):
        sr = shift_reg(x, stages=1)
        return post(sr, 1)

    out_sr_kahn = Scheduler.run(
        prog_shifted_reset_post, horizon=6, timing=Timing.SYNC
    )
    out_sr_scott = Scheduler.run(
        prog_shifted_reset_post,
        horizon=6,
        timing=Timing.SYNC,
        domain=Domain.SCOTT,
    )
    self.assertEqual(out_sr_scott, out_sr_kahn)

    # 3. `post` on an unreset periodic clock with a feedback reset depending on
    #    `post` (non-causal in Kahn, resolvable in Scott because leading unreset
    #    periodic clock conditions avoid spurious reset dependencies).
    def prog_scott_periodic_post_cycle():
      x = Stream([1, 2, 3, 4, 5, 6], period=[7], name='x')
      ev = when(P('(tf)*'), x)
      r = fby(False, lambda: current(P('(tf)*'), y, 0) > 100)  # pylint: disable=undefined-variable
      with reset(r):
        y = post(ev, 1)
      return y

    out_cyc = Scheduler.run(
        prog_scott_periodic_post_cycle,
        horizon=6,
        timing=Timing.SYNC,
        domain=Domain.SCOTT,
    )
    self.assertEqual(out_cyc, [3, Absent, 5, Absent, Bottom, Absent])

    # Putting `when(P('(tf)*'), x)` *inside* `with reset(r):` makes tick-1
    # activity depend on `r[1]` (which depends on `y[0]`), so Scott properly
    # reports a genuine circular wait (`Bottom`).
    def prog_scott_reset_clock_cycle():
      x = Stream([1, 2, 3, 4, 5, 6], period=[7], name='x')
      r = fby(False, lambda: current(P('(tf)*'), y, 0) > 100)  # pylint: disable=undefined-variable
      with reset(r):
        y = post(when(P('(tf)*'), x), 1)
      return y

    out_rcyc = Scheduler.run(
        prog_scott_reset_clock_cycle,
        horizon=6,
        timing=Timing.SYNC,
        domain=Domain.SCOTT,
    )
    self.assertTrue(Scheduler.deadlocked)
    self.assertEqual(out_rcyc, [Bottom] * 6)

  def test_left_shift_peeling_requires_base_root(self):
    def assert_fails_on_bad(prog):
      graph = build_graph(prog, timing=Timing.SYNC)
      with self.assertRaisesRegex(ClockError, 'incompatible') as err:
        check_clocks(graph)
      self.assertIs(err.exception.node, graph.producer(graph.output[0]))

    # Cross-reset-scope `_LeftShiftTerm` must not commute past a trailing
    # `PeriodicStep` from another reset scope.
    def prog_cross_reset_scope():
      r1 = Stream([False, False, True, False], name='r1')
      r2 = Stream([False, False, False, True], name='r2')
      a = fby(1, lambda: a + 1)
      b = fby(10, lambda: b + 10)
      with reset(r1):
        s1 = shift_reg(a, stages=1)
      with reset(r2):
        s2_inner = shift_reg(b, stages=1)
      with reset(r1):
        s2 = when(P('f(t)*'), s2_inner)
      return (s1 + s2, a + counter(1))

    assert_fails_on_bad(prog_cross_reset_scope)

    # A polymorphic `_ClockVar` root does not commute with trailing
    # `PeriodicStep(delay(k))`, both with empty (`m=0`) and non-empty (`m=1`)
    # steps on the left-shift side.
    for wrap in (False, True):
      with self.subTest(wrap=wrap):

        def prog_poly_var_delay(wrap_lhs=wrap):
          c = Stream([True, False, True, False], name='c')
          a = fby(1, lambda: a + 1)
          b = fby(10, lambda: b + 10)
          s1 = shift_reg(a, stages=1)
          if wrap_lhs:
            s1 = when(P('f(t)*'), s1)
            s2 = when(P('ff(t)*'), b)
          else:
            s2 = when(P('f(t)*'), b)
          return (
              s1 + s2,
              a + counter(1),
              b + when(c, Stream([1, 2, 3, 4], period=[5])),
          )

        assert_fails_on_bad(prog_poly_var_delay)

    # Positive control: peeling against a grounded `_BaseTerm` succeeds.
    def prog_base_root_delay():
      a = fby(1, lambda: a + 1)
      s1 = when(P('f(t)*'), shift_reg(a, stages=1))
      s2 = when(P('ff(t)*'), counter(10))
      return s1 + s2

    g_base = build_graph(prog_base_root_delay, timing=Timing.SYNC)
    check_clocks(g_base)
    self.assertEqual(
        Scheduler.run_graph(g_base, horizon=5),
        [Absent, Absent, 14, 16, 18],
    )


if __name__ == '__main__':
  absltest.main()
