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
"""Unit tests for dependent & polymorphic periodic clock inference."""

import dataclasses
import enum

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import CausalityError, check_causality
from psyre.builder import build_graph, lower_resets
from psyre.clock import (
    BASE_CLOCK,
    Clock,
    ClockError,
    ClockStep,
    check_clocks,
)
from psyre.clock_expr import (
    BASE_CLOCK_EXPR,
    ClockSym,
    ClockVar,
    as_clock_expr,
    assume_exclusive,
    check_clock,
    check_exclusive,
    check_partition,
    clk,
    clock,
    clock_eq,
    with_clock,
)
from psyre.clock_lowering import lower_buffers
from psyre.clock_solver import (
    BASE_SPINE,
    ClockContext,
    ClockSolverError,
    ClockSymStep,
    DepSpine,
    NEVER_SPINE,
    PeriodicStep,
    VarRef,
    analyze_dep_edge,
    make_spine,
    tarjan_scc,
)
from psyre.common import (
    Absent,
    Domain,
    Timing,
    auto,
    buffer,
    counter,
    current,
    fby,
    merge,
    psyre_node,
    push_prefix,
    reset,
    shift_reg,
    when,
    whennot,
)
from psyre.equations import psyre_equations
from psyre.match import case, match
from psyre.periodic_clock import ALWAYS_FALSE, ALWAYS_TRUE, P, delay
from psyre.scheduler import Scheduler
from psyre.stream import Stream
from psyre.trace import present_values

# pylint: enable=g-importing-member,g-multiple-import


class _Mode(enum.Enum):
  A = 'A'
  B = 'B'
  C = 'C'


class ClockSolverUnitTest(absltest.TestCase):
  """Direct unit tests for `ClockContext`, 5-rule prover, and `BufferPlan`."""

  def test_spine_normalization_and_non_commutativity(self):
    s_cond = ClockSymStep('cond', 1)
    p_tf = PeriodicStep(P('(tf)*'))
    p_ft = PeriodicStep(P('(ft)*'))

    # Identity `(t)*` drops; `(f)*` absorbs; adjacent periodic steps fuse.
    self.assertEqual(make_spine((PeriodicStep(ALWAYS_TRUE),)), BASE_SPINE)
    self.assertEqual(
        make_spine((s_cond, PeriodicStep(ALWAYS_FALSE), p_tf)), NEVER_SPINE
    )
    fused = make_spine((s_cond, p_tf, p_ft))
    self.assertEqual(fused, DepSpine((s_cond, PeriodicStep(P('(f2tf)*')))))

    # Dependent and periodic steps do NOT commute.
    self.assertNotEqual(make_spine((s_cond, p_tf)), make_spine((p_tf, s_cond)))

    # Periodic steps with different reset scopes do NOT fuse.
    p_rst = PeriodicStep(P('(tf)*'), reset_scope=(42,))
    unfused = make_spine((p_tf, p_rst))
    self.assertLen(unfused.parts, 2)

  def test_occurs_check_and_scope_extrusion(self):
    ctx = ClockContext()
    v_outer = VarRef(uid=1, name='b', scope_depth=0, is_user=True)
    s_inner = ClockSymStep('local', 10)
    ctx.register_var(v_outer)
    ctx.register_sym(s_inner, scope_depth=1)

    # Occurs check rejects `?b == ?b >> (tf)*`.
    with self.assertRaisesRegex(ClockSolverError, 'did not converge'):
      ctx.solve_equations([(
          DepSpine((v_outer,)),
          DepSpine((v_outer, PeriodicStep(P('(tf)*')))),
          None,
      )])

    # Scope-extrusion check rejects binding outer `?b` to inner symbol `local`.
    with self.assertRaisesRegex(ClockSolverError, 'Scope extrusion'):
      ctx.solve_equations([(DepSpine((v_outer,)), DepSpine((s_inner,)), None)])

    # Same-scope binding succeeds cleanly.
    v_inner = VarRef(uid=2, name='c', scope_depth=1, is_user=True)
    ctx.register_var(v_inner)
    ctx.solve_equations([(DepSpine((v_inner,)), DepSpine((s_inner,)), None)])
    self.assertEqual(ctx.apply(DepSpine((v_inner,))), DepSpine((s_inner,)))

  def test_p2_periodic_left_right_unify_and_disjoint_rejection(self):
    ctx = ClockContext()
    c1 = VarRef(uid=1, name='c1', is_user=True)
    c2 = VarRef(uid=2, name='c2', is_user=True)
    lhs = make_spine(
        (PeriodicStep(P('(f3t2)*')), c1, PeriodicStep(P('(f3t2)*')))
    )
    rhs = make_spine(
        (PeriodicStep(P('(tf2)*')), c2, PeriodicStep(P('(tf2)*')))
    )
    ctx.solve_equations([(lhs, rhs, None)])
    self.assertEqual(ctx.apply(lhs), ctx.apply(rhs))

    # Disjoint periodic left masks `(tf)*` vs `(ft)*` fail `LeftUnify`.
    ctx_bad = ClockContext()
    v1 = VarRef(uid=3, name='v1', is_user=True)
    v2 = VarRef(uid=4, name='v2', is_user=True)
    with self.assertRaisesRegex(ClockSolverError, 'LeftUnify'):
      ctx_bad.solve_equations([(
          make_spine((PeriodicStep(P('(tf)*')), v1)),
          make_spine((PeriodicStep(P('(ft)*')), v2)),
          None,
      )])

  def test_right_drain_left_drain_and_same_root_rejection(self):
    # Same-root unregulated mismatch `?b >> clock(in) == ?b >> (tf)*` fails.
    ctx_same = ClockContext()
    b = VarRef(uid=1, name='b', is_user=True)
    s_in = ClockSymStep('in', 1)
    with self.assertRaisesRegex(ClockSolverError, 'did not converge'):
      ctx_same.solve_equations([(
          DepSpine((b, s_in)),
          DepSpine((b, PeriodicStep(P('(tf)*')))),
          None,
      )])

    # Distinct free vars synthesize `RIGHT_DRAIN` and `LEFT_DRAIN`.
    for flip, expected_kind in ((False, 'RIGHT_DRAIN'), (True, 'LEFT_DRAIN')):
      ctx = ClockContext()
      m = VarRef(uid=10, name='m', is_user=True)
      s = VarRef(uid=11, name='s', is_user=True)
      s_load = ClockSymStep('load', 2)
      s_in_sym = ClockSymStep('in', 3)
      ctx.add_exclusive(DepSpine((m, s_load)), DepSpine((m, s_in_sym)))
      dep_sp = DepSpine((m, s_in_sym))
      per_sp = DepSpine((s, PeriodicStep(P('(tf)*'))))
      eq = (per_sp, dep_sp, None) if flip else (dep_sp, per_sp, None)
      ctx.solve_equations([eq])
      self.assertLen(ctx.unifiers, 1)
      self.assertEqual(ctx.unifiers[0].kind, expected_kind)
      # Rule 1 + Rule 5 prove exclusivity of shifted load vs shifted stutter.
      c_load = make_spine(
          (PeriodicStep(delay(1)), m, s_load, PeriodicStep(P('(ft)*')))
      )
      c_stut = make_spine((PeriodicStep(delay(1)), s))
      self.assertTrue(ctx.are_exclusive(c_load, c_stut))
      # Crucially, mismatched left shift (k=0 vs k=1) is NOT provably exclusive!
      c_load_unshifted = make_spine((m, s_load, PeriodicStep(P('(ft)*'))))
      self.assertFalse(ctx.are_exclusive(c_load_unshifted, c_stut))

  def test_five_rule_prover_edge_cases_and_tarjan_scc(self):
    ctx = ClockContext()
    b = VarRef(uid=1, name='b', is_user=True)
    s_a = ClockSymStep('a', 1)
    # Finite periodic word `t(f)*` is NOT exclusive with itself!
    self.assertFalse(
        ctx.are_exclusive(
            DepSpine((b, PeriodicStep(P('t(f)*')))),
            DepSpine((b, PeriodicStep(P('t(f)*')))),
        )
    )
    self.assertTrue(
        ctx.are_exclusive(
            DepSpine((b, PeriodicStep(P('t(f)*')))),
            DepSpine((b, PeriodicStep(P('ft(f)*')))),
        )
    )
    # Hierarchical partition: `(?b >> clock(a) >> (tf)*, ..., clock(~a))`.
    self.assertTrue(
        ctx.is_partition(
            DepSpine((b,)),
            (
                DepSpine((b, s_a, PeriodicStep(P('(tf)*')))),
                DepSpine((b, s_a, PeriodicStep(P('(ft)*')))),
                DepSpine((b, ~s_a)),
            ),
        )
    )
    # Tarjan SCC returns topological order (sources before sinks).
    # Graph: 0 -> 1 <-> 2 -> 3.
    sccs = tarjan_scc(4, [[1], [2], [1, 3], []])
    self.assertEqual(sccs, [[0], [1, 2], [3]])

  def test_analyze_dep_edge_plans_and_constraints(self):
    b = VarRef(uid=1, name='b', is_user=True)
    s_fast = ClockSymStep('fast', 1)
    # 1. Identical clocks -> wire (size 0).
    p_wire = analyze_dep_edge(DepSpine((b,)), DepSpine((b,)))
    self.assertEqual(p_wire.kind, 'wire')
    self.assertEqual(p_wire.size, 0)
    # 2. Pure base-clock left shift (`w1 == w2`) -> `shift_reg`.
    p_sr = analyze_dep_edge(
        DepSpine((PeriodicStep(delay(1)), b, s_fast)),
        DepSpine((PeriodicStep(delay(3)), b, s_fast)),
    )
    self.assertEqual(p_sr.kind, 'shift_reg')
    self.assertEqual(p_sr.stages, 2)
    self.assertEqual(p_sr.ordering, 'moore')
    # 3. Polymorphic bypass FIFO: `f(t)* >> ?b >> (tf3)* -> ?b >> (ftff)*`.
    p_fifo = analyze_dep_edge(
        DepSpine((PeriodicStep(delay(1)), b, PeriodicStep(P('(tf3)*')))),
        DepSpine((b, PeriodicStep(P('(ftff)*')))),
    )
    self.assertEqual(p_fifo.kind, 'fifo')
    self.assertEqual(p_fifo.size, 1)
    self.assertEqual(p_fifo.ordering, 'mealy')
    with self.assertRaisesRegex(ClockSolverError, 'not strictly Moore'):
      analyze_dep_edge(
          DepSpine((PeriodicStep(delay(1)), b, PeriodicStep(P('(tf3)*')))),
          DepSpine((b, PeriodicStep(P('(ftff)*')))),
          ordering='moore',
      )
    # 4. Strictly Moore periodic edge: `(tf)* -> (ft)*` has `size=1, moore`.
    p_moore = analyze_dep_edge(
        DepSpine((b, PeriodicStep(P('(tf)*')))),
        DepSpine((b, PeriodicStep(P('(ft)*')))),
    )
    self.assertEqual(p_moore.kind, 'fifo')
    self.assertEqual(p_moore.size, 1)
    self.assertEqual(p_moore.ordering, 'moore')
    # 5. Sparse left shift falls back to smaller FIFO when `max_size` is tight.
    p_tight = analyze_dep_edge(
        DepSpine((b, PeriodicStep(P('(tf3)*')))),
        DepSpine((PeriodicStep(delay(3)), b, PeriodicStep(P('(tf3)*')))),
        max_size=1,
    )
    self.assertEqual(p_tight.kind, 'fifo')
    self.assertEqual(p_tight.size, 1)
    self.assertEqual(p_tight.ordering, 'moore')


class ExtendedClockInferenceTest(absltest.TestCase):
  """End-to-end Stage-1 graph clock inference tests."""

  def test_four_stage_polymorphic_accumulator(self):
    b = ClockVar('b')

    def prog():
      x = Stream(name='in', clock=b)
      d0 = when(P('(tf3)*'), x, name='d0')
      d1 = when(P('(ftff)*'), x, name='d1')
      d2 = when(P('(fftf)*'), x, name='d2')
      d3 = when(P('(f3t)*'), x, name='d3')
      acc0 = shift_reg(d0, stages=1, name='acc0')
      buf0 = auto(acc0, name='buf0')
      acc1 = shift_reg(d1 + buf0, stages=1, name='acc1')
      buf1 = auto(acc1, name='buf1')
      acc2 = shift_reg(d2 + buf1, stages=1, name='acc2')
      buf2 = auto(acc2, name='buf2')
      out = check_clock(d3 + buf2, b >> P('(f3t)*'))
      return out

    g = build_graph(prog, optimize=False)
    clks = check_clocks(g)
    self.assertEqual(str(clks.stream_clock(g.output)), '?b >> (f3t)*')
    buf_nodes = [n for n in g.nodes if n.is_auto()]
    self.assertLen(buf_nodes, 3)
    for bn in buf_nodes:
      plan = clks.buffer_plan(bn)
      assert plan is not None
      self.assertEqual(plan.kind, 'fifo')
      self.assertEqual(plan.size, 1)
      self.assertEqual(plan.ordering, 'mealy')
    dump = clks.format_subgraph()
    self.assertIn('plan=fifo(size=1, mealy)', dump)
    self.assertIn('stages=1', dump)

  def test_three_pump_right_drain_and_mechanical_exclusivity(self):
    def build_three_pump(*, check_unbuffered_fail: bool = False):
      m = ClockVar('m')
      s = ClockVar('s')
      p1 = ClockVar('p1')
      l1 = ClockVar('l1')
      i1 = ClockVar('i1')
      s_load = ClockSym('load')
      s_in = ClockSym('in')

      def prog():
        assume_exclusive(m >> s_load, m >> s_in)
        param = Stream(name='param', clock=m >> s_load)
        in_s = Stream(name='in', clock=m >> s_in)
        left1 = when(P('(tf)*'), param, name='left1')
        right1 = when(P('(ft)*'), param, name='right1')
        left2 = when(P('(tf)*'), left1, name='left2')
        right2 = when(P('(ft)*'), left1, name='right2')
        # Unify regulated dependent input `?m >> clock(in)` with periodic
        # repeater input `?s >> (tf)*` -> synthesizes `RIGHT_DRAIN`.
        with_clock(in_s, s >> P('(tf)*'))
        rep = Stream(name='rep', clock=s)
        stutter = shift_reg(rep, stages=1, name='stutter')
        buf0 = auto(left2, delay=1, name='buf0')
        buf1 = auto(right1, delay=1, name='buf1')
        buf2 = auto(right2, delay=1, name='buf2')
        # P3 LCP binds `?p1 := f(t)* >> ?b`.
        clock_eq(p1 >> l1, clk(buf1))
        clock_eq(p1 >> i1, clk(stutter))
        check_exclusive(p1 >> l1, p1 >> i1)
        if check_unbuffered_fail:
          # Without `buf1`, `right1` (`k=0`) and `stutter` (`k=1`) can collide!
          check_exclusive(clk(right1), clk(stutter))
        return buf0, buf1, buf2, stutter

      return build_graph(prog, optimize=False)

    g = build_three_pump(check_unbuffered_fail=False)
    clks = check_clocks(g)
    self.assertLen(clks.unifiers, 1)
    self.assertEqual(clks.unifiers[0].kind, 'RIGHT_DRAIN')
    bufs = [n for n in g.nodes if n.is_auto()]
    self.assertLen(bufs, 3)
    for bn in bufs:
      plan = clks.buffer_plan(bn)
      assert plan is not None
      self.assertEqual(plan.kind, 'shift_reg')
      self.assertEqual(plan.stages, 1)
      self.assertEqual(plan.ordering, 'moore')
    # Verify adjacent periodic fusion on `left2` and `right2`.
    self.assertIn('(tf3)*', str(clks.stream_clock(g.output[0])))
    self.assertIn('(f2tf)*', str(clks.stream_clock(g.output[2])))

    g_bad = build_three_pump(check_unbuffered_fail=True)
    with self.assertRaisesRegex(ClockError, 'check_exclusive failed'):
      check_clocks(g_bad)

  def test_fast_slow_diamond_shift_reg_and_partition(self):
    # Concrete dynamic diamond with `merge(shift_reg(fast, 3), ...)`.
    def concrete_diamond():
      x = counter(1, name='x')
      fast = Stream.on_base([True, False, True, False, True], name='fast')
      fast_y = shift_reg(when(fast, x), stages=1, name='fast_y')
      slow_y = shift_reg(whennot(fast, x), stages=3, name='slow_y')
      fast_aligned = auto(fast_y, name='fast_buf')
      fast_d3 = shift_reg(fast, stages=3, name='fast_d3')
      out = merge(fast_d3, fast_aligned, slow_y, name='merged')
      check_partition(delay(3), clk(fast_aligned), clk(slow_y))
      return out

    g = build_graph(concrete_diamond, optimize=False)
    clks = check_clocks(g)
    buf_n = next(n for n in g.nodes if n.is_auto())
    plan = clks.buffer_plan(buf_n)
    assert plan is not None
    self.assertEqual(plan.kind, 'shift_reg')
    self.assertEqual(plan.stages, 2)
    self.assertEqual(plan.ordering, 'moore')
    self.assertEqual(str(clks.stream_clock(g.output)), 'f3(t)*')

    # Polymorphic diamond with `ClockVar` + `ClockSym` + `check_partition`.
    b = ClockVar('b')
    s_fast = ClockSym('fast')

    def poly_diamond():
      fy = Stream(name='fy', clock=delay(1) >> b >> s_fast)
      sy = Stream(name='sy', clock=delay(3) >> b >> ~s_fast)
      fd = auto(fy, to=delay(3) >> b >> s_fast, name='fd')
      check_partition(delay(3) >> b, clk(fd), clk(sy))
      return fd, sy

    gp = build_graph(poly_diamond, optimize=False)
    clks_p = check_clocks(gp)
    p_buf = next(n for n in gp.nodes if n.is_auto())
    p_plan = clks_p.buffer_plan(p_buf)
    assert p_plan is not None
    self.assertEqual(p_plan.kind, 'shift_reg')
    self.assertEqual(p_plan.stages, 2)

  def test_phase2_unannotated_reconvergent_joins_and_cyclic_checks(self):
    # 1. Phase 2a (`e_R`) + Phase 2b (`e_L`): unannotated reconvergent join.
    b = ClockVar('b')

    def join_er_el():
      x = Stream(name='x', clock=b)
      a = shift_reg(when(P('(tf3)*'), x), stages=1)
      c = when(P('(ftff)*'), x)
      return auto(a, name='ba') + auto(c, name='bc')

    g_j = build_graph(join_er_el, optimize=False)
    clks_j = check_clocks(g_j)
    self.assertEqual(str(clks_j.stream_clock(g_j.output)), '?b >> (ftf2)*')
    plans = {
        n.name: clks_j.buffer_plan(n)
        for n in g_j.nodes
        if n.is_auto()
    }
    self.assertEqual(plans['ba'].kind, 'fifo')
    self.assertEqual(plans['ba'].size, 1)
    self.assertEqual(plans['bc'].kind, 'wire')

    # 2. Pure base-clock skew reconvergence (`f1` + `f3` -> `f3`).
    def join_skew():
      x = counter(1)
      a = shift_reg(x, stages=1)
      c = shift_reg(x, stages=3)
      return auto(a, name='ba') + auto(c, name='bc')

    g_sk = build_graph(join_skew, optimize=False)
    clks_sk = check_clocks(g_sk)
    self.assertEqual(str(clks_sk.stream_clock(g_sk.output)), 'f3(t)*')
    plans_sk = {
        n.name: clks_sk.buffer_plan(n)
        for n in g_sk.nodes
        if n.is_auto()
    }
    self.assertEqual(plans_sk['ba'].kind, 'shift_reg')
    self.assertEqual(plans_sk['ba'].stages, 2)
    self.assertEqual(plans_sk['bc'].kind, 'wire')

    # 3. Unseeded positive-delay loop rejected by Phase 2b Bellman-Ford.
    def bad_pos_loop():
      a = auto(lambda: d, name='a')  # pylint: disable=undefined-variable
      d = shift_reg(a, stages=1, name='d')
      return d

    with self.assertRaisesRegex(ClockError, 'Non-causal cyclic'):
      check_clocks(build_graph(bad_pos_loop, optimize=False))

    # 4. Unseeded 0-delay Mealy loop rejected by causality (`wire` doesn't break
    #    cycles), and forcing `ordering='moore'` is rejected by `check_clocks`.
    def bad_zero_loop():
      a = auto(lambda: a + 1, name='a')  # pylint: disable=undefined-variable
      return a

    g_zero = build_graph(bad_zero_loop, optimize=False)
    clks_zero = check_clocks(g_zero)
    with self.assertRaises(CausalityError):
      check_causality(g_zero, clocks=clks_zero)

    def bad_moore_zero_loop():
      a = auto(  # pylint: disable=undefined-variable
          lambda: a + 1, ordering='moore', name='a'
      )
      return a

    with self.assertRaisesRegex(ClockError, 'Non-causal cyclic'):
      check_clocks(build_graph(bad_moore_zero_loop, optimize=False))

    def bad_pinned_moore_same_clock():
      x = counter(1, name='x')
      return auto(x, to=clk(x), ordering='moore', name='b')

    with self.assertRaisesRegex(ClockError, 'ordering="moore" on identical'):
      check_clocks(build_graph(bad_pinned_moore_same_clock, optimize=False))

    # 5. Seeded cyclic Moore buffer (`(tf)* -> (ft)*`, L=1, moore) breaks
    #    causality cycles cleanly!
    def valid_cyclic_moore():
      with reset(False):
        s0 = fby(  # pylint: disable=undefined-variable
            1, when(P('(tf)*'), lambda: cur), name='s0'
        )
      b_moore = auto(s0, to=P('(ft)*'), name='b_moore')
      # `current` projects `(ft)*` onto base; `s0`'s `fby` breaks the return.
      cur = merge(P('(tf)*'), s0, b_moore)
      return b_moore

    g_cm = build_graph(valid_cyclic_moore, optimize=False)
    clks_cm = check_clocks(g_cm)
    b_node = next(n for n in g_cm.nodes if n.is_auto())
    cm_plan = clks_cm.buffer_plan(b_node)
    assert cm_plan is not None
    self.assertEqual(cm_plan.kind, 'fifo')
    self.assertEqual(cm_plan.size, 1)
    self.assertEqual(cm_plan.ordering, 'moore')
    self.assertTrue(cm_plan.is_cycle_breaking)
    check_causality(g_cm, clocks=clks_cm)

    # 6. Concrete 3-arg `buffer(..., ordering='moore')` breaks cycles too!
    def concrete_moore_cycle():
      w = Stream([True, False])
      r = Stream([False, True])
      # Direct feedback through a concrete Moore buffer (no `fby`!).
      q = buffer(  # pylint: disable=undefined-variable
          when(w, merge(w, Stream(1), lambda: q)),
          w,
          r,
          size=1,
          ordering='moore',
      )
      return q

    g_cmc = build_graph(concrete_moore_cycle, optimize=False)
    check_causality(g_cmc)
    check_clocks(g_cmc)

  def test_periodic_auto_promotion_fusion_and_reset_isolation(self):
    # Two separate `P('(tf)*')` sites unify, and nested `when`s fuse cleanly.
    def fused_prog():
      x = counter(1)
      y = counter(10)
      a = when(P('(tf)*'), when(P('(tff)*'), x))
      b = when(P('(tf5)*'), y)
      return a + b

    g = build_graph(fused_prog, optimize=False)
    clks = check_clocks(g)
    self.assertEqual(str(clks.stream_clock(g.output)), '(tf5)*')
    # Also survives `lower_resets` and runs identically under SYNC and KAHN.
    low = lower_resets(g, clks)
    check_clocks(low)
    s_tr = Scheduler.run(fused_prog, horizon=8, timing=Timing.SYNC)
    k_tr = Scheduler.run(
        fused_prog, horizon=8, timing=Timing.ASYNC, clock_calculus=True
    )
    self.assertEqual(
        s_tr, [11, Absent, Absent, Absent, Absent, Absent, 23, Absent]
    )
    self.assertEqual(k_tr, present_values(s_tr))

    # Differently-reset periodic clocks cannot be buffered together.
    def bad_reset_buf():
      rst = Stream.on_base([False, True, False, False])
      x = counter(1)
      with reset(rst):
        a = when(P('(tf)*'), x)
      return auto(a, to=P('(ft)*'))

    with self.assertRaisesRegex(ClockError, 'different reset scopes'):
      check_clocks(build_graph(bad_reset_buf, optimize=False))

    # Same reset scope on both producer and buffer succeeds cleanly!
    def ok_reset_buf():
      rst = Stream.on_base([False, True, False, False])
      x = counter(1)
      with reset(rst):
        a = when(P('(tf)*'), x)
        return auto(a, to=P('(ft)*'))

    g_ok = build_graph(ok_reset_buf, optimize=False)
    clks_ok = check_clocks(g_ok)
    bn = next(n for n in g_ok.nodes if n.is_auto())
    self.assertEqual(clks_ok.buffer_plan(bn).size, 1)
    self.assertEqual(clks_ok.buffer_plan(bn).ordering, 'moore')

  def test_scope_extrusion_and_equations_integration(self):
    # Scope extrusion through `@psyre_node` boundary is rejected.
    b = ClockVar('b')

    def extrusion_prog():
      ext = Stream(name='ext', clock=b)

      @psyre_node('inner')
      def inner(inp):
        local_sym = ClockSym('local')
        clock_eq(b, local_sym)
        return inp + 1

      return inner(ext)

    with self.assertRaisesRegex(ClockError, 'Scope extrusion'):
      check_clocks(build_graph(extrusion_prog, optimize=False))

    # `psyre.equations` PEP 526 annotations drive extended clock inference.
    # pylint: disable=undefined-variable,unused-variable
    with psyre_equations(optimize=False) as eq:

      class _Pipe(x=Stream(name='x', clock=b)):
        d0: b >> P('(tf)*') = when(P('(tf)*'), x)
        d1: b >> P('(ft)*') = when(P('(ft)*'), x)
        aligned = auto(d0)
        out: b >> P('(ft)*') = aligned + d1
        __output__ = out

    # pylint: enable=undefined-variable,unused-variable
    assert eq.graph is not None
    clks = check_clocks(eq.graph)
    self.assertEqual(str(clks.stream_clock(eq.graph.output)), '?b >> (ft)*')
    bn = next(n for n in eq.graph.nodes if n.is_auto())
    plan = clks.buffer_plan(bn)
    assert plan is not None
    self.assertEqual(plan.kind, 'fifo')
    self.assertEqual(plan.size, 1)
    self.assertEqual(plan.ordering, 'moore')

  def test_soundness_and_completeness_regressions(self):
    # `shift_reg(when(c, x), 1)` (`c[t-1]`) must NOT unify with
    # `when(when(P('f(t)*'), c), when(P('f(t)*'), x))` (`c[t]`).
    def make_shifted_mismatch(*, extended: bool):
      def prog():
        c = Stream.on_base([True, False, True, False], name='c')
        x = counter(1)
        if extended:
          with_clock(x, BASE_CLOCK_EXPR)
        p1 = shift_reg(when(c, x), stages=1)
        p2 = when(when(P('f(t)*'), c), when(P('f(t)*'), x))
        return p1 + p2

      return prog

    for ext in (False, True):
      with self.assertRaises(ClockError):
        check_clocks(
            build_graph(make_shifted_mismatch(extended=ext), optimize=False)
        )

    # Matching shifted selector `when(shift_reg(c, 1), shift_reg(x, 1))` DOES
    # unify with `shift_reg(when(c, x), 1)`.
    def shifted_match_ok():
      c = Stream.on_base([True, False, True, False], name='c')
      x = counter(1)
      with_clock(x, BASE_CLOCK_EXPR)
      p1 = shift_reg(when(c, x), stages=1)
      p2 = when(shift_reg(c, stages=1), shift_reg(x, stages=1))
      return p1 + p2

    check_clocks(build_graph(shifted_match_ok, optimize=False))

    # Deferred `when(~c, x)` unwraps under `_ExtendedClockSolver`.
    def deferred_not_when_prog():
      x = counter(1)
      c = Stream.on_base([True, False, True, False], name='c')
      with_clock(x, BASE_CLOCK_EXPR)
      a = when(c, x)
      b_not = when(~c, x)
      check_partition(BASE_CLOCK_EXPR, clk(a), clk(b_not))
      return b_not + whennot(c, x)

    check_clocks(build_graph(deferred_not_when_prog, optimize=False))

    # Reset-scoped `shift_reg` must not unify with unreset `shift_reg`.
    def reset_shift_mismatch():
      rst = Stream.on_base([False, True, False, False], name='rst')
      x = counter(1)
      with_clock(x, BASE_CLOCK_EXPR)
      with reset(rst):
        a = shift_reg(x, stages=1)
      b_sr = shift_reg(x, stages=1)
      return a + b_sr

    with self.assertRaises(ClockError):
      check_clocks(build_graph(reset_shift_mismatch, optimize=False))

    # `auto()` reset scope must match its periodic clocks.
    def buf_outside_reset_bad():
      rst = Stream.on_base([False, True, False, False], name='rst')
      x = counter(1)
      with reset(rst):
        a = when(P('(tf)*'), x)
        b_t = when(P('(ft)*'), x)
      return auto(a, to=clk(b_t))

    with self.assertRaisesRegex(ClockError, 'reset scope'):
      check_clocks(build_graph(buf_outside_reset_bad, optimize=False))

    def buf_inside_reset_bad():
      rst = Stream.on_base([False, True, False, False], name='rst')
      x = counter(1)
      a = when(P('(tf)*'), x)
      b_t = when(P('(ft)*'), x)
      with reset(rst):
        return auto(a, to=clk(b_t))

    with self.assertRaisesRegex(ClockError, 'reset scope'):
      check_clocks(build_graph(buf_inside_reset_bad, optimize=False))

    def base_to_reset_delay_ok():
      rst = Stream.on_base([False, True, False, False], name='rst')
      x = counter(1)
      with reset(rst):
        return auto(x, delay=1)

    g_rst_d = build_graph(base_to_reset_delay_ok, optimize=False)
    clks_rst_d = check_clocks(g_rst_d)
    bn_rst_d = next(n for n in g_rst_d.nodes if n.is_auto())
    self.assertEqual(clks_rst_d.buffer_plan(bn_rst_d).kind, 'shift_reg')

    # `buffer(w >> clock(flag), delay=1)` sizes as `shift_reg(stages=1)`.
    def periodic_flag_delay_ok():
      x = when(P('(tf)*'), counter(1))
      flag = x > 0
      sub = when(flag, x)
      return auto(sub, delay=1)

    g_pflag = build_graph(periodic_flag_delay_ok, optimize=False)
    clks_pflag = check_clocks(g_pflag)
    bn_pflag = next(n for n in g_pflag.nodes if n.is_auto())
    self.assertEqual(clks_pflag.buffer_plan(bn_pflag).kind, 'shift_reg')
    self.assertEqual(clks_pflag.buffer_plan(bn_pflag).stages, 1)

    # `parent.is_prefix_of(parent.on(step))` for `fk(t)*`.
    parent_c = Clock(steps=(PeriodicStep(delay(1)),))
    child_c = parent_c.on(ClockSymStep('c', 1))
    self.assertTrue(parent_c.is_prefix_of(child_c))

    # Reset-scoped fused periodic clocks survive `lower_resets`.
    def reset_fused_periodic_ok():
      r = Stream.on_base([False, False, True, False, False], name='r')
      x = counter(1)
      with_clock(x, BASE_CLOCK_EXPR)
      with reset(r):
        a = when(P('(tf)*'), when(P('(tf)*'), x))
        y = fby(0, a)
      return y

    g_rf = build_graph(reset_fused_periodic_ok, optimize=False)
    clks_rf = check_clocks(g_rf)
    check_clocks(lower_resets(g_rf, clks_rf))

    # Symmetric `are_equal_modulo_laws`, fused `RIGHT_DRAIN` exclusivity,
    # fused periodic `is_partition`, `f(t)* >> X` vs `t(f)*`, and Enum split.
    ctx = ClockContext()
    m = VarRef(uid=100, name='m', is_user=True)
    s = VarRef(uid=101, name='s', is_user=True)
    s_load = ClockSymStep('load', 200)
    s_in = ClockSymStep('in', 201)
    ctx.add_exclusive(DepSpine((m, s_load)), DepSpine((m, s_in)))
    ctx.solve_equations([(
        DepSpine((m, s_in)),
        DepSpine((s, PeriodicStep(P('(tf)*')))),
        None,
    )])
    fused_a = make_spine((s, PeriodicStep(P('(tf3)*'))))
    fused_b = make_spine((m, s_in, PeriodicStep(P('(tf)*'))))
    self.assertTrue(ctx.are_equal_modulo_laws(fused_b, fused_a))
    self.assertTrue(ctx.are_equal_modulo_laws(fused_a, fused_b))
    self.assertTrue(ctx.are_exclusive(DepSpine((m, s_load)), fused_a))
    self.assertTrue(
        ctx.are_exclusive(
            make_spine((PeriodicStep(delay(1)), s_load)),
            DepSpine((PeriodicStep(P('t(f)*')),)),
        )
    )
    self.assertTrue(
        ctx.is_partition(
            DepSpine((PeriodicStep(delay(3)),)),
            (
                make_spine((PeriodicStep(delay(3)), PeriodicStep(P('(tf)*')))),
                make_spine((PeriodicStep(delay(3)), PeriodicStep(P('(ft)*')))),
            ),
        )
    )
    self.assertTrue(
        ctx.is_partition(
            DepSpine((PeriodicStep(P('(tf)*')),)),
            (
                DepSpine((PeriodicStep(P('(tf3)*')),)),
                DepSpine((PeriodicStep(P('(f2tf)*')),)),
            ),
        )
    )
    ctx_dup = ctx.clone()
    self.assertEqual(ctx_dup.bindings, ctx.bindings)

    # Exhaustive `enum.Enum` partition without a default arm.
    def enum_partition_prog():
      mode = Stream.on_base([_Mode.A, _Mode.B, _Mode.C], name='mode')
      x = counter(1)
      check_partition(
          BASE_CLOCK_EXPR,
          clock(mode, _Mode.A),
          clock(mode, _Mode.B),
          clock(mode, _Mode.C),
      )
      return when(mode, x, values=_Mode.A)

    check_clocks(build_graph(enum_partition_prog, optimize=False))

    # Non-right-cancellation of periodic words + P2c/P2d completeness.
    ctx_nr = ClockContext()
    v1 = VarRef(uid=301, name='v1', is_user=True)
    v2 = VarRef(uid=302, name='v2', is_user=True)
    ctx_nr.solve_equations([
        (
            DepSpine((v1, PeriodicStep(P('(tf)*')))),
            DepSpine((v2, PeriodicStep(P('(tf)*')))),
            None,
        ),
        (DepSpine((v1,)), DepSpine((PeriodicStep(P('(ttf)*')),)), None),
        (DepSpine((v2,)), DepSpine((PeriodicStep(P('(tft)*')),)), None),
    ])
    self.assertEqual(
        ctx_nr.apply(DepSpine((v1, PeriodicStep(P('(tf)*'))))),
        ctx_nr.apply(DepSpine((v2, PeriodicStep(P('(tf)*'))))),
    )
    ctx_p2c = ClockContext()
    v3 = VarRef(uid=303, name='v3', is_user=True)
    ctx_p2c.solve_equations([(
        make_spine((PeriodicStep(delay(1)), v3, PeriodicStep(P('(tf)*')))),
        DepSpine((PeriodicStep(P('f(tf3)*')),)),
        None,
    )])
    self.assertEqual(
        ctx_p2c.apply(
            make_spine((PeriodicStep(delay(1)), v3, PeriodicStep(P('(tf)*'))))
        ),
        DepSpine((PeriodicStep(P('f(tf3)*')),)),
    )
    ctx_p2d = ClockContext()
    vm = VarRef(uid=304, name='vm', is_user=True)
    vs = VarRef(uid=305, name='vs', is_user=True)
    sc = ClockSymStep('c', 306)
    ctx_p2d.solve_equations([(
        make_spine((PeriodicStep(delay(1)), vm, sc)),
        make_spine((PeriodicStep(delay(2)), vs)),
        None,
    )])
    self.assertEqual(
        ctx_p2d.apply(make_spine((PeriodicStep(delay(1)), vm, sc))),
        ctx_p2d.apply(make_spine((PeriodicStep(delay(2)), vs))),
    )

    # Scoped defaults, `buffer(to=..., delay=...)` rejection,
    # polymorphic static `buffer(Stream([1, 2]), delay=1, ordering='moore')`,
    # pure Moore cycle without `fby`, and edge-order-independent Phase 2a.
    def scoped_reset_match_prog():
      r = Stream.on_base([False, True, False, False], name='r')
      c = Stream.on_base([True, False, True, False], name='c')
      with reset(r):
        with match(c) as m_h:
          with case(True):
            cnt = counter(1)
            m_h.out = auto(cnt)
          with case(False):
            m_h.out = 0
      return m_h.out

    check_clocks(build_graph(scoped_reset_match_prog, optimize=False))

    with self.assertRaisesRegex(ValueError, 'either to= or delay='):
      build_graph(lambda: auto(counter(1), to=delay(1), delay=1))

    g_stat_m = build_graph(
        lambda: auto(Stream([1, 2]), delay=1, ordering='moore'),
        optimize=False,
    )
    clks_sm = check_clocks(g_stat_m)
    bn_sm = next(n for n in g_stat_m.nodes if n.is_auto())
    self.assertEqual(clks_sm.buffer_plan(bn_sm).kind, 'shift_reg')

    def pure_moore_cycle_no_fby():
      m_s = merge(  # pylint: disable=undefined-variable
          P('(tf)*'), Stream(1), lambda: b_cyc
      )
      b_cyc = auto(when(P('(tf)*'), m_s), to=P('(ft)*'), name='b_cyc')
      return b_cyc

    g_pmc = build_graph(pure_moore_cycle_no_fby, optimize=False)
    clks_pmc = check_clocks(g_pmc)
    check_causality(g_pmc, clocks=clks_pmc)

    # Edge-order-independent Phase 2a: `(t2f2)*` and `(ft)*` both fit
    # `max_size=1` regardless of argument order.
    for rev in (False, True):
      def order_prog(flip=rev):
        x = counter(1)
        a = when(P('(t2f2)*'), x)
        b_s = when(P('(ft)*'), x)
        ba = auto(a, max_size=1)
        bb = auto(b_s, max_size=1)
        return (bb + ba) if flip else (ba + bb)

      check_clocks(build_graph(order_prog, optimize=False))

    # Shifted concrete named static clocks `(ft)*` vs `f(t)* >> (tf)*`.
    def shifted_named_static_prog():
      p1 = Stream.periodic([], [False, True], name='p1')
      p2 = Stream.periodic([], [True, False], name='p2')
      x = counter(1)
      a = when(p1, x)
      b_sr = shift_reg(when(p2, x), stages=1)
      return auto(a, to=clk(b_sr))

    g_sns = build_graph(shifted_named_static_prog, optimize=False)
    clks_sns = check_clocks(g_sns)
    bn_sns = next(n for n in g_sns.nodes if n.is_auto())
    self.assertEqual(clks_sns.buffer_plan(bn_sns).kind, 'wire')

    # `clock(c) >> b` preserves `clock(c)` prefix in materialized `Clock`.
    def left_steps_prefix_prog():
      bv = ClockVar('bv')
      c = Stream.on_base([True, False, True, False], name='c')
      s_in = Stream(name='s_in', clock=clock(c) >> bv)
      return s_in

    g_lsp = build_graph(left_steps_prefix_prog, optimize=False)
    clks_lsp = check_clocks(g_lsp)
    self.assertEqual(
        str(clks_lsp.stream_clock(g_lsp.output)), 'clock(c) >> ?bv'
    )

  def test_mealy_base_control_cycle_and_shifted_unification(self):
    # Mealy `auto()` with instantaneous `base_clock` selector feedback
    # (`c -> b -> cur -> c`) is rejected by `check_causality`.
    def mealy_ctrl_cycle():
      x = with_clock(Stream(), lambda: clock(c) >> P('(ttf)*'))  # pylint: disable=undefined-variable
      b = auto(x, to=lambda: clock(c) >> P('(tft)*'), ordering='mealy')  # pylint: disable=undefined-variable
      cur = current(Stream(True), b, 0)
      c = cur == 0
      return cur

    g_mc = build_graph(mealy_ctrl_cycle, optimize=False)
    clks_mc = check_clocks(g_mc)
    with self.assertRaises(CausalityError):
      check_causality(g_mc, clocks=clks_mc)

    # Phase 2 unshifts `delay_offset` cleanly for `buffer(shift_reg(when(c, x),
    # 2))` and reconvergent joins with shifted inputs.
    def shifted_reconvergent_prog():
      c = Stream.on_base([True, False, True, True], name='c')
      x = Stream.on_base([1, 2, 3, 4], name='x')
      y = Stream.on_base([10, 20, 30, 40], name='y')
      b1 = auto(when(c, x))
      b2 = auto(shift_reg(when(c, y), stages=2))
      single = auto(shift_reg(when(c, x), stages=2))
      return (b1 + b2, single)

    g_sr = build_graph(shifted_reconvergent_prog, optimize=False)
    clks_sr = check_clocks(g_sr)
    self.assertEqual(
        str(clks_sr.stream_clock(g_sr.output[0])), 'f2(t)* >> clock(c)'
    )
    self.assertEqual(
        str(clks_sr.stream_clock(g_sr.output[1])), 'f2(t)* >> clock(c)'
    )

    # Left-shift stripping/peeling preserves `ctx.apply(lhs) == ctx.apply(rhs)`
    # and rejects non-causal `delay_offset < k`.
    c_s = Stream([True, False], name='c')
    c_d0 = ClockStep(
        selector=c_s, values=frozenset({(True, True)}), is_boolean=True
    )
    c_d2 = ClockStep(
        selector=c_s,
        values=frozenset({(True, True)}),
        is_boolean=True,
        delay_offset=2,
    )
    c_d3 = ClockStep(
        selector=c_s,
        values=frozenset({(True, True)}),
        is_boolean=True,
        delay_offset=3,
    )
    ctx_sh = ClockContext()
    v_a = VarRef(uid=401, name='a', is_user=True)
    v_b = VarRef(uid=402, name='b', is_user=True)
    v_c = VarRef(uid=403, name='c', is_user=True)
    v_d = VarRef(uid=404, name='d', is_user=True)
    eqs = [
        (
            make_spine((PeriodicStep(delay(2)), v_a.with_delay_offset(2))),
            make_spine((PeriodicStep(delay(2)), c_d2)),
            None,
        ),
        (
            make_spine((PeriodicStep(delay(2)), v_b.with_delay_offset(2))),
            make_spine((PeriodicStep(delay(3)), c_d3)),
            None,
        ),
        (
            make_spine((
                PeriodicStep(delay(3)),
                v_c.with_delay_offset(3),
                c_d3,
            )),
            make_spine((PeriodicStep(delay(2)), v_d.with_delay_offset(2))),
            None,
        ),
    ]
    ctx_sh.solve_equations(eqs)
    for lhs, rhs, _ in eqs:
      self.assertEqual(ctx_sh.apply(lhs), ctx_sh.apply(rhs))
    self.assertEqual(ctx_sh.apply(DepSpine((v_a,))), DepSpine((c_d0,)))

    ctx_bad = ClockContext()
    v_bad = VarRef(uid=405, name='bad', is_user=True)
    with self.assertRaises(ClockSolverError):
      ctx_bad.solve_equations([(
          make_spine((PeriodicStep(delay(2)), v_bad.with_delay_offset(2))),
          make_spine((PeriodicStep(delay(2)), c_d0)),
          None,
      )])
    # Subclocking `f2(t)* >> ?v` (offset 0) accepts `f2(t)* >> c_d0` cleanly.
    ctx_sub = ClockContext()
    v_sub = VarRef(uid=406, name='sub', is_user=True)
    ctx_sub.solve_equations([(
        make_spine((PeriodicStep(delay(2)), v_sub)),
        make_spine((PeriodicStep(delay(2)), c_d0)),
        None,
    )])
    self.assertEqual(ctx_sub.apply(DepSpine((v_sub,))), DepSpine((c_d0,)))

    # Unequal left prefixes `(ttf)*` vs `(tft)*` must not trigger unsound
    # `RIGHT_DRAIN` (even though `left_unify` gives `x1_p == x2_p == (tf)*`).
    ctx_lu = ClockContext()
    vu1 = VarRef(uid=410, name='u1', is_user=True)
    vu2 = VarRef(uid=411, name='u2', is_user=True)
    with self.assertRaises(ClockSolverError):
      ctx_lu.solve_equations([(
          make_spine((PeriodicStep(P('(ttf)*')), vu1, c_d0)),
          make_spine((
              PeriodicStep(P('(tft)*')),
              vu2,
              PeriodicStep(P('(tf)*')),
          )),
          None,
      )])

    # Deep 1500-variable chain does not hit `RecursionError` in `apply`.
    ctx_deep = ClockContext()
    deep_vars = [VarRef(uid=1000 + i, name=f'v{i}') for i in range(1500)]
    deep_eqs = [
        (DepSpine((deep_vars[i],)), DepSpine((deep_vars[i + 1],)), None)
        for i in range(1499)
    ]
    deep_eqs.append((DepSpine((deep_vars[-1],)), BASE_SPINE, None))
    ctx_deep.solve_equations(deep_eqs)
    self.assertEqual(ctx_deep.apply(DepSpine((deep_vars[0],))), BASE_SPINE)

    # Non-right-cancellation of `VarRef` (`?p >> ?v == ?q >> ?v` and
    # `(ttf)* >> ?v == (tft)* >> ?v`).
    ctx_vrc = ClockContext()
    vp = VarRef(uid=501, name='p', is_user=True)
    vq = VarRef(uid=502, name='q', is_user=True)
    vv = VarRef(uid=503, name='v', is_user=True)
    ctx_vrc.solve_equations([
        (DepSpine((vp, vv)), DepSpine((vq, vv)), None),
        (DepSpine((vp,)), DepSpine((PeriodicStep(P('(ttf)*')),)), None),
        (DepSpine((vq,)), DepSpine((PeriodicStep(P('(tft)*')),)), None),
        (DepSpine((vv,)), DepSpine((PeriodicStep(P('(tf)*')),)), None),
    ])
    self.assertEqual(
        ctx_vrc.apply(DepSpine((vp, vv))), ctx_vrc.apply(DepSpine((vq, vv)))
    )
    ctx_same = ClockContext()
    vsame = VarRef(uid=504, name='vs', is_user=True)
    ctx_same.solve_equations([(
        DepSpine((PeriodicStep(P('(ttf)*')), vsame)),
        DepSpine((PeriodicStep(P('(tft)*')), vsame)),
        None,
    )])
    self.assertEqual(
        ctx_same.apply(DepSpine((PeriodicStep(P('(ttf)*')), vsame))),
        ctx_same.apply(DepSpine((PeriodicStep(P('(tft)*')), vsame))),
    )

  def test_prover_shifted_unifiers_phase2_resets_and_negative_checks(self):
    # Shifted and `(tf)*`-prefixed StreamUnifier equational/exclusivity checks
    # + soundness check rejecting mismatched `delay_offset=0` under `f2`.
    c_s = Stream([True, False], name='c')
    c_d0 = ClockStep(
        selector=c_s, values=frozenset({(True, True)}), is_boolean=True
    )
    c_d2 = ClockStep(
        selector=c_s,
        values=frozenset({(True, True)}),
        is_boolean=True,
        delay_offset=2,
    )
    ctx_u = ClockContext()
    vm = VarRef(uid=601, name='m', is_user=True)
    vs = VarRef(uid=602, name='s', is_user=True)
    ctx_u.solve_equations([(
        DepSpine((vm, c_d0)),
        DepSpine((vs, PeriodicStep(P('(tf)*')))),
        None,
    )])
    b_var = ctx_u.unifiers[0].base_var
    isup, ssup = ctx_u.unifiers[0].lhs_sup, ctx_u.unifiers[0].rhs_sup
    # Shifted `f2 >> ...` with matching `delay_offset=2` is equal & exclusive.
    sh_lhs = make_spine((PeriodicStep(delay(2)), b_var, isup, c_d2))
    sh_rhs = make_spine(
        (PeriodicStep(delay(2)), b_var, ssup, PeriodicStep(P('(tf)*')))
    )
    sh_bad = make_spine((PeriodicStep(delay(2)), b_var, isup, c_d0))
    self.assertTrue(ctx_u.are_equal_modulo_laws(sh_lhs, sh_rhs))
    self.assertFalse(ctx_u.are_equal_modulo_laws(sh_bad, sh_rhs))
    self.assertTrue(
        ctx_u.are_exclusive(
            sh_lhs,
            make_spine(
                (PeriodicStep(delay(2)), b_var, ssup, PeriodicStep(P('(ft)*')))
            ),
        )
    )
    self.assertTrue(
        ctx_u.is_partition(
            make_spine((PeriodicStep(delay(2)), b_var, ssup)),
            (
                sh_lhs,
                make_spine((
                    PeriodicStep(delay(2)),
                    b_var,
                    ssup,
                    PeriodicStep(P('(ft)*')),
                )),
            ),
        )
    )

    # `(tf)*`-prefixed unifier exclusivity falls through to Rule 5 cleanly.
    ctx_pf = ClockContext()
    vm2 = VarRef(uid=610, name='m2', is_user=True)
    vs2 = VarRef(uid=611, name='s2', is_user=True)
    s_in2 = ClockSymStep('in2', 612)
    s_ld2 = ClockSymStep('ld2', 613)
    ctx_pf.add_exclusive(
        make_spine((PeriodicStep(P('(tf)*')), vm2, s_ld2)),
        make_spine((PeriodicStep(P('(tf)*')), vm2, s_in2)),
    )
    ctx_pf.solve_equations([(
        make_spine((PeriodicStep(P('(tf)*')), vm2, s_in2)),
        make_spine((PeriodicStep(P('(tf)*')), vs2, PeriodicStep(P('(tf)*')))),
        None,
    )])
    self.assertTrue(
        ctx_pf.are_exclusive(
            make_spine((PeriodicStep(P('(tf)*')), vm2, s_ld2)),
            make_spine(
                (PeriodicStep(P('(tf)*')), vs2, PeriodicStep(P('(tf)*')))
            ),
        )
    )

    # Reset-scoped `buffer(when(c, x), delay=2)` and `buffer(x, ordering=moore)`
    # inside `with reset(r):` succeed cleanly.
    def reset_scoped_bufs():
      r = Stream.on_base([False, True, False, False], name='r')
      c = Stream.on_base([True, False, True, True], name='c')
      x = counter(1)
      with reset(r):
        b_del = auto(when(c, x), delay=2)
        b_moore = auto(x, ordering='moore')
      return (b_del, b_moore)

    g_rb = build_graph(reset_scoped_bufs, optimize=False)
    clks_rb = check_clocks(g_rb)
    b_nodes = [n for n in g_rb.nodes if n.is_auto()]
    self.assertLen(b_nodes, 2)
    self.assertEqual(clks_rb.buffer_plan(b_nodes[0]).kind, 'shift_reg')
    self.assertEqual(clks_rb.buffer_plan(b_nodes[1]).kind, 'shift_reg')

    # Multi-var `with_clock` (`p >> q1`, `p >> q2`) resolves LCP via P3.
    def multivar_with_clock_prog():
      p, q1, q2 = ClockVar('p'), ClockVar('q1'), ClockVar('q2')
      a = Stream.on_base([True, False, True, True], name='a')
      b = Stream.on_base([True, True, False, True], name='b')
      x = counter(1)
      w1 = with_clock(when(when(a, b), when(a, x)), p >> q1)
      w2 = with_clock(whennot(when(a, b), when(a, x)), p >> q2)
      return (w1, w2)

    g_mv = build_graph(multivar_with_clock_prog, optimize=False)
    clks_mv = check_clocks(g_mv)
    self.assertEqual(
        str(clks_mv.stream_clock(g_mv.output[0])), 'clock(a) >> clock(b)'
    )
    self.assertEqual(
        str(clks_mv.stream_clock(g_mv.output[1])), 'clock(a) >> clock(~b)'
    )

    # Phase 2a two-tier deferral: reconvergent target cluster waits for
    # upstream cluster even when the target also has an earlier direct edge.
    def reconvergent_phase2a():
      c = Stream.on_base([True, False, True, True], name='c')
      on_c = when(c, counter(1))
      e1 = when(P('(tf)*'), on_c)
      e2 = when(P('(ft)*'), on_c)
      # Create a cluster B with an earlier direct edge from `e1`, plus an
      # upstream cluster A from `e2` feeding into B.
      b_direct = auto(e1)
      a_up = auto(e2)
      b_from_a = auto(a_up)
      return b_direct + b_from_a

    check_clocks(build_graph(reconvergent_phase2a, optimize=False))

    # `_ClockAnalyzer` unifies `shift_reg(unbound_x, 2) + shift_reg(when(c, y),
    # 2)` without needing `_ExtendedClockSolver`.
    def classic_shift_unify():
      c = Stream.on_base([True, False, True, True], name='c')
      x = Stream(name='unbound_x')
      y = counter(1)
      return shift_reg(x, stages=2) + shift_reg(when(c, y), stages=2)

    g_csu = build_graph(classic_shift_unify, optimize=False)
    clks_csu = check_clocks(g_csu)
    x_s = g_csu.resolve_named_streams(('unbound_x',))['unbound_x']
    self.assertEqual(str(clks_csu.stream_clock(x_s)), 'clock(c)')

    # Concrete 3-arg buffer with polymorphic static predicate on mismatched
    # clock raises `ClockError` under `_ExtendedClockSolver`.
    def bad_poly_pred_concrete_buf():
      c = Stream.on_base([True, False, True, False], name='c')
      x = with_clock(when(c, counter(1)), clock(c))
      p_in = Stream([True, False])
      p_out = Stream([False, True])
      # `x` is on `clock(c)`, forcing `p_in` to `clock(c)`, while `p_out` stays
      # on `base` (mismatched with `node_clk`).
      return buffer(when(p_in, x), p_in, p_out, size=1)

    with self.assertRaises(ClockError):
      check_clocks(build_graph(bad_poly_pred_concrete_buf, optimize=False))

    # `node_activity_clocks` and `_common_clock` preserve `Clock.left_steps`.
    @psyre_node('sub_left')
    def left_steps_node(inp):
      return inp + 1

    def left_steps_prog():
      bv = ClockVar('bv')
      c = Stream.on_base([True, False, True, True], name='c')
      s_in = Stream(name='s_in', clock=clock(c) >> bv)
      return left_steps_node(s_in)

    g_ls = build_graph(left_steps_prog, optimize=False)
    clks_ls = check_clocks(g_ls)
    add_nd = g_ls.producer(g_ls.output)
    assert add_nd is not None
    act_clks = clks_ls.node_activity_clocks(add_nd)
    self.assertEqual(act_clks[-1], clks_ls.node_clock(add_nd))
    sig = clks_ls.node_signature(g_ls.node_scopes[0])
    self.assertEqual(str(sig.base_clock), 'clock(c) >> ?bv')

    # Negative constraint & sizing checks: `check_clock`, `check_partition`,
    # `max_size`, rate mismatch, non-causal arrival.
    with self.assertRaises(ClockError):
      check_clocks(
          build_graph(
              lambda: check_clock(when(P('(tf)*'), counter(1)), P('(ft)*')),
              optimize=False,
          )
      )
    with self.assertRaises(ClockError):
      def bad_part():
        x = counter(1)
        check_partition(BASE_CLOCK_EXPR, P('(tf3)*'), P('(ftf2)*'))
        return x

      check_clocks(build_graph(bad_part, optimize=False))
    with self.assertRaisesRegex(ClockError, 'max_size'):
      check_clocks(
          build_graph(
              lambda: auto(
                  when(P('(t2f2)*'), counter(1)),
                  to=P('(f2t2)*'),
                  max_size=1,
              ),
              optimize=False,
          )
      )
    with self.assertRaisesRegex(ClockError, 'asymptotic rates'):
      check_clocks(
          build_graph(
              lambda: auto(when(P('(tf)*'), counter(1)), to=P('(tff)*')),
              optimize=False,
          )
      )
    with self.assertRaisesRegex(ClockError, 'Non-causal'):
      check_clocks(
          build_graph(
              lambda: auto(when(P('(ft)*'), counter(1)), to=P('(tf)*')),
              optimize=False,
          )
      )

  def test_review_regressions(self):
    # 1. Polymorphic static reset (`with reset(False):`) on `ClockVar` streams.
    def poly_static_reset_prog():
      b = ClockVar('b')
      b2 = ClockVar('b2')
      b3 = ClockVar('b3')
      x = Stream(name='x', clock=b)
      c = Stream.on_base([True, False, True, False], name='c')
      x_left = Stream(name='x_left', clock=clock(c) >> b2)
      x_shift = Stream(name='x_shift', clock=delay(1) >> b3)
      with reset(False):
        y1 = fby(0, x)
        y2 = fby(0, when(P('(tf)*'), x))
        y3 = fby(0, x_left)
        y4 = fby(0, x_shift)
      return y1, y2, y3, y4

    g_pr = build_graph(poly_static_reset_prog, optimize=False)
    clks_pr = check_clocks(g_pr)
    self.assertEqual(str(clks_pr.stream_clock(g_pr.output[0])), '?b')
    self.assertEqual(str(clks_pr.stream_clock(g_pr.output[1])), '?b >> (tf)*')
    self.assertEqual(
        str(clks_pr.stream_clock(g_pr.output[2])), 'clock(c) >> ?b2'
    )
    self.assertEqual(str(clks_pr.stream_clock(g_pr.output[3])), 'f(t)* >> ?b3')

    # 2. Structural `_ClockAnalyzer._decompose` preserves `_LeftShiftTerm`
    #    prefix alignment when unifying a free stream with `shift_reg(when)`.
    def free_stream_shift_reg_prog():
      c = Stream.on_base([True, False, True, True], name='c')
      x = Stream.on_base([10, 20, 30, 40], name='x')
      free_s = Stream(name='free_s')
      sr = shift_reg(when(c, x), stages=1)
      return sr + free_s, free_s

    g_fs = build_graph(free_stream_shift_reg_prog, optimize=False)
    clks_fs = check_clocks(g_fs)
    fs_clk = clks_fs.stream_clock(g_fs.output[1])
    self.assertEqual(str(fs_clk), 'f(t)* >> clock(c)')
    self.assertEqual(fs_clk.left_shift, 1)
    self.assertEqual(fs_clk.steps[0].delay_offset, 1)

    # 3. Deferred shifts wait for Pass 2/3 (`scoped_defaults`) so inner
    #    `ClockStep`s receive the full `+delay` offset.
    def scoped_default_delay_prog():
      r = Stream.on_base([False, False, False, False], name='r')
      c = Stream.on_base([True, False, True, True], name='c')
      d = Stream.on_base([True, True, False, True], name='d')
      r_sub = when(c, r)
      with reset(r_sub):
        cnt = counter(1)
      w = when(when(c, d), cnt)
      b1 = auto(cnt, delay=1, name='b1')
      b2 = auto(w, delay=1, name='b2')
      return b1, b2

    g_sd = build_graph(scoped_default_delay_prog, optimize=False)
    clks_sd = check_clocks(g_sd)
    b1_clk = clks_sd.stream_clock(g_sd.output[0])
    b2_clk = clks_sd.stream_clock(g_sd.output[1])
    self.assertEqual(str(b1_clk), 'f(t)* >> clock(c)')
    self.assertEqual(b1_clk.left_shift, 1)
    self.assertEqual(b1_clk.steps[0].delay_offset, 1)
    self.assertEqual(str(b2_clk), 'f(t)* >> clock(c) >> clock(d)')
    self.assertEqual(b2_clk.left_shift, 1)
    self.assertEqual([st.delay_offset for st in b2_clk.steps], [1, 1])
    buf_nodes_sd = [n for n in g_sd.nodes if n.is_auto()]
    self.assertLen(buf_nodes_sd, 2)
    for bn in buf_nodes_sd:
      self.assertEqual(clks_sd.buffer_plan(bn).kind, 'shift_reg')
      self.assertEqual(clks_sd.buffer_plan(bn).stages, 1)

    # 4. `_edge_in_info` shifts upstream cluster bases by `+k` without double-
    #    shifting on reconvergent joins with `shift_reg(when(c, x), stages=1)`.
    def cluster_shift_reconverge_prog():
      c = Stream.on_base([True, False, True, True], name='c')
      x = Stream.on_base([10, 20, 30, 40], name='x')
      sr1 = shift_reg(auto(when(c, x)), stages=1)
      sr2 = shift_reg(when(c, x), stages=1)
      j = auto(sr1) + auto(sr2)
      return j, sr1

    g_cs = build_graph(cluster_shift_reconverge_prog, optimize=False)
    clks_cs = check_clocks(g_cs)
    for out_s in g_cs.output:
      cs_clk = clks_cs.stream_clock(out_s)
      self.assertEqual(str(cs_clk), 'f(t)* >> clock(c)')
      self.assertEqual(cs_clk.left_shift, 1)
      self.assertEqual(cs_clk.steps[0].delay_offset, 1)

    # 5. `step_selector_stream` propagates `curr_clk`'s reset scope onto
    #    synthesized `shift_reg` selectors during `lower_resets`.
    def reset_scoped_shift_prog():
      rst = Stream.on_base([False, False, True, False, False], name='rst')
      c = Stream.on_base([True, True, True, True, False], name='c')
      x = Stream.on_base([10, 20, 30, 40, 50], name='x')
      p = Stream([1, 2])
      with reset(rst):
        sr = shift_reg(when(c, x), stages=1)
        out = sr + p
        acc = fby(0, sr)
      return out, acc

    g_rs = build_graph(reset_scoped_shift_prog, optimize=False)
    clks_rs = check_clocks(g_rs)
    low_rs = lower_resets(g_rs, clks_rs)
    out_rs, acc_rs = Scheduler.run_graph(low_rs, horizon=5)
    self.assertEqual(out_rs, [Absent, 11, Absent, 32, 42])
    self.assertEqual(acc_rs, [Absent, 0, Absent, 0, 30])

    # 6. `lower_resets` lowers polymorphic `ClockVar` clocks (including left
    #    prefixes and `@psyre_node` scopes) without `AssertionError`.
    @psyre_node('poly_box')
    def poly_box(s):
      with reset(False):
        return fby(0, when(P('(tf)*'), s)) + Stream([1, 2])

    def poly_lower_prog():
      b = ClockVar('b')
      x = Stream(name='x', clock=b)
      y = when(P('(tf)*'), x)
      z = poly_box(x)
      w = when(P('(tf)*'), Stream(name='xl', clock=delay(1) >> b))
      return y, z, w

    g_pl = build_graph(poly_lower_prog, optimize=False)
    clks_pl = check_clocks(g_pl)
    low_pl = lower_resets(g_pl, clks_pl)
    self.assertTrue(low_pl.is_resets_lowered_for(Timing.SYNC))
    self.assertTrue(
        any(n.op == 'static_stream' for n in low_pl.nodes)
    )
    clks_low_pl = check_clocks(low_pl)
    self.assertIs(lower_resets(low_pl, clks_low_pl), low_pl)
    # Also verify `Scheduler.run` under `Timing.SYNC` succeeds end-to-end.
    Scheduler.run(poly_lower_prog, horizon=4, timing=Timing.SYNC)

    # 7. `ClockStep._to_clock_expr` preserves `delay_offset` without double-
    #    shifting in `_eval_clock_expr` (`P('f(tf)*')` and `delay(1)`).
    def roundtrip_delay_offset_prog():
      c = Stream.on_base([True, False, True, True], name='c')
      x = Stream.on_base([10, 20, 30, 40], name='x')
      c_tf = when(P('(tf)*'), c, name='c_tf')
      src_tf = when(c_tf, when(P('(tf)*'), x))
      step_c = ClockStep(
          c,
          frozenset({(True, True)}),
          negated=False,
          is_boolean=True,
          delay_offset=1,
      )
      clk_periodic = Clock(steps=(PeriodicStep(P('f(tf)*')), step_c))
      clk_shifted = Clock(left_shift=1, steps=(step_c,))
      self.assertEqual(
          as_clock_expr(clk_periodic).format_expr(),
          '(ft)* >> clock(shift_reg(c, 1))',
      )
      sr = shift_reg(when(c, x), stages=1)
      check_clock(sr, clk_shifted)
      b_rt = auto(src_tf, to=clk_periodic)
      check_clock(b_rt, clk_periodic)
      return sr, b_rt

    g_rt = build_graph(roundtrip_delay_offset_prog, optimize=False)
    clks_rt = check_clocks(g_rt)
    sr_rt_clk = clks_rt.stream_clock(g_rt.output[0])
    self.assertEqual(str(sr_rt_clk), 'f(t)* >> clock(c)')
    self.assertEqual(sr_rt_clk.left_shift, 1)
    self.assertEqual(sr_rt_clk.steps[0].delay_offset, 1)
    b_rt_clk = clks_rt.stream_clock(g_rt.output[1])
    self.assertEqual(str(b_rt_clk), '(ft)* >> clock(shift_reg(c, 1))')
    self.assertEqual(b_rt_clk.steps[1].delay_offset, 1)

  def test_left_steps_activity_clocks_and_common_clock(self):
    """`node_activity_clocks` and `_common_clock` preserve `left_steps`."""

    @psyre_node('same_left')
    def same_left(s):
      a = when(P('(tf)*'), s)
      b = a + a
      return b

    @psyre_node('diff_left')
    def diff_left(s1, s2):
      return when(P('(tf)*'), s1), when(P('(tf)*'), s2)

    def prog():
      bv = ClockVar('bv')
      c = Stream.on_base([True, False, True, True], name='c')
      d = Stream.on_base([True, True, False, True], name='d')
      x = Stream(name='x', clock=clock(c) >> bv)
      y = Stream(name='y', clock=clock(d) >> bv)
      return same_left(x), diff_left(x, y)

    g = build_graph(prog, optimize=False)
    clks = check_clocks(g)
    out_same = g.output[0]
    add_node = g.producer(out_same)
    self.assertIsNotNone(add_node)
    act = clks.node_activity_clocks(add_node)
    self.assertEqual(act[-1], clks.node_clock(add_node))
    self.assertEqual(str(act[0]), 'clock(c) >> ?bv')
    self.assertEqual(str(act[-1]), 'clock(c) >> ?bv >> (tf)*')

    same_scope = next(sc for sc in g.node_scopes if sc.name == 'same_left')
    diff_scope = next(sc for sc in g.node_scopes if sc.name == 'diff_left')
    same_common = clks._common_clock(g.scope_nodes(same_scope, recursive=True))  # pylint: disable=protected-access
    diff_common = clks._common_clock(g.scope_nodes(diff_scope, recursive=True))  # pylint: disable=protected-access
    self.assertEqual(str(same_common), 'clock(c) >> ?bv')
    self.assertEqual(diff_common, BASE_CLOCK)

  def test_phase2_cyclic_scc_and_post_grounding_shift_refresh(self):
    """Phase 2a SCC solving and `_refresh_pending_shifts` after grounding."""

    # 1. Valid two-cluster cycle broken by `fby` with `(tf)*` / `(ft)*`.
    def cyclic_tf_ft():
      x = when(P('(tf)*'), Stream.on_base([1, 2, 3, 4, 5, 6], name='x'))
      y = when(P('(ft)*'), Stream.on_base([10, 20, 30, 40, 50, 60], name='y'))
      with reset(False):
        c1 = auto(x) + auto(fby(0, lambda: c2))
        c2 = auto(y) + auto(c1)
      return c1, c2

    g_tf = build_graph(cyclic_tf_ft, optimize=False)
    clks_tf = check_clocks(g_tf)
    self.assertEqual(str(clks_tf.stream_clock(g_tf.output[0])), '(ft)*')
    self.assertEqual(str(clks_tf.stream_clock(g_tf.output[1])), '(ft)*')

    # 2. Valid two-cluster cycle with non-shift-equivalent equal-rate words
    #    `(ttff)*` and `(tftf)*` (= `(tf)*`).
    def cyclic_ttff_tftf():
      x = when(
          P('(ttff)*'),
          Stream.on_base([1, 2, 3, 4, 5, 6, 7, 8], name='x'),
      )
      y = when(
          P('(tftf)*'),
          Stream.on_base([10, 20, 30, 40, 50, 60, 70, 80], name='y'),
      )
      with reset(False):
        c1 = auto(x) + auto(fby(0, lambda: c2))
        c2 = auto(y) + auto(c1)
      return c1, c2

    g_tt = build_graph(cyclic_ttff_tftf, optimize=False)
    clks_tt = check_clocks(g_tt)
    self.assertEqual(str(clks_tt.stream_clock(g_tt.output[0])), '(tf)*')
    self.assertEqual(str(clks_tt.stream_clock(g_tt.output[1])), '(tf)*')

    # 3. Dependent-prefixed two-cluster cycle avoids spurious `shift_reg(d, 1)`.
    def cyclic_dep_tf_ft():
      d = Stream.on_base([True, False, True, True, False, True], name='d')
      x = when(
          P('(tf)*'),
          when(d, Stream.on_base([1, 2, 3, 4, 5, 6], name='x')),
      )
      y = when(
          P('(ft)*'),
          when(d, Stream.on_base([10, 20, 30, 40, 50, 60], name='y')),
      )
      with reset(False):
        c1 = auto(x) + auto(fby(0, lambda: c2))
        c2 = auto(y) + auto(c1)
      return c1, c2

    g_dep = build_graph(cyclic_dep_tf_ft, optimize=False)
    clks_dep = check_clocks(g_dep)
    self.assertEqual(
        str(clks_dep.stream_clock(g_dep.output[0])), 'clock(d) >> (ft)*'
    )
    self.assertEqual(
        str(clks_dep.stream_clock(g_dep.output[1])), 'clock(d) >> (ft)*'
    )

    # 4. Free dynamic input grounded via `current` refreshes downstream
    #    `shift_reg` `ClockStep.delay_offset` (including chained `shift_reg`).
    def grounded_current_shift_reg():
      c = Stream.on_base([True, False, True, True], name='c')
      u = Stream(name='u')
      b = when(c, Stream.on_base([True, True, True, True], name='b'))
      with reset(False):
        cur = current(b, u, 0)
      sr1 = shift_reg(u, stages=1)
      sr2 = shift_reg(sr1, stages=2)
      return cur, sr1, sr2

    g_sr = build_graph(grounded_current_shift_reg, optimize=False)
    clks_sr = check_clocks(g_sr)
    sr1_clk = clks_sr.stream_clock(g_sr.output[1])
    sr2_clk = clks_sr.stream_clock(g_sr.output[2])
    self.assertEqual(sr1_clk.left_shift, 1)
    self.assertEqual(sr1_clk.steps[0].delay_offset, 1)
    self.assertEqual(sr2_clk.left_shift, 3)
    self.assertEqual(sr2_clk.steps[0].delay_offset, 3)

    # 5. `lower_resets` on `ClockVar` + `clock_eq` + `assume_exclusive` produces
    #    a graph whose `check_clocks(lowered)` and second `lower_resets` pass.
    def poly_constraints_prog():
      bv = ClockVar('bv')
      c = Stream.on_base([True, False, True, False], name='c')
      d = Stream.on_base([False, True, False, True], name='d')
      assume_exclusive(bv >> clock(c), bv >> clock(d))
      x = Stream(name='x')
      clock_eq(clk(x), delay(1) >> bv)
      with reset(False):
        y = fby(0, when(P('(tf)*'), x)) + Stream([1, 2])
      return y

    g_pc = build_graph(poly_constraints_prog, optimize=False)
    clks_pc = check_clocks(g_pc)
    low_pc = lower_resets(g_pc, clks_pc)
    clks_low_pc = check_clocks(low_pc)
    self.assertIs(lower_resets(low_pc, clks_low_pc), low_pc)

    # Also verify `lower_resets` preserves a unified `ClockVar` inside
    # `assume_exclusive` when re-running `check_clocks(lowered)`.
    def bound_poly_excl_prog():
      bv = ClockVar('bv')
      clock_eq(bv, P('(tf)*'))
      c = when(P('(tf)*'), Stream.on_base([True, False, True, False], name='c'))
      d = when(P('(tf)*'), Stream.on_base([False, True, False, True], name='d'))
      assume_exclusive(bv >> clock(c), bv >> clock(d))
      x = Stream(name='x', clock=bv)
      with reset(False):
        y = fby(0, x) + Stream([1, 2])
      return y

    g_be = build_graph(bound_poly_excl_prog, optimize=False)
    clks_be = check_clocks(g_be)
    low_be = lower_resets(g_be, clks_be)
    clks_low_be = check_clocks(low_be)
    self.assertIs(lower_resets(low_be, clks_low_be), low_be)

  def test_review_and_ultra_review_regressions(self):
    # 1. `delay(k) >> b` / `delay(k) >> clk(...)` shift & unshift cleanly
    #    (both `ClockVar` and `clk(when(...))`, plus P2d soundness S2-1a and
    #    subclocking on `fk(t)*` S2-1b).
    def delay_var_and_clk_ref():
      c = Stream.on_base([True, False, True, False], name='c')
      x = Stream.on_base([1, 2, 3, 4], name='x')
      w = when(c, x)
      sr = shift_reg(w, stages=1)
      b1 = ClockVar('b1')
      b2 = ClockVar('b2')
      clock_eq(b1, clock(c))
      check_clock(sr, delay(1) >> b1)
      check_clock(sr, delay(1) >> clk(w))
      clock_eq(delay(1) >> b2, clk(sr))
      u = Stream(name='u', clock=b2)
      check_clock(u, clock(c))
      # S2-1b: subclocking a shifted stream does not shift its sub-selector.
      s = shift_reg(x, stages=2)
      d = s > 0
      y = when(d, s)
      v_sub = ClockVar('v_sub')
      clock_eq(clk(s) >> v_sub, clk(y))
      return sr, u, y

    g_dly = build_graph(delay_var_and_clk_ref, optimize=False)
    clks_dly = check_clocks(g_dly)
    self.assertEqual(str(clks_dly.stream_clock(g_dly.output[1])), 'clock(c)')

    # S2-1a: P2d `delay(2) >> v1 == (tf)* >> v2` + `v1 == (tf)* >> clock(d)`.
    ctx_p2d = ClockContext()
    d_s = Stream([True, False], name='d')
    d_step = ClockStep(
        selector=d_s, values=frozenset({(True, True)}), is_boolean=True
    )
    v1 = VarRef(uid=901, name='v1', is_user=True)
    v2 = VarRef(uid=902, name='v2', is_user=True)
    lhs_p2d = make_spine((PeriodicStep(delay(2)), v1.with_delay_offset(2)))
    rhs_p2d = make_spine((PeriodicStep(P('(tf)*')), v2))
    ctx_p2d.solve_equations([
        (lhs_p2d, rhs_p2d, None),
        (DepSpine((v1,)), make_spine((PeriodicStep(P('(tf)*')), d_step)), None),
    ])
    self.assertEqual(ctx_p2d.apply(lhs_p2d), ctx_p2d.apply(rhs_p2d))
    self.assertEqual(ctx_p2d.apply(rhs_p2d).parts[-1].delay_offset, 2)

    # S2-1d: reset-scoped `shift_reg` with deferred selector binding.
    def reset_deferred_sr():
      r = Stream.on_base([False, False, True, False], name='r')
      c = Stream.on_base([True, False, True, True], name='c')
      x = Stream(name='x')
      with reset(r):
        sr = shift_reg(x, stages=2)
      clock_eq(clk(x), clock(c))
      return sr

    g_rsr = build_graph(reset_deferred_sr, optimize=False)
    clks_rsr = check_clocks(g_rsr)
    sr_clk = clks_rsr.stream_clock(g_rsr.output)
    self.assertEqual(sr_clk.steps[1].delay_offset, 2)

    # 2. `Clock.relative_steps` fuses adjacent `PeriodicStep`s and computes
    #    periodic quotients even with `reset_scope` + `selector`.
    p_sel = Stream([True, False], name='p_sel')
    q_sel = Stream([True, False, False, False], name='q_sel')
    c_p1 = Clock(
        steps=(PeriodicStep(P('(tf)*'), reset_scope=(7,), selector=p_sel),)
    )
    c_p2 = Clock(
        steps=(PeriodicStep(P('(tfff)*'), reset_scope=(7,), selector=q_sel),)
    )
    self.assertEqual(
        c_p1.relative_steps(c_p2),
        (PeriodicStep(P('(tf)*'), reset_scope=(7,)),),
    )
    c_fused = Clock(
        steps=(
            PeriodicStep(P('(tf)*'), reset_scope=(7,), selector=p_sel),
            PeriodicStep(P('(tf)*'), reset_scope=(7,), selector=q_sel),
        )
    )
    self.assertEqual(c_fused.relative_steps(c_p2), ())
    self.assertEqual(
        Clock.polymorphic(0).relative_steps(
            Clock(steps=(PeriodicStep(P('(f)*')),))
        ),
        (PeriodicStep(P('(f)*')),),
    )

    # 3. `_ClockAnalyzer`: `shift_reg` on never-active periodic subclock
    #    absorbs `(f)*`; `(f)*` never unsafely links distinct vars;
    #    `_LeftShiftTerm` does not swap left/right; `_term_from_steps`
    #    preserves `delay_offset`.
    def false_sr_prog():
      x = Stream.on_base([1, 2, 3], name='x')
      never_x = when(P('f(t)*'), when(P('t(f)*'), x))
      return shift_reg(never_x, stages=1) + never_x

    g_fsr = build_graph(false_sr_prog, optimize=False)
    self.assertTrue(check_clocks(g_fsr).stream_clock(g_fsr.output).is_never)

    def never_no_link_prog():
      c = Stream.on_base([True, False, True, False], name='c')
      x = Stream(name='x')
      y = Stream(name='y')
      a = when(P('f(t)*'), when(P('t(f)*'), x))
      b = when(P('f2(t)*'), when(P('t2(f)*'), y))
      u1 = x + fby(0, Stream(1))
      u2 = y + when(c, Stream(1))
      return a + b, u1, u2

    check_clocks(build_graph(never_no_link_prog, optimize=False))

    def left_right_swap_bad():
      c = Stream.on_base([True, False, True, False], name='c')
      x = Stream(name='x')
      y = shift_reg(x, stages=2)
      z = when(P('f2(t)*'), when(c, Stream(1)))
      return y + z

    with self.assertRaises(ClockError):
      check_clocks(build_graph(left_right_swap_bad, optimize=False))

    def shifted_term_from_steps():
      c = Stream.on_base([True, False, True, False], name='c')
      u = Stream.on_base([1, 2, 3, 4], name='u')
      x = Stream(name='x')
      s1 = shift_reg(when(c, u), stages=3)
      t1 = when(Stream(True), shift_reg(s1, stages=2))
      t2 = shift_reg(x, stages=2)
      return t1 + t2

    check_clocks(build_graph(shifted_term_from_steps, optimize=False))

    # 4. `lower_resets` raises `ClockError` (not `AttributeError`) on
    #    `ClockSym`.
    def sym_reset_prog():
      s_sym = ClockSym('sym')
      r = Stream.on_base([False, True, False, False], name='r')
      x = Stream(name='x', clock=s_sym)
      with reset(r):
        y = fby(0, x)
      return y

    g_sym = build_graph(sym_reset_prog, optimize=False)
    clks_sym = check_clocks(g_sym)
    with self.assertRaises(ClockError):
      lower_resets(g_sym, clks_sym)

    # 5. `split_spine` & `_peel_static_tail` preserve reset-scope separation.
    c_d2 = dataclasses.replace(d_step, delay_offset=2)
    c_d3 = dataclasses.replace(d_step, delay_offset=3)
    with self.assertRaises(ClockSolverError):
      analyze_dep_edge(
          make_spine((
              PeriodicStep(delay(2), reset_scope=(99,)),
              c_d2,
              PeriodicStep(P('(tf)*'), reset_scope=(99,)),
          )),
          make_spine((
              PeriodicStep(delay(3), reset_scope=()),
              c_d3,
              PeriodicStep(P('(ft)*'), reset_scope=(99,)),
          )),
          node_reset_scope=(99,),
      )

    # 6. Phase 2 per-SCC chaining, polymorphic static reconvergence, and
    #    order-independent / unreset `shift_reg` reset scopes.
    def chained_dep_buffers():
      x = Stream.on_base([1, 2, 3, 4], name='x')
      b1 = auto(shift_reg(x, stages=2), ordering='moore')
      d = b1 > 0
      b2 = auto(when(d, b1))
      return b2

    g_ch = build_graph(chained_dep_buffers, optimize=False)
    clks_ch = check_clocks(g_ch)
    self.assertEqual(
        clks_ch.buffer_plan(g_ch.producer(g_ch.output)).kind, 'wire'
    )

    def poly_reconvergent_buf():
      c = Stream.on_base([True, False, True, False], name='c')
      x = when(c, Stream.on_base([1, 2, 3, 4], name='x'))
      return auto(x) + auto(Stream(1))

    check_clocks(build_graph(poly_reconvergent_buf, optimize=False))

    def unreset_sr_into_reset_buf():
      u = Stream.on_base([1, 2, 3, 4], name='u')
      r = Stream.on_base([False, True, False, False], name='r')
      x_sr = shift_reg(u, stages=2)
      with reset(r):
        b = auto(x_sr)
      return b

    g_ur = build_graph(unreset_sr_into_reset_buf, optimize=False)
    clks_ur = check_clocks(g_ur)
    self.assertEqual(
        clks_ur.buffer_plan(g_ur.producer(g_ur.output)).kind, 'wire'
    )

    # 7. P3 anchor cap (S2-5): `p >> a >> q1 == s >> a >> b` & `a >> a >> b`.
    ctx_p3 = ClockContext()
    p_v = VarRef(uid=910, name='p', is_user=True)
    q1_v = VarRef(uid=911, name='q1', is_user=True)
    q2_v = VarRef(uid=912, name='q2', is_user=True)
    sym_s = ClockSymStep('s', 920)
    sym_a = ClockSymStep('a', 921)
    sym_b = ClockSymStep('b', 922)
    sym_d = ClockSymStep('d', 923)
    ctx_p3.solve_equations([
        (DepSpine((p_v, sym_a, q1_v)), DepSpine((sym_s, sym_a, sym_b)), None),
        (DepSpine((p_v, sym_a, q2_v)), DepSpine((sym_s, sym_a, sym_d)), None),
    ])
    self.assertEqual(ctx_p3.apply(DepSpine((p_v,))), DepSpine((sym_s,)))
    self.assertEqual(ctx_p3.apply(DepSpine((q1_v,))), DepSpine((sym_b,)))
    self.assertEqual(ctx_p3.apply(DepSpine((q2_v,))), DepSpine((sym_d,)))

    ctx_p3b = ClockContext()
    sym_c = ClockSymStep('c', 924)
    ctx_p3b.solve_equations([
        (DepSpine((p_v, sym_a, q1_v)), DepSpine((sym_a, sym_a, sym_b)), None),
        (DepSpine((p_v, sym_c, q2_v)), DepSpine((sym_a, sym_c, sym_d)), None),
    ])
    self.assertEqual(ctx_p3b.apply(DepSpine((p_v,))), DepSpine((sym_a,)))

    # 8. `_prove_exclusive` Rule 1 strips `min(k1, k2)` instead of rejecting.
    ctx_ex = ClockContext()
    ctx_ex.add_exclusive(
        DepSpine((sym_c,)), make_spine((PeriodicStep(delay(1)), sym_d))
    )
    self.assertTrue(
        ctx_ex.are_exclusive(
            make_spine((PeriodicStep(delay(2)), sym_c)),
            make_spine((PeriodicStep(delay(3)), sym_d)),
        )
    )

    # 9. `_eval_clock_expr` reset scope (9a), `Clock._to_clock_expr` round-trip
    #    (9b), comparison selector unwrap (9c), secondary free `VarRef` (11a),
    #    and polymorphic `shift_left` canonicalization (11b).
    def eval_expr_regressions():
      r = Stream.on_base([False, False, True, False], name='r')
      c = Stream.on_base([True, False, True, True], name='c')
      s = Stream.on_base([1, 2, 1, 2], name='s')
      x = Stream.on_base([10, 20, 30, 40], name='x')
      with reset(r):
        y_r = shift_reg(when(c, x), stages=2)
        check_clock(y_r, delay(2) >> clock(c))
      cond = s == 1
      y_eq = when(cond, x)
      check_clock(y_eq, clock(cond))
      a_v, b_v = ClockVar('a'), ClockVar('b')
      z_poly = Stream(name='z_poly', clock=a_v >> b_v)
      return y_r, y_eq, z_poly

    g_ev = build_graph(eval_expr_regressions, optimize=False)
    clks_ev = check_clocks(g_ev)
    self.assertEqual(str(clks_ev.stream_clock(g_ev.output[2])), '?a >> ?b')
    c_poly_l = Clock(
        var='?a', left_steps=(PeriodicStep(P('(tf)*')), d_step)
    ).shift_left(2)
    c_poly_r = Clock(
        var='?a',
        left_steps=(
            PeriodicStep(P('ff(tf)*')),
            dataclasses.replace(d_step, delay_offset=2),
        ),
    )
    self.assertEqual(c_poly_l, c_poly_r)

    # 10. `optimize_graph` does not pollute unnamed `PeriodicStep` with a
    #     forwarded alias name (P0 #7), and `lower_resets` grounds `buffer(to=)`
    #     `ClockVar`s (P1 #12).
    def opt_forwarded_name_prog():
      p = Stream([True, False])
      q = Stream([True, False])
      y = when(p, counter()) + when(q, counter())
      z = when(True, p, name='my_z')
      return y, z

    g_opt = build_graph(opt_forwarded_name_prog, optimize=True)
    check_clocks(g_opt)

    def lowered_buf_to_var_prog():
      c = Stream.on_base([True, False, True, False], name='c')
      a_v = ClockVar('a')
      clock_eq(a_v, clock(c))
      return auto(Stream([1, 2, 3]), to=a_v)

    g_bt = build_graph(lowered_buf_to_var_prog, optimize=False)
    low_bt = lower_resets(g_bt, check_clocks(g_bt))
    check_clocks(low_bt)

    # 11. Snapshot-6 review regressions:
    #   (a) KAHN `lower_resets` treats fused vs unfused reset-scoped periodic
    #       clocks on `current` as equal (`relative_steps == ()`).
    def kahn_unfused_current_prog():
      r = Stream.on_base([False, False, True, False], name='r')
      x = Stream.on_base([1, 2, 3, 4], name='x')
      with reset(r):
        p1 = Stream(P('(tf)*'))
        p2 = with_clock(Stream(P('(tf)*')), P('(tf)*'))
        nested = when(p2, when(p1, x))
        b = when(P('(tfff)*'), Stream(True))
        return current(b, nested, 0)

    g_kc = build_graph(
        kahn_unfused_current_prog, timing=Timing.ASYNC, optimize=False
    )
    check_clocks(lower_resets(g_kc, check_clocks(g_kc)))

    #   (b) Phase 2 incorporates buffer edges whose outputs were unified with
    #       shifted (`f(t)* >> ?b1`) or refined (`?b1 >> (tf)*`) cluster vars.
    def shifted_target_buf_prog():
      x = Stream.on_base([1, 2, 3, 4], name='x')
      y = shift_reg(x, stages=2)
      b1 = auto(x)
      b2 = auto(y)
      return shift_reg(b1, stages=1) + b2

    g_st = build_graph(shifted_target_buf_prog, optimize=False)
    clks_st = check_clocks(g_st)
    self.assertEqual(str(clks_st.stream_clock(g_st.output)), 'f2(t)*')

    def refined_target_buf_prog():
      x = Stream.on_base([1, 2, 3, 4], name='x')
      y = when(P('(ft)*'), x)
      b1 = auto(x)
      b2 = auto(y)
      return when(P('(tf)*'), b1) + b2

    g_rt = build_graph(refined_target_buf_prog, optimize=False)
    clks_rt = check_clocks(g_rt)
    self.assertEqual(str(clks_rt.stream_clock(g_rt.output)), '(ft)*')

    #   (c) Phase 2b preserves `reset_scope=rst` on left-shift `delay(k)`.
    def reset_phase2_moore_prog():
      r = Stream.on_base([False, False, True, False], name='r')
      x = Stream.on_base([1, 2, 3, 4], name='x')
      with reset(r):
        ev = when(P('(tf)*'), x)
        b = auto(ev, ordering='moore')
        return b + shift_reg(ev, stages=1)

    g_rm = build_graph(reset_phase2_moore_prog, optimize=False)
    check_clocks(g_rm)

    # 16. Snapshot-10 review fixes:
    #   (a) Nested `shift_reg` crossing reset boundaries chains per-scope
    #       selector shifts cleanly during `lower_resets`.
    def nested_reset_shift_prog():
      r = Stream.on_base([False, False, True, False, False, False], name='r')
      c = Stream.on_base([True, False, True, True, False, True], name='c')
      x = Stream.on_base([10, 20, 30, 40, 50, 60], name='x')
      inner_sr = shift_reg(when(c, x), stages=1)
      with reset(r):
        outer_sr = shift_reg(inner_sr, stages=1)
        return fby(0, outer_sr)

    g_nrs = build_graph(nested_reset_shift_prog, optimize=False)
    clks_nrs = check_clocks(g_nrs)
    low_nrs = lower_resets(g_nrs, clks_nrs)
    check_clocks(low_nrs)

    def mid_shift_sel_prog():
      r = Stream.on_base([False, False, True, False, False, False], name='r')
      x = Stream.on_base([10, 20, 30, 40, 50, 60], name='x')
      with reset(r):
        s1 = shift_reg(x, stages=1)
        c1 = s1 > 15
        s2 = shift_reg(when(c1, s1), stages=1)
        return fby(0, s2)

    g_mss = build_graph(mid_shift_sel_prog, optimize=False)
    clks_mss = check_clocks(g_mss)
    low_mss = lower_resets(g_mss, clks_mss)
    check_clocks(low_mss)

    #   (b) `_ground_clock_expr` shifts `absolute_offset` steps inside a
    #       grounded `ClockVar` under a `delay(k)` prefix.
    def grounded_delay_var_prog():
      bv = ClockVar('bv')
      c = Stream.on_base([True, False, True, False], name='c')
      x = Stream.on_base([1, 2, 3, 4], name='x')
      y = with_clock(shift_reg(when(c, x), stages=1), bv)
      z = auto(y, to=delay(1) >> bv)
      return z

    g_gdv = build_graph(grounded_delay_var_prog, optimize=False)
    clks_gdv = check_clocks(g_gdv)
    low_gdv = lower_resets(g_gdv, clks_gdv)
    clks_low_gdv = check_clocks(low_gdv)
    self.assertEqual(
        str(clks_low_gdv.stream_clock(low_gdv.output)),
        str(clks_gdv.stream_clock(g_gdv.output)),
    )

    #   (c) Reconvergent finite periodic clocks (`period_ones == 0`) infer
    #       matching finite cluster words instead of collapsing to `(f)*`.
    def finite_reconv_prog():
      x = Stream.on_base([1, 2, 3, 4], name='x')
      once_x = when(P('t(f)*'), x)
      b1 = auto(once_x)
      b2 = auto(once_x)
      return when(P('(tf)*'), b1) + b2

    g_fr = build_graph(finite_reconv_prog, optimize=False)
    clks_fr = check_clocks(g_fr)
    self.assertEqual(str(clks_fr.stream_clock(g_fr.output)), 't(f)*')

    #   (d) `_prove_exclusive` does not peel non-delay `PeriodicStep`s to
    #       unsoundly match unprefixed base-clock `assume_exclusive` facts.
    def non_delay_peel_prog():
      a = Stream.on_base([True, False, False, False], name='a')
      b = Stream.on_base([False, True, False, False], name='b')
      assume_exclusive(clock(a), clock(b))
      check_exclusive(P('(tf)*') >> clock(a), P('(tf)*') >> clock(b))
      return a, b

    with self.assertRaises(ClockError):
      check_clocks(build_graph(non_delay_peel_prog, optimize=False))

    # 17. Reset-scoped `P2d` unification across `auto()` + `shift_reg(1)`
    #     (systolic-style skew/deskew under dynamic `reset(rst)`).
    def reset_systolic_skew_prog():
      r = Stream.on_base([False, False, False, False, True, False], name='r')
      r0 = Stream.on_base([1, 2, 3, 4, 5, 6], name='r0')
      r1 = Stream.on_base([10, 20, 30, 40, 50, 60], name='r1')
      c0 = Stream.on_base([1, 1, 1, 1, 1, 1], name='c0')
      c1 = Stream.on_base([2, 2, 2, 2, 2, 2], name='c1')
      with reset(r):
        ri = auto((r0, r1), name='row_skew')
        ci = auto((c0, c1), name='col_skew')
        # 2x2 systolic grid with `shift_reg(1)` inter-PE hops.
        p00_r, p00_c = shift_reg(ri[0], 1), shift_reg(ri[0] * ci[0], 1)
        p01_c = shift_reg(p00_r * ci[1], 1)
        p10_r, p10_c = shift_reg(ri[1], 1), p00_c + ri[1] * shift_reg(ci[0], 1)
        p11_c = p01_c + p10_r * shift_reg(ci[1], 1)
        out = auto((p10_c, p11_c), name='deskew')
      return out[0] + out[1]

    g_sys = build_graph(reset_systolic_skew_prog, optimize=False)
    clks_sys = check_clocks(g_sys)
    plans_sys = {
        n.name: (clks_sys.buffer_plan(n).kind, clks_sys.buffer_plan(n).stages)
        for n in g_sys.nodes
        if n.is_auto()
    }
    self.assertEqual(
        plans_sys,
        {
            'row_skew_0': ('wire', 0),
            'row_skew_1': ('shift_reg', 1),
            'col_skew_0': ('wire', 0),
            'col_skew_1': ('shift_reg', 1),
            'deskew_0': ('shift_reg', 1),
            'deskew_1': ('wire', 0),
        },
    )
    expected_sys = [Absent, Absent, 33, 66, Absent, Absent]
    for timing in (Timing.SYNC, Timing.ASYNC):
      for domain in (Domain.KAHN, Domain.SCOTT):
        with self.subTest(case='reset_systolic_skew', t=timing, d=domain):
          g_m = build_graph(
              reset_systolic_skew_prog,
              timing=timing,
              domain=domain,
              optimize=False,
          )
          c_m = check_clocks(g_m)
          want = (
              expected_sys
              if timing is Timing.SYNC
              else present_values(expected_sys)
          )
          self.assertEqual(
              Scheduler.run_graph(g_m, horizon=6, clocks=c_m), want
          )
          low_m = lower_buffers(g_m, c_m)
          self.assertFalse(any(n.is_auto() for n in low_m.nodes))
          self.assertEqual(
              Scheduler.run_graph(low_m, horizon=6, clocks=check_clocks(low_m)),
              want,
          )

    # 18. Exported `@psyre_node` boolean streams are visible at caller scope
    #     depth as `when()` selectors (including inside non-node `push_prefix`),
    #     while partially-exported and unexported reset-scoped streams still
    #     fail with `Scope extrusion`.
    def exported_selector_prog():
      @psyre_node('inner_pred')
      def inner_pred(x):
        return x > 0

      @psyre_node('outer_pred')
      def outer_pred(x):
        return inner_pred(x)

      x = Stream.on_base([1, -2, 3, -4], name='x')
      pred = outer_pred(x)
      return when(pred, auto(x, name='x_auto'))

    g_exp = build_graph(exported_selector_prog, optimize=False)
    clks_exp = check_clocks(g_exp)
    self.assertEqual(
        Scheduler.run_graph(g_exp, horizon=4, clocks=clks_exp),
        [1, Absent, 3, Absent],
    )

    def prefixed_node_exported_selector():
      b_top = ClockVar('b_top')

      @psyre_node('inner_prefixed')
      def inner_prefixed(x):
        return x > 0

      x = Stream.on_base([1, -2, 3, -4], name='x')
      with push_prefix('blk'):
        pred = inner_prefixed(x)
      clock_eq(b_top, clock(pred))
      return when(pred, x)

    g_pfx = build_graph(prefixed_node_exported_selector, optimize=False)
    self.assertEqual(
        Scheduler.run_graph(g_pfx, horizon=4, clocks=check_clocks(g_pfx)),
        [1, Absent, 3, Absent],
    )

    def partially_exported_bad():
      b_top = ClockVar('b_top')
      ext = with_clock(Stream(name='ext'), b_top)

      @psyre_node('inner_part')
      def inner_part(x):
        return x > 0

      @psyre_node('outer_part')
      def outer_part(x):
        c_local = inner_part(x)
        clock_eq(b_top, clock(c_local))
        return x + 1

      return outer_part(Stream.on_base([1, -2, 3, -4], name='x')), ext

    with self.assertRaisesRegex(ClockError, 'Scope extrusion: stream clock'):
      check_clocks(build_graph(partially_exported_bad, optimize=False))

    def partially_exported_outer_ok():
      @psyre_node('inner_ok')
      def inner_ok(x):
        return x > 0

      @psyre_node('outer_ok')
      def outer_ok(x):
        b_outer = ClockVar('b_outer')
        c_local = inner_ok(x)
        clock_eq(b_outer, clock(c_local))
        return when(c_local, x)

      return outer_ok(Stream.on_base([1, -2, 3, -4], name='x'))

    check_clocks(build_graph(partially_exported_outer_ok, optimize=False))

    def unexported_reset_sr_bad():
      b_top = ClockVar('b_top')
      ext = with_clock(Stream(name='ext'), b_top)

      @psyre_node('rst_scope')
      def rst_scope(x):
        r_loc = x < 0
        with reset(r_loc):
          sr = shift_reg(x, stages=1)
        clock_eq(b_top, clk(sr))
        return x + 1

      return rst_scope(Stream.on_base([1, -2, 3, -4], name='x')), ext

    with self.assertRaisesRegex(
        ClockError, 'Scope extrusion: reset-scoped periodic clock'
    ):
      check_clocks(build_graph(unexported_reset_sr_bad, optimize=False))

    # 19. Reset-scoped P2b / P2c / P2d unification and drain-unifier guards.
    # P2b same-var: matching reset succeeds; mismatched reset raises.
    ctx_p2b_ok = ClockContext()
    vb = VarRef(uid=910, name='vb', is_user=True)
    ctx_p2b_ok.solve_equations([(
        make_spine((PeriodicStep(P('(ttff)*'), reset_scope=(1,)), vb)),
        make_spine((PeriodicStep(P('(tftf)*'), reset_scope=(1,)), vb)),
        None,
    )])
    self.assertEqual(
        ctx_p2b_ok.apply(DepSpine((vb,))).parts[0].reset_scope, (1,)
    )
    for r_rhs in ((2,), ()):
      with self.subTest(case='p2b_reset_mismatch', r_rhs=r_rhs):
        with self.assertRaises(ClockSolverError):
          ClockContext().solve_equations([(
              make_spine((PeriodicStep(P('(ttff)*'), reset_scope=(1,)), vb)),
              make_spine((PeriodicStep(P('(tftf)*'), reset_scope=r_rhs), vb)),
              None,
          )])

    # P2c single-var vs concrete: matching reset peels; mismatch raises.
    vc = VarRef(uid=911, name='vc', is_user=True)
    ctx_p2c_ok = ClockContext()
    ctx_p2c_ok.solve_equations([(
        make_spine((
            PeriodicStep(delay(1), reset_scope=(1,)),
            vc,
            PeriodicStep(P('(tf)*'), reset_scope=(2,)),
        )),
        make_spine((
            PeriodicStep(delay(2), reset_scope=(1,)),
            PeriodicStep(P('(tf)*'), reset_scope=(2,)),
        )),
        None,
    )])
    self.assertEqual(
        ctx_p2c_ok.apply(DepSpine((vc,))),
        make_spine((PeriodicStep(delay(1), reset_scope=(1,)),)),
    )
    for lhs_r, rhs_r in (
        ((1,), (2,)),  # left peel mismatch
        ((1,), ()),
    ):
      with self.subTest(case='p2c_left_mismatch', lhs_r=lhs_r, rhs_r=rhs_r):
        with self.assertRaises(ClockSolverError):
          ClockContext().solve_equations([(
              make_spine((PeriodicStep(delay(1), reset_scope=lhs_r), vc)),
              make_spine((PeriodicStep(delay(2), reset_scope=rhs_r),)),
              None,
          )])
      with self.subTest(case='p2c_right_mismatch', lhs_r=lhs_r, rhs_r=rhs_r):
        with self.assertRaises(ClockSolverError):
          ClockContext().solve_equations([(
              make_spine((vc, PeriodicStep(P('(tf)*'), reset_scope=lhs_r))),
              make_spine((PeriodicStep(P('(tfff)*'), reset_scope=rhs_r),)),
              None,
          )])

    # P2d distinct-var: left/right reset mismatches raise; matching right reset
    # succeeds; Subcase 3 drain unifier rejects reset-scoped clocks.
    u1 = VarRef(uid=912, name='u1', is_user=True)
    u2 = VarRef(uid=913, name='u2', is_user=True)
    for r_rhs in ((2,), ()):
      with self.subTest(case='p2d_left_mismatch', r_rhs=r_rhs):
        with self.assertRaises(ClockSolverError):
          ClockContext().solve_equations([(
              make_spine((PeriodicStep(delay(1), reset_scope=(1,)), u1)),
              make_spine((PeriodicStep(delay(2), reset_scope=r_rhs), u2)),
              None,
          )])
      with self.subTest(case='p2d_right_mismatch', r_rhs=r_rhs):
        with self.assertRaises(ClockSolverError):
          ClockContext().solve_equations([(
              make_spine((u1, PeriodicStep(P('(tf)*'), reset_scope=(1,)))),
              make_spine((u2, PeriodicStep(P('(ft)*'), reset_scope=r_rhs))),
              None,
          )])
    ctx_p2d_rst = ClockContext()
    ctx_p2d_rst.solve_equations([(
        make_spine((u1, PeriodicStep(P('(tff)*'), reset_scope=(2,)))),
        make_spine((u2, PeriodicStep(P('(ft)*'), reset_scope=(2,)))),
        None,
    )])
    self.assertEqual(
        ctx_p2d_rst.apply(DepSpine((u1,))).parts[-1].reset_scope, (2,)
    )
    self.assertEqual(
        ctx_p2d_rst.apply(DepSpine((u2,))).parts[-1].reset_scope, (2,)
    )
    for drain_eq in (
        (
            make_spine((u1, d_step)),
            make_spine((u2, PeriodicStep(P('(tf)*'), reset_scope=(1,)))),
            None,
        ),
        (
            make_spine((u1, PeriodicStep(P('(tf)*'), reset_scope=(1,)))),
            make_spine((u2, d_step)),
            None,
        ),
    ):
      with self.subTest(case='p2d_drain_reset_guard', eq=drain_eq[0]):
        ctx_dr = ClockContext()
        with self.assertRaises(ClockSolverError):
          ctx_dr.solve_equations([drain_eq])
        self.assertEmpty(ctx_dr.unifiers)

  def test_pure_delay_shift_commutation(self):
    # 1. Ungrounded feedback loop mixing `shift_reg(..., 1)` and
    #    `when(delay(1), ...)` + `merge(delay(2), ...)` + `auto()`, plus
    #    `lower_buffers` verification under `_ClockAnalyzer`.
    def prog_base_commute():
      s = fby(1, lambda: s + 1)
      step1 = shift_reg(s, stages=1) + when(delay(1), s)
      step2 = shift_reg(step1, stages=1) + when(delay(1), step1)
      aligned = auto(s) + step2
      lifted = merge(delay(2), aligned, Stream(0))
      return s, step1, step2, lifted

    g_base = build_graph(prog_base_commute, optimize=False)
    clks_base = check_clocks(g_base)
    self.assertEqual(
        [str(clks_base.stream_clock(o)) for o in g_base.output],
        ['base', 'f(t)*', 'f2(t)*', 'base'],
    )
    auto_nodes = [n for n in g_base.nodes if n.is_auto()]
    self.assertLen(auto_nodes, 1)
    self.assertEqual(clks_base.buffer_plan(auto_nodes[0]).kind, 'shift_reg')
    self.assertEqual(clks_base.buffer_plan(auto_nodes[0]).stages, 2)
    low_base = lower_buffers(g_base, clks_base)
    low_clks = check_clocks(low_base)
    self.assertEqual(
        [str(low_clks.stream_clock(o)) for o in low_base.output],
        ['base', 'f(t)*', 'f2(t)*', 'base'],
    )

    # 2. Same commutation pattern driven by a shifted `auto()` input shifts
    #    automatically to `f2(t)*` / `f3(t)*`.
    def prog_shifted_commute():
      src = shift_reg(counter(1), stages=2)
      s = auto(src)
      step1 = shift_reg(s, stages=1) + when(delay(1), s)
      return s, step1

    g_sh = build_graph(prog_shifted_commute, optimize=False)
    clks_sh = check_clocks(g_sh)
    self.assertEqual(
        [str(clks_sh.stream_clock(o)) for o in g_sh.output],
        ['f2(t)*', 'f3(t)*'],
    )

    # 3. Matching reset scope succeeds; mismatched reset scopes reject.
    def prog_reset_commute():
      r = Stream.on_base([False, False, True, False], name='r')
      with reset(r):
        s = fby(1, lambda: s + 1)
        step1 = shift_reg(s, stages=1) + when(delay(1), s)
        return auto(s) + step1

    g_rst = build_graph(prog_reset_commute, optimize=False)
    clks_rst = check_clocks(g_rst)
    self.assertEqual(str(clks_rst.stream_clock(g_rst.output)), 'f(t)*')

    def prog_bad_reset_commute():
      r1 = Stream.on_base([False, True, False, False], name='r1')
      r2 = Stream.on_base([False, False, True, False], name='r2')
      s = fby(1, lambda: s + 1)
      with reset(r1):
        a = shift_reg(s, stages=1)
      with reset(r2):
        b = when(delay(1), s)
      return auto(s), a + b

    with self.assertRaises(ClockError):
      check_clocks(build_graph(prog_bad_reset_commute, optimize=False))

    # 4. Soundness: constraining the commuting internal var to a non-delay
    #    periodic clock (`(tf)*`) or dependent `clock(c)` rejects.
    def prog_bad_periodic():
      s = fby(1, lambda: s + 1)
      step1 = shift_reg(s, stages=1) + when(delay(1), s)
      return auto(s), step1, s + when(P('(tf)*'), counter(1))

    with self.assertRaises(ClockError):
      check_clocks(build_graph(prog_bad_periodic, optimize=False))

    def prog_bad_dependent():
      c = Stream.on_base([True, False, True, False], name='c')
      s = fby(1, lambda: s + 1)
      step1 = shift_reg(s, stages=1) + when(delay(1), s)
      return auto(s), step1, s + when(c, counter(1))

    with self.assertRaises(ClockError):
      check_clocks(build_graph(prog_bad_dependent, optimize=False))

    # 5. Soundness: polymorphic user `ClockVar` never commutes with `shift_reg`.
    def prog_bad_user_var():
      b = ClockVar('b')
      x = Stream(name='x', clock=b)
      return shift_reg(x, stages=1) + when(delay(1), x)

    with self.assertRaises(ClockError):
      check_clocks(build_graph(prog_bad_user_var, optimize=False))

    # 6. Soundness: mismatched total delays reject in both solvers.
    for use_auto in (False, True):
      with self.subTest(case='delay_mismatch', use_auto=use_auto):
        def prog_bad_total(with_auto=use_auto):
          s = fby(1, lambda: s + 1)
          bad = shift_reg(s, stages=1) + when(delay(2), s)
          return (auto(s), bad) if with_auto else bad

        with self.assertRaises(ClockError):
          check_clocks(build_graph(prog_bad_total, optimize=False))

    # 7. Direct `ClockContext`: P2d pure-delay cancellation equates distinct
    #    internal vars without excess delay, and rejects user `ClockVar`s.
    ctx_ok = ClockContext()
    n0 = ctx_ok.fresh_var('n0')
    n1 = ctx_ok.fresh_var('n1')
    ctx_ok.solve_equations([
        (
            make_spine((PeriodicStep(delay(1)), n0.with_delay_offset(1))),
            make_spine((n0, PeriodicStep(delay(1)))),
            None,
        ),
        (
            make_spine((
                PeriodicStep(delay(3)),
                n0.with_delay_offset(3),
                PeriodicStep(delay(3)),
            )),
            make_spine((n1, PeriodicStep(delay(6)))),
            None,
        ),
    ])
    self.assertEqual(
        ctx_ok.apply(DepSpine((n0,))), ctx_ok.apply(DepSpine((n1,)))
    )
    self.assertLen(ctx_ok.apply(DepSpine((n0,))).parts, 1)

    ctx_bad_u = ClockContext()
    v_int = ctx_bad_u.fresh_var('vi')
    v_usr = VarRef(uid=920, name='bu', is_user=True)
    with self.assertRaises(ClockSolverError):
      ctx_bad_u.solve_equations([
          (
              make_spine((PeriodicStep(delay(1)), v_int.with_delay_offset(1))),
              make_spine((v_int, PeriodicStep(delay(1)))),
              None,
          ),
          (
              make_spine((PeriodicStep(delay(1)), v_int.with_delay_offset(1))),
              make_spine((v_usr, PeriodicStep(delay(1)))),
              None,
          ),
      ])


if __name__ == '__main__':
  absltest.main()
