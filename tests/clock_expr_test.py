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
"""Unit tests for `ClockExpr`, constraints, `shift_reg`, and equations."""

import enum
import types
from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest

import psyre
# pylint: disable=g-importing-member,g-multiple-import
from psyre.analysis import CausalityError, check_causality, topological_sort
from psyre.builder import build_graph, requires_clock_analysis
from psyre.clock import (
    BASE_CLOCK,
    Clock,
    ClockError,
    ClockStep,
    _ClockAnalyzer,
    check_clocks,
)
from psyre.clock_expr import (
    BASE_CLOCK_EXPR,
    ClockEqConstraint,
    ClockSym,
    ClockVar,
    ExclusiveConstraint,
    PartitionConstraint,
    PeriodicClockExpr,
    as_clock_expr,
    assume_exclusive,
    check_clock,
    check_exclusive,
    check_partition,
    clk,
    clock,
    clock_eq,
    is_clock_expr_like,
    with_clock,
)
from psyre.clock_lowering import lower_buffers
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
    post,
    pre,
    psyre_node,
    reset,
    shift_reg,
    when,
    whennot,
)
from psyre.equations import psyre_equations
from psyre.match import case, match
from psyre.optimization import eliminate_dead_code
from psyre.periodic_clock import ALWAYS_FALSE, ALWAYS_TRUE, P, delay, every
from psyre.scheduler import Scheduler
from psyre.scott import RuntimeEngine
from psyre.stream import Stream
from psyre.trace import present_values

# pylint: enable=g-importing-member,g-multiple-import


class _Mode(enum.Enum):
  LOAD = 'LOAD'
  RUN = 'RUN'


class ClockExprTest(absltest.TestCase):

  def test_combinators_identity_and_formatting(self):
    # Distinct `ClockVar('b')` calls never accidentally capture each other.
    b1 = ClockVar('b')
    b2 = ClockVar('b')
    self.assertNotEqual(b1, b2)
    self.assertEqual(str(b1), '?b')

    # `ClockSym` and `~ClockSym` share identity with opposite polarity.
    s_fast = ClockSym('fast')
    s_slow = ~s_fast
    self.assertEqual(s_fast.uid, s_slow.uid)
    self.assertNotEqual(s_fast, s_slow)
    self.assertEqual(~s_slow, s_fast)
    self.assertEqual(str(s_fast), 'clock(fast)')
    self.assertEqual(str(s_slow), 'clock(~fast)')

    # Spine chaining drops `base`, absorbs `(f)*`, and fuses adjacent periods.
    spine = delay(3) >> b1 >> P('(tf)*') >> every(2, 1)
    self.assertEqual(str(spine), 'f3(t)* >> ?b >> (f2tf)*')
    self.assertEqual(BASE_CLOCK >> P('(tf)*'), P('(tf)*'))
    self.assertEqual(delay(2) >> BASE_CLOCK, delay(2))
    self.assertEqual(BASE_CLOCK_EXPR >> b1, b1)
    self.assertEqual(b1 >> P('(f)*'), P('(f)*'))

    # Equality/hash symmetry & transitivity across Base/Periodic forms.
    all_true_expr = PeriodicClockExpr(ALWAYS_TRUE)
    self.assertEqual(BASE_CLOCK_EXPR, ALWAYS_TRUE)
    self.assertEqual(ALWAYS_TRUE, BASE_CLOCK_EXPR)
    self.assertEqual(BASE_CLOCK_EXPR, all_true_expr)
    self.assertEqual(all_true_expr, BASE_CLOCK_EXPR)
    self.assertEqual(all_true_expr, ALWAYS_TRUE)
    self.assertEqual(hash(BASE_CLOCK_EXPR), hash(ALWAYS_TRUE))
    self.assertEqual(hash(all_true_expr), hash(ALWAYS_TRUE))
    self.assertEqual(~BASE_CLOCK_EXPR, ALWAYS_FALSE)
    self.assertEqual(clock(BASE_CLOCK_EXPR), BASE_CLOCK_EXPR)
    self.assertEqual(clock(BASE_CLOCK_EXPR, negated=True), ALWAYS_FALSE)
    self.assertEqual(
        clock(PeriodicClockExpr(P('(tf)*'))), PeriodicClockExpr(P('(tf)*'))
    )

    # Concrete stream selectors format identically to `clock.py`.
    c = Stream([True, False], name='c')
    mode = Stream([_Mode.LOAD, _Mode.RUN], name='mode')
    self.assertEqual(str(clock(c)), 'clock(c)')
    self.assertEqual(str(~clock(c)), 'clock(~c)')
    self.assertEqual(clock(mode, values=()), ALWAYS_FALSE)
    self.assertEqual(clock(mode, values=(), negated=True), BASE_CLOCK_EXPR)
    self.assertEqual(str(clock(mode, _Mode.LOAD)), 'clock(mode == _Mode.LOAD)')
    self.assertEqual(
        str(~clock(mode, _Mode.LOAD)), 'clock(mode != _Mode.LOAD)'
    )
    self.assertEqual(
        str(clock(mode, values=(_Mode.LOAD, _Mode.RUN))),
        'clock(mode in {_Mode.LOAD, _Mode.RUN})',
    )
    # `ClockStep._to_clock_expr()` converts to `StreamStepExpr` cleanly.
    step = ClockStep(
        c, frozenset({(True, True)}), negated=False, is_boolean=True
    )
    self.assertEqual(step >> delay(1), clock(c) >> delay(1))
    self.assertEqual(delay(1) >> step, delay(1) >> clock(c))
    self.assertEqual(
        PeriodicClockExpr(P('f(t)*')) >> step, delay(1) >> clock(c)
    )
    # `Stream(BASE_CLOCK_EXPR)` yields constant True; non-periodic `ClockExpr`
    # values are rejected as stream payloads.
    s_base = Stream(BASE_CLOCK_EXPR)
    self.assertTrue(s_base.is_one_periodic)
    self.assertIs(s_base.const_value, True)
    with self.assertRaises(TypeError):
      Stream(ClockVar('b'))

  def test_annotations_constraints_and_clone_preservation(self):
    b = ClockVar('b')
    s_load = ClockSym('load')
    s_in = ClockSym('in')

    def prog():
      x = Stream(name='x', clock=b >> s_load)
      y = with_clock(x + 1, b >> s_load)
      z = check_clock(Stream(name='z'), b >> s_in)
      assume_exclusive(b >> s_load, b >> s_in)
      check_exclusive(clk(y), clk(z))
      check_partition(b, b >> s_load, b >> ~s_load)
      clock_eq(y, x)
      return y, z

    g = build_graph(prog, optimize=False)
    self.assertLen(g.clock_annotations, 3)
    self.assertFalse(g.clock_annotations[0].check_only)
    self.assertTrue(g.clock_annotations[2].check_only)
    self.assertLen(g.clock_constraints, 4)
    self.assertIsInstance(g.clock_constraints[0], ExclusiveConstraint)
    self.assertTrue(g.clock_constraints[0].assumed)
    self.assertIsInstance(g.clock_constraints[1], ExclusiveConstraint)
    self.assertFalse(g.clock_constraints[1].assumed)
    self.assertIsInstance(g.clock_constraints[2], PartitionConstraint)
    self.assertIsInstance(g.clock_constraints[3], ClockEqConstraint)

    # `clone_unfinalized` and `clone_streams` preserve and remap metadata.
    cloned = g.clone_unfinalized()
    self.assertLen(cloned.clock_annotations, 3)
    self.assertLen(cloned.clock_constraints, 4)
    recloned, smap = g.clone_streams()
    self.assertLen(recloned.clock_annotations, 3)
    self.assertIs(
        recloned.clock_annotations[0].stream,
        smap[g.clock_annotations[0].stream.id],
    )

    # `clone_streams(exclude_ids=...)` drops metadata referencing pruned IDs.
    excl_g, _ = g.clone_streams(exclude_ids={g.clock_annotations[0].stream.id})
    self.assertLen(excl_g.clock_annotations, 2)  # `x` dropped; `y`, `z` kept
    self.assertLen(excl_g.clock_constraints, 3)  # `clock_eq(y, x)` dropped

    # `retain_nodes` / DCE prunes dead annotations while keeping live refs.
    def dce_prog():
      c = (counter(0) % 2) == 0
      x = counter(1, name='x')
      dead = with_clock(x + 99, clock(c))
      del dead
      y = auto(x, to=clock(c), name='y')
      return y

    g_opt = build_graph(dce_prog, optimize=True)
    # Dead annotation is pruned; `c` referenced in `y.to` survives DCE.
    self.assertEmpty(g_opt.clock_annotations)
    buf_node = next(n for n in g_opt.nodes if n.is_auto())
    self.assertTrue(g_opt.has_stream(buf_node.kwargs['to'].selector))
    # Uncorrelated `x` (base) -> `clock(c)` raises `ClockError`.
    with self.assertRaises(ClockError):
      check_clocks(g_opt)

    # Thunked reset + `with_clock` resolves inside the proper reset scope.
    def thunk_reset_prog():
      with reset(lambda: r):
        x = with_clock(counter(1, name='x'), P('(tf)*'))
      r = Stream([False, True, False])
      return x

    g_rst = build_graph(thunk_reset_prog, optimize=False)
    self.assertLen(g_rst.clock_annotations, 1)
    self.assertLen(g_rst.clock_annotations[0].resets, 1)
    eliminate_dead_code(g_rst)
    self.assertLen(g_rst.clock_annotations, 1)

  def test_periodic_when_sugar_sync_and_kahn(self):
    def prog():
      x = counter(1)
      return when(P('(tf)*'), x), when(every(4, 3), x)

    s_alt, s_q = Scheduler.run(prog, horizon=8, timing=Timing.SYNC)
    self.assertEqual(s_alt, [1, Absent, 3, Absent, 5, Absent, 7, Absent])
    self.assertEqual(
        s_q, [Absent, Absent, Absent, 4, Absent, Absent, Absent, 8]
    )
    k_alt, k_q = Scheduler.run(
        prog, horizon=8, timing=Timing.ASYNC, clock_calculus=True
    )
    self.assertEqual(k_alt, present_values(s_alt))
    self.assertEqual(k_q, present_values(s_q))

  def test_auto_stage1_pytree_and_validation(self):
    def prog():
      x = counter(1, name='x')
      y = auto(x, delay=2, max_size=2, ordering='moore', name='d_x')
      z = auto(x, to=lambda: delay(1) >> clk(y), name='to_y')
      return y, z

    g = build_graph(prog, optimize=False)
    bufs = [n for n in g.nodes if n.is_auto()]
    self.assertLen(bufs, 2)
    self.assertEqual(bufs[0].kwargs['delay'], 2)
    self.assertEqual(bufs[0].kwargs['max_size'], 2)
    self.assertEqual(bufs[0].kwargs['ordering'], 'moore')
    self.assertEqual(str(bufs[1].kwargs['to']), 'f(t)* >> clk(d_x)')

    # PyTree mapping across tuple, list, dict, NamedTuple, and constant tuples.
    def pytree_prog():
      a = counter(1, name='a')
      b = counter(10, name='b')
      tup = auto((a, b), delay=(1, 2), name='lane')
      dct = auto({'k': a}, delay=1, name='map')
      const_tup = auto((0.0, 1.0), delay=1, name='const_tup')
      return tup, dct, const_tup

    g_pt = build_graph(pytree_prog, optimize=False)
    pt_autos = [n for n in g_pt.nodes if n.is_auto()]
    self.assertEqual(
        [(n.name, n.kwargs.get('delay')) for n in pt_autos],
        [('lane_0', 1), ('lane_1', 2), ('map', 1), ('const_tup', 1)],
    )
    tup_out, dct_out, const_out = Scheduler.run_graph(g_pt, horizon=4)
    self.assertEqual(tup_out[0], [Absent, 1, 2, 3])
    self.assertEqual(tup_out[1], [Absent, Absent, 10, 11])
    self.assertEqual(dct_out['k'], [Absent, 1, 2, 3])
    self.assertEqual(const_out, [Absent, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)])

    # Mismatched PyTree kwarg structure is rejected.
    with self.assertRaisesRegex(ValueError, 'PyTree structure'):
      build_graph(
          lambda: auto((counter(0), counter(1)), delay=(1,)), optimize=False
      )

    # Concrete 3-arg `buffer()` rejects 1-arg / abstract kwargs / invalid modes.
    with self.assertRaises(TypeError):
      build_graph(lambda: buffer(counter(0)))  # pylint: disable=no-value-for-parameter
    with self.assertRaises(TypeError):
      build_graph(lambda: buffer(counter(0), size=2))  # pylint: disable=no-value-for-parameter
    with self.assertRaises(TypeError):
      build_graph(
          lambda: buffer(counter(0), Stream(True), Stream(True), delay=1)  # pylint: disable=unexpected-keyword-arg
      )
    with self.assertRaisesRegex(ValueError, 'buffer ordering'):
      build_graph(
          lambda: buffer(
              counter(0), Stream(True), Stream(True), ordering='auto'
          )
      )
    with self.assertRaisesRegex(ValueError, 'auto ordering'):
      build_graph(lambda: auto(counter(0), ordering='legacy'))

  def test_shift_reg_sync_kahn_reset_and_cycle_breaking(self):
    def basic_prog():
      x = counter(1)
      return shift_reg(x, stages=0), shift_reg(x, stages=2)

    s0, s2 = Scheduler.run(basic_prog, horizon=6, timing=Timing.SYNC)
    self.assertEqual(s0, [1, 2, 3, 4, 5, 6])
    self.assertEqual(s2, [Absent, Absent, 1, 2, 3, 4])
    sc0, sc2 = Scheduler.run(
        basic_prog, horizon=6, timing=Timing.SYNC, domain=Domain.SCOTT
    )
    self.assertEqual((sc0, sc2), (s0, s2))
    k0, k2 = Scheduler.run(basic_prog, horizon=6, timing=Timing.ASYNC)
    self.assertEqual(k0, present_values(s0))
    self.assertEqual(k2, present_values(s2))

    # `shift_reg(stages >= 1)` still requires clock analysis under ASYNC so
    # `clock_calculus=False` cannot bypass shifted-clock checking.
    self.assertTrue(
        requires_clock_analysis(
            build_graph(
                lambda: shift_reg(counter(1), stages=2), optimize=False
            )
        )
    )
    with self.assertRaises(ClockError):
      Scheduler.run(
          basic_prog,
          horizon=6,
          timing=Timing.ASYNC,
          clock_calculus=False,
      )
    # Unscoped stateful consumer on shifted clock raises `ClockError`; wrapped
    # in `with reset(False):`, SYNC and ASYNC agree cleanly.
    with self.assertRaises(ClockError):
      Scheduler.run(
          lambda: fby(0, shift_reg(counter(1), stages=1)),
          horizon=4,
          timing=Timing.ASYNC,
      )

    def scoped_fby_sr():
      with reset(False):
        return fby(0, shift_reg(counter(1), stages=1))

    s_fby = Scheduler.run(scoped_fby_sr, horizon=4, timing=Timing.SYNC)
    k_fby = Scheduler.run(scoped_fby_sr, horizon=4, timing=Timing.ASYNC)
    self.assertEqual(s_fby, [Absent, 0, 1, 2])
    self.assertEqual(k_fby, present_values(s_fby))

    # `ASYNC` consumer when `stages >= horizon` finishes via clean EOF.
    def short_horizon_prog():
      return shift_reg(counter(1), stages=3) + 10

    s_short = Scheduler.run(
        short_horizon_prog, horizon=2, timing=Timing.SYNC
    )
    k_short = Scheduler.run(
        short_horizon_prog, horizon=2, timing=Timing.ASYNC
    )
    self.assertEqual(s_short, [Absent, Absent])
    self.assertEqual(k_short, [])

    # Reset flushes in-flight stages back to `Absent` under SYNC, SCOTT & ASYNC.
    def reset_prog():
      rst = Stream([False, False, False, True, False, False])
      x = counter(10)
      with reset(rst):
        return shift_reg(x, stages=2)

    s_rst = Scheduler.run(reset_prog, horizon=6, timing=Timing.SYNC)
    self.assertEqual(s_rst, [Absent, Absent, 10, Absent, Absent, 13])
    self.assertEqual(
        Scheduler.run(
            reset_prog, horizon=6, timing=Timing.SYNC, domain=Domain.SCOTT
        ),
        s_rst,
    )
    k_rst = Scheduler.run(reset_prog, horizon=6, timing=Timing.ASYNC)
    self.assertEqual(k_rst, present_values(s_rst))

    # `shift_reg(stages >= 1)` breaks instantaneous cycles (also in `match`);
    # ill-clocked bare self-loop is rejected by `check_clocks`, while a
    # well-clocked `merge`-guarded feedback loop has exact SYNC/KAHN parity.
    def cyclic_prog():
      c = Stream([True, False, True, True, False, True])
      with match(c) as m:
        with case(True):
          y = shift_reg(lambda: y, stages=1)
          m.out = y
        with case(False):
          m.out = Stream(0)
      x = fby(1, lambda: x + 1)
      return x, m.out

    g_cyc = build_graph(cyclic_prog, optimize=False)
    check_causality(g_cyc)
    with self.assertRaises(ClockError):
      Scheduler.run(cyclic_prog, horizon=6, timing=Timing.ASYNC)

    def well_clocked_cyclic_sr():
      sel = P('f(t)*')
      x = counter(10)
      y = merge(
          sel,
          shift_reg(lambda: y + 1, stages=1),
          whennot(sel, x),
      )
      return y

    s_wcyc = Scheduler.run(
        well_clocked_cyclic_sr, horizon=6, timing=Timing.SYNC
    )
    k_wcyc = Scheduler.run(
        well_clocked_cyclic_sr, horizon=6, timing=Timing.ASYNC
    )
    self.assertEqual(s_wcyc, [10, 11, 12, 13, 14, 15])
    self.assertEqual(k_wcyc, s_wcyc)

    # `post`-free `shift_reg(stages >= 1)` cycles remain valid even when an
    # unrelated `post` node is present, while `shift_reg` contributes weight `0`
    # to `post`-containing cycles because it emits `Absent` (nothing in KAHN)
    # rather than a present token that `post` can consume.
    def cyclic_with_unrelated_post():
      y = shift_reg(lambda: y, stages=2)
      z = post(counter(0), 1)
      return y, z

    g_cyc_post = build_graph(cyclic_with_unrelated_post, optimize=False)
    check_causality(g_cyc_post)
    self.assertLen(topological_sort(g_cyc_post), len(g_cyc_post.nodes))

    def noncausal_shift_reg_post():
      y = shift_reg(lambda: post(y, 1), stages=2)
      return y

    g_bad_cyc = build_graph(noncausal_shift_reg_post, optimize=False)
    with self.assertRaises(CausalityError):
      check_causality(g_bad_cyc)

    def noncausal_pre_shift_reg_post():
      y = pre(shift_reg(lambda: post(y, 1), stages=1))
      return y

    g_bad_pre_sr_post = build_graph(
        noncausal_pre_shift_reg_post, optimize=False
    )
    with self.assertRaises(CausalityError):
      check_causality(g_bad_pre_sr_post)

    def causal_double_pre_shift_reg_post():
      y = pre(pre(shift_reg(lambda: post(y, 1), stages=1)))
      return y

    g_ok_pre_sr_post = build_graph(
        causal_double_pre_shift_reg_post, optimize=False
    )
    check_causality(g_ok_pre_sr_post)

    # `auto(...)` requires extended clock inference (`_ClockAnalyzer` guard)
    # and raises a clean `RuntimeError` if executed unlowered in Stage 2.
    def auto_prog():
      return auto(counter(1), to=P('(tf)*'))

    g_abs = build_graph(auto_prog, optimize=False)
    self.assertTrue(requires_clock_analysis(g_abs))
    with self.assertRaisesRegex(
        ClockError, r'auto\(\) clock adapter requires extended clock inference'
    ):
      _ClockAnalyzer(g_abs).run()

    eng = RuntimeEngine(
        g_abs.nodes,
        is_standard_reader=lambda _: False,
        timing=Timing.SYNC,
        domain=Domain.KAHN,
    )
    try:
      with self.assertRaises(ExceptionGroup) as eg:
        eng.advance(4)
      self.assertTrue(
          any(
              isinstance(e, RuntimeError)
              and 'must be lowered via lower_buffers' in str(e)
              for e in eg.exception.exceptions
          )
      )
    finally:
      eng.close()

    # Concrete 3-arg `buffer` supports `ordering='moore'` and `'mealy'`.
    def moore_mealy_buf():
      x = counter(1)
      w = Stream([True, True, True, True])
      r_moore = Stream([False, True, True, True])
      r_mealy = Stream([True, False, True, True])
      return (
          buffer(x, w, r_moore, size=1, ordering='moore'),
          buffer(x, w, r_mealy, size=1, ordering='mealy'),
      )

    sm, sy = Scheduler.run(moore_mealy_buf, horizon=4, timing=Timing.SYNC)
    self.assertEqual(sm, [Absent, 1, 2, 3])
    self.assertEqual(sy, [1, Absent, 2, 3])
    self.assertEqual(
        Scheduler.run(
            moore_mealy_buf, horizon=4, timing=Timing.SYNC, domain=Domain.SCOTT
        ),
        (sm, sy),
    )
    km, ky = Scheduler.run(moore_mealy_buf, horizon=4, timing=Timing.ASYNC)
    self.assertEqual(km, present_values(sm))
    self.assertEqual(ky, present_values(sy))

  def test_equations_pep526_clock_annotations(self):
    # pylint: disable=undefined-variable,unused-variable
    b = ClockVar('b')
    with psyre_equations(optimize=False) as eq:

      class _Demo(x=Stream([10, 20, 30, 40])):
        n: int = 2
        y: delay(1) >> clk(z) = x + n
        z: b = x * 2
        w: P('(tf)*') = when(P('(tf)*'), x)
        __output__ = (y, z, w)

    assert eq.graph is not None
    # Non-ClockExpr typing annotations (`n: int`) are ignored; all 3 clock
    # annotations (including forward-referenced `clk(z)`) are resolved.
    self.assertLen(eq.graph.clock_annotations, 3)
    by_name = {
        ann.stream.name.rsplit('/', 1)[-1]: str(ann.expr)
        for ann in eq.graph.clock_annotations
    }
    self.assertEqual(
        by_name,
        {
            'y': 'f(t)* >> clk(z)',
            'z': '?b',
            'w': '(tf)*',
        },
    )
    # Top-level `psyre.clock` stays an unshadowed module; `clock_on` aliases
    # `psyre.clock_expr.clock`.
    self.assertIsInstance(psyre.clock, types.ModuleType)
    self.assertIs(psyre.clock_on, clock)
    self.assertIs(psyre.P, P)
    self.assertIs(psyre.auto, auto)
    self.assertIs(psyre.shift_reg, shift_reg)

    # Class objects (`Clock`, `ClockStep`) are NOT clock expressions.
    self.assertFalse(is_clock_expr_like(Clock))
    self.assertFalse(is_clock_expr_like(ClockStep))
    with self.assertRaises(TypeError):
      as_clock_expr(Clock)
    with self.assertRaises(TypeError):
      build_graph(lambda: auto(counter(0), to=Clock))

    # Ordinary typing annotation `ck: Clock = BASE_CLOCK` inside equations works
    # without being misread as a stream clock annotation.
    with psyre_equations(optimize=False) as eq_cls:

      class _TypedClock(x=Stream([1, 2, 3])):
        ck: Clock = BASE_CLOCK
        y: ck = x + 1
        __output__ = y

    assert eq_cls.graph is not None
    self.assertLen(eq_cls.graph.clock_annotations, 1)
    self.assertEqual(str(eq_cls.graph.clock_annotations[0].expr), 'base')

    # PEP 526 annotations capture `with reset(r):`, accept `BASE_CLOCK` and
    # forward-ref `ClockSym`, and reject clock annotations on non-Streams.
    rst = Stream([False, True, False])
    with psyre_equations(optimize=False) as eq_rst:

      class _WithRst(x=Stream([1, 2, 3])):
        with reset(rst):
          u: clock(sym) = x + 1
          v: BASE_CLOCK = x + 2
        sym = ClockSym('s')
        __output__ = (u, v)

    assert eq_rst.graph is not None
    self.assertLen(eq_rst.graph.clock_annotations, 2)
    self.assertTrue(
        all(len(a.resets) == 1 for a in eq_rst.graph.clock_annotations)
    )
    by_nm = {
        a.stream.name.rsplit('/', 1)[-1]: str(a.expr)
        for a in eq_rst.graph.clock_annotations
    }
    self.assertEqual(by_nm, {'u': 'clock(s)', 'v': 'base'})

    with self.assertRaises(TypeError):
      with psyre_equations(optimize=False):

        class _BadAnn:
          n: P('(tf)*') = 2
          __output__ = Stream(n)

    with self.assertRaises(NameError):
      with psyre_equations(optimize=False):

        class _UnboundAnn(x=Stream([1, 2])):
          typo_y: P('(tf)*')
          __output__ = x

    with psyre_equations(optimize=False) as eq_fwd:

      class _FwdConstraint(x=Stream([1, 2])):
        _ = clock_eq(y, BASE_CLOCK_EXPR)  # pylint: disable=used-before-assignment
        y = x + 1
        __output__ = y

    assert eq_fwd.graph is not None
    self.assertLen(eq_fwd.graph.clock_constraints, 1)
    self.assertIsInstance(eq_fwd.graph.clock_constraints[0], ClockEqConstraint)
    # pylint: enable=undefined-variable,unused-variable

  def test_expr_equality_whitespace_and_buffer_validation(self):
    s = Stream(name='s')
    b = ClockVar(' ?b ')
    self.assertEqual(b.format_expr(), '?b')
    bad_sym: Any = 123
    with self.assertRaises(TypeError):
      ClockSym(bad_sym)
    for expr in (
        BASE_CLOCK_EXPR,
        b,
        ClockSym('c'),
        clk(s),
        clock(s),
        PeriodicClockExpr(P('(tf)*')),
        delay(1) >> b,
    ):
      self.assertEqual(expr, mock.ANY)
      self.assertEqual(mock.ANY, expr)

    def bad_partial_ip():
      x = Stream([1, 2])
      return buffer(x, Stream([True, False]))

    def bad_partial_op():
      x = Stream([1, 2])
      return buffer(x, o_p_stream=Stream([True, False]))

    def bad_to_and_delay():
      x = Stream([1, 2])
      return auto(x, to=P('(ft)*'), delay=1)

    with self.assertRaises(TypeError):
      build_graph(bad_partial_ip, optimize=False)
    with self.assertRaises(TypeError):
      build_graph(bad_partial_op, optimize=False)
    with self.assertRaises(ValueError):
      build_graph(bad_to_and_delay, optimize=False)

  def test_equations_end_to_end_buffer_and_unifier(self):
    # pylint: disable=undefined-variable,unused-variable
    for opt in (False, True):
      with self.subTest(optimize=opt):
        with psyre_equations(optimize=opt, timing=Timing.SYNC) as eq:

          class _Pipeline:
            x = Stream([1, 2, 3, 4, 5, 6], period=[7], name='x')
            even: P('(tf)*') = when(P('(tf)*'), x)
            odd: P('(ft)*') = auto(even, to=P('(ft)*'))
            delayed = shift_reg(odd, stages=1)
            __output__ = delayed

        assert eq.graph is not None
        out_s = Scheduler.run_graph(eq.graph, horizon=6)
        self.assertEqual(out_s, [Absent, Absent, 1, Absent, 3, Absent])

    # Unifier + PEP 526 annotations executed end-to-end under SYNC and ASYNC.
    for t in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(timing=t):
        m, s = ClockVar('m'), ClockVar('s')
        with psyre_equations(optimize=False, timing=t) as eq_u:

          class _Drain:
            u: m = Stream([False, True, False, True], period=[False], name='u')
            d: m = Stream([10, 20, 30, 40], period=[50], name='d')
            u_d = when(u, d)
            _ = clock_eq(clk(u_d), s >> P('(tf)*'))
            with reset(False):
              out: s = current(P('(tf)*'), u_d, 0)
            __output__ = out

        assert eq_u.graph is not None
        res = Scheduler.run_graph(
            eq_u.graph, horizon=6, clocks=check_clocks(eq_u.graph)
        )
        expected = [Absent, 20, 20, Absent, 40, 40]
        self.assertEqual(
            res, expected if t is Timing.SYNC else present_values(expected)
        )
    # pylint: enable=undefined-variable,unused-variable

  def test_concrete_buffer_moore_mealy_error_boundaries(self):
    # Moore simultaneous write+read on empty buffer underflows (`BufferError`).
    def moore_underflow():
      x = counter(1)
      return buffer(x, Stream(True), Stream(True), size=1, ordering='moore')

    # Mealy simultaneous write+read on full buffer (size=1) works, while two
    # consecutive writes without a read overflow (`BufferError`).
    def mealy_overflow():
      x = counter(1)
      return buffer(
          x,
          Stream([True, True]),
          Stream([False, False]),
          size=1,
          ordering='mealy',
      )

    for t in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(timing=t, case='moore_underflow'):
        with self.assertRaises(ExceptionGroup) as eg:
          Scheduler.run(moore_underflow, horizon=2, timing=t)
        self.assertTrue(
            any(isinstance(e, BufferError) for e in eg.exception.exceptions)
        )
      with self.subTest(timing=t, case='mealy_overflow'):
        with self.assertRaises(ExceptionGroup) as eg:
          Scheduler.run(mealy_overflow, horizon=2, timing=t)
        self.assertTrue(
            any(isinstance(e, BufferError) for e in eg.exception.exceptions)
        )

  def test_auto_pytree_naming_and_equations_feedback(self):
    class _Pair(NamedTuple):
      a: Any
      b: Any

    # 1. Unnamed `auto()` gets default name `'auto'` and keeps `@psyre_node`
    #    prefix (`'pe/auto'`).
    def naming_prog():
      @psyre_node('pe')
      def pe(x):
        return auto(x, delay=1)

      x = Stream([1, 2, 3, 4], name='x')
      return auto(x, delay=1), pe(x)

    g_nm = build_graph(naming_prog, optimize=False)
    self.assertEqual(
        [n.name for n in g_nm.nodes if n.is_auto()],
        ['auto', 'pe/auto'],
    )

    # 2. Full PyTree `auto()` across NamedTuple, list, nested dict/tuple,
    #    mixed dynamic/constant leaves, PyTree kwargs, thunks, and `reset(r)`.
    def pytree_prog():
      r = Stream.on_base([False, False, False, True, False, False], name='r')
      x = Stream.on_base([1, 2, 3, 4, 5, 6], name='x')
      y = Stream.on_base([10, 20, 30, 40, 50, 60], name='y')
      with reset(r):
        ev_x = when(P('(tf)*'), x)
        ev_y = when(P('(tf)*'), y)
        pair_out = auto(
            _Pair(ev_x, ev_y),
            to=_Pair(P('(ft)*'), P('(ft)*')),
            max_size=_Pair(None, 1),
            ordering=_Pair('moore', 'mealy'),
            name='pair',
        )
        nested = auto(
            {'l': [x, 42], 't': (lambda: x + 1, y)},
            delay={'l': [1, 1], 't': (1, 2)},
            name='nest',
        )
      return {
          'pa': pair_out.a,
          'pb': pair_out.b,
          'lx': nested['l'][0],
          'lc': nested['l'][1],
          'tx': nested['t'][0],
          'ty': nested['t'][1],
      }

    ref_sync = Scheduler.run(pytree_prog, horizon=6, timing=Timing.SYNC)
    self.assertEqual(
        ref_sync['pa'], [Absent, 1, Absent, Absent, 4, Absent]
    )
    self.assertEqual(ref_sync['pb'], [Absent, 10, Absent, Absent, 40, Absent])
    self.assertEqual(ref_sync['lx'], [Absent, 1, 2, Absent, 4, 5])
    self.assertEqual(ref_sync['lc'], [Absent, 42, 42, Absent, 42, 42])
    self.assertEqual(ref_sync['tx'], [Absent, 2, 3, Absent, 5, 6])
    self.assertEqual(ref_sync['ty'], [Absent, Absent, 10, Absent, Absent, 40])
    for timing in (Timing.SYNC, Timing.ASYNC):
      for domain in (Domain.KAHN, Domain.SCOTT):
        with self.subTest(case='pytree', timing=timing, domain=domain):
          g_pt = build_graph(
              pytree_prog, timing=timing, domain=domain, optimize=False
          )
          c_pt = check_clocks(g_pt)
          want = (
              ref_sync
              if timing is Timing.SYNC
              else {k: present_values(v) for k, v in ref_sync.items()}
          )
          self.assertEqual(
              Scheduler.run_graph(g_pt, horizon=6, clocks=c_pt), want
          )
          low_pt = lower_buffers(g_pt, c_pt)
          self.assertFalse(any(n.is_auto() for n in low_pt.nodes))
          self.assertEqual(
              Scheduler.run_graph(
                  low_pt, horizon=6, clocks=check_clocks(low_pt)
              ),
              want,
          )

    # 3. Negative PyTree kwarg structure mismatches raise `ValueError` without
    #    leaking `'unpack_stream'`, including nested containers in leaf slots.
    for kw in (
        {'to': (P('(ft)*'),)},
        {'max_size': [1, 2]},
        {'ordering': {'a': 'moore', 'b': 'mealy'}},
        {'delay': ((1, 2), 3)},
    ):
      with self.subTest(case='pytree_mismatch', kw=kw):
        def bad_kw(kwargs=tuple(kw.items())):
          return auto((counter(1), counter(2)), **dict(kwargs))

        with self.assertRaises(ValueError) as ctx_err:
          build_graph(bad_kw, optimize=False)
        self.assertNotIn('unpack_stream', str(ctx_err.exception))

    # 4. `psyre_equations` forward-ref `Thunk` feedback cycles broken by
    #    `auto()` (both scalar and PyTree of forward-ref `Thunk`s).
    # pylint: disable=undefined-variable,unused-variable,used-before-assignment
    for timing in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(case='equations_auto_feedback', timing=timing):
        with psyre_equations(optimize=False, timing=timing) as eq_fb:

          class _AutoFeedback:
            sel = P('t(f)*')
            s_prev = auto(s_next, delay=1)
            s_cur = merge(sel, Stream(1), s_prev)
            s_next = s_cur + 10
            p_prev = auto((p0_next, p1_next), delay=1)
            p0_cur = merge(sel, Stream(1), p_prev[0])
            p1_cur = merge(sel, Stream(2), p_prev[1])
            p0_next = p0_cur + 1
            p1_next = p1_cur + 2
            __output__ = (s_cur, p0_cur, p1_cur)

        assert eq_fb.graph is not None
        got = Scheduler.run_graph(
            eq_fb.graph, horizon=4, clocks=check_clocks(eq_fb.graph)
        )
        self.assertEqual(got, ([1, 11, 21, 31], [1, 2, 3, 4], [2, 4, 6, 8]))
    # pylint: enable=undefined-variable,unused-variable,used-before-assignment


if __name__ == '__main__':
  absltest.main()
