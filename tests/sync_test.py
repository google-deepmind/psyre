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
"""Unit tests for synchronous (Lustre) Psyre stream primitives and execution."""

import asyncio
from collections.abc import Iterator, Mapping
import contextlib
import dataclasses
import io
import logging
import math
import operator
import types
from typing import Any, NamedTuple

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre import common
from psyre import common_primitives
from psyre import payload as payload_lib
from psyre import scheduler
from psyre import sync_primitives
from psyre import trace as psyre_trace
from psyre.clock import ClockError, check_clocks
from psyre.common import (
    Absent,
    Bottom,
    Timing,
    buffer,
    counter,
    current,
    fby,
    ifthenelse,
    logger,
    merge,
    morph,
    post,
    pre,
    prefix_sum,
    psyre_comb,
    psyre_loop,
    psyre_sequ,
    pull,
    reset,
    scan,
    switch,
    when,
    whennot,
)
from psyre.common_primitives import (
    fby_pytree,
    mux_pytree,
    tree_reduce,
)
from psyre.match import (
    block_active_arm_outputs,
    block_merged_outputs,
    case,
    match,
)
from psyre.math import (
    exp,
    tanh,
)
from psyre.payload import register_pytree_node, unregister_pytree_node
from psyre.scheduler import Scheduler
from psyre.stream import SlotChannel, Stream, StreamPort
from tests import test_utils
from psyre.trace import (
    is_absent,
    is_bottom,
    is_present,
    present_values,
    slice_trace_at,
)

# pylint: enable=g-importing-member,g-multiple-import


class SyncTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    logger.setLevel(logging.WARNING)

  def test_operators_absent_propagation(self):
    def inner():
      c = Stream([True, False, True, False])
      s = when(c, [2, 0, 4, 0])
      b = when(c, [True, False, False, True])
      rhs = when(c, [3, 5, 1, 1])
      return {
          'add': s + rhs,
          'rsub': 10 - s,
          'neg': -s,
          'invert_bool': ~b,
          'eq': s == 4,
          'rlt': 3 < s,
      }

    res = Scheduler.run(inner, horizon=4, timing=Timing.SYNC)
    self.assertEqual(res['add'], [5, Absent, 5, Absent])
    self.assertEqual(res['rsub'], [8, Absent, 6, Absent])
    self.assertEqual(res['neg'], [-2, Absent, -4, Absent])
    self.assertEqual(res['invert_bool'], [False, Absent, True, Absent])
    self.assertEqual(res['eq'], [False, Absent, True, Absent])
    self.assertEqual(res['rlt'], [False, Absent, True, Absent])

  def test_ifthenelse_absent(self):
    def inner():
      c = Stream([True, False, True, False])
      cond_absent = when(c, [True, False, False, False])
      t_branch = when(c, [1, 2, 3, 4])
      f_branch = when(c, [10, 20, 30, 40])
      return (
          ifthenelse(cond_absent, t_branch, f_branch),
          ifthenelse(cond_absent, 1, 30),
      )

    ite_absent, ite_const = Scheduler.run(
        inner, horizon=4, timing=Timing.SYNC
    )
    self.assertEqual(ite_absent, [1, Absent, 30, Absent])
    self.assertEqual(ite_const, [1, Absent, 30, Absent])

  def test_scan_absent(self):
    def inner():
      cond1 = Stream([True, False, True, False])
      cond2 = Stream([False, True, False, True])
      with match(cond1):
        with case(True):
          scan([1, 3], op=operator.add, name='sparse_tail')
        with case(False):
          pass
      with match(cond2):
        with case(True):
          scan([1, 3], op=operator.add, name='with_absent')
          scan([3, 5], op=Stream.max, name='max_absent')
        with case(False):
          pass

    res = Scheduler.run(
        inner,
        horizon=4,
        timing=Timing.SYNC,
        streams=('sparse_tail', 'with_absent', 'max_absent'),
    )
    self.assertEqual(res['sparse_tail'], [1, Absent, 4, Absent])
    self.assertEqual(res['with_absent'], [Absent, 1, Absent, 4])
    self.assertEqual(res['max_absent'], [Absent, 3, Absent, 5])

  def test_when_whennot_and_merge(self):
    def inner():
      cond = Stream([True, False, False, True, False])
      inp = [10, 20, 30, 40, 50]
      true_branch = when(cond, [1, 0, 0, 2, 0])
      false_branch = whennot(cond, [0, 10, 20, 0, 30])
      c_outer = Stream([True, False, True, True, True])
      sel = when(c_outer, ['a', 'x', 'b', 'a', 'z'])
      typed_sel = [True, 1, False, 0, None]
      return {
          'when': when(cond, inp),
          'whennot': whennot(cond, inp),
          'whennot_absent_cond': whennot(
              when(c_outer, [True, False, False, True, False]), 7
          ),
          'merge': merge(cond, true_branch, false_branch),
          'multi_merge': merge(
              sel,
              {
                  'a': [1, 2],
                  'b': [10],
              },
              default=[-1],
          ),
          'bool_none_merge': merge(
              typed_sel,
              {
                  True: [10],
                  False: [30],
                  None: [50],
              },
              default=[-1, -2],
          ),
          'int_merge': merge(
              typed_sel,
              {
                  1: [20],
                  0: [40],
              },
              default=[-1, -2, -3],
          ),
      }

    res = Scheduler.run(inner, horizon=5, timing=Timing.SYNC)
    self.assertEqual(res['when'], [10, Absent, Absent, 40, Absent])
    self.assertEqual(res['whennot'], [Absent, 20, 30, Absent, 50])
    self.assertEqual(res['whennot_absent_cond'], [Absent, Absent, 7, Absent, 7])
    self.assertEqual(res['merge'], [1, 10, 20, 2, 30])
    self.assertEqual(res['multi_merge'], [1, Absent, 10, 2, -1])
    self.assertEqual(res['bool_none_merge'], [10, -1, 30, -2, 50])
    self.assertEqual(res['int_merge'], [-1, 20, -2, 40, -3])

  def test_fby_absent(self):
    def inner():
      c = Stream([True, False, True, True])
      with match(c):
        with case(True):
          fby([10, 30, 40], [1, 3, 4], name='f_out')
          fby([10, 30, 40], [1, 3, 4], 2, name='f2_out')
          pre([10, 30, 40], 2, name='p2_out')
        with case(False):
          pass

    res = Scheduler.run(
        inner,
        horizon=4,
        timing=Timing.SYNC,
        streams=('f_out', 'f2_out', 'p2_out'),
    )
    self.assertEqual(res['f_out'], [10, Absent, 1, 3])
    self.assertEqual(res['f2_out'], [10, Absent, 10, 1])
    self.assertEqual(res['p2_out'], [None, Absent, None, 10])

  def test_buffer(self):
    def inner():
      inp = [10, 20, 30, 40]
      inp_p = [True, True, False, False, True, False, True]
      out_p = [False, False, True, True, False, True, True]
      return buffer(inp, inp_p, out_p, size=2)

    size_two = Scheduler.run(inner, horizon=7, timing=Timing.SYNC)
    self.assertEqual(
        size_two, [Absent, Absent, 10, 20, Absent, 30, 40]
    )

    # Simultaneous write (`i_p_stream=True`) and read (`o_p_stream=True`) passes
    # through instantaneously on a size=1 empty buffer via keyword arguments.
    def passthrough():
      return buffer(
          i_stream=[10, 20, 30],
          i_p_stream=[True, False, True, True],
          o_p_stream=[True, False, True, True],
          size=1,
      )

    self.assertEqual(
        Scheduler.run(passthrough, horizon=4, timing=Timing.SYNC),
        [10, Absent, 20, 30],
    )

    # Valid `None` stream values flow cleanly through RingBuffer (distinct from
    # empty `Bottom` slots).
    def none_payload():
      inp = [None, 20, None, 40]
      inp_p = [True, True, False, False, True, False, True]
      out_p = [False, False, True, True, False, True, True]
      return buffer(inp, inp_p, out_p, size=2)

    self.assertEqual(
        Scheduler.run(none_payload, horizon=7, timing=Timing.SYNC),
        [Absent, Absent, None, 20, Absent, None, 40],
    )

    # Overflow and underflow fail fast with `BufferError` (full matrix including
    # `None` slots and resets is verified across SYNC/ASYNC in pervasives_test).
    for prog, horizon, pattern in (
        (
            lambda: buffer([10, 20], [True, True], [False, False], size=1),
            2,
            'RingBuffer overflow',
        ),
        (
            lambda: buffer([10], [False], [True], size=1),
            1,
            'RingBuffer underflow',
        ),
    ):
      with self.subTest(pattern=pattern):
        test_utils.assert_buffer_error(
            self, prog, horizon, pattern, timing=Timing.SYNC
        )

  def test_once_stream_absent(self):
    def inner():
      gate = [True, False, True, True, False]
      with match(gate) as gate_m:
        with case(True):
          o1_act = Stream.once(1, name='o1_act')
          gate_m.out = o1_act
        with case(False):
          gate_m.out = False
      return gate_m.out

    merged = Scheduler.run(inner, horizon=5, timing=Timing.SYNC)
    # Without an enclosing reset, `Stream.once(1)` is a clock-polymorphic static
    # stream: its direct trace is the unclocked dense sequence, while `merged`
    # advances it only on `gate == True` ticks.
    o1_act = Scheduler.run(
        inner, horizon=5, timing=Timing.SYNC, streams=('o1_act',)
    )['o1_act']
    self.assertEqual(o1_act, [False, True, False, False, False])
    self.assertEqual(merged, [False, False, True, False, False])

    # Under an enclosing `reset`, `Stream.once(1)` emits a stateful
    # `static_stream` node whose SYNC trace carries `Absent` on inactive ticks.
    def inner_resettable():
      gate = Stream([True, False, True, True, False, True, True])
      rst = Stream([False, False, False, True, False, False, False])
      with reset(rst):
        with match(gate) as gate_m:
          with case(True):
            o1_rst = Stream.once(1, name='o1_rst')
            gate_m.out = o1_rst
          with case(False):
            gate_m.out = False
      return gate_m.out

    o1_rst = Scheduler.run(
        inner_resettable, horizon=7, timing=Timing.SYNC,
        streams=('o1_rst',),
    )['o1_rst']
    self.assertEqual(
        o1_rst, [False, Absent, True, False, Absent, True, False]
    )
    self.assertEqual(
        Scheduler.run(inner_resettable, horizon=7, timing=Timing.SYNC),
        [False, False, True, False, False, True, False],
    )

  def test_post(self):
    def inner():
      inp = [10, 20, 30, 40]
      gate = [False, True, True, False]
      gate2 = [False, True, True, True]
      with match(gate):
        with case(True):
          post([10, 20], name='p_abs')
        with case(False):
          pass
      with match(gate2):
        with case(True):
          post([10, 20, 30], 2, name='pn2_abs')
        with case(False):
          pass
      return (
          post(inp),
          post(post(inp)),
          post(inp, 2),
      )

    p, pp, pn2 = Scheduler.run(inner, horizon=4, timing=Timing.SYNC)
    abs_res = Scheduler.run(
        inner,
        horizon=4,
        timing=Timing.SYNC,
        streams=('p_abs', 'pn2_abs'),
    )
    self.assertEqual(p, [20, 30, 40, Bottom])
    self.assertEqual(pp, [30, 40, Bottom, Bottom])
    self.assertEqual(pn2, [30, 40, Bottom, Bottom])
    self.assertEqual(abs_res['p_abs'], [Absent, 20, Bottom, Bottom])
    self.assertEqual(abs_res['pn2_abs'], [Absent, 30, Bottom, Bottom])

  def test_post_static_stream_matches_composition_and_bottom_padding(self):
    horizon = 6

    def compose_post(x: Stream, n: int) -> Stream:
      cur = x
      for _ in range(n):
        cur = post(cur)
      return cur

    for label, make_src in (
        ('finite_prefix', lambda: Stream([10, 20, 30, 40, 50, 60])),
        ('periodic', lambda: Stream.periodic([1], [2, 3])),
        ('constant', lambda: Stream(7)),
    ):
      for n in (1, 2, 3, horizon, horizon + 2):
        with self.subTest(source=label, n=n):
          def prog(src_fn=make_src, lookahead=n):
            xs = src_fn()
            rst = Stream([False, False, True, False, False, False])
            cond = Stream([True, False, True, True, False, True])
            with reset(rst):
              p_rst = post(xs, lookahead)
              c_rst = compose_post(xs, lookahead)
            with match(cond):
              with case(True):
                post(xs, lookahead, name='p_sub')
                compose_post(xs, lookahead).name = 'c_sub'
              with case(False):
                pass
            return (
                post(xs, lookahead),
                compose_post(xs, lookahead),
                post(xs + 0, lookahead),
                p_rst,
                c_rst,
            )

          p_n, p_comp, p_dyn, p_rst, c_rst = Scheduler.run(
              prog, horizon=horizon, timing=Timing.SYNC
          )
          sub_res = Scheduler.run(
              prog,
              horizon=horizon,
              timing=Timing.SYNC,
              streams=('p_sub', 'c_sub'),
          )
          pad = min(n, horizon)
          self.assertEqual(p_n, p_comp)
          self.assertEqual(p_n, p_dyn)
          self.assertEqual(p_rst, c_rst)
          self.assertEqual(p_rst, p_n)
          self.assertEqual(p_n[horizon - pad :], [Bottom] * pad)
          self.assertTrue(all(v is not Bottom for v in p_n[: horizon - pad]))
          self.assertEqual(sub_res['p_sub'], sub_res['c_sub'])

          # ASYNC matches SYNC under Absent/Bottom elision.
          def kahn_prog(src_fn=make_src, lookahead=n):
            xs = src_fn()
            return post(xs, lookahead), compose_post(xs, lookahead)

          kp_n, kp_comp = Scheduler.run(
              kahn_prog, horizon=horizon, timing=Timing.ASYNC
          )
          self.assertEqual(kp_n, kp_comp)
          self.assertLen(kp_n, max(0, horizon - n))
          self.assertEqual(kp_n, p_n[: horizon - pad])

    # Huge lookahead `n >> horizon` skips in O(1) and pads the whole horizon.
    huge = Scheduler.run(
        lambda: post(Stream([10, 20, 30, 40]), 10**9),
        horizon=4,
        timing=Timing.SYNC,
    )
    self.assertEqual(huge, [Bottom, Bottom, Bottom, Bottom])

    # `StopAsyncIteration` is only accepted as clean EOF from primitive `post`:
    # stateless `@psyre_loop` / `@psyre_comb` and non-`post` stateful loops
    # must fail rather than truncate silently.
    @psyre_loop
    async def bad_stateless_loop(o_stream, i_stream):
      del o_stream, i_stream
      raise StopAsyncIteration('unexpected stateless stop')

    @psyre_loop
    async def bad_stateful_loop(o_stream, i_stream):
      del o_stream, i_stream
      yield
      return

    with self.assertRaises(ExceptionGroup) as stateless_ctx:
      Scheduler.run(
          lambda: bad_stateless_loop(Stream([1, 2])),
          horizon=2,
          timing=Timing.SYNC,
      )
    self.assertIsInstance(
        stateless_ctx.exception.exceptions[0], StopAsyncIteration
    )

    with self.assertRaises(ExceptionGroup) as stateful_ctx:
      Scheduler.run(
          lambda: bad_stateful_loop(Stream([1, 2])),
          horizon=2,
          timing=Timing.SYNC,
      )
    self.assertIsInstance(stateful_ctx.exception.exceptions[0], RuntimeError)
    self.assertIn(
        'stopped unexpectedly', str(stateful_ctx.exception.exceptions[0])
    )

  def test_morph_absent(self):
    def inner():
      cond = Stream([False, True, False, True, True])
      with match(cond) as morph_m:
        with case(True):
          m_act = morph([10, 30, 50], [2, 4, 6], name='m_act')
          morph([10, 30, 50], [2, 4, 6], 2, name='m2_act')
          morph_m.out = m_act
        with case(False):
          morph_m.out = 0
      return morph_m.out

    m_merged = Scheduler.run(inner, horizon=5, timing=Timing.SYNC)
    act_res = Scheduler.run(
        inner,
        horizon=5,
        timing=Timing.SYNC,
        streams=('m_act', 'm2_act'),
    )
    self.assertEqual(act_res['m_act'], [Absent, 10, Absent, 4, 6])
    self.assertEqual(act_res['m2_act'], [Absent, 10, Absent, 30, 6])
    self.assertEqual(m_merged, [0, 10, 0, 4, 6])

  def test_reset_sync_and_supersampled(self):
    def inner():
      inp = Stream([10, 20, 30, 40, 50])
      init = Stream([100, 200, 300, 400, 500])
      delayed = Stream([1, 2, 3, 4, 5])
      cond = Stream([True, False, True, False, True])
      rst = Stream([False, False, True, False, False])
      super_reset = Stream([False, True, False, False, False])

      with reset(rst):
        post(inp, name='post_r')
        when(cond, fby(init, delayed), name='when_fby_r')

      # Supersampled reset triggers at step 1 while cond is False, resetting
      # nested stateful nodes before the next True tick of cond at step 2.
      with reset(super_reset):
        when(cond, counter(start=1), name='super_when_counter')
        with match(cond):
          with case(True):
            fby(init, delayed, name='super_when_fby')
            post(inp, name='super_post_when')
            scan(inp, op=operator.add, name='super_scan_when')
          with case(False):
            pass

    res = Scheduler.run(
        inner,
        horizon=5,
        timing=Timing.SYNC,
        streams=(
            'post_r',
            'when_fby_r',
            'super_when_fby',
            'super_when_counter',
            'super_post_when',
            'super_scan_when',
        ),
    )
    self.assertEqual(res['post_r'], [20, 30, 40, 50, Bottom])
    self.assertEqual(res['when_fby_r'], [100, Absent, 300, Absent, 4])
    self.assertEqual(res['super_when_fby'], [100, Absent, 200, Absent, 2])
    self.assertEqual(res['super_when_counter'], [1, Absent, 2, Absent, 4])
    self.assertEqual(
        res['super_post_when'], [20, Absent, 30, Absent, Bottom]
    )
    self.assertEqual(res['super_scan_when'], [10, Absent, 20, Absent, 50])

  def test_nested_match_and_reset(self):
    def inner():
      outer_gate = Stream([True, False, True, True, False, True])
      # Both `inner_gate` and `inner_reset` are dense static sequences aligned
      # to active ticks of `outer_gate` (indices 0..3 -> base ticks 0, 2, 3, 5).
      inner_gate = Stream([True, False, True, True])
      outer_reset = Stream([False, True, False, False, False, False])
      inner_reset = Stream([False, True, False, False])

      with reset(outer_reset):
        with match(outer_gate):
          with case(True):
            counter(start=10, name='gated')
            with reset(inner_reset):
              with match(inner_gate):
                with case(True):
                  counter(start=100, name='nested')
                with case(False):
                  pass
          with case(False):
            pass

    res = Scheduler.run(
        inner,
        horizon=6,
        timing=Timing.SYNC,
        streams=('gated', 'nested'),
    )
    self.assertEqual(res['gated'], [10, Absent, 10, 11, Absent, 12])
    self.assertEqual(res['nested'], [100, Absent, Absent, 100, Absent, 101])

  def test_post_run_presence_helpers(self):
    self.assertFalse(hasattr(common, 'present'))
    self.assertFalse(hasattr(scheduler, 'present'))
    self.assertFalse(hasattr(sync_primitives, 'present'))

    def inner():
      cond = Stream([False, True, True, False, True, True])
      vals = Stream([99, False, 0, 99, None, []])
      return when(cond, vals)

    trace = Scheduler.run(
        inner, horizon=6, timing=Timing.SYNC, clock_calculus=True
    )
    self.assertEqual(trace, [Absent, False, 0, Absent, None, []])
    expected_present = [False, True, True, False, True, True]
    for idx, expected in enumerate(expected_present):
      self.assertEqual(is_present(trace, idx), expected)
      self.assertEqual(is_absent(trace, idx), not expected)
      self.assertFalse(is_bottom(trace, idx))
    self.assertTrue(is_present(trace, -1))
    self.assertTrue(is_absent(trace, -3))
    self.assertEqual(present_values(trace), [False, 0, None, []])
    self.assertEqual(present_values(tuple(trace)), [False, 0, None, []])

    bottom_trace = [1, Absent, Bottom]
    self.assertTrue(is_present(bottom_trace, 0))
    self.assertFalse(is_present(bottom_trace, 1))
    self.assertFalse(is_present(bottom_trace, 2))
    self.assertTrue(is_absent(bottom_trace, 1))
    self.assertFalse(is_absent(bottom_trace, 2))
    self.assertFalse(is_bottom(bottom_trace, 0))
    self.assertFalse(is_bottom(bottom_trace, 1))
    self.assertTrue(is_bottom(bottom_trace, 2))
    self.assertEqual(present_values(bottom_trace), [1])

    with self.assertRaises(IndexError):
      is_present(trace, 6)
    with self.assertRaises(IndexError):
      is_absent(trace, 6)
    with self.assertRaises(IndexError):
      is_bottom(trace, 6)

    bad_traces: tuple[Any, ...] = (Stream([1, 2]), 'abc', b'abc', 123)
    for bad_trace in bad_traces:
      with self.assertRaisesRegex(TypeError, 'post-run trace Sequence'):
        is_present(bad_trace, 0)
      with self.assertRaisesRegex(TypeError, 'post-run trace Sequence'):
        is_absent(bad_trace, 0)
      with self.assertRaisesRegex(TypeError, 'post-run trace Sequence'):
        is_bottom(bad_trace, 0)
      with self.assertRaisesRegex(TypeError, 'post-run trace Sequence'):
        present_values(bad_trace)

    for fn in (
        lambda: is_present([1], 0),
        lambda: is_absent([1], 0),
        lambda: is_bottom([1], 0),
        lambda: present_values([1]),
        lambda: psyre_trace.format_chronogram('in_run', {}),
        lambda: psyre_trace.print_chronogram('in_run', {'a': [1]}),
    ):
      with self.assertRaisesRegex(RuntimeError, 'outside a Scheduler run'):
        Scheduler.run(fn, horizon=1, timing=Timing.SYNC)

    # Verify chronogram formatting & printing (incl. custom __eq__ safety).
    class _Uncomparable:

      def __eq__(self, other):
        raise AssertionError('format_cell must not invoke __eq__')

      def __str__(self):
        return 'custom'

    self.assertEqual(psyre_trace.format_cell(Absent), '□')
    self.assertEqual(psyre_trace.format_cell(Bottom), '⊥')
    self.assertEqual(psyre_trace.format_cell(True), 'T')
    self.assertEqual(psyre_trace.format_cell(False), 'F')
    self.assertEqual(psyre_trace.format_cell(2.0), '2.0')
    self.assertEqual(psyre_trace.format_cell(1.25), '1.25')
    self.assertEqual(psyre_trace.format_cell(1.20), '1.2')
    self.assertEqual(psyre_trace.format_cell(1.001), '1.0')
    self.assertEqual(psyre_trace.format_cell(-0.001), '0.0')
    self.assertEqual(psyre_trace.format_cell(1e300), '1.00e+300')
    self.assertEqual(psyre_trace.format_cell(float('nan')), 'nan')
    self.assertEqual(psyre_trace.format_cell('row0\n  row1'), 'row0 row1')
    self.assertEqual(psyre_trace.format_cell(_Uncomparable()), 'custom')
    self.assertEqual(psyre_trace.format_chronogram('empty', {}), '')
    table = psyre_trace.format_chronogram(
        'Demo',
        {'x': [True, Absent, 1.5], 'y': [Bottom]},
        horizon=4,
        clocks={'x': '.'},
    )
    lines = table.splitlines()
    self.assertEqual(lines[0], '=== Demo ===')
    self.assertIn('x :: .', lines[3])
    self.assertIn('□', lines[3])
    self.assertIn('·', lines[3])
    self.assertIn('⊥', lines[4])
    buf = io.StringIO()
    psyre_trace.print_chronogram('Demo', {'x': [1]}, file=buf)
    self.assertTrue(buf.getvalue().endswith('\n\n'))
    empty_buf = io.StringIO()
    psyre_trace.print_chronogram('Empty', {}, file=empty_buf)
    self.assertEqual(empty_buf.getvalue(), '')
    with self.assertRaises(ValueError):
      psyre_trace.format_chronogram('bad', {'x': [1]}, horizon=-1)
    with self.assertRaisesRegex(TypeError, 'horizon must be an integer'):
      psyre_trace.format_chronogram('bad', {'x': [1]}, horizon=True)
    with self.assertRaises(TypeError):
      psyre_trace.format_chronogram('bad', {'x': 'abc'})

    @psyre_comb
    def illegal_stage_two_probe(val):
      is_present([val], 0)
      return val

    def failing_with_blocked_consumer():
      bad = illegal_stage_two_probe(Stream([1]))
      return bad + 1

    with self.assertRaises(ExceptionGroup) as stage_two_err:
      Scheduler.run(
          failing_with_blocked_consumer,
          horizon=2,
          timing=Timing.SYNC,
      )
    self.assertFalse(Scheduler.deadlocked)
    self.assertIsInstance(stage_two_err.exception.exceptions[0], RuntimeError)
    self.assertRegex(
        str(stage_two_err.exception.exceptions[0]), 'outside a Scheduler run'
    )

  def test_max_min_sync_and_absent(self):
    def inner():
      cond = Stream([True, False, True, True])
      sparse = when(cond, [-3, 0, 4, -1])
      other = when(cond, [2, 5, -2, -5])
      scalar_min = Stream.min(2, -5)
      self.assertIsInstance(scalar_min, Stream)
      with match([True, False, True, False]):
        with case(True):
          gated_max = Stream([2, -2]).max(0)
          gated_max.name = 'gated_max'
        with case(False):
          pass
      return scalar_min, sparse.max(0), sparse.min(other)

    scalar_min, max_sparse, min_sparse = Scheduler.run(
        inner, horizon=4, timing=Timing.SYNC
    )
    gated_max = Scheduler.run(
        inner, horizon=4, timing=Timing.SYNC, streams=('gated_max',)
    )['gated_max']
    self.assertEqual(scalar_min, [-5, -5, -5, -5])
    self.assertEqual(max_sparse, [0, Absent, 4, 0])
    self.assertEqual(min_sparse, [-3, Absent, -2, -5])
    self.assertEqual(gated_max, [2, Absent, 0, Absent])

  def test_deadlock_and_local_progress(self):
    def instantaneous_cycle_with_progress():
      a = ifthenelse(True, lambda: b, 0)
      b = a + 1
      healthy = prefix_sum(counter(start=1))
      return a, b, healthy

    a_out, b_out, healthy_out = Scheduler.run(
        instantaneous_cycle_with_progress,
        horizon=5,
        timing=Timing.SYNC,
        causality_analysis=False,
    )
    self.assertTrue(Scheduler.deadlocked)
    self.assertEqual(a_out, [Bottom] * 5)
    self.assertEqual(b_out, [Bottom] * 5)
    self.assertEqual(healthy_out, [1, 3, 6, 10, 15])

    def delayed_cycle():
      trigger = Stream([False, False, True, False, False])
      x = merge(
          trigger,
          when(trigger, lambda: x + 1),  # pylint: disable=undefined-variable
          whennot(trigger, counter(start=10)),
      )
      return x

    x_out = Scheduler.run(
        delayed_cycle,
        horizon=5,
        timing=Timing.SYNC,
        causality_analysis=False,
    )
    self.assertTrue(Scheduler.deadlocked)
    self.assertEqual(x_out, [10, 11, Bottom, Bottom, Bottom])

  def test_math_primitives_and_stream_sum(self):
    def prog():
      c = Stream([True, False, True, True])
      a = Stream([0.0, 1.0, -0.5, 2.0])
      b = Stream([1.0, 2.0, 3.0, 4.0])
      d = Stream([10.0, 20.0, 30.0, 40.0])
      return (
          exp(a),
          tanh(a),
          Stream.sum(a, b, d),
          a.sum(b, d, 0.5),
          Stream.sum(when(c, a), when(c, b), when(c, d)),
      )

    exp_out, tanh_out, sum3, sum4, sum_sub = Scheduler.run(prog, horizon=4)
    xs = [0.0, 1.0, -0.5, 2.0]
    self.assertSequenceAlmostEqual(
        exp_out, [math.exp(v) for v in xs], places=12
    )
    self.assertSequenceAlmostEqual(
        tanh_out, [math.tanh(v) for v in xs], places=12
    )
    self.assertSequenceAlmostEqual(sum3, [11.0, 23.0, 32.5, 46.0], places=12)
    self.assertSequenceAlmostEqual(sum4, [11.5, 23.5, 33.0, 46.5], places=12)
    self.assertEqual(sum_sub, [11.0, Absent, 32.5, 46.0])

  def test_bottom_singleton_isolation_and_post_padding(self):
    self.assertFalse(bool(Bottom))
    self.assertNotEqual(Bottom, Bottom)
    self.assertNotEqual(Bottom, Absent)
    self.assertNotEqual(Bottom, None)
    self.assertEqual(repr(Bottom), 'Bottom')
    self.assertEqual(str(Bottom), 'Bottom')

    self.assertFalse(hasattr(Stream(), 'pad'))
    self.assertFalse(hasattr(Stream(), 'pad_to'))
    self.assertFalse(hasattr(Stream(), 'keep'))
    self.assertFalse(hasattr(Stream(), 'capture'))

    static_s = Stream([1, 2])
    self.assertEqual(static_s.trace(4, pad_bottom=True), [1, 2, 2, 2])

    dyn_s = Stream()
    with self.assertRaisesRegex(RuntimeError, 'Dynamic Stream carries no'):
      dyn_s.trace(2)
    # Static Stream rejects SlotChannel; dynamic StreamPort requires a channel.
    with self.assertRaisesRegex(RuntimeError, 'static stream'):
      SlotChannel(static_s)
    with self.assertRaisesRegex(RuntimeError, 'requires a SlotChannel'):
      StreamPort(dyn_s)
    # Failed clock guard in Stream(existing, name=..., clock=...) leaves `name`
    # untouched on the wrapped stream.
    unnamed = Stream()
    with self.assertRaisesRegex(TypeError, 'ClockExpr or PeriodicWord'):
      Stream(unnamed, name='should_not_stick', clock=Stream(True))
    self.assertEqual(unnamed.name, '')

    dyn = SlotChannel(dyn_s)
    with self.assertRaisesRegex(TypeError, 'Bottom cannot be pushed'):
      dyn.push(Bottom, 0)
    with self.assertRaisesRegex(RuntimeError, 'Out-of-order push'):
      dyn.push(1, 1)
    dyn.push(10, 0)
    with self.assertRaisesRegex(ValueError, 'pushed count 1'):
      dyn.trace(0, pad_bottom=True)
    # Bottom padding happens only on the returned trace; channel stays intact.
    padded = dyn.trace(3, pad_bottom=True)
    self.assertEqual(padded[0], 10)
    self.assertTrue(is_bottom(padded, 1))
    self.assertTrue(is_bottom(padded, 2))
    self.assertEqual(dyn.trace(3), [10])
    self.assertEqual(StreamPort(dyn_s, dyn).try_pull_ready(), 10)

    # Negative port index, invalid skip(), and injected Bottom are rejected.
    neg_port = StreamPort(dyn_s, dyn, -1)
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      neg_port.try_pull_ready()
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      neg_port.skip()
    injected_s = Stream()
    injected = SlotChannel(injected_s)
    injected._seq.append(Bottom)  # pylint: disable=protected-access
    with self.assertRaisesRegex(RuntimeError, 'must never observe Bottom'):
      StreamPort(injected_s, injected).try_pull_ready()

    # Two channels on the same Stage-1 Stream are completely isolated.
    s_shared = Stream(name='shared')
    ch_dense = SlotChannel(s_shared)
    ch_sparse = SlotChannel(s_shared, sparse=True)
    ch_dense.push(1, 0)
    ch_sparse.push(20, 2)
    self.assertEqual(ch_dense.trace(2), [1])
    self.assertEqual(ch_sparse.trace(3), [Bottom, Bottom, 20])
    with self.assertRaisesRegex(RuntimeError, 'filled twice'):
      ch_sparse.push(99, 2)

    # Primitives must never push Bottom during Stage 2.
    @psyre_comb
    def emit_bottom(val):
      del val
      return Bottom

    with self.assertRaises(ExceptionGroup) as eg_push:
      Scheduler.run(
          lambda: emit_bottom(Stream([1, 2])),
          horizon=2,
          timing=Timing.SYNC,
      )
    self.assertTrue(
        any(
            isinstance(e, TypeError) and 'Bottom cannot be pushed' in str(e)
            for e in eg_push.exception.exceptions
        )
    )

    observed: list[Any] = []

    @psyre_comb
    def record_and_inc(val):
      observed.append(val)
      return val + 1

    def prog():
      cnt = counter(start=10)
      p1 = post(cnt)
      p2 = post(cnt, 2)
      c_tail = Stream([False, False, True, True])
      c_head = Stream([True, True, False, False])
      c_once = Stream([True, False, False, False])
      with reset(when(c_once, False)):
        f_once = fby(when(c_once, 99), post(when(c_once, cnt)))
      return {
          'p1': p1,
          'inc_p1': record_and_inc(p1),
          'whennot_skip': whennot(c_tail, p2),
          'when_skip': when(c_head, p2),
          'merge_skip': merge(c_tail, when(c_tail, cnt), whennot(c_tail, p2)),
          'fby_p1': fby(0, p1),
          'fby_init_p2': fby(p2, cnt),
          'morph_p2': morph(p2, cnt, 2),
          'current_skip': current(c_head, p2, default=-1),
          'buffer_skip_in': buffer(f_once, c_once, c_once, size=4),
      }

    res = Scheduler.run(prog, horizon=4, timing=Timing.SYNC)
    self.assertFalse(Scheduler.deadlocked)
    self.assertEqual(observed, [11, 12, 13])
    self.assertEqual(res['p1'], [11, 12, 13, Bottom])
    self.assertEqual(res['inc_p1'], [12, 13, 14, Bottom])
    self.assertEqual(res['whennot_skip'], [12, 13, Absent, Absent])
    self.assertEqual(res['when_skip'], [12, 13, Absent, Absent])
    self.assertEqual(res['merge_skip'], [12, 13, 12, 13])
    self.assertEqual(res['fby_p1'], [0, 11, 12, 13])
    self.assertEqual(res['fby_init_p2'], [12, 10, 11, 12])
    self.assertEqual(res['morph_p2'], [12, 13, 12, 13])
    self.assertEqual(res['current_skip'], [12, 13, 13, 13])
    self.assertEqual(res['buffer_skip_in'], [99, Absent, Absent, Absent])

    # Re-running the same finalized Graph must produce identical traces.
    observed.clear()
    res_again = Scheduler.run_graph(
        Scheduler.graph, horizon=4, clocks=check_clocks(Scheduler.graph)
    )
    self.assertFalse(Scheduler.deadlocked)
    self.assertEqual(observed, [11, 12, 13])
    self.assertEqual(res_again['p1'][:3], [11, 12, 13])
    self.assertTrue(is_bottom(res_again['p1'], 3))
    self.assertEqual(res_again['buffer_skip_in'], [99, Absent, Absent, Absent])

  def test_inactive_tick_skipping_against_eof_stopped_streams(self):
    # Multi-stage fby/pre must skip discarded j_stream ticks on s_0 is Absent,
    # matching chained 1-stage delays on fby-wrapped and direct EOF streams.
    for label, cond_vals, horizon, post_n, wrap_fby, want_fby, want_pre in (
        (
            'wrapped_post3',
            (True, False, True, True),
            4,
            3,
            True,
            [99, Absent, 99, 0],
            [None, Absent, None, 0],
        ),
        (
            'post2_inactive_middle',
            (True, False, True),
            3,
            2,
            False,
            [99, Absent, 99],
            [None, Absent, None],
        ),
        (
            'post1_trailing_inactive',
            (True, False, False),
            3,
            1,
            False,
            [99, Absent, Absent],
            [None, Absent, Absent],
        ),
        (
            'post2_active_before_inactive',
            (True, True, False, True),
            4,
            2,
            False,
            [99, 99, Absent, 2],
            [None, None, Absent, 2],
        ),
    ):
      with self.subTest(case=label):
        def eof_prog(c_vals, n_look, do_wrap):
          c = Stream(list(c_vals))
          with match(c):
            with case(True):
              x = counter(start=0)
              src = post(x, n_look)
              if do_wrap:
                src = fby(0, src)
              fby(99, src, 2, name='fby2')
              fby(99, fby(99, src), name='fby_chain')
              pre(src, 2, name='pre2')
              pre(pre(src), name='pre_chain')
            with case(False):
              pass

        res = Scheduler.run(
            eof_prog,
            cond_vals,
            post_n,
            wrap_fby,
            horizon=horizon,
            timing=Timing.SYNC,
            streams=('fby2', 'fby_chain', 'pre2', 'pre_chain'),
        )
        self.assertFalse(Scheduler.deadlocked)
        self.assertEqual(res['fby_chain'], want_fby)
        self.assertEqual(res['fby2'], want_fby)
        self.assertEqual(res['pre_chain'], want_pre)
        self.assertEqual(res['pre2'], want_pre)

    # 3-stage delay with leading/interleaved Absent ticks and a modular reset.
    def multistage_n3_with_reset():
      c = Stream([False, True, False, True, True, False, True])
      r = when(c, Stream([False, False, False, True, False, False, False]))
      init = when(c, Stream([0, 100, 0, 200, 300, 0, 400]))
      with match(c):
        with case(True):
          p = post(counter(start=10), 2)
          fby(init, p, 3, name='fby3_plain')
          fby(init, fby(init, fby(init, p)), name='fby3_plain_chain')
          with reset(r):
            fby(init, p, 3, name='fby3')
            fby(init, fby(init, fby(init, p)), name='fby3_chain')
            pre(p, 3, name='pre3')
            pre(pre(pre(p)), name='pre3_chain')
        with case(False):
          pass

    res_n3 = Scheduler.run(
        multistage_n3_with_reset,
        horizon=7,
        timing=Timing.SYNC,
        streams=(
            'fby3_plain',
            'fby3_plain_chain',
            'fby3',
            'fby3_chain',
            'pre3',
            'pre3_chain',
        ),
    )
    self.assertFalse(Scheduler.deadlocked)
    self.assertEqual(
        res_n3['fby3_plain_chain'],
        [Absent, 100, Absent, 100, 100, Absent, 12],
    )
    self.assertEqual(res_n3['fby3_plain'], res_n3['fby3_plain_chain'])
    self.assertEqual(
        res_n3['fby3_chain'],
        [Absent, 100, Absent, 200, 200, Absent, 200],
    )
    self.assertEqual(res_n3['fby3'], res_n3['fby3_chain'])
    self.assertEqual(
        res_n3['pre3_chain'],
        [Absent, None, Absent, None, None, Absent, None],
    )
    self.assertEqual(res_n3['pre3'], res_n3['pre3_chain'])

    # buffer, morph, current, and @psyre_sequ (prefix_sum/counter) must
    # skip all inputs when start is Absent rather than blocking on EOF-stopped
    # streams.
    def inactive_subclock_skips():
      c = Stream([True, True, False])
      with match(c):
        with case(True):
          x = counter(start=0)
          p = post(x)
          q = fby(True, p >= 0)
          q_int = fby(10, p)
          buffer(when(q, x), q, q, name='buf_sub')
          morph(x, q_int, 1, name='morph_sub')
          current(q, q_int, default=-1, name='curr_sub')
          prefix_sum(q_int, start=0, name='psum_sub')
          counter(start=0, max_val=q_int, name='cnt_sub')
        with case(False):
          pass

    res_sub = Scheduler.run(
        inactive_subclock_skips,
        horizon=3,
        timing=Timing.SYNC,
        streams=(
            'buf_sub',
            'morph_sub',
            'curr_sub',
            'psum_sub',
            'cnt_sub',
        ),
    )
    self.assertFalse(Scheduler.deadlocked)
    self.assertEqual(res_sub['buf_sub'], [0, 1, Absent])
    self.assertEqual(res_sub['morph_sub'], [0, 1, Absent])
    self.assertEqual(res_sub['curr_sub'], [10, 1, Absent])
    self.assertEqual(res_sub['psum_sub'], [10, 11, Absent])
    self.assertEqual(res_sub['cnt_sub'], [0, 1, Absent])

  def test_buffer_clock_mismatch_rejected_under_sync(self):
    def absent_on_pull():
      data_clk = Stream([True, False, True, False])
      data = when(data_clk, [10, 20, 30, 40])
      pull_p = Stream([True, True, True, False])
      push_p = Stream([False, False, True, True])
      return buffer(data, pull_p, push_p, size=2)

    with self.assertRaisesRegex(ClockError, 'buffer input'):
      Scheduler.run(absent_on_pull, horizon=4, timing=Timing.SYNC)
    bad_g = scheduler.build_graph(absent_on_pull, timing=Timing.SYNC)
    with self.assertRaisesRegex(ClockError, 'buffer input'):
      Scheduler.run_graph(bad_g, horizon=4)
    with self.assertRaisesRegex(ValueError, 'mandatory under Timing.SYNC'):
      Scheduler.run(
          absent_on_pull,
          horizon=4,
          timing=Timing.SYNC,
          clock_calculus=False,
      )

  def test_absent_checks_use_identity_not_equality(self):
    @dataclasses.dataclass(frozen=True)
    class _AmbiguousEq:
      value: int

      def __eq__(self, other: object) -> bool:
        del other
        raise ValueError('truth value of array-like eq is ambiguous')

    @psyre_comb
    def identity(x: Any) -> Any:
      return x

    eq_all = test_utils.EqAll('sentinel')
    amb = _AmbiguousEq(7)

    for sem in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(timing=sem):
        for payload in (eq_all, amb):
          c_out = Scheduler.run(
              lambda p=payload: identity(Stream(p)),
              horizon=2,
              timing=sem,
          )
          self.assertLen(c_out, 2)
          self.assertIs(c_out[0], payload)
          self.assertIs(c_out[1], payload)

          sw_out = Scheduler.run(
              lambda p=payload: switch(Stream(True), Stream(p), Stream(0)),
              horizon=2,
              timing=sem,
              optimize=False,
          )
          self.assertIs(sw_out[0], payload)
          self.assertIs(sw_out[1], payload)

          # Reset values must not be mistaken for Absent in Scheduler._run_node.
          def reset_with_payload(p=payload):
            with reset(Stream([p, False], period=[False])):
              return counter(0)

          self.assertEqual(
              Scheduler.run(reset_with_payload, horizon=3, timing=sem),
              [0, 1, 2],
          )

  def test_ring_buffer_bottom_slots_and_strict_bounds(self):
    with self.assertRaisesRegex(ValueError, 'size must be >= 1'):
      common_primitives.RingBuffer(0)
    with self.assertRaisesRegex(ValueError, 'size must be >= 1'):
      common_primitives.RingBuffer(True)

    buf = common_primitives.RingBuffer(2)
    self.assertTrue(all(slot is Bottom for slot in buf.slots))
    # Empty buffer underflows without moving push_idx or leaking Bottom.
    with self.assertRaisesRegex(BufferError, 'RingBuffer underflow'):
      buf.push()
    self.assertEqual(buf.push_idx, 0)

    # Sentinels are rejected on pull without mutating slots or pull_idx.
    for sentinel, name in ((Absent, 'Absent'), (Bottom, 'Bottom')):
      with self.assertRaisesRegex(TypeError, f'cannot contain {name}'):
        buf.pull(sentinel)
    self.assertEqual(buf.pull_idx, 0)
    self.assertTrue(all(slot is Bottom for slot in buf.slots))

    # Valid None payload occupies slot 0 cleanly (distinct from Bottom).
    buf.pull(None)
    self.assertIsNone(buf.slots[0])
    self.assertIs(buf.slots[1], Bottom)
    buf.pull(42)
    # Full buffer overflows on slot 0 holding None (leaves state intact).
    with self.assertRaisesRegex(BufferError, 'RingBuffer overflow'):
      buf.pull(99)
    self.assertEqual(buf.pull_idx, 0)
    self.assertIsNone(buf.slots[0])

    # Drain wraps around and clears drained slots back to Bottom.
    self.assertIsNone(buf.push())
    self.assertIs(buf.slots[0], Bottom)
    buf.pull(77)
    self.assertEqual(buf.push(), 42)
    self.assertIs(buf.slots[1], Bottom)
    self.assertEqual(buf.push(), 77)
    self.assertTrue(all(slot is Bottom for slot in buf.slots))
    with self.assertRaisesRegex(BufferError, 'RingBuffer underflow'):
      buf.push()

    # clear() rewinds non-zero wrapped cursors and wipes slots in place.
    slots_ref = buf.slots
    self.assertEqual((buf.pull_idx, buf.push_idx), (1, 1))
    buf.pull(88)
    buf.clear()
    self.assertIs(buf.slots, slots_ref)
    self.assertEqual((buf.pull_idx, buf.push_idx), (0, 0))
    self.assertTrue(buf.is_empty)
    self.assertTrue(all(slot is Bottom for slot in buf.slots))
    buf.clear()
    self.assertTrue(buf.is_empty)

    # Identity-based sentinel check tolerates objects with custom `__eq__`.
    tok = test_utils.EqAll()
    eq_buf = common_primitives.RingBuffer(1)
    eq_buf.pull(tok)
    with self.assertRaisesRegex(BufferError, 'RingBuffer overflow'):
      eq_buf.pull(tok)
    self.assertIs(eq_buf.push(), tok)

  def test_none_as_stream_value_and_mux_default(self):
    def none_prog():
      sel = Stream(['A', 'B', None, 'C', 'A', None])
      cond = Stream([False, True, False, True, True, False])
      vals = Stream([None, 1, None, 2, None, 3])
      return {
          'sw_default_none': switch(sel, {'A': 10, None: 20}, default=None),
          'm_default_none': merge(
              sel,
              {'A': when(sel, 10, values='A')},
              default=None,
          ),
          'when_none': when(sel, vals, values=None),
          'fby_none': fby(None, vals),
          'cur_none': current(cond, vals, default=None),
          'const_none': Stream(None),
      }

    for opt in (False, True):
      for sem in (Timing.SYNC, Timing.ASYNC):
        with self.subTest(optimize=opt, timing=sem):
          res = Scheduler.run(
              none_prog, horizon=6, timing=sem, optimize=opt
          )
          self.assertEqual(
              res['sw_default_none'], [10, None, 20, None, 10, 20]
          )
          self.assertEqual(
              res['m_default_none'], [10, None, None, None, 10, None]
          )
          expected_when = (
              [Absent, Absent, None, Absent, Absent, 3]
              if sem == Timing.SYNC
              else [None, 3]
          )
          self.assertEqual(res['when_none'], expected_when)
          self.assertEqual(res['fby_none'], [None, None, 1, None, 2, None])
          self.assertEqual(res['cur_none'], [None, 1, 1, 2, None, None])
          self.assertEqual(res['const_none'], [None] * 6)

    self.assertTrue(is_present([None, Absent, Bottom], 0))
    self.assertFalse(is_absent([None, Absent, Bottom], 0))
    self.assertFalse(is_bottom([None, Absent, Bottom], 0))
    self.assertEqual(present_values([None, Absent, 1, Bottom]), [None, 1])

    # Explicit `default=None` must still be rejected alongside bool mux/lookup.
    for fn_op in (merge, switch):
      with self.assertRaisesRegex(ValueError, 'does not accept default='):
        Scheduler.run(
            lambda op=fn_op: op(Stream(True), 1, 2, default=None), horizon=1
        )
      lk = common.MergeSelector(is_boolean=True)
      with self.assertRaisesRegex(ValueError, 'either lookup or default'):
        Scheduler.run(
            lambda op=fn_op, lk=lk: op(
                Stream(True), 1, 2, lookup=lk, default=None
            ),
            horizon=1,
        )

  def test_bottom_guards_on_trace_and_selectors(self):
    # `pad_bottom=True` and sparse `trace()` must not be observable during
    # Stage 1 or Stage 2 tasks.
    dyn = SlotChannel(Stream())
    sparse_dyn = SlotChannel(Stream(), sparse=True)

    def stage1_trace_probe():
      with self.assertRaisesRegex(RuntimeError, 'after a Scheduler run'):
        dyn.trace(2, pad_bottom=True)
      with self.assertRaisesRegex(RuntimeError, 'after a Scheduler run'):
        sparse_dyn.trace(2)
      return Stream(1)

    Scheduler.run(stage1_trace_probe, horizon=2, timing=Timing.SYNC)

    @psyre_comb
    def stage2_trace_probe(x):
      with self.assertRaisesRegex(RuntimeError, 'after a Scheduler run'):
        dyn.trace(2, pad_bottom=True)
      with self.assertRaisesRegex(RuntimeError, 'after a Scheduler run'):
        sparse_dyn.trace(2)
      with self.assertRaisesRegex(RuntimeError, 'Stage-2 step is active'):
        Scheduler.current().traces()
      return x

    self.assertEqual(
        Scheduler.run(
            lambda: stage2_trace_probe(Stream([1, 2])),
            horizon=2,
            timing=Timing.SYNC,
        ),
        [1, 2],
    )

    # `prepare_when` and `_prepare_mux` reject `Absent`/`Bottom` tag keys.
    class _RawMapping(Mapping[Any, Any]):

      def __init__(self, pairs: tuple[tuple[Any, Any], ...]):
        self._pairs = pairs

      def __getitem__(self, key: Any) -> Any:
        for k, v in self._pairs:
          if k is key:
            return v
        raise KeyError(key)

      def __iter__(self) -> Iterator[Any]:
        return (k for k, _ in self._pairs)

      def __len__(self) -> int:
        return len(self._pairs)

    for sentinel, name in ((Absent, 'Absent'), (Bottom, 'Bottom')):
      with self.assertRaisesRegex(TypeError, f'cannot contain {name}'):
        Scheduler.run(
            lambda s=sentinel: when(Stream(1), 1, values=s), horizon=1
        )
      with self.assertRaisesRegex(TypeError, f'cannot contain {name}'):
        Scheduler.run(
            lambda s=sentinel: switch(
                Stream(1), _RawMapping(((s, 1),))
            ),
            horizon=1,
        )

  def test_fby_step_o1_matches_chained_fby_and_pre(self):
    def run_pair(
        n: int,
        start_seq: list[Any],
        init_seq: list[Any],
        j_seq: list[Any],
        *,
        is_pre: bool = False,
    ) -> tuple[list[Any], list[Any]]:
      async def run_one() -> tuple[list[Any], list[Any]]:
        h = len(start_seq)
        sched = Scheduler(timing=Timing.SYNC)
        tok = common.active_scheduler.set(sched)
        try:
          # Direct O(1) multi-stage fby_step.
          i_dir = Stream()
          j_dir = Stream()
          i_ch = SlotChannel(i_dir)
          j_ch = SlotChannel(j_dir)
          for k, (iv, jv) in enumerate(zip(init_seq, j_seq)):
            i_ch.push(iv, k)
            j_ch.push(jv, k)
          o_dir = Stream()
          o_ch = SlotChannel(o_dir)
          gen_dir = sync_primitives.fby_step(
              StreamPort(o_dir, o_ch),
              None if is_pre else StreamPort(i_dir, i_ch),
              StreamPort(j_dir, j_ch),
              n=n,
          )
          await anext(gen_dir)
          for st in start_seq:
            await gen_dir.asend(st)
          await gen_dir.aclose()

          # Reference chain of `n` synchronous 1-stage `fby_step_1` delays.
          stage_s, stage_ch = j_dir, j_ch
          for _ in range(n):
            next_s = Stream()
            next_ch = SlotChannel(next_s)
            ref_gen = sync_primitives.fby_step_1(
                StreamPort(next_s, next_ch),
                None if is_pre else StreamPort(i_dir, i_ch),
                StreamPort(stage_s, stage_ch),
            )
            await anext(ref_gen)
            for st in start_seq:
              await ref_gen.asend(st)
            await ref_gen.aclose()
            stage_s, stage_ch = next_s, next_ch
          return o_ch.trace(h), stage_ch.trace(h)
        finally:
          common.active_scheduler.reset(tok)

      return asyncio.run(run_one())

    start_seq = [
        True,
        Absent,
        False,
        False,
        True,
        Absent,
        True,
        False,
        False,
        False,
        Absent,
        False,
        True,
        False,
        False,
        False,
    ]
    init_seq = [
        10,
        Absent,
        99,
        99,
        Absent,
        Absent,
        None,
        99,
        99,
        99,
        Absent,
        99,
        'hi',
        99,
        99,
        99,
    ]
    j_seq = [
        1,
        Absent,
        Absent,
        2,
        3,
        Absent,
        None,
        4,
        Absent,
        5,
        Absent,
        6,
        7,
        8,
        9,
        10,
    ]
    for n in (1, 2, 3, 5, 8):
      for is_pre in (False, True):
        with self.subTest(n=n, is_pre=is_pre):
          got, ref = run_pair(n, start_seq, init_seq, j_seq, is_pre=is_pre)
          self.assertEqual(len(got), len(ref))
          for g_v, r_v in zip(got, ref):
            if g_v is Absent or r_v is Absent:
              self.assertIs(g_v, r_v)
            else:
              self.assertEqual(g_v, r_v)

    # High-depth fby/pre inside Scheduler.run (with reset mid-run).
    def deep_fby():
      rst = Stream.once(100)
      with reset(rst):
        c = counter(0)
        return fby(7, c, n=64), pre(c, n=64)

    fb_tr, pr_tr = Scheduler.run(
        deep_fby, horizon=170, timing=Timing.SYNC
    )
    self.assertEqual(fb_tr[:64], [7] * 64)
    self.assertEqual(fb_tr[64:100], list(range(36)))
    self.assertEqual(fb_tr[100:164], [7] * 64)
    self.assertEqual(fb_tr[164:], list(range(6)))
    self.assertEqual(pr_tr[:64], [None] * 64)
    self.assertEqual(pr_tr[64:100], list(range(36)))
    self.assertEqual(pr_tr[100:164], [None] * 64)
    self.assertEqual(pr_tr[164:], list(range(6)))

  def test_sliding_window_eviction_and_logging(self):
    # 1. Single-reader feedback loop & 0-reader unused dynamic node stay bounded
    # while unprobed intermediate streams evict consumed slots.
    observed_mid_lens: list[int] = []
    observed_dead_lens: list[int] = []
    tracked: dict[str, Stream] = {}

    @psyre_comb
    def probe_step(x):
      sched = Scheduler.current()
      if 'mid' in tracked:
        ch = sched.channel_of(tracked['mid'])
        assert ch is not None
        observed_mid_lens.append(ch.buffered_len)
      if 'dead' in tracked:
        ch = sched.channel_of(tracked['dead'])
        assert ch is not None
        observed_dead_lens.append(ch.buffered_len)
      return x + 1

    def evict_prog():
      dead = counter(0) + 100
      tracked['dead'] = dead
      acc = fby(0, lambda: nxt)
      mid = acc + 1
      tracked['mid'] = mid
      nxt = probe_step(mid)
      return nxt

    out = Scheduler.run(
        evict_prog, horizon=250, timing=Timing.SYNC, optimize=False
    )
    self.assertEqual(out[0], 2)
    self.assertEqual(out[-1], 500)
    self.assertTrue(all(length <= 2 for length in observed_mid_lens))
    self.assertTrue(all(length == 0 for length in observed_dead_lens))

    # 2. Multi-reader fanout (including `x + x` sharing the same stream twice).
    def fanout_prog():
      x = counter(1) * 3
      return (x + x) + fby(0, x)

    for sem in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(fanout_timing=sem):
        res = Scheduler.run(fanout_prog, horizon=60, timing=sem)
        expected = [
            6 * (k + 1) + (0 if k == 0 else 3 * k) for k in range(60)
        ]
        self.assertEqual(res, expected)

    # 3. `post(n)` rewind across repeated resets (including subclocked `match`).
    def post_reset_prog():
      rst = Stream.periodic([False], [False, False, False, True])
      with reset(rst):
        x = counter(0)
        p1 = post(x, n=1)
        p2 = post(x, n=2)
      return p1, p2

    for sem in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(post_reset_timing=sem):
        p1, p2 = Scheduler.run(
            post_reset_prog, horizon=12, timing=sem, optimize=False
        )
        # `rst` fires at ticks 4 and 8, so `x` is [0,1,2,3, 0,1,2,3, 0,1,2,3].
        # Rewind checks ensure `post(x, n=1/2)` safely reads back across resets
        # without losing lookahead slots to sliding-window eviction.
        self.assertFalse(Scheduler.deadlocked)
        self.assertEqual(p1[:8], [1, 2, 3, 0, 1, 2, 3, 0])
        self.assertEqual(p2[:8], [2, 3, 0, 1, 2, 3, 0, 1])

    def subclock_post_reset_prog():
      gate = Stream.periodic([], [True, False, True])
      rst = Stream.periodic([False, False, False], [False, True, False, False])
      with reset(rst):
        with match(gate) as m:
          with case(True):
            sub_x = counter(10)
            m.out = post(sub_x, n=1)
          with case(False):
            m.out = -1
      return m.out

    sub_sync = Scheduler.run(
        subclock_post_reset_prog, horizon=15, timing=Timing.SYNC
    )
    self.assertFalse(Scheduler.deadlocked)
    # `rst` fires at ticks 4 (latched onto tick 5), 8, and 12; `sub_x` ticks on
    # `gate=True` (0, 2, 3, 5, 6, 8, 9, 11, 12, 14) with values
    # [10, 11, 12, 10, 11, 10, 11, 12, 10, 11], so `post(sub_x, n=1)` yields:
    self.assertEqual(
        sub_sync,
        [11, -1, 12, 10, -1, 11, 10, -1, 11, 12, -1, 10, 11, -1, Bottom],
    )

    # 4. Custom `@psyre_loop` rewinding `port.index` back to 0 must NOT have
    # its input stream evicted.
    @psyre_loop
    async def replay_first(o_port, i_port):
      val = await pull(i_port)
      o_port.push(val)
      if i_port.index >= 4:
        i_port.index = 0

    def loop_prog():
      src = counter(10)
      return replay_first(src)

    self.assertEqual(
        Scheduler.run(loop_prog, horizon=10, timing=Timing.SYNC),
        [10, 11, 12, 13, 10, 11, 12, 13, 10, 11],
    )

    # 5. Direct evicted channel checks: `trace()` and `try_pull_ready()` raise.
    ev_s = Stream()
    ev = SlotChannel(ev_s)
    ev_port = StreamPort(ev_s, ev)
    ev.configure_eviction([ev_port])
    ev.push(10, 0)
    ev.push(20, 1)
    self.assertEqual(ev_port.try_pull_ready(), 10)
    with self.assertRaisesRegex(RuntimeError, 'evicted intermediate stream'):
      ev.trace(2)
    ev_port.index = 0
    with self.assertRaisesRegex(RuntimeError, 'already evicted'):
      ev_port.try_pull_ready()

    # 6. `skip_absent` ahead of push drops skipped slots without stalling GC.
    sa_s = Stream()
    sa_ch = SlotChannel(sa_s)
    sa_port = StreamPort(sa_s, sa_ch)
    sa_ch.configure_eviction([sa_port])
    sa_port.skip_absent()
    sa_port.skip_absent()
    sa_ch.push(Absent, 0)
    sa_ch.push(Absent, 1)
    self.assertEqual(sa_ch.buffered_len, 0)
    self.assertEqual(sa_ch.pushed_count, 2)
    sa_ch.push(42, 2)
    self.assertEqual(sa_port.try_pull_ready(), 42)
    self.assertEqual(sa_ch.buffered_len, 0)

    # 8. INFO-level trace dump was removed from Scheduler; DEBUG still logs.
    records: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):

      def emit(self, record: logging.LogRecord) -> None:
        records.append(record)

    handler = _CaptureHandler()
    logger.addHandler(handler)
    try:
      logger.setLevel(logging.INFO)
      Scheduler.run(lambda: counter(0) + 1, horizon=3, timing=Timing.SYNC)
      self.assertEqual(
          [r for r in records if r.levelno == logging.INFO], []
      )
      records.clear()
      logger.setLevel(logging.DEBUG)
      Scheduler.run(lambda: counter(0) + 1, horizon=2, timing=Timing.SYNC)
      self.assertTrue(
          any(r.levelno == logging.DEBUG for r in records),
          'Expected DEBUG logs when logger level is DEBUG.',
      )
    finally:
      logger.removeHandler(handler)
      logger.setLevel(logging.WARNING)

  def test_current_subclock_and_runtime_presence_check(self):
    # 1. Subclocked `current` holds `memory` instead of leaking `Absent` when
    #    `b_stream` is truthy and `i_stream` is `Absent`.
    def subclock_holds_memory():
      nat = counter(0, name='nat')
      is_odd = (nat % 2) == 1
      odd = when(is_odd, nat, name='odd')
      none_sub = when(
          Stream([False, True, False, True, False, True]),
          Stream([9, None, 9, 42, 9, None]),
      )
      return {
          'cur_odd': current(is_odd, odd, default=0),
          'cur_true_odd': current(True, odd, default=-1),
          'cur_even_odd': current(~is_odd, odd, default=99),
          'cur_none_payload': current(True, none_sub, default=7),
          'cur_none_default': current(True, odd, default=None),
      }

    res = Scheduler.run(
        subclock_holds_memory, horizon=6, timing=Timing.SYNC
    )
    self.assertEqual(res['cur_odd'], [0, 1, 1, 3, 3, 5])
    self.assertEqual(res['cur_true_odd'], [-1, 1, 1, 3, 3, 5])
    self.assertEqual(res['cur_even_odd'], [99, 99, 99, 99, 99, 99])
    self.assertEqual(res['cur_none_payload'], [7, None, None, 42, 42, None])
    self.assertEqual(res['cur_none_default'], [None, 1, 1, 3, 3, 5])

    # 2. Subclocked `current` with initial `Absent` tick initializes on tick 1.
    def subclocked_init_after_absent():
      c = Stream([False, True, True, True])
      b = when(c, Stream([False, False, True, False]))
      d = when(c, Stream([99, 88, 77, 66]))
      sub_i = when(c, Stream([10, 20, 30, 40]))
      with reset(when(c, False)):
        return current(b, sub_i, default=d)

    self.assertEqual(
        Scheduler.run(
            subclocked_init_after_absent,
            horizon=4,
            timing=Timing.SYNC,
        ),
        [Absent, 88, 30, 30],
    )

    # 3. Faster dynamic `i_stream` than `b_stream` is rejected statically by
    #    mandatory `SYNC` clock analysis (even via `run_graph` after
    #    `mark_resets_lowered`).
    def faster_dynamic_b_absent():
      c = Stream([False, True, False, True])
      b = when(c, True, name='slow_b')
      x = counter(0, name='fast_i')
      with reset(when(c, False)):
        return current(b, x, default=-1)

    with self.assertRaisesRegex(ClockError, 'current input fast_i'):
      Scheduler.run(
          faster_dynamic_b_absent, horizon=4, timing=Timing.SYNC
      )
    reset_g = scheduler.build_graph(
        faster_dynamic_b_absent, timing=Timing.SYNC
    )
    reset_g.mark_resets_lowered(Timing.SYNC)
    with self.assertRaisesRegex(ClockError, 'current input fast_i'):
      Scheduler.run_graph(reset_g, horizon=4)

    # 4. Polymorphic static `i_stream` inside subclocked `current`.
    def static_input_with_absent_b():
      c = Stream([False, True, False, True])
      with reset(when(c, False)):
        return current(when(c, True), Stream(42), default=-1)

    self.assertEqual(
        Scheduler.run(
            static_input_with_absent_b,
            horizon=4,
            timing=Timing.SYNC,
        ),
        [Absent, 42, Absent, 42],
    )

    # 5. Early-EOF `post` producer when `b_stream` is `Absent` yields `Absent`.
    def eof_post_when_b_absent():
      c = Stream([True, True, False, False])
      cnt = counter(10)
      b = when(c, Stream([True, False, False, False]))
      with reset(when(c, False)):
        p = post(when(c, cnt))
        return current(b, p, default=-1)

    self.assertEqual(
        Scheduler.run(
            eof_post_when_b_absent, horizon=4, timing=Timing.SYNC
        ),
        [11, 11, Absent, Absent],
    )

  def test_counter_tick_enable_and_initial_absent_recovery(self):
    def prog():
      en = Stream([False, True, False, True, True, False, True])
      return {
          'default_tick': counter(start=0),
          'gated': counter(start=0, tick=en),
          'stall': counter(start=5, tick=False),
          'clamped': counter(start=0, max_val=2, tick=en),
          'positional_max': counter(10, 12),
      }

    res = Scheduler.run(prog, horizon=7, timing=Timing.SYNC)
    self.assertEqual(res['default_tick'], [0, 1, 2, 3, 4, 5, 6])
    self.assertEqual(res['gated'], [0, 0, 1, 1, 2, 3, 3])
    self.assertEqual(res['stall'], [5, 5, 5, 5, 5, 5, 5])
    self.assertEqual(res['clamped'], [0, 0, 1, 1, 2, 2, 2])
    self.assertEqual(res['positional_max'], [10, 11, 12, 12, 12, 12, 12])

    # Subclocked `counter` initializes cleanly on its first active tick (1).
    def subclocked_absent_start():
      c = Stream([False, True, False, True, True])
      init_s = when(c, Stream([99, 10, 99, 20, 30]))
      en_s = when(c, Stream([False, True, False, False, True]))
      with reset(when(c, False)):
        return counter(start=init_s, tick=en_s)

    self.assertEqual(
        Scheduler.run(
            subclocked_absent_start,
            horizon=5,
            timing=Timing.SYNC,
        ),
        [Absent, 10, Absent, 11, 11],
    )

  def test_runtime_hardening_and_fail_fast_contracts(self):
    # Subclocked `prefix_sum` and `scan` initialize cleanly after an `Absent`
    # tick 0 via `lower_resets()`.
    def subclocked_psum():
      c = Stream([False, True, False, True, True])
      d = when(c, [99, 2, 99, 3, 5])
      init = when(c, [99, 10, 99, 99, 99])
      with reset(when(c, False)):
        return prefix_sum(d, start=init)

    self.assertEqual(
        Scheduler.run(
            subclocked_psum,
            horizon=5,
            timing=Timing.SYNC,
        ),
        [Absent, 12, Absent, 15, 20],
    )

    def subclocked_scan():
      c = Stream([False, True, False, True, True])
      d = when(c, [99, 2, 99, 3, 5])
      with reset(when(c, False)):
        return scan(d, op=operator.add)

    self.assertEqual(
        Scheduler.run(
            subclocked_scan,
            horizon=5,
            timing=Timing.SYNC,
        ),
        [Absent, 2, Absent, 5, 10],
    )

    # Outer reset latched across an inactive subclock tick resets `_sequ`.
    def latched_sequ_reset():
      c = Stream([True, False, True, True])
      r = Stream([False, True, False, False])
      d = when(c, Stream([1, 99, 3, 4]))
      with reset(r):
        return prefix_sum(d, start=10)

    self.assertEqual(
        Scheduler.run(
            latched_sequ_reset, horizon=4, timing=Timing.SYNC
        ),
        [11, Absent, 13, 17],
    )

    # User `@psyre_comb` / `@psyre_sequ` callbacks cannot emit `Absent`.
    @psyre_comb
    def bad_comb(x):
      del x
      return Absent

    @psyre_sequ
    def bad_sequ(x):
      del x
      while True:
        yield Absent

    for sem in (Timing.SYNC, Timing.ASYNC):
      for bad_prog in (
          lambda: bad_comb(Stream(1)),
          lambda: bad_sequ(Stream(1)),
      ):
        with self.subTest(bad_sentinel=bad_prog, timing=sem):
          with self.assertRaises(ExceptionGroup) as eg:
            Scheduler.run(bad_prog, horizon=2, timing=sem)
          self.assertTrue(
              any(
                  isinstance(e, TypeError) and 'cannot contain Absent' in str(e)
                  for e in eg.exception.exceptions
              ),
              eg.exception.exceptions,
          )

    # Trace index predicates reject slices, booleans, floats, and strings.
    class _Idx:

      def __index__(self) -> int:
        return 2

    tr = [Absent, Bottom, 42]
    self.assertTrue(is_absent(tr, 0))
    self.assertTrue(is_bottom(tr, 1))
    self.assertTrue(is_present(tr, -1))
    self.assertTrue(is_present(tr, _Idx()))
    for bad_idx in (slice(0, 2), True, False, 1.5, '0'):
      for pred in (is_present, is_absent, is_bottom):
        with self.assertRaises(TypeError):
          pred(tr, bad_idx)  # type: ignore[arg-type]

    # Deadlock cancellation must not dump raw tracebacks to stderr.
    stderr_buf = io.StringIO()
    with contextlib.redirect_stderr(stderr_buf):
      Scheduler.run(
          lambda: when(False, counter()) + 1,
          horizon=4,
          timing=Timing.ASYNC,
      )
    self.assertTrue(Scheduler.deadlocked)
    self.assertEqual(stderr_buf.getvalue(), '')

    # Exported primitive dispatchers expose non-empty docstrings.
    for op_name in (
        'buffer',
        'counter',
        'current',
        'fby',
        'ifthenelse',
        'merge',
        'morph',
        'post',
        'pre',
        'prefix_sum',
        'scan',
        'switch',
        'when',
        'whennot',
    ):
      self.assertTrue(getattr(common, op_name).__doc__, op_name)

    # MergeSelector.arms is immutable via MappingProxyType.
    ms = common.MergeSelector(is_boolean=False, arms={(False, 1): 0})
    self.assertIsInstance(ms.arms, types.MappingProxyType)
    with self.assertRaises(TypeError):
      ms.arms[(False, 2)] = 1  # type: ignore[index]

    # Stage-1 validation for scan op, empty mux mapping, decorators, run_graph.
    existing = Stream([1, 2])
    with self.assertRaisesRegex(TypeError, 'callable'):
      common.prepare_scan(existing, op=42)  # type: ignore[arg-type]
    with self.assertRaisesRegex(ValueError, 'at least one branch'):
      common.prepare_merge(existing, {})
    with self.assertRaisesRegex(ValueError, 'at least one branch'):
      common.prepare_switch(existing, {})
    for dec in (psyre_loop, psyre_comb, common.psyre_sequ):
      with self.assertRaisesRegex(TypeError, 'callable'):
        dec(42)  # type: ignore[arg-type]
    with self.assertRaisesRegex(ValueError, r'psyre_comb nout must be'):
      psyre_comb(nout=0)

    g = scheduler.build_graph(lambda: counter(0, name='c'))
    with self.assertRaisesRegex(TypeError, 'bare str'):
      Scheduler.run_graph(g, streams='c')
    with self.assertRaises(ValueError):
      Scheduler.run_graph(g, horizon=-1)
    for bad_h in (-1, True, False):
      with self.assertRaises(ValueError):
        existing.trace(bad_h)

    # pull()/pull_all() outside an active Scheduler fail fast with RuntimeError.
    async def _pull_outside_scheduler() -> None:
      tok = common.active_scheduler.set(None)
      try:
        s = Stream()
        port = StreamPort(s, SlotChannel(s))
        with self.assertRaisesRegex(RuntimeError, 'active Scheduler'):
          await pull(port)
        with self.assertRaisesRegex(RuntimeError, 'active Scheduler'):
          await common.pull_all(port)
      finally:
        common.active_scheduler.reset(tok)

    asyncio.run(_pull_outside_scheduler())
    self.assertFalse(hasattr(Scheduler, 'pull_all'))

  def test_identity_cast_and_pytree_pack_unpack_primitives(self):
    class _BrokenEq:

      def __eq__(self, other):
        raise RuntimeError('__eq__ must not be called by is_/is_not')

    class _Pair(NamedTuple):
      left: Any
      right: Any

    @dataclasses.dataclass(frozen=True)
    class _Box:
      vals: tuple[Any, ...]
      tag: str

    payload_lib.register_pytree_node(
        _Box, lambda b: (b.vals, b.tag), lambda tag, ch: _Box(tuple(ch), tag)
    )
    self.addCleanup(payload_lib.unregister_pytree_node, _Box)

    tok_a, tok_b = _BrokenEq(), _BrokenEq()
    pair_a, pair_b = [1, 2], [1, 2]

    def prog():
      gate = Stream([True, False, True])
      objs = when(gate, Stream([tok_a, tok_b, None]))
      lhs = Stream([pair_a, pair_a, pair_b])
      rhs = Stream([pair_a, pair_b, pair_b])
      nums = when(gate, Stream([0, 3, -2]))
      floats = common.to_float(nums)
      ints = common.to_int(Stream([1.9, -2.7, 0.0]))
      bools = common.to_bool(nums)

      u0, u1 = common.unpack_stream(common.pack_stream((ints, 99)), 2)
      nested = common.pack_stream({
          'pair': _Pair(floats, bools),
          'box': _Box((floats,), 'k'),
          'sl': slice(0, when(gate, ints), 1),
      })
      unpacked = common.unpack_stream(
          nested,
          {'pair': _Pair(0, 0), 'box': _Box((0,), 'k'), 'sl': slice(0, 0, 0)},
      )
      return (
          common.is_(objs, None),
          common.is_not(lhs, rhs),
          floats,
          ints,
          bools,
          u0,
          u1,
          unpacked['pair'].left,
          unpacked['box'].vals[0],
          unpacked['sl'].stop,
          common.unpack_stream(common.pack_stream({}), {}),
          common.unpack_stream(common.pack_stream({'only': ints}), {'only': 0})[
              'only'
          ],
          common.unpack_stream(ints, 'leaf'),
      )

    sync_res = Scheduler.run(prog, horizon=3, timing=Timing.SYNC)
    expected = (
        [False, Absent, True],
        [False, True, False],
        [0.0, Absent, -2.0],
        [1, -2, 0],
        [False, Absent, True],
        [1, -2, 0],
        [99, 99, 99],
        [0.0, Absent, -2.0],
        [0.0, Absent, -2.0],
        [1, Absent, 0],
        {},
        [1, -2, 0],
        [1, -2, 0],
    )
    self.assertEqual(sync_res, expected)

    # Cache-free pure CSE on identical pack_stream / unpack_stream specs.
    def cse_prog():
      a, b = Stream([1, 2]), Stream([3, 4])
      p1, p2 = common.pack_stream((a, b)), common.pack_stream((a, b))
      d1 = common.unpack_stream(
          common.pack_stream({'x': a, 'y': b}), {'x': 0, 'y': 0}
      )
      d2 = common.unpack_stream(
          common.pack_stream({'x': a, 'y': b}), {'x': 0, 'y': 0}
      )
      return p1, p2, d1['x'], d2['x']

    g_opt = scheduler.build_graph(cse_prog, optimize=True)
    self.assertIs(g_opt.output[0], g_opt.output[1])
    self.assertIs(g_opt.output[2], g_opt.output[3])

    for bad_spec in (0, -2, True):
      with self.assertRaises(ValueError):
        scheduler.build_graph(
            lambda sp=bad_spec: common.unpack_stream(Stream((1, 2)), sp)
        )
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    with self.assertRaisesRegex(ValueError, 'Cyclic container'):
      scheduler.build_graph(lambda: common.unpack_stream(Stream([1]), cyclic))
    for bad_val, spec in (
        ((1, 2, 3), (0, 0)),
        ({'a': 1}, {'a': 0, 'b': 0}),
        ((1, 2), _Pair(0, 0)),
        (_Box((1,), 'wrong'), _Box((0,), 'k')),
    ):
      def _bad(v=bad_val, sp=spec):
        res = common.unpack_stream(Stream.constant(v), sp)
        return res.vals if isinstance(res, _Box) else res

      with self.assertRaises(ExceptionGroup) as eg_ctx:
        Scheduler.run(_bad, horizon=1)
      self.assertTrue(
          any(isinstance(e, ValueError) for e in eg_ctx.exception.exceptions)
      )

  def test_counter_mod_val_wrapping_and_validation(self):
    def prog():
      rst = Stream([False, False, False, False, True, False])
      with reset(rst):
        c_wrap = counter(mod_val=3)
      c_start = counter(
          start=5,
          tick=Stream([True, False, True, True, True, True]),
          mod_val=4,
      )
      return c_wrap, c_start

    c_wrap, c_start = Scheduler.run(prog, horizon=6, timing=Timing.SYNC)
    self.assertEqual(c_wrap, [0, 1, 2, 0, 0, 1])
    self.assertEqual(c_start, [1, 2, 2, 3, 0, 1])

    for kwargs in (
        {'max_val': 3, 'mod_val': 4},
        {'start': -1, 'mod_val': 4},
        {'mod_val': 0},
        {'mod_val': -2},
    ):
      with self.assertRaises(ValueError):
        scheduler.build_graph(lambda kw=kwargs: counter(**kw))

    with self.assertRaises(ExceptionGroup) as eg_ctx:
      Scheduler.run(
          lambda: counter(start=Stream([-1, 0]), mod_val=4), horizon=1
      )
    self.assertTrue(
        any(isinstance(e, ValueError) for e in eg_ctx.exception.exceptions)
    )

  def test_prefix_sum_first_tick_init_and_ir_introspection(self):
    # `prefix_sum` without `start` initializes from the first tick (no `0 + x`).
    out_str = Scheduler.run(
        lambda: prefix_sum(Stream(['a', 'b', 'c'])),
        horizon=3,
        timing=Timing.SYNC,
    )
    self.assertEqual(out_str, ['a', 'ab', 'abc'])

    out_neg0 = Scheduler.run(
        lambda: prefix_sum(Stream([-0.0, -0.0, 1.5])),
        horizon=3,
        timing=Timing.SYNC,
    )
    self.assertEqual(math.copysign(1.0, out_neg0[0]), -1.0)
    self.assertEqual(out_neg0[2], 1.5)

    def rst_prog():
      data = Stream([10, 20, 5, 7])
      with reset(Stream([False, False, True, False])):
        return prefix_sum(data)

    self.assertEqual(
        Scheduler.run(rst_prog, horizon=4, timing=Timing.SYNC),
        [10, 30, 5, 12],
    )

    # `@psyre_comb` outside `build_graph()` still raises `RuntimeError`.
    @psyre_comb
    def add_one(x):
      return x + 1

    with self.assertRaisesRegex(RuntimeError, 'Stage 1|build_graph'):
      add_one(1)
    step_fn = common.get_step_func(add_one)
    self.assertIsNotNone(step_fn)

    # `buffer` in `_VALUE_FORWARD_PORTS`, `Node` port helpers, `input_streams`,
    # `ClockAnalysis.covers`, and module-level `BlockHandle` inspection.
    observed: dict[str, Any] = {}

    def ir_prog():
      ext = Stream(name='ext')
      cond = Stream([True, False], name='cond')
      buf = buffer(cond, True, True, size=2)
      cnt = counter(0, max_val=5, tick=True)
      psum1 = prefix_sum(ext)
      wn = when(cond, ext, negated=True)
      with match(cond) as m:
        with case(True):
          m.out = ext
          arm_outs = block_active_arm_outputs(m)
          observed['arm_keys'] = None if arm_outs is None else set(arm_outs)
        with case(False):
          m.out = Stream(0)
      observed['arm_after'] = block_active_arm_outputs(m)
      observed['merged_keys'] = set(block_merged_outputs(m))
      return buf, cnt, psum1, add_one(m.out), wn

    g = scheduler.build_graph(ir_prog, optimize=False)
    self.assertEqual(observed['arm_keys'], {'out'})
    self.assertIsNone(observed['arm_after'])
    self.assertEqual(observed['merged_keys'], {'out'})
    self.assertLen(g.input_streams(), 1)
    self.assertTrue(g.is_bool_stream(g.output[0]))
    clks = check_clocks(g)
    self.assertTrue(clks.covers(g))

    buf_n = g.producer(g.output[0])
    cnt_n = g.producer(g.output[1])
    psum_n = g.producer(g.output[2])
    comb_n = g.producer(g.output[3])
    wn_n = g.producer(g.output[4])
    assert buf_n is not None and cnt_n is not None
    assert psum_n is not None and comb_n is not None and wn_n is not None
    self.assertEqual(buf_n.builtin_op(), 'buffer')
    self.assertEqual(buf_n.value_forward_args(), (buf_n.inputs[0],))
    self.assertEqual(
        buf_n.bool_control_args(), (buf_n.inputs[1], buf_n.inputs[2])
    )
    self.assertEqual(
        cnt_n.data_input_args(), (cnt_n.inputs[0], cnt_n.inputs[2])
    )
    self.assertEqual(cnt_n.bool_control_args(), (cnt_n.inputs[1],))
    self.assertEqual(psum_n.data_input_args(), (psum_n.inputs[0],))
    self.assertEqual(wn_n.bool_control_args(), (wn_n.inputs[0],))
    self.assertIsNone(buf_n.comb_func())
    self.assertIsNone(comb_n.builtin_op())
    self.assertIs(
        comb_n.comb_func(),
        getattr(add_one, '__wrapped__', common.unwrap_inst_func(step_fn)),
    )

  def test_combinators_and_trace_helpers(self):
    class _Slot(NamedTuple):
      val: Any
      flag: Any

    class _Pair(NamedTuple):
      a: Any
      b: Any

    class _CustomBox:

      def __init__(self, left: Any, right: Any, tag: str):
        self.left = left
        self.right = right
        self.tag = tag

    register_pytree_node(
        _CustomBox,
        lambda b: ((b.left, b.right), b.tag),
        lambda tag, xs: _CustomBox(xs[0], xs[1], tag),
    )
    self.addCleanup(unregister_pytree_node, _CustomBox)

    def prog():
      en = Stream([True, False, True, True, False])
      st = fby_pytree(
          _Slot(val=0, flag=False),
          lambda: _Slot(val=st.val + 10, flag=~st.flag),
          enable=en,
      )
      box = fby_pytree(
          _CustomBox(1, 2, 'ok'),
          lambda: _CustomBox(box.left + 1, box.right + 2, 'ok'),
      )
      sel = mux_pytree(
          Stream([True, False, True, False, True]),
          _Pair(st.val, st.flag),
          _Pair(-1, True),
      )
      red = tree_reduce(
          [Stream(1), Stream(2), Stream(3), Stream(4), Stream(5)],
          operator.add,
      )
      with self.assertRaisesRegex(ValueError, 'do not match'):
        fby_pytree((), (Stream(1), Stream(2)))
      with self.assertRaisesRegex(ValueError, 'do not match'):
        fby_pytree((0, 1), (Stream(1),))
      with self.assertRaisesRegex(ValueError, 'do not match'):
        fby_pytree((0, 1), (Stream(1), (Stream(2),)))
      with self.assertRaisesRegex(ValueError, 'do not match'):
        mux_pytree(en, _Pair(1, 2), (1, 2))
      with self.assertRaisesRegex(ValueError, 'do not match'):
        mux_pytree(en, (1, 2), (1, (2, 3)))
      with self.assertRaisesRegex(RuntimeError, 'outside a Scheduler run'):
        slice_trace_at((), 0)
      self.assertEqual(box.tag, 'ok')
      return _Pair(sel, (red, box.left, box.right))

    out = Scheduler.run(prog, horizon=5, timing=Timing.SYNC)
    self.assertEqual(out.a.a, [0, -1, 10, -1, 30])
    self.assertEqual(out.a.b, [False, True, True, True, True])
    self.assertEqual(out.b[0], [15] * 5)
    self.assertEqual(out.b[1], [1, 2, 3, 4, 5])
    self.assertEqual(out.b[2], [2, 4, 6, 8, 10])

    t2 = slice_trace_at(out, 2)
    self.assertEqual(t2, _Pair(_Pair(10, True), (15, 3, 6)))
    self.assertEqual(slice_trace_at({'k': [7, 8]}, 1), {'k': 8})

    with self.assertRaisesRegex(TypeError, 'integer'):
      slice_trace_at([1, 2], True)
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      tree_reduce([], operator.add)
    with self.assertRaisesRegex(TypeError, 'sequence of streams'):
      tree_reduce('abc', operator.add)
    with self.assertRaisesRegex(TypeError, 'sequence of streams'):
      tree_reduce({'a': 1, 'b': 2}, operator.add)

  def test_pytree_combinator_review_edge_cases(self):
    class _Slot(NamedTuple):
      val: Any
      flag: Any

    # Deferred `fby_pytree` with `enable=None` and literal leaves (including
    # `slice(..., step=None)`), plus reordered dict keys in `fby_pytree` and
    # `mux_pytree`.
    def prog():
      slot = fby_pytree(
          _Slot(0, False), lambda: _Slot(slot.val + 1, True)
      )
      sl = fby_pytree(
          slice(0, 10), lambda: slice(sl.start + 1, sl.stop + 1)
      )
      reordered = fby_pytree(
          {'a': 1, 'b': 10},
          lambda: {'b': reordered['b'] + 10, 'a': reordered['a'] + 1},
      )
      muxed = mux_pytree(
          Stream([True, False, True]),
          {'a': 1, 'b': 2},
          {'b': 20, 'a': 10},
      )
      with self.assertRaisesRegex(ValueError, 'do not match'):
        fby_pytree({'a': 0, 'b': 1}, {'b': (2, 3), 'a': 1})
      with self.assertRaisesRegex(ValueError, 'do not match'):
        mux_pytree(Stream(True), {'a': 1, 'b': 2}, {'b': (20,), 'a': 10})
      return slot, (sl.start, sl.stop, sl.step), reordered, muxed

    slot_out, (sl_start, sl_stop, sl_step), reordered_out, muxed_out = (
        Scheduler.run(prog, horizon=3, timing=Timing.SYNC)
    )
    self.assertEqual(slot_out.val, [0, 1, 2])
    self.assertEqual(slot_out.flag, [False, True, True])
    self.assertEqual(sl_start, [0, 1, 2])
    self.assertEqual(sl_stop, [10, 11, 12])
    self.assertEqual(sl_step, [None, None, None])
    self.assertEqual(reordered_out, {'a': [1, 2, 3], 'b': [10, 20, 30]})
    self.assertEqual(muxed_out, {'a': [1, 10, 1], 'b': [2, 20, 2]})

    # Nested zero-arg thunk with `enable` must be rejected by `force_thunk`
    # (both top-level and inside a deferred PyTree container).
    with self.assertRaisesRegex(TypeError, 'Nested Stage-1 thunks'):
      Scheduler.run(
          lambda: fby_pytree(
              0, lambda: (lambda: Stream(1)), enable=Stream(True)
          ),
          horizon=2,
          timing=Timing.SYNC,
      )
    with self.assertRaisesRegex(TypeError, 'Nested Stage-1 thunks'):
      Scheduler.run(
          lambda: fby_pytree(
              (0,), lambda: (lambda: Stream(1),), enable=Stream(True)
          ),
          horizon=2,
          timing=Timing.SYNC,
      )

    # Combining `enable` with `n != 1` raises `ValueError` (including empty
    # PyTrees).
    for init_v, next_v in ((0, Stream([10, 20])), ((), ())):
      with self.assertRaisesRegex(ValueError, 'enable with n=2'):
        scheduler.build_graph(
            lambda iv=init_v, nv=next_v: fby_pytree(
                iv, nv, enable=Stream(True), n=2
            )
        )

    # Non-Stream temporal `enable` (`list`, `StaticWord`, `StaticSequence`) and
    # `StaticWord`/`StaticSequence` leaves in `next_val` route through
    # `resolve_stream` rather than `Stream.constant`.
    en_seq = Stream.periodic([], [True, False]).static_sequence
    assert en_seq is not None
    en_word_seq = Stream.periodic(
        [], [True, False, True, False]
    ).static_sequence
    assert en_word_seq is not None
    en_word = en_word_seq.period
    val_seq = Stream.periodic([], [10, 20, 30, 40]).static_sequence
    assert val_seq is not None
    val_word = val_seq.period

    def literal_enable_prog():
      vals = Stream([10, 20, 30, 40])
      e_list = fby_pytree(0, vals, enable=[True, False, True, False])
      e_word = fby_pytree(0, vals, enable=en_word)
      e_seq = fby_pytree(0, vals, enable=en_seq)
      v_word = fby_pytree(0, val_word, enable=Stream(True))
      v_seq = fby_pytree(0, val_seq, enable=Stream(True))
      v_def = fby_pytree(0, lambda: val_word, enable=Stream(True))
      return e_list, e_word, e_seq, v_word, v_seq, v_def

    e_list, e_word, e_seq, v_word, v_seq, v_def = Scheduler.run(
        literal_enable_prog, horizon=4, timing=Timing.SYNC
    )
    self.assertEqual(e_list, [0, 10, 10, 30])
    self.assertEqual(e_word, [0, 10, 10, 30])
    self.assertEqual(e_seq, [0, 10, 10, 30])
    self.assertEqual(v_word, [0, 10, 20, 30])
    self.assertEqual(v_seq, [0, 10, 20, 30])
    self.assertEqual(v_def, [0, 10, 20, 30])

    # Empty PyTrees validate active `GraphBuilder`, `n`, and reject deferred
    # `next_val` (while eager empty PyTrees emit zero nodes).
    with self.assertRaisesRegex(RuntimeError, 'Stage 1|build_graph'):
      fby_pytree((), ())
    with self.assertRaisesRegex(RuntimeError, 'Stage 1|build_graph'):
      mux_pytree(True, (), ())
    for bad_n in (0, -1, True):
      with self.assertRaises(ValueError):
        scheduler.build_graph(lambda bn=bad_n: fby_pytree((), (), n=bn))
    with self.assertRaisesRegex(ValueError, 'deferred next_val on empty'):
      scheduler.build_graph(lambda: fby_pytree((), lambda: ()))
    g_empty = scheduler.build_graph(lambda: fby_pytree((), ()))
    self.assertEqual(g_empty.output, ())
    self.assertEmpty(g_empty.nodes)

    # Multi-leaf `fby_pytree` and `mux_pytree` resolve thunk and resettable
    # literal `enable`/`cond` once and share the resulting `Stream`.
    calls = {'en': 0, 'cond': 0}

    def _en_thunk():
      calls['en'] += 1
      return counter(0) % 2 == 0

    def _cond_thunk():
      calls['cond'] += 1
      return counter(0) % 2 == 0

    g_thunk = scheduler.build_graph(
        lambda: (
            fby_pytree((0, 0), (1, 2), enable=_en_thunk),
            mux_pytree(_cond_thunk, (10, 20), (30, 40)),
        ),
        optimize=False,
    )
    self.assertEqual(calls, {'en': 1, 'cond': 1})
    self.assertLen([n for n in g_thunk.nodes if n.op == 'counter'], 2)
    fby_nodes = [g_thunk.producer(s) for s in g_thunk.output[0]]
    assert fby_nodes[0] is not None and fby_nodes[1] is not None
    fby_mux0 = g_thunk.producer(fby_nodes[0].inputs[1])
    fby_mux1 = g_thunk.producer(fby_nodes[1].inputs[1])
    assert fby_mux0 is not None and fby_mux1 is not None
    self.assertIs(fby_mux0.inputs[0], fby_mux1.inputs[0])
    mux0, mux1 = (g_thunk.producer(s) for s in g_thunk.output[1])
    assert mux0 is not None and mux1 is not None
    self.assertIs(mux0.inputs[0], mux1.inputs[0])

    def _reset_lit_prog():
      with reset(Stream([False, True, False])):
        a = fby_pytree((0, 0), (1, 2), enable=[True, False])
        b = mux_pytree([True, False], (10, 20), (30, 40))
        return a, b

    g_lit = scheduler.build_graph(_reset_lit_prog, optimize=False)
    self.assertLen([n for n in g_lit.nodes if n.is_static_stream()], 2)

    with self.assertRaisesRegex(TypeError, 'must resolve to a Stream'):
      scheduler.build_graph(
          lambda: fby_pytree((0, 0), (1, 2), enable=lambda: True)
      )
    with self.assertRaisesRegex(TypeError, 'must resolve to a Stream'):
      scheduler.build_graph(
          lambda: mux_pytree(lambda: True, (1, 2), (3, 4))
      )

    # Single-leaf `mux_pytree` also resolves temporal literal `cond` via
    # `resolve_stream` (consistent with multi-leaf `mux_pytree`).
    for lit_cond in ([True, False, True, False], en_word, en_seq):
      self.assertEqual(
          Scheduler.run(
              lambda c=lit_cond: mux_pytree(c, 10, 30),
              horizon=4,
              timing=Timing.SYNC,
          ),
          [10, 30, 10, 30],
      )
    with self.assertRaises(ValueError):
      scheduler.build_graph(lambda: mux_pytree([], 10, 30))
    with self.assertRaises(TypeError):
      scheduler.build_graph(lambda: mux_pytree((Stream(True),), 10, 30))

    # `slice_trace_at` rejects cyclic containers but allows shared DAG nodes.
    shared = {'k': [7, 8]}
    self.assertEqual(slice_trace_at((shared, shared), 1), ({'k': 8}, {'k': 8}))
    cyc: dict[str, Any] = {}
    cyc['self'] = (cyc,)
    with self.assertRaisesRegex(ValueError, 'Cyclic container'):
      slice_trace_at(cyc, 0)

  def test_stage_two_sibling_merge_fusion(self):
    # 1. Independent sibling `merge`s sharing `(sel, lookup)` fuse into one
    # Stage-2 task (with zero Stage-1 IR changes), including under subclocked
    # `Absent` propagation.
    def multi_output_match():
      outer = Stream.on_base([True, False, True, True, False, True])
      sel = Stream.on_base(['A', 'B', 'B', 'A', 'A', 'B'])
      with match(outer) as om:
        om.x = 0
        om.y = 0
        om.z = 0
        with case(True):
          with match(sel) as im:
            with case('A'):
              im.x = counter(start=1)
              im.y = counter(start=10)
              im.z = counter(start=100)
            with case('B'):
              im.x = -1
              im.y = -2
              im.z = -3
          om.x, om.y, om.z = im.x, im.y, im.z
        with case(False):
          pass
      return om.x, om.y, om.z

    g = scheduler.build_graph(multi_output_match, timing=Timing.SYNC)
    lowered = scheduler.lower_resets(g, check_clocks(g))
    order = scheduler.causal_node_order(lowered)
    groups, member_ids = scheduler._group_sibling_merges(lowered, order)  # pylint: disable=protected-access
    self.assertLen(groups, 2)
    self.assertEqual(sorted(len(grp) for grp in groups.values()), [3, 3])
    self.assertLen(member_ids, 6)
    self.assertEqual(
        Scheduler.run_graph(g, horizon=6),
        (
            [1, 0, -1, 2, 0, -1],
            [10, 0, -2, 11, 0, -2],
            [100, 0, -3, 101, 0, -3],
        ),
    )

    # 2. Causality convexity guard: sibling `merge`s with an instantaneous
    # dependency between them MUST NOT fuse into one task (no deadlock!).
    def dependent_sibling_merges():
      sel = Stream.on_base([True, False, True, False])
      a_t = when(sel, counter(start=1))
      a_f = whennot(sel, Stream(0))
      m1 = merge(sel, a_t, a_f)
      b_t = when(sel, m1 * 10)
      b_f = whennot(sel, m1 + 5)
      m2 = merge(sel, b_t, b_f)
      return m1, m2

    g_dep = scheduler.build_graph(
        dependent_sibling_merges, timing=Timing.SYNC, optimize=False
    )
    dep_groups, _ = scheduler._group_sibling_merges(  # pylint: disable=protected-access
        g_dep, scheduler.causal_node_order(g_dep)
    )
    self.assertEmpty(dep_groups)
    self.assertEqual(
        Scheduler.run_graph(g_dep, horizon=4),
        ([1, 0, 3, 0], [10, 5, 30, 5]),
    )
    self.assertFalse(Scheduler.deadlocked)

    # 3. `post` EOF isolation: a `merge` with a `post`-truncated arm is
    # excluded so its early EOF never truncates a non-`post` sibling.
    def post_sibling_merges():
      sel = Stream.on_base([True, False, True, False])
      with match(sel) as m:
        with case(True):
          m.full = counter(start=1)
          m.short = post(counter(start=10), 1)
        with case(False):
          m.full = 0
          m.short = 0
      return m.full, m.short

    g_post = scheduler.build_graph(
        post_sibling_merges, timing=Timing.SYNC
    )
    post_groups, _ = scheduler._group_sibling_merges(  # pylint: disable=protected-access
        g_post, scheduler.causal_node_order(g_post)
    )
    self.assertEmpty(post_groups)
    full_tr, short_tr = Scheduler.run_graph(g_post, horizon=4)
    self.assertEqual(full_tr, [1, 0, 2, 0])
    self.assertEqual(short_tr, [11, 0, Bottom, Bottom])

    # 4. Unhandled discrete tag still raises `KeyError` from fused merges.
    def missing_tag_merges():
      sel = Stream.on_base(['A', 'BAD'])
      m1 = merge(sel, {'A': when(sel, Stream(1), values='A')})
      m2 = merge(sel, {'A': when(sel, Stream(2), values='A')})
      return m1, m2

    with self.assertRaises(ExceptionGroup) as cm:
      Scheduler.run(missing_tag_merges, horizon=2, timing=Timing.SYNC)
    self.assertTrue(
        any(isinstance(exc, KeyError) for exc in cm.exception.exceptions)
    )


if __name__ == '__main__':
  absltest.main()
