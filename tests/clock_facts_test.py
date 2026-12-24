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
"""Unit tests for `psyre.clock_facts`."""

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.builder import build_graph
from psyre.clock_fact_extractor import extract_graph_facts
from psyre.clock_facts import (
    BASE_CLOCK_KEY,
    ClockFacts,
    ClockKey,
    NEVER_CLOCK_KEY,
    StepKey,
)
from psyre.clock_predicates import (
    BASE_CLOCK_REF,
    ClockContradictionError,
    EqPredicate,
    ExclusivePredicate,
    PeriodicPredicate,
    SynchronizablePredicate,
    on,
)
from psyre.common import (
    Timing,
    WhenSelector,
    counter,
    fby,
    merge,
    psyre_comb,
    reset,
    shift_reg,
    tag_key,
    to_bool,
    when,
)
from psyre.periodic_clock import ALWAYS_TRUE, P
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


def _step(sid: int, *, negated: bool = False, label: str = '') -> StepKey:
  return StepKey.bool_step(sid, negated=negated, label=label or f'c{sid}')


def _make_3pump_db():
  """Builds a fresh `ClockFacts` seeded with the 3-pump `RIGHT_DRAIN` laws."""
  db = ClockFacts()
  c_usup = BASE_CLOCK_KEY.on(_step(1, label='usup'))
  c_vsup = BASE_CLOCK_KEY.on(_step(2, label='vsup'))
  c_in = c_usup.on(_step(3, label='is_in'))
  c_load = c_usup.on(_step(3, negated=True, label='is_in'))
  c_right1 = c_load.on(_step(4, negated=True, label='sel1'))
  c_ping = c_vsup.on(_step(5, label='ping'))
  c_pong = c_vsup.on(_step(5, negated=True, label='ping'))
  db.add_eq(c_in, c_ping)
  db.add_exclusive(c_usup, c_pong)
  db.add_partition(c_vsup, c_ping, c_pong)
  return db, c_usup, c_vsup, c_in, c_load, c_right1, c_ping, c_pong


class ClockFactsCoreTest(absltest.TestCase):

  def test_step_key_boolean_tag_mixed_and_presence(self):
    b_true = StepKey.bool_step(7, label='b')
    b_false = StepKey(
        selector_id=7,
        selector=WhenSelector(
            is_boolean=True, values=frozenset({tag_key(False)})
        ),
        label='b',
    )
    self.assertEqual(b_true.negate(), b_false)
    self.assertTrue(b_true.is_disjoint_from(b_false))
    self.assertTrue(b_true.is_complement_of(b_false))
    self.assertEqual(str(b_true), 'on(b)')
    self.assertEqual(str(b_false), 'on(~b)')

    s_tag1 = StepKey(
        selector_id=7,
        selector=WhenSelector(is_boolean=False, values=frozenset({tag_key(1)})),
        label='b',
    )
    s_not_true_tag = StepKey(
        selector_id=7,
        selector=WhenSelector(
            is_boolean=False, values=frozenset({tag_key(True)}), negated=True
        ),
        label='b',
    )
    self.assertFalse(b_true.is_disjoint_from(s_tag1))
    self.assertFalse(b_true.is_complement_of(s_not_true_tag))

    s_tag2 = StepKey(
        selector_id=7,
        selector=WhenSelector(is_boolean=False, values=frozenset({tag_key(2)})),
        label='b',
    )
    self.assertTrue(s_tag1.is_disjoint_from(s_tag2))
    self.assertFalse(s_tag1.is_complement_of(s_tag2))
    self.assertTrue(s_tag1.is_complement_of(s_tag1.negate()))

    pres = StepKey.bool_step(7, is_presence=True, label='x')
    self.assertFalse(pres.selector.is_boolean)
    self.assertEqual(str(pres), 'clock(x)')
    self.assertEqual(str(pres.negate()), '~clock(x)')
    self.assertFalse(pres.is_disjoint_from(b_false))
    self.assertTrue(pres.is_complement_of(pres.negate()))

  def test_congruence_tie_break_subclock_and_contradictions(self):
    db = ClockFacts()
    c1 = BASE_CLOCK_KEY.on(_step(1, label='a'))
    c2 = BASE_CLOCK_KEY.on(_step(2, label='b'))
    s3 = _step(3, label='c')
    db.add_eq(c2, c1)
    self.assertEqual(db.find(c2), c1)
    c1_c, c2_c = c1.on(s3), c2.on(s3)
    db.add_subclock(c1_c, c1)
    db.add_subclock(c2_c, c2)
    self.assertTrue(db.are_equal(c1_c, c2_c))
    self.assertEqual(db.eq_class_members(c1_c), frozenset({c1_c, c2_c}))

    x = BASE_CLOCK_KEY.on(_step(10, label='x'))
    y = BASE_CLOCK_KEY.on(_step(11, label='y'))
    db.add_subclock(x, y)
    db.add_subclock(y, x)
    self.assertTrue(db.are_equal(x, y))

    p0 = BASE_CLOCK_KEY.on(_step(12, label='p0'))
    db.add_partition(p0)
    self.assertTrue(db.are_equal(p0, NEVER_CLOCK_KEY))
    p1 = BASE_CLOCK_KEY.on(_step(13, label='p1'))
    db.add_partition(p1, x)
    self.assertTrue(db.are_equal(p1, x))
    self.assertNotIn((p1, (x,)), db._partitions)  # pylint: disable=protected-access

    unreg = c2_c.on(_step(99, label='u'))
    self.assertTrue(db.is_subclock(unreg, c1))

    with self.assertRaises(ClockContradictionError):
      ClockFacts().add_eq(BASE_CLOCK_KEY, NEVER_CLOCK_KEY)
    db_eb = ClockFacts()
    db_eb.add_exclusive(BASE_CLOCK_KEY, BASE_CLOCK_KEY)
    with self.assertRaises(ClockContradictionError):
      db_eb.saturate()
    db_disj = ClockFacts()
    db_disj.add_subclock(BASE_CLOCK_KEY, c1)
    db_disj.add_subclock(
        BASE_CLOCK_KEY, BASE_CLOCK_KEY.on(c1.steps[0].negate())
    )
    with self.assertRaises(ClockContradictionError):
      db_disj.saturate()

    db_x = ClockFacts()
    db_x.add_subclock(x, c1)
    db_x.add_subclock(x, BASE_CLOCK_KEY.on(_step(1, negated=True, label='a')))
    self.assertTrue(db_x.are_equal(x, NEVER_CLOCK_KEY))

  def test_3pump_exclusivity_partition_and_label_invariance(self):
    db, c_usup, c_vsup, c_in, c_load, c_right1, c_ping, c_pong = (
        _make_3pump_db()
    )
    self.assertTrue(db.are_exclusive(c_right1, c_vsup))
    self.assertTrue(db.are_exclusive(NEVER_CLOCK_KEY, BASE_CLOCK_KEY))
    self.assertTrue(db._is_partition(c_vsup, (c_ping, c_pong)))  # pylint: disable=protected-access
    self.assertTrue(db._is_partition(c_usup, (c_in, c_load)))  # pylint: disable=protected-access

    k1_z = ClockKey(steps=(_step(1, label='z'), _step(2, label='x')))
    k1_a = ClockKey(steps=(_step(1, label='a'), _step(2, label='x')))
    km = ClockKey(steps=(_step(1, label='m'), _step(3, label='y')))
    db_lbl = ClockFacts()
    db_lbl.add_exclusive(k1_z, km)
    self.assertTrue(db_lbl.are_exclusive(k1_a, km))

  def test_are_exclusive_polynomial_with_many_base_partitions(self):
    db = ClockFacts()
    keys = []
    for i in range(1, 300):
      pos = BASE_CLOCK_KEY.on(_step(i, label=f'b{i}'))
      neg = BASE_CLOCK_KEY.on(_step(i, negated=True, label=f'b{i}'))
      db.add_partition(BASE_CLOCK_KEY, pos, neg)
      keys.append((pos, neg))
    self.assertFalse(db.are_exclusive(keys[0][0], keys[1][0]))
    self.assertTrue(db.are_exclusive(keys[0][0], keys[0][1]))

  def test_offset_and_periodic_congruence_chaining_and_subtraction(self):
    db = ClockFacts()
    c_in = ClockKey(steps=(_step(1, label='in'),))
    s_west = ClockKey(steps=(_step(10, label='west'),))
    s_north = ClockKey(steps=(_step(11, label='north'),))
    s_mid = ClockKey(steps=(_step(12, label='mid'),))
    s_2 = ClockKey(steps=(_step(13, label='two'),))
    s_diff_rst = ClockKey(steps=(_step(14, label='diff_rst'),))

    db.add_offset(c_in, s_west, 1)
    db.add_offset(c_in, s_north, 1)
    db.add_offset(c_in, s_mid, 1)
    db.add_offset(s_mid, s_2, 1)
    db.add_offset(c_in, s_diff_rst, 1, reset_ids=(99,))

    self.assertTrue(db.are_equal(s_west, s_north))
    self.assertTrue(db.are_equal(s_west, s_mid))
    self.assertFalse(db.are_equal(s_west, s_diff_rst))
    off2 = db.get_offset(c_in, s_2)
    self.assertIsNotNone(off2)
    self.assertEqual(off2.stages, 2)

    d1 = ClockKey(steps=(_step(15, label='d1'),))
    d3 = ClockKey(steps=(_step(16, label='d3'),))
    db.add_offset(c_in, d1, 1)
    db.add_offset(c_in, d3, 3)
    sub_off = db.get_offset(d1, d3)
    self.assertIsNotNone(sub_off)
    self.assertEqual(sub_off.stages, 2)

    p1 = ClockKey(steps=(_step(20, label='p1'),))
    p2 = ClockKey(steps=(_step(21, label='p2'),))
    p3 = ClockKey(steps=(_step(22, label='p3'),))
    p_in = ClockKey(steps=(_step(23, label='p_in'),))
    db.add_periodic(p1, P('(tf)*'))
    db.add_periodic(p2, P('(tf)*'))
    db.add_periodic(p3, P('(tf)*'), reset_ids=(7,))
    db.add_periodic(p_in, P('(tf)*'), on=p1)
    self.assertTrue(db.are_equal(p1, p2))
    self.assertFalse(db.are_equal(p1, p3))
    pf_flat = db.get_periodic(p_in, on=BASE_CLOCK_KEY)
    self.assertIsNotNone(pf_flat)
    self.assertEqual(pf_flat.word, P('(tf3)*'))

  def test_offset_and_periodic_exclusivity_and_always_true_under_reset(self):
    db, _, c_vsup, _, _, c_right1, _, _ = _make_3pump_db()
    d_right1 = ClockKey(steps=(_step(50, label='d_right1'),))
    stutter = ClockKey(steps=(_step(51, label='stutter'),))
    db.add_offset(c_right1, d_right1, 1)
    db.add_offset(c_vsup, stutter, 1)
    self.assertTrue(db.are_exclusive(d_right1, stutter))
    self.assertFalse(db.are_exclusive(c_right1, stutter))

    q0 = BASE_CLOCK_KEY.on(_step(60, label='q0'))
    q1 = BASE_CLOCK_KEY.on(_step(61, label='q1'))
    db.add_periodic(q0, P('(tf)*'))
    db.add_periodic(q1, P('(ft)*'))
    self.assertTrue(db.are_exclusive(q0, q1))

    c_once = BASE_CLOCK_KEY.on(_step(62, label='once'))
    c_dead = c_once.on(_step(63, label='dead'))
    db.add_periodic(c_once, P('t(f)*'))
    db.add_periodic(c_dead, P('f(t)*'), on=c_once)
    self.assertTrue(db.are_equal(c_dead, NEVER_CLOCK_KEY))

    # `ALWAYS_TRUE` is 1-periodic, so `target == on` holds even under resets.
    r_base = BASE_CLOCK_KEY.on(_step(64, label='r_base'))
    r_sub = BASE_CLOCK_KEY.on(_step(65, label='r_sub'))
    r_par = BASE_CLOCK_KEY.on(_step(66, label='r_par'))
    db.add_periodic(r_base, ALWAYS_TRUE, reset_ids=(9,))
    db.add_periodic(r_sub, ALWAYS_TRUE, on=r_par, reset_ids=(9,))
    self.assertTrue(db.are_equal(r_base, BASE_CLOCK_KEY))
    self.assertTrue(db.are_equal(r_sub, r_par))

  def test_offset_subclocks_never_on_and_get_offset_soundness(self):
    ka = BASE_CLOCK_KEY.on(_step(1, label='a'))
    kb = BASE_CLOCK_KEY.on(_step(2, label='b'))
    ke = BASE_CLOCK_KEY.on(_step(3, label='e'))

    db = ClockFacts()
    db.add_offset(ka, kb, 1, on=ke)
    self.assertTrue(db.is_subclock(ka, ke))
    self.assertTrue(db.is_subclock(kb, ke))
    # `get_offset` fast paths require `src <= on` (no `src == (f)*` shortcut).
    self.assertIsNone(db.get_offset(BASE_CLOCK_KEY, BASE_CLOCK_KEY, on=ke))
    self.assertIsNone(
        db.get_offset(
            BASE_CLOCK_KEY, NEVER_CLOCK_KEY, on=NEVER_CLOCK_KEY, stages=1
        )
    )
    self.assertEqual(db.get_offset(ka, ka, on=ke).stages, 0)

    # Empty `on` collapses both source and target to `NEVER_CLOCK_KEY`.
    db_nev = ClockFacts()
    db_nev.add_offset(ka, kb, 1, on=NEVER_CLOCK_KEY)
    self.assertTrue(db_nev.are_equal(ka, NEVER_CLOCK_KEY))
    self.assertTrue(db_nev.are_equal(kb, NEVER_CLOCK_KEY))

    db_bad = ClockFacts()
    db_bad.add_offset(BASE_CLOCK_KEY, kb, 0, on=NEVER_CLOCK_KEY)
    with self.assertRaises(ClockContradictionError):
      db_bad.saturate()

  def test_diff_constraints_periodic_bounds_and_contradictions(self):
    db = ClockFacts()
    a = ClockKey(steps=(_step(1, label='a'),))
    b = ClockKey(steps=(_step(2, label='b'),))
    c = ClockKey(steps=(_step(3, label='c'),))
    # pylint: disable=protected-access
    db._add_synchronizable(a, b, bound=2, strict=False)
    db._add_synchronizable(b, c, bound=3, strict=True)
    self.assertTrue(db._precedes(a, b))
    self.assertFalse(db._strictly_precedes(a, b))
    self.assertTrue(db._strictly_precedes(b, c))
    self.assertTrue(db._strictly_precedes(a, c))
    self.assertEqual(db.synchronization_bound(a, c), (0, 5, True))

    # Antisymmetry: precedes(x, y) & precedes(y, x) => eq(x, y).
    x = ClockKey(steps=(_step(10, label='x'),))
    y = ClockKey(steps=(_step(11, label='y'),))
    db._add_synchronizable(x, y)
    db._add_synchronizable(y, x)
    self.assertTrue(db.are_equal(x, y))

    # Periodic causal and buffer derivation.
    c_end = ClockKey(steps=(_step(12, label='end'),))
    c_next = ClockKey(steps=(_step(13, label='next'),))
    db.add_periodic(c_end, P('f2(tf2)*'))
    db.add_periodic(c_next, P('f3(tf2)*'))
    self.assertTrue(db._strictly_precedes(c_end, c_next))
    self.assertEqual(db.synchronization_bound(c_end, c_next), (0, 1, True))

    # Negative cycle contradiction raises ClockContradictionError.
    bad = ClockFacts()
    u = ClockKey(steps=(_step(20, label='u'),))
    v = ClockKey(steps=(_step(21, label='v'),))
    bad._add_diff_ns(u, v, -1)
    bad._add_diff_ns(v, u, -1)
    with self.assertRaises(ClockContradictionError):
      bad.saturate()
    # pylint: enable=protected-access

  def test_self_offset_cycles_and_strict_contradictions(self):
    ka = BASE_CLOCK_KEY.on(_step(1, label='a'))
    kb = BASE_CLOCK_KEY.on(_step(2, label='b'))
    kd = BASE_CLOCK_KEY.on(_step(3, label='d'))
    ke = BASE_CLOCK_KEY.on(_step(4, label='e'))

    db = ClockFacts()
    db.add_offset(ka, ka, 1)
    db.add_offset(ka, kd, 2)
    db.saturate()
    self.assertTrue(db.are_equal(ka, NEVER_CLOCK_KEY))
    self.assertTrue(db.are_equal(kd, NEVER_CLOCK_KEY))

    db_per_bad = ClockFacts()
    db_per_bad.add_offset(ka, ka, 1)
    db_per_bad.add_periodic(ka, P('(tf)*'))
    with self.assertRaises(ClockContradictionError):
      db_per_bad.saturate()

    db_sub_dead = ClockFacts()
    db_sub_dead.add_offset(ka, ka, 1, on=ke)
    db_sub_dead.add_periodic(ka, P('(tf)*'), on=ke)
    db_sub_dead.saturate()
    self.assertTrue(db_sub_dead.are_equal(ka, NEVER_CLOCK_KEY))

    db_cyc = ClockFacts()
    db_cyc.add_offset(ka, kb, 1)
    db_cyc.add_offset(kb, ka, 1)
    db_cyc.add_offset(ka, kd, 2)
    db_cyc.saturate()
    self.assertTrue(db_cyc.are_equal(ka, NEVER_CLOCK_KEY))
    self.assertTrue(db_cyc.are_equal(kb, NEVER_CLOCK_KEY))
    self.assertTrue(db_cyc.are_equal(kd, NEVER_CLOCK_KEY))

    # pylint: disable=protected-access
    db_sb = ClockFacts()
    db_sb._add_synchronizable(BASE_CLOCK_KEY, BASE_CLOCK_KEY, strict=True)
    with self.assertRaises(ClockContradictionError):
      db_sb.saturate()

    db_st_neg = ClockFacts()
    db_st_neg._add_synchronizable(ka, kb, strict=True)
    db_st_neg._add_diff_ns(kb, kd, -1)
    with self.assertRaises(ClockContradictionError):
      db_st_neg.saturate()
    # pylint: enable=protected-access

  def test_reset_scoped_bounds_strict_closure_and_verify_predicate(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    c = Stream(True, name='c')
    ka = BASE_CLOCK_KEY.on(_step(a.id, label='a'))
    kb = BASE_CLOCK_KEY.on(_step(b.id, label='b'))
    kc = BASE_CLOCK_KEY.on(_step(c.id, label='c'))
    ref_map = {BASE_CLOCK_REF: BASE_CLOCK_KEY, on(a): ka, on(b): kb, on(c): kc}
    resolve = ref_map.__getitem__

    db = ClockFacts()
    db.add_subclock(kc, kb)
    db.add_offset(ka, kb, 1, on=BASE_CLOCK_KEY, reset_ids=(99,))
    self.assertEqual(
        db.synchronization_bound(ka, kb, reset_ids=(99,)), (0, 1, True)
    )
    self.assertIsNone(db.synchronization_bound(ka, kb))
    self.assertTrue(db._strictly_precedes(ka, kb))  # pylint: disable=protected-access
    self.assertTrue(db._strictly_precedes(ka, kc))  # pylint: disable=protected-access
    self.assertIsNone(db.get_offset(ka, kb, stages=1, reset_ids=()))
    self.assertIsNotNone(db.get_offset(ka, kb, stages=1, reset_ids=(99,)))
    # Separate reset scope inherits global subclocks without leaking rst=(99,).
    db._add_synchronizable(kb, kc, reset_ids=(42,))  # pylint: disable=protected-access
    self.assertIsNone(db.synchronization_bound(ka, kb, reset_ids=(42,)))

    # Non-associative strict composition deterministically proves `a < d`.
    db_fw = ClockFacts()
    kd = BASE_CLOCK_KEY.on(_step(4, label='d'))
    # pylint: disable=protected-access
    db_fw._add_diff_ns(ka, kb, -1)
    db_fw._add_diff_ns(kb, ka, 1)
    db_fw._add_synchronizable(kc, kb, bound=1)
    db_fw._add_synchronizable(kc, kd, strict=True)
    self.assertTrue(db_fw._strictly_precedes(ka, kd))
    # pylint: enable=protected-access

    # `verify_predicate` with the 4 internal predicate dataclasses.
    db_v = ClockFacts()
    db_v.add_predicate(
        SynchronizablePredicate(on(a), on(b), bound=2), resolve
    )
    db_v.add_predicate(
        SynchronizablePredicate(on(b), on(c), strict=True), resolve
    )
    db_v.add_predicate(PeriodicPredicate(on(a), P('(tf)*')), resolve)
    self.assertTrue(
        db_v.verify_predicate(
            SynchronizablePredicate(on(a), on(c), strict=True), resolve
        )[0]
    )
    self.assertTrue(
        db_v.verify_predicate(
            SynchronizablePredicate(on(a), on(c)), resolve
        )[0]
    )
    self.assertTrue(
        db_v.verify_predicate(PeriodicPredicate(on(a), P('(tf)*')), resolve)[0]
    )
    ok_bad, msg = db_v.verify_predicate(
        SynchronizablePredicate(on(a), on(b), bound=1), resolve
    )
    self.assertFalse(ok_bad)
    self.assertIn('backlog 2 > bound=1', msg)
    ok_rev, msg_rev = db_v.verify_predicate(
        SynchronizablePredicate(on(b), on(a), bound=2), resolve
    )
    self.assertFalse(ok_rev)
    self.assertIn('min_lag -2 < 0', msg_rev)
    db_v.add_predicate(EqPredicate(on(a), on(a)), resolve)
    self.assertTrue(
        db_v.verify_predicate(EqPredicate(on(a), on(a)), resolve)[0]
    )
    self.assertFalse(
        db_v.verify_predicate(EqPredicate(on(a), on(b)), resolve)[0]
    )
    self.assertFalse(
        db_v.verify_predicate(ExclusivePredicate((on(a), on(b))), resolve)[0]
    )

  def test_never_and_reset_scoped_offset_periodic_edge_cases(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    ka = BASE_CLOCK_KEY.on(_step(a.id, label='a'))
    kb = BASE_CLOCK_KEY.on(_step(b.id, label='b'))
    ref_map = {BASE_CLOCK_REF: BASE_CLOCK_KEY, on(a): ka, on(b): kb}

    db_rst = ClockFacts()
    db_rst.add_offset(BASE_CLOCK_KEY, ka, 1, reset_ids=(99,))
    db_rst.add_offset(BASE_CLOCK_KEY, ka, 2, reset_ids=(99,))
    db_rst.saturate()
    self.assertTrue(db_rst.are_equal(ka, NEVER_CLOCK_KEY))
    self.assertEqual(
        db_rst.get_offset(BASE_CLOCK_KEY, ka, reset_ids=(99,)).stages, 1
    )
    self.assertIsNotNone(
        db_rst.get_offset(BASE_CLOCK_KEY, ka, reset_ids=(99,), stages=2)
    )
    self.assertEqual(
        db_rst.get_periodic(BASE_CLOCK_KEY, reset_ids=(99,)).reset_ids, (99,)
    )
    db_rst.add_periodic(kb, P('(tf)*'), reset_ids=(99,))
    db_rst.add_periodic(kb, P('(ft)*'), reset_ids=(99,))
    with self.assertRaises(ClockContradictionError):
      db_rst.saturate()

    db_back = ClockFacts()
    db_back.add_periodic(ka, P('(tf)*'))
    db_back.add_offset(ka, kb, 1)
    db_back.add_eq(kb, NEVER_CLOCK_KEY)
    with self.assertRaises(ClockContradictionError):
      db_back.saturate()

    db_nev = ClockFacts()
    db_nev.add_eq(ka, NEVER_CLOCK_KEY)
    db_nev.add_eq(kb, NEVER_CLOCK_KEY)
    self.assertEqual(db_nev.synchronization_bound(ka, kb), (0, 0, True))
    self.assertTrue(
        db_nev.verify_predicate(
            SynchronizablePredicate(on(a), on(b), bound=1, strict=True),
            ref_map.__getitem__,
        )[0]
    )
    self.assertIsNotNone(db_nev.get_offset(ka, kb, stages=2))
    self.assertIsNone(db_nev.get_offset(ka, ka, stages=-1))

    kc = BASE_CLOCK_KEY.on(_step(30, label='c'))
    db_nev._add_synchronizable(ka, kb)  # pylint: disable=protected-access
    self.assertTrue(db_nev._precedes(kc, kc.on(_step(31, label='s'))))  # pylint: disable=protected-access

    # Reset-scoped derived periodic offsets propagate global strict precedence,
    # and multi-word reset scopes saturate/sort deterministically.
    db_per = ClockFacts()
    db_per.add_periodic(ka, P('(tf)*'), reset_ids=(99,))
    db_per.add_periodic(kb, P('f(tf)*'), reset_ids=(99,))
    self.assertTrue(db_per._strictly_precedes(ka, kb))  # pylint: disable=protected-access

    for words_a in ((P('t(f)*'), P('(tf)*')), (P('(tf)*'), P('t(f)*'))):
      db_multi = ClockFacts()
      for w in words_a:
        db_multi.add_periodic(ka, w, reset_ids=(99,))
      db_multi.add_periodic(kb, P('(ft)*'), reset_ids=(99,))
      self.assertIsNotNone(
          db_multi.get_offset(ka, kb, reset_ids=(99,), stages=1)
      )
      self.assertEqual(
          db_multi.get_periodic(ka, reset_ids=(99,)).word, P('(tf)*')
      )

    db_det = ClockFacts()
    db_det.add_periodic(ka, P('(tf)*'), on=kc, reset_ids=(99,))
    db_det.add_periodic(ka, P('(tfff)*'), on=BASE_CLOCK_KEY)
    self.assertEqual(db_det.get_periodic(ka).on, BASE_CLOCK_KEY)

    # Universal bounds (`NEVER -> kb`, `km -> BASE`).
    km = ClockKey(root='?m')
    db_pnev = ClockFacts()
    # pylint: disable=protected-access
    db_pnev._add_synchronizable(NEVER_CLOCK_KEY, kb)
    db_pnev._add_synchronizable(km, BASE_CLOCK_KEY)
    self.assertTrue(db_pnev.are_equal(kb, NEVER_CLOCK_KEY))
    self.assertTrue(db_pnev.are_equal(km, BASE_CLOCK_KEY))

    db_dom_sp = ClockFacts()
    db_dom_sp._add_synchronizable(km, kb, strict=True)
    self.assertTrue(db_dom_sp._strictly_precedes(BASE_CLOCK_KEY, kb))
    # pylint: enable=protected-access

    # Offset congruence & sibling-stage `NEVER` propagation under resets.
    for stages_b in (1, 2):
      db_c = ClockFacts()
      db_c.add_offset(kc, ka, 1, reset_ids=(99,))
      db_c.add_offset(kc, kb, stages_b, reset_ids=(99,))
      db_c.add_eq(ka, NEVER_CLOCK_KEY)
      self.assertTrue(db_c.are_equal(kb, NEVER_CLOCK_KEY))

    db_sub_coll = ClockFacts()
    db_sub_coll.add_offset(kc, ka, 3, reset_ids=(99,))
    db_sub_coll.add_offset(kc, kb, 2, reset_ids=(99,))
    db_sub_coll.add_offset(kc, ka, 1, reset_ids=(99,))
    self.assertTrue(db_sub_coll.are_equal(kb, NEVER_CLOCK_KEY))

  def test_query_index_order_and_periodic_offset_prefixes(self):
    ks1 = BASE_CLOCK_KEY.on(_step(1, label='s1'))
    ks2 = BASE_CLOCK_KEY.on(_step(2, label='s2'))
    kt1 = BASE_CLOCK_KEY.on(_step(3, label='t1'))
    kt2 = BASE_CLOCK_KEY.on(_step(4, label='t2'))

    off_results = []
    per_results = []
    for order in (
        ((ks1, kt1), (ks2, kt2)),
        ((ks2, kt2), (ks1, kt1)),
    ):
      db_off = ClockFacts()
      for src, tgt in order:
        db_off.add_offset(src, tgt, 1)
      db_off.add_eq(ks1, ks2)
      db_off.add_eq(kt1, kt2)
      off_results.append(db_off.get_offset(ks1, kt1, stages=1))

      db_per = ClockFacts()
      for _, tgt in order:
        db_per.add_periodic(tgt, P('(tf)*'))
      db_per.add_eq(kt1, kt2)
      per_results.append(db_per.get_periodic(kt1))

    self.assertEqual(off_results[0], off_results[1])
    self.assertEqual(per_results[0], per_results[1])

    for w1, w2 in (
        (P('f(tf)*'), P('f3(tf)*')),
        (P('t(ft)*'), P('f2t(ft)*')),
    ):
      db = ClockFacts()
      db.add_periodic(ks1, w1)
      db.add_periodic(ks2, w2)
      fact = db.get_offset(ks1, ks2, stages=2)
      self.assertIsNotNone(fact)
      self.assertEqual(fact.stages, 2)


def _clock_map(graph, mapping):
  """Returns a `stream_clock_key` lookup backed by `{stream_id: ClockKey}`."""
  return lambda s: mapping.get(graph.resolve_stream(s).id, BASE_CLOCK_KEY)


def _bkey(stream, label: str = '', *, negated: bool = False) -> ClockKey:
  return BASE_CLOCK_KEY.on(
      _step(stream.id, negated=negated, label=label or stream.name)
  )


class ExtractGraphFactsTest(absltest.TestCase):

  def test_automatic_ir_fact_extraction(self):
    def prog():
      a = Stream([True, False, True, False], period=[False], name='a')
      b = Stream([False, True, False, True], period=[False], name='b')
      na = ~a
      na.name = 'na'
      ab = a & b
      ab.name = 'ab'
      aob = a | b
      aob.name = 'aob'
      end = Stream([False, False, True, False], period=[False], name='end')
      next_start = fby(False, end, name='next_start')
      x = Stream([1, 2, 3, 4], name='x')
      s1 = shift_reg(x, stages=1, name='s1')
      s2 = shift_reg(x, stages=1, name='s2')
      tag = counter(0, name='tag')
      p0 = tag == 0
      p1 = tag == 1
      p2 = tag == 2
      p0.name, p1.name, p2.name = 'p0', 'p1', 'p2'
      return {
          'a': a,
          'b': b,
          'na': na,
          'ab': ab,
          'aob': aob,
          'end': end,
          'next_start': next_start,
          's1': s1,
          's2': s2,
          'p0': p0,
          'p1': p1,
          'p2': p2,
      }

    g = build_graph(prog, timing=Timing.SYNC)
    out = g.output
    s1_ck = BASE_CLOCK_KEY.on(
        StepKey.bool_step(out['s1'].id, is_presence=True, label='s1')
    )
    s2_ck = BASE_CLOCK_KEY.on(
        StepKey.bool_step(out['s2'].id, is_presence=True, label='s2')
    )

    _to_key = _clock_map(g, {out['s1'].id: s1_ck, out['s2'].id: s2_ck})
    facts = extract_graph_facts(g, _to_key, lambda _: BASE_CLOCK_KEY)
    _bclk = lambda name: _bkey(out[name], name)

    self.assertTrue(facts.are_exclusive(_bclk('a'), _bclk('na')))
    self.assertTrue(
        facts._is_partition(BASE_CLOCK_KEY, (_bclk('a'), _bclk('na')))  # pylint: disable=protected-access
    )
    self.assertTrue(facts.is_subclock(_bclk('ab'), _bclk('a')))
    self.assertTrue(facts.is_subclock(_bclk('ab'), _bclk('b')))
    self.assertTrue(facts.is_subclock(_bclk('a'), _bclk('aob')))
    self.assertTrue(facts.is_subclock(_bclk('b'), _bclk('aob')))
    self.assertEqual(facts.get_periodic(_bclk('ab')).word, P('(f)*'))
    self.assertEqual(facts.get_periodic(_bclk('aob')).word, P('t4(f)*'))
    self.assertTrue(
        facts._strictly_precedes(_bclk('end'), _bclk('next_start'))  # pylint: disable=protected-access
    )
    self.assertEqual(
        facts.synchronization_bound(_bclk('end'), _bclk('next_start')),
        (0, 1, True),
    )
    self.assertTrue(facts.are_equal(_to_key(out['s1']), _to_key(out['s2'])))
    for k1, k2 in (('p0', 'p1'), ('p0', 'p2'), ('p1', 'p2')):
      self.assertTrue(facts.are_exclusive(_bclk(k1), _bclk(k2)))

  def test_extract_graph_facts_edge_cases_and_guards(self):
    @psyre_comb
    def shift_reg(x):  # pylint: disable=redefined-outer-name
      return x

    def prog():
      x = Stream(name='x')
      eos = Stream(name='eos')
      user_s = shift_reg(x)
      eq_list = x == [0, 0]
      cnt = counter(0, name='cnt')
      eq_zero = cnt == 0
      eq_false = cnt == False  # pylint: disable=singleton-comparison
      eq_one = cnt == 1
      next_eos = fby(False, eos, name='next_eos')
      c257 = Stream([True] + [False] * 256, period=[True] + [False] * 256)
      c263 = Stream([True] + [False] * 262, period=[True] + [False] * 262)
      huge_and = c257 & c263
      return {
          'eos': eos,
          'next_eos': next_eos,
          'eq_zero': eq_zero,
          'eq_false': eq_false,
          'eq_one': eq_one,
          'user_s': user_s,
          'eq_list': eq_list,
          'huge_and': huge_and,
      }

    g = build_graph(prog, timing=Timing.SYNC, optimize=False)
    out = g.output
    base_nck = lambda _: BASE_CLOCK_KEY
    facts = extract_graph_facts(g, lambda _: BASE_CLOCK_KEY, base_nck)
    _bclk = lambda k: _bkey(out[k], k)
    self.assertFalse(facts.are_exclusive(_bclk('eq_zero'), _bclk('eq_false')))
    self.assertEqual(
        facts.get_offset(_bclk('eos'), _bclk('next_eos')).stages, 1
    )

    # Mismatched clock on `__eq__` operand emits no bogus exclusion/equality.
    bad_ck = BASE_CLOCK_KEY.on(_step(999, label='bad'))
    mis_facts = extract_graph_facts(
        g, _clock_map(g, {out['eq_one'].id: bad_ck}), base_nck
    )
    self.assertFalse(
        mis_facts.are_exclusive(
            _bclk('eq_zero'), bad_ck.on(_step(out['eq_one'].id, label='eq_one'))
        )
    )

    # Subclocked polymorphic static booleans must NOT equate `on(en)` with base.
    def subclock_poly_prog():
      en = Stream([True, False, True, False], name='en')
      b_dyn = when(en, Stream([True, False], period=[True, False]), name='b')
      or_true = b_dyn | Stream(True)
      or_true.name = 'or_true'
      with reset(False):
        inv_true = ~when(en, Stream(True))
        inv_true.name = 'inv_true'
        fby_true = fby(False, when(en, Stream(True)), name='fby_true')
      return {
          'en': en,
          'b': b_dyn,
          'or_true': or_true,
          'inv_true': inv_true,
          'fby_true': fby_true,
      }

    g_sub = build_graph(subclock_poly_prog, timing=Timing.SYNC, optimize=False)
    out_sub = g_sub.output
    en_ck = _bkey(out_sub['en'], 'en')
    sub_map = _clock_map(
        g_sub,
        {
            out_sub[k].id: en_ck
            for k in ('b', 'or_true', 'inv_true', 'fby_true')
        },
    )
    sub_facts = extract_graph_facts(g_sub, sub_map, lambda n: sub_map(n.output))
    self.assertFalse(sub_facts.are_equal(en_ck, BASE_CLOCK_KEY))
    self.assertTrue(
        sub_facts.are_equal(
            en_ck.on(_step(out_sub['or_true'].id, label='or_true')), en_ck
        )
    )

    # Mismatched clocks on `when`-gated constants emit no equality/exclusion.
    def gated_const_prog():
      tag = Stream(name='tag')
      ga = Stream(name='ga')
      gb = Stream(name='gb')
      c0_a = when(ga, Stream(0), name='c0_a')
      c0_b = when(gb, Stream(0), name='c0_b')
      c1_b = when(gb, Stream(1), name='c1_b')
      return {
          'ga': ga,
          'gb': gb,
          'c0_a': c0_a,
          'c0_b': c0_b,
          'c1_b': c1_b,
          'eq_a0': tag == c0_a,
          'eq_b0': tag == c0_b,
          'eq_b1': tag == c1_b,
      }

    g_gc = build_graph(gated_const_prog, timing=Timing.SYNC, optimize=False)
    o_gc = g_gc.output
    gc_map = _clock_map(
        g_gc,
        {
            o_gc['c0_a'].id: _bkey(o_gc['ga'], 'ga'),
            o_gc['c0_b'].id: _bkey(o_gc['gb'], 'gb'),
            o_gc['c1_b'].id: _bkey(o_gc['gb'], 'gb'),
        },
    )
    gc_facts = extract_graph_facts(g_gc, gc_map, base_nck)
    self.assertFalse(
        gc_facts.are_equal(_bkey(o_gc['eq_a0']), _bkey(o_gc['eq_b0']))
    )
    self.assertFalse(
        gc_facts.are_exclusive(_bkey(o_gc['eq_a0']), _bkey(o_gc['eq_b1']))
    )

  def test_extract_graph_facts_shifts_resets_and_deferred_bool_ops(self):
    def prog():
      alt = Stream([True, False], period=[True, False], name='alt')
      pinned = Stream([True, False], period=[True, False], name='pinned')
      a = to_bool(Stream(name='a'), name='a')
      b = to_bool(Stream(name='b'), name='b')
      ab = a & b
      ab.name = 'ab'
      x_ab = when(ab, Stream(1), name='x_ab')
      sh_derived = shift_reg(x_ab, stages=1, name='sh_derived')
      sh_ill = shift_reg(Stream(name='base_x'), stages=1, name='sh_ill')
      sh0 = shift_reg(x_ab, stages=0, name='sh0')
      r_ext = Stream([False, True, False, False], name='r_ext')
      with reset(r_ext):
        rst_node = fby(0, Stream(1), name='rst_node')
      unrst_node = fby(0, Stream(1), name='unrst_node')
      p_holder: list[Stream] = []
      del_p = fby(False, lambda: p_holder[0], name='del_p')
      inv_del = ~del_p
      inv_del.name = 'inv_del'
      inv_p = fby(False, lambda: ~p_holder[0], name='inv_p')
      p0 = Stream([True, False], period=[True, False], name='p0')
      p_holder.append(p0)
      m_inv = merge(a, Stream(False), Stream(True), name='m_inv')
      m_id = merge(a, Stream(True), Stream(False), name='m_id')
      m_false = merge(a, Stream(False), Stream(False), name='m_false')
      return {
          'alt': alt,
          'pinned': pinned,
          'a': a,
          'ab': ab,
          'x_ab': x_ab,
          'sh_derived': sh_derived,
          'sh_ill': sh_ill,
          'sh0': sh0,
          'rst_node': rst_node,
          'unrst_node': unrst_node,
          'del_p': del_p,
          'inv_del': inv_del,
          'inv_p': inv_p,
          'p0': p0,
          'm_inv': m_inv,
          'm_id': m_id,
          'm_false': m_false,
      }

    g = build_graph(prog, timing=Timing.SYNC, optimize=False)
    o = g.output
    g.pin_base_clock(o['pinned'])
    g.pin_base_clock(o['p0'])
    a_ck = _bkey(o['a'], 'a')
    ab_ck = _bkey(o['ab'], 'ab')
    sh_der_ck = a_ck.on(StepKey.bool_step(o['sh_derived'].id, is_presence=True))
    sh_ill_ck = a_ck.on(StepKey.bool_step(o['sh_ill'].id, is_presence=True))
    sh0_ck = _bkey(o['sh0'], 'sh0')
    var_root = ClockKey(root='?d')
    var_alt_rst = var_root.on(_step(o['alt'].id, label='alt'))
    var_alt_unrst = ClockKey(root='?u').on(_step(o['alt'].id, label='alt'))
    var_pinned = var_alt_unrst.on(_step(o['pinned'].id, label='pinned'))
    smap = _clock_map(
        g,
        {
            o['x_ab'].id: ab_ck,
            o['sh_derived'].id: sh_der_ck,
            o['sh_ill'].id: sh_ill_ck,
            o['sh0'].id: sh0_ck,
            o['rst_node'].id: var_alt_rst,
            o['unrst_node'].id: var_pinned,
        },
    )
    nmap = {
        o['sh_derived'].id: a_ck,
        o['sh_ill'].id: a_ck,
        o['sh0'].id: ab_ck,
    }
    facts = extract_graph_facts(
        g, smap, lambda n: nmap.get(n.output.id, BASE_CLOCK_KEY)
    )
    # Derived subclock `ab <= a` resolves deferred shift offset; ill-clocked
    # `base_x` shift does NOT promote `base <= a`.
    self.assertEqual(facts.get_offset(ab_ck, sh_der_ck, on=a_ck).stages, 1)
    self.assertIsNone(facts.get_offset(BASE_CLOCK_KEY, sh_ill_ck, on=a_ck))
    self.assertFalse(facts.is_subclock(BASE_CLOCK_KEY, a_ck))
    self.assertTrue(facts.are_equal(sh0_ck, ab_ck))
    # Trailing selector-step loop honors `node.resets` for non-1-periodic ones.
    self.assertIsNone(facts.get_periodic(var_alt_rst, on=var_root))
    # Constant-branch boolean indicator `merge` links alias/negation/const.
    self.assertTrue(
        facts.are_equal(
            _bkey(o['m_inv'], 'm_inv'),
            BASE_CLOCK_KEY.on(_step(o['a'].id, negated=True, label='a')),
        )
    )
    self.assertTrue(facts.are_equal(_bkey(o['m_id'], 'm_id'), a_ck))
    self.assertTrue(
        facts.are_equal(_bkey(o['m_false'], 'm_false'), NEVER_CLOCK_KEY)
    )
    self.assertIsNotNone(
        facts.get_periodic(var_alt_unrst, on=ClockKey(root='?u'))
    )
    self.assertIsNone(facts.get_periodic(var_pinned, on=var_alt_unrst))
    # Deferred boolean periodic propagation works without a shadow `bool_per`.
    self.assertEqual(facts.get_periodic(_bkey(o['del_p'])).word, P('f(tf)*'))
    self.assertEqual(facts.get_periodic(_bkey(o['inv_del'])).word, P('t(ft)*'))
    self.assertEqual(facts.get_periodic(_bkey(o['inv_p'])).word, P('f(ft)*'))


if __name__ == '__main__':
  absltest.main()
