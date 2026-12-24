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
from psyre.clock_facts import (
    BASE_CLOCK_KEY,
    ClockFacts,
    ClockKey,
    NEVER_CLOCK_KEY,
    StepKey,
)
from psyre.clock_predicates import (
    ClockContradictionError,
    EqPredicate,
    ExclusivePredicate,
    on,
)
from psyre.common import WhenSelector, tag_key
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

    # Mixing `is_boolean=True` and `is_boolean=False` is not disjoint.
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
    # Equal-length union deterministically keeps the smaller sort key.
    db.add_eq(c2, c1)
    self.assertEqual(db.find(c2), c1)
    c1_c, c2_c = c1.on(s3), c2.on(s3)
    db.add_subclock(c1_c, c1)
    db.add_subclock(c2_c, c2)
    self.assertTrue(db.are_equal(c1_c, c2_c))
    self.assertEqual(db.eq_class_members(c1_c), frozenset({c1_c, c2_c}))

    # Subclock antisymmetry implies equality; derived disjoint sibling
    # contradiction collapses to NEVER (and fails against BASE).
    x = BASE_CLOCK_KEY.on(_step(10, label='x'))
    y = BASE_CLOCK_KEY.on(_step(11, label='y'))
    db.add_subclock(x, y)
    db.add_subclock(y, x)
    self.assertTrue(db.are_equal(x, y))

    # 0-branch and 1-branch partitions are consistent with `is_partition`.
    p0 = BASE_CLOCK_KEY.on(_step(12, label='p0'))
    db.add_partition(p0)
    self.assertTrue(db.are_equal(p0, NEVER_CLOCK_KEY))
    p1 = BASE_CLOCK_KEY.on(_step(13, label='p1'))
    db.add_partition(p1, x)
    self.assertTrue(db.are_equal(p1, x))
    self.assertNotIn((p1, (x,)), db._partitions)  # pylint: disable=protected-access

    # Unregistered descendant walks structural prefixes cleanly.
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
    db_disj.add_subclock(BASE_CLOCK_KEY, c1.parent().on(c1.steps[0].negate()))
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

  def test_add_and_verify_structural_predicates(self):
    db = ClockFacts()
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    ka = BASE_CLOCK_KEY.on(_step(a.id, label='a'))
    kna = BASE_CLOCK_KEY.on(_step(a.id, negated=True, label='a'))
    kb = BASE_CLOCK_KEY.on(_step(b.id, label='b'))
    ref_map = {on(a): ka, ~on(a): kna, on(b): kb}

    db.add_predicate(EqPredicate(on(b), ~on(a)), ref_map.__getitem__)
    self.assertTrue(
        db.verify_predicate(
            ExclusivePredicate((on(a), on(b))), ref_map.__getitem__
        )[0]
    )
    ok_bad, msg = db.verify_predicate(
        EqPredicate(on(a), on(b)), ref_map.__getitem__
    )
    self.assertFalse(ok_bad)
    self.assertIn('Cannot prove', msg)


if __name__ == '__main__':
  absltest.main()
