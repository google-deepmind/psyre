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
"""Unit tests for `psyre.clock_predicates`."""

import enum

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.clock_predicates import (
    BASE_CLOCK_REF,
    EqPredicate,
    ExclusivePredicate,
    PeriodicPredicate,
    PredicateDirective,
    SynchronizablePredicate,
    as_clock_ref,
    assume,
    check,
    clock,
    clock_spec_to_predicate,
    iter_directive_streams,
    iter_predicate_streams,
    on,
    remap_predicate_directive,
    when_selector_to_clock_ref,
)
from psyre.common import ArmScope, WhenSelector, tag_key
from psyre.periodic_clock import P
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


class _Mode(enum.Enum):
  LOAD = 1
  RUN = 2


class ClockPredicatesTest(absltest.TestCase):

  def test_clock_refs_chaining_negation_and_selectors(self):
    b = Stream(True, name='b')
    x = Stream(1, name='x')
    mode = Stream(_Mode.LOAD, name='mode')

    cb = on(b)
    ncb = ~cb
    cx = clock(x)
    self.assertEqual(str(cb), 'on(b)')
    self.assertEqual(str(ncb), 'on(~b)')
    self.assertEqual(~ncb, cb)
    self.assertEqual(
        when_selector_to_clock_ref(
            b,
            WhenSelector(
                is_boolean=True, values=frozenset({tag_key(False)})
            ),
        ),
        ncb,
    )
    self.assertEqual(str(cx), 'clock(x)')
    self.assertTrue(BASE_CLOCK_REF.is_base)
    self.assertEqual(repr(BASE_CLOCK_REF), 'BASE_CLOCK_REF')
    self.assertEqual(str(cx >> cb), 'clock(x) >> on(b)')
    self.assertEqual(BASE_CLOCK_REF >> cb, cb)
    self.assertEqual(str(~(cx >> cb)), 'clock(x) >> on(~b)')

    # Tagged selectors via `when_selector_to_clock_ref`.
    multi = when_selector_to_clock_ref(
        mode,
        WhenSelector(
            is_boolean=False,
            values=frozenset({tag_key(_Mode.RUN), tag_key(_Mode.LOAD)}),
        ),
    )
    self.assertEqual(str(multi), 'on(mode in {_Mode.LOAD, _Mode.RUN})')
    self.assertEqual(str(~multi), 'on(mode not in {_Mode.LOAD, _Mode.RUN})')

    # Invalid references, removed pass-throughs, and non-negatable refs.
    with self.assertRaisesRegex(TypeError, 'on\\(b\\).*clock\\(s\\)'):
      as_clock_ref(b)
    with self.assertRaises(TypeError):
      on(cb)
    with self.assertRaises(TypeError):
      clock(cx)
    with self.assertRaises(TypeError):
      _ = ~BASE_CLOCK_REF
    with self.assertRaises(TypeError):
      _ = ~cx
    with self.assertRaises(TypeError):
      _ = ~(cb >> cx)

  def test_directive_namespace_folding_and_validation(self):
    a = Stream(True, name='a')
    b = Stream(True, name='b')
    en = Stream(True, name='en')
    ca, cb, cen = on(a), on(b), on(en)

    self.assertEqual(str(assume.eq(ca, cb)), 'assume(eq(on(a), on(b)))')
    self.assertEqual(
        str(assume.exclusive(ca, cb, label='1rw')),
        'assume(exclusive(on(a), on(b))) [1rw]',
    )
    self.assertEqual(
        str(assume.synchronizable(ca, cb)),
        'assume(synchronizable(on(a), on(b)))',
    )
    self.assertEqual(
        str(check.synchronizable(ca, cb, strict=True)),
        'check(synchronizable(on(a), on(b), strict=True))',
    )
    self.assertEqual(
        str(assume.synchronizable(ca, cb, bound=4, strict=True)),
        'assume(synchronizable(on(a), on(b), bound=4, strict=True))',
    )
    self.assertEqual(
        assume.synchronizable(ca, cb, bound=0).predicate,
        EqPredicate(ca, cb),
    )
    self.assertEqual(
        str(assume.periodic(ca, P('(tf)*'))), 'assume(periodic(on(a), (tf)*))'
    )
    self.assertEqual(
        str(assume.periodic(ca, P('(tf)*'), within=cen)),
        'assume(periodic(on(a), (tf)*, within=on(en)))',
    )
    self.assertEqual(
        assume.periodic(ca, P('(t)*'), within=cen).predicate,
        EqPredicate(ca, cen),
    )

    # Direct dataclass construction enforces invariants in `__post_init__`.
    with self.assertRaises(TypeError):
      EqPredicate(a, cb)  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      ExclusivePredicate((ca,))
    with self.assertRaises(ValueError):
      SynchronizablePredicate(ca, cb, bound=True)
    with self.assertRaises(ValueError):
      SynchronizablePredicate(ca, cb, bound=-1)
    with self.assertRaises(TypeError):
      PeriodicPredicate(ca, '(tf)*')  # type: ignore[arg-type]

  def test_remap_and_iteration_with_thunks_and_liveness(self):
    a = Stream(True, name='a')
    a2 = Stream(True, name='a2')
    b = Stream(True, name='b')
    arm_c = Stream(True, name='arm_c')
    arm_c2 = Stream(True, name='arm_c2')
    r = Stream(False, name='r')
    r2 = Stream(False, name='r2')

    pred = PeriodicPredicate(
        on(lambda: a) >> clock(b), P('(tf)*'), within=on(a)
    )
    self.assertLen(list(pred.refs()), 2)
    self.assertLen(list(iter_predicate_streams(pred)), 3)

    directive = PredicateDirective(
        kind='assume',
        predicate=pred,
        arms=(ArmScope(cond=lambda: arm_c),),
        resets=(lambda: r,),
        label='shifted',
    )
    self.assertLen(list(iter_directive_streams(directive)), 5)

    mapping = {a.id: a2, b.id: b, arm_c.id: arm_c2, r.id: r2}
    remapped = remap_predicate_directive(directive, lambda s: mapping[s.id])
    self.assertIsNotNone(remapped)
    assert remapped is not None
    self.assertEqual(
        str(remapped.predicate),
        'periodic(on(a2) >> clock(b), (tf)*, within=on(a2))',
    )
    self.assertIs(remapped.arms[0].cond, arm_c2)
    self.assertEqual(remapped.resets, (r2,))

    self.assertIsNone(
        remap_predicate_directive(
            directive, lambda s: mapping[s.id], is_live=lambda s: s.id != r2.id
        )
    )
    self.assertIsNone(
        remap_predicate_directive(
            directive, lambda s: mapping[s.id], is_live=lambda s: s.id != a2.id
        )
    )
    self.assertIsNone(
        remap_predicate_directive(
            directive,
            lambda s: mapping[s.id],
            is_live=lambda s: s.id != arm_c2.id,
        )
    )

    lit_dir = PredicateDirective(
        kind='assume', predicate=EqPredicate(on(a), on(a)), resets=(False,)
    )
    self.assertLen(list(iter_directive_streams(lit_dir)), 2)
    lit_remapped = remap_predicate_directive(
        lit_dir, lambda s: mapping[s.id], is_live=lambda s: s.id != -1
    )
    assert lit_remapped is not None
    self.assertEqual(lit_remapped.resets, (False,))

    arm_cache: dict[int, ArmScope] = {}
    r_first = remap_predicate_directive(
        directive, lambda s: mapping[s.id], arm_cache=arm_cache
    )
    r_second = remap_predicate_directive(
        directive, lambda s: mapping[s.id], arm_cache=arm_cache
    )
    assert r_first is not None and r_second is not None
    self.assertIs(r_first.arms[0], r_second.arms[0])
    orig_scope = ArmScope(cond=arm_c)
    pre_cached = ArmScope(cond=arm_c)
    same_dir = PredicateDirective(
        kind='assume',
        predicate=EqPredicate(on(a), on(a)),
        arms=(orig_scope,),
    )
    r_same = remap_predicate_directive(
        same_dir, lambda s: s, arm_cache={id(orig_scope): pre_cached}
    )
    assert r_same is not None
    self.assertIs(r_same.arms[0], pre_cached)

    # `ExclusivePredicate` narrows to remaining live refs (>= 2), else `None`.
    c = Stream(True, name='c')
    excl_dir = PredicateDirective(
        kind='assume', predicate=ExclusivePredicate((on(a), on(b), on(c)))
    )
    narrowed = remap_predicate_directive(
        excl_dir, lambda s: s, is_live=lambda s: s.id != c.id
    )
    assert narrowed is not None
    self.assertEqual(narrowed.predicate, ExclusivePredicate((on(a), on(b))))
    self.assertIsNone(
        remap_predicate_directive(
            excl_dir, lambda s: s, is_live=lambda s: s.id == a.id
        )
    )

  def test_clock_spec_to_predicate(self):
    s = Stream(True, name='s')
    en = Stream(True, name='en')
    self.assertEqual(
        clock_spec_to_predicate(s, P('(tf)*')),
        PeriodicPredicate(clock(s), P('(tf)*'), within=BASE_CLOCK_REF),
    )
    self.assertEqual(
        clock_spec_to_predicate(s, P('(t)*')),
        EqPredicate(clock(s), BASE_CLOCK_REF),
    )
    self.assertEqual(
        clock_spec_to_predicate(s, on(en)),
        EqPredicate(clock(s), on(en)),
    )
    self.assertEqual(
        clock_spec_to_predicate(s, en, allow_stream=True),
        EqPredicate(clock(s), clock(en)),
    )
    with self.assertRaisesRegex(TypeError, 'ClockRef or PeriodicWord'):
      clock_spec_to_predicate(s, en)
    with self.assertRaisesRegex(TypeError, 'custom expects'):
      clock_spec_to_predicate(s, '(tf)*', label='custom')
    with self.assertRaisesRegex(TypeError, 'PeriodicWord, or Stream'):
      clock_spec_to_predicate(s, '(tf)*', allow_stream=True)

if __name__ == '__main__':
  absltest.main()
