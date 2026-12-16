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
"""Unit and differential property tests for `psyre.periodic_clock`."""

import random
from typing import Any

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre.periodic_clock import (
    ALWAYS_FALSE,
    ALWAYS_TRUE,
    P,
    PeriodicWord,
    always,
    burst,
    delay,
    every,
    flatten,
    intersect,
    is_strict_moore,
    left_unify,
    max_clock_delay,
    min_causal_shift,
    never,
    right_unify,
    union,
    universal_buffer_cap,
)
from psyre.static_stream import (
    StaticSequence,
    repeat,
    word_concat,
)

# pylint: enable=g-importing-member,g-multiple-import


def _brute_flatten(
    w1: PeriodicWord, w2: PeriodicWord, horizon: int
) -> list[bool]:
  b1 = w1.trace(horizon)
  b2 = w2.trace(horizon)
  out: list[bool] = []
  idx2 = 0
  for bit in b1:
    if bit:
      out.append(b2[idx2])
      idx2 += 1
    else:
      out.append(False)
  return out


def _brute_tick_positions(w: PeriodicWord, count: int) -> list[int]:
  pos: list[int] = []
  it = w.iter_bits()
  idx = 0
  while len(pos) < count:
    if next(it):
      pos.append(idx)
    idx += 1
  return pos


class PeriodicClockTest(absltest.TestCase):

  def test_normalize_and_parse(self):
    cases = (
        ('base_literal', 'base', 'base'),
        ('t_star_paren', '(t)*', 'base'),
        ('t_star_bare', 't*', 'base'),
        ('f_star_paren', '(f)*', '(f)*'),
        ('f_star_bare', 'f*', '(f)*'),
        ('single_char_paren_repeat', '(f)4(t)(f)*', 'f4t(f)*'),
        ('numeric_one_star', '1*', 'base'),
        ('numeric_one_paren_star', '(1)*', 'base'),
        ('numeric_zero_star', '0*', '(f)*'),
        ('numeric_zero_paren_star', '(0)*', '(f)*'),
        ('numeric_dot_pair', '(1.0)*', '(tf)*'),
        ('numeric_dot_delay', '0.(1)*', 'f(t)*'),
        ('numeric_repeat_dot_num', '(0)4.(1)*', 'f4(t)*'),
        ('numeric_repeat_dot_chain', '(0)4.1.(0)*', 'f4t(f)*'),
        ('numeric_repeat_group_concat', '(0)4(1)*', 'f4(t)*'),
        ('numeric_nested_group', '((0)3.1)*', '(f3t)*'),
        ('numeric_prefix_and_group', '0.(0.1)*', 'f(ft)*'),
        ('letter_dot_compat', 'f2.t.(f)*', 'f2t(f)*'),
        ('shrink_period', '(tftf)*', '(tf)*'),
        ('right_rotate_one', 'f(tf)*', '(ft)*'),
        ('no_left_rotate_pitfall', 't(tf)*', 't(tf)*'),
        ('right_rotate_three', 'f3(tf3)*', '(f3t)*'),
        ('right_rotate_odd_runs', '(tffttfft)*', '(tf2t)*'),
        ('right_rotate_odd_with_prefix', 't(ftft)*', '(tf)*'),
        ('nested_group_repeat', '(t(ft)3f2)*', '(tftftftf2)*'),
        ('all_false_prefix_collapses', 'f3(f)*', '(f)*'),
        ('delay_suffix_trims', 'f2t5(t)*', 'f2(t)*'),
        ('bare_star_compat', 'f3(tf)*', 'f2(ft)*'),
        ('zero_exponent_prefix', 'f0(tf)0(tf)*', '(tf)*'),
        ('whitespace_tolerant', ' f2 ( t f )* ', 'f(ft)*'),
        ('emit_complex', 'f5(f4t)3(f)*', 'f9tf4tf4t(f)*'),
        ('bare_single_bit_delay', 'f2t*', 'f2(t)*'),
    )
    for label, raw, expected in cases:
      with self.subTest(case=label):
        w = P(raw)
        self.assertEqual(str(w), expected)
        # Round-trip formatting is idempotent.
        self.assertEqual(P(str(w)), w)

  def test_parse_and_validation_errors(self):
    for bad in (
        '',
        '   ',
        'tf',
        '()',
        '(f0)*',
        'f3((tf)*)*',
        '(tf)*t',
        'f^2(t)*',
        '(tf)^*',
        '[f]2(t)*',
        '04(1)*',
        '01*',
        '0 1*',
        '(0)4 1*',
        '(0) 1*',
        'f4 1*',
        '.0*',
        '0.*',
        '0..1*',
        '(.1)*',
        '(1.)*',
        'f-1(t)*',
        'f٣(t)*',
        'f²(t)*',
        '(' * 70 + 't' + ')' * 70 + '*',
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          P(bad)
    with self.assertRaises(TypeError):
      P(123)  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      P('(tf)*').value_at(True)
    with self.assertRaises(ValueError):
      P('(tf)*').value_at(1.5)  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      every(0)
    with self.assertRaises(ValueError):
      burst(5, 4)

  def test_constructors_and_huge_rle_o1(self):
    big = 10**9
    d = delay(big)
    self.assertEqual(d.pure_left_shift, big)
    self.assertEqual(str(d), f'f{big}(t)*')
    self.assertFalse(d.value_at(0))
    self.assertFalse(d.value_at(big - 1))
    self.assertTrue(d.value_at(big))
    self.assertTrue(d.value_at(big + 7))

    self.assertEqual(delay(0), always())
    self.assertEqual(never(), ALWAYS_FALSE)
    self.assertEqual(every(4, 0), P('(tf3)*'))
    self.assertEqual(every(4, 3), P('(f3t)*'))
    self.assertEqual(every(4, 5), P('f2(f3t)*'))
    self.assertEqual(every(1, 3), delay(3))
    self.assertEqual(burst(2, 4), P('(t2f2)*'))
    self.assertEqual(burst(2, 4, phase=2), P('(f2t2)*'))
    self.assertEqual(burst(0, 4), ALWAYS_FALSE)
    self.assertEqual(burst(4, 4, phase=3), delay(3))

    # Long periodic schedules remain compact in RLE.
    p97 = every(97, 0)
    self.assertEqual(str(p97), '(tf96)*')
    self.assertEqual(p97.rate, (1, 97))
    p128_hi = burst(127, 128)
    p128_lo = every(128, 127)
    self.assertEqual(intersect(p128_hi, p128_lo), ALWAYS_FALSE)
    self.assertEqual(union(p128_hi, p128_lo), ALWAYS_TRUE)

  def test_static_sequence_roundtrip_and_dag_memoization(self):
    big = 10**9
    once_seq = StaticSequence.once(big)
    pw = PeriodicWord.from_static_sequence(once_seq)
    self.assertEqual(str(pw), f'f{big}t(f)*')
    self.assertEqual(pw.to_static_sequence(), once_seq)

    emit_seq = StaticSequence.from_parts(
        word_concat(
            repeat(False, 5), repeat(word_concat(repeat(False, 4), [True]), 3)
        ),
        [False],
    )
    pw_emit = P(emit_seq)
    self.assertEqual(pw_emit.trace(25), emit_seq.trace(25))
    self.assertEqual(pw_emit.to_static_sequence().trace(25), emit_seq.trace(25))

    # Shared diamond `StaticWord` DAG converts in O(|DAG|) via memoization.
    w = repeat(False, 2)
    for _ in range(25):
      w = word_concat(w, w)
    dag_seq = StaticSequence.from_parts(word_concat(w, True), False)
    dag_pw = PeriodicWord.from_static_sequence(dag_seq)
    self.assertEqual(dag_pw.prefix_len, (1 << 26) + 1)

    # `max_runs` is enforced even across single-atom `RepeatWord` chains.
    many_runs = word_concat(*(repeat(bool(i % 2), 2) for i in range(120)))
    with self.assertRaisesRegex(ValueError, 'exceeded max_runs'):
      PeriodicWord.from_static_sequence(
          StaticSequence.from_parts(many_runs, False), max_runs=50
      )

    with self.assertRaises(TypeError):
      PeriodicWord.from_static_sequence(StaticSequence.from_value([1, 2]))
    with self.assertRaises(TypeError):
      PeriodicWord.from_static_sequence('not_a_seq')  # type: ignore[arg-type]

  def test_flatten_laws_and_huge_rle_fast_paths(self):
    # Symbolic composition `(tftffttf)* >> f3(tf3)* == f6(tf7)*`.
    w1 = P('(tftffttf)*')
    w2 = P('f3(tf3)*')
    self.assertEqual(w1 >> w2, P('f6(tf7)*'))

    # Monoid identity, absorbing zero, non-commutativity.
    for w in (ALWAYS_TRUE, ALWAYS_FALSE, w1, w2, P('ft(f2t)*')):
      self.assertEqual(ALWAYS_TRUE >> w, w)
      self.assertEqual(w >> ALWAYS_TRUE, w)
      self.assertEqual(ALWAYS_FALSE >> w, ALWAYS_FALSE)
      self.assertEqual(w >> ALWAYS_FALSE, ALWAYS_FALSE)
    self.assertEqual(delay(1) >> P('(tf)*'), P('(ft)*'))
    self.assertEqual(P('(tf)*') >> delay(1), P('f2(tf)*'))
    self.assertNotEqual(delay(1) >> P('(tf)*'), P('(tf)*') >> delay(1))

    # Trailing-false outer period `(ftf)*` and finite-tick words.
    ftf = P('(ftf)*')
    self.assertEqual(
        (ftf >> P('(tf)*')).trace(30), _brute_flatten(ftf, P('(tf)*'), 30)
    )
    self.assertEqual(P('f3t(f)*') >> delay(1), ALWAYS_FALSE)
    self.assertEqual(P('f2t2(f)*') >> delay(1), P('f3t(f)*'))
    self.assertEqual(P('(tf)*') >> P('ft(f)*'), P('f2t(f)*'))

    # Large 10^9 runs stay O(runs) without hitting max_runs or hanging.
    big = 10**9
    self.assertEqual(delay(big) >> P('(tf)*'), P(f'f{big}(tf)*'))
    self.assertEqual(P('(tf)*') >> delay(big), P(f'f{2 * big}(tf)*'))
    self.assertEqual(P(f't{big}(f)*') >> P('t(f)*'), P('t(f)*'))
    self.assertEqual(
        P(f't{big}(f)*') >> delay(1), P(f'ft{big - 1}(f)*')
    )
    self.assertEqual(
        P('(tf)*') >> every(big + 1, big),
        P(f'f{2 * big}(tf{2 * big + 1})*'),
    )

  def test_left_unify_and_bitwise_large_runs(self):
    # Principal intersection: `(f3t2)*` vs `(tf2)*` (lcm = 15).
    w1 = P('(f3t2)*')
    w2 = P('(tf2)*')
    res = left_unify(w1, w2)
    self.assertIsNotNone(res)
    x1p, x2p, common = res
    self.assertEqual(x1p, P('(tf2)*'))
    self.assertEqual(x2p, P('(ftftf)*'))
    self.assertEqual(common, P('(f3tf5tf5)*'))
    self.assertEqual(w1 >> x1p, common)
    self.assertEqual(w2 >> x2p, common)

    # Disjoint or finite masks have no infinite common clock.
    self.assertIsNone(left_unify(P('(tf)*'), P('(ft)*')))
    self.assertIsNone(left_unify(P('f3t(f)*'), ALWAYS_TRUE))
    self.assertIsNone(left_unify(P('f3t(f)*'), P('f3t(f)*')))

    # Large-run fast paths (O(runs), no 10^9 loop).
    big = 10**9
    self.assertEqual(
        left_unify(delay(big), delay(big + 7)),
        (delay(7), ALWAYS_TRUE, delay(big + 7)),
    )
    self.assertEqual(
        intersect(delay(5), every(big, 0)), P(f'f{big}(tf{big - 1})*')
    )
    self.assertEqual(
        union(delay(5), every(big, 0)), P('tf4(t)*')
    )
    lu_big = left_unify(delay(5), every(big, 0))
    self.assertIsNotNone(lu_big)
    bx1, bx2, bcom = lu_big
    self.assertEqual(delay(5) >> bx1, bcom)
    self.assertEqual(every(big, 0) >> bx2, bcom)

    lu_mix = left_unify(P('(tf)*'), every(big + 1, big))
    self.assertIsNotNone(lu_mix)
    mx1, mx2, mcom = lu_mix
    self.assertEqual(P('(tf)*') >> mx1, mcom)
    self.assertEqual(every(big + 1, big) >> mx2, mcom)

  def test_right_unify_examples_and_large_runs(self):
    # Principal end-on-'t' right unifier: `(f3t2)*` vs `(tf2)*`.
    w1 = P('(f3t2)*')
    w2 = P('(tf2)*')
    res = right_unify(w1, w2)
    self.assertIsNotNone(res)
    u1p, u2p, common = res
    self.assertEqual(u1p, P('(t4f2t)*'))
    self.assertEqual(u2p, P('f2(ft6)*'))
    self.assertEqual(common, P('(f3tf2t)*'))
    self.assertEqual(u1p >> w1, common)
    self.assertEqual(u2p >> w2, common)

    # Consistent empty/finite handling.
    self.assertEqual(
        right_unify(ALWAYS_FALSE, ALWAYS_FALSE),
        (ALWAYS_TRUE, ALWAYS_TRUE, ALWAYS_FALSE),
    )
    self.assertIsNone(right_unify(P('ft(f)*'), P('ft(f)*')))
    self.assertIsNone(right_unify(P('ft(f)*'), ALWAYS_TRUE))

    # Huge RLE gaps and `10^9`-run constant tails stay O(runs).
    big = 10**8
    r_big = right_unify(every(big, 0), every(big + 5, 0))
    self.assertIsNotNone(r_big)
    bu1, bu2, bcom = r_big
    self.assertEqual(bu1 >> every(big, 0), bcom)
    self.assertEqual(bu2 >> every(big + 5, 0), bcom)

    r_const = right_unify(P(f'ft{big}f(t)*'), delay(5))
    self.assertIsNotNone(r_const)
    cu1, cu2, ccom = r_const
    self.assertEqual(cu1 >> P(f'ft{big}f(t)*'), ccom)
    self.assertEqual(cu2 >> delay(5), ccom)

  def test_causality_shift_delay_and_universal_buffer_cap(self):
    # Horizontal cycle shift vs. vertical peak token occupancy.
    self.assertEqual(min_causal_shift(P('(f3t)*'), P('(tf3)*')), 3)
    self.assertEqual(max_clock_delay(ALWAYS_TRUE, delay(2)), 2)
    self.assertEqual(max_clock_delay(P('(t2f2)*'), P('(f2t2)*')), 2)
    self.assertEqual(max_clock_delay(P('(t2f)*'), P('(ft2)*')), 1)

    # Finite-tick words (`period_ones == 0`) terminate cleanly.
    self.assertEqual(min_causal_shift(P('f2t(f)*'), P('f4t(f)*')), 0)
    self.assertEqual(min_causal_shift(P('f4t(f)*'), P('f2t(f)*')), 2)
    self.assertTrue(is_strict_moore(0, P('t(f)*'), 0, P('ft(f)*')))
    self.assertFalse(is_strict_moore(0, P('ft(f)*'), 0, P('t(f)*')))
    self.assertEqual(
        max_clock_delay(P('t(f)*'), P(f'f{10**9}t(f)*')), 1
    )
    with self.assertRaisesRegex(ValueError, 'Incompatible finite tick counts'):
      min_causal_shift(P('t(f)*'), P('t2(f)*'))

    # Non-causal edge and mismatched rates raise ValueError.
    with self.assertRaisesRegex(ValueError, 'Non-causal'):
      max_clock_delay(P('(ft)*'), P('(tf)*'))
    with self.assertRaisesRegex(ValueError, 'Incompatible asymptotic'):
      min_causal_shift(P('(tf)*'), P('(tf2)*'))

    # Polymorphic 1-stage shift with 1/4-rate phase advance:
    # `f(t)* >> ?b >> (tf3)* -> ?b >> (ftf2)*`.
    w_prod = P('(tf3)*')
    w_cons = P('(ftf2)*')
    self.assertEqual(universal_buffer_cap(1, w_prod, 0, w_cons), 1)
    # Simultaneous arrival at dense `?b = base` requires Mealy 0-cycle bypass.
    self.assertFalse(is_strict_moore(1, w_prod, 0, w_cons))

    # Strict Moore examples: `(tf)* -> (ft)*` and `?b -> f3(t)* >> ?b`.
    self.assertEqual(universal_buffer_cap(0, P('(tf)*'), 0, P('(ft)*')), 1)
    self.assertTrue(is_strict_moore(0, P('(tf)*'), 0, P('(ft)*')))
    self.assertEqual(universal_buffer_cap(0, ALWAYS_TRUE, 3, ALWAYS_TRUE), 3)
    self.assertTrue(is_strict_moore(0, ALWAYS_TRUE, 3, ALWAYS_TRUE))

    # Combined left + right chaining (`host_verify` pattern):
    # `?b >> (tf3)* -> f6(t)* >> ?b >> (f3t)*` proves exact capacity 3.
    self.assertEqual(
        universal_buffer_cap(0, P('(tf3)*'), 6, P('(f3t)*')), 3
    )
    self.assertTrue(is_strict_moore(0, P('(tf3)*'), 6, P('(f3t)*')))

    # Huge 10^9 shifts stay O(runs) even on multi-run periods.
    big = 10**9
    self.assertEqual(
        universal_buffer_cap(0, ALWAYS_TRUE, big, ALWAYS_TRUE), big
    )
    self.assertTrue(is_strict_moore(0, ALWAYS_TRUE, big, ALWAYS_TRUE))
    self.assertEqual(
        universal_buffer_cap(0, P('(tf)*'), big, P('(tf)*')), big // 2
    )
    self.assertEqual(
        max_clock_delay(ALWAYS_TRUE, P(f'tf{big}(t)*')), big
    )
    self.assertEqual(
        min_causal_shift(P(f'ft{big}f(t)*'), delay(5)), 0
    )
    # O(1) full-cycle skip inside `min_causal_shift` for huge periodic runs.
    huge_burst = P('(t100000 f100000)*')
    alt = P('(ft)*')
    self.assertEqual(min_causal_shift(huge_burst, alt, max_runs=100), 0)
    self.assertEqual(min_causal_shift(alt, huge_burst, max_runs=100), 100000)
    # Prefix-boundary safety: skips only start strictly inside the period.
    w_pfx_a = P('f3 t f2 (t f4)*')
    w_pfx_b = P('f2 (t5 f20)*')
    t_a = [i for i, b in enumerate(w_pfx_a.trace(200)) if b]
    t_b = [i for i, b in enumerate(w_pfx_b.trace(200)) if b]
    self.assertEqual(
        min_causal_shift(w_pfx_a, w_pfx_b),
        max(0, *(a - b for a, b in zip(t_a, t_b))),
    )
    self.assertEqual(
        min_causal_shift(w_pfx_b, w_pfx_a),
        max(0, *(b - a for a, b in zip(t_a, t_b))),
    )

  def test_max_runs_budget_enforced(self):
    # Coprime dense periods exceed a tiny `max_runs` budget cleanly.
    with self.assertRaisesRegex(ValueError, 'exceeded max_runs'):
      intersect(P('(tf)*'), P('(tff)*'), max_runs=2)
    with self.assertRaisesRegex(ValueError, 'exceeded max_runs'):
      left_unify(P('(tf)*'), P('(tff)*'), max_runs=2)

  def test_randomized_differential_algebra_laws(self):
    rng = random.Random(20261211)
    words: list[PeriodicWord] = []
    for _ in range(35):
      u_len = rng.randint(0, 5)
      v_len = rng.randint(1, 6)
      u_bits = [rng.choice((False, True)) for _ in range(u_len)]
      v_bits = [rng.choice((False, True)) for _ in range(v_len)]
      if not any(v_bits):
        v_bits[rng.randrange(v_len)] = True
      words.append(PeriodicWord.from_bits(u_bits, v_bits))

    horizon = 80
    for i in range(25):
      w1 = words[i]
      w2 = words[(i + 7) % len(words)]
      w3 = words[(i + 13) % len(words)]

      # 1. `flatten` matches brute-force bit simulation and is associative.
      f12 = flatten(w1, w2)
      self.assertEqual(f12.trace(horizon), _brute_flatten(w1, w2, horizon))
      self.assertEqual(flatten(f12, w3), flatten(w1, flatten(w2, w3)))

      # 2. Complement and bitwise ops match trace bit-for-bit.
      self.assertEqual((~w1).trace(horizon), [not b for b in w1.trace(horizon)])
      self.assertEqual(
          (w1 & w2).trace(horizon),
          [a and b for a, b in zip(w1.trace(horizon), w2.trace(horizon))],
      )
      self.assertEqual(
          (w1 | w2).trace(horizon),
          [a or b for a, b in zip(w1.trace(horizon), w2.trace(horizon))],
      )

      # 3. `left_unify` satisfies `w1 >> x1' == w2 >> x2' == w1 & w2`.
      lu = left_unify(w1, w2)
      inter = intersect(w1, w2)
      if not inter.is_infinitely_active:
        self.assertIsNone(lu)
      else:
        self.assertIsNotNone(lu)
        x1p, x2p, com = lu
        self.assertEqual(com, inter)
        self.assertEqual(flatten(w1, x1p), com)
        self.assertEqual(flatten(w2, x2p), com)

      # 4. `right_unify` satisfies `u1' >> w1 == u2' >> w2 == common`.
      ru = right_unify(w1, w2)
      self.assertIsNotNone(ru)
      u1p, u2p, rcom = ru
      self.assertEqual(flatten(u1p, w1), rcom)
      self.assertEqual(flatten(u2p, w2), rcom)

    # 5. `min_causal_shift`, `max_clock_delay`, `universal_buffer_cap`, and
    #    `is_strict_moore` match brute-force across equal-rate pairs with
    #    different period lengths and varied base clocks `?b`.
    sample_bases = (
        ALWAYS_TRUE,
        P('(tf)*'),
        P('(tftffttf)*'),
        every(7, 2),
    )
    for _ in range(30):
      base_p = rng.randint(2, 4)
      base_ones = rng.randint(1, base_p - 1)
      m1, m2 = rng.randint(1, 2), rng.randint(1, 2)
      v1 = [True] * (base_ones * m1) + [False] * ((base_p - base_ones) * m1)
      v2 = [True] * (base_ones * m2) + [False] * ((base_p - base_ones) * m2)
      rng.shuffle(v1)
      rng.shuffle(v2)
      u1 = [rng.choice((False, True)) for _ in range(rng.randint(0, 4))]
      u2 = [rng.choice((False, True)) for _ in range(rng.randint(0, 4))]
      prod = PeriodicWord.from_bits(u1, v1)
      cons = PeriodicWord.from_bits(u2, v2)
      shift = min_causal_shift(prod, cons)
      p_ticks = _brute_tick_positions(prod, 40)
      c_ticks = _brute_tick_positions(cons, 40)
      expected_shift = max(0, *(pt - ct for pt, ct in zip(p_ticks, c_ticks)))
      self.assertEqual(shift, expected_shift)

      shifted_cons = cons.prepend_false(shift)
      cap = max_clock_delay(prod, shifted_cons)
      p_tr = prod.trace(horizon)
      c_tr = shifted_cons.trace(horizon)
      occ = 0
      expected_cap = 0
      for pb, cb in zip(p_tr, c_tr):
        occ += int(pb) - int(cb)
        self.assertGreaterEqual(occ, 0)
        expected_cap = max(expected_cap, occ)
      self.assertEqual(cap, expected_cap)

      # Verify universal polymorphic bound & strict Moore across sample `?b`s.
      k1 = rng.randint(0, 3)
      k2 = k1 + rng.randint(0, 3)
      ucap = universal_buffer_cap(k1, prod, k2, shifted_cons)
      moore = is_strict_moore(k1, prod, k2, shifted_cons)
      for b in sample_bases:
        c1_b = delay(k1) >> (b >> prod)
        c2_b = delay(k2) >> (b >> shifted_cons)
        self.assertLessEqual(max_clock_delay(c1_b, c2_b), ucap)
        if moore:
          self.assertEqual(min_causal_shift(delay(1) >> c1_b, c2_b), 0)

  def test_validation_errors(self):
    with self.assertRaises(ValueError):
      PeriodicWord((), ())
    with self.assertRaises(ValueError):
      PeriodicWord.from_bits([True], [])
    bad_str: Any = 'f'
    bad_bytes: Any = b'0'
    bad_ints: Any = [1]
    bad_runs: Any = [(1, 2)]
    with self.assertRaises(TypeError):
      PeriodicWord.from_bits(period=bad_str)
    with self.assertRaises(TypeError):
      PeriodicWord.from_bits(prefix=bad_bytes)
    with self.assertRaises(TypeError):
      PeriodicWord.from_bits(period=bad_ints)
    with self.assertRaises(TypeError):
      PeriodicWord(bad_runs, [(True, 1)])
    with self.assertRaises(ValueError):
      PeriodicWord([(True, -1)], [(True, 1)])


if __name__ == '__main__':
  absltest.main()
