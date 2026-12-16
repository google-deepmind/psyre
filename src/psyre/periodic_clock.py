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
"""Run-length-encoded (RLE) eventually periodic boolean clock algebra.

Represents eventually periodic boolean words `u(v)*` directly as canonical
alternating `(bit, count)` run tuples without expanding long runs into flat
bitstrings, so `delay(10**9)` and long-period schedules (`P = 64`, `1024`)
stay exact and compact.

Core operations:
  * `normalize_runs`: shortest-period divisor (`O(|v_runs|)`) followed by
    trailing right-rotation (`c(ac)* = (ca)*`).
  * `flatten` (`w1 >> w2`): symbolic subclock composition (`O(runs)`).
  * `left_unify` (`w1 & w2`): fastest common subclock by boolean intersection.
  * `right_unify`: principal end-on-`'t'` gap-maximizing right unifier.
  * `min_causal_shift` / `max_clock_delay`: horizontal cycle shift (`e`) and
    vertical peak token occupancy (`L`).
  * `universal_buffer_cap` / `is_strict_moore`: closed-form polymorphic FIFO
    capacity and strict-causality check over all infinite base clocks `?b`.
  * `P('...')` parser, `delay`, `every`, `burst`, and lossless conversion to
    and from `psyre.static_stream.StaticSequence`.
"""

from __future__ import annotations

import collections
from collections.abc import Iterator, Sequence
import itertools
import math
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.payload import (
    validate_non_negative_int,
    validate_positive_int,
)
from psyre.static_stream import (
    ConcatWord,
    LiteralWord,
    RepeatWord,
    StaticSequence,
    StaticWord,
    repeat,
    word_concat,
)

# pylint: enable=g-importing-member,g-multiple-import

Run = tuple[bool, int]
Runs = tuple[Run, ...]

MAX_PERIODIC_RUNS = 65536
_MAX_PARSE_DEPTH = 64


def _check_run_budget(count: int, max_runs: int, op_name: str) -> None:
  if count > max_runs:
    raise ValueError(
        f'Periodic word {op_name} exceeded max_runs={max_runs} (got {count}).'
    )


def _append_run(out: list[Run], bit: bool, count: int) -> None:
  """Appends `(bit, count)` to `out`, coalescing adjacent identical bits."""
  if count <= 0:
    return
  if out and out[-1][0] == bit:
    out[-1] = (bit, out[-1][1] + count)
  else:
    out.append((bit, count))


def _extend_runs(out: list[Run], runs: Sequence[Run]) -> None:
  """Appends every `(bit, count)` entry in `runs` to `out` with coalescing."""
  for bit, count in runs:
    _append_run(out, bit, count)


def _repeat_runs(
    inner: Sequence[Run], count: int, *, max_runs: int, op_name: str
) -> list[Run]:
  """Repeats coalesced `inner` `count` times in RLE with exact budget check."""
  if count == 0:
    return []
  if len(inner) == 1:
    return [(inner[0][0], inner[0][1] * count)]
  merged = inner[0][0] == inner[-1][0]
  final_len = (len(inner) - 1) * count + 1 if merged else len(inner) * count
  _check_run_budget(final_len, max_runs, op_name)
  out: list[Run] = []
  for _ in range(count):
    _extend_runs(out, inner)
  return out


def _coalesce_runs(runs: Sequence[Run]) -> list[Run]:
  """Validates and coalesces adjacent equal-bit runs, dropping zero counts."""
  out: list[Run] = []
  for bit, count in runs:
    if not isinstance(bit, bool):
      raise TypeError(
          f'Periodic run bit must be bool, got {type(bit).__name__}.'
      )
    validate_non_negative_int(count, 'Periodic run count')
    _append_run(out, bit, count)
  return out


def _kmp_smallest_period(seq: Sequence[Run]) -> int:
  """Returns the smallest exact divisor period length of `seq` in `O(len)`."""
  n = len(seq)
  pi = [0] * n
  k = 0
  for i in range(1, n):
    while k > 0 and seq[k] != seq[i]:
      k = pi[k - 1]
    if seq[k] == seq[i]:
      k += 1
    pi[i] = k
  cand = n - pi[-1]
  return cand if n % cand == 0 else n


def _slice_runs_prefix(runs: Sequence[Run], total_bits: int) -> list[Run]:
  """Slices the first `total_bits` bits from `runs` without expanding."""
  out: list[Run] = []
  rem = total_bits
  for bit, count in runs:
    if rem <= 0:
      break
    take = min(count, rem)
    out.append((bit, take))
    rem -= take
  return out


def _minimal_period_runs(v_runs: list[Run]) -> list[Run]:
  """Reduces non-empty coalesced `v_runs` to its minimal bit period."""
  m = len(v_runs)
  if m == 1:
    return [(v_runs[0][0], 1)]
  if v_runs[0][0] != v_runs[-1][0]:
    p = _kmp_smallest_period(v_runs)
    return v_runs[:p]
  # Odd run count (`m >= 3`) with matching start and end bits: rotating left
  # by `v_runs[0][1]` fuses the boundary run into an even alternating cycle.
  v_rot = list(v_runs[1:-1])
  v_rot.append((v_runs[-1][0], v_runs[-1][1] + v_runs[0][1]))
  p_rot = _kmp_smallest_period(v_rot)
  if p_rot == len(v_rot):
    return v_runs
  min_bits = sum(c for _, c in v_rot[:p_rot])
  return _slice_runs_prefix(v_runs, min_bits)


def normalize_runs(
    prefix_runs: Sequence[Run], period_runs: Sequence[Run]
) -> tuple[Runs, Runs]:
  """Normalizes `(prefix_runs, period_runs)` to canonical minimal form.

  Order matters:
    1. Shrink `period` to its shortest exact divisor (`(tftf)* -> (tf)*`).
    2. Fold trailing `prefix` runs matching trailing `period` runs via
       right-rotation (`c(ac)* -> (ca)*`).

  Args:
    prefix_runs: Finite prefix `(bit, count)` runs.
    period_runs: Non-empty repeating period `(bit, count)` runs.

  Returns:
    Canonical `(prefix, period)` tuples of alternating `(bit, count)` runs.
  """
  u = _coalesce_runs(prefix_runs)
  v = _coalesce_runs(period_runs)
  if not v:
    raise ValueError('PeriodicWord requires a non-empty period.')
  v = _minimal_period_runs(v)
  if len(v) == 1:
    if u and u[-1][0] == v[0][0]:
      u.pop()
    return tuple(u), tuple(v)
  v_dq: collections.deque[Run] = collections.deque(v)
  while u and u[-1][0] == v_dq[-1][0]:
    bit, u_cnt = u[-1]
    _, v_cnt = v_dq[-1]
    take = min(u_cnt, v_cnt)
    if u_cnt == take:
      u.pop()
    else:
      u[-1] = (bit, u_cnt - take)
    if v_cnt == take:
      v_dq.pop()
    else:
      v_dq[-1] = (bit, v_cnt - take)
    if v_dq[0][0] == bit:
      v_dq[0] = (bit, v_dq[0][1] + take)
    else:
      v_dq.appendleft((bit, take))
  return tuple(u), tuple(v_dq)


def format_periodic_tokens(tokens: Sequence[tuple[str, int]]) -> str:
  """Renders `(token, count)` entries without `^` when `count > 1`."""
  return ''.join(
      tok if count == 1 else f'{tok}{count}' for tok, count in tokens
  )


def format_periodic_word_str(prefix_str: str, period_str: str) -> str:
  """Formats `prefix_str` and `period_str` as `base` or `u(v)*`."""
  if not prefix_str and period_str == 't':
    return 'base'
  return f'{prefix_str}({period_str})*'


def _format_runs(runs: Sequence[Run]) -> str:
  return format_periodic_tokens(
      [('t' if bit else 'f', count) for bit, count in runs]
  )


class _RunCursor:
  """Zero-expansion streaming cursor over a `PeriodicWord`'s RLE runs."""

  __slots__ = (
      '_prefix',
      '_period',
      'in_prefix',
      '_idx',
      'bit',
      'rem',
      'is_const_tail',
  )

  def __init__(self, word: PeriodicWord):
    self._prefix = word.prefix
    self._period = word.period
    self.in_prefix = bool(self._prefix)
    self._idx = 0
    self.is_const_tail = not self.in_prefix and len(self._period) == 1
    first = self._prefix[0] if self.in_prefix else self._period[0]
    self.bit, self.rem = first

  def available(self, limit: int) -> int:
    """Returns bits available in current run, capped at `limit`."""
    return limit if self.is_const_tail else min(self.rem, limit)

  def _load_next(self) -> None:
    self._idx += 1
    if self.in_prefix:
      if self._idx < len(self._prefix):
        self.bit, self.rem = self._prefix[self._idx]
        return
      self.in_prefix = False
      self._idx = 0
      self.is_const_tail = len(self._period) == 1
    elif self._idx >= len(self._period):
      self._idx = 0
    self.bit, self.rem = self._period[self._idx]

  def advance(self, count: int) -> None:
    """Consumes `count >= 1` bits from the current run."""
    if self.is_const_tail:
      return
    self.rem -= count
    if self.rem == 0:
      self._load_next()


class _GapCursor:
  """Streaming RLE cursor over inter-`'t'` `'f'`-gaps and `'t'`-runs.

  Each active item is either:
    * `gap == 0, is_const_ones == True`  — infinite `(t)*` tail.
    * `gap == 0, ones >= 1`              — `ones` consecutive `'t'` ticks.
    * `gap >= 1, ones == 1`              — `gap` `'f'`s followed by one `'t'`.
  When a finite word (`period_ones == 0`) runs out of ticks, `exhausted` is
  set to `True` instead of looping on `(f)*`.
  """

  __slots__ = ('_rc', 'gap', 'ones', 'is_const_ones', 'exhausted')

  def __init__(self, word: PeriodicWord):
    self._rc = _RunCursor(word)
    self.gap = 0
    self.ones = 0
    self.is_const_ones = False
    self.exhausted = False
    self._refill()

  def _refill(self) -> None:
    """Advances to the next `'t'` run (or marks `exhausted` on `(f)*` tail)."""
    pending_f = 0
    rc = self._rc
    while not rc.bit:
      if rc.is_const_tail:
        self.gap = 0
        self.ones = 0
        self.is_const_ones = False
        self.exhausted = True
        return
      pending_f += rc.rem
      rc.advance(rc.rem)
    if pending_f > 0:
      self.gap = pending_f
      self.ones = 1
      self.is_const_ones = False
      rc.advance(1)
    elif rc.is_const_tail:
      self.gap = 0
      self.ones = 0
      self.is_const_ones = True
    else:
      self.gap = 0
      self.ones = rc.rem
      self.is_const_ones = False
      rc.advance(rc.rem)

  def available_ones(self, limit: int) -> int:
    """Returns consecutive zero-gap `'t'` ticks available up to `limit`."""
    if self.gap > 0 or self.exhausted:
      return 0
    return limit if self.is_const_ones else min(self.ones, limit)

  def consume_ones(self, count: int) -> None:
    """Consumes `count >= 1` zero-gap ticks when `self.gap == 0`."""
    if self.is_const_ones:
      return
    self.ones -= count
    if self.ones == 0:
      self._refill()

  def consume_one_tick(self) -> int:
    """Consumes one tick and returns its leading `'f'`-gap (`>= 0`)."""
    if self.exhausted:
      raise RuntimeError('Cannot consume tick from exhausted _GapCursor.')
    g = self.gap
    if g > 0:
      self._refill()
      return g
    self.consume_ones(1)
    return 0


class PeriodicWord:
  """Canonical run-length-encoded eventually periodic boolean word `u(v)*`."""

  __slots__ = (
      'prefix',
      'period',
      'prefix_len',
      'prefix_ones',
      'period_len',
      'period_ones',
      '_hash',
  )

  prefix: Runs
  period: Runs
  prefix_len: int
  prefix_ones: int
  period_len: int
  period_ones: int
  _hash: int

  def __init__(
      self, prefix: Sequence[Run] = (), period: Sequence[Run] = ((True, 1),)
  ):
    """Initializes a canonical `PeriodicWord` from prefix and period runs."""
    norm_u, norm_v = normalize_runs(prefix, period)
    self.prefix = norm_u
    self.period = norm_v
    self.prefix_len = sum(c for _, c in norm_u)
    self.prefix_ones = sum(c for b, c in norm_u if b)
    self.period_len = sum(c for _, c in norm_v)
    self.period_ones = sum(c for b, c in norm_v if b)
    self._hash = hash((norm_u, norm_v))

  @property
  def is_all_true(self) -> bool:
    """True when this word is the base clock `(t)*` (`base`)."""
    return not self.prefix and self.period == ((True, 1),)

  @property
  def is_all_false(self) -> bool:
    """True when this word is the empty clock `(f)*`."""
    return not self.prefix and self.period == ((False, 1),)

  @property
  def is_infinitely_active(self) -> bool:
    """True when the repeating period contains at least one `'t'` tick."""
    return self.period_ones > 0

  @property
  def pure_left_shift(self) -> int | None:
    """Returns `k >= 0` iff this word is `fk(t)*`, else `None`."""
    if self.period != ((True, 1),):
      return None
    if not self.prefix:
      return 0
    if len(self.prefix) == 1 and not self.prefix[0][0]:
      return self.prefix[0][1]
    return None

  @property
  def rate(self) -> tuple[int, int]:
    """Asymptotic tick rate as reduced `(numerator, denominator)`."""
    if self.period_ones == 0:
      return (0, 1)
    g = math.gcd(self.period_ones, self.period_len)
    return (self.period_ones // g, self.period_len // g)

  def value_at(self, index: int) -> bool:
    """Returns the boolean bit at `index >= 0` in `O(runs)` time."""
    validate_non_negative_int(index, 'PeriodicWord index')
    if index < self.prefix_len:
      runs, rem = self.prefix, index
    else:
      runs, rem = self.period, (index - self.prefix_len) % self.period_len
    for bit, count in runs:
      if rem < count:
        return bit
      rem -= count
    raise AssertionError('Unreachable PeriodicWord index.')

  def trace(self, horizon: int) -> list[bool]:
    """Materializes the first `horizon` boolean ticks as a Python list."""
    validate_non_negative_int(horizon, 'horizon')
    if horizon == 0:
      return []
    out: list[bool] = []
    rc = _RunCursor(self)
    rem = horizon
    while rem > 0:
      take = rc.available(rem)
      out.extend([rc.bit] * take)
      rc.advance(take)
      rem -= take
    return out

  def iter_bits(self) -> Iterator[bool]:
    """Yields infinite boolean ticks of this periodic word."""
    for bit, count in self.prefix:
      yield from itertools.repeat(bit, count)
    if len(self.period) == 1:
      yield from itertools.repeat(self.period[0][0])
      return
    while True:
      for bit, count in self.period:
        yield from itertools.repeat(bit, count)

  def negate(self) -> PeriodicWord:
    """Returns bitwise complement `~self`."""
    return PeriodicWord(
        tuple((not b, c) for b, c in self.prefix),
        tuple((not b, c) for b, c in self.period),
    )

  def prepend_false(self, count: int) -> PeriodicWord:
    """Returns `f<count>(t)* >> self` in `O(runs)` time."""
    validate_non_negative_int(count, 'delay')
    if count == 0 or self.is_all_false:
      return self
    return PeriodicWord(((False, count), *self.prefix), self.period)

  def to_static_sequence(self) -> StaticSequence:
    """Converts this word to a boolean `StaticSequence` (up to `MAX_WORD_LENGTH`)."""
    return StaticSequence(
        _runs_to_static_word(self.prefix),
        _runs_to_static_word(self.period),
    )

  @classmethod
  def from_static_sequence(
      cls, seq: StaticSequence, *, max_runs: int = MAX_PERIODIC_RUNS
  ) -> PeriodicWord:
    """Converts a boolean `StaticSequence` to a canonical `PeriodicWord`."""
    if not isinstance(seq, StaticSequence) or not seq.is_bool():
      raise TypeError('PeriodicWord requires a boolean StaticSequence.')
    if seq.is_one_periodic:
      return ALWAYS_TRUE if bool(seq.const_value) else ALWAYS_FALSE
    memo: dict[int, Runs] = {}
    pfx = _static_word_to_runs(seq.prefix, memo, max_runs=max_runs)
    per = _static_word_to_runs(seq.period, memo, max_runs=max_runs)
    return cls(pfx, per)

  @classmethod
  def from_bits(
      cls, prefix: Sequence[bool] = (), period: Sequence[bool] = (True,)
  ) -> PeriodicWord:
    """Constructs a canonical `PeriodicWord` from flat boolean sequences."""
    if isinstance(prefix, (str, bytes)) or isinstance(period, (str, bytes)):
      raise TypeError(
          'PeriodicWord.from_bits expects sequences of bool, not str or bytes.'
      )
    pfx: list[Run] = []
    for b in prefix:
      if not isinstance(b, bool):
        raise TypeError(
            f'PeriodicWord.from_bits elements must be bool, got '
            f'{type(b).__name__}.'
        )
      _append_run(pfx, b, 1)
    per: list[Run] = []
    for b in period:
      if not isinstance(b, bool):
        raise TypeError(
            f'PeriodicWord.from_bits elements must be bool, got '
            f'{type(b).__name__}.'
        )
      _append_run(per, b, 1)
    return cls(pfx, per)

  def format_expr(self) -> str:
    """Formats this word in unified Psyre clock syntax (`base`, `u(v)*`)."""
    return format_periodic_word_str(
        _format_runs(self.prefix), _format_runs(self.period)
    )

  def __rshift__(self, other: Any) -> PeriodicWord:
    if isinstance(other, PeriodicWord):
      return flatten(self, other)
    return NotImplemented

  def __invert__(self) -> PeriodicWord:
    return self.negate()

  def __and__(self, other: Any) -> PeriodicWord:
    if isinstance(other, PeriodicWord):
      return intersect(self, other)
    return NotImplemented

  def __or__(self, other: Any) -> PeriodicWord:
    if isinstance(other, PeriodicWord):
      return union(self, other)
    return NotImplemented

  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, PeriodicWord):
      return NotImplemented
    return self.prefix == other.prefix and self.period == other.period

  def __hash__(self) -> int:
    return self._hash

  def __str__(self) -> str:
    return self.format_expr()

  def __repr__(self) -> str:
    return f'P({self.format_expr()!r})'


ALWAYS_TRUE = PeriodicWord((), ((True, 1),))
ALWAYS_FALSE = PeriodicWord((), ((False, 1),))


def _runs_to_static_word(runs: Sequence[Run]) -> StaticWord:
  parts = [
      LiteralWord((bit,)) if count == 1 else repeat(bit, count)
      for bit, count in runs
  ]
  return word_concat(*parts)


def _static_word_to_runs(
    word: StaticWord, memo: dict[int, Runs], *, max_runs: int
) -> Runs:
  """Converts a `StaticWord` DAG to RLE boolean runs with DAG memoization."""
  wid = id(word)
  if wid in memo:
    return memo[wid]
  if isinstance(word, LiteralWord):
    out: list[Run] = []
    for item in word.items:
      _append_run(out, bool(item), 1)
      _check_run_budget(len(out), max_runs, 'from_static_sequence')
    res = tuple(out)
  elif isinstance(word, RepeatWord):
    inner = _static_word_to_runs(word.inner, memo, max_runs=max_runs)
    res = tuple(
        _repeat_runs(
            inner,
            word.count_n,
            max_runs=max_runs,
            op_name='from_static_sequence',
        )
    )
  else:
    assert isinstance(word, ConcatWord)
    out = []
    for part in word.parts:
      _extend_runs(out, _static_word_to_runs(part, memo, max_runs=max_runs))
      _check_run_budget(len(out), max_runs, 'from_static_sequence')
    res = tuple(out)
  memo[wid] = res
  return res


def _step_flatten_bits(
    c1: _RunCursor,
    c2: _RunCursor,
    w1_bits: int,
    w1: PeriodicWord,
    out: list[Run],
    *,
    max_runs: int,
    steps: int,
) -> int:
  """Advances `flatten(w1, w2)` by `w1_bits` outer bits and returns step count."""
  rem = w1_bits
  while rem > 0:
    if c2.is_const_tail and not c2.bit:
      _append_run(out, False, rem)
      return steps
    if (
        not c1.in_prefix
        and not c2.bit
        and w1.period_ones > 0
        and rem >= w1.period_len
    ):
      c2_avail = c2.available(rem)
      full_cycles = min(rem // w1.period_len, c2_avail // w1.period_ones)
      if full_cycles > 0:
        _append_run(out, False, full_cycles * w1.period_len)
        c2.advance(full_cycles * w1.period_ones)
        rem -= full_cycles * w1.period_len
        steps += 1
        _check_run_budget(max(steps, len(out)), max_runs, 'flatten')
        continue
    if not c1.bit:
      take = c1.available(rem)
      _append_run(out, False, take)
      c1.advance(take)
      rem -= take
    else:
      take = min(c1.available(rem), c2.available(rem))
      _append_run(out, c2.bit, take)
      c1.advance(take)
      c2.advance(take)
      rem -= take
    steps += 1
    _check_run_budget(max(steps, len(out)), max_runs, 'flatten')
  return steps


def flatten(
    w1: PeriodicWord, w2: PeriodicWord, *, max_runs: int = MAX_PERIODIC_RUNS
) -> PeriodicWord:
  """Evaluates subclock composition `w1 >> w2` symbolically in RLE.

  Semantics: `tick(w1 >> w2, n) = tick(w1, tick(w2, n))` — `w2` advances only
  on cycles where `w1` is True.

  Args:
    w1: Outer periodic clock word.
    w2: Inner periodic clock word stepped on `w1`'s True ticks.
    max_runs: Upper bound on RLE steps/runs before raising `ValueError`.

  Returns:
    Canonical `PeriodicWord` equal to `w1 >> w2`.
  """
  if w1.is_all_false or w2.is_all_false:
    return ALWAYS_FALSE
  if w1.is_all_true:
    return w2
  if w2.is_all_true:
    return w1
  if (shift := w1.pure_left_shift) is not None:
    return w2.prepend_false(shift)

  c1 = _RunCursor(w1)
  c2 = _RunCursor(w2)
  out_pfx: list[Run] = []
  steps = 0

  if w1.period_ones == 0:
    _step_flatten_bits(
        c1, c2, w1.prefix_len, w1, out_pfx, max_runs=max_runs, steps=steps
    )
    return PeriodicWord(out_pfx, ((False, 1),))

  # Phase 1: advance until both cursors exit their prefixes (or `c2` hits an
  # absorbing `(f)*` tail).
  while c1.in_prefix or c2.in_prefix:
    if c2.is_const_tail and not c2.bit:
      return PeriodicWord(out_pfx, ((False, 1),))
    if not c1.in_prefix and not c2.bit:
      full_cycles = c2.rem // w1.period_ones
      if full_cycles > 0:
        _append_run(out_pfx, False, full_cycles * w1.period_len)
        c2.advance(full_cycles * w1.period_ones)
        steps += 1
        _check_run_budget(max(steps, len(out_pfx)), max_runs, 'flatten')
        continue
    if not c1.bit:
      take = c1.rem
      _append_run(out_pfx, False, take)
      c1.advance(take)
    else:
      take = (
          c1.rem
          if c2.is_const_tail
          else (c2.rem if c1.is_const_tail else min(c1.rem, c2.rem))
      )
      _append_run(out_pfx, c2.bit, take)
      c1.advance(take)
      c2.advance(take)
    steps += 1
    _check_run_budget(max(steps, len(out_pfx)), max_runs, 'flatten')

  if w2.period_ones == 0:
    return PeriodicWord(out_pfx, ((False, 1),))

  # Phase 2: consume `lcm(T1, L2) // T1` full cycles of `w1.period`, emitting
  # exactly `lcm(T1, L2)` True bits so both cursors return to starting offsets.
  g_ones = math.lcm(w1.period_ones, w2.period_len)
  per_w1_bits = (g_ones // w1.period_ones) * w1.period_len
  out_per: list[Run] = []
  _step_flatten_bits(
      c1, c2, per_w1_bits, w1, out_per, max_runs=max_runs, steps=steps
  )
  return PeriodicWord(out_pfx, out_per)


def _step_bitwise(
    c1: _RunCursor,
    c2: _RunCursor,
    w1: PeriodicWord,
    w2: PeriodicWord,
    total_bits: int,
    out: list[Run],
    *,
    is_union: bool,
    max_runs: int,
    steps: int,
) -> int:
  """Steps RLE pointwise `&` or `|` over `total_bits` cycles."""
  op_name = 'union' if is_union else 'intersect'
  absorb_bit = is_union
  rem = total_bits
  while rem > 0:
    if not c1.in_prefix and c2.bit == absorb_bit:
      full = min(rem, c2.available(rem)) // w1.period_len
      if full > 0:
        skip = full * w1.period_len
        _append_run(out, absorb_bit, skip)
        c2.advance(skip)
        rem -= skip
        steps += 1
        _check_run_budget(max(steps, len(out)), max_runs, op_name)
        continue
    if not c2.in_prefix and c1.bit == absorb_bit:
      full = min(rem, c1.available(rem)) // w2.period_len
      if full > 0:
        skip = full * w2.period_len
        _append_run(out, absorb_bit, skip)
        c1.advance(skip)
        rem -= skip
        steps += 1
        _check_run_budget(max(steps, len(out)), max_runs, op_name)
        continue
    take = min(c1.available(rem), c2.available(rem))
    bit = (c1.bit or c2.bit) if is_union else (c1.bit and c2.bit)
    _append_run(out, bit, take)
    c1.advance(take)
    c2.advance(take)
    rem -= take
    steps += 1
    _check_run_budget(max(steps, len(out)), max_runs, op_name)
  return steps


def _bitwise_combine(
    w1: PeriodicWord,
    w2: PeriodicWord,
    *,
    is_union: bool,
    max_runs: int = MAX_PERIODIC_RUNS,
) -> PeriodicWord:
  """Computes exact RLE boolean intersection (`&`) or union (`|`)."""
  c1 = _RunCursor(w1)
  c2 = _RunCursor(w2)
  out_pfx: list[Run] = []
  steps = _step_bitwise(
      c1,
      c2,
      w1,
      w2,
      max(w1.prefix_len, w2.prefix_len),
      out_pfx,
      is_union=is_union,
      max_runs=max_runs,
      steps=0,
  )
  out_per: list[Run] = []
  _step_bitwise(
      c1,
      c2,
      w1,
      w2,
      math.lcm(w1.period_len, w2.period_len),
      out_per,
      is_union=is_union,
      max_runs=max_runs,
      steps=steps,
  )
  return PeriodicWord(out_pfx, out_per)


def intersect(
    w1: PeriodicWord, w2: PeriodicWord, *, max_runs: int = MAX_PERIODIC_RUNS
) -> PeriodicWord:
  """Returns pointwise boolean intersection `w1 & w2`."""
  if w1.is_all_false or w2.is_all_false:
    return ALWAYS_FALSE
  if w1.is_all_true or w1 == w2:
    return w2
  if w2.is_all_true:
    return w1
  s1, s2 = w1.pure_left_shift, w2.pure_left_shift
  if s1 is not None and s2 is not None:
    return delay(max(s1, s2))
  return _bitwise_combine(w1, w2, is_union=False, max_runs=max_runs)


def union(
    w1: PeriodicWord, w2: PeriodicWord, *, max_runs: int = MAX_PERIODIC_RUNS
) -> PeriodicWord:
  """Returns pointwise boolean union `w1 | w2`."""
  if w1.is_all_true or w2.is_all_true:
    return ALWAYS_TRUE
  if w1.is_all_false or w1 == w2:
    return w2
  if w2.is_all_false:
    return w1
  s1, s2 = w1.pure_left_shift, w2.pure_left_shift
  if s1 is not None and s2 is not None:
    return delay(min(s1, s2))
  return _bitwise_combine(w1, w2, is_union=True, max_runs=max_runs)


def _step_left_unify(
    c1: _RunCursor,
    c2: _RunCursor,
    w1: PeriodicWord,
    w2: PeriodicWord,
    total_bits: int,
    x1_out: list[Run],
    x2_out: list[Run],
    com_out: list[Run],
    *,
    max_runs: int,
    steps: int,
) -> tuple[int, int]:
  """Steps RLE `left_unify` over `total_bits`, returning `(steps, com_ones)`."""
  rem = total_bits
  com_ones = 0
  while rem > 0:
    if not c1.in_prefix and not c2.bit:
      full = min(rem, c2.available(rem)) // w1.period_len
      if full > 0:
        skip = full * w1.period_len
        _append_run(com_out, False, skip)
        _append_run(x1_out, False, full * w1.period_ones)
        c2.advance(skip)
        rem -= skip
        steps += 1
        _check_run_budget(
            max(steps, len(x1_out), len(x2_out), len(com_out)),
            max_runs,
            'left_unify',
        )
        continue
    if not c2.in_prefix and not c1.bit:
      full = min(rem, c1.available(rem)) // w2.period_len
      if full > 0:
        skip = full * w2.period_len
        _append_run(com_out, False, skip)
        _append_run(x2_out, False, full * w2.period_ones)
        c1.advance(skip)
        rem -= skip
        steps += 1
        _check_run_budget(
            max(steps, len(x1_out), len(x2_out), len(com_out)),
            max_runs,
            'left_unify',
        )
        continue
    take = min(c1.available(rem), c2.available(rem))
    b1, b2 = c1.bit, c2.bit
    if b1 and b2:
      com_ones += take
    _append_run(com_out, b1 and b2, take)
    if b1:
      _append_run(x1_out, b2, take)
    if b2:
      _append_run(x2_out, b1, take)
    c1.advance(take)
    c2.advance(take)
    rem -= take
    steps += 1
    _check_run_budget(
        max(steps, len(x1_out), len(x2_out), len(com_out)),
        max_runs,
        'left_unify',
    )
  return steps, com_ones


def left_unify(
    w1: PeriodicWord, w2: PeriodicWord, *, max_runs: int = MAX_PERIODIC_RUNS
) -> tuple[PeriodicWord, PeriodicWord, PeriodicWord] | None:
  """Computes fastest `(x1', x2', common)` satisfying `w1 >> x1' == w2 >> x2'`.

  Because `w >> z` can only tick when `w == True`, the fastest common clock is
  boolean intersection `w1 & w2`. Returns `None` when `w1 & w2` has no
  infinitely active ticks (e.g., `(tf)*` vs `(ft)*`).

  Args:
    w1: Left periodic modifier on the first clock.
    w2: Left periodic modifier on the second clock.
    max_runs: Upper bound on intermediate RLE steps/runs.

  Returns:
    `(x1', x2', common)` or `None` if disjoint / finitely active only.
  """
  if not w1.is_infinitely_active or not w2.is_infinitely_active:
    return None
  if w1 == w2:
    return (ALWAYS_TRUE, ALWAYS_TRUE, w1)
  if w1.is_all_true:
    return (w2, ALWAYS_TRUE, w2)
  if w2.is_all_true:
    return (ALWAYS_TRUE, w1, w1)
  s1, s2 = w1.pure_left_shift, w2.pure_left_shift
  if s1 is not None and s2 is not None:
    k = max(s1, s2)
    return (delay(k - s1), delay(k - s2), delay(k))

  c1 = _RunCursor(w1)
  c2 = _RunCursor(w2)
  x1_pfx: list[Run] = []
  x2_pfx: list[Run] = []
  com_pfx: list[Run] = []
  steps, _ = _step_left_unify(
      c1,
      c2,
      w1,
      w2,
      max(w1.prefix_len, w2.prefix_len),
      x1_pfx,
      x2_pfx,
      com_pfx,
      max_runs=max_runs,
      steps=0,
  )
  x1_per: list[Run] = []
  x2_per: list[Run] = []
  com_per: list[Run] = []
  _, com_ones = _step_left_unify(
      c1,
      c2,
      w1,
      w2,
      math.lcm(w1.period_len, w2.period_len),
      x1_per,
      x2_per,
      com_per,
      max_runs=max_runs,
      steps=steps,
  )
  if com_ones == 0:
    return None
  return (
      PeriodicWord(x1_pfx, x1_per),
      PeriodicWord(x2_pfx, x2_per),
      PeriodicWord(com_pfx, com_per),
  )


def _step_right_unify_ticks(
    g1: _GapCursor,
    g2: _GapCursor,
    num_ticks: int,
    u1_out: list[Run],
    u2_out: list[Run],
    com_out: list[Run],
    *,
    max_runs: int,
    steps: int,
) -> int:
  """Merges `num_ticks` aligned ticks from `g1` and `g2` in RLE."""
  rem = num_ticks
  while rem > 0:
    o1 = g1.available_ones(rem)
    o2 = g2.available_ones(rem)
    if o1 > 0 and o2 > 0:
      take = min(o1, o2)
      _append_run(u1_out, True, take)
      _append_run(u2_out, True, take)
      _append_run(com_out, True, take)
      g1.consume_ones(take)
      g2.consume_ones(take)
      rem -= take
    else:
      gap1 = g1.consume_one_tick()
      gap2 = g2.consume_one_tick()
      max_gap = max(gap1, gap2)
      _append_run(u1_out, True, gap1)
      if gap2 > gap1:
        _append_run(u1_out, False, gap2 - gap1)
      _append_run(u1_out, True, 1)
      _append_run(u2_out, True, gap2)
      if gap1 > gap2:
        _append_run(u2_out, False, gap1 - gap2)
      _append_run(u2_out, True, 1)
      _append_run(com_out, False, max_gap)
      _append_run(com_out, True, 1)
      rem -= 1
    steps += 1
    _check_run_budget(
        max(steps, len(u1_out), len(u2_out), len(com_out)),
        max_runs,
        'right_unify',
    )
  return steps


def right_unify(
    w1: PeriodicWord, w2: PeriodicWord, *, max_runs: int = MAX_PERIODIC_RUNS
) -> tuple[PeriodicWord, PeriodicWord, PeriodicWord] | None:
  """Computes principal `(u1', u2', common)` with `u1' >> w1 == u2' >> w2`.

  Uses the end-on-`'t'` boundary fix so inter-tick `'f'`-gaps are never split
  across period wrap-around, stretching each aligned gap to `max(gap1, gap2)`.
  Requires infinitely active operands (or both `ALWAYS_FALSE`).

  Args:
    w1: Right periodic sampler on the first clock.
    w2: Right periodic sampler on the second clock.
    max_runs: Upper bound on intermediate RLE steps/runs.

  Returns:
    `(u1', u2', common)` or `None` if either word is finite/empty (except both
    `ALWAYS_FALSE`).
  """
  if w1.is_all_false and w2.is_all_false:
    return (ALWAYS_TRUE, ALWAYS_TRUE, ALWAYS_FALSE)
  if not w1.is_infinitely_active or not w2.is_infinitely_active:
    return None
  if w1 == w2:
    return (ALWAYS_TRUE, ALWAYS_TRUE, w1)
  if w1.is_all_true:
    return (w2, ALWAYS_TRUE, w2)
  if w2.is_all_true:
    return (ALWAYS_TRUE, w1, w1)

  g1 = _GapCursor(w1)
  g2 = _GapCursor(w2)
  # Peel `max(#t(u1), #t(u2)) + 1` ticks so both cursors end on `'t'` strictly
  # inside their repeating periods.
  target_t = max(w1.prefix_ones, w2.prefix_ones) + 1
  u1_pfx: list[Run] = []
  u2_pfx: list[Run] = []
  com_pfx: list[Run] = []
  steps = _step_right_unify_ticks(
      g1, g2, target_t, u1_pfx, u2_pfx, com_pfx, max_runs=max_runs, steps=0
  )

  per_ticks = math.lcm(w1.period_ones, w2.period_ones)
  u1_per: list[Run] = []
  u2_per: list[Run] = []
  com_per: list[Run] = []
  _step_right_unify_ticks(
      g1, g2, per_ticks, u1_per, u2_per, com_per, max_runs=max_runs, steps=steps
  )
  return (
      PeriodicWord(u1_pfx, u1_per),
      PeriodicWord(u2_pfx, u2_per),
      PeriodicWord(com_pfx, com_per),
  )


def same_asymptotic_rate(w1: PeriodicWord, w2: PeriodicWord) -> bool:
  """Returns True iff `w1` and `w2` have equal asymptotic tick rate."""
  if w1.period_ones == 0 and w2.period_ones == 0:
    return w1.prefix_ones == w2.prefix_ones
  return w1.period_ones * w2.period_len == w2.period_ones * w1.period_len


def _require_equal_rates(prod: PeriodicWord, cons: PeriodicWord) -> None:
  if not same_asymptotic_rate(prod, cons):
    if prod.period_ones == 0 and cons.period_ones == 0:
      raise ValueError(
          f'Incompatible finite tick counts: {prod} ({prod.prefix_ones} ticks) '
          f'vs {cons} ({cons.prefix_ones} ticks).'
      )
    raise ValueError(
        f'Incompatible asymptotic clock rates: {prod} (rate {prod.rate}) '
        f'vs {cons} (rate {cons.rate}).'
    )


def min_causal_shift(
    prod: PeriodicWord, cons: PeriodicWord, *, max_runs: int = MAX_PERIODIC_RUNS
) -> int:
  """Returns minimal cycle shift `e >= 0` such that `prod <= delay(e) >> cons`.

  Computes `e = max_{n >= 0} max(0, tick(prod, n) - tick(cons, n))` in RLE
  without bitstring expansion.

  Args:
    prod: Producer periodic clock word.
    cons: Consumer periodic clock word.
    max_runs: Upper bound on RLE cursor steps.

  Returns:
    Minimal non-negative base-cycle shift `e`.

  Raises:
    ValueError: If asymptotic rates (or finite tick counts) differ.
  """
  _require_equal_rates(prod, cons)
  if prod == cons:
    return 0
  if prod.period_ones == 0:
    if prod.prefix_ones == 0:
      return 0
    total_ticks = prod.prefix_ones
  else:
    s1, s2 = prod.pure_left_shift, cons.pure_left_shift
    if s1 is not None and s2 is not None:
      return max(0, s1 - s2)
    total_ticks = max(prod.prefix_ones, cons.prefix_ones) + math.lcm(
        prod.period_ones, cons.period_ones
    )

  gp = _GapCursor(prod)
  gc = _GapCursor(cons)
  pos_p = -1
  pos_c = -1
  max_shift = 0
  rem = total_ticks
  steps = 0
  while rem > 0:
    ticks_done = total_ticks - rem
    op = gp.available_ones(rem)
    oc = gc.available_ones(rem)
    if op > 0 and oc > 0:
      take = min(op, oc)
      pos_p += take
      pos_c += take
      gp.consume_ones(take)
      gc.consume_ones(take)
      rem -= take
      steps += 1
      _check_run_budget(steps, max_runs, 'min_causal_shift')
      continue
    # O(1) full-cycle skip once the gap cursor has passed its prefix boundary
    # (`ticks_done > prefix_ones`, so the next `period_ones` ticks form a pure
    # cyclic rotation of `period` of length `period_len`).
    if (
        op > 0
        and cons.period_ones > 0
        and ticks_done > cons.prefix_ones
        and not gc.is_const_ones
    ):
      full = op // cons.period_ones
      if full > 0:
        skip = full * cons.period_ones
        pos_p += skip
        pos_c += full * cons.period_len
        gp.consume_ones(skip)
        rem -= skip
        steps += 1
        _check_run_budget(steps, max_runs, 'min_causal_shift')
        continue
    if (
        oc > 0
        and prod.period_ones > 0
        and ticks_done > prod.prefix_ones
        and not gp.is_const_ones
    ):
      full = oc // prod.period_ones
      if full > 0:
        skip = full * prod.period_ones
        pos_p += full * prod.period_len
        pos_c += skip
        gc.consume_ones(skip)
        rem -= skip
        diff = pos_p - pos_c
        if diff > max_shift:
          max_shift = diff
        steps += 1
        _check_run_budget(steps, max_runs, 'min_causal_shift')
        continue
    pos_p += gp.consume_one_tick() + 1
    pos_c += gc.consume_one_tick() + 1
    diff = pos_p - pos_c
    if diff > max_shift:
      max_shift = diff
    rem -= 1
    steps += 1
    _check_run_budget(steps, max_runs, 'min_causal_shift')
  return max_shift


def max_clock_delay(
    prod: PeriodicWord, cons: PeriodicWord, *, max_runs: int = MAX_PERIODIC_RUNS
) -> int:
  """Returns exact peak in-flight tokens `max_i (#t(prod[:i]) - #t(cons[:i]))`.

  Requires equal asymptotic rates and causal arrival (`prod <= cons`).

  Args:
    prod: Producer periodic clock word.
    cons: Consumer periodic clock word.
    max_runs: Upper bound on RLE cursor steps.

  Returns:
    Exact minimum FIFO depth `L >= 0`.

  Raises:
    ValueError: If rates differ or `cons` ever overtakes `prod`.
  """
  _require_equal_rates(prod, cons)
  if prod == cons:
    return 0
  s1, s2 = prod.pure_left_shift, cons.pure_left_shift
  if s1 is not None and s2 is not None:
    if s1 > s2:
      raise ValueError(
          f'Non-causal clock edge: producer {prod} lags consumer {cons}.'
      )
    return s2 - s1

  cp = _RunCursor(prod)
  cc = _RunCursor(cons)
  total_bits = max(prod.prefix_len, cons.prefix_len) + math.lcm(
      prod.period_len, cons.period_len
  )
  occ = 0
  max_occ = 0
  rem = total_bits
  steps = 0
  while rem > 0:
    # O(1) full-cycle skip: when one cursor is in its period and the other
    # stays constant across `full` complete cycles, every tick in the block has
    # the same sign of `delta = int(cp.bit) - int(cc.bit)`, so `occ` is
    # monotonic and its exact min/max occurs at the end of the `full` cycles.
    if not cp.in_prefix and not cp.is_const_tail:
      full = min(rem, cc.available(rem)) // prod.period_len
      if full > 0:
        skip = full * prod.period_len
        occ += (
            full * (prod.period_ones - prod.period_len)
            if cc.bit
            else full * prod.period_ones
        )
        if occ < 0:
          raise ValueError(
              f'Non-causal clock edge: producer {prod} lags consumer {cons}.'
          )
        if occ > max_occ:
          max_occ = occ
        cc.advance(skip)
        rem -= skip
        steps += 1
        _check_run_budget(steps, max_runs, 'max_clock_delay')
        continue
    if not cc.in_prefix and not cc.is_const_tail:
      full = min(rem, cp.available(rem)) // cons.period_len
      if full > 0:
        skip = full * cons.period_len
        occ += (
            full * (cons.period_len - cons.period_ones)
            if cp.bit
            else -full * cons.period_ones
        )
        if occ < 0:
          raise ValueError(
              f'Non-causal clock edge: producer {prod} lags consumer {cons}.'
          )
        if occ > max_occ:
          max_occ = occ
        cp.advance(skip)
        rem -= skip
        steps += 1
        _check_run_budget(steps, max_runs, 'max_clock_delay')
        continue

    take = min(cp.available(rem), cc.available(rem))
    delta = int(cp.bit) - int(cc.bit)
    end_occ = occ + take * delta
    if delta < 0 and end_occ < 0:
      raise ValueError(
          f'Non-causal clock edge: producer {prod} lags consumer {cons}.'
      )
    if delta > 0 and end_occ > max_occ:
      max_occ = end_occ
    occ = end_occ
    cp.advance(take)
    cc.advance(take)
    rem -= take
    steps += 1
    _check_run_budget(steps, max_runs, 'max_clock_delay')
  return max_occ


def universal_buffer_cap(
    k1: int,
    w1: PeriodicWord,
    k2: int,
    w2: PeriodicWord,
    *,
    max_runs: int = MAX_PERIODIC_RUNS,
) -> int:
  """Returns closed-form polymorphic FIFO capacity over all infinite `?b`.

  For `C1(?b) = fk1(t)* >> ?b >> w1` and `C2(?b) = fk2(t)* >> ?b >> w2`:
    * Causal for all infinite `?b` iff `min_causal_shift(w1, w2) == 0` and
      `min_causal_shift(fk1 + w1, fk2 + w2) == 0`.
    * Exact peak capacity across all `?b` equals
      `max(max_clock_delay(w1, w2), max_clock_delay(fk1 + w1, fk2 + w2))`.

  Args:
    k1: Producer left base-cycle shift (`>= 0`).
    w1: Producer right periodic sampler.
    k2: Consumer left base-cycle shift (`>= 0`).
    w2: Consumer right periodic sampler.
    max_runs: Upper bound on intermediate RLE runs.

  Returns:
    Exact minimum buffer capacity `L >= 0`.

  Raises:
    ValueError: If rates differ or the edge is non-causal in either regime.
  """
  validate_non_negative_int(k1, 'k1')
  validate_non_negative_int(k2, 'k2')
  sparse_cap = max_clock_delay(w1, w2, max_runs=max_runs)
  if k1 == k2:
    return sparse_cap
  common = min(k1, k2)
  dense_cap = max_clock_delay(
      w1.prepend_false(k1 - common),
      w2.prepend_false(k2 - common),
      max_runs=max_runs,
  )
  return max(sparse_cap, dense_cap)


def is_strict_moore(
    k1: int,
    w1: PeriodicWord,
    k2: int,
    w2: PeriodicWord,
    *,
    max_runs: int = MAX_PERIODIC_RUNS,
) -> bool:
  """True iff `f(t)* >> C1(?b) <= C2(?b)` holds for every infinite `?b`.

  When True, every token arrives at least 1 base cycle before consumption
  regardless of `?b`, so the buffer is strictly Moore (cycle-breaking, zero
  combinational bypass path).

  Args:
    k1: Producer left base-cycle shift (`>= 0`).
    w1: Producer right periodic sampler.
    k2: Consumer left base-cycle shift (`>= 0`).
    w2: Consumer right periodic sampler.
    max_runs: Upper bound on intermediate RLE runs.

  Returns:
    True iff the edge is strictly Moore for all infinite base clocks `?b`.
  """
  validate_non_negative_int(k1, 'k1')
  validate_non_negative_int(k2, 'k2')
  if not same_asymptotic_rate(w1, w2):
    return False
  common = min(k1 + 1, k2)
  return (
      min_causal_shift(w1, w2, max_runs=max_runs) == 0
      and min_causal_shift(
          w1.prepend_false(k1 + 1 - common),
          w2.prepend_false(k2 - common),
          max_runs=max_runs,
      )
      == 0
  )


def delay(k: int) -> PeriodicWord:
  """Returns the pure base-cycle shift word `fk(t)*` (`base` when `k == 0`)."""
  validate_non_negative_int(k, 'delay')
  if k == 0:
    return ALWAYS_TRUE
  return PeriodicWord(((False, k),), ((True, 1),))


def burst(active: int, period: int, phase: int = 0) -> PeriodicWord:
  """Returns periodic burst emitting `active` trues every `period` ticks."""
  validate_non_negative_int(active, 'burst() active')
  validate_positive_int(period, 'burst() period')
  if active > period:
    raise ValueError(
        f'burst() active ({active}) cannot exceed period ({period}).'
    )
  validate_non_negative_int(phase, 'burst() phase')
  if active == 0:
    return ALWAYS_FALSE
  if active == period:
    return delay(phase)
  per: list[Run] = [(True, active), (False, period - active)]
  return PeriodicWord(((False, phase),) if phase else (), per)


def every(period: int, phase: int = 0) -> PeriodicWord:
  """Returns 1-in-`period` periodic word ticking at `phase + j * period`."""
  validate_positive_int(period, 'every() period')
  validate_non_negative_int(phase, 'every() phase')
  return burst(1, period, phase)


def always() -> PeriodicWord:
  """Returns the base periodic clock `(t)*` (`base`)."""
  return ALWAYS_TRUE


def never() -> PeriodicWord:
  """Returns the empty periodic clock `(f)*`."""
  return ALWAYS_FALSE


class _WordParser:
  """Recursive-descent parser for periodic word literals `u(v)*`.

  Supports `t`/`T` or `1` (True) and `f`/`F` or `0` (False), parenthesized
  periods `(v)*` (bare single-bit `v*` shorthand is also accepted on input;
  parentheses are required for repeated numeric bits `(0)k` / `(1)k`),
  caret-free finite repeat counts `k` and trailing `*`, and explicit `.`
  concatenation (required before any concatenated bare numeric bit, e.g.
  `0.1`, `(0)4.(1)*`, `(1.0)*`).
  """

  __slots__ = ('_text', '_n', '_pos', '_max_runs')

  def __init__(self, text: str, max_runs: int):
    self._text = text
    self._n = len(text)
    self._pos = 0
    self._max_runs = max_runs

  def _skip_ws(self) -> None:
    while self._pos < self._n and self._text[self._pos].isspace():
      self._pos += 1

  def _parse_int(self) -> int:
    start = self._pos
    while self._pos < self._n and '0' <= self._text[self._pos] <= '9':
      self._pos += 1
    return int(self._text[start : self._pos])

  def _consume_optional_dot(
      self, *, has_term: bool, stop_chars: str = ''
  ) -> bool:
    """Consumes an optional `.` concatenation separator after a prior term."""
    if self._text[self._pos] != '.':
      return False
    if not has_term:
      raise ValueError(
          f'Unexpected "." at position {self._pos} in {self._text!r}.'
      )
    self._pos += 1
    self._skip_ws()
    if self._pos >= self._n or self._text[self._pos] in ('.', *stop_chars):
      raise ValueError(
          f'Expected atom after "." at position {self._pos} in {self._text!r}.'
      )
    return True

  def _parse_finite_seq(self, *, depth: int) -> list[Run]:
    """Parses a parenthesized finite word sequence up to the closing `)`."""
    if depth > _MAX_PARSE_DEPTH:
      raise ValueError(
          f'Periodic word nesting exceeds {_MAX_PARSE_DEPTH}: {self._text!r}.'
      )
    out: list[Run] = []
    has_term = False
    while True:
      self._skip_ws()
      if self._pos >= self._n:
        raise ValueError(f'Unclosed "(" in periodic word {self._text!r}.')
      if self._text[self._pos] == ')':
        break
      saw_dot = self._consume_optional_dot(has_term=has_term, stop_chars=')')
      atom, _ = self._parse_atom(
          allow_star=False,
          allow_bare_digit=not has_term or saw_dot,
          depth=depth,
      )
      _extend_runs(out, atom)
      _check_run_budget(len(out), self._max_runs, 'parse')
      has_term = True
    return out

  def _parse_atom(
      self, *, allow_star: bool, allow_bare_digit: bool, depth: int
  ) -> tuple[list[Run], bool]:
    """Parses a single atom (`t`, `f`, `1`, `0`, or `(...)`) with `k`/`*`."""
    self._skip_ws()
    ch = self._text[self._pos]
    is_numeric_atom = False
    if ch in ('t', 'T'):
      self._pos += 1
      base: list[Run] = [(True, 1)]
    elif ch in ('f', 'F'):
      self._pos += 1
      base = [(False, 1)]
    elif ch in ('1', '0'):
      if not allow_bare_digit:
        raise ValueError(
            f'Adjacent numeric term {ch!r} at position {self._pos} in '
            f'{self._text!r} must be separated with "." (e.g. "0.1" or '
            '"(0)4.1").'
        )
      self._pos += 1
      base = [(ch == '1', 1)]
      is_numeric_atom = True
    elif ch == '(':
      self._pos += 1
      base = self._parse_finite_seq(depth=depth + 1)
      self._pos += 1
      if not base:
        raise ValueError(f'Empty group "()" in periodic word {self._text!r}.')
    else:
      raise ValueError(
          f'Unexpected character {ch!r} at position {self._pos} in '
          f'{self._text!r}.'
      )
    if self._pos < self._n and self._text[self._pos] == '*':
      if not allow_star:
        raise ValueError(
            f'Nested "*" is not allowed in periodic word {self._text!r}.'
        )
      self._pos += 1
      return base, True
    if self._pos < self._n and '0' <= self._text[self._pos] <= '9':
      if is_numeric_atom:
        raise ValueError(
            f'Ambiguous digit after {ch!r} at position {self._pos} in '
            f'{self._text!r}: parenthesize repeated digits as "({ch})k" or '
            'separate concatenated digits with ".".'
        )
      count = self._parse_int()
      return (
          _repeat_runs(
              base, count, max_runs=self._max_runs, op_name='parse'
          ),
          False,
      )
    return base, False

  def parse(self) -> PeriodicWord:
    """Parses the full periodic word literal into a canonical `PeriodicWord`."""
    self._skip_ws()
    if self._text[self._pos :].strip() == 'base':
      return ALWAYS_TRUE
    pfx: list[Run] = []
    per: list[Run] | None = None
    has_term = False
    while True:
      self._skip_ws()
      if self._pos >= self._n:
        break
      saw_dot = self._consume_optional_dot(has_term=has_term)
      atom, is_star = self._parse_atom(
          allow_star=True,
          allow_bare_digit=not has_term or saw_dot,
          depth=0,
      )
      if is_star:
        per = atom
        self._skip_ws()
        if self._pos < self._n:
          raise ValueError(
              f'Unexpected trailing input after period at position {self._pos} '
              f'in {self._text!r}.'
          )
        break
      _extend_runs(pfx, atom)
      _check_run_budget(len(pfx), self._max_runs, 'parse')
      has_term = True
    if per is None:
      raise ValueError(
          f'Periodic word {self._text!r} must end with a repeating period '
          '"(v)*" or "v*" (or be "base").'
      )
    return PeriodicWord(pfx, per)


def parse_periodic(
    text: str, *, max_runs: int = MAX_PERIODIC_RUNS
) -> PeriodicWord:
  """Parses a periodic word (`base`, `(tf)*`, `f5(f4t)3(f)*`, `(0)4.(1)*`)."""
  if not isinstance(text, str):
    raise TypeError(
        f'Periodic word literal must be str, got {type(text).__name__}.'
    )
  if not text.strip():
    raise ValueError('Periodic word literal cannot be empty.')
  return _WordParser(text, max_runs=max_runs).parse()


# pylint: disable=invalid-name
def P(spec: str | PeriodicWord | StaticSequence) -> PeriodicWord:
  """Constructs a `PeriodicWord` from a literal string, word, or sequence."""
  if isinstance(spec, PeriodicWord):
    return spec
  if isinstance(spec, StaticSequence):
    return PeriodicWord.from_static_sequence(spec)
  if isinstance(spec, str):
    return parse_periodic(spec)
  raise TypeError(
      'P() expects a periodic word string, PeriodicWord, or boolean '
      f'StaticSequence, got {type(spec).__name__}.'
  )


# pylint: enable=invalid-name
