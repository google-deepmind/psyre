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
"""Tests for first-order payload, PyTree, lifting, and NumPy/JAX interop."""

# pylint: disable=used-before-assignment

import ast
import collections
import copy
import dataclasses
import enum
import functools
import logging
import pathlib
import pickle
import struct
import types
from typing import Any, NamedTuple

from absl.testing import absltest

# pylint: disable=g-import-not-at-top
try:
  import numpy as np
except ImportError:
  np = None

try:
  import jax
  from jax import lax
  import jax.numpy as jnp
except ImportError:
  jax = None
  lax = None
  jnp = None

import psyre
# pylint: disable=g-importing-member,g-multiple-import
from psyre.automaton import automaton, state, until
from psyre.builder import build_graph
from psyre.clock import check_clocks
from psyre.common import (
    Absent,
    Bottom,
    LazyThunk,
    MergeSelector,
    Timing,
    fby,
    format_tag,
    ifthenelse,
    is_pure_step_func,
    is_stateful_step_func,
    logger,
    make_comb_step_func,
    make_sequ_step_func,
    matches_tag,
    merge,
    psyre_comb,
    psyre_sequ,
    reset,
    same_step_func,
    scan,
    switch,
    tag_key,
    when,
    when_selector_matches_const,
    whennot,
)
from psyre.equations import psyre_equations
from psyre.lifting import stack_output_trees
from psyre.match import case, default, match
from psyre.optimization import optimize_graph
from psyre.payload import (
    CALL_PLAN_KWARG,
    contains_stream,
    exact_value_key,
    get_pytree_node,
    is_array_object,
    is_block_handle_obj,
    is_namedtuple_type,
    is_nan_scalar,
    is_numpy_bool,
    is_numpy_scalar,
    iter_streams,
    normalize_static_argnums,
    partition_comb_args,
    register_pytree_node,
    safe_scalar_eq,
    unregister_pytree_node,
)
from psyre.scheduler import Scheduler
from psyre.static_stream import StaticSequence, StaticWord, same_const_value
from psyre.stream import SlotChannel, Stream, resolve_stream

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import


class _Color(enum.Enum):
  RED = 1
  BLUE = 2


class _CustomEqEnum(enum.Enum):
  A = 1
  B = 2

  def __eq__(self, other: Any) -> Any:
    return ('eq', self.name, getattr(other, 'name', other))


class _Pair(NamedTuple):
  first: Any
  second: Any


@dataclasses.dataclass(frozen=True)
class _Box:
  """Custom container registered via `register_pytree_node`."""

  values: tuple[Any, ...]
  tag: str


class _StrictArrayDuck:
  """Duck-typed array whose `__repr__`, `__bool__`, and `__eq__` fail."""

  def __init__(self, shape: tuple[int, ...], dtype: str = 'float32'):
    self.shape = shape
    self.dtype = dtype

  def __repr__(self) -> str:
    raise AssertionError('__repr__ must not be triggered on array objects')

  def __bool__(self) -> bool:
    raise ValueError('The truth value of an array is ambiguous.')

  def __eq__(self, other: object) -> Any:
    del other
    raise AssertionError('__eq__ must not run on distinct array objects')

  def __gt__(self, other: Any) -> Any:
    del other
    return _StrictArrayDuck(self.shape, dtype='bool')

  def __and__(self, other: Any) -> Any:
    return ('and', self.shape, other)

  def __or__(self, other: Any) -> Any:
    return ('or', self.shape, other)


class _RaisingEqObj:
  """Plain Python object whose `__eq__` raises `ValueError`."""

  def __eq__(self, other: object) -> bool:
    del other
    raise ValueError('ambiguous equality')


@dataclasses.dataclass(frozen=True)
class _Vec:
  """Custom object supporting `+` with `_Vec`, not `int(0)`."""

  x: int
  y: int

  def __add__(self, other: object) -> '_Vec':
    if not isinstance(other, _Vec):
      return NotImplemented
    return _Vec(self.x + other.x, self.y + other.y)


class _CallableObj:

  def __call__(self, x: Any) -> Any:
    return x


class _MinimalThunk(LazyThunk):

  def __init__(self, val: Any):
    self._val = val

  def __psyre_force__(self) -> Any:
    return self._val


class PayloadTest(absltest.TestCase):
  """Zero-dependency tests for first-order payloads, PyTrees, and lifting."""

  def test_no_hard_numpy_or_jax_import_and_exports(self):
    pkg_dir = pathlib.Path(psyre.__file__).parent
    module_paths = sorted(pkg_dir.glob('*.py')) + sorted(
        (pkg_dir / 'equations').glob('*.py')
    )
    self.assertGreaterEqual(len(module_paths), 10)
    forbidden = frozenset({'numpy', 'jax'})
    for mod_path in module_paths:
      tree = ast.parse(
          mod_path.read_text(encoding='utf-8'), filename=str(mod_path)
      )
      for node in ast.walk(tree):
        if isinstance(node, ast.Import):
          for alias in node.names:
            self.assertNotIn(alias.name.split('.', 1)[0], forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
          self.assertNotIn(node.module.split('.', 1)[0], forbidden)
    for name in (
        'is_pure_step_func',
        'register_pytree_node',
        'unregister_pytree_node',
    ):
      self.assertIn(name, psyre.__all__)
      self.assertTrue(hasattr(psyre, name))

  def test_reject_callable_and_nested_streams_strict_first_order(self):
    def fn(x):
      return x

    one_lambda = lambda x: x + 1
    callable_obj = _CallableObj()
    for bad in (
        fn,
        lambda: 1,
        one_lambda,
        len,
        'abc'.upper,
        functools.partial(fn, 1),
        int,
        callable_obj,
        (1, [2, one_lambda]),
        {'k': len},
        {fn: 'v'},
        types.MappingProxyType({'nested': callable_obj}),
        {fn},
        frozenset({len}),
    ):
      with self.assertRaisesRegex(TypeError, 'first-order'):
        Stream.constant(bad)
      with self.assertRaisesRegex(TypeError, 'first-order'):
        StaticSequence.constant(bad)
      with self.assertRaisesRegex(TypeError, 'first-order'):
        Stream(bad)

    for seq in ([1, fn], [1, (2, len)], [1, {'a': callable_obj}]):
      with self.assertRaisesRegex(TypeError, 'first-order'):
        Stream(seq)
    for bad_call in (
        lambda: StaticWord(fn),
        lambda: resolve_stream(one_lambda),
        lambda: resolve_stream(callable_obj),
    ):
      with self.assertRaisesRegex(TypeError, 'first-order'):
        bad_call()

    # Cycles terminate cleanly (both benign and callable-bearing).
    cyclic_ok: list[Any] = [1]
    cyclic_ok.append(cyclic_ok)
    self.assertIs(Stream.constant(cyclic_ok).static_value_at(0), cyclic_ok)
    cyclic_bad: list[Any] = []
    cyclic_bad.extend((cyclic_bad, fn))
    with self.assertRaisesRegex(TypeError, 'first-order'):
      Stream.constant(cyclic_bad)

    # Dynamic push and selector tags reject callables; `scan(op=)` accepts them.
    @psyre_comb
    def emit_nested_fn(x):
      return {'cb': (len, x)}

    with self.assertRaises(ExceptionGroup) as ctx:
      Scheduler.run(lambda: emit_nested_fn(Stream([1, 2])), horizon=2)
    self.assertIsInstance(ctx.exception.exceptions[0], TypeError)
    self.assertRegex(str(ctx.exception.exceptions[0]), 'first-order')

    def bad_match():
      with match(Stream(1)) as m:
        with case(len):
          m.y = Stream(2)
        with default():
          m.y = Stream(3)
      return m.y

    def bad_automaton():
      with automaton(init=len) as a:
        with state(len):
          a.y = Stream(1)
          until(Stream(False), len)
      return a.y

    for bad_graph in (
        lambda: when(Stream(1), Stream(2), values=[len]),
        lambda: merge(Stream(1), {len: Stream(2)}),
        lambda: switch(Stream(1), {len: Stream(2)}),
        bad_match,
        bad_automaton,
    ):
      with self.assertRaisesRegex(TypeError, 'first-order'):
        build_graph(bad_graph)

    self.assertEqual(
        Scheduler.run(
            lambda: scan(Stream([1, 2, 3, 4]), op=lambda a, b: a * b),
            horizon=4,
        ),
        [1, 2, 6, 24],
    )

    # Nested `Stream` rejection preserves `LazyThunk` error precedence.
    existing = Stream([1, 2])
    thunk = _MinimalThunk(1)
    for bad_thunk in (
        lambda: Stream(thunk),
        lambda: Stream.constant(thunk),
        lambda: Stream(existing, period=thunk),
        lambda: Stream(existing, period=[thunk]),
    ):
      with self.assertRaisesRegex(TypeError, 'LazyThunk'):
        bad_thunk()
    for bad_stream in (
        lambda: Stream.constant(existing),
        lambda: Stream.constant([existing]),
        lambda: Stream(existing, period=[1, 2]),
        lambda: Stream(1, period=existing),
        lambda: Stream([existing]),
        lambda: Stream.periodic([existing], [0]),
        lambda: StaticWord([existing]),
        lambda: SlotChannel(Stream()).push(existing, 0),
    ):
      with self.assertRaisesRegex(TypeError, 'Stream'):
        bad_stream()
    for sentinel in (Absent, Bottom):
      with self.assertRaises(TypeError):
        Stream.constant(sentinel)
    with self.assertRaises(TypeError):
      StaticSequence([1], [2])  # type: ignore[arg-type]

  def test_constants_tags_duck_arrays_and_bool_stream_guards(self):
    raising = _RaisingEqObj()
    word = StaticWord([10, 20])
    ta, tb, tf = Scheduler.run(
        lambda: (
            Stream.constant([1, 2, 3]),
            Stream.constant(word),
            Stream.constant(raising),
        ),
        horizon=2,
    )
    self.assertEqual(ta, [[1, 2, 3]] * 2)
    self.assertEqual(tb, [word] * 2)
    self.assertTrue(all(v is raising for v in tf))
    self.assertTrue(same_const_value(raising, raising))
    self.assertFalse(same_const_value(_RaisingEqObj(), _RaisingEqObj()))
    self.assertFalse(matches_tag(_RaisingEqObj(), _RaisingEqObj()))
    self.assertFalse(matches_tag(Stream([1]), Stream([1])))
    self.assertFalse(matches_tag(_MinimalThunk(1), _MinimalThunk(1)))

    # Complex signed zeros and NaNs.
    self.assertFalse(same_const_value(complex(-0.0, 0.0), complex(0.0, 0.0)))
    self.assertFalse(same_const_value(complex(0.0, -0.0), complex(0.0, 0.0)))
    self.assertTrue(same_const_value(complex(-0.0, -0.0), complex(-0.0, -0.0)))
    self.assertTrue(is_nan_scalar(float('nan')))
    self.assertTrue(is_nan_scalar(complex(0.0, float('nan'))))
    self.assertFalse(is_nan_scalar(complex(1.0, 2.0)))

    # Duck arrays never invoke `__repr__`, `__bool__`, or `__eq__`.
    d1, d2 = _StrictArrayDuck((4, 8), dtype='bfloat16'), _StrictArrayDuck((2,))
    self.assertTrue(is_array_object(d1))
    self.assertFalse(is_array_object(42))
    self.assertFalse(is_array_object({'shape': (2,), 'dtype': 'int'}))
    self.assertEqual(format_tag(d1), 'bfloat16[4,8]')
    self.assertEqual(format_tag(_StrictArrayDuck((), 'float32')), 'float32[]')
    self.assertEqual(
        StaticSequence.constant(d1).format_compact(), 'bfloat16[4,8]'
    )
    # Truncating structured constants appends matching closing delimiters.
    zero_mat = ((0.0, 0.0, 0.0, 0.0),) * 4
    self.assertEqual(
        StaticSequence.constant(zero_mat).format_compact(),
        '((0.0, 0.0, 0.0, 0.0), …)',
    )
    self.assertEqual(
        format_tag({'alpha': 'hello world'}, 16), "{'alpha': 'hell…'}"
    )
    self.assertEqual(format_tag(('a(b', 'cdefghijkl'), 14), "('a(b', 'cdef…')")
    self.assertEqual(
        format_tag(_StrictArrayDuck((10, 20, 30, 40, 50), 'float32'), 12),
        'float32[10,…]',
    )
    self.assertIn('bfloat16[4,8]', str(Stream.constant(d1)))
    self.assertIsNone(when_selector_matches_const(None, d1))
    self.assertTrue(same_const_value(d1, d1))
    self.assertFalse(same_const_value(d1, d2))
    self.assertFalse(matches_tag(d1, d2))

    # Equations repr and DEBUG logging avoid `duck.__repr__`.
    with psyre_equations(optimize=False):

      class eq_blk:  # pylint: disable=invalid-name
        out = a == d1
        repr_before = repr(out)
        a = Stream.constant(d1)
        __output__ = out

      self.assertIn('bfloat16[4,8]', eq_blk.repr_before)

    records: list[logging.LogRecord] = []

    class _CapHandler(logging.Handler):

      def emit(self, record: logging.LogRecord) -> None:
        records.append(record)

    @psyre_comb(static_argnames='aux')
    def pass_duck(x, aux=None):
      del aux
      return x

    handler = _CapHandler()
    logger.addHandler(handler)
    orig_level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
      res = Scheduler.run(
          lambda: pass_duck(Stream.constant(d1), aux=d2), horizon=1
      )
      self.assertIs(res[0], d1)
      self.assertTrue(any('bfloat16[4,8]' in r.getMessage() for r in records))
    finally:
      logger.removeHandler(handler)
      logger.setLevel(orig_level)

    # Conservative `is_bool_stream` guard & non-folding duck comparisons.
    g_sc = build_graph(
        lambda: (
            Stream([1, 2]) > 1,
            Stream([_Color.RED]) == _Color.RED,
            Stream([_CustomEqEnum.A]) == _CustomEqEnum.A,
            Stream(name='ext') > 0,
            pass_duck(Stream([1, 2])) > 0,
        ),
        optimize=False,
    )
    self.assertTrue(g_sc.is_bool_stream(g_sc.output[0]))
    self.assertTrue(g_sc.is_bool_stream(g_sc.output[1]))
    self.assertFalse(g_sc.is_bool_stream(g_sc.output[2]))
    self.assertFalse(g_sc.is_bool_stream(g_sc.output[3]))
    self.assertFalse(g_sc.is_bool_stream(g_sc.output[4]))

    g_duck = build_graph(
        lambda: (lambda c: (c & False, c | True))(Stream.constant(d1) > 0),
        optimize=True,
    )
    self.assertFalse(g_duck.output[0].static)
    self.assertFalse(g_duck.output[1].static)
    self.assertEqual(
        Scheduler.run_graph(g_duck, horizon=1),
        ([('and', (4, 8), False)], [('or', (4, 8), True)]),
    )

    # Scalar boolean still optimizes and clocks `~p`; `ifthenelse` stays scalar.
    def clock_prog():
      x = Stream([1, 2, 3, 4])
      odd_p = (x & 1) == 1
      return when(odd_p, x), whennot(~odd_p, x)

    g_clk = build_graph(clock_prog, timing=Timing.SYNC, optimize=True)
    check_clocks(g_clk)
    self.assertEqual(
        Scheduler.run_graph(g_clk, horizon=4),
        ([1, Absent, 3, Absent], [1, Absent, 3, Absent]),
    )
    with self.assertRaises(ExceptionGroup) as eg:
      Scheduler.run(
          lambda: ifthenelse(Stream.constant(d2), Stream(1), Stream(0)),
          horizon=1,
      )
    self.assertIsInstance(eg.exception.exceptions[0], ValueError)

  def test_stream_indexing_guards_and_sum(self):
    alias = Stream[int]
    self.assertIsInstance(alias, types.GenericAlias)
    self.assertEqual((alias.__origin__, alias.__args__), (Stream, (int,)))

    s = Stream([(10, 20, 30)])
    with self.assertRaisesRegex(TypeError, 'not iterable'):
      iter(s)
    with self.assertRaisesRegex(RuntimeError, 'Stage 1'):
      s[0] = 99
    with self.assertRaisesRegex(TypeError, 'NumPy array'):
      s.__array__()

    def slice_prog():
      vecs = Stream([(10, 20, 30, 40), (1, 2, 3, 4)])
      idx, lo, hi = Stream([0, 2]), Stream([1, 0]), Stream([3, 2])
      dicts = Stream([{'k': 7}, {'k': 9}])
      return (
          vecs[0],
          vecs[0],
          vecs[1:3],
          vecs[idx],
          vecs[lo:hi],
          vecs[lo:hi],
          dicts['k'],
      )

    g = build_graph(slice_prog, optimize=True)
    self.assertIs(g.output[0], g.output[1])
    self.assertIs(g.output[4], g.output[5])
    first, _, sl, dyn, dyn_sl, _, dk = Scheduler.run_graph(g, horizon=2)
    self.assertEqual(first, [10, 1])
    self.assertEqual(sl, [(20, 30), (2, 3)])
    self.assertEqual(dyn, [10, 3])
    self.assertEqual(dyn_sl, [(20, 30), (1, 2)])
    self.assertEqual(dk, [7, 9])

    self.assertEqual(
        Scheduler.run(
            lambda: Stream([_Vec(1, 2)]).sum(Stream([_Vec(10, 20)])),
            horizon=1,
        ),
        [_Vec(11, 22)],
    )
    self.assertEqual(
        Scheduler.run(lambda: Stream([_Vec(7, 8)]).sum(), horizon=1),
        [_Vec(7, 8)],
    )

  def test_stream_setitem_mutable_pytrees_and_dataflow_schedule(self):
    # Read-modify-write on a shared mutable list across cycles (`mem[i] += 1`).
    mem_backing = [0, 0, 0]

    def rmw_list_prog():
      mem = Stream.constant(mem_backing)
      idx = Stream([0, 0, 1, 0])
      prev = mem[idx]
      mem[idx] = prev + 1
      return prev, mem[0], mem[1]

    g_rmw = build_graph(rmw_list_prog, optimize=True)
    set_nodes = [n for n in g_rmw.nodes if n.op == '__setitem__']
    self.assertLen(set_nodes, 1)
    self.assertTrue(set_nodes[0].is_stateful)
    prev_t, m0_t, m1_t = Scheduler.run_graph(g_rmw, horizon=4)
    self.assertEqual(prev_t, [0, 1, 0, 2])
    self.assertEqual(m0_t, [0, 1, 2, 2])
    self.assertEqual(m1_t, [0, 0, 0, 1])
    self.assertEqual(mem_backing, [3, 1, 0])

    # Dynamic slices, dicts, OrderedDicts, bytearrays, chained indexing,
    # custom registered mutable PyTrees, and conditional updates in `match`.
    @dataclasses.dataclass
    class _MutableTable:
      cells: list[int]

      def __getitem__(self, idx: int) -> int:
        return self.cells[idx]

      def __setitem__(self, idx: int, val: int) -> None:
        self.cells[idx] = val

    register_pytree_node(
        _MutableTable,
        lambda tbl: (tbl.cells, None),
        lambda _, ch: _MutableTable(list(ch)),
    )
    self.addCleanup(unregister_pytree_node, _MutableTable)
    self.assertFalse(
        same_const_value(_MutableTable([0, 0]), _MutableTable([0, 0]))
    )

    arr_raw = [0, 0, 0, 0]
    dict_raw = {'a': 0, 'b': 0}

    def containers_prog():
      arr = Stream.constant(arr_raw)
      d = Stream.constant(dict_raw)
      od = Stream.constant(collections.OrderedDict([('k', 0)]))
      ba = Stream.constant(bytearray(2))
      grid = Stream.constant([[0, 0], [0, 0]])
      tbl = Stream.constant(_MutableTable([0, 0]))
      wr = Stream([True, False, True, False])
      val = Stream([10, 20, 30, 40])
      lo = Stream([0, 1, 2, 2])
      arr[lo : lo + 2] = Stream.constant([5, 6])
      with match(wr):
        with case(True):
          d['a'] = val
        with case(False):
          d['b'] = 99
      od['k'] = val
      ba[0] = Stream([65, 66, 67, 68])
      grid[Stream([0, 1, 1, 0])][Stream([1, 0, 1, 1])] = val
      tbl[Stream([0, 1, 0, 1])] = val
      return (
          arr[0],
          arr[3],
          d['a'],
          d['b'],
          od['k'],
          ba[0],
          grid[0][1],
          grid[1][1],
          tbl[0],
          tbl[1],
      )

    a0, a3, da, db, odk, ba0, g01, g11, t0, t1 = Scheduler.run(
        containers_prog, horizon=4
    )
    self.assertEqual(a0, [0, 5, 5, 5])
    self.assertEqual(a3, [0, 0, 0, 6])
    self.assertEqual(arr_raw, [5, 5, 5, 6])
    self.assertEqual(da, [0, 10, 10, 20])
    self.assertEqual(db, [0, 0, 99, 99])
    self.assertEqual(dict_raw, {'a': 20, 'b': 99})
    self.assertEqual(odk, [10, 20, 30, 40])
    self.assertEqual(ba0, [65, 66, 67, 68])
    self.assertEqual(g01, [10, 10, 10, 40])
    self.assertEqual(g11, [0, 0, 30, 30])
    self.assertEqual(t0, [10, 10, 30, 30])
    self.assertEqual(t1, [0, 20, 20, 40])

    # Cyclic `fby` + `__setitem__` runs cleanly with cycle barrier.
    def fby_prog():
      buf = Stream.constant([0, 0, 0])
      idx = fby(0, lambda: (idx + 1) % 3)
      buf[idx] = idx * 10 + 1
      return buf[0], buf[1], buf[2]

    self.assertEqual(
        Scheduler.run(fby_prog, horizon=4),
        ([0, 1, 1, 1], [0, 0, 11, 11], [0, 0, 0, 21]),
    )

    # Immutable payloads raise `TypeError` in Stage 2; sentinels rejected early.
    def bad_tuple_prog():
      tup = Stream.constant((1, 2))
      tup[0] = 9
      return tup

    def bad_proxy_prog():
      mp = Stream.constant(types.MappingProxyType({'k': 1}))
      mp['k'] = 2
      return mp

    for bad_prog in (bad_tuple_prog, bad_proxy_prog):
      with self.assertRaises(ExceptionGroup) as eg:
        Scheduler.run(bad_prog, horizon=1)
      self.assertIsInstance(eg.exception.exceptions[0], TypeError)
    with self.assertRaises(TypeError):
      build_graph(lambda: Stream.constant([0]).__setitem__(0, Absent))
    with self.assertRaises(TypeError):
      build_graph(lambda: Stream.constant([0]).__setitem__(Bottom, 1))

  def test_psyre_comb_purity_cse_nout_and_pytrees(self):
    calls = 0

    @psyre_sequ
    def stateful_tick(x):
      nonlocal calls
      while True:
        calls += 1
        x = yield x + calls

    @psyre_comb
    def pure_scale(x, factor=2):
      return x * factor

    self.assertFalse(is_pure_step_func(stateful_tick._psyre_step_func))  # pylint: disable=protected-access
    self.assertTrue(is_stateful_step_func(stateful_tick._psyre_step_func))  # pylint: disable=protected-access
    self.assertTrue(is_pure_step_func(pure_scale._psyre_step_func))  # pylint: disable=protected-access

    g_imp = build_graph(
        lambda: (stateful_tick(Stream([1, 2])), stateful_tick(Stream([1, 2]))),
        optimize=True,
    )
    self.assertIsNot(g_imp.output[0], g_imp.output[1])

    def raw(a):
      return a + 1

    sf_seq = make_sequ_step_func(raw)
    self.assertTrue(is_stateful_step_func(sf_seq))
    self.assertFalse(is_pure_step_func(sf_seq))

    sf1, sf2 = make_comb_step_func(raw), make_comb_step_func(raw)
    self.assertIn('inst_func', sf1.__code__.co_freevars)
    self.assertTrue(same_step_func(sf1, sf2))
    sf_tag = make_comb_step_func(raw)
    setattr(sf_tag, '_psyre_jax_backend', True)
    self.assertFalse(same_step_func(sf1, sf_tag))

    class _Scale:

      def __init__(self, k: int):
        self.k = k

      def __eq__(self, other: object) -> bool:
        return isinstance(other, _Scale)

      def apply(self, a: int) -> int:
        return a * self.k

    s1, s2 = _Scale(2), _Scale(3)
    self.assertTrue(
        same_step_func(
            make_comb_step_func(s1.apply),
            make_comb_step_func(s1.apply),
        )
    )
    self.assertFalse(
        same_step_func(
            make_comb_step_func(s1.apply),
            make_comb_step_func(s2.apply),
        )
    )

    # Zero-overhead fast path omits `CombCallPlan` on flat positional args.
    g_flat = build_graph(
        lambda: pure_scale(Stream([1, 2]), factor=5), optimize=False
    )
    self.assertNotIn(CALL_PLAN_KWARG, g_flat.nodes[0].kwargs)

    # Multi-output `nout` + DCE of unused projection.
    @psyre_comb(nout=2)
    def split_pair(x):
      return (x + 1, x * 10)

    g_dce = build_graph(lambda: split_pair(Stream([1, 2]))[0], optimize=True)
    self.assertLen([n for n in g_dce.nodes if n.op == '__getitem__'], 1)
    with self.assertRaisesRegex(ValueError, 'o_stream'):
      build_graph(lambda: split_pair(Stream(1), o_stream=Stream()))
    for bad_nout in (0, True):
      with self.assertRaises(ValueError):
        psyre_comb(nout=bad_nout)

    # Single-pass custom PyTree flattening, nested containers, & subclock CSE.
    flatten_calls = 0

    def _flatten_box(box: _Box) -> tuple[tuple[Any, ...], str]:
      nonlocal flatten_calls
      flatten_calls += 1
      return box.values, box.tag

    register_pytree_node(
        _Box, _flatten_box, lambda tag, ch: _Box(tuple(ch), tag)
    )
    self.addCleanup(unregister_pytree_node, _Box)

    nested_dyn = _Box((_Box((Stream([1, 2]),), 'b'),), 'a')
    dyn, _ = partition_comb_args((nested_dyn,), {})
    self.assertEqual((flatten_calls, len(dyn)), (2, 1))
    flatten_calls = 0
    nested_static = _Box((_Box((42,), 'inner'),), 'outer')
    self.assertEqual(
        partition_comb_args((nested_static,), {}), ((nested_static,), {})
    )
    self.assertEqual(flatten_calls, 2)

    @psyre_comb
    def combine_tree(tup, pair, box, mapping, *, weight=1, sl=None):
      return (
          tup[0] + tup[1][0],
          pair.first + pair.second,
          box.tag,
          box.values[0] + mapping['a'] * weight,
          len((0, 1, 2, 3, 4, 5)[sl]),
      )

    def tree_prog():
      x, y, z = Stream([1, 2]), Stream([10, 20]), Stream([100, 200])
      c = Stream([True, False])
      wx, wy = when(c, x), when(c, y)
      out = combine_tree(
          (x, [y]),
          _Pair(x, lambda: y),
          _Box((x,), 't'),
          types.MappingProxyType({'a': z}),
          weight=x,
          sl=slice(1, Stream([3, 5])),
      )
      sub1 = pure_scale((wx, wy), factor=1)
      sub2 = pure_scale((wx, wy), factor=1)
      return out, sub1, sub2

    g_tree = build_graph(tree_prog, timing=Timing.SYNC, optimize=False)
    optimize_graph(g_tree)
    self.assertIs(g_tree.output[1], g_tree.output[2])
    check_clocks(g_tree)
    t_out, t_sub, _ = Scheduler.run_graph(g_tree, horizon=2)
    self.assertEqual(
        t_out, [(11, 11, 't', 101, 2), (22, 22, 't', 402, 4)]
    )
    self.assertEqual(t_sub, [(1, 10), Absent])

    # `static_argnums`, `static_argnames`, `static_literals`, and `prepare`.
    @psyre_comb(
        static_argnums=1,
        static_argnames='post',
        static_literals=True,
        prepare=lambda x, fn, bias, post: ((x, fn, bias), {'post': post}),
    )
    def apply_static(x, reducer, bias, *, post):
      return [post() + reducer(x) + b for b in bias]

    self.assertEqual(
        Scheduler.run(
            lambda: apply_static(
                Stream([2, 5]), lambda v: v * 3, [1, 2], post=lambda: 100
            ),
            horizon=2,
        ),
        [[107, 108], [116, 117]],
    )

    with self.assertRaisesRegex(ValueError, CALL_PLAN_KWARG):
      partition_comb_args((1,), {CALL_PLAN_KWARG: 123})
    with self.assertRaises(ValueError):
      psyre_comb(static_argnums=-1)
    for bad in ('abc', b'ab', bytearray(b'a'), True):
      with self.assertRaises(TypeError):
        normalize_static_argnums(bad)  # type: ignore[arg-type]
    with self.assertRaises(TypeError):
      psyre_comb(static_argnames=[123])  # type: ignore[list-item]
    with self.assertRaises(TypeError):
      register_pytree_node('bad', lambda x: ((), None), lambda a, c: a)  # type: ignore[arg-type]
    with self.assertRaises(TypeError):
      register_pytree_node(_Box, 'bad', lambda a, c: a)  # type: ignore[arg-type]

  def test_psyre_sequ_call_plan_pytrees_nout_and_kwarg_guard(self):
    register_pytree_node(
        _Box, lambda b: (b.values, b.tag), lambda t, ch: _Box(tuple(ch), t)
    )
    self.addCleanup(unregister_pytree_node, _Box)

    @psyre_sequ(nout=2)
    def accum_pair(pair, cfg):
      sum_a, sum_b = 0, 0
      while True:
        box = cfg['box']
        sum_a += pair.first + box.values[0]
        sum_b += pair.second + box.values[1]
        pair, cfg = yield (sum_a, sum_b)

    def prog():
      xs, ys = Stream([1, 2, 3, 4]), Stream([10, 20, 30, 40])
      rst = Stream([False, False, True, False])
      gate = Stream([True, False, True, True])
      with reset(rst):
        sa, sb = accum_pair(
            _Pair(xs, ys), {'box': _Box((xs * 2, ys // 10), 'k')}
        )
      with match(gate) as m:
        with case(True):
          m.val = accum_pair(_Pair(xs, ys), {'box': _Box((xs, ys), 'k')})[0]
        with case(False):
          m.val = -1
      return sa, sb, m.val

    sync_res = Scheduler.run(prog, horizon=4, timing=Timing.SYNC)
    kahn_res = Scheduler.run(prog, horizon=4, timing=Timing.ASYNC)
    self.assertEqual(sync_res, kahn_res)
    self.assertEqual(sync_res[0], [3, 9, 9, 21])
    self.assertEqual(sync_res[1], [11, 33, 33, 77])
    self.assertEqual(sync_res[2], [2, -1, 6, 12])

    @psyre_sequ
    def kw_sequ(x, scale=1):
      while True:
        x = yield x * scale

    flat_g = build_graph(lambda: kw_sequ(Stream([1, 2]), scale=10))
    self.assertNotIn(CALL_PLAN_KWARG, flat_g.nodes[0].kwargs)
    self.assertEqual(Scheduler.run_graph(flat_g, horizon=2), [10, 20])
    with self.assertRaisesRegex(TypeError, "keyword argument 'scale'"):
      build_graph(lambda: kw_sequ(Stream([1]), scale=Stream([2])))
    with self.assertRaisesRegex(ValueError, 'o_stream='):
      build_graph(
          lambda: accum_pair(
              _Pair(Stream(1), Stream(2)),
              {'box': _Box((Stream(1), Stream(2)), 'k')},
              o_stream=Stream(),
          )
      )
    with self.assertRaisesRegex(ValueError, 'psyre_sequ nout'):
      psyre_sequ(nout=0)


@absltest.skipIf(np is None, 'numpy is not installed')
class NumpyInteropTest(absltest.TestCase):
  """Tests NEP-13/NEP-18 auto-lifting and NumPy scalar/array handling."""

  def test_numpy_nep13_nep18_multi_output_and_indexing(self):
    bias = np.array([10.0, 20.0])
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])

    def prog():
      x = Stream([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
      y = Stream([np.array([2.0, 5.0]), np.array([1.0, 2.0])])
      a = Stream([np.array([7, 10]), np.array([9, 11])])
      b = Stream([np.array([3, 4]), np.array([2, 5])])
      q, r = np.divmod(a, b)
      cond = Stream([np.array([True, False]), np.array([False, True])])
      return (
          np.sin(x),
          bias + x,
          np.add(x, [100.0, 200.0]),
          mat @ x,
          np.add.reduce(x),
          np.multiply.outer(x, y),
          q,
          r,
          Stream([mat])[:, 0],
          np.add(x, 10.0, where=cond),
          np.where(x > 2.0, y, x),
          np.concatenate([x, y], axis=0),
          np.stack([x, y], axis=0),
          np.clip(x, 1.5, 3.5),
      )

    (
        sin_t, bpx, lit, mv, red, outer, qs, rs, col, masked, wh, cat, stk, clp
    ) = Scheduler.run(prog, horizon=2)
    np.testing.assert_allclose(sin_t[0], np.sin([1.0, 2.0]))
    np.testing.assert_allclose(bpx[0], [11.0, 22.0])
    np.testing.assert_allclose(lit[1], [103.0, 204.0])
    np.testing.assert_allclose(mv[0], [5.0, 11.0])
    np.testing.assert_allclose(red, [3.0, 7.0])
    np.testing.assert_allclose(outer[0], np.outer([1.0, 2.0], [2.0, 5.0]))
    np.testing.assert_array_equal(qs[1], [4, 2])
    np.testing.assert_array_equal(rs[1], [1, 1])
    np.testing.assert_array_equal(col[0], [1.0, 3.0])
    self.assertAlmostEqual(float(masked[0][0]), 11.0)
    self.assertAlmostEqual(float(masked[1][1]), 14.0)
    np.testing.assert_allclose(wh[1], [1.0, 2.0])
    np.testing.assert_allclose(cat[0], [1.0, 2.0, 2.0, 5.0])
    np.testing.assert_allclose(stk[0], [[1.0, 2.0], [2.0, 5.0]])
    np.testing.assert_allclose(clp[0], [1.5, 2.0])

  def test_numpy_cse_and_inplace_or_asarray_rejections(self):
    def cse_prog():
      x = Stream([np.array([[1.0, 2.0], [3.0, 4.0]])])
      return (
          np.sin(x),
          np.sin(x),
          np.add.reduce(x),
          np.add.reduce(x),
          np.sum(x, axis=0),
          np.sum(x, axis=0),
          np.sum(x, axis=1),
          np.empty_like(x),
          np.empty_like(x),
      )

    g = build_graph(cse_prog, optimize=True)
    s0, s1, rd0, rd1, sm0, sm1, sm_other, e0, e1 = g.output
    self.assertIs(s0, s1)
    self.assertIs(rd0, rd1)
    self.assertIs(sm0, sm1)
    self.assertIsNot(sm0, sm_other)
    self.assertIsNot(e0, e1)

    buf = np.zeros(2)

    def check_rejections():
      s = Stream([np.array([1.0, 2.0])])
      for pattern, bad_fn in (
          ('NumPy array', lambda: np.asarray(s)),
          ('NumPy array', lambda: np.array(s)),
          ('out=', lambda: np.add(s, 1.0, out=buf)),
          ('out=', lambda: np.sum(s, out=np.zeros(()))),
          (r'\.at', lambda: np.add.at(s, 0, 1.0)),
          ('copyto', lambda: np.copyto(s, buf)),
          ('put', lambda: np.put(s, [0], [1.0])),
          ('place', lambda: np.place(s, [True, False], [1.0])),
          ('putmask', lambda: np.putmask(s, [True, False], [1.0])),
          (
              'put_along_axis',
              lambda: np.put_along_axis(s, np.array([0]), np.array([1.0]), 0),
          ),
          ('fill_diagonal', lambda: np.fill_diagonal(s, 0.0)),
      ):
        with self.assertRaisesRegex(TypeError, pattern):
          bad_fn()
      return np.add(s, 1.0, out=None)

    np.testing.assert_allclose(
        Scheduler.run(check_rejections, horizon=1)[0], [2.0, 3.0]
    )

  def test_numpy_scalars_bool_guards_subclocks_and_equations(self):
    nb_t = np.bool_(True)
    self.assertTrue(is_numpy_bool(nb_t))
    self.assertTrue(is_numpy_scalar(nb_t))
    self.assertFalse(is_array_object(nb_t))
    self.assertEqual(tag_key(nb_t), (True, True))
    self.assertTrue(matches_tag(nb_t, True))
    self.assertFalse(matches_tag(nb_t, 1))
    self.assertTrue(is_nan_scalar(np.float32('nan')))
    self.assertTrue(same_const_value(np.float32('nan'), np.float32('nan')))
    self.assertFalse(same_const_value(np.float32('nan'), np.float32('-nan')))
    self.assertFalse(same_const_value(np.float32(-0.0), np.float32(0.0)))
    self.assertFalse(
        same_const_value(
            np.complex64(complex(-0.0, 0.0)), np.complex64(complex(0.0, 0.0))
        )
    )
    self.assertTrue(same_const_value(np.array(1), np.array(1)))
    self.assertFalse(same_const_value(np.array([1, 2]), np.array([1, 2])))
    self.assertEqual(format_tag(np.zeros((2, 3), np.int64)), 'int64[2,3]')
    self.assertIsNone(when_selector_matches_const(None, np.array(True)))

    # `Stream.sum` keeps `uint8` dtype without `int(0)` widening.
    u = Scheduler.run(
        lambda: Stream([np.array([1, 2], np.uint8)]).sum(
            Stream([np.array([3, 4], np.uint8)])
        ),
        horizon=1,
    )
    self.assertEqual(u[0].dtype, np.uint8)
    np.testing.assert_array_equal(u[0], [4, 6])

    # Non-scalar bool masks do not fold; subclocks/match/Kahn/equations work.
    def sync_prog():
      x = Stream([
          np.array([1.0, 2.0]),
          np.array([3.0, 4.0]),
          np.array([5.0, 6.0]),
      ])
      x_dyn = x + 0.0
      c = Stream([np.bool_(True), np.bool_(False), np.bool_(True)])
      with match(c) as m:
        with case(True):
          m.out = np.sin(x_dyn)
        with default():
          m.out = np.multiply(x_dyn, 10.0)
      return m.out, (x > 2.0) & False, when(c, np.sum(x))

    g = build_graph(sync_prog, timing=Timing.SYNC, optimize=True)
    self.assertFalse(g.is_bool_stream(g.output[1]))
    self.assertFalse(g.output[1].static)
    m_out, mask_f, sub_sum = Scheduler.run_graph(
        g, horizon=3, clocks=check_clocks(g)
    )
    np.testing.assert_allclose(m_out[0], np.sin([1.0, 2.0]))
    np.testing.assert_allclose(m_out[1], [30.0, 40.0])
    np.testing.assert_array_equal(mask_f[0], [False, False])
    self.assertEqual((sub_sum[0], sub_sum[1], sub_sum[2]), (3.0, Absent, 11.0))

    with psyre_equations() as prog:

      class block:  # pylint: disable=invalid-name
        acc = fby(np.array([0.0, 0.0]), next_acc)
        next_acc = np.tanh(acc + x)
        q, r = np.divmod(num, den)
        x = Stream([np.array([0.5, -0.5]), np.array([1.0, 0.0])])
        num = Stream([np.array([7, 9]), np.array([11, 13])])
        den = Stream([np.array([3, 4]), np.array([5, 6])])
        __output__ = (acc, q, r)

      self.assertIsNotNone(block)

    acc_t, q_t, r_t = Scheduler.run_graph(prog.graph, horizon=2)
    np.testing.assert_allclose(acc_t[1], np.tanh([0.5, -0.5]))
    np.testing.assert_array_equal((q_t[0], r_t[0]), ([2, 2], [1, 1]))

    with self.assertRaisesRegex(TypeError, 'out='):
      with psyre_equations():

        class bad_out:  # pylint: disable=invalid-name
          _ = np.add(z, 1.0, out=np.zeros(2))
          z = Stream([np.array([1.0, 2.0])])
          __output__ = z

        del bad_out


@absltest.skipIf(jax is None, 'jax is not installed')
class JaxInteropTest(absltest.TestCase):
  """Tests core JAX array metadata, arithmetic, and `@psyre_comb` interop."""

  def test_jax_metadata_arithmetic_and_absent_short_circuit(self):
    a = jnp.array([1.0, 2.0], dtype=jnp.float32)
    b = jnp.array([10.0, 20.0], dtype=jnp.float32)
    w = jnp.array([[1.0, 0.0], [2.0, 3.0]], dtype=jnp.float32)
    spec = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16)
    self.assertTrue(is_array_object(a) and is_array_object(spec))
    self.assertEqual(format_tag(spec), 'bfloat16[4,8]')
    self.assertIsNone(when_selector_matches_const(None, jnp.array(True)))

    jit_calls = 0
    kernel = jax.jit(lambda x: x * 2.0 + 1.0)

    @psyre_comb
    def counted_kernel(x):
      nonlocal jit_calls
      jit_calls += 1
      return kernel(x)

    lifted_topk = psyre_comb(nout=2, static_argnums=1)(lax.top_k)

    def prog():
      c = Stream([True, False, True])
      s = Stream([a, b, a])
      vals, idxs = lifted_topk(s, 1)
      return (
          a + s,
          s @ w,
          (s > 5.0) & False,
          counted_kernel(when(c, s)),
          vals,
          idxs,
      )

    g = build_graph(prog, timing=Timing.SYNC, optimize=True)
    self.assertFalse(g.is_bool_stream(g.output[2]))
    self.assertFalse(g.output[2].static)
    t_ap, t_mm, t_mask, k_t, vals_t, idxs_t = Scheduler.run_graph(g, horizon=3)
    self.assertEqual(jit_calls, 2)
    self.assertIs(k_t[1], Absent)
    np.testing.assert_allclose(t_ap[0], [2.0, 4.0])
    np.testing.assert_allclose(t_mm[0], [5.0, 6.0])
    np.testing.assert_array_equal(t_mask[0], [False, False])
    np.testing.assert_allclose(k_t[0], [3.0, 5.0])
    np.testing.assert_allclose(vals_t[0], [2.0])
    np.testing.assert_array_equal(idxs_t[0], [1])
    # Immutable JAX arrays reject `Stream.__setitem__` with `TypeError`.
    def bad_jax_setitem():
      arr = Stream.constant(jnp.zeros(2))
      arr[0] = 1.0
      return arr

    with self.assertRaises(ExceptionGroup) as eg:
      Scheduler.run(bad_jax_setitem, horizon=1)
    self.assertIsInstance(eg.exception.exceptions[0], TypeError)

    bf = Scheduler.run(
        lambda: Stream([jnp.array([1.0, 2.0], jnp.bfloat16)]).sum(
            Stream([jnp.array([3.0, 4.0], jnp.bfloat16)])
        ),
        horizon=1,
    )
    self.assertEqual(bf[0].dtype, jnp.bfloat16)

    with psyre_equations() as eq:

      class eq_jax:  # pylint: disable=invalid-name
        out = a + x
        x = Stream([jnp.array([3.0, 4.0])])
        __output__ = out

      self.assertIsNotNone(eq_jax)

    np.testing.assert_allclose(
        Scheduler.run_graph(eq.graph, horizon=1)[0], [4.0, 6.0]
    )

  def _assert_run_raises(
      self, prog: Any, exc_type: type[Exception], *substrings: str, horizon=1
  ) -> None:
    with self.assertRaises(ExceptionGroup) as eg:
      Scheduler.run(prog, horizon=horizon)
    self.assertTrue(
        any(
            isinstance(e, exc_type) and all(s in str(e) for s in substrings)
            for e in eg.exception.exceptions
        )
    )

  def test_sentinel_copy_slice_keys_pytree_match_and_sequ_errors(self):
    for sentinel in (Absent, Bottom):
      self.assertIs(copy.copy(sentinel), sentinel)
      self.assertIs(copy.deepcopy(sentinel), sentinel)
      self.assertIs(
          pickle.loads(pickle.dumps(sentinel)), sentinel  # pylint: disable=g-unsafe-pickle-load
      )

    self.assertIsInstance(
        hash(MergeSelector(is_boolean=False, arms={(False, 'a'): 0})), int
    )
    self.assertNotEqual(
        exact_value_key(slice(True, 2)), exact_value_key(slice(1, 2))
    )
    self.assertNotEqual(
        exact_value_key(slice(0.0, 1)), exact_value_key(slice(-0.0, 1))
    )
    self.assertIsNone(exact_value_key(slice(float('nan'), 1)))

    def check_slice_no_node_leak():
      s1, s2 = Stream([1, 2]), Stream([1, 2])
      self.assertFalse(safe_scalar_eq(slice(s1, 1), slice(s2, 1)))
      return s1

    self.assertEmpty(
        build_graph(check_slice_no_node_leak, optimize=False).nodes
    )

    class _LanePair(NamedTuple):
      a: int
      b: int

    for bad_lanes in ([(1, 2), _LanePair(1, 2)], [1, (1, 2)]):
      with self.assertRaisesRegex(ValueError, 'mismatched'):
        stack_output_trees(bad_lanes, lambda xs, _: xs)

    @dataclasses.dataclass(frozen=True)
    class _MatchBox:
      x: Any

    register_pytree_node(
        _MatchBox, lambda b: ((b.x,), None), lambda _, xs: _MatchBox(*xs)
    )
    try:

      def box_match():
        with match(Stream([True, False, True])) as m:
          with case(True):
            m.out = _MatchBox(Stream([1, 2]))
          with case(False):
            m.out = _MatchBox(Stream([10]))
        return m.out

      self.assertEqual(
          Scheduler.run(box_match, horizon=3), _MatchBox([1, 10, 2])
      )
    finally:
      unregister_pytree_node(_MatchBox)

    @psyre_sequ
    def bad_sequ(x):
      return x + 1

    @psyre_sequ
    def short_sequ(x):
      yield x

    @psyre_comb
    def bad_bottom(x):
      del x
      return Bottom

    self._assert_run_raises(
        lambda: bad_sequ(Stream([1, 2])),
        TypeError,
        'must return a generator',
        horizon=2,
    )
    self._assert_run_raises(
        lambda: short_sequ(Stream([1, 2])),
        RuntimeError,
        'stopped unexpectedly',
        horizon=2,
    )
    self._assert_run_raises(
        lambda: bad_bottom(Stream([1])),
        TypeError,
        '@psyre_comb bad_bottom',
        'Bottom cannot be pushed',
    )

  def test_static_literals_default_and_primitive_fixes(self):
    self.assertEqual(
        Scheduler.run(
            lambda: (
                Stream.constant([1, 2, 3]) == [1, 2, 3],
                Stream.constant([1, 2]) + [3],
            ),
            horizon=2,
        ),
        ([True, True], [[1, 2, 3], [1, 2, 3]]),
    )
    t2 = Scheduler.run(
        lambda: psyre.top2_softmax([1.0, 2.0, 3.0]), horizon=1
    )[0]
    self.assertEqual(t2[0], 0.0)
    self.assertAlmostEqual(sum(t2), 1.0)

    tok = object()
    self.assertEqual(
        Scheduler.run(
            lambda: (
                scan(Stream([tok, tok, object()]), op=psyre.is_),
                scan(Stream([tok, tok, tok]), op=psyre.is_not),
            ),
            horizon=3,
        ),
        ([tok, True, False], [tok, False, True]),
    )

    def unpack_checks():
      self.assertEqual(psyre.unpack_stream(Stream([1, 2]), ()), ())
      return psyre.unpack_stream(Stream([(10, 20), (30, 40)]), 2, name='pair')

    g_u = build_graph(unpack_checks, optimize=False)
    self.assertLessEqual({'pair[0]', 'pair[1]'}, {n.name for n in g_u.nodes})
    self.assertEqual(Scheduler.run_graph(g_u, horizon=2), ([10, 30], [20, 40]))
    with self.assertRaises(ValueError):
      build_graph(lambda: psyre.unpack_stream(Stream([1, 2]), True))
    for spec in (2, ()):
      with self.assertRaisesRegex(TypeError, 'Stream instance'):
        build_graph(lambda sp=spec: psyre.unpack_stream(lambda: 42, sp))
    for bad_mod in (True, False):
      with self.assertRaisesRegex(ValueError, 'mod_val'):
        build_graph(lambda m=bad_mod: psyre.counter(0, mod_val=m))

  def test_top2_softmax_and_grad_top2_softmax(self):
    # Tie breaking prefers earlier indices; remaining entries are zeroed.
    gates = Scheduler.run(
        lambda: psyre.top2_softmax([2.0, 2.0, 2.0]), horizon=1
    )[0]
    self.assertAlmostEqual(gates[0], 0.5)
    self.assertAlmostEqual(gates[1], 0.5)
    self.assertEqual(gates[2], 0.0)

    # Finite-difference check on `grad_top2_softmax`.
    scores, dg, eps = [1.5, -0.5, 2.5, 0.0], [0.3, -1.2, 0.7, 0.4], 1e-6
    g_out, ds_out = Scheduler.run(
        lambda: (
            g := psyre.top2_softmax(scores),
            psyre.grad_top2_softmax(g, dg),
        ),
        horizon=1,
    )
    for i in range(len(scores)):
      s_hi = scores[:i] + [scores[i] + eps] + scores[i + 1 :]
      s_lo = scores[:i] + [scores[i] - eps] + scores[i + 1 :]
      g_hi = Scheduler.run(lambda s=s_hi: psyre.top2_softmax(s), horizon=1)[0]
      g_lo = Scheduler.run(lambda s=s_lo: psyre.top2_softmax(s), horizon=1)[0]
      fd = sum(d * (a - b) for d, a, b in zip(dg, g_hi, g_lo)) / (2 * eps)
      self.assertAlmostEqual(ds_out[0][i], fd, places=5)
    self.assertEqual((g_out[0][1], g_out[0][3]), (0.0, 0.0))

    self._assert_run_raises(lambda: psyre.top2_softmax([1.0]), ValueError)
    self._assert_run_raises(
        lambda: psyre.grad_top2_softmax((0.5, 0.5), (1.0,)), ValueError
    )

  def test_sumprod_and_axpy(self):
    def prog():
      a = Stream([(1.0, 2.0, 3.0), (0.5, -1.0, 2.0)])
      b = (Stream([4.0, 2.0]), Stream([5.0, 3.0]), Stream([6.0, -1.0]))
      p = Stream([_Pair(10.0, (1.0, 2.0)), _Pair(5.0, (3.0, 4.0))])
      g = Stream([_Pair(2.0, (0.5, 1.0)), _Pair(-1.0, (2.0, 0.0))])
      return (
          psyre.sumprod(a, b),
          psyre.axpy(2.0, a),
          psyre.axpy(2.0, g),
          psyre.axpy(-0.5, g, p),
          psyre.axpy(3.0, Stream([2.0, 4.0]), Stream([1.0, -1.0])),
      )

    sp, scaled, scaled_nt, updated, scalar_res = Scheduler.run(prog, horizon=2)
    self.assertEqual(sp, [32.0, -4.0])
    self.assertEqual(scaled, [(2.0, 4.0, 6.0), (1.0, -2.0, 4.0)])
    self.assertEqual(
        scaled_nt, [_Pair(4.0, (1.0, 2.0)), _Pair(-2.0, (4.0, 0.0))]
    )
    self.assertEqual(
        updated, [_Pair(9.0, (0.75, 1.5)), _Pair(5.5, (2.0, 4.0))]
    )
    self.assertEqual(scalar_res, [7.0, 11.0])
    self._assert_run_raises(
        lambda: psyre.sumprod((1.0, 2.0), (1.0,)), ValueError
    )
    self._assert_run_raises(
        lambda: psyre.axpy(1.0, (1.0, 2.0), (1.0,)), ValueError
    )
    self._assert_run_raises(
        lambda: psyre.axpy(1.0, _Pair(1.0, 2.0), (1.0, 2.0)), TypeError
    )
    self._assert_run_raises(lambda: psyre.axpy(1.0, 1.0, (1.0,)), TypeError)
    # Nested `None` inside `y` must fail rather than acting as zero.
    self._assert_run_raises(
        lambda: psyre.axpy(2.0, (1.0, (2.0, 3.0)), (10.0, None)), TypeError
    )
    self._assert_run_raises(
        lambda: psyre.axpy(2.0, (1.0, 2.0), (10.0, None)), TypeError
    )
    # `math.sumprod` can return arrays/custom objects, so comparisons must not
    # be classified as scalar `bool` streams or folded by `optimize_graph`.
    cmp_g = build_graph(
        lambda: psyre.sumprod(Stream([(1.0,)]), Stream([(2.0,)])) > 0.0
    )
    self.assertFalse(cmp_g.is_bool_stream(cmp_g.output))
    if np is not None:
      arr_a = np.array([1.0, -2.0])
      arr_b = np.array([3.0, 4.0])
      folded = Scheduler.run(
          lambda: (psyre.sumprod((Stream([arr_a]),), (Stream([arr_b]),)) > 0)
          & False,
          horizon=1,
      )
      self.assertIsInstance(folded[0], np.ndarray)
      np.testing.assert_array_equal(folded[0], np.array([False, False]))

  def test_payload_stream_helpers_and_bit_exact_nan(self):
    nan_a = struct.unpack('<d', struct.pack('<Q', 0x7FF8000000000001))[0]
    nan_a2 = struct.unpack('<d', struct.pack('<Q', 0x7FF8000000000001))[0]
    nan_b = struct.unpack('<d', struct.pack('<Q', 0x7FF8000000000002))[0]
    neg_nan = struct.unpack('<d', struct.pack('<Q', 0xFFF8000000000001))[0]
    self.assertTrue(same_const_value(nan_a, nan_a2))
    self.assertFalse(same_const_value(nan_a, nan_b))
    self.assertFalse(same_const_value(nan_a, neg_nan))
    self.assertTrue(same_const_value(complex(nan_a, 1.0), complex(nan_a2, 1.0)))
    self.assertFalse(same_const_value(complex(nan_a, 1.0), complex(nan_b, 1.0)))

    self.assertTrue(is_namedtuple_type(_Pair))
    self.assertFalse(is_namedtuple_type(tuple))
    self.assertFalse(is_namedtuple_type(_Box))
    self.assertIsNone(get_pytree_node(_Box))

    def prog():
      s1 = Stream(1)
      s2 = Stream(2)
      with match(Stream(True)) as m:
        with case(True):
          m.out = s1
        with case(False):
          m.out = s2
      self.assertTrue(is_block_handle_obj(m))
      self.assertFalse(is_block_handle_obj({'out': s1}))
      self.assertEqual(list(iter_streams(m)), [])
      self.assertFalse(contains_stream(m))
      cyc: list[Any] = [s1, _Pair(s2, 3), {'k': s1}]
      cyc.append(cyc)
      self.assertEqual(list(iter_streams(cyc)), [s1, s2, s1])
      self.assertTrue(contains_stream(cyc))
      self.assertFalse(contains_stream([1, 'abc', {'k': (2, 3)}]))
      return m.out

    build_graph(prog, timing=Timing.SYNC)

  def test_payload_stage2_edge_cases_and_pytree_fixes(self):
    # Nested `Absent`/`Bottom` inside containers rejected at Stage 1 and 2.
    for bad in ((1, Bottom), [Absent], {'k': Bottom}):
      with self.assertRaisesRegex(TypeError, 'cannot contain'):
        Stream.constant(bad)

    @psyre_comb
    def emit_nested_bottom(x):
      return (x, Bottom)

    with self.assertRaises(ExceptionGroup) as ctx:
      Scheduler.run(lambda: emit_nested_bottom(Stream([1])), horizon=1)
    self.assertIsInstance(ctx.exception.exceptions[0], TypeError)
    self.assertIn('Bottom', str(ctx.exception.exceptions[0]))

    # `Stream.__setitem__` rejects static callable literals at Stage 1.
    def bad_setitem_stage1():
      s = Stream.constant([0])
      s[0] = len
      return s

    with self.assertRaisesRegex(TypeError, 'first-order'):
      build_graph(bad_setitem_stage1)

    # Mutable containers must not fold in `when_selector_matches_const`.
    self.assertIsNone(when_selector_matches_const(None, [1]))
    self.assertIsNone(when_selector_matches_const(None, {}))

    # `set`/`frozenset` containing deferred thunks rejected instead of leaking.
    @psyre_comb
    def identity(x):
      return x

    with self.assertRaisesRegex(TypeError, 'Dynamic Stream or thunk'):
      build_graph(lambda: identity({lambda: Stream(1)}))

    # `BlockHandle` rejected as Stream payload; `_LazyBlockHandle` marked.
    def check_handles():
      with automaton() as a:
        with state('S'):
          pass
      with self.assertRaisesRegex(TypeError, 'BlockHandle'):
        Stream.constant(a)
      with psyre_equations():
        with match(Stream(True)) as lm:
          self.assertTrue(is_block_handle_obj(lm))
          with case(True):
            lm.y = Stream(1)
          with case(False):
            lm.y = Stream(2)
      return lm.y

    build_graph(check_handles)

    # Registered PyTrees work in `iter_streams`, `contains_stream`,
    # `slice_trace_at`, and preserve `OrderedDict` in `stack_output_trees`.
    @dataclasses.dataclass(frozen=True)
    class _RegWrap:
      val: Any

    register_pytree_node(
        _RegWrap, lambda w: ((w.val,), None), lambda _, xs: _RegWrap(*xs)
    )
    try:
      s = Stream(1)
      wrapped = _RegWrap((s,))
      self.assertEqual(list(iter_streams(wrapped)), [s])
      self.assertTrue(contains_stream(wrapped))
      self.assertEqual(
          psyre.slice_trace_at(_RegWrap([10, 20]), 1), _RegWrap(20)
      )
    finally:
      unregister_pytree_node(_RegWrap)

    od_stacked = stack_output_trees(
        [
            collections.OrderedDict([('a', 1), ('b', 2)]),
            collections.OrderedDict([('b', 4), ('a', 3)]),
        ],
        lambda xs, _: tuple(xs),
    )
    self.assertIsInstance(od_stacked, collections.OrderedDict)
    self.assertEqual(list(od_stacked.items()), [('a', (1, 3)), ('b', (2, 4))])

    # 0-D object `np.ndarray` holding a `Stream` skips `Stream.__eq__`.
    if np is not None:
      def check_obj_arr():
        s0 = Stream([1, 2])
        arr = np.empty((), dtype=object)
        arr[()] = s0
        self.assertFalse(safe_scalar_eq(arr, 1))
        return s0

      self.assertEmpty(build_graph(check_obj_arr, optimize=False).nodes)

    # `ml_dtypes.bfloat16` scalar (subclass of `np.generic`) recognized.
    if np is not None and jnp is not None:
      bf16 = np.dtype(jnp.bfloat16).type(1.0)
      self.assertTrue(is_numpy_scalar(bf16))
      self.assertFalse(is_array_object(bf16))

    # Metaclass `@property def shape(cls)` that raises on class lookup never
    # crashes `is_array_object` (falls back to instance attrs / hooks).
    class _RaisingShapeMeta(type):

      @property
      def shape(cls):
        raise TypeError('no class-level shape')

    class _MetaArray(metaclass=_RaisingShapeMeta):

      def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype

    class _MetaNonArray(metaclass=_RaisingShapeMeta):
      pass

    self.assertTrue(is_array_object(_MetaArray((2,), 'int32')))
    self.assertFalse(is_array_object(_MetaNonArray()))


if __name__ == '__main__':
  absltest.main()
