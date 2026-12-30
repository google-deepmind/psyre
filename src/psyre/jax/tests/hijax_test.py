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
"""Tests for generic HiJAX interoperability in `psyre.jax`."""

from __future__ import annotations

import dataclasses
import types
from typing import Any

from absl.testing import absltest

# pylint: disable=g-import-not-at-top,g-importing-member,g-multiple-import
try:
  import jax
  from jax.experimental import hijax as jhijax
  import jax.numpy as jnp
  import numpy as np
except ImportError:  # pragma: no cover
  jax = None
  jhijax = None
  jnp = None
  np = None

if jax is not None:
  from psyre import jax as pjax
else:  # pragma: no cover
  pjax = None

from psyre.builder import build_graph
from psyre.clock import check_clocks
from psyre.common import (
    Timing,
    fby,
    reset,
)
from psyre.match import case, match
from psyre.payload import (
    exact_value_key,
    is_array_object,
    register_array_like_predicate,
    safe_scalar_eq,
)
from psyre.scheduler import Scheduler
from psyre.stream import Stream
from psyre.trace import present_values

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import


if pjax is not None:

  @dataclasses.dataclass(frozen=True)
  class _TestQSpec(jhijax.MappingSpec):
    axis: int

  @dataclasses.dataclass(frozen=True)
  class _TestQArray:
    """Block-scaled int8 + float32 scale container (intentionally no `.dtype`)."""

    qvalue: jax.Array
    scale: jax.Array

    @property
    def shape(self) -> tuple[int, ...]:
      return self.qvalue.shape

    def __add__(self, other: Any) -> Any:
      return _add_q(self, other)

  @dataclasses.dataclass(frozen=True)
  class _TestQArrayTy(jhijax.HiType):
    shape: tuple[int, ...]

    def lo_ty(self) -> list[Any]:
      return [
          jhijax.ShapedArray(self.shape, jnp.int8),
          jhijax.ShapedArray(self.shape[:-1], jnp.float32),
      ]

    def lower_val(self, hi_val: _TestQArray) -> list[Any]:
      return [hi_val.qvalue, hi_val.scale]

    def raise_val(self, qvalue: Any, scale: Any) -> _TestQArray:
      return _TestQArray(qvalue, scale)

    def to_tangent_aval(self) -> Any:
      return jhijax.ShapedArray(self.shape, jnp.float32)

    def dec_rank(self, size: int, spec: Any) -> _TestQArrayTy:
      ax = spec.axis if isinstance(spec, _TestQSpec) else int(spec)
      if ax < 0:
        ax += len(self.shape)
      if ax >= len(self.shape) - 1:
        raise ValueError('Cannot unmap the quantized inner block axis.')
      if self.shape[ax] != size:
        raise ValueError(f'Axis {ax} size {self.shape[ax]} != {size}.')
      return _TestQArrayTy(self.shape[:ax] + self.shape[ax + 1 :])

    def inc_rank(self, size: int, spec: Any) -> _TestQArrayTy:
      ax = spec.axis if isinstance(spec, _TestQSpec) else int(spec)
      if ax < 0:
        ax += len(self.shape) + 1
      if ax > len(self.shape) - 1:
        raise ValueError('Cannot insert batch axis after inner block axis.')
      return _TestQArrayTy(self.shape[:ax] + (size,) + self.shape[ax:])

    def leading_axis_spec(self) -> _TestQSpec:
      return _TestQSpec(0)

    def _add(self, lhs: Any, rhs: Any) -> Any:
      return _add_q(lhs, rhs)

    qvalue = jhijax.aval_property(lambda self: _GetQField(self, 'qvalue')(self))
    scale = jhijax.aval_property(lambda self: _GetQField(self, 'scale')(self))

  jhijax.register_hitype(_TestQArray, lambda q: _TestQArrayTy(q.qvalue.shape))

  class _GetQField(jhijax.HiPrim):

    def __init__(self, x: Any, attr: str):
      ty = jax.typeof(x)
      self.in_avals = (ty,)
      self.out_aval = (
          jhijax.ShapedArray(ty.shape, jnp.int8)
          if attr == 'qvalue'
          else jhijax.ShapedArray(ty.shape[:-1], jnp.float32)
      )
      self.params = {'attr': attr}
      super().__init__()

    def expand(self, q: _TestQArray) -> jax.Array:
      return q.qvalue if self.params['attr'] == 'qvalue' else q.scale

  class _QuantizePrim(jhijax.HiPrim):

    def __init__(self, x: Any):
      x_ty = jax.typeof(x)
      self.in_avals = (x_ty,)
      self.out_aval = _TestQArrayTy(x_ty.shape)
      self.params = {}
      super().__init__()

    def expand(self, x: jax.Array) -> _TestQArray:
      max_abs = jnp.max(jnp.abs(x), axis=-1)
      scale = jnp.where(max_abs > 0, max_abs / 127.0, 1.0).astype(jnp.float32)
      qv = jnp.round(x / scale[..., None]).astype(jnp.int8)
      return _TestQArray(qv, scale)

    def vjp_fwd(self, nzs_in, x):
      del nzs_in
      return self(x), ()

    def vjp_bwd_retval(self, res, g):
      del res
      return (g,)  # Straight-through estimator (STE).

    def batch(self, axis_data, args, dims):
      del axis_data
      (x,), (d,) = args, dims
      return _quantize(x), _TestQSpec(d)

  class _DequantizePrim(jhijax.HiPrim):

    def __init__(self, q: Any):
      q_ty = jax.typeof(q)
      self.in_avals = (q_ty,)
      self.out_aval = jhijax.ShapedArray(q_ty.shape, jnp.float32)
      self.params = {}
      super().__init__()

    def expand(self, q: _TestQArray) -> jax.Array:
      return q.qvalue.astype(jnp.float32) * q.scale[..., None]

    def vjp_fwd(self, nzs_in, q):
      del nzs_in
      return self(q), ()

    def vjp_bwd_retval(self, res, g):
      del res
      return (g,)

    def batch(self, axis_data, args, dims):
      del axis_data
      (q,), (d,) = args, dims
      ax = d.axis if isinstance(d, _TestQSpec) else int(d)
      return _dequantize(q), ax

  class _AddQPrim(jhijax.HiPrim):

    def __init__(self, a: Any, b: Any):
      a_ty = jax.typeof(a)
      self.in_avals = (a_ty, jax.typeof(b))
      self.out_aval = a_ty
      self.params = {}
      super().__init__()

    def expand(self, a: _TestQArray, b: _TestQArray) -> _TestQArray:
      return _quantize(_dequantize(a) + _dequantize(b))

    def vjp_fwd(self, nzs_in, a, b):
      del nzs_in
      return self(a, b), ()

    def vjp_bwd_retval(self, res, g):
      del res
      return (g, g)

    def batch(self, axis_data, args, dims):
      del axis_data
      (a, b), (da, db) = args, dims
      ax = da.axis if isinstance(da, _TestQSpec) else db.axis
      return _add_q(a, b), _TestQSpec(ax)

  class _ScaleQPrim(jhijax.HiPrim):

    def __init__(self, q: Any, factor: float):
      q_ty = jax.typeof(q)
      self.in_avals = (q_ty,)
      self.out_aval = q_ty
      self.params = {'factor': float(factor)}
      super().__init__()

    def expand(self, q: _TestQArray) -> _TestQArray:
      return _TestQArray(q.qvalue, q.scale * self.params['factor'])

  def _quantize(x: Any) -> Any:
    return _QuantizePrim(x)(x)

  def _dequantize(q: Any) -> Any:
    return _DequantizePrim(q)(q)

  def _add_q(a: Any, b: Any) -> Any:
    return _AddQPrim(a, b)(a, b)


@absltest.skipIf(pjax is None, 'jax is not installed')
class PsyreJaxHijaxTest(absltest.TestCase):
  """Tests generic HiJAX interop across payload, ops, transforms, and jit."""

  def test_predicates_payload_registration_and_host_conversion(self):
    q = _quantize(jnp.array([1.0, -2.0, 0.5, 4.0], dtype=jnp.float32))
    q_ty = jax.typeof(q)

    self.assertTrue(pjax.is_hitype(q_ty))
    self.assertFalse(pjax.is_hitype(q))
    self.assertTrue(pjax.is_hival(q))
    self.assertFalse(pjax.is_hival(jnp.array([1.0])))
    self.assertFalse(pjax.is_hival(42))
    self.assertFalse(pjax.is_hival(q_ty))

    prim = _ScaleQPrim(q, 2.0)
    self.assertTrue(pjax.is_hiprim(prim))
    self.assertFalse(pjax.is_hiprim(q))

    # Registered in `psyre.payload` even though `_TestQArray` has no `.dtype`.
    self.assertTrue(is_array_object(q))
    self.assertIsNone(exact_value_key(q))
    self.assertFalse(safe_scalar_eq(q, q))
    # Verify static streams and diagnostics handle HiTypes without `.dtype`.
    repeated = Stream([q, q])
    self.assertTrue(repeated.is_one_periodic)
    self.assertIn('_TestQArray', str(repeated))

    # `to_jax` passes `HiType` values through; `dtype=` raises `TypeError`.
    self.assertIs(pjax.to_jax(q), q)
    with self.assertRaises(TypeError):
      pjax.to_jax(q, dtype=jnp.float32)

    # `to_host` / `to_numpy` materialize component buffers to NumPy arrays.
    host_qv, host_sc = pjax.to_host(q)
    self.assertIsInstance(host_qv, np.ndarray)
    self.assertIsInstance(host_sc, np.ndarray)
    np.testing.assert_array_equal(host_qv, np.asarray(q.qvalue))
    np.testing.assert_allclose(host_sc, np.asarray(q.scale))
    np_qv, np_sc = pjax.to_numpy(q)
    np.testing.assert_array_equal(np_qv, host_qv)
    np.testing.assert_allclose(np_sc, host_sc)
    with self.assertRaises(TypeError):
      pjax.to_numpy(q, dtype=np.float32)

    # `block_until_ready` traverses component buffers safely.
    self.assertIs(pjax.block_until_ready({'w': q})['w'], q)

  def test_lift_hiprim_make_jax_namespace_and_jit_island_fusion(self):
    # Build a synthetic external HiJAX module and lift it via
    # `make_jax_namespace`.
    mod = types.ModuleType('fake_hijax_lib')
    mod.QArray = _TestQArray
    mod.quantize = _quantize
    mod.dequantize = _dequantize
    mod.add_q = _add_q
    lifted_mod = pjax.make_jax_namespace(mod, 'fake_hijax_lib')
    self.assertIn('fake_hijax_lib', repr(lifted_mod))
    self.assertIn('fake_hijax_lib', repr(pjax.make_jax_namespace(mod)))
    self.assertIn(
        'jax', repr(pjax.make_jax_namespace(types.SimpleNamespace()))
    )

    # Class attributes stay untouched for annotations/isinstance.
    self.assertIs(lifted_mod.QArray, _TestQArray)

    # Direct `lift(HiPrim_instance)` infers purity and attaches primitive meta.
    sample_q = _quantize(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32))
    scale_prim = _ScaleQPrim(sample_q, 2.0)
    lifted_scale = pjax.lift(scale_prim)
    self.assertIs(pjax.get_primitive(lifted_scale), scale_prim)

    q_const = _quantize(jnp.array([0.5, 0.5, 0.5, 0.5], dtype=jnp.float32))

    def prog():
      x = Stream([
          jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
          jnp.array([2.0, -1.0, 0.0, 1.0], dtype=jnp.float32),
      ])
      c = Stream.on_base([True, False, True])
      q_bias = Stream(q_const)
      with match(c) as m:
        with case(True):
          qx = lifted_mod.quantize(x)
          qs = lifted_scale(qx)
          qsum = lifted_mod.add_q(qs, q_bias)
          qv, sc = pjax.unpack_struct(qsum, ('qvalue', 'scale'), name='qsum')
          m.out = lifted_mod.dequantize(qsum)
          m.sc = pjax.field(qsum, 'scale') + sc * 0.0
          m.qv = qv
        with case(False):
          m.out = jnp.zeros((4,), dtype=jnp.float32)
          m.sc = jnp.array(0.0, dtype=jnp.float32)
          m.qv = jnp.zeros((4,), dtype=jnp.int8)
      return {'out': m.out, 'sc': m.sc, 'qv': m.qv}

    g = build_graph(prog, timing=Timing.SYNC, optimize=True)
    _, islands = pjax.fuse_jit_islands(g)
    # Entire `case(True)` HiJAX chain (quantize -> scale_prim -> add_q ->
    # field/unpack_struct -> dequantize) contracts into one fused XLA island!
    self.assertLen(islands, 1)
    self.assertGreaterEqual(islands[0].num_nodes, 6)

    for t in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(timing=t):
        g_s = build_graph(prog, timing=t, optimize=True)
        fused_s = pjax.jit_graph(g_s)
        eager_tr = Scheduler.run_graph(g_s, horizon=3, clocks=check_clocks(g_s))
        fused_tr = Scheduler.run_graph(
            fused_s, horizon=3, clocks=check_clocks(fused_s)
        )
        for key in ('out', 'sc', 'qv'):
          for ev, fv in zip(
              present_values(eager_tr[key]),
              present_values(fused_tr[key]),
              strict=True,
          ):
            np.testing.assert_allclose(
                np.asarray(fv), np.asarray(ev), atol=1e-5
            )

  def test_stack_unstack_batch_streams_and_custom_adapter(self):
    lifted_q = pjax.lift(_quantize, pure=True)
    lifted_dq = pjax.lift(_dequantize, pure=True)

    def prog():
      a = lifted_q(
          Stream([
              jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
              jnp.array([4.0, 3.0, 2.0, 1.0], dtype=jnp.float32),
          ])
      )
      b = lifted_q(
          Stream([
              jnp.array([-1.0, 0.0, 1.0, 2.0], dtype=jnp.float32),
              jnp.array([0.0, 2.0, 0.0, -2.0], dtype=jnp.float32),
          ])
      )
      stacked = pjax.stack_streams(a, b, axis=0, name='q_pair')
      # Exercise `batch_streams` with stateful `fby` per lane on `HiType`s.
      out_q = pjax.batch_streams(
          lambda lane: fby(
              _quantize(jnp.zeros((4,), dtype=jnp.float32)),
              lambda: lane,
          ),
          stacked,
          size=2,
          in_axes=0,
          out_axis=0,
          name='lane_delay',
      )
      # Also exercise negative axis normalization on `unstack_stream`:
      # logical shape is `(2, 4)` -> axis `-2` is axis `0`!
      u0, u1 = pjax.unstack_stream(out_q, size=2, axis=-2, name='u')
      return lifted_dq(u0), lifted_dq(u1)

    g = build_graph(prog, timing=Timing.SYNC, optimize=True)
    fused = pjax.jit_graph(g)
    e0, e1 = Scheduler.run_graph(g, horizon=2, clocks=check_clocks(g))
    f0, f1 = Scheduler.run_graph(fused, horizon=2, clocks=check_clocks(fused))
    for i in range(2):
      np.testing.assert_allclose(f0[i], e0[i], atol=1e-5)
      np.testing.assert_allclose(f1[i], e1[i], atol=1e-5)
    np.testing.assert_allclose(f0[0], [0.0, 0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(f0[1], [1.0, 2.0, 3.0, 4.0], atol=0.05)
    np.testing.assert_allclose(f1[1], [-1.0, 0.0, 1.0, 2.0], atol=0.05)

    # Custom adapter hooks override generic stack/unstack/to_host cleanly.
    hook_calls = [0]

    def _custom_to_host(q_val: _TestQArray) -> np.ndarray:
      hook_calls[0] += 1
      return np.asarray(_dequantize(q_val))

    def _custom_unstack(
        q_val: _TestQArray, size: int, axis: int
    ) -> tuple[_TestQArray, ...]:
      del size, axis
      return tuple(
          _TestQArray(q_val.qvalue[i], q_val.scale[i])
          for i in range(q_val.qvalue.shape[0])
      )

    pjax.register_hitype_adapter(
        _TestQArrayTy, to_host=_custom_to_host, unstack=_custom_unstack
    )
    try:
      q0 = _quantize(jnp.array([1.0, -1.0, 2.0, -2.0], dtype=jnp.float32))
      q1 = _quantize(jnp.array([3.0, 0.0, -3.0, 1.0], dtype=jnp.float32))
      arr = pjax.to_host(q0)
      self.assertEqual(hook_calls[0], 1)
      self.assertIsInstance(arr, np.ndarray)
      np.testing.assert_allclose(arr, [1.0, -1.0, 2.0, -2.0], atol=0.05)
      q_pair = pjax.hijax.stack_hivals([q0, q1], axis=0)
      lane1 = pjax.hijax.slice_hival_axis(q_pair, size=2, axis=0, idx=1)
      np.testing.assert_allclose(
          _dequantize(lane1), _dequantize(q1), atol=1e-5
      )
      with self.assertRaisesRegex(ValueError, 'expected 3'):
        pjax.hijax.slice_hival_axis(q_pair, size=3, axis=0, idx=0)
    finally:
      pjax.unregister_hitype_adapter(_TestQArrayTy)
    self.assertIsNone(pjax.get_hitype_adapter(_TestQArrayTy))

  def test_vmap_mapping_spec_and_ste_value_and_grad_with_reset(self):
    vm_deq = pjax.vmap(
        _dequantize, in_axes=_TestQSpec(0), out_axes=0, axis_size=2
    )

    def ste_loss(w_float: jax.Array, x: jax.Array) -> jax.Array:
      # Quantized forward pass (`HiType`), dense float32 STE backward pass!
      qw = _quantize(w_float)
      return jnp.sum((_dequantize(qw) - x) ** 2)

    loss_and_grad = pjax.value_and_grad(ste_loss)

    def prog():
      rst = Stream.on_base([False, False, True, False])
      target = Stream([
          jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
          jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
          jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
          jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
      ])
      with reset(rst):
        w = fby(
            jnp.zeros((4,), dtype=jnp.float32),
            lambda: w - 0.25 * grad_w,
        )
        loss, grad_w = loss_and_grad(w, target)
      # Also exercise `vmap` with `MappingSpec` on a 2-row `QArray` stream.
      q_batch = pjax.lift(_quantize, pure=True)(
          Stream([
              jnp.array(
                  [[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]],
                  dtype=jnp.float32,
              )
          ])
      )
      return loss, vm_deq(q_batch)

    g = build_graph(prog, timing=Timing.SYNC, optimize=True)
    fused = pjax.jit_graph(g)
    losses_e, batch_e = Scheduler.run_graph(
        g, horizon=4, clocks=check_clocks(g)
    )
    losses_f, batch_f = Scheduler.run_graph(
        fused, horizon=4, clocks=check_clocks(fused)
    )
    # Loss drops from t=0 to t=1, then resets back to t=0 value at t=2!
    self.assertLess(float(losses_f[1]), float(losses_f[0]))
    np.testing.assert_allclose(losses_f[2], losses_f[0], atol=1e-5)
    for i in range(4):
      np.testing.assert_allclose(losses_f[i], losses_e[i], atol=1e-5)
      np.testing.assert_allclose(batch_f[i], batch_e[i], atol=1e-5)

  def test_rewrite_types_converts_leaves_non_destructively(self):
    def prog():
      x = Stream([jnp.array([1.0, 2.0, -3.0, 4.0], dtype=jnp.float32)])
      return pjax.jnp.sum(x)

    g = build_graph(prog, timing=Timing.SYNC, optimize=True)
    calls = []

    def _quantize_float_leaf(v: Any) -> Any:
      if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.floating):
        calls.append(v.shape)
        return _dequantize(_quantize(v))
      return v

    # Round-trip float arrays through `_TestQArray` quantization via
    # `rewrite_types`.
    q_graph = pjax.rewrite_types(g, _quantize_float_leaf)
    orig_out = Scheduler.run_graph(g, horizon=1, clocks=check_clocks(g))
    rewr_out = Scheduler.run_graph(
        q_graph, horizon=1, clocks=check_clocks(q_graph)
    )
    expected_q_sum = float(
        jnp.sum(
            _dequantize(
                _quantize(jnp.array([1.0, 2.0, -3.0, 4.0], dtype=jnp.float32))
            )
        )
    )
    self.assertEqual(calls, [(4,)])
    np.testing.assert_allclose(orig_out[0], 4.0, atol=1e-6)
    self.assertNotAlmostEqual(float(rewr_out[0]), float(orig_out[0]), places=3)
    np.testing.assert_allclose(rewr_out[0], expected_q_sum, atol=1e-5)

  def test_effectful_hiprim_stays_impure_in_make_jax_namespace(self):
    q = _quantize(jnp.array([1.0, 2.0, -3.0, 4.0], dtype=jnp.float32))

    class _EffectfulScalePrim(_ScaleQPrim):
      effects = frozenset({'synthetic_io'})

    eff_prim = _EffectfulScalePrim(q, 2.0)
    mod = types.ModuleType('eff_hijax_lib')
    mod.eff_scale = eff_prim
    lifted = pjax.make_jax_namespace(mod, 'eff_hijax_lib')

    def prog():
      qs = Stream([q])
      a = lifted.eff_scale(qs)
      b = lifted.eff_scale(qs)
      return pjax.lift(_dequantize, pure=True)(a), pjax.lift(
          _dequantize, pure=True
      )(b)

    g = build_graph(prog, timing=Timing.SYNC, optimize=True)
    eff_nodes = [n for n in g.nodes if n.op == 'eff_scale']
    # Impure HiPrim must stay stateful and not be CSE-merged into one node.
    self.assertLen(eff_nodes, 2)
    for n in eff_nodes:
      self.assertTrue(n.is_stateful)
      self.assertFalse(getattr(n.step_func, '_psyre_pure', False))

  def test_strict_mapping_spec_and_nested_hitype_host_sync(self):
    @dataclasses.dataclass(frozen=True)
    class _StrictSpec(jhijax.MappingSpec):
      axis: int

    @dataclasses.dataclass(frozen=True)
    class _StrictBox:
      inner: _TestQArray

    @dataclasses.dataclass(frozen=True)
    class _StrictBoxTy(jhijax.HiType):
      inner_ty: _TestQArrayTy

      @property
      def shape(self) -> tuple[int, ...]:
        return self.inner_ty.shape

      def lo_ty(self) -> list[Any]:
        return [self.inner_ty]

      def lower_val(self, hi_val: _StrictBox) -> list[Any]:
        return [hi_val.inner]

      def raise_val(self, inner: Any) -> _StrictBox:
        return _StrictBox(inner)

      def leading_axis_spec(self) -> _StrictSpec:
        return _StrictSpec(0)

      def inc_rank(self, size: int, spec: Any) -> Any:
        assert isinstance(spec, _StrictSpec)
        return type(self)(
            self.inner_ty.inc_rank(size, _TestQSpec(spec.axis))
        )

      def dec_rank(self, size: int, spec: Any) -> Any:
        assert isinstance(spec, _StrictSpec)
        return type(self)(
            self.inner_ty.dec_rank(size, _TestQSpec(spec.axis))
        )

    jhijax.register_hitype(
        _StrictBox, lambda b: _StrictBoxTy(jax.typeof(b.inner))
    )

    q0 = _quantize(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32))
    q1 = _quantize(jnp.array([-1.0, -2.0, -3.0, -4.0], dtype=jnp.float32))
    b0, b1 = _StrictBox(q0), _StrictBox(q1)

    # Nested HiType to_host and block_until_ready recurse into lowered HiTypes.
    host_inner = pjax.to_host(b0)
    self.assertIsInstance(host_inner, tuple)
    self.assertIsInstance(host_inner[0], np.ndarray)
    np.testing.assert_array_equal(host_inner[0], np.asarray(q0.qvalue))
    self.assertIs(pjax.block_until_ready(b0), b0)

    # `_resolve_rank_change` tries `leading_axis_spec()` before raw `0`.
    def _pair_stack():
      s0 = Stream([b0])
      s1 = Stream([b1])
      stacked = pjax.stack_streams(s0, s1)
      u0, u1 = pjax.unstack_stream(stacked, size=2)
      return u0, u1

    g = build_graph(_pair_stack, timing=Timing.SYNC, optimize=True)
    out0, out1 = Scheduler.run_graph(g, horizon=1, clocks=check_clocks(g))
    np.testing.assert_array_equal(
        np.asarray(out0[0].inner.qvalue), np.asarray(q0.qvalue)
    )
    np.testing.assert_array_equal(
        np.asarray(out1[0].inner.qvalue), np.asarray(q1.qvalue)
    )

  def test_plain_array_helpers_and_negative_paths(self):
    q = _quantize(jnp.array([1.0, 2.0, -3.0, 4.0], dtype=jnp.float32))
    q_batch = pjax.hijax.stack_hivals([q, q], axis=0)

    arr = jnp.array([1.0, 2.0], dtype=jnp.float32)
    np.testing.assert_array_equal(pjax.hijax.to_host(arr), np.asarray(arr))
    self.assertIs(pjax.hijax.block_until_ready(arr), arr)

    # Negative validation guards across payload, hijax, and transforms.
    with self.assertRaises(TypeError):
      register_array_like_predicate(123)  # type: ignore[arg-type]
    with self.assertRaises(TypeError):
      pjax.register_hitype_adapter(_TestQArrayTy, stack=123)  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      pjax.hijax.stack_hivals([])
    with self.assertRaises(TypeError):
      pjax.hijax.stack_hivals([q, jnp.zeros((4,), dtype=jnp.float32)])
    with self.assertRaises(TypeError):
      pjax.hijax.stack_hivals([q, q_batch])
    with self.assertRaises(ValueError):
      pjax.hijax.slice_hival_axis(q_batch, size=0, axis=0, idx=0)
    with self.assertRaises(IndexError):
      pjax.hijax.slice_hival_axis(q_batch, size=2, axis=0, idx=5)
    # Negative index normalizes cleanly.
    last_lane = pjax.hijax.slice_hival_axis(q_batch, size=2, axis=0, idx=-1)
    np.testing.assert_array_equal(
        np.asarray(last_lane.qvalue), np.asarray(q.qvalue)
    )
    with self.assertRaises(ValueError):
      pjax.field(Stream([q]), '')
    with self.assertRaises(TypeError):
      pjax.unpack_struct(Stream([q]), 'qvalue')
    g_simple = build_graph(
        lambda: pjax.jnp.sum(Stream([jnp.array([1.0, 2.0])])),
        timing=Timing.SYNC,
    )
    with self.assertRaises(TypeError):
      pjax.rewrite_types(g_simple, 42)  # type: ignore[arg-type]


if __name__ == '__main__':
  absltest.main()
