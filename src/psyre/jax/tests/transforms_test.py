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
"""Tests for pointwise JAX transformations (`psyre.jax.transforms`)."""

import dataclasses

from absl.testing import absltest

# pylint: disable=g-import-not-at-top,g-importing-member,g-multiple-import
try:
  import jax
  from jax import lax
  import jax.numpy as jnp
  import numpy as np
except ImportError:  # pragma: no cover
  jax = None
  lax = None
  jnp = None
  np = None

if jax is not None:
  from psyre import jax as srjax
  from psyre.jax import lax as srlax
else:  # pragma: no cover
  srjax = None
  srlax = None

from psyre.automaton import automaton, state, until
from psyre.builder import build_graph
from psyre.common import Timing, fby, psyre_comb, psyre_sequ
from psyre.equations import psyre_equations
from psyre.payload import compile_pytree_spec
from psyre.scheduler import Scheduler
from psyre.stream import Stream

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import


@absltest.skipIf(jax is None, 'jax is not installed')
class JaxTransformsTest(absltest.TestCase):
  """Covers `vmap`, `grad`, `value_and_grad`, `lift_transform`, and helpers."""

  def test_stack_unstack_pack_and_unpack_streams(self):
    def prog():
      a = Stream([jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0])])
      b = Stream([jnp.array([5.0, 6.0]), jnp.array([7.0, 8.0])])
      st0 = srjax.stack_streams(a, b, axis=0)
      st1 = srjax.stack_streams(a, b, axis=1)
      u0, u1 = srjax.unstack_stream(st0, size=2, axis=0)
      v0, v1 = srjax.unstack_stream(st1, size=2, axis=1)
      packed = srjax.pack_stream({'a': a, 'b': b})
      unpacked = srjax.unpack_stream(packed, {'a': 0, 'b': 0})
      t0, t1 = srjax.unpack_stream(srjax.pack_stream((a, b)), 2)
      empty = srjax.unpack_stream(srjax.pack_stream({}), {})
      return {
          'st0': st0,
          'st1': st1,
          'u0': u0,
          'u1': u1,
          'v0': v0,
          'v1': v1,
          'ua': unpacked['a'],
          'ub': unpacked['b'],
          't0': t0,
          't1': t1,
          'empty': empty,
      }

    g = build_graph(prog, optimize=True)
    _, islands = srjax.fuse_jit_islands(g)
    self.assertNotEmpty(islands)
    ts = Scheduler.run_graph(g, horizon=2)
    np.testing.assert_allclose(ts['st0'][0], [[1.0, 2.0], [5.0, 6.0]])
    np.testing.assert_allclose(ts['st1'][0], [[1.0, 5.0], [2.0, 6.0]])
    np.testing.assert_allclose(ts['u0'][1], [3.0, 4.0])
    np.testing.assert_allclose(ts['u1'][1], [7.0, 8.0])
    np.testing.assert_allclose(ts['v0'][0], [1.0, 2.0])
    np.testing.assert_allclose(ts['v1'][0], [5.0, 6.0])
    np.testing.assert_allclose(ts['ua'][1], [3.0, 4.0])
    np.testing.assert_allclose(ts['ub'][0], [5.0, 6.0])
    np.testing.assert_allclose(ts['t0'][0], [1.0, 2.0])
    np.testing.assert_allclose(ts['t1'][1], [7.0, 8.0])
    self.assertEqual(ts['empty'], {})

    # Eager passthrough and input validation.
    self.assertEqual(srjax.unpack_stream((1, 2), 2), (1, 2))
    self.assertEqual(srjax.unpack_stream({'k': 3}, {'k': 0}), {'k': 3})
    with self.assertRaises(ValueError):
      srjax.stack_streams()
    with self.assertRaises(TypeError):
      srjax.stack_streams(Stream([1.0]), axis=True)
    with self.assertRaises(ValueError):
      srjax.unstack_stream(Stream([jnp.ones(2)]), size=0)
    with self.assertRaises(ValueError):
      srjax.unpack_stream(Stream([(1, 2)]), 0)

  def test_pointwise_vmap_pytrees_collectives_static_streams_and_cse(self):
    @psyre_comb
    def affine(x, w, b):
      return jnp.dot(x, w) + b

    @srjax.register_jax_pytree
    @jax.tree_util.register_dataclass
    @dataclasses.dataclass
    class BodyState:
      pos: object
      vel: object
      gain: float = dataclasses.field(metadata={'static': True})

    step_body = srjax.lift(lambda st: st.pos + st.gain * st.vel, pure=True)
    v_sin = srjax.vmap(srjax.jnp.sin)

    def prog():
      xs = Stream([
          jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
          jnp.array([[0.0, 1.0], [2.0, 0.0], [-1.0, 1.0]]),
      ])
      w = Stream.constant(jnp.array([[1.0, 0.0], [0.0, 2.0]]))
      b = Stream.periodic([], [jnp.array([10.0, 20.0])])
      y_aff = srjax.vmap(affine, in_axes=(0, None, None))(xs, w, b)
      y_plain = srjax.vmap(lambda r: r * 2.0 + 1.0)(xs)
      y_sin0 = v_sin(xs)
      y_sin1 = v_sin(xs)
      y_sum = srjax.vmap(srjax.jnp.sum)(xs, axis=-1)
      y_t = srjax.vmap(srlax.mul, in_axes=(1, None), out_axes=1)(
          Stream([jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])]),
          jnp.array(10.0),
      )
      vals, idx = srjax.vmap(srlax.top_k, in_axes=(0, None))(xs, 1)
      y_norm = srjax.vmap(
          lambda v: v / lax.psum(v, 'batch'), axis_name='batch'
      )(Stream([jnp.array([1.0, 3.0])]))
      ns_topk = srjax.vmap(
          srjax.vmap(srlax.top_k, in_axes=(0, None)), in_axes=(0, None)
      )
      nt_vals, _ = ns_topk(Stream([jnp.arange(12.0).reshape(2, 2, 3)]), 1)
      p = Stream([jnp.array([1.0, 2.0, 3.0]), jnp.array([4.0, 5.0, 6.0])])
      v_shared = Stream([jnp.array(10.0), jnp.array(1.0)])
      body_mix = srjax.vmap(
          step_body, in_axes=(BodyState(pos=0, vel=None, gain=2.0),)
      )(BodyState(pos=p, vel=v_shared, gain=2.0))
      return {
          'aff': y_aff,
          'plain': y_plain,
          'sin0': y_sin0,
          'sin1': y_sin1,
          'sum': y_sum,
          't': y_t,
          'vals': vals,
          'idx': idx,
          'norm': y_norm,
          'nt_vals': nt_vals,
          'body_mix': body_mix,
      }

    g = build_graph(prog, optimize=True)
    # Lifting `jax.vmap` once at decoration time enables CSE across calls.
    self.assertIs(g.output['sin0'], g.output['sin1'])
    ts = Scheduler.run_graph(g, horizon=2)
    np.testing.assert_allclose(
        ts['aff'][0], [[11.0, 24.0], [13.0, 28.0], [15.0, 32.0]]
    )
    np.testing.assert_allclose(
        ts['plain'][0], [[3.0, 5.0], [7.0, 9.0], [11.0, 13.0]]
    )
    np.testing.assert_allclose(
        ts['sin0'][0], np.sin([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), rtol=1e-5
    )
    np.testing.assert_allclose(ts['sum'][0], [3.0, 7.0, 11.0])
    np.testing.assert_allclose(
        ts['t'][0], [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]
    )
    np.testing.assert_allclose(ts['vals'][0], [[2.0], [4.0], [6.0]])
    np.testing.assert_array_equal(ts['idx'][0], [[1], [1], [1]])
    np.testing.assert_allclose(ts['norm'][0], [0.25, 0.75])
    np.testing.assert_allclose(
        ts['nt_vals'][0], [[[2.0], [5.0]], [[8.0], [11.0]]]
    )
    np.testing.assert_allclose(ts['body_mix'][0], [21.0, 22.0, 23.0])

    # Eager call outside Stage 1 delegates directly to `jax.vmap`.
    np.testing.assert_allclose(
        srjax.vmap(srjax.jnp.square)(jnp.array([2.0, 3.0, 4.0])),
        [4.0, 9.0, 16.0],
    )

    # Forward-ref equation proxy works directly with pointwise `vmap`.
    # pylint: disable=used-before-assignment,invalid-name
    with psyre_equations() as eq:

      class block:
        out_s = srjax.vmap(lambda v: v * 3.0)(x)
        x = Stream([jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0])])
        __output__ = out_s

      self.assertIsNotNone(block)
    # pylint: enable=used-before-assignment,invalid-name
    np.testing.assert_allclose(
        Scheduler.run_graph(eq.graph, horizon=2)[1], [9.0, 12.0]
    )

    # Impure lifted op stays impure/stateful under `vmap` (no unsound CSE).
    v_imp = srjax.vmap(srjax.lift(lambda z: z + 1.0, pure=False))
    a_val = jnp.array([1.0, 2.0])
    g_imp = build_graph(
        lambda: (v_imp(Stream([a_val])), v_imp(Stream([a_val]))), optimize=True
    )
    self.assertLen(g_imp.nodes, 2)
    self.assertTrue(all(n.is_stateful for n in g_imp.nodes))

  def test_batch_streams_heterogeneous_per_lane_automata(self):
    def lane_fsm(x):
      with automaton(init='low') as a:
        with state('low'):
          a.val = fby(jnp.array(0.0), lambda: a.val + x)
          until(x > 5.0, 'high')
        with state('high'):
          a.val = Stream.constant(jnp.array(-1.0))
      return a.val

    def prog():
      xs = Stream([
          jnp.array([6.0, 1.0, 2.0]),
          jnp.array([1.0, 7.0, 2.0]),
          jnp.array([1.0, 1.0, 2.0]),
      ])
      return srjax.batch_streams(lane_fsm, xs, size=3, name='fsm_lanes')

    ts = Scheduler.run(prog, horizon=3, timing=Timing.SYNC)
    np.testing.assert_allclose(ts[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(ts[1], [-1.0, 1.0, 2.0])
    np.testing.assert_allclose(ts[2], [-1.0, -1.0, 4.0])

    with self.assertRaises(srjax.BatchError):
      build_graph(
          lambda: srjax.batch_streams(
              lambda x: x, Stream([jnp.ones(2)]), size=2, in_axes=(0, 0)
          )
      )

  def test_grad_value_and_grad_lift_transform_and_rejections(self):
    # Eager mode, higher-order `grad`, lifted ops, and generic `lift_transform`.
    self.assertAlmostEqual(
        float(srjax.grad(lambda x: x**3)(jnp.array(3.0))), 27.0, places=5
    )
    d2_cube = srjax.grad(srjax.grad(lambda x: x**3))
    d_sin = srjax.grad(srjax.jnp.sin)
    jac_fn = srjax.lift_transform(
        jax.jacrev, lambda v: jnp.array([v[0] * v[1], v[1] ** 2])
    )
    out = Scheduler.run(
        lambda: (
            d2_cube(Stream([jnp.array(2.0), jnp.array(4.0)])),
            d_sin(Stream.constant(jnp.array(0.5))),
            jac_fn(Stream([jnp.array([2.0, 3.0])])),
        ),
        horizon=2,
    )
    np.testing.assert_allclose(out[0], [12.0, 24.0], rtol=1e-5)
    np.testing.assert_allclose(out[1], [np.cos(0.5), np.cos(0.5)], rtol=1e-5)
    np.testing.assert_allclose(out[2][0], [[3.0, 2.0], [0.0, 6.0]], rtol=1e-5)

    # Single-stream PyTree payload + `has_aux=True` + `fuse_jit_islands`.
    def quad_loss(params, x, y):
      pred = jnp.dot(x, params['w']) + params['b']
      err = pred - y
      return 0.5 * jnp.sum(err * err), pred

    vg = srjax.value_and_grad(quad_loss, argnums=0, has_aux=True)
    sgd = srjax.lift(
        lambda p, g: jax.tree_util.tree_map(lambda a, b: a - 0.1 * b, p, g),
        pure=True,
    )

    def prog():
      init_p = {'w': jnp.array([1.0, -1.0]), 'b': jnp.array(0.5)}
      params = fby(init_p, lambda: next_params)
      x = Stream([jnp.array([2.0, 3.0]), jnp.array([-1.0, 2.0])])
      y = Stream([jnp.array(1.0), jnp.array(0.0)])
      metrics, grads = vg(params, x, y)
      loss, pred = srjax.unpack_stream(metrics, 2)
      next_params = sgd(params, grads)
      return {'loss': loss, 'pred': pred, 'params': params, 'grads': grads}

    g_eager = build_graph(prog, timing=Timing.SYNC, optimize=True)
    g_jit, islands = srjax.fuse_jit_islands(g_eager)
    self.assertLen(islands, 1)
    t_eager = Scheduler.run_graph(g_eager, horizon=3)
    t_jit = Scheduler.run_graph(g_jit, horizon=3)
    for t in range(3):
      np.testing.assert_allclose(
          t_jit['loss'][t], t_eager['loss'][t], atol=1e-5
      )
      np.testing.assert_allclose(
          t_jit['pred'][t], t_eager['pred'][t], atol=1e-5
      )
      np.testing.assert_allclose(
          t_jit['grads'][t]['w'], t_eager['grads'][t]['w'], atol=1e-5
      )
    np.testing.assert_allclose(t_eager['pred'][0], -0.5, atol=1e-5)
    np.testing.assert_allclose(
        t_eager['grads'][0]['w'], [-3.0, -4.5], atol=1e-5
    )
    np.testing.assert_allclose(t_eager['grads'][0]['b'], -1.5, atol=1e-5)

    # Multi-arg `argnums=(0, 1)` returns a single tuple stream (split explicitly
    # via `unpack_stream` or `nout=2`) and composes with `jit` and `vmap`.
    g_both = srjax.grad(lambda a, b: jnp.sum(a * b * b), argnums=(0, 1))
    jv_both = srjax.jit(srjax.vmap(g_both))
    j_vg = srjax.jit(vg)
    v_vg = srjax.vmap(vg, in_axes=(None, 0, 0))
    g_aux = srjax.grad(lambda x: (x * x, x + 1.0), has_aux=True)
    vg_no_aux = srjax.value_and_grad(lambda x: x * x)

    res = Scheduler.run(
        lambda: (
            srjax.unpack_stream(
                g_both(
                    Stream([jnp.array([2.0, 3.0])]),
                    Stream([jnp.array([4.0, 5.0])]),
                ),
                2,
            ),
            jv_both(
                Stream([jnp.array([[2.0], [3.0]])]),
                Stream([jnp.array([[4.0], [5.0]])]),
            ),
            j_vg(
                {
                    'w': Stream([jnp.array([1.0, -1.0])]),
                    'b': Stream([jnp.array(0.5)]),
                },
                Stream([jnp.array([2.0, 3.0])]),
                Stream([jnp.array(1.0)]),
            ),
            v_vg(
                Stream([{'w': jnp.array([1.0, -1.0]), 'b': jnp.array(0.5)}]),
                Stream([jnp.array([[2.0, 3.0], [-1.0, 2.0]])]),
                Stream([jnp.array([1.0, 0.0])]),
            ),
            g_aux(Stream([jnp.array(3.0)])),
            vg_no_aux(Stream([jnp.array(3.0)])),
        ),
        horizon=1,
    )
    (ga, gb), jvg_pair, (jm, jg), (vm, vgr), (gx_a, aux_v), (val_v, gx_v) = res
    np.testing.assert_allclose(ga[0], [16.0, 25.0], atol=1e-5)
    np.testing.assert_allclose(gb[0], [16.0, 30.0], atol=1e-5)
    np.testing.assert_allclose(jvg_pair[0][0], [[16.0], [25.0]], atol=1e-5)
    np.testing.assert_allclose(jvg_pair[0][1], [[16.0], [30.0]], atol=1e-5)
    np.testing.assert_allclose(jm[0][0], 1.125, atol=1e-5)
    np.testing.assert_allclose(jm[0][1], -0.5, atol=1e-5)
    np.testing.assert_allclose(jg[0]['w'], [-3.0, -4.5], atol=1e-5)
    self.assertEqual(vm[0][0].shape, (2,))
    np.testing.assert_allclose(vgr[0]['w'][0], [-3.0, -4.5], atol=1e-5)
    np.testing.assert_allclose(gx_a[0], 6.0, atol=1e-5)
    np.testing.assert_allclose(aux_v[0], 4.0, atol=1e-5)
    np.testing.assert_allclose(val_v[0], 9.0, atol=1e-5)
    np.testing.assert_allclose(gx_v[0], 6.0, atol=1e-5)

    # Identical `grad` calls deduplicate under CSE; user `Stream.__getitem__`
    # stays outside `fuse_jit_islands`.
    g_sq = srjax.grad(lambda x: x * x)
    self.assertLen(
        build_graph(
            lambda: (lambda s: (g_sq(s), g_sq(s)))(Stream([jnp.array(2.0)])),
            optimize=True,
        ).nodes,
        1,
    )
    _, slice_islands = srjax.fuse_jit_islands(
        build_graph(
            lambda: srjax.jnp.multiply(
                srjax.jnp.add(Stream([jnp.array([1.0, 2.0, 3.0])]), 1.0)[1:3],
                2.0,
            ),
            optimize=True,
        )
    )
    self.assertEmpty(slice_islands)

    # Reject stateful, impure (including impure `vmap`), host-NumPy, bool
    # `argnums`, and Stage-1 emission inside differentiated/vmapped functions.
    @psyre_sequ
    def stateful_node(x):
      acc = 0.0
      while True:
        acc += x
        x = yield acc

    with self.assertRaisesRegex(TypeError, 'stateful'):
      srjax.grad(stateful_node)
    with self.assertRaisesRegex(TypeError, 'stateful'):
      srjax.vmap(stateful_node)
    with self.assertRaises(TypeError):
      srjax.grad(srjax.lift(lambda x: x, pure=False))
    with self.assertRaises(TypeError):
      srjax.grad(srjax.vmap(srjax.lift(lambda x: x * x, pure=False)))
    with self.assertRaises(TypeError):
      srjax.grad(np.sin)
    with self.assertRaises(TypeError):
      srjax.vmap(np.sin)
    with self.assertRaises(TypeError):
      srjax.grad(lambda x: x, argnums=True)  # type: ignore[arg-type]
    with self.assertRaises(TypeError):
      srjax.grad(lambda x: x, argnums=(True,))  # type: ignore[arg-type]
    with self.assertRaises(RuntimeError):
      build_graph(lambda: srjax.grad(lambda x: fby(0.0, x))(jnp.array(1.0)))
    with self.assertRaises(RuntimeError):
      build_graph(lambda: srjax.vmap(lambda x: fby(0.0, x))(jnp.ones(2)))
    with self.assertRaises(ExceptionGroup) as eg:
      Scheduler.run(
          lambda: srjax.grad(lambda x: fby(0.0, x))(Stream([jnp.array(1.0)])),
          horizon=1,
      )
    self.assertTrue(
        any(isinstance(e, RuntimeError) for e in eg.exception.exceptions)
    )

  def test_rewrite_dtype_bfloat16_and_include_stream_ops(self):
    pair_jit = srjax.jit(lambda x: (x + 1.0, x * 2.0), nout=2)

    def prog():
      a = Stream([jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)])
      b = Stream([jnp.array([[5.0, 6.0], [7.0, 8.0]], dtype=jnp.float32)])
      dot = srlax.dot_general(
          a, b, dimension_numbers=(((1,), (0,)), ((), ()))
      )
      p0, _ = pair_jit(a)
      return {'dot': dot, 'sin': srjax.jnp.sin(a), 'add': a + b, 'p0': p0}

    orig = build_graph(prog, optimize=False)
    bf16_g = srjax.rewrite_dtype(
        orig, target_dtype=jnp.bfloat16, primitives=(lax.dot_general_p,)
    )
    accum_f32_g = srjax.rewrite_dtype(
        orig,
        target_dtype=jnp.bfloat16,
        ops=('dot_general',),
        preferred_element_type=jnp.float32,
    )
    stream_g = srjax.rewrite_dtype(
        orig,
        target_dtype=jnp.bfloat16,
        ops=('__add__',),
        include_stream_ops=True,
    )
    proj_skip_g = srjax.rewrite_dtype(
        orig,
        target_dtype=jnp.bfloat16,
        ops=('__getitem__',),
        include_stream_ops=False,
    )
    proj_inc_g = srjax.rewrite_dtype(
        orig,
        target_dtype=jnp.bfloat16,
        ops=('__getitem__',),
        include_stream_ops=True,
    )
    def _scale_leaf(v):
      return v * 10.0 if isinstance(v, jax.Array) else v

    rt_skip_g = srjax.rewrite_types(
        orig,
        converter=_scale_leaf,
        ops=('__getitem__',),
        include_stream_ops=False,
    )
    rt_inc_g = srjax.rewrite_types(
        orig,
        converter=_scale_leaf,
        ops=('__getitem__',),
        include_stream_ops=True,
    )
    orig_out = Scheduler.run_graph(orig, horizon=1)
    bf16_out = Scheduler.run_graph(bf16_g, horizon=1)
    f32_out = Scheduler.run_graph(accum_f32_g, horizon=1)
    stream_out = Scheduler.run_graph(stream_g, horizon=1)
    proj_skip_out = Scheduler.run_graph(proj_skip_g, horizon=1)
    proj_inc_out = Scheduler.run_graph(proj_inc_g, horizon=1)
    rt_skip_out = Scheduler.run_graph(rt_skip_g, horizon=1)
    rt_inc_out = Scheduler.run_graph(rt_inc_g, horizon=1)

    self.assertEqual(orig_out['dot'][0].dtype, jnp.float32)
    self.assertEqual(bf16_out['dot'][0].dtype, jnp.bfloat16)
    self.assertEqual(bf16_out['sin'][0].dtype, jnp.float32)
    self.assertEqual(bf16_out['add'][0].dtype, jnp.float32)
    self.assertEqual(f32_out['dot'][0].dtype, jnp.float32)
    self.assertEqual(stream_out['add'][0].dtype, jnp.bfloat16)
    self.assertEqual(proj_skip_out['p0'][0].dtype, jnp.float32)
    self.assertEqual(proj_inc_out['p0'][0].dtype, jnp.bfloat16)
    np.testing.assert_allclose(rt_skip_out['p0'][0], orig_out['p0'][0])
    np.testing.assert_allclose(rt_inc_out['p0'][0], orig_out['p0'][0] * 10.0)
    for rw_g in (proj_inc_g, rt_inc_g):
      proj_node = rw_g.producer(rw_g.output['p0'])
      assert proj_node is not None
      self.assertFalse(srjax.is_jax_step_func(proj_node))
    np.testing.assert_allclose(
        np.asarray(bf16_out['dot'][0], dtype=np.float32),
        np.asarray(orig_out['dot'][0], dtype=np.float32),
        rtol=2e-2,
    )

  def test_lift_pure_default_pack_cse_vmap_and_conv_rewrite(self):
    # `lift` defaults `pure=None` -> False for user callables, True for jax.*.
    self.assertFalse(getattr(srjax.lift(lambda x: x + 1), '_psyre_pure', True))
    self.assertTrue(getattr(srjax.lift(jnp.sin), '_psyre_pure', False))
    pure_u = srjax.lift(lambda x: x + 1, pure=True, nout=2, static_argnums=1)
    relifted = srjax.lift(pure_u)
    self.assertTrue(getattr(relifted, '_psyre_pure', False))
    self.assertEqual(getattr(relifted, '_psyre_nout', None), 2)
    self.assertEqual(
        getattr(relifted, '_psyre_static_argnums', None), frozenset({1})
    )
    self.assertTrue(srjax.is_jax_step_func(srjax.to_jax))

    lt_static = srjax.lift_transform(
        jax.jit,
        lambda x, scale, *, bias=0.0: x * scale + bias,
        static_argnums=(1,),
        static_argnames=('bias',),
    )
    for wrapped in (lt_static, srjax.lift(lt_static)):
      self.assertEqual(
          getattr(wrapped, '_psyre_static_argnums', None), frozenset({1})
      )
      self.assertEqual(
          getattr(wrapped, '_psyre_static_argnames', None), frozenset({'bias'})
      )

    # `vmap` error messages say `psyre.jax.vmap` and reject `jax.debug.print`.
    for bad_fn, pat in (
        (123, r'psyre\.jax\.vmap'),
        (jax.debug.print, 'Impure/IO'),
        (srjax.to_numpy, 'host NumPy'),
    ):
      with self.assertRaisesRegex(TypeError, pat):
        srjax.vmap(bad_fn)  # type: ignore[arg-type]

    # `pack_stream` / `unpack_stream` delegate to core for registered JAX
    # PyTrees (with CSE and `PyTreeDef` support) and reject unregistered ones.
    @srjax.register_jax_pytree
    @jax.tree_util.register_pytree_node_class
    class _JaxBox:

      def __init__(self, v):
        self.v = v

      def tree_flatten(self):
        return (self.v,), None

      @classmethod
      def tree_unflatten(cls, aux, children):
        del aux
        return cls(*children)

    @jax.tree_util.register_pytree_node_class
    class _UnregBox(_JaxBox):
      pass

    @jax.tree_util.register_pytree_node_class
    class _UnregEmpty:

      def tree_flatten(self):
        return (), None

      @classmethod
      def tree_unflatten(cls, aux, children):
        del aux, children
        return cls()

    box_def = jax.tree_util.tree_structure(_JaxBox(0))
    box_spec = compile_pytree_spec(_JaxBox(0))

    # Static `pack_stream` returns eager tree unchanged without Stage 1.
    self.assertEqual(
        srjax.pack_stream({'a': 1, 'b': None}), {'a': 1, 'b': None}
    )

    def pack_prog():
      s = Stream([jnp.array(1.0, jnp.float32)])
      p0 = srjax.pack_stream(_JaxBox(s))
      p1 = srjax.pack_stream(_JaxBox(s))
      p_named = srjax.pack_stream((s, None), name='custom_pack')
      u_def = srjax.unpack_stream(p0, box_def).v
      u_spec = srjax.unpack_stream(p0, box_spec).v
      u_none, _ = srjax.unpack_stream(p_named, (0, None))
      u_int0, _ = srjax.unpack_stream(p_named, 2)
      _, u_int_named = srjax.unpack_stream(p_named, 2, name='custom_u')
      return p0, p1, p_named, u_def, u_spec, u_none, u_int0, u_int_named

    g_pack = build_graph(pack_prog, optimize=True)
    self.assertIs(g_pack.output[0], g_pack.output[1])
    for idx, expected in (
        (0, 'pack_stream'),
        (2, 'custom_pack'),
        (6, 'unpack_stream[0]'),
        (7, 'custom_u[1]'),
    ):
      prod = g_pack.producer(g_pack.output[idx])
      assert prod is not None
      self.assertEqual(prod.name, expected)
    out_p = Scheduler.run_graph(g_pack, horizon=1)
    np.testing.assert_allclose(out_p[0][0].v, 1.0)
    np.testing.assert_allclose(out_p[3][0], 1.0)
    np.testing.assert_allclose(out_p[4][0], 1.0)
    np.testing.assert_allclose(out_p[5][0], 1.0)
    np.testing.assert_allclose(out_p[6][0], 1.0)

    for bad_tree in (
        _UnregBox(1),
        _UnregBox(Stream([1.0])),
        (Stream([1.0]), _UnregBox(Stream([2.0]))),
        _UnregEmpty(),
    ):
      with self.assertRaisesRegex(TypeError, 'register_jax_pytree'):
        build_graph(lambda t=bad_tree: srjax.pack_stream(t))
    for bad_spec in (_UnregBox(0), (0, _UnregBox(0)), _UnregEmpty()):
      with self.assertRaisesRegex(TypeError, 'register_jax_pytree'):
        srjax.unpack_stream(123, bad_spec)
      with self.assertRaisesRegex(TypeError, 'register_jax_pytree'):
        build_graph(
            lambda sp=bad_spec: srjax.unpack_stream(Stream([1.0]), sp)
        )
    for bad_def in (
        jax.tree_util.tree_structure(_UnregBox(0)),
        jax.tree_util.tree_structure((0, None)),
    ):
      with self.assertRaisesRegex(TypeError, 'PyTreeSpec'):
        srjax.unpack_stream(Stream([1.0]), bad_def)

    # `unpack_stream` validates length on eager int spec and preserves
    # `_psyre_allow_literal_stream` on `psyre_equations()` forward refs.
    with self.assertRaisesRegex(ValueError, 'expected 3 elements'):
      srjax.unpack_stream((1, 2), 3)
    with psyre_equations() as eq_unpack:

      class _:
        a, b = srjax.unpack_stream(pair, 2)  # pylint: disable=used-before-assignment
        d_out = srjax.unpack_stream(bundle, {'x': 0, 'y': 0})  # pylint: disable=used-before-assignment
        pair = (1.0, 2.0)
        bundle = {'x': 3.0, 'y': 4.0}
        __output__ = (a, b, d_out['x'], d_out['y'])

    self.assertEqual(
        Scheduler.run_graph(eq_unpack.graph, horizon=2),
        ([1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]),
    )

    # `rewrite_dtype` handles `conv_general_dilated` positional `None` at idx 10
    # and keeps `_NON_TRACED_STREAM_OPS` non-JAX-tagged.
    def conv_prog():
      x = Stream([jnp.ones((1, 4, 4, 1), dtype=jnp.float32)])
      k = Stream([jnp.ones((2, 2, 1, 1), dtype=jnp.float32)])
      s_a = Stream([jnp.array(1.0, dtype=jnp.float32)])
      s_b = Stream([jnp.array(2.0, dtype=jnp.float32)])
      conv = srlax.conv_general_dilated(
          x, k, (1, 1), 'VALID', None, None, ('NHWC', 'HWIO', 'NHWC'),
          1, 1, None, None,
      )
      return conv, s_a.max(s_b)

    g_conv = build_graph(conv_prog, optimize=False)
    g_rw = srjax.rewrite_dtype(
        g_conv,
        target_dtype=jnp.bfloat16,
        preferred_element_type=jnp.float32,
        include_stream_ops=True,
    )
    conv_out, _ = Scheduler.run_graph(g_rw, horizon=1)
    self.assertEqual(conv_out[0].dtype, jnp.float32)
    max_node = g_rw.producer(g_rw.output[1])
    assert max_node is not None
    self.assertFalse(srjax.is_jax_step_func(max_node))


if __name__ == '__main__':
  absltest.main()
