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
"""Tests for the block-FP and packed-record HiJAX examples."""

from __future__ import annotations

from absl.testing import absltest

# pylint: disable=g-import-not-at-top,g-importing-member,g-multiple-import
try:
  import jax
  import jax.numpy as jnp
  import numpy as np
except ImportError:  # pragma: no cover
  jax = None
  jnp = None
  np = None

if jax is not None:
  from psyre import jax as srjax
else:  # pragma: no cover
  srjax = None

if srjax is not None and srjax.HAS_HIJAX:
  from psyre.jax.examples import hijax_block_fp as bfp_ex
else:  # pragma: no cover
  bfp_ex = None

from psyre.clock import check_clocks
from psyre.common import Timing
from psyre.scheduler import Scheduler
from psyre.trace import present_values
# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import


@absltest.skipIf(bfp_ex is None, 'jax.experimental.hijax is not available')
class HijaxBlockFpExampleTest(absltest.TestCase):
  """Verifies SYNC, ASYNC, eager, and fused XLA parity on HiJAX examples."""

  def test_block_fp_filter_multiclock_reset_and_jit_fusion(self):
    samples = [
        jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
        jnp.array([2.0, 2.0, 2.0, 2.0], dtype=jnp.float32),
        jnp.array([5.0, 0.0, -5.0, 0.0], dtype=jnp.float32),
        jnp.array([4.0, 3.0, 2.0, 1.0], dtype=jnp.float32),
        jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32),
    ]
    weights = [jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)] * 5
    active = [True, True, False, True, True]
    rst = [False, False, False, True, False]

    g_sync = bfp_ex.build_block_fp_filter(
        samples, weights, active, rst, timing=Timing.SYNC
    )
    _, islands = srjax.fuse_jit_islands(g_sync)
    # Stateful `fby` splits the active branch into two 2-node XLA islands:
    # `{quantize(x), block_ema}` and `{quantize(w), block_dot}`.
    self.assertLen(islands, 2)
    self.assertEqual([isl.num_nodes for isl in islands], [2, 2])

    clks = check_clocks(g_sync)
    sig = clks.node_signature('block_fp_filter')
    self.assertEqual(sig.scope.name, 'block_fp_filter')

    sync_fused = srjax.jit_graph(g_sync)
    sync_ref = Scheduler.run_graph(g_sync, horizon=5, clocks=clks)
    sync_jit = Scheduler.run_graph(
        sync_fused, horizon=5, clocks=check_clocks(sync_fused)
    )

    g_kahn = bfp_ex.build_block_fp_filter(
        samples, weights, active, rst, timing=Timing.ASYNC
    )
    kahn_fused = srjax.jit_graph(g_kahn)
    kahn_jit = Scheduler.run_graph(
        kahn_fused, horizon=5, clocks=check_clocks(kahn_fused)
    )

    for key in ('score', 'scale', 'filtered'):
      e_vals = present_values(sync_ref[key])
      f_vals = present_values(sync_jit[key])
      k_vals = present_values(kahn_jit[key])
      self.assertLen(e_vals, 5)
      for ev, fv, kv in zip(e_vals, f_vals, k_vals, strict=True):
        np.testing.assert_allclose(np.asarray(fv), np.asarray(ev), atol=1e-5)
        np.testing.assert_allclose(np.asarray(kv), np.asarray(ev), atol=1e-5)

    # Tick 0 outputs init zero_bf; tick 2 is inactive -> 0; tick 3 resets -> 0;
    # tick 1 has EMA of tick 0 sample [1, 2, 3, 4] with alpha=0.5 -> sum = 5.0.
    np.testing.assert_allclose(float(sync_jit['score'][0]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(sync_jit['score'][1]), 5.0, atol=0.15)
    np.testing.assert_allclose(float(sync_jit['score'][2]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(sync_jit['score'][3]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(sync_jit['score'][4]), 5.0, atol=0.15)

  def test_ste_online_adapt_converges_and_resets(self):
    targets = [jnp.array([1.0, -2.0, 3.0, -4.0], dtype=jnp.float32)] * 5
    rst = [False, False, False, True, False]

    for t in (Timing.SYNC, Timing.ASYNC):
      with self.subTest(timing=t):
        g = bfp_ex.build_ste_online_adapt(targets, rst, timing=t)
        fused = srjax.jit_graph(g)
        e_loss, e_w = Scheduler.run_graph(g, horizon=5, clocks=check_clocks(g))
        f_loss, f_w = Scheduler.run_graph(
            fused, horizon=5, clocks=check_clocks(fused)
        )
        for i in range(5):
          np.testing.assert_allclose(f_loss[i], e_loss[i], atol=1e-5)
          np.testing.assert_allclose(f_w[i], e_w[i], atol=1e-5)
        self.assertLess(float(f_loss[2]), float(f_loss[1]))
        self.assertLess(float(f_loss[1]), float(f_loss[0]))
        np.testing.assert_allclose(f_loss[3], f_loss[0], atol=1e-5)

  def test_batched_packet_router_and_vmap(self):
    p0 = [
        bfp_ex.make_packet(jnp.array([1, -2, 3, 4], jnp.int8), 7, True),
        bfp_ex.make_packet(jnp.array([5, 5, 5, 5], jnp.int8), 8, False),
        bfp_ex.make_packet(jnp.array([2, 2, 2, 2], jnp.int8), 11, True),
    ]
    p1 = [
        bfp_ex.make_packet(jnp.array([-1, 0, 2, -3], jnp.int8), 9, True),
        bfp_ex.make_packet(jnp.array([1, 1, 1, 1], jnp.int8), 10, True),
        bfp_ex.make_packet(jnp.array([0, 0, 0, 0], jnp.int8), 12, False),
    ]
    x_batch = [
        jnp.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 0.0]], jnp.float32),
        jnp.array([[0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]], jnp.float32),
        jnp.array([[0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]], jnp.float32),
    ]

    g = bfp_ex.build_batched_packet_router(p0, p1, x_batch)
    fused = srjax.jit_graph(g)
    e_out = Scheduler.run_graph(g, horizon=3, clocks=check_clocks(g))
    f_out = Scheduler.run_graph(fused, horizon=3, clocks=check_clocks(fused))

    for key in (
        'lane0_data',
        'lane1_data',
        'lane0_tag',
        'scores',
        'dequantized',
    ):
      for ev, fv in zip(e_out[key], f_out[key], strict=True):
        np.testing.assert_allclose(np.asarray(fv), np.asarray(ev), atol=1e-5)

    np.testing.assert_array_equal(f_out['lane0_data'][0], [0, 0, 0, 0])
    np.testing.assert_array_equal(f_out['lane0_data'][1], [2, -4, 6, 8])
    np.testing.assert_array_equal(f_out['lane0_data'][2], [0, 0, 0, 0])
    self.assertEqual(int(f_out['lane0_tag'][1]), 7)
    self.assertEqual(int(f_out['lane0_tag'][2]), 8)
    np.testing.assert_array_equal(f_out['lane1_data'][1], [-2, 0, 4, -6])
    np.testing.assert_array_equal(f_out['lane1_data'][2], [2, 2, 2, 2])
    # Row 0: 1^2 + 2^2 + 3^2 + 4^2 = 30; Row 1: (-2)^2 + 2^2 = 8.
    np.testing.assert_allclose(f_out['scores'][0], [30.0, 8.0], atol=0.5)
    np.testing.assert_allclose(f_out['scores'][1], [1.0, 4.0], atol=0.1)
    np.testing.assert_allclose(f_out['dequantized'][0], x_batch[0], atol=0.05)

  def test_jit_vmap_unbatched_axes_and_stateless_packet_fusion(self):
    # Exercises `jit(vmap(block_dot))` with unbatched rhs (`None`) and last-axis
    # `vmap(quantize, in_axes=1)` without leaking tracers.
    xs = jnp.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 0.0]], jnp.float32)
    w = jnp.array([1.0, 1.0, 1.0, 1.0], jnp.float32)
    vm_fn = jax.jit(
        jax.vmap(
            lambda a, b: bfp_ex.block_dot(
                bfp_ex.quantize(a), bfp_ex.quantize(b)
            ),
            in_axes=(0, None),
        )
    )
    np.testing.assert_allclose(vm_fn(xs, w), [10.0, 0.0], atol=0.15)

    # Last-axis `vmap(quantize)` on shape (4, 2) -> batch size 2.
    q_cols = jax.jit(
        jax.vmap(
            bfp_ex.quantize, in_axes=1, out_axes=bfp_ex.BlockFloatSpec(0)
        )
    )(xs.T)
    np.testing.assert_allclose(bfp_ex.dequantize(q_cols), xs, atol=0.05)

    # Stateless `mask_packet -> field` fusion must not leak tracers.
    def _stateless_pkt(pkt):
      masked = bfp_ex.mask_packet(pkt, gain=3)
      return masked.data

    p_in = bfp_ex.make_packet(jnp.array([1, -2, 3, 4], jnp.int8), 5, True)
    np.testing.assert_array_equal(
        jax.jit(_stateless_pkt)(p_in), [3, -6, 9, 12]
    )


if __name__ == '__main__':
  absltest.main()
