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
"""Tests for `psyre.jax.jit` and `fuse_jit_islands`."""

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
  from psyre import jax as pjax
  from psyre import numpy as srnp
  from psyre.jax import lax as plax
else:  # pragma: no cover
  pjax = None
  plax = None
  srnp = None

from psyre.analysis import CausalityError, check_causality
from psyre.automaton import automaton, state, until
from psyre.builder import build_graph
from psyre.clock import check_clocks
from psyre.common import (
    Absent,
    Bottom,
    Timing,
    auto,
    fby,
    ifthenelse,
    is_,
    pack_stream,
    post,
    psyre_comb,
    psyre_node,
    push_prefix,
    shift,
    unpack_stream,
    when,
)
from psyre.match import case, default, match
from psyre.periodic_clock import P
from psyre.scheduler import Scheduler
from psyre.stream import Stream

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import


@absltest.skipIf(jax is None, 'jax is not installed')
class PsyreJaxJitTest(absltest.TestCase):
  """Tests lazy `jit` and maximal same-clock convex island fusion."""

  def test_lazy_jit_zero_stage1_tracing_and_absent_short_circuit(self):
    trace_count = [0]

    def f(x, w, *, scale=1.0):
      trace_count[0] += 1
      return jax.nn.relu(x @ w) * scale

    jf = pjax.jit(f, static_argnames=('scale',), name='mlp_step')

    def prog():
      x = Stream([jnp.array([1.0, -2.0]), jnp.array([3.0, 4.0])])
      w = Stream([jnp.array([[1.0, 0.0], [0.0, 2.0]])])
      c = Stream([False, False])
      gx = when(c, x + 0.0)
      gw = when(c, w + jnp.zeros((2, 2)))
      return {'gated': jf(gx, gw, scale=2.0)}

    g = build_graph(prog, timing=Timing.SYNC, optimize=True)
    # Zero Stage-1 tracing on lazy `jit`!
    self.assertEqual(trace_count[0], 0)
    clocks = check_clocks(g)
    ts = Scheduler.run_graph(g, horizon=2, clocks=clocks)
    # Every tick is `Absent`, so `jax.jit` is never even traced or invoked.
    self.assertEqual(ts['gated'], [Absent, Absent])
    self.assertEqual(trace_count[0], 0)

    # On active ticks, traces once and caches.
    def active_prog():
      x = Stream([jnp.array([1.0, -2.0]), jnp.array([3.0, 4.0])])
      w = Stream([jnp.array([[1.0, 0.0], [0.0, 2.0]])])
      return jf(x, w, scale=2.0)

    out = Scheduler.run(active_prog, horizon=2)
    self.assertEqual(trace_count[0], 1)
    np.testing.assert_allclose(out[0], [2.0, 0.0])
    np.testing.assert_allclose(out[1], [6.0, 16.0])

    # Eager invocation outside Stage 1 and `nout` unpacking.
    eager = jf(jnp.array([1.0, 2.0]), jnp.eye(2), scale=3.0)
    np.testing.assert_allclose(eager, [3.0, 6.0])

    pair_fn = pjax.jit(lambda a, b: (a + b, a - b), nout=2)
    p_s, p_d = Scheduler.run(
        lambda: pair_fn(
            Stream([jnp.array([5.0, 6.0])]), Stream([jnp.array([1.0, 2.0])])
        ),
        horizon=1,
    )
    np.testing.assert_allclose(p_s[0], [6.0, 8.0])
    np.testing.assert_allclose(p_d[0], [4.0, 4.0])

    # `static_argnums` support and `vmap` / `batch_streams` composition.
    scaled = pjax.jit(lambda x, k: x * k, static_argnums=1)
    rs = Scheduler.run(
        lambda: scaled(Stream([jnp.array([2.0, 3.0])]), 5.0), horizon=1
    )
    np.testing.assert_allclose(rs[0], [10.0, 15.0])

    def step(x, w):
      return jnp.tanh(x @ w + 1.0)

    j_step = pjax.jit(step)
    xs = jnp.array([[1.0, 2.0], [-1.0, 0.5], [0.0, -2.0]], dtype=jnp.float32)
    wm = jnp.array([[0.5, -0.2], [0.1, 0.4]], dtype=jnp.float32)
    v_out, b_out = Scheduler.run(
        lambda: (
            pjax.vmap(j_step, in_axes=(0, None))(Stream([xs]), Stream([wm])),
            pjax.batch_streams(
                j_step, Stream([xs]), Stream([wm]), size=3, in_axes=(0, None)
            ),
        ),
        horizon=1,
    )
    expected_v = jax.vmap(step, in_axes=(0, None))(xs, wm)
    np.testing.assert_allclose(v_out[0], expected_v, atol=1e-5)
    np.testing.assert_allclose(b_out[0], expected_v, atol=1e-5)

  def test_fuse_jit_islands_chain_feedback_and_multi_exit(self):
    def prog():
      u = Stream([jnp.array([1.0, 2.0]), jnp.array([-1.0, 0.5])])
      w = Stream([jnp.array([[0.5, 0.1], [-0.2, 0.4]])])
      acc = fby(jnp.zeros(2), lambda: nxt)
      h1 = pjax.jnp.matmul(acc, w)
      h2 = pjax.jnp.add(h1, u)
      h3 = pjax.jnp.tanh(h2)
      nxt = pjax.jnp.multiply(h3, 0.9)
      sq = pjax.jnp.square(h3)
      return {'acc': acc, 'nxt': nxt, 'sq': sq}

    orig = build_graph(prog, timing=Timing.SYNC, optimize=True)
    orig_count = len(orig.nodes)
    fused, islands = pjax.fuse_jit_islands(orig)
    self.assertLen(islands, 1)
    self.assertGreaterEqual(islands[0].num_nodes, 5)
    self.assertEqual(islands[0].num_outputs, 2)
    self.assertLess(len(fused.nodes), orig_count)
    check_causality(fused)
    f_clocks = check_clocks(fused)

    # Original graph is untouched and both match numerically.
    self.assertLen(orig.nodes, orig_count)
    t_orig = Scheduler.run_graph(orig, horizon=3)
    t_fused = Scheduler.run_graph(fused, horizon=3, clocks=f_clocks)
    for k in ('acc', 'nxt', 'sq'):
      for t in range(3):
        np.testing.assert_allclose(t_fused[k][t], t_orig[k][t], atol=1e-5)

    # `jit_graph` convenience returns the fused `Graph` directly, and re-fusing
    # a multi-exit island is idempotent (exit `__getitem__` does not re-wrap).
    self.assertEqual(len(pjax.jit_graph(orig).nodes), len(fused.nodes))
    _, second_islands = pjax.fuse_jit_islands(fused)
    self.assertEmpty(second_islands)

  def test_fuse_jit_islands_preserves_convexity_across_host_node(self):
    # Diamond: `a -> host_mul -> c` AND `a -> c`.
    # Fusing `{a, c}` would create a cycle `island -> host_mul -> island`!
    @psyre_comb
    def host_bridge(arr):
      return jnp.asarray(np.asarray(arr) + 10.0)

    def prog():
      x = Stream([jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0])])
      a0 = pjax.jnp.sin(x)
      a = pjax.jnp.multiply(a0, 2.0)
      mid = host_bridge(a)
      c = pjax.jnp.add(a, mid)
      out = pjax.jnp.square(c)
      return {'out': out}

    orig = build_graph(prog, timing=Timing.SYNC, optimize=True)
    fused, islands = pjax.fuse_jit_islands(orig)
    check_causality(fused)
    check_clocks(fused)
    # `a0, a` form one island; `c, out` form a SEPARATE island (not merged!).
    self.assertLen(islands, 2)
    t_orig = Scheduler.run_graph(orig, horizon=2)
    t_fused = Scheduler.run_graph(fused, horizon=2)
    for t in range(2):
      np.testing.assert_allclose(t_fused['out'][t], t_orig['out'][t], atol=1e-5)

  def test_fuse_jit_islands_separates_subclocks_and_skips_host_numpy(self):
    def prog():
      flag = Stream([True, False, True, False])
      x = Stream([jnp.array([float(i), float(i + 1)]) for i in range(4)])
      x_dyn = x + 0.0
      # Separate pure NumPy host chain (must NOT be fused into a JAX island).
      hn = Stream([np.array([1.0, 2.0])])
      host_out = srnp.cos(srnp.sin(hn))
      # Separate scalar `ifthenelse` stays unfused outside islands.
      tag_mux = ifthenelse(flag, Stream('a'), Stream('b'))
      # Double negation triggers `replace_stream` alias + DCE on `match` cond.
      with match(~~flag) as m:
        with case(True):
          m.res = pjax.jnp.square(pjax.jnp.sin(x_dyn))
        with case(False):
          m.res = pjax.jnp.abs(pjax.jnp.cos(x_dyn))
      # `Stream.max` on 0-D JAX scalars stays out of `jax.jit` (no bool trace).
      mx = pjax.jnp.sum(x).max(pjax.jnp.prod(x))
      return {'res': m.res, 'host': host_out, 'tag': tag_mux, 'mx': mx}

    orig = build_graph(prog, timing=Timing.SYNC, optimize=True)
    fused, islands = pjax.fuse_jit_islands(orig)
    check_causality(fused)
    check_clocks(fused)
    # Two separate subclock islands (one for `flag=True`, one for `flag=False`).
    self.assertLen(islands, 2)
    self.assertNotEqual(islands[0].clock, islands[1].clock)
    self.assertTrue(
        any(n.op in ('sin', 'cos') for n in fused.nodes),
        'Host psyre.numpy nodes must stay outside JAX islands.',
    )

    t_orig = Scheduler.run_graph(orig, horizon=4)
    t_fused = Scheduler.run_graph(fused, horizon=4)
    for t in range(4):
      np.testing.assert_allclose(t_fused['res'][t], t_orig['res'][t], atol=1e-5)
      np.testing.assert_allclose(
          t_fused['host'][t], t_orig['host'][t], atol=1e-5
      )
      np.testing.assert_allclose(t_fused['mx'][t], t_orig['mx'][t], atol=1e-5)
    self.assertEqual(t_fused['tag'], t_orig['tag'])

    # `extra_roots` keeps intermediate `Stream` readable in the fused `Graph`.
    def with_named():
      x = Stream([jnp.array([1.0, 2.0])])
      mid = pjax.jnp.sin(x)
      mid.name = 'mid_sin'
      y = pjax.jnp.cos(mid)
      return {'y': y}

    og = build_graph(with_named, optimize=True)
    fg, _ = pjax.fuse_jit_islands(og, extra_roots=('mid_sin',))
    self.assertIn('mid_sin', fg.resolve_named_streams(('mid_sin',)))

    with self.assertRaises(ValueError):
      pjax.fuse_jit_islands(og, min_nodes=0)
    with self.assertRaises(TypeError):
      pjax.fuse_jit_islands(og, extra_roots='mid_sin')

  def test_fuse_jit_islands_automaton_and_kahn(self):
    # Inside an automaton, inactive arm stays short-circuited after fusion.
    def auto_prog():
      go_b = Stream([False, True, False])
      u = Stream([jnp.array([1.0, 2.0], jnp.float32)])
      u_dyn = u + 0.0
      with automaton(init='A') as a:
        with state('A'):
          a.val = plax.sin(plax.add(u_dyn, jnp.ones(2, jnp.float32)))
          until(go_b, 'B')
        with state('B'):
          a.val = plax.cos(plax.mul(u_dyn, jnp.array(2.0, jnp.float32)))
      return a.val

    ag = build_graph(auto_prog, timing=Timing.SYNC, optimize=True)
    af, a_islands = pjax.fuse_jit_islands(ag)
    self.assertLen(a_islands, 2)
    check_causality(af)
    check_clocks(af)
    got_tr = Scheduler.run_graph(af, horizon=3)
    ref_tr = Scheduler.run_graph(ag, horizon=3)
    for t in range(3):
      np.testing.assert_allclose(got_tr[t], ref_tr[t], atol=1e-5)

    # Island fusion under Timing.ASYNC preserves trace equivalence.
    kg = build_graph(
        lambda: plax.cos(
            plax.sin(Stream([jnp.array([1.0, 2.0], jnp.float32)]))
        ),
        timing=Timing.ASYNC,
    )
    kf, k_islands = pjax.fuse_jit_islands(kg)
    self.assertLen(k_islands, 1)
    np.testing.assert_allclose(
        Scheduler.run_graph(kf, horizon=2)[0],
        Scheduler.run_graph(kg, horizon=2)[0],
        atol=1e-5,
    )

  def test_fuse_jit_islands_common_prefix_across_scopes(self):
    def nested_scopes():
      x = Stream([jnp.array([1.0, 2.0])])
      with push_prefix('shared'):
        with push_prefix('enc'):
          h = pjax.jnp.sin(x)
        with push_prefix('dec'):
          y = pjax.jnp.cos(h)
      return y

    fg, islands = pjax.fuse_jit_islands(build_graph(nested_scopes))
    self.assertLen(islands, 1)
    self.assertEqual(fg.nodes[0].prefixes, (('shared', 0),))
    self.assertEqual(fg.nodes[0].name, 'shared/jit_island_0')

    def disjoint_scopes():
      x = Stream([jnp.array([1.0, 2.0])])
      with push_prefix('enc'):
        h = pjax.jnp.sin(x)
      with push_prefix('dec'):
        y = pjax.jnp.cos(h)
      return y

    fg_top, islands_top = pjax.fuse_jit_islands(build_graph(disjoint_scopes))
    self.assertLen(islands_top, 1)
    self.assertEqual(fg_top.nodes[0].prefixes, ())
    self.assertEqual(fg_top.nodes[0].name, 'jit_island_0')

    def same_scope():
      x = Stream([jnp.array([1.0, 2.0])])
      with push_prefix('block'):
        h = pjax.jnp.sin(x)
        y = pjax.jnp.cos(h)
      return y

    fg_same, islands_same = pjax.fuse_jit_islands(build_graph(same_scope))
    self.assertLen(islands_same, 1)
    self.assertEqual(fg_same.nodes[0].prefixes, (('block', 0),))
    self.assertEqual(fg_same.nodes[0].name, 'block/jit_island_0')

  def test_fuse_jit_islands_prunes_absorbed_psyre_node_ghost_scopes(self):
    def nested_and_sibling_prog():
      x = Stream([jnp.array([1.0, 2.0])], name='x')

      @psyre_node('inner')
      def inner(v):
        return pjax.jnp.sin(v)

      @psyre_node('outer')
      def outer(v):
        return pjax.jnp.cos(inner(v))

      @psyre_node('left')
      def left(v):
        return pjax.jnp.add(v, jnp.array([1.0, 1.0]))

      @psyre_node('right')
      def right(v):
        return pjax.jnp.multiply(v, jnp.array([2.0, 2.0]))

      return outer(x), right(left(x))

    g = build_graph(nested_and_sibling_prog)
    fg, islands = pjax.fuse_jit_islands(g)
    self.assertNotEmpty(islands)
    scope_paths = [s.path for s in fg.node_scopes]
    # `outer/inner` and `left` are fully absorbed into fused islands with no
    # surviving outputs, so no empty ghost scopes remain; `outer` and `right`
    # keep their live island-exit outputs.
    self.assertNotIn('outer/inner', scope_paths)
    self.assertNotIn('left', scope_paths)
    self.assertIn('outer', scope_paths)
    self.assertIn('right', scope_paths)
    clks = check_clocks(fg)
    for sig in clks.node_signatures():
      self.assertNotEmpty(sig.outputs)
      self.assertTrue(any(p.is_live for p in sig.outputs))

  def test_fuse_jit_islands_preserves_post_eof_feedback_and_scalar_selectors(
      self,
  ):
    def assert_close(got, ref, steps):
      for t in range(steps):
        np.testing.assert_allclose(got[t], ref[t], atol=1e-5)

    # 1. `fby` + `post` feedback loop must not fuse across `post` (no deadlock).
    def fby_post_prog():
      u: Stream
      x = fby(jnp.array(1.0, jnp.float32), lambda: u)
      u = pjax.jnp.sin(x)
      return pjax.jnp.add(u, post(x, 1))

    g_fp = build_graph(fby_post_prog, timing=Timing.SYNC)
    got_fp = Scheduler.run_graph(pjax.jit_graph(g_fp), horizon=4)
    self.assertFalse(Scheduler.deadlocked)
    assert_close(got_fp, Scheduler.run_graph(g_fp, horizon=4), 3)

    # 2. Non-`post` exits (including start-only `fby(post(...), ...)` and
    #    subclocked static `post`) must not be truncated by sibling `post` EOF.
    def eof_split_prog():
      x = fby(jnp.array(1.0, jnp.float32), jnp.array(2.0, jnp.float32))
      y = fby(jnp.array(3.0, jnp.float32), jnp.array(4.0, jnp.float32))
      u, a = pjax.jnp.sin(x), post(y, 1)
      v = pjax.jnp.cos(fby(a, jnp.array(0.0, jnp.float32)))
      return u, v, pjax.jnp.add(u, a), pjax.jnp.add(pjax.jnp.sin(a), v)

    g_eof = build_graph(eof_split_prog, timing=Timing.SYNC)
    u_ref, v_ref, _, _ = Scheduler.run_graph(g_eof, horizon=4)
    u_got, v_got, _, _ = Scheduler.run_graph(pjax.jit_graph(g_eof), horizon=4)
    assert_close(u_got, u_ref, 4)
    assert_close(v_got, v_ref, 4)

    def subclock_static_post_prog():
      with match(Stream([True, False, True, True])) as m:
        with case(True):
          u = pjax.jnp.sin(Stream([jnp.array(1.0, jnp.float32)]))
          m.u, m.s = u, pjax.jnp.add(u, post(Stream([1.0, 2.0, 3.0]), 1))
        with default():
          m.u = m.s = jnp.array(0.0, jnp.float32)
      return m.u, m.s

    g_sub = build_graph(subclock_static_post_prog, timing=Timing.SYNC)
    assert_close(
        Scheduler.run_graph(pjax.jit_graph(g_sub), horizon=4)[0],
        Scheduler.run_graph(g_sub, horizon=4)[0],
        4,
    )

    def base_static_post_prog():
      u = pjax.jnp.sin(Stream([jnp.array(1.0, jnp.float32)]))
      p = post(Stream([1.0, 2.0, 3.0, 4.0]), 2)
      return u, pjax.jnp.add(u, p)

    g_base = build_graph(base_static_post_prog, timing=Timing.SYNC)
    u_base_got, s_base_got = Scheduler.run_graph(
        pjax.jit_graph(g_base), horizon=4
    )
    u_base_ref, s_base_ref = Scheduler.run_graph(g_base, horizon=4)
    assert_close(u_base_got, u_base_ref, 4)
    assert_close(s_base_got, s_base_ref, 2)
    self.assertEqual(s_base_got[2:], [Bottom, Bottom])

    # 3. Host scalar `Stream` ops (1-hop and multi-hop) feeding `match()`,
    #    `when()`, `is_()`, or `__getitem__` index stay Python scalars, and
    #    static index keys with `.children` are not treated as call templates.
    class _KeyWithChildren:
      children = None

    key_obj = _KeyWithChildren()

    def selector_exit_prog():
      k = Stream([0, 1, 2]) + 1
      k2 = k + 1
      y = pjax.jnp.sin(Stream([jnp.array(0.5, jnp.float32)])) + k
      with match(k2) as m:
        with case(2):
          m.out = 10
        with default():
          m.out = 20
      w = when(k, Stream([100, 200, 300]), values=1)
      return (
          y,
          m.out,
          w,
          is_(k2, 3),
          Stream([(10, 20, 30, 40)])[k],
          Stream([{key_obj: 7}])[key_obj],
      )

    g_sel = build_graph(selector_exit_prog, timing=Timing.SYNC)
    _, m_got, w_got, eq_got, idx_got, key_got = Scheduler.run_graph(
        pjax.jit_graph(g_sel), horizon=3
    )
    self.assertEqual(
        (m_got, w_got[0], eq_got, idx_got, key_got),
        ([10, 20, 20], 100, [False, True, False], [20, 30, 40], [7, 7, 7]),
    )

    # 4. `min_nodes=1` is idempotent on already-fused islands.
    g_single = build_graph(
        lambda: pjax.jnp.sin(Stream([jnp.array(1.0, jnp.float32)]))
    )
    f1, i1 = pjax.fuse_jit_islands(g_single, min_nodes=1)
    self.assertLen(i1, 1)
    _, i2 = pjax.fuse_jit_islands(f1, min_nodes=1)
    self.assertEmpty(i2)

    # 5. `shift` and `auto` behind `post` sit in distinct EOF cones so
    #    sibling `post` EOF never truncates delayed defined ticks.
    def post_delayed_eof_prog(use_auto: bool):
      y = fby(jnp.array(1.0, jnp.float32), lambda: y + 1.0)
      p = post(y, 1)
      delayed = auto(p, delay=1) if use_auto else shift(p, stages=1)
      p_sub = when(P('f(t)*'), p)
      v_del = pjax.jnp.sin(pjax.jnp.cos(delayed))
      v_sub = pjax.jnp.cos(pjax.jnp.sin(p_sub))
      return v_del, v_sub

    for use_auto in (False, True):
      with self.subTest(case='post_delayed_eof', use_auto=use_auto):
        g_pd = build_graph(
            lambda ua=use_auto: post_delayed_eof_prog(ua), timing=Timing.SYNC
        )
        fused_pd, _ = pjax.fuse_jit_islands(g_pd)
        ref_del, ref_sub = Scheduler.run_graph(g_pd, horizon=4)
        got_del, got_sub = Scheduler.run_graph(fused_pd, horizon=4)
        self.assertIs(got_del[0], Absent)
        self.assertIs(got_sub[3], Bottom)
        for t in (1, 2, 3):
          np.testing.assert_allclose(got_del[t], ref_del[t], atol=1e-5)
        for t in (1, 2):
          np.testing.assert_allclose(got_sub[t], ref_sub[t], atol=1e-5)

  def test_fuse_core_pack_and_unpack_stream_with_jax_nodes(self):
    def prog():
      x = Stream([jnp.array(2.0, jnp.float32), jnp.array(4.0, jnp.float32)])
      y = Stream([jnp.array(3.0, jnp.float32), jnp.array(5.0, jnp.float32)])
      packed = pack_stream({'a': pjax.jnp.sin(x), 'b': pjax.jnp.cos(y)})
      unpacked = unpack_stream(packed, {'a': 0, 'b': 0})
      return pjax.jnp.add(unpacked['a'], unpacked['b'])

    raw = build_graph(prog, timing=Timing.SYNC)
    fused, islands = pjax.fuse_jit_islands(raw)
    self.assertLen(islands, 1)
    self.assertIn('pack_stream', islands[0].node_names)
    self.assertIn('unpack_stream', islands[0].node_names)
    ref = Scheduler.run_graph(raw, horizon=2)
    got = Scheduler.run_graph(fused, horizon=2)
    for t in range(2):
      np.testing.assert_allclose(got[t], ref[t], atol=1e-5)

    # Non-JAX payloads and host scalar selectors packed via core `pack_stream`
    # / `unpack_stream` must NOT enter `jax.jit` islands.
    def mixed_pack_prog():
      x = Stream([jnp.array(1.0, jnp.float32), jnp.array(2.0, jnp.float32)])
      tags = Stream(['a', 'b'])
      k = Stream([0, 1]) + 1
      p_str = pack_stream((pjax.jnp.sin(x), tags, 'lit'))
      a_s, t_s, l_s = unpack_stream(p_str, 3)
      p_jcons = pack_stream((pjax.jnp.sin(x), tags))
      _, t_j = pjax.unpack_stream(p_jcons, 2)
      j_head = pjax.lift(lambda pair: jnp.sin(pair[0]), pure=True)(p_jcons)
      p_sel = pack_stream({'x': pjax.jnp.sin(x), 'k': k})
      u_sel = unpack_stream(p_sel, {'x': 0, 'k': 0})
      with match(u_sel['k']) as m:
        with case(1):
          m.out = 10
        with default():
          m.out = 20
      return (
          pjax.jnp.cos(a_s),
          t_s,
          l_s,
          t_j,
          j_head,
          pjax.jnp.cos(u_sel['x']),
          m.out,
      )

    g_mix = build_graph(mixed_pack_prog, timing=Timing.SYNC)
    _, t_got, l_got, tj_got, _, _, m_got = Scheduler.run_graph(
        pjax.jit_graph(g_mix), horizon=2
    )
    self.assertEqual(
        (t_got, l_got, tj_got, m_got),
        (['a', 'b'], ['lit', 'lit'], ['a', 'b'], [10, 20]),
    )

    # A multi-output JAX node whose second output feeds a host-scalar test still
    # fuses its first output projection with downstream JAX ops.
    def multi_out_selector_prog():
      x = Stream([jnp.array([3.0, 1.0, 2.0], jnp.float32)])
      vals, idxs = plax.top_k(x, 2)
      return pjax.jnp.cos(vals), is_(idxs, None)

    g_mo = build_graph(multi_out_selector_prog, timing=Timing.SYNC)
    f_mo, mo_islands = pjax.fuse_jit_islands(g_mo)
    self.assertLen(mo_islands, 1)
    self.assertEqual(mo_islands[0].num_nodes, 3)
    mo_cos, mo_is = Scheduler.run_graph(f_mo, horizon=1)
    np.testing.assert_allclose(mo_cos[0], np.cos([3.0, 2.0]), atol=1e-5)
    self.assertEqual(mo_is, [False])

    # Cyclic static-int `__getitem__` projections raise `CausalityError`
    # instead of recursing unboundedly in `_is_core_pack_or_unpack`.
    def cyclic_getitem_prog():
      a, _ = pjax.unpack_stream(lambda: a, 2)
      return a

    g_cyc = build_graph(cyclic_getitem_prog, timing=Timing.SYNC)
    with self.assertRaises(CausalityError):
      pjax.fuse_jit_islands(g_cyc)

    # `jit` rejects impure JAX ops, host `to_numpy`, and inherits `pure=False`.
    for bad_fn, pat in (
        (jax.debug.print, 'Impure/IO'),
        (pjax.to_numpy, 'host NumPy'),
    ):
      with self.assertRaisesRegex(TypeError, pat):
        pjax.jit(bad_fn)
    impure_j = pjax.jit(pjax.lift(lambda x: x + 1, pure=False))
    self.assertFalse(getattr(impure_j, '_psyre_pure', True))


if __name__ == '__main__':
  absltest.main()
