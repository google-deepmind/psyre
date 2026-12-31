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
"""Unit tests for Psyre Graphviz/DOT layout and SVG schematic rendering."""

import base64
import dataclasses
import gzip
import json
import logging
import re
import subprocess
import sys
from unittest import mock
import xml.etree.ElementTree as ET

from absl.testing import absltest

# pylint: disable=g-importing-member,g-multiple-import
from psyre import gui
from psyre import payload
from psyre import visualize
from psyre.automaton import (
    automaton,
    state,
    unless,
    until,
)
from psyre.builder import build_graph
from psyre.clock_expr import ClockVar, with_clock
from psyre.common import (
    Timing,
    auto,
    buffer as psyre_buffer,
    counter,
    current,
    fby,
    ifthenelse,
    logger,
    merge,
    morph,
    post,
    pre,
    prefix_sum as psyre_prefix_sum,
    psyre_comb,
    psyre_node,
    psyre_sequ,
    reset,
    shift,
    switch,
    when,
    whennot,
)
from psyre.match import (
    case,
    default,
    match,
)
from psyre.periodic_clock import P, delay
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

_SVG_NS = '{http://www.w3.org/2000/svg}'


def _parse_edge_metadata(svg: str) -> list[dict[str, str]]:
  """Extracts edge DOM metadata attributes from a rendered SVG string."""
  root = ET.fromstring(svg)
  edges = []
  for el in root.iter(f'{_SVG_NS}g'):
    if el.get('class') == 'edge':
      edges.append({
          'id': el.get('id', ''),
          'src': el.get('data-psyre-src', ''),
          'dst': el.get('data-psyre-dst', ''),
          'dst_port': el.get('data-psyre-dst-port', ''),
          'info': el.get('data-psyre-info', ''),
      })
  return edges


def _delayed_edges(svg: str) -> list[dict[str, str]]:
  """Returns rendered SVG edge metadata for delayed feedback edges."""
  return [e for e in _parse_edge_metadata(svg) if '.delayed_next' in e['info']]


class VisualizeTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    logger.setLevel(logging.WARNING)

  def _assert_back_edges(self, dot_src: str, count: int) -> None:
    dashed_lines = [
        line.strip()
        for line in dot_src.splitlines()
        if '#7C3AED' in line and 'dashed' in line
    ]
    self.assertLen(dashed_lines, count)
    for line in dashed_lines:
      self.assertIn('dir="back"', line)
      self.assertIn('constraint=true', line)

  def test_feedback_edges_use_dir_back_and_preserve_svg_metadata(self):
    def counter_prog():
      x = fby(0, lambda: x + 1, name='acc')
      return {'x': x}

    def pre_prog():
      p = pre(lambda: x, name='prev_x')
      x = ifthenelse(Stream.once(0), 0, p + 1)
      return {'x': x}

    def mutual_prog():
      x = fby(0, lambda: y + 1, name='x')
      y = fby(10, lambda: x + 2, name='y')
      return {'x': x, 'y': y}

    cases = (
        ('fby', counter_prog, 'fby', 1, ('LR', 'TB'), True),
        ('pre', pre_prog, 'pre', 1, ('LR',), False),
        ('mutual_fby', mutual_prog, 'fby', 2, ('LR',), False),
    )
    for label, prog, delay_op, count, rankdirs, check_src in cases:
      g = build_graph(prog)
      delay_keys = {f'n_{n.id}' for n in g.nodes if n.op == delay_op}
      with self.subTest(case=label):
        self._assert_back_edges(visualize.build_pydot(g).to_string(), count)
        for rankdir in rankdirs:
          svg = visualize.render_svg(g, rankdir=rankdir)
          delayed = _delayed_edges(svg)
          self.assertLen(delayed, count)
          self.assertEqual({e['dst'] for e in delayed}, delay_keys)
          if check_src:
            add_node = next(n for n in g.nodes if n.op != delay_op)
            self.assertEqual(delayed[0]['src'], f'n_{add_node.id}')

    # Verify the `render_html` convenience wrapper without re-running the FSM.
    self.assertIn('<svg', visualize.render_html(build_graph(counter_prog)))

  def test_forward_fby_stays_forward_and_self_loop_unconstrained(self):
    def prog():
      inp = Stream([1, 2, 3, 4], name='inp')
      fwd = fby(0, inp + 1, name='fwd')
      self_x = fby(0, lambda: self_x, name='self_x')
      return {'fwd': fwd, 'self_x': self_x}

    g = build_graph(prog)
    dot_lines = visualize.build_pydot(g).to_string().splitlines()
    for name, constraint, style, color in (
        ('fwd', 'constraint=true', 'style="solid"', 'color="#334155"'),
        ('self_x', 'constraint=false', 'style="dashed"', 'color="#7C3AED"'),
    ):
      node = next(n for n in g.nodes if n.name == name)
      matched = [
          l.strip() for l in dot_lines if f'psyre_e_{node.id}_p1' in l
      ]
      self.assertLen(matched, 1)
      self.assertNotIn('dir="back"', matched[0])
      self.assertIn(constraint, matched[0])
      self.assertIn(style, matched[0])
      self.assertIn(color, matched[0])

  def test_automaton_feedback_edges_stay_inside_cluster_and_render_html(self):
    def fsm_prog():
      a = Stream([False, True, False, True], name='a')
      r = Stream([False, False, True, False], name='r')
      with automaton(init='WAIT', name='await_a') as fsm:
        with state('WAIT', unless(r, 'WAIT')):
          fsm.y = counter(start=0)
          until(a, 'DONE')
        with state('DONE', unless(r, 'WAIT')):
          fsm.y = counter(start=10)
      return {'y': fsm.y}

    g = build_graph(fsm_prog)
    self._assert_back_edges(visualize.build_pydot(g).to_string(), 2)

    viz = visualize.visualize_graph(g, title='abro_box')
    self.assertIn('<svg', viz.svg)
    self.assertIn('psyre-viz-card', viz.html)
    self.assertIn('fsm_box_0', viz.dot)
    self.assertIn('⊞ await_a', viz.dot)

  def test_multi_valued_when_and_switch_visualization(self):
    def prog():
      sel = Stream(['A', 'B', 'C'], name='sel')
      x = Stream([1, 2, 3], name='x')
      w_eq = when(sel, x, values='A')
      w_ne = when(sel, x, values='A', negated=True)
      sw = switch(sel, {'A': x, 'B': x + 1}, default=x + 2, name='mux_sw')
      return {'w_eq': w_eq, 'w_ne': w_ne, 'sw': sw}

    g = build_graph(prog)
    dot_src = visualize.build_pydot(g).to_string()
    self.assertIn("='A'", dot_src)
    self.assertIn("≠'A'", dot_src)
    svg = visualize.render_svg(g)
    self.assertIn('data-psyre-shape="mux-trapezoid"', svg)
    self.assertIn('data-psyre-shape="selector-trapezoid"', svg)
    self.assertIn("match=='A'", svg)

  def test_large_graph_uses_net_ref_badges_and_renders_svg(self):
    def broadcast_prog():
      x = Stream([1, 2, 3], name='x')
      acc = fby(0, lambda: cur, name='acc')
      cur = acc + x
      for _ in range(45):
        cur = (cur + x) + acc
      return {'out': cur}

    g = build_graph(broadcast_prog)
    self.assertGreater(len(g.nodes), 80)
    # High-fanout visible broadcasts (>16) convert to compact stubs even below
    # `_NET_REF_THRESHOLD` so dense fanouts do not stall Graphviz.
    dot_src = visualize.build_pydot(g).to_string()
    self.assertIn('ref_', dot_src)
    self.assertIn('↪ ', dot_src)
    svg = visualize.render_svg(g)
    self.assertIn('<svg', svg)

    # Low-fanout medium-sized graphs (e.g. 90-550 nodes) stay direct without
    # dangling stubs, while exceeding `_NET_REF_THRESHOLD` activates net-refs
    # on long-span edges.
    def chain_prog():
      x = Stream([1, 2, 3], name='x')
      head = x + 1
      cur = head
      for i in range(90):
        cur = cur + (i % 3)
      return {'out': cur + head}

    g_chain = build_graph(chain_prog, optimize=False)
    self.assertGreater(len(g_chain.nodes), 80)
    self.assertLessEqual(len(g_chain.nodes), visualize._NET_REF_THRESHOLD)  # pylint: disable=protected-access
    dot_direct = visualize.build_pydot(g_chain).to_string()
    self.assertNotIn('ref_', dot_direct)
    self.assertNotIn('↪ ', dot_direct)
    with mock.patch.object(visualize, '_NET_REF_THRESHOLD', 80):
      dot_large = visualize.build_pydot(g_chain).to_string()
    self.assertIn('ref_', dot_large)
    self.assertIn('↪ ', dot_large)

  def test_inline_static_stream_nodes_render_without_background_boxes(
      self,
  ):
    def prog():
      a = Stream([False, True, False, True], name='a')
      with automaton(init='S0', name='fsm') as fsm:
        with state('S0'):
          until(Stream.once(2), 'S1')
          fsm.y = a
        with state('S1'):
          fsm.y = True
      return {'y': fsm.y}

    g = build_graph(prog)
    svg = visualize.render_svg(g, collapse_automata=False)
    root = ET.fromstring(svg)
    checked = 0
    for el in root.iter(f'{_SVG_NS}g'):
      if (
          el.get('class') == 'node'
          and el.get('data-psyre-kind') == 'static_stream'
      ):
        checked += 1
        self.assertIsNone(el.find(f'{_SVG_NS}path'))
        self.assertIsNone(el.find(f'{_SVG_NS}polygon'))
    self.assertGreater(checked, 0)
    # Resettable `static_stream` node (`Stream.once(2)` inside `state('S0')`)
    # renders as a single-bordered white rectangle with `u(v)*` in the upper
    # right and the node label aligned center-left.
    self.assertIn('op=static_stream', svg)
    static_nodes = [
        el
        for el in root.iter(f'{_SVG_NS}g')
        if el.get('class') == 'node'
        and el.get('data-psyre-kind') == 'static_stream_node'
    ]
    self.assertLen(static_nodes, 1)
    polys = static_nodes[0].findall(f'.//{_SVG_NS}polygon')
    self.assertLen(polys, 1)
    self.assertEqual(polys[0].get('data-psyre-shape'), 'static-stream-rect')
    self.assertEqual(polys[0].get('fill'), '#FFFFFF')
    badges = [
        t
        for t in static_nodes[0].findall(f'.//{_SVG_NS}text')
        if t.get('class') == 'psyre-static-badge'
    ]
    self.assertLen(badges, 1)
    self.assertEqual(''.join(badges[0].itertext()), 'u(v)*')
    self.assertEqual(badges[0].get('text-anchor'), 'end')
    labels = [
        t
        for t in static_nodes[0].findall(f'.//{_SVG_NS}text')
        if t.get('class') not in ('psyre-static-badge', 'psyre-port-pin')
    ]
    self.assertLen(labels, 1)
    self.assertEqual(labels[0].get('text-anchor'), 'start')
    # Expanded & collapsed aggregate nodes use light pink fills.
    self.assertIn('#fdf2f8', svg.lower())
    collapsed_svg = visualize.render_svg(g, collapse_automata=True)
    self.assertIn('#fce7f3', collapsed_svg.lower())
    # Multi-line `static_stream_node` keeps distinct label line baselines, and
    # causality-cycle red fill (`#FEE2E2`) is preserved rather than overwritten.
    def multiline_static_prog():
      with reset(Stream([False, True])):
        return Stream([1, 2], name='line_one\nline_two')

    ml_root = ET.fromstring(
        visualize.render_svg(build_graph(multiline_static_prog))
    )
    ml_nodes = [
        el
        for el in ml_root.iter(f'{_SVG_NS}g')
        if el.get('data-psyre-kind') == 'static_stream_node'
    ]
    self.assertLen(ml_nodes, 1)
    ml_ys = [
        float(t.get('y'))
        for t in ml_nodes[0].findall(f'.//{_SVG_NS}text')
        if t.get('class') not in ('psyre-static-badge', 'psyre-port-pin')
    ]
    self.assertLen(ml_ys, 2)
    self.assertNotEqual(ml_ys[0], ml_ys[1])

    def cyclic_static_prog():
      s: Stream
      with reset(lambda: s):
        s = Stream([True, False], name='WEIGHT_MASK_SCHEDULE')
      return s

    cyc_root = ET.fromstring(
        visualize.render_svg(build_graph(cyclic_static_prog, optimize=False))
    )
    cyc_nodes = [
        el
        for el in cyc_root.iter(f'{_SVG_NS}g')
        if el.get('data-psyre-kind') == 'static_stream_node'
    ]
    self.assertLen(cyc_nodes, 1)
    self.assertEqual(
        cyc_nodes[0].find(f'.//{_SVG_NS}polygon').get('fill'), '#FEE2E2'
    )
    # Large symbolic repetition (`Stream.once(10**8)`) formats compactly in DOT.
    big_dot = visualize.build_pydot(
        build_graph(lambda: Stream.once(10**8))
    ).to_string()
    self.assertIn(str(10**8), big_dot)

  def test_stream_sum_renders_multi_port_node_and_lazy_gzip_views(self):
    def prog():
      a = Stream([1, 2, 3], name='a')
      b = Stream([4, 5, 6], name='b')
      c = Stream([7, 8, 9], name='c')
      return {'total': Stream.sum(a, b, c, name='total')}

    g = build_graph(prog)
    dot_src = visualize.build_pydot(g).to_string()
    self.assertIn('PORT="in2"', dot_src)
    svg = visualize.render_svg(g)
    self.assertIn('<svg', svg)

    # Verify lazy gzip-compressed view packaging when total raw SVG exceeds
    # `_LAZY_GZIP_THRESHOLD_BYTES`: only initial view is inline in DOM and
    # every remaining view decodes cleanly via gzip+base64.
    big_svg = svg.replace('</svg>', f'<desc>{"x" * 160_000}</desc></svg>')
    bundle = gui.SchematicBundle(
        views={
            '': gui.SchematicView(raw_svg=svg, dot_src=dot_src),
            'box': gui.SchematicView(raw_svg=big_svg, dot_src=dot_src),
            'box|box/sub': gui.SchematicView(raw_svg=big_svg, dot_src=dot_src),
        },
        initial_view_key='',
        fsm_prefixes=('box', 'box/sub'),
        title='lazy_gzip_test',
        node_count=len(g.nodes),
    )
    html_out = gui.render_bundle_html(bundle)
    self.assertEqual(html_out.count('class="psyre-viz-view'), 1)
    match_gz = re.search(r'const gzViews = (\{.*?\});', html_out)
    self.assertIsNotNone(match_gz)
    gz_map = json.loads(match_gz.group(1))
    self.assertEqual(set(gz_map.keys()), {'box', 'box|box/sub'})
    for b64_payload in gz_map.values():
      decoded = gzip.decompress(base64.b64decode(b64_payload)).decode('utf-8')
      self.assertIn('<svg', decoded)
      self.assertIn('</svg>', decoded)

  def test_dot_preserves_lowered_when_unique_activity_and_fsm_clusters(self):
    # 1. Nested match() under reset(): every edge endpoint `n_X` must have a
    #    matching node declaration (no dropped live `when` ghost ovals).
    def nested_match_with_reset():
      r = Stream([False, True, False, False], name='r')
      c1 = Stream([True, True, False, True], name='c1')
      c2 = Stream([1, 2, 1, 1], name='c2')
      with reset(r):
        with match(c1) as m1:
          with case(True):
            with match(c2) as m2:
              with case(1):
                m2.y = counter(0)
              with default():
                m2.y = 0
            m1.out = m2.y
          with case(False):
            m1.out = 0
      return m1.out

    g_nested = build_graph(nested_match_with_reset, optimize=False)
    dot_nested = visualize.build_pydot(g_nested).to_string()
    declared = set(re.findall(r'\bn_(\d+)\s*\[', dot_nested))
    referenced = set(re.findall(r'\bn_(\d+)(?::|\s*->)', dot_nested))
    self.assertTrue(referenced.issubset(declared), referenced - declared)

    # 2. Punctuation-stripped operators (`== 1` vs `!= 1`) must not collide
    #    into a single activity cluster or duplicate DOM ID.
    def match_case_vs_default():
      sel = Stream([1, 2, 1, 2], name='sel')
      with match(sel) as m:
        with case(1):
          m.o = counter(0) + 1
        with default():
          m.o = counter(10) + 2
      return m.o

    dot_act = visualize.build_pydot(
        build_graph(match_case_vs_default)
    ).to_string()
    self.assertIn('sel == 1', dot_act)
    self.assertIn('sel != 1', dot_act)
    act_names = re.findall(r'subgraph\s+(cluster_act_\S+)', dot_act)
    self.assertLen(act_names, 2)
    self.assertLen(set(act_names), 2)
    act_ids = re.findall(r'id="(psyre_act_cluster_[^"]+)"', dot_act)
    self.assertLen(act_ids, 2)
    self.assertLen(set(act_ids), 2)

    # 3. Subgraph with divergent equal-depth subclocks computes longest common
    #    prefix so the FSM/node cluster appears once, not duplicated.
    @psyre_node('grp')
    def divergent_box(w1: Stream, w2: Stream):
      return w1 + 10, w2 + 20

    def divergent_prog():
      c1 = Stream([True, False, True], name='c1')
      c2 = Stream([False, True, False], name='c2')
      x = Stream([1, 2, 3], name='x')
      return divergent_box(when(c1, x), when(c2, x))

    dot_div = visualize.build_pydot(build_graph(divergent_prog)).to_string()
    fsm_clusters = re.findall(r'subgraph\s+(cluster_fsm_0_\S+)', dot_div)
    self.assertLen(fsm_clusters, 1)
    fsm_ids = re.findall(r'id="(psyre_fsm_cluster_0)"', dot_div)
    self.assertLen(fsm_ids, 1)

    # 4. Non-NamedTuple tuple subclass output, `abs(Stream)`, and missing
    #    `initial_view_key` fallback in `gui.build_visualization`.
    class SubTuple(tuple):
      pass

    def subtuple_abs():
      return SubTuple((abs(Stream([-1, 2], name='x')),))

    svg_sub = visualize.render_svg(build_graph(subtuple_abs))
    self.assertIn('<svg', svg_sub)
    self.assertIn('|·|', svg_sub)
    view_only = gui.SchematicBundle(
        views={'only': gui.SchematicView(raw_svg=svg_sub, dot_src='digraph{}')},
        initial_view_key='missing',
        node_count=1,
    )
    self.assertIn('<svg', gui.build_visualization(view_only).svg)

    # 5. Inline HTML `<script>` JSON payloads escape `</script>` and `<!--`.
    evil_prefix = 'fsm</script><script>alert(1)</script><!--'
    evil_bundle = gui.SchematicBundle(
        views={
            evil_prefix: gui.SchematicView(
                raw_svg=svg_sub, dot_src='digraph{}'
            )
        },
        fsm_prefixes=(evil_prefix,),
        initial_view_key=evil_prefix,
        node_count=1,
    )
    html_out = gui.render_bundle_html(evil_bundle)
    self.assertNotIn('</script><script>', html_out)
    self.assertNotIn('<!--', html_out)
    self.assertIn('\\u003c/script\\u003e', html_out)

  def test_user_operators_colliding_with_builtin_names(self):
    # User operators colliding with builtin names (`merge`, `when`, `fby`,
    # `ifthenelse`, `prefix_sum`, `buffer`, `counter`) render as ordinary
    # combinational boxes rather than builtin schematic shapes/glyphs.
    @psyre_comb
    def merge(a, b):  # pylint: disable=redefined-outer-name
      return a + b

    @psyre_comb
    def when(a, b):  # pylint: disable=redefined-outer-name
      return a + b

    @psyre_comb
    def fby(a, b):  # pylint: disable=redefined-outer-name
      return a + b

    @psyre_comb
    def ifthenelse(a, b, c):  # pylint: disable=redefined-outer-name
      return a + b + c

    @psyre_comb
    def prefix_sum(a):
      return a

    @psyre_comb
    def buffer(a):
      return a

    @psyre_comb
    def counter(a):  # pylint: disable=redefined-outer-name
      return a

    def user_named_prog():
      s = Stream([1, 2], name='s')
      return (
          merge(s, s)
          + when(s, s)
          + fby(s, s)
          + ifthenelse(s, s, s)
          + prefix_sum(s)
          + buffer(s)
          + counter(s)
      )

    user_svg = visualize.render_svg(build_graph(user_named_prog))
    self.assertIn('<svg', user_svg)
    self.assertNotIn('delayed_next', user_svg)
    self.assertNotIn('>Σ<', user_svg)
    self.assertNotIn('data-psyre-kind="counter"', user_svg)
    self.assertNotIn('data-psyre-kind="fifo"', user_svg)

  def test_viewbox_contains_expanded_fby_square_and_validation_guards(self):
    # Expanded `fby` square with a long name must remain inside the SVG viewBox.
    def wide_fby_prog():
      x = Stream([1, 2, 3], name='x')
      return fby(0, x, name='very_long_state_register_name')

    svg = visualize.render_svg(build_graph(wide_fby_prog))
    root = ET.fromstring(svg)
    vx, vy, vw, vh = (float(v) for v in root.get('viewBox', '').split())
    graph_g = root.find(f'{_SVG_NS}g')
    self.assertIsNotNone(graph_g)
    m_tr = re.search(
        r'translate\(\s*(-?\d+(?:\.\d+)?)[,\s]+(-?\d+(?:\.\d+)?)\s*\)',
        graph_g.get('transform', ''),
    )
    self.assertIsNotNone(m_tr)
    gx, gy = float(m_tr.group(1)), float(m_tr.group(2))
    found_square = False
    for poly in root.iter(f'{_SVG_NS}polygon'):
      if poly.get('data-psyre-shape') == 'fby-square':
        found_square = True
        for pair in poly.get('points', '').split():
          px, py = (float(c) for c in pair.split(','))
          self.assertGreaterEqual(px + gx, vx)
          self.assertLessEqual(px + gx, vx + vw)
          self.assertGreaterEqual(py + gy, vy)
          self.assertLessEqual(py + gy, vy + vh)
    self.assertTrue(found_square)

    # Actionable errors on missing dot binary or invalid SVG output.
    g_small = build_graph(lambda: counter(0))
    with self.assertRaisesRegex(FileNotFoundError, 'Install Graphviz'):
      visualize.render_svg(g_small, dot_prog='__nonexistent_dot_bin__')

    empty_proc = subprocess.CompletedProcess(
        ['dot'], 0, stdout=b'', stderr=b''
    )
    with mock.patch.object(
        visualize.subprocess, 'run', return_value=empty_proc
    ):
      with self.assertRaisesRegex(RuntimeError, 'missing <svg>'):
        visualize._run_dot_svg('digraph{}', 'dot')  # pylint: disable=protected-access

    # Non-zero exit code with valid SVG logs a warning instead of crashing.
    warn_proc = subprocess.CompletedProcess(
        ['dot'], 1, stdout=svg.encode('utf-8'), stderr=b'font warning'
    )
    with mock.patch.object(
        visualize.subprocess, 'run', return_value=warn_proc
    ):
      with self.assertLogs(logger, level='WARNING') as logs:
        out_svg = visualize._run_dot_svg('digraph{}', 'dot')  # pylint: disable=protected-access
      self.assertIn('<svg', out_svg)
      self.assertTrue(any('font warning' in m for m in logs.output))

    # Reject non-positive or non-int height_px.
    for bad_h, exc in ((0, ValueError), (-50, ValueError), (True, TypeError)):
      with self.assertRaises(exc):
        gui.SchematicBundle(
            views={'': gui.SchematicView(raw_svg=svg, dot_src='digraph{}')},
            height_px=bad_h,  # type: ignore[arg-type]
        )

    # Reject unknown expanded_automata prefix and materialize valid combos.
    def two_fsms():
      def mk(name):
        with automaton(init='A', name=name) as fsm:
          with state('A'):
            until(Stream.once(0), 'B')
            fsm.y = 1
          with state('B'):
            fsm.y = 2
        return fsm.y
      return tuple(mk(f'm{i}') for i in range(5))

    g_fsms = build_graph(two_fsms)
    with self.assertRaisesRegex(ValueError, 'Unknown expanded_automata'):
      visualize.build_pydot(g_fsms, expanded_automata=['typo'])
    with self.assertRaisesRegex(ValueError, 'Unknown expanded_automata'):
      visualize.visualize_graph(g_fsms, expanded_automata=['typo'])
    viz_pair = visualize.visualize_graph(
        g_fsms, expanded_automata=['m0', 'm2']
    )
    self.assertIn('⊟ m0', viz_pair.dot)
    self.assertIn('⊟ m2', viz_pair.dot)
    self.assertIn('⊞ m1', viz_pair.dot)

  def test_prefixes_pipe_keys_trapezoid_tips_cluster_paths_and_html_export(
      self,
  ):
    # 1. `_node_automaton_prefix` reads `node.prefixes`, not `node.name` '/'.
    def slash_and_unnamed_prog():
      x = Stream([1, 2, 3], name='x')
      top_slash = fby(0, x, name='foo/bar')
      with automaton(init='A', name='a|b') as fsm:
        with state('A'):
          until(Stream.once(0), 'B')
          fsm.y = fby(0, x, name='')
        with state('B'):
          fsm.y = 1
      return {'top': top_slash, 'y': fsm.y}

    g_pfx = build_graph(slash_and_unnamed_prog, optimize=False)
    dot_pfx = visualize.build_pydot(g_pfx, collapse_automata=True).to_string()
    self.assertNotIn('⊞ foo', dot_pfx)
    self.assertNotIn('⊟ foo', dot_pfx)
    self.assertIn('⊞ a|b', dot_pfx)
    # Unnamed `fby` inside `a|b` must be hidden inside the collapsed box.
    fby_in_fsm = [
        n for n in g_pfx.nodes if n.op == 'fby' and n.prefixes and not n.name
    ]
    self.assertLen(fby_in_fsm, 1)
    self.assertNotIn(f'n_{fby_in_fsm[0].id} [', dot_pfx)

    # 2. `'|'` in automaton name escapes to `%7C`, avoiding key collision with
    #    distinct `'a'` and `'b'` automata, and `save_html` includes UTF-8 meta.
    viz = visualize.visualize_graph(g_pfx, title='pipe_test')
    self.assertIn('a%7Cb', viz.html)
    self.assertIn('rawTarget.closest("g.edge")', viz.html)
    self.assertNotIn('<!DOCTYPE html>', viz._repr_html_())  # pylint: disable=protected-access
    saved_path = viz.save_html()
    with open(saved_path, encoding='utf-8') as f:
      saved_html = f.read()
    self.assertTrue(saved_html.startswith('<!DOCTYPE html>\n<meta charset='))

    # 3. LR `when`/`whennot` trapezoid selector arrow tip lands on the slanted
    #    top midpoint `0.5*(pts[0].y + pts[1].y)` (not `min(ys)`).
    def trap_prog():
      x = Stream([1, 2, 3], name='x')
      w = when(Stream([True, False], name='sel_w'), x)
      wn = when(Stream([True, False], name='sel_wn'), x, negated=True)
      return {'w': w, 'wn': wn}

    svg_trap = visualize.render_svg(build_graph(trap_prog), rankdir='LR')
    root_trap = ET.fromstring(svg_trap)
    nodes_by_key = {
        g.get('data-psyre-key', ''): g
        for g in root_trap.iter(f'{_SVG_NS}g')
        if g.get('class') == 'node'
    }
    checked_tips = 0
    for edge_g in root_trap.iter(f'{_SVG_NS}g'):
      if (
          edge_g.get('class') != 'edge'
          or edge_g.get('data-psyre-dst-port') != 'n'
      ):
        continue
      dst_g = nodes_by_key.get(edge_g.get('data-psyre-dst', ''))
      if dst_g is None or dst_g.get('data-psyre-kind') not in (
          'when',
          'whennot',
      ):
        continue
      dst_poly = dst_g.find(f'.//{_SVG_NS}polygon')
      edge_poly = edge_g.find(f'.//{_SVG_NS}polygon')
      self.assertIsNotNone(dst_poly)
      self.assertIsNotNone(edge_poly)
      dpts = [
          tuple(float(v) for v in p.split(','))
          for p in dst_poly.get('points', '').split()
      ]
      epts = [
          tuple(float(v) for v in p.split(','))
          for p in edge_poly.get('points', '').split()
      ]
      expected_top = 0.5 * (dpts[0][1] + dpts[1][1])
      if dst_g.get('data-psyre-kind') == 'whennot':
        expected_top -= 6.4
      # Arrow tip is the middle vertex (`epts[1]`) of the 4-point arrowhead.
      self.assertAlmostEqual(epts[1][1], expected_top, places=1)
      checked_tips += 1
    self.assertEqual(checked_tips, 2)

    # 4. Rounded `<path>` clusters widen leftward for long inline labels.
    synthetic_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">'
        '<g id="graph0" class="graph" transform="translate(0 100)">'
        '<polygon points="0,0 200,0 200,-100 0,-100"/>'
        '<g id="clust1" class="cluster">'
        '<path d="M52,-90 L188,-90 C194,-90 200,-84 200,-78 '
        'L200,-22 C200,-16 194,-10 188,-10 L52,-10 C46,-10 40,-16 40,-22 '
        'L40,-78 C40,-84 46,-90 52,-90"/>'
        '<g id="psyre_n_1" class="node"><title>n_1</title>'
        '<polygon points="50,-60 90,-60 90,-40 50,-40"/></g>'
        '<g id="psyre_c_1" class="node"><title>c_1</title>'
        '<text x="70" y="-75">very_long_inline_stream_label</text></g>'
        '<g id="psyre_e_1" class="edge"><title>c_1-&gt;n_1:n</title>'
        '<path d="M70,-70 L70,-60"/>'
        '<polygon points="67,-65 70,-60 73,-65 67,-65"/></g>'
        '</g></g></svg>'
    )
    post_root = ET.fromstring(
        gui.render_view_svg(
            gui.SchematicView(
                raw_svg=synthetic_svg,
                dot_src='digraph{}',
                static_edge_to_node={'psyre_e_1': 'psyre_c_1'},
            )
        )
    )
    coord_re = re.compile(r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)')
    post_min_xs = [
        min(float(x) for x, _ in coord_re.findall(p.get('d', '')))
        for g in post_root.iter(f'{_SVG_NS}g')
        if g.get('class') == 'cluster'
        and (p := g.find(f'{_SVG_NS}path')) is not None
    ]
    self.assertLen(post_min_xs, 1)
    self.assertLess(post_min_xs[0], 40.0)

  def test_chord_aligned_ports_and_spline_modes(self):
    def mutual_with_reset_prog():
      r = fby(False, lambda: ~r, name='rst')
      with reset(r):
        x = fby(0, lambda: y + 1, name='x')
        y = fby(10, lambda: x + 2, name='y')
      return {'x': x, 'y': y}

    g = build_graph(mutual_with_reset_prog)
    dot_src = visualize.build_pydot(g, collapse_automata=False).to_string()
    self.assertIn('splines=true', dot_src)
    self.assertIn('outputorder=edgesfirst', dot_src)
    # Forward non-gate sources omit forced `:e` tail compass, while `dir="back"`
    # edges pin their source (`rhs`) to `:e` and keep a plain destination `lhs`.
    gate_keys = {f'n_{n.id}' for n in g.nodes if n.op == '__invert__'}
    edge_lines = [line.strip() for line in dot_src.splitlines() if '->' in line]
    for line in edge_lines:
      lhs = line.split('->', 1)[0].strip()
      if 'dir="back"' in line:
        rhs = line.split('->', 1)[1].split('[', 1)[0].strip()
        self.assertNotIn(':', lhs, f'Expected plain dst on back-edge: {line}')
        self.assertTrue(
            rhs.endswith(':e'), f'Expected :e on back-edge src: {line}'
        )
      elif lhs.split(':', 1)[0] in gate_keys or 'style="dashed"' in line:
        self.assertTrue(lhs.endswith(':e'), f'Expected :e on src: {line}')
      else:
        self.assertNotIn(
            ':e', lhs, f'Unexpected forced :e tail compass: {line}'
        )
      if 'xlabel="rst"' in line:
        self.assertIn('constraint=false', line)
        rhs = line.split('->', 1)[1].split('[', 1)[0].strip()
        self.assertIn(':in', rhs, f'Expected left port on fwd reset: {line}')

    # Validate spline mode mapping, error checking, and quadratic `Q` fillets.
    with self.assertRaisesRegex(ValueError, 'splines must be one of'):
      visualize.build_pydot(g, splines='bogus')  # type: ignore[arg-type]

    for mode, expected_dot in (
        ('spline', 'splines=true'),
        ('rounded', 'splines=polyline'),
        ('polyline', 'splines=polyline'),
        ('curved', 'splines=curved'),
        ('ortho', 'splines=ortho'),
        ('line', 'splines=line'),
    ):
      mode_dot = visualize.build_pydot(g, splines=mode).to_string()
      self.assertIn(expected_dot, mode_dot)

    rounded_svg = visualize.render_svg(
        g, splines='rounded', collapse_automata=False
    )
    rounded_root = ET.fromstring(rounded_svg)
    edge_ds = [
        p.get('d', '')
        for el in rounded_root.iter(f'{_SVG_NS}g')
        if el.get('class') == 'edge'
        and (p := el.find(f'.//{_SVG_NS}path')) is not None
    ]
    self.assertNotEmpty(edge_ds)
    self.assertTrue(all('C' not in d for d in edge_ds))

    # Multi-segment collinear cubic polyline converts cleanly to M/L/Q fillets,
    # while genuinely curved cubic paths are preserved verbatim.
    poly_d = (
        'M0,0 C0,0 40,0 40,0 C40,0 40,40 40,40 C40,40 80,40 80,40'
    )
    filleted = gui._round_polyline_path(poly_d)  # pylint: disable=protected-access
    self.assertIn('Q40.00,0.00', filleted)
    self.assertIn('Q40.00,40.00', filleted)
    self.assertNotIn('C', filleted)

    curved_d = 'M0,0 C10,30 30,30 40,0'
    self.assertEqual(
        gui._round_polyline_path(curved_d), curved_d  # pylint: disable=protected-access
    )

  def _assert_constrained_acyclic(self, dot_src: str) -> None:
    dag = visualize._ReachDAG()  # pylint: disable=protected-access
    for line in dot_src.splitlines():
      if '->' not in line or 'constraint=false' in line:
        continue
      lhs, rest = line.split('->', 1)
      src = lhs.strip().split(':', 1)[0]
      dst = rest.split('[', 1)[0].strip().split(':', 1)[0]
      if src != dst:
        self.assertFalse(
            dag.can_reach(dst, src),
            f'Constrained cycle involving {src} -> {dst} in DOT:\n{dot_src}',
        )
        dag.add_edge(src, dst)

  def test_collapsed_box_back_edges_respect_all_forward_edges(self):

    # 1. Combinational visible forward path `src -> mid -> box` (with feedback).
    def visible_mid_prog():
      @psyre_node('box')
      def make_box():
        early = fby(0, lambda: src, name='early')
        late = fby(0, lambda: mid + 10, name='late')
        return early + late

      out = make_box()
      src = out + 1
      mid = src + 2
      return {'out': out}

    # 2. Forward delayed visible path `src -> fwd_fby -> box` (with feedback).
    def forward_fby_mid_prog():
      @psyre_node('box')
      def make_box():
        early = fby(0, lambda: src, name='early')
        late = fby(0, lambda: fwd + 10, name='late')
        return early + late

      out = make_box()
      src = out + 1
      fwd = fby(0, src, name='fwd')
      return {'out': out}

    # 3. Forward path through a later collapsed box `src -> box_b -> box_a`.
    def later_box_prog():
      @psyre_node('box_a')
      def make_box_a():
        early = fby(0, lambda: src, name='early')
        late = fby(0, lambda: b_out + 10, name='late')
        return early + late

      @psyre_node('box_b')
      def make_box_b(x):
        return x + 2

      out = make_box_a()
      src = out + 1
      b_out = make_box_b(src)
      return {'out': out}

    # 0. Acyclic forward-thunk diamond must not be misclassified as a back-edge.
    def acyclic_forward_thunk_prog():
      inp = Stream([1, 2, 3], name='inp')

      @psyre_node('box')
      def make_box():
        early = fby(0, lambda: src, name='early')
        late = fby(0, lambda: mid + 10, name='late')
        return early + late

      out = make_box()
      src = inp + 1
      mid = src + 2
      return {'out': out}

    g_acyc = build_graph(acyclic_forward_thunk_prog, optimize=False)
    dot_acyc = visualize.build_pydot(g_acyc, collapse_automata=True).to_string()
    self._assert_constrained_acyclic(dot_acyc)
    self.assertEmpty([
        line for line in dot_acyc.splitlines()
        if '#7C3AED' in line and 'dashed' in line
    ])

    for label, prog in (
        ('visible_mid', visible_mid_prog),
        ('forward_fby_mid', forward_fby_mid_prog),
        ('later_collapsed_box', later_box_prog),
    ):
      with self.subTest(case=label):
        g = build_graph(prog, optimize=False)
        dot_src = visualize.build_pydot(g, collapse_automata=True).to_string()
        self._assert_constrained_acyclic(dot_src)
        dashed = [
            line.strip()
            for line in dot_src.splitlines()
            if '#7C3AED' in line and 'dashed' in line
        ]
        self.assertLen(dashed, 2)
        for line in dashed:
          self.assertIn('dir="back"', line)
        if label == 'forward_fby_mid':
          fwd_node = next(n for n in g.nodes if n.name == 'fwd')
          fwd_edges = [
              l.strip()
              for l in dot_src.splitlines()
              if f'psyre_e_{fwd_node.id}_p1' in l
          ]
          self.assertLen(fwd_edges, 1)
          self.assertIn('style="solid"', fwd_edges[0])
          self.assertIn('constraint=true', fwd_edges[0])
          self.assertNotIn('dir="back"', fwd_edges[0])

    # 4. True feedback loop `box -> ext -> box` still reverses (`dir="back"`).
    def true_feedback_prog():
      @psyre_node('box')
      def make_box():
        return fby(0, lambda: ext, name='early')

      out = make_box()
      ext = out + 1
      return {'out': ext}

    g_fb = build_graph(true_feedback_prog, optimize=False)
    dot_fb = visualize.build_pydot(g_fb, collapse_automata=True).to_string()
    self._assert_constrained_acyclic(dot_fb)
    self._assert_back_edges(dot_fb, 1)
    back_line = next(
        l.strip()
        for l in dot_fb.splitlines()
        if '#7C3AED' in l and 'dashed' in l
    )
    self.assertTrue(back_line.startswith('fsm_box_0 -> n_'), back_line)

  def test_current_double_border_glyph_and_constrained_forward_reset_edge(self):
    def cur_prog():
      cond = Stream([True, False, True], name='cond')
      vals = Stream([10, 20, 30], name='vals')
      return {'cur': current(cond, vals, default=0, name='latched')}

    gc = build_graph(cur_prog)
    dot_lr = visualize.build_pydot(gc, rankdir='LR').to_string()
    self.assertIn(gui.STYLE_MUX[0], dot_lr)
    self.assertIn(':n', dot_lr)
    viz_lr = visualize.visualize_graph(gc, rankdir='LR')
    self.assertIn('data-psyre-shape="current-trapezoid"', viz_lr.svg)
    self.assertIn('class="psyre-current-inner"', viz_lr.svg)
    self.assertIn('border:3px double', viz_lr.html)
    dot_tb = visualize.build_pydot(gc, rankdir='TB').to_string()
    self.assertIn('shape=invtrapezium', dot_tb)
    self.assertIn('peripheries=2', dot_tb)
    svg_tb = visualize.render_svg(gc, rankdir='TB')
    self.assertIn('data-psyre-shape="current-trapezoid"', svg_tb)

    def anchored_match_prog():
      c = Stream([True, False, True], name='c')
      x = Stream([1, 2, 3], name='x')
      xc = when(c, x, name='xc')
      with match(c) as m:
        with case(True):
          m.out = psyre_prefix_sum(xc, start=0, name='acc')
        with case(False):
          m.out = 0
      return {'out': m.out}

    ga = build_graph(anchored_match_prog)
    acc = next(n for n in ga.nodes if n.name == 'acc')
    rst_prod = ga.producer(acc.resets[0])
    assert rst_prod is not None
    dot_a = visualize.build_pydot(ga, rankdir='LR').to_string()
    rst_lines = [
        l.strip()
        for l in dot_a.splitlines()
        if f'psyre_e_{acc.id}_rst0' in l
    ]
    self.assertLen(rst_lines, 1)
    self.assertIn('constraint=false', rst_lines[0])
    self.assertIn(f'n_{acc.id}:in', rst_lines[0])

    svg_a = visualize.render_svg(ga, rankdir='LR')
    root_a = ET.fromstring(svg_a)
    rst_g = next(
        el
        for el in root_a.iter(f'{_SVG_NS}g')
        if el.get('id') == f'psyre_n_{rst_prod.id}'
    )
    rst_poly = rst_g.find(f'.//{_SVG_NS}polygon')
    assert rst_poly is not None
    rst_xs = [
        float(pair.split(',')[0])
        for pair in rst_poly.get('points', '').split()
    ]
    edge_g = next(
        el
        for el in root_a.iter(f'{_SVG_NS}g')
        if el.get('id') == f'psyre_e_{acc.id}_rst0'
    )
    edge_path = edge_g.find(f'.//{_SVG_NS}path')
    assert edge_path is not None
    first_coord = re.search(
        r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)', edge_path.get('d', '')
    )
    assert first_coord is not None
    self.assertGreaterEqual(float(first_coord.group(1)), max(rst_xs) - 3.0)

  def test_slash_prefixes_tb_rankdir_and_accessible_gui_controls(self):
    def slash_prog():
      @psyre_node('/leading')
      def leading(x):
        return x + 1

      @psyre_node('a/b')
      def interior(x):
        return x + 2

      @psyre_node('a')
      def outer(x):
        @psyre_node('b')
        def inner(y):
          return y + 3

        return inner(x)

      s = Stream([1, 2, 3], name='s')
      return leading(s), interior(s), outer(s)

    g = build_graph(slash_prog, optimize=False)
    html_out = visualize.render_html(g, collapse_automata=True)
    self.assertIn('scope=/leading', html_out)
    self.assertIn('Expand all blocks', html_out)
    self.assertIn('tabindex="0"', html_out)
    self.assertIn('flex-wrap: wrap', html_out)
    svg_tb = visualize.render_svg(
        build_graph(
            lambda: whennot(Stream(False), Stream([1, 2])), optimize=False
        ),
        rankdir='TB',
    )
    self.assertIn('<svg', svg_tb)

  def test_counter_and_buffer_visualization(self):
    def prog():
      en = Stream([True, False, True], name='en')
      r = Stream([False, False, True], name='r')
      s = Stream([1, 2, 3], name='s')
      sat_cnt = counter(0, max_val=5, name='sat_cnt')
      with reset(r):
        mod_cnt = counter(0, tick=en, mod_val=4, name='mod_cnt')
      named_q = psyre_buffer(s, en, en, size=2, name='tx_fifo')
      anon_q = psyre_buffer(s, en, en)
      return sat_cnt, mod_cnt, named_q, anon_q

    g = build_graph(prog, optimize=False)
    for show_constants in (True, False):
      svg = visualize.render_svg(g, show_constants=show_constants)
      root = ET.fromstring(svg)
      kinds = [el.get('data-psyre-kind') for el in root.iter(f'{_SVG_NS}g')]
      self.assertEqual(kinds.count('counter'), 2)
      self.assertEqual(kinds.count('fifo'), 2)
      for name in ('sat_cnt', 'mod_cnt', 'tx_fifo'):
        self.assertIn(name, svg)
    for rankdir in ('LR', 'TB'):
      root = ET.fromstring(visualize.render_svg(g, rankdir=rankdir))
      frames = [
          el
          for el in root.iter(f'{_SVG_NS}polyline')
          if el.get('class') == 'psyre-fifo-frame'
      ]
      dividers = [
          el
          for el in root.iter(f'{_SVG_NS}line')
          if el.get('class') == 'psyre-fifo-divider'
      ]
      self.assertLen(frames, 2)
      self.assertLen(dividers, 6)
      pts = [
          tuple(map(float, pair.split(',')))
          for pair in frames[0].get('points', '').split()
      ]
      self.assertLen(pts, 4)
      if rankdir == 'LR':
        # Open on the left: start and end share min-x; dividers are vertical.
        self.assertAlmostEqual(pts[0][0], pts[3][0])
        self.assertLess(pts[0][0], pts[1][0])
        self.assertAlmostEqual(
            float(dividers[0].get('x1', '0')),
            float(dividers[0].get('x2', '1')),
        )
      else:
        # Open on the top: start and end share min-y; dividers are horizontal.
        self.assertAlmostEqual(pts[0][1], pts[3][1])
        self.assertLess(pts[0][1], pts[1][1])
        self.assertAlmostEqual(
            float(dividers[0].get('y1', '0')),
            float(dividers[0].get('y2', '1')),
        )
    self.assertIn('<svg', visualize.render_html(g))

  def test_render_without_pydot_and_fail_fast_build_pydot(self):
    g = build_graph(
        lambda: fby(0, Stream([1, 2], name='x') + 1), optimize=False
    )
    with mock.patch.dict(sys.modules, {'pydot': None}):
      self.assertIn('<svg', visualize.render_svg(g))
      self.assertIn('<svg', visualize.render_html(g))
      self.assertIn('<svg', visualize.visualize_graph(g).svg)
      with mock.patch.object(
          visualize, '_GraphVizContext', autospec=True
      ) as mock_ctx:
        with self.assertRaisesRegex(ModuleNotFoundError, r'psyre\[viz\]'):
          visualize.build_pydot(g)
        mock_ctx.assert_not_called()

  def test_2d_grid_alignment_and_vertical_routing(self):
    def mesh_prog():
      @psyre_node('mesh')
      def make_mesh():
        rows = []
        for i in range(3):
          row = []
          for j in range(3):

            @psyre_node(f'pe_{i}_{j}')
            def pe(w, n):
              return fby(0, w + n, name='acc')

            w = Stream([1, 2], name=f'r{i}') if j == 0 else row[j - 1]
            n = Stream([3, 4], name=f'c{j}') if i == 0 else rows[i - 1][j]
            row.append(pe(w, n))
          rows.append(row)
        return tuple(rows[-1])

      return make_mesh()

    g = build_graph(mesh_prog, optimize=False)
    for rankdir in ('LR', 'TB'):
      dot_src = visualize.build_pydot(
          g,
          rankdir=rankdir,
          collapse_automata=True,
          expanded_automata=('mesh',),
      ).to_string()
      self.assertIn('rank=same', dot_src)
      self.assertIn(':s -> ' if rankdir == 'LR' else ':e -> ', dot_src)
      svg = visualize.render_svg(
          g,
          rankdir=rankdir,
          collapse_automata=True,
          expanded_automata=('mesh',),
      )
      root = ET.fromstring(svg)
      centers: dict[tuple[int, int], tuple[float, float]] = {}
      for el in root.iter(f'{_SVG_NS}g'):
        box = el.get('data-psyre-fsm-box', '')
        m = re.fullmatch(r'mesh/pe_(\d+)_(\d+)', box)
        if not m:
          continue
        path = el.find(f'{_SVG_NS}path')
        assert path is not None
        pts = [
            (float(mx), float(my))
            for mx, my in re.findall(
                r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)', path.get('d', '')
            )
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        centers[(int(m.group(1)), int(m.group(2)))] = (
            0.5 * (min(xs) + max(xs)),
            0.5 * (min(ys) + max(ys)),
        )
      self.assertLen(centers, 9)
      for i in range(3):
        row_ys = [centers[(i, j)][1] for j in range(3)]
        self.assertAlmostEqual(min(row_ys), max(row_ys), delta=2.0)
        row_xs = [centers[(i, j)][0] for j in range(3)]
        self.assertEqual(row_xs, sorted(row_xs))
        self.assertGreater(row_xs[2], row_xs[0])
      for j in range(3):
        col_xs = [centers[(i, j)][0] for i in range(3)]
        self.assertAlmostEqual(min(col_xs), max(col_xs), delta=2.0)
        col_ys = [centers[(i, j)][1] for i in range(3)]
        self.assertEqual(col_ys, sorted(col_ys))
        self.assertGreater(col_ys[2], col_ys[0])

    # Also verify root-level (non-clustered) LR ordering (`row 0` at top).
    def root_mesh_prog():
      rows = []
      for i in range(2):
        row = []
        for j in range(2):
          w = Stream([1, 2], name=f'rw{i}') if j == 0 else row[j - 1]
          n = Stream([3, 4], name=f'cn{j}') if i == 0 else rows[i - 1][j]
          row.append(fby(0, w + n, name=f'cell_{i}_{j}'))
        rows.append(row)
      return tuple(rows[-1])

    g_root = build_graph(root_mesh_prog, optimize=False)
    svg_root = visualize.render_svg(g_root, rankdir='LR')
    root_el = ET.fromstring(svg_root)
    by_id = {el.get('id'): el for el in root_el.iter(f'{_SVG_NS}g')}
    y_by_rc = {}
    for node in g_root.nodes:
      m = re.fullmatch(r'cell_(\d+)_(\d+)', node.name)
      if m:
        txt = by_id[f'psyre_n_{node.id}'].find(f'.//{_SVG_NS}text')
        assert txt is not None
        y_by_rc[(int(m.group(1)), int(m.group(2)))] = float(txt.get('y', '0'))
    self.assertLess(y_by_rc[(0, 0)], y_by_rc[(1, 0)])
    self.assertAlmostEqual(y_by_rc[(0, 0)], y_by_rc[(0, 1)], delta=2.0)

  def test_svg_postprocessing_idempotence_anchors_and_path_guards(self):
    # Unsupported SVG path commands must be preserved verbatim, while
    # scientific-notation coordinates fillet cleanly.
    for raw_d in (
        'M0,0 H40 V40',
        'M0,0 A10,10 0 0,1 20,20',
        'M0,0 L40,0 L40,40 Z',
    ):
      self.assertEqual(
          gui._round_polyline_path(raw_d), raw_d  # pylint: disable=protected-access
      )
    self.assertIn(
        'Q40.00,0.00',
        gui._round_polyline_path('M0,0 L4e1,0 L4e1,4e1'),  # pylint: disable=protected-access
    )

    # Nested <svg:a> wrappers unwrap completely without dropping leaves.
    nested = ET.fromstring(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g><a><a><text>leaf</text></a></a></g></svg>'
    )
    gui._unwrap_svg_anchors(nested)  # pylint: disable=protected-access
    self.assertEmpty(list(nested.iter(f'{_SVG_NS}a')))
    self.assertEqual(nested.find(f'.//{_SVG_NS}text').text, 'leaf')

    # Multi-line buffer/counter labels stack <tspan>s inside viewBox, and a
    # second render_view_svg pass preserves data-psyre-{key,src,dst}.
    def multiline_prog():
      en = Stream([True, False], name='en')
      s = Stream([1, 2], name='s')
      q = psyre_buffer(s, en, en, size=2, name='line1\nline2')
      c = counter(0, tick=en, name='cnt_a\ncnt_b')
      return q, c

    g = build_graph(multiline_prog, optimize=False)
    svg_tb = visualize.render_svg(g, rankdir='TB')
    self.assertIn('<svg', svg_tb)
    opts = visualize._LayoutOptions(rankdir='LR')  # pylint: disable=protected-access
    prog = visualize._get_dot_binary()  # pylint: disable=protected-access
    view1 = visualize._build_schematic_view(g, opts, prog=prog)  # pylint: disable=protected-access
    svg1 = gui.render_view_svg(view1)
    view2 = gui.SchematicView(
        raw_svg=svg1,
        dot_src=view1.dot_src,
        rankdir=view1.rankdir,
        info_by_dom_id=view1.info_by_dom_id,
        net_by_dom_id=view1.net_by_dom_id,
    )
    svg2 = gui.render_view_svg(view2)
    r1, r2 = ET.fromstring(svg1), ET.fromstring(svg2)
    _, vy, _, _ = (float(v) for v in r1.get('viewBox', '0 0 0 0').split())
    graph_g = next(
        el for el in r1.iter(f'{_SVG_NS}g') if el.get('class') == 'graph'
    )
    tm = re.search(
        r'translate\(\s*-?[\d.]+\s+(-?[\d.]+)\s*\)',
        graph_g.get('transform', ''),
    )
    gy = float(tm.group(1)) if tm else 0.0
    tspan_texts = [el.text for el in r1.iter(f'{_SVG_NS}tspan') if el.text]
    for tok in ('line1', 'line2', 'cnt_a', 'cnt_b'):
      self.assertIn(tok, tspan_texts)
    for sp in r1.iter(f'{_SVG_NS}tspan'):
      if sp.text in ('line1', 'line2') and (sy := sp.get('y')):
        self.assertLessEqual(vy, float(sy) + gy)
    attrs = ('data-psyre-key', 'data-psyre-src', 'data-psyre-dst')
    snap1 = [
        tuple(el.get(a) for a in attrs)
        for el in r1.iter(f'{_SVG_NS}g')
        if any(el.get(a) for a in attrs)
    ]
    snap2 = [
        tuple(el.get(a) for a in attrs)
        for el in r2.iter(f'{_SVG_NS}g')
        if any(el.get(a) for a in attrs)
    ]
    self.assertNotEmpty(snap1)
    self.assertEqual(snap1, snap2)

  def test_2d_grid_reverse_flow_mixed_box_primitive_and_same_rank_back(self):
    # Reverse-flow grid (col 1 -> col 0) + same-rank delayed back-edge
    # (row 1 -> row 0) + primitive nodes sharing stem/coords with boxes.
    def rev_and_mixed_prog():
      seed = Stream([1, 2], name='seed')

      @psyre_node('cell_0_1')
      def b01(x):
        return x + 1

      @psyre_node('cell_1_1')
      def b11(x):
        return x + 2

      @psyre_node('cell_0_0')
      def b00(x):
        return fby(0, lambda: y10 + x, name='acc')

      @psyre_node('cell_1_0')
      def b10(x, top):
        return x + top

      y01 = b01(seed)
      y11 = b11(seed)
      y00 = b00(y01)
      y10 = b10(y11, y00)

      p00 = fby(0, seed, name='cell_0_0')
      p01 = fby(0, p00, name='cell_0_1')
      p10 = fby(0, seed + 3, name='cell_1_0')
      p11 = fby(0, p10 + p01, name='cell_1_1')
      return y00, y10, p11

    g = build_graph(rev_and_mixed_prog, optimize=False)
    dot_src = visualize.build_pydot(g, collapse_automata=True).to_string()
    self._assert_constrained_acyclic(dot_src)
    # Both the collapsed-box grid and the primitive-node grid emit rank=same.
    self.assertGreaterEqual(dot_src.count('rank=same'), 4)
    # Same-rank box back-edge uses compass routing with constraint=false.
    self.assertRegex(dot_src, r':n -> .*:s \[.*constraint=false')
    self.assertIn('<svg', visualize.render_svg(g, collapse_automata=True))

  def test_decoded_prefixes_pytree_output_and_large_graph_cycle_reset(self):
    class _Pair:

      def __init__(self, left, right):
        self.left = left
        self.right = right

    payload.register_pytree_node(
        _Pair,
        lambda p: ((p.left, p.right), None),
        lambda _, xs: _Pair(xs[0], xs[1]),
    )
    self.addCleanup(payload.unregister_pytree_node, _Pair)

    def prefix_pytree_prog():
      @psyre_node('/lead%seg')
      def scoped(x):
        return x + 1

      s = Stream([1, 2], name='s')
      return _Pair(scoped(s), s + 2)

    g = build_graph(prefix_pytree_prog, optimize=False)
    svg = visualize.render_svg(g, collapse_automata=True)
    self.assertIn('⊞ /lead%seg', svg)
    self.assertNotIn('⊞ %2F', svg)
    self.assertIn('data-psyre-fsm-box="%2Flead%25seg"', svg)
    self.assertIn('psyre_out_0', svg)
    self.assertIn('psyre_out_1', svg)

    # Causality cycle through a reset edge on a large graph must stay direct
    # (not routed via net-ref) and styled red with penwidth=2.0.
    def large_cycle_reset_prog():
      x = Stream([1, 2], name='x')
      cur = x
      for i in range(85):
        cur = cur + i
      with reset(lambda: cyc > 0):
        cyc = fby(0, x, name='cyc')
      return cur, cyc

    g_cyc = build_graph(large_cycle_reset_prog, optimize=False)
    with mock.patch.object(visualize, '_NET_REF_THRESHOLD', 80):
      dot_cyc = visualize.build_pydot(g_cyc).to_string()
    self.assertRegex(
        dot_cyc,
        r'xlabel="rst".*color="#DC2626"|color="#DC2626".*xlabel="rst"',
    )
    self.assertIn('penwidth=2.0', dot_cyc)
    self.assertNotIn('ref_85_rst0', dot_cyc)

  def test_large_hierarchical_mesh_stress_and_fast_dot_parity(self):
    def mesh_stress_prog():
      ctrl = Stream([True, False], name='ctrl')
      rst = Stream([False, False], name='rst')
      rows = []
      for i in range(4):
        row = []
        for j in range(4):

          @psyre_node(f'pe_{i}_{j}')
          def pe(w, n):
            with reset(rst):
              acc = fby(0, ifthenelse(ctrl, w + n, w), name='acc')
            return acc + 1

          w = Stream([1, 2], name=f'row_{i}') if j == 0 else row[j - 1]
          n = Stream([3, 4], name=f'col_{j}') if i == 0 else rows[i - 1][j]
          row.append(pe(w, n))
        rows.append(row)
      return tuple(rows[-1])

    g = build_graph(mesh_stress_prog, optimize=False)
    opts = visualize._LayoutOptions(collapse_automata=True)  # pylint: disable=protected-access
    ctx = visualize._GraphVizContext(g)  # pylint: disable=protected-access
    fast_dot = visualize._DotBuilder(  # pylint: disable=protected-access
        g, ctx, opts, use_pydot=False
    ).build().to_string()
    pydot_str = visualize.build_pydot(g, collapse_automata=True).to_string()
    id_re = re.compile(r'id="(psyre_[^"]+)"')
    self.assertEqual(
        set(id_re.findall(fast_dot)), set(id_re.findall(pydot_str))
    )

    bundle = visualize.build_bundle(
        g, title='Mesh4x4', height_px=480, collapse_automata=True
    )
    self.assertTrue(bundle.views[bundle.initial_view_key].dot_src)
    self.assertIn('pe_1_2', bundle.views)
    for k, view in bundle.views.items():
      if k != bundle.initial_view_key:
        self.assertEqual(view.dot_src, '')

    viz = gui.build_visualization(bundle)
    self.assertIn('.has-selection', viz.html)
    self.assertIn('WeakMap', viz.html)
    self.assertIn('requestAnimationFrame', viz.html)
    self.assertIn('"Escape"', viz.html)
    ET.fromstring(viz.svg)
    m = re.search(r'const gzViews = (\{.*?\});', viz.html)
    assert m is not None
    gz_map = json.loads(m.group(1))
    self.assertNotEmpty(gz_map)
    sample_svg = gzip.decompress(
        base64.b64decode(next(iter(gz_map.values())))
    ).decode('utf-8')
    ET.fromstring(sample_svg)

  def test_downstream_mask_tarjan_scc_cycles_backward_chain_and_laziness(self):
    def intersecting_cycles_and_chain():
      x = Stream([1, 2], name='x')
      a = fby(0, lambda: c, name='a')
      d = fby(0, lambda: b, name='d')
      b = (a + d) + x
      c = b + 1
      exit_a = a + 2
      exit_d = d + 3
      # Backward-ordered chain via forward thunks (`p0 -> p1 -> p2` created in
      # reverse order so consumers precede producers in `graph.nodes`).
      p2 = fby(0, lambda: p1, name='p2')
      p1 = fby(0, lambda: p0, name='p1')
      p0 = x + 10
      sink_only = x + 99
      return exit_a, exit_d, c, p2, sink_only

    g = build_graph(intersecting_cycles_and_chain, timing=Timing.SYNC)
    # pylint: disable=protected-access
    ctx = visualize._GraphVizContext(g)
    # Laziness: querying a leaf sink only caches that sink, not the full graph.
    sink_node = next(
        n for n in ctx.nodes if not ctx.consumers_by_sid.get(n.output.id)
    )
    self.assertEqual(
        ctx.downstream_mask((sink_node,)), ctx.nid_to_bit[sink_node.id]
    )
    self.assertLen(ctx._downstream_bits, 1)
    # Verify every node and multi-seed query matches direct BFS reachability.
    expected_by_nid: dict[int, int] = {}
    for node in ctx.nodes:
      expected = ctx.nid_to_bit[node.id]
      stack = [node]
      while stack:
        for cons in ctx.consumers_by_sid.get(stack.pop().output.id, ()):
          bit = ctx.nid_to_bit[cons.id]
          if not (expected & bit):
            expected |= bit
            stack.append(cons)
      expected_by_nid[node.id] = expected
      self.assertEqual(ctx.downstream_mask((node,)), expected)
    # Multi-seed query unions individual reachability bitmasks.
    self.assertEqual(
        ctx.downstream_mask((ctx.nodes[0], ctx.nodes[-1])),
        expected_by_nid[ctx.nodes[0].id] | expected_by_nid[ctx.nodes[-1].id],
    )
    # pylint: enable=protected-access

  def test_2d_grid_stable_ordering_under_adversarial_fanin_and_partial_expand(
      self,
  ):
    def adv_sys_prog():
      seed = Stream([1, 2], name='seed')
      rst = Stream([False, True], name='rst')

      @psyre_node('ctrl')
      def make_ctrl(s):
        mode = fby(True, lambda: ~mode, name='mode')
        load = fby(False, lambda: mode, name='load')
        # Emit row/col drives in reversed index order to stress BFS ranking.
        r_drv = [fby(i, s + (3 - i), name=f'rd_{i}') for i in range(4)]
        c_drv = [fby(j, s * (4 - j), name=f'cd_{j}') for j in range(4)]
        return mode, load, tuple(reversed(r_drv)), tuple(reversed(c_drv))

      mode, load, rev_rows, rev_cols = make_ctrl(seed)

      @psyre_node('mesh')
      def make_mesh():
        rows = []
        for i in range(4):
          row = []
          for j in range(4):

            @psyre_node(f'pe_{i}_{j}')
            def pe(w, n):
              with reset(rst):
                acc = fby(0, ifthenelse(mode, w + n, w), name='acc')
              return ifthenelse(load, acc, acc + n)

            w = rev_rows[3 - i] if j == 0 else row[j - 1]
            n = rev_cols[3 - j] if i == 0 else rows[i - 1][j]
            row.append(pe(w, n))
          rows.append(row)
        return tuple(rows[-1])

      return make_mesh()

    g = build_graph(adv_sys_prog, optimize=False)
    for rankdir in ('LR', 'TB'):
      for expanded, missing in (
          (('mesh',), set()),
          (('ctrl', 'mesh'), set()),
          (('mesh', 'mesh/pe_0_0'), {(0, 0)}),
      ):
        svg = visualize.render_svg(
            g,
            rankdir=rankdir,
            collapse_automata=True,
            expanded_automata=expanded,
        )
        root = ET.fromstring(svg)
        centers: dict[tuple[int, int], tuple[float, float]] = {}
        for el in root.iter(f'{_SVG_NS}g'):
          box = el.get('data-psyre-fsm-box', '')
          m = re.fullmatch(r'mesh/pe_(\d+)_(\d+)', box)
          if not m or not el.get('id', '').startswith('psyre_fsm_box_'):
            continue
          path = el.find(f'{_SVG_NS}path')
          assert path is not None
          pts = [
              (float(mx), float(my))
              for mx, my in re.findall(
                  r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)', path.get('d', '')
              )
          ]
          centers[(int(m.group(1)), int(m.group(2)))] = (
              0.5 * (min(p[0] for p in pts) + max(p[0] for p in pts)),
              0.5 * (min(p[1] for p in pts) + max(p[1] for p in pts)),
          )
        self.assertLen(centers, 16 - len(missing))
        for i in range(4):
          row_pts = [centers[(i, j)] for j in range(4) if (i, j) in centers]
          row_ys = [p[1] for p in row_pts]
          row_xs = [p[0] for p in row_pts]
          self.assertAlmostEqual(min(row_ys), max(row_ys), delta=2.0)
          self.assertEqual(row_xs, sorted(row_xs))
          self.assertGreater(row_xs[-1], row_xs[0])
        for j in range(4):
          col_pts = [centers[(i, j)] for i in range(4) if (i, j) in centers]
          col_xs = [p[0] for p in col_pts]
          col_ys = [p[1] for p in col_pts]
          self.assertAlmostEqual(min(col_xs), max(col_xs), delta=2.0)
          self.assertEqual(col_ys, sorted(col_ys))
          self.assertGreater(col_ys[-1], col_ys[0])

  def test_reset_edges_are_low_priority_and_rendered_after_primary_edges(self):
    def reset_order_prog():
      x = Stream([1, 2, 3], name='x')
      r = x > 1
      with reset(r):
        acc = psyre_prefix_sum(x, start=0, name='acc')
      return {'out': acc + x}

    g = build_graph(reset_order_prog)
    dot_lines = visualize.build_pydot(g, rankdir='LR').to_string().splitlines()
    edge_lines = [
        (idx, l.strip()) for idx, l in enumerate(dot_lines) if '->' in l
    ]
    rst_dot = [(idx, l) for idx, l in edge_lines if '_rst' in l]
    non_rst_dot = [(idx, l) for idx, l in edge_lines if '_rst' not in l]
    self.assertNotEmpty(rst_dot)
    self.assertNotEmpty(non_rst_dot)
    for _, line in rst_dot:
      self.assertIn('constraint=false', line)
      self.assertIn('xlabel="rst"', line)
    self.assertGreater(
        min(idx for idx, _ in rst_dot), max(idx for idx, _ in non_rst_dot)
    )

    root = ET.fromstring(visualize.render_svg(g, rankdir='LR'))
    graph_g = root.find(f'{_SVG_NS}g')
    assert graph_g is not None
    edge_ids: list[str] = []
    last_edge_pos = -1
    first_node_pos = len(graph_g)
    for pos, ch in enumerate(graph_g):
      cls = ch.get('class', '')
      if cls == 'edge':
        edge_ids.append(ch.get('id', ''))
        last_edge_pos = pos
      elif cls == 'node':
        first_node_pos = min(first_node_pos, pos)
    rst_svg = [i for i, eid in enumerate(edge_ids) if '_rst' in eid]
    non_rst_svg = [i for i, eid in enumerate(edge_ids) if '_rst' not in eid]
    self.assertGreater(min(rst_svg), max(non_rst_svg))
    self.assertLess(last_edge_pos, first_node_pos)

  def test_2d_grid_inline_static_and_broadcast_stubs_keep_layout_compact(self):
    def grid_stub_prog():
      seed = Stream([1, 2], name='seed')
      static_mode = Stream(True, name='mode')
      static_rst = Stream([False, True], name='dp_rst')

      @psyre_node('ctrl')
      def make_ctrl(s):
        bcast = fby(True, lambda: ~bcast, name='load_weights')
        r_drv = [fby(i, s + i, name=f'rd_{i}') for i in range(4)]
        c_drv = [fby(j, s * (j + 1), name=f'cd_{j}') for j in range(4)]
        return bcast, tuple(r_drv), tuple(c_drv)

      bcast, r_drv, c_drv = make_ctrl(seed)

      @psyre_node('mesh')
      def make_mesh():
        rows = []
        for i in range(4):
          row = []
          for j in range(4):

            @psyre_node(f'pe_{i}_{j}')
            def pe(w, n):
              with reset(static_rst):
                acc = fby(0, ifthenelse(static_mode, w + n, w), name='acc')
              return ifthenelse(bcast, acc, acc + n)

            w = r_drv[i] if j == 0 else row[j - 1]
            n = c_drv[j] if i == 0 else rows[i - 1][j]
            row.append(pe(w, n))
          rows.append(row)
        return tuple(rows[-1])

      @psyre_node('drain')
      def make_drain(outs):
        return sum(outs[1:], outs[0])

      return {'y': make_drain(make_mesh())}

    g = build_graph(grid_stub_prog, optimize=False)
    svg = visualize.render_svg(
        g, collapse_automata=True, expanded_automata=('mesh',)
    )
    root = ET.fromstring(svg)
    vb_parts = [float(v) for v in root.get('viewBox', '').split()]
    self.assertLen(vb_parts, 4)
    self.assertLess(vb_parts[3], 1500.0)

    pe_boxes: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    drain_y: tuple[float, float] | None = None
    stubs: list[tuple[float, float, str, str]] = []
    for el in root.iter(f'{_SVG_NS}g'):
      gid = el.get('id', '')
      if gid.startswith('psyre_fsm_box_'):
        path = el.find(f'{_SVG_NS}path')
        assert path is not None
        pts = [
            (float(mx), float(my))
            for mx, my in re.findall(
                r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)', path.get('d', '')
            )
        ]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        bname = el.get('data-psyre-fsm-box', '')
        if m := re.fullmatch(r'mesh/pe_(\d+)_(\d+)', bname):
          pe_boxes[(int(m.group(1)), int(m.group(2)))] = (
              min(xs), min(ys), max(xs), max(ys),
          )
        elif bname == 'drain':
          drain_y = (min(ys), max(ys))
      elif el.get('data-psyre-kind') == 'static_stream':
        tel = el.find(f'{_SVG_NS}text')
        if tel is not None:
          stubs.append((
              float(tel.get('x', '0')),
              float(tel.get('y', '0')),
              ''.join(tel.itertext()).strip(),
              el.get('data-psyre-net', ''),
          ))

    self.assertLen(pe_boxes, 16)
    assert drain_y is not None
    mesh_bottom = max(b[3] for b in pe_boxes.values())
    self.assertLess(drain_y[0] - mesh_bottom, 500.0)
    self.assertTrue(
        any(lbl == '↪ load_weights' and net for _, _, lbl, net in stubs)
    )
    self.assertTrue(any(lbl == 'mode' for _, _, lbl, _ in stubs))
    for i in range(4):
      row_yc = [
          0.5 * (pe_boxes[(i, j)][1] + pe_boxes[(i, j)][3]) for j in range(4)
      ]
      self.assertAlmostEqual(min(row_yc), max(row_yc), delta=2.0)
    for tx, ty, txt, _ in stubs:
      est_left = tx - 5.6 * len(txt)
      for _, (_, y0, x1, y1) in pe_boxes.items():
        if y0 <= ty <= y1 and tx > x1:
          self.assertGreaterEqual(est_left, x1)

  def test_collapsed_box_parallel_direct_edges_bundle_into_bus(self):
    def bus_prog():
      s = Stream([1, 2, 3], name='s')

      @psyre_node('src_blk')
      def make_src(x):
        return (x + 1, x + 2, x + 3)

      @psyre_node('dst_blk')
      def make_dst(a, b, c):
        return a + b + c

      return {'y': make_dst(*make_src(s))}

    g = build_graph(bus_prog, optimize=False)
    dot_src = visualize.build_pydot(g, collapse_automata=True).to_string()
    bus_lines = [l.strip() for l in dot_src.splitlines() if '×3' in l]
    self.assertLen(bus_lines, 1)
    self.assertIn('penwidth=2.0', bus_lines[0])
    svg = visualize.render_svg(g, collapse_automata=True)
    self.assertIn('bus (×3) -&gt; dst_blk', svg)

  def test_counted_stateful_labels_and_static_superscripts(self):
    def counted_prog():
      x = Stream([1, 2, 3, 4, 5], name='x')
      y = Stream([10, 20, 30, 40, 50], name='y')
      return (
          fby(0, x, n=5, name='prev_params'),
          fby(0, x, n=1, name='unit_fby'),
          pre(x, n=2),
          post(x, n=4),
          morph(x, y, n=3),
      )

    counted_svg = visualize.render_svg(build_graph(counted_prog))
    self.assertNotIn('dy="0.25em"', counted_svg)
    for expected_lbl, expected_n in (
        ('prev_params (n=5)', 'n=5'),
        ('pre (n=2)', 'n=2'),
        ('post (n=4)', 'n=4'),
        ('morph (n=3)', 'n=3'),
    ):
      self.assertIn(expected_lbl, counted_svg)
      self.assertIn(expected_n, counted_svg)
    self.assertNotIn('unit_fby (n=1)', counted_svg)

    # Static streams rewrite `k` and `*` into SVG `<tspan>` superscripts on
    # inline `static_stream` labels and materialized `static_stream_node`s
    # while keeping plain-text `k` / `*` in DOT.
    def static_prog():
      p = Stream.once(4)
      with reset(Stream([False, True])):
        r = Stream.once(2)
      return p + 1, r

    sg = build_graph(static_prog)
    static_dot = visualize.build_pydot(sg).to_string()
    self.assertIn('[False]4[True][False]*', static_dot)
    s_root = ET.fromstring(visualize.render_svg(sg))
    for kind, expected_exps in (
        ('static_stream', ['*', '4', '*']),
        ('static_stream_node', ['2', '*']),
    ):
      matched = [
          el
          for el in s_root.iter(f'{_SVG_NS}g')
          if el.get('data-psyre-kind') == kind
      ]
      sup_texts = []
      has_reset = False
      for el in matched:
        for t in el.findall(f'.//{_SVG_NS}text'):
          if t.get('class') in ('psyre-static-badge', 'psyre-port-pin'):
            continue
          raw = ''.join(t.itertext())
          self.assertNotIn('^', raw)
          for sp in t.findall(f'{_SVG_NS}tspan'):
            if sp.get('dy') == '-0.36em':
              sup_texts.append(sp.text)
            elif sp.get('dy') == '0.27em':
              has_reset = True
      self.assertCountEqual(sup_texts, expected_exps)
      self.assertTrue(has_reset)

    # Quoted string payloads, custom stream names (even with brackets or inside
    # inline container writes), and container-write key prefixes are never
    # rewritten into superscripts, while genuine static sequences still are.
    class _KeyWithParens:

      def __repr__(self) -> str:
        return 'key(0)1'

    def quoted_static_prog():
      s_const = Stream('f(x)2')
      s_seq = Stream(['f(x)2', 'y'])
      inline_named = Stream([1, 2], name='pe[0]1')
      mem = Stream.constant({}, name='mem[0]1')
      mem[0] = Stream([1, 2], name='pe(0)1')
      mem[1] = Stream([1, 2], name='pe[1]2')
      mem[_KeyWithParens()] = Stream.once(2)
      with reset(Stream([False, True])):
        reset_named = Stream([1, 2], name='node[0]1')
      return s_const, s_seq, inline_named, mem[0], mem[1], reset_named

    q_root = ET.fromstring(
        visualize.render_svg(build_graph(quoted_static_prog, optimize=False))
    )
    sup_by_label = {}
    for el in q_root.iter(f'{_SVG_NS}g'):
      if el.get('class') != 'node':
        continue
      for t in el.findall(f'.//{_SVG_NS}text'):
        if t.get('class') in ('psyre-static-badge', 'psyre-port-pin'):
          continue
        raw = ''.join(t.itertext())
        sups = [
            sp.text
            for sp in t.findall(f'{_SVG_NS}tspan')
            if sp.get('dy') == '-0.36em'
        ]
        sup_by_label.setdefault(raw, []).extend(sups)
    for untouched in (
        "'f(x)2'",
        'pe[0]1',
        'node[0]1',
        'mem[0]1',
        '[0]=pe(0)1',
        '[1]=pe[1]2',
    ):
      self.assertIn(untouched, sup_by_label)
      self.assertEqual(sup_by_label[untouched], [], msg=untouched)
    for formatted, expected_sups in (
        ("['f(x)2']['y']*", ['*']),
        ('[False][True]*', ['*']),
        ('[key(0)1]=[False]2[True][False]*', ['2', '*']),
    ):
      self.assertIn(formatted, sup_by_label)
      self.assertEqual(sup_by_label[formatted], expected_sups, msg=formatted)

  def test_boolean_logic_gate_shapes_preserve_symbols(self):
    def gate_prog():
      a = Stream([True, False], name='a')
      b = Stream([False, True], name='b')
      and_ab = a & b
      or_ab = a | b
      not_a = ~a
      # Multi-fanout diagonal exits plus a delayed feedback exit from NOT.
      fb = fby(False, lambda: ~fb, name='fb')
      return (
          and_ab,
          or_ab,
          not_a,
          a & True,
          and_ab | or_ab,
          not_a & or_ab,
          fb,
      )

    def gate_tip_coords(
        grp: ET.Element, kind: str, rankdir: str
    ) -> tuple[float, float]:
      if kind == 'not_gate':
        bubble = next(
            c
            for c in grp.findall(f'.//{_SVG_NS}circle')
            if c.get('class') == 'psyre-not-bubble'
        )
        bx = float(bubble.get('cx', '0'))
        by = float(bubble.get('cy', '0'))
        br = float(bubble.get('r', '0'))
        return (bx + br, by) if rankdir == 'LR' else (bx, by + br)
      path_el = next(
          p
          for p in grp.findall(f'.//{_SVG_NS}path')
          if p.get('data-psyre-shape') in ('and-gate', 'or-gate')
      )
      d_str = path_el.get('d', '')
      if kind == 'and_gate':
        m = re.search(
            r'A\s*(-?[\d.]+),(-?[\d.]+)\s+0\s+0\s+1\s+(-?[\d.]+),(-?[\d.]+)',
            d_str,
        )
        assert m is not None
        rx, ry, ex, ey = (float(v) for v in m.groups())
        if rankdir == 'LR':
          return (ex + rx, ey - ry)
        return (ex + rx, ey + ry)
      coords = [
          (float(x), float(y))
          for x, y in re.findall(r'(-?[\d.]+),(-?[\d.]+)', d_str)
      ]
      return (
          max(coords, key=lambda pt: pt[0])
          if rankdir == 'LR'
          else max(coords, key=lambda pt: pt[1])
      )

    g = build_graph(gate_prog, optimize=False)
    for rankdir in ('LR', 'TB'):
      out_port = ':e' if rankdir == 'LR' else ':s'
      dot_src = visualize.build_pydot(g, rankdir=rankdir).to_string()
      for splines in ('spline', 'rounded'):
        svg = visualize.render_svg(g, rankdir=rankdir, splines=splines)
        root = ET.fromstring(svg)
        expected = {
            'and_gate': ('and-gate', '∧', 3),
            'or_gate': ('or-gate', '∨', 2),
            'not_gate': ('not-gate', '¬', 2),
        }
        tips_by_key: dict[str, tuple[float, float]] = {}
        for kind, (shape, glyph, count) in expected.items():
          groups = [
              el
              for el in root.iter(f'{_SVG_NS}g')
              if el.get('data-psyre-kind') == kind
          ]
          self.assertLen(groups, count, f'{kind} in {rankdir}/{splines}')
          for grp in groups:
            paths = [
                p
                for p in grp.findall(f'.//{_SVG_NS}path')
                if p.get('data-psyre-shape') == shape
            ]
            self.assertLen(paths, 1, f'{shape} path in {rankdir}/{splines}')
            texts = [
                ''.join(t.itertext()) for t in grp.findall(f'.//{_SVG_NS}text')
            ]
            self.assertIn(glyph, texts)
            if kind == 'not_gate':
              bubbles = [
                  c
                  for c in grp.findall(f'.//{_SVG_NS}circle')
                  if c.get('class') == 'psyre-not-bubble'
              ]
              self.assertLen(bubbles, 1)
            key = grp.get('data-psyre-key', '')
            self.assertTrue(key)
            tips_by_key[key] = gate_tip_coords(grp, kind, rankdir)

        checked_edges = 0
        for edge_g in root.iter(f'{_SVG_NS}g'):
          if edge_g.get('class') != 'edge':
            continue
          src_key = edge_g.get('data-psyre-src', '')
          if src_key not in tips_by_key:
            continue
          checked_edges += 1
          tip_x, tip_y = tips_by_key[src_key]
          path_el = edge_g.find(f'.//{_SVG_NS}path')
          assert path_el is not None
          coords = [
              (float(x), float(y))
              for x, y in re.findall(
                  r'(-?[\d.]+),(-?[\d.]+)', path_el.get('d', '')
              )
          ]
          poly_el = edge_g.find(f'.//{_SVG_NS}polygon')
          assert poly_el is not None
          arrow_pts = [
              (float(x), float(y))
              for x, y in re.findall(
                  r'(-?[\d.]+),(-?[\d.]+)', poly_el.get('points', '')
              )
          ]
          ax = sum(p[0] for p in arrow_pts) / len(arrow_pts)
          ay = sum(p[1] for p in arrow_pts) / len(arrow_pts)
          d0 = (coords[0][0] - ax) ** 2 + (coords[0][1] - ay) ** 2
          d1 = (coords[-1][0] - ax) ** 2 + (coords[-1][1] - ay) ** 2
          # Tail is the endpoint farthest from the arrowhead polygon.
          tail_x, tail_y = coords[-1] if d0 < d1 else coords[0]
          self.assertAlmostEqual(
              tail_x, tip_x, delta=0.05, msg=f'{src_key} x {rankdir}/{splines}'
          )
          self.assertAlmostEqual(
              tail_y, tip_y, delta=0.05, msg=f'{src_key} y {rankdir}/{splines}'
          )
        self.assertGreaterEqual(checked_edges, 9)
        if splines == 'spline':
          for line in dot_src.splitlines():
            if '->' not in line:
              continue
            lhs, rest = line.split('->', 1)
            rhs = rest.split('[', 1)[0].strip()
            ep = rhs if 'dir="back"' in line else lhs.strip()
            if ep.split(':', 1)[0] in tips_by_key:
              self.assertTrue(
                  ep.endswith(out_port), f'Expected {out_port} in: {line}'
              )

  def test_valid_expansion_states_singleton_leaves_capped_at_24(self):
    valid_states = visualize._valid_expansion_states  # pylint: disable=protected-access

    leaves_16 = [f'arr/pe_{i}' for i in range(16)]
    states_16 = valid_states(['ctrl', 'arr', *leaves_16])
    self.assertIn(frozenset(), states_16)
    self.assertIn(frozenset({'ctrl'}), states_16)
    self.assertIn(frozenset({'arr'}), states_16)
    for leaf in leaves_16:
      self.assertIn(frozenset({'arr', leaf}), states_16)
    self.assertIn(frozenset({'arr', *leaves_16}), states_16)
    self.assertIn(frozenset({'ctrl', 'arr', *leaves_16}), states_16)
    self.assertNotIn(frozenset({'arr', 'arr/pe_0', 'arr/pe_1'}), states_16)

    leaves_24 = [f'arr/pe_{i}' for i in range(24)]
    states_24 = valid_states(['arr', *leaves_24])
    self.assertEqual(
        states_24,
        [
            frozenset(),
            frozenset({'arr'}),
            *(frozenset({'arr', leaf}) for leaf in leaves_24),
            frozenset({'arr', *leaves_24}),
        ],
    )

    leaves_25 = [f'big/pe_{i}' for i in range(25)]
    states_25 = valid_states(['big', *leaves_25])
    self.assertEqual(
        states_25,
        [
            frozenset(),
            frozenset({'big'}),
            frozenset({'big', *leaves_25}),
        ],
    )

  def test_gui_hover_layout_containment_and_scroll_stability(self):
    def simple_prog():
      x = Stream([1, 2, 3], name='x')
      return fby(0, x + 1, name='very_long_stateful_node_name_for_hover_check')

    viz = visualize.visualize_graph(build_graph(simple_prog))
    html_out = viz.html
    # Fixed-height contained single-line info row decoupled from legend.
    self.assertIn(
        '.psyre-viz-footer{display:flex;flex-direction:column;', html_out
    )
    self.assertIn(
        '.psyre-viz-info{height:18px;line-height:18px;min-width:0;'
        'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'
        'contain:layout style}',
        html_out,
    )
    self.assertIn('class="psyre-viz-info"', html_out)
    # Stage clipping, scroll-anchor suppression, and out-of-flow canvas.
    self.assertIn(
        'overflow:hidden;overflow:clip;overflow-anchor:none;', html_out
    )
    self.assertIn(
        '.psyre-viz-canvas{position:absolute;left:0;top:0;', html_out
    )
    # Dimension-delta ResizeObserver guard and stuck-drag recovery.
    self.assertIn('Math.abs(w - lastStageW) > 1', html_out)
    self.assertIn('ev.pointerType === "mouse" && !(ev.buttons & 1)', html_out)
    self.assertIn('window.addEventListener("blur"', html_out)
    self.assertIn('stage.addEventListener("scroll"', html_out)

  def test_backedges_start_from_output_side_of_nodes_and_boxes(self):
    def feedback_prog():
      x = Stream([0, 1, 2, 0], name='x')
      s_loop: Stream
      a_reg: Stream
      b_reg: Stream
      m_reg: Stream
      s_loop = fby(0, lambda: s_loop, name='self_loop')
      a_reg = fby(0, lambda: a_reg + 1, name='add_fby')
      b_reg = fby(0, lambda: ifthenelse(x == 1, b_reg + a_reg, 0), name='ite_f')
      m_reg = fby(
          0, lambda: switch(x, {0: m_reg + 1, 1: a_reg}, default=0), name='sw_f'
      )
      return s_loop, a_reg, b_reg, m_reg

    def box_feedback_prog():
      @psyre_node('box_a')
      def make_a():
        return fby(0, lambda: out_b, name='a_reg')

      @psyre_node('box_b')
      def make_b(inp):
        return inp + 1

      out_a = make_a()
      out_b = make_b(out_a)
      return out_a, out_b

    def assert_backedge_tails(svg: str, rankdir: str, min_edges: int) -> None:
      root = ET.fromstring(svg)
      node_bounds: dict[str, tuple[float, float, float, float]] = {}
      for grp in root.iter(f'{_SVG_NS}g'):
        if grp.get('class') != 'node':
          continue
        key = grp.get('data-psyre-key', '')
        pts: list[tuple[float, float]] = []
        for poly in grp.findall(f'.//{_SVG_NS}polygon'):
          pts.extend(gui._parse_polygon_points(poly.get('points', '')))
        for path_el in grp.findall(f'.//{_SVG_NS}path'):
          pts.extend(gui._extract_path_coords(path_el.get('d', '')))
        if pts and key:
          node_bounds[key] = gui._points_bounds(pts)

      checked = 0
      for grp in root.iter(f'{_SVG_NS}g'):
        if grp.get('class') != 'edge':
          continue
        path = grp.find(f'.//{_SVG_NS}path')
        if path is None or path.get('stroke', '').lower() != '#7c3aed':
          continue
        src = grp.get('data-psyre-src', '')
        self.assertIn(src, node_bounds)
        pts = gui._extract_path_coords(path.get('d', ''))
        poly = grp.find(f'.//{_SVG_NS}polygon')
        self.assertIsNotNone(poly)
        ppts = gui._parse_polygon_points(poly.get('points', ''))
        ax = sum(px for px, _ in ppts) / len(ppts)
        ay = sum(py for _, py in ppts) / len(ppts)
        d0 = (pts[0][0] - ax) ** 2 + (pts[0][1] - ay) ** 2
        d1 = (pts[-1][0] - ax) ** 2 + (pts[-1][1] - ay) ** 2
        tail_x, tail_y = pts[-1] if d0 < d1 else pts[0]
        _, _, x1, y1 = node_bounds[src]
        if rankdir == 'LR':
          self.assertAlmostEqual(
              tail_x, x1, delta=4.5, msg=f'{grp.get("id")} src={src}'
          )
        else:
          self.assertAlmostEqual(
              tail_y, y1, delta=4.5, msg=f'{grp.get("id")} src={src}'
          )
        checked += 1
      self.assertGreaterEqual(checked, min_edges)

    for rankdir in ('LR', 'TB'):
      with self.subTest(case='nodes', rankdir=rankdir):
        g = build_graph(feedback_prog)
        assert_backedge_tails(
            visualize.render_svg(g, rankdir=rankdir), rankdir, min_edges=4
        )
      with self.subTest(case='collapsed_boxes', rankdir=rankdir):
        g = build_graph(box_feedback_prog)
        assert_backedge_tails(
            visualize.render_svg(g, rankdir=rankdir, collapse_automata=True),
            rankdir,
            min_edges=1,
        )

  def test_static_tuple_projections_collapse_for_multi_output_nodes(self):
    @psyre_comb(nout=3)
    def split3(v):
      return v + 1, v + 2, v + 3

    @psyre_sequ(nout=2)
    def accum_pair(v):
      total = 0
      while True:
        total += v
        v = yield (total, total * 2)

    def prog():
      x = Stream([1, 2, 3], name='x')
      a, b, c = split3(x)
      s, d = accum_pair(a + b)
      return {'c': c, 's': s, 'd': d}

    g = build_graph(prog)
    self.assertTrue(any(n.op == '__getitem__' for n in g.nodes))
    dot_src = visualize.build_pydot(g).to_string()
    self.assertNotIn('__getitem__', dot_src)
    declared = set(re.findall(r'\bn_(\d+)\s*\[', dot_src))
    referenced = set(re.findall(r'\bn_(\d+)(?::|\s*->)', dot_src))
    self.assertTrue(referenced.issubset(declared), referenced - declared)
    for label in ('[0]', '[1]', '[2]'):
      self.assertIn(label, dot_src)
    svg = visualize.render_svg(g)
    self.assertIn('<svg', svg)
    self.assertNotIn('__getitem__', svg)
    self.assertIn('outputs=[0,1,2]', svg)
    self.assertIn('outputs=[0,1]', svg)
    edges = _parse_edge_metadata(svg)
    self.assertTrue(any('out=[0]' in e['info'] for e in edges))
    self.assertTrue(any('out=[2]' in e['info'] for e in edges))

  def test_tuple_projection_collapse_across_clusters_and_large_net_refs(self):
    @psyre_comb(nout=2)
    def split2(v):
      return v + 1, v - 1

    @psyre_node('prod')
    def make_pair(v):
      return split2(v)

    @psyre_node('cons')
    def combine(p0, p1):
      return fby(0, p0 + p1, name='acc')

    def box_prog():
      fb: Stream
      p0, p1 = make_pair(lambda: fb)
      fb = combine(p0, p1)
      return fb

    g_box = build_graph(box_prog)
    dot_exp = visualize.build_pydot(g_box, collapse_automata=False).to_string()
    self.assertNotIn('__getitem__', dot_exp)
    self.assertIn('⊟ prod (1 nodes)', dot_exp)
    dot_col = visualize.build_pydot(g_box, collapse_automata=True).to_string()
    self.assertNotIn('__getitem__', dot_col)
    self.assertIn('⊞ prod\\n(1 nodes)', dot_col)
    self.assertIn('×2', dot_col)
    self._assert_back_edges(dot_col, 1)
    svg_col = visualize.render_svg(g_box, collapse_automata=True)
    self.assertIn('streams=split2[0], split2[1]', svg_col)

    def large_prog():
      x = Stream([1, 2, 3], name='x')
      with_prod = make_pair(x)
      p0, p1 = with_prod
      cur = p0 + p1
      for _ in range(42):
        cur = (cur + p0) + p1
      return {'out': cur}

    g_large = build_graph(large_prog)
    with mock.patch.object(visualize, '_NET_REF_THRESHOLD', 80):
      dot_large = visualize.build_pydot(
          g_large, collapse_automata=False
      ).to_string()
      svg_large = visualize.render_svg(g_large, collapse_automata=False)
    self.assertNotIn('__getitem__', dot_large)
    self.assertIn('↪ split2[0]#', dot_large)
    self.assertIn('↪ split2[1]#', dot_large)
    self.assertIn('(2 outs, ×', dot_large)
    self.assertIn('<svg', svg_large)
    self.assertNotIn('__getitem__', svg_large)

  def test_non_tuple_indexing_stays_visible_and_cycles_preserve_highlight(self):
    @psyre_comb
    def make_vec(v):
      return (v, v + 1)

    @psyre_comb(nout=2)
    def nested_pair(v):
      return ((v, v + 1), v + 2)

    @psyre_node('src_scope')
    def emit_raw(v):
      return make_vec(v)

    @psyre_node('dst_scope')
    def read_raw(raw):
      return raw[0]

    def keep_visible_prog():
      x = Stream([1, 2, 3], name='x')
      idx = Stream([0, 1, 0], name='idx')
      ext_vec = Stream([(1, 2), (3, 4), (5, 6)], name='ext_vec')
      # 1. Dynamic index alongside static index on the same producer.
      vec = make_vec(x)
      dyn_elem = vec[idx]
      stat_elem = vec[0]
      # 2. Indexing a stateful builtin `fby`.
      state_vec = fby((0, 1), lambda: make_vec(x), name='state_vec')
      fby_elem = state_vec[0]
      # 3. Indexing an external input stream.
      ext_elem = ext_vec[0]
      # 4. Chained indexing: outer `[0]` collapses, inner `[1]` stays visible.
      outer0, outer1 = nested_pair(x)
      chained_elem = outer0[1]
      # 5. Cross-scope indexing does not teleport across `@psyre_node` scopes.
      cross_in = Stream([4, 5, 6], name='cross_in')
      cross_elem = read_raw(emit_raw(cross_in))
      return (
          dyn_elem,
          stat_elem,
          fby_elem,
          ext_elem,
          chained_elem,
          outer1,
          cross_elem,
      )

    g_vis = build_graph(keep_visible_prog)
    dot_vis = visualize.build_pydot(g_vis, collapse_automata=False).to_string()
    # All 6 non-tuple `__getitem__` nodes remain visible (5 single-input plus
    # 1 two-input HTML-table `vec[idx]`); only `nested_pair`'s 2 outer
    # projections collapse.
    svg_vis = visualize.render_svg(g_vis, collapse_automata=False)
    self.assertIn('<svg', svg_vis)
    getitem_svg_nodes = [
        el
        for el in ET.fromstring(svg_vis).iter(f'{_SVG_NS}g')
        if el.get('class') == 'node'
        and 'op=__getitem__' in el.get('data-psyre-info', '')
    ]
    self.assertLen(getitem_svg_nodes, 6)
    self.assertIn('[0]', dot_vis)
    self.assertIn('[1]', dot_vis)

    @psyre_comb(nout=2)
    def cyc_pair(v):
      return v + 1, v + 2

    def cyclic_prog():
      a: Stream
      b, c = cyc_pair(lambda: a)
      a = b + 1
      return a, c

    g_cyc = build_graph(cyclic_prog, optimize=False)
    dot_cyc = visualize.build_pydot(g_cyc).to_string()
    self.assertNotIn('__getitem__', dot_cyc)
    self.assertIn('#DC2626', dot_cyc)
    svg_cyc = visualize.render_svg(g_cyc)
    self.assertIn('CAUSALITY_CYCLE=true', svg_cyc)

  def test_truncated_constant_labels_close_delimiters_and_streams_use_brackets(
      self,
  ):
    zero_mat = ((0.0, 0.0, 0.0, 0.0),) * 4
    g = build_graph(
        lambda: ifthenelse(
            Stream([True, False, True, False, True, False]), zero_mat, (0.0,)
        ),
        optimize=False,
    )
    svg = visualize.render_svg(g)
    self.assertIn('((0.0, 0.0, 0.0, 0.0), …)', svg)
    self.assertIn('[True, False, True, False, …][False]', svg)

  def test_setitem_collapsed_static_writes_and_shared_container(self):
    def prog():
      mem = Stream.constant([0, 0, 0, 0])
      x = Stream([1, 2, 3], name='x')
      mem[0] = x
      mem[1] = 42
      mem[2] = x + 1
      mem[3] = mem[0] + 1
      return mem[0], mem[1], mem[2], mem[3]

    g = build_graph(prog, optimize=False)
    set_nodes = [n for n in g.nodes if n.op == '__setitem__']
    self.assertLen(set_nodes, 4)
    mem_s = set_nodes[0].inputs[0]

    for rankdir in ('LR', 'TB'):
      dot_src = visualize.build_pydot(g, rankdir=rankdir).to_string()
      for sn in set_nodes:
        self.assertNotIn(f'n_{sn.id} ', dot_src)
        self.assertIn(f'psyre_e_sw_{sn.id}', dot_src)
      # Shared double-bordered mutable container (not duplicated inline).
      self.assertEqual(dot_src.count(f'psyre_in_{mem_s.id}'), 1)
      self.assertIn('[0]=x', dot_src)
      self.assertIn('[1]=42', dot_src)
      self.assertIn('[2]=', dot_src)
      self.assertIn('[3]=', dot_src)
      # Forward dynamic write (`mem[2] = x + 1`) is solid; write-back
      # (`mem[3] = mem[0] + 1`) reverses in DOT as dashed.
      fwd_dom = f'psyre_e_sw_{set_nodes[2].id}'
      fwd_line = next(l for l in dot_src.splitlines() if fwd_dom in l)
      self.assertIn('style="solid"', fwd_line)
      self.assertNotIn('dir="back"', fwd_line)
      wb_dom = f'psyre_e_sw_{set_nodes[3].id}'
      wb_line = next(l for l in dot_src.splitlines() if wb_dom in l)
      self.assertIn('dir="back"', wb_line)
      self.assertIn('style="dashed"', wb_line)
      if rankdir == 'LR':
        for idx in range(3):
          self.assertIn(f'in_{mem_s.id}:in{idx}:w', dot_src)

      svg = visualize.render_svg(g, rankdir=rankdir)
      root = ET.fromstring(svg)
      groups_by_id = {
          gid: el
          for el in root.iter(f'{_SVG_NS}g')
          if (gid := el.get('id'))
      }
      mem_g = groups_by_id[f'psyre_in_{mem_s.id}']
      self.assertIn('mutable=[0, 0, 0, 0]', mem_g.get('data-psyre-info', ''))
      self.assertIn('writes=[0,1,2,3]', mem_g.get('data-psyre-info', ''))
      if rankdir == 'LR':
        # Multiple collapsed static writes must sit at distinct vertical coords.
        y0 = float(
            groups_by_id[f'psyre_c_sw_{set_nodes[0].id}']
            .find(f'.//{_SVG_NS}text')
            .get('y', '0')
        )
        y1 = float(
            groups_by_id[f'psyre_c_sw_{set_nodes[1].id}']
            .find(f'.//{_SVG_NS}text')
            .get('y', '0')
        )
        self.assertGreaterEqual(abs(y0 - y1), 10.0)
      edges = {e['id']: e for e in _parse_edge_metadata(svg)}
      wb_edge = edges[f'psyre_e_sw_{set_nodes[3].id}']
      self.assertEqual(wb_edge['dst'], f'in_{mem_s.id}')
      self.assertNotEqual(wb_edge['src'], f'in_{mem_s.id}')

    # `show_constants=False` retains the shared mutable container and writes.
    no_const_dot = visualize.build_pydot(g, show_constants=False).to_string()
    self.assertIn(f'psyre_in_{mem_s.id}', no_const_dot)
    self.assertIn('[1]=42', no_const_dot)

    # Self-write, write-only external dynamic target, and collapsed write-back.
    def extra_writes():
      buf = Stream.constant([0, 0])
      ext = Stream(name='ext')
      buf[0] = buf
      ext[0] = 7

      @psyre_node('upd')
      def upd():
        return buf[0] + 1

      buf[1] = upd()
      return buf[0]

    g_ex = build_graph(extra_writes, optimize=False)
    ex_sets = [n for n in g_ex.nodes if n.op == '__setitem__']
    ex_dot = visualize.build_pydot(g_ex, collapse_automata=True).to_string()
    self_line = next(
        l for l in ex_dot.splitlines() if f'psyre_e_sw_{ex_sets[0].id}' in l
    )
    self.assertIn('style="dashed"', self_line)
    self.assertIn('constraint=false', self_line)
    box_wb_line = next(
        l for l in ex_dot.splitlines() if f'psyre_e_sw_{ex_sets[2].id}' in l
    )
    self.assertIn('dir="back"', box_wb_line)
    self.assertIn('fsm_box_', box_wb_line)
    ex_svg = visualize.render_svg(g_ex, collapse_automata=True)
    self.assertIn('mutable=ext', ex_svg)
    self.assertIn('[0]=7', ex_svg)

    # Large-graph net-ref write routing and unnamed static container badge.
    def large_write():
      mem = Stream.constant([0, 0])
      x = Stream([1, 2], name='x')
      cur = x + 1
      for _ in range(82):
        cur = cur + x
      outs = [mem[0] + cur for _ in range(9)]
      mem[1] = cur
      return outs

    g_lg = build_graph(large_write, optimize=False)
    with mock.patch.object(visualize, '_NET_REF_THRESHOLD', 80):
      lg_dot = visualize.build_pydot(g_lg).to_string()
    self.assertIn('ref_sw_', lg_dot)
    self.assertIn('↪ [0, 0]', lg_dot)

  def test_setitem_explicit_labels_pins_and_boundaries(self):
    def prog():
      mem = Stream.constant([0, 0, 0], name='mem')
      d = Stream.constant({'a': 0, 'b': 0})
      grid = Stream.constant([[0, 0], [0, 0]])
      idx = Stream([0, 1], name='idx')
      val = Stream([10, 20], name='val')
      wr = Stream([True, False], name='wr')
      rst = Stream([False, True], name='rst')
      # Dynamic key, dynamic slice + static value, dynamic 2D tuple & list keys.
      mem[idx] = val
      mem[idx : idx + 1] = [5]
      grid[idx, idx] = val
      mem[[idx, 0]] = val
      # Multi-stream PyTree value and resettable static write stay explicit.
      mem[0] = (idx, val)
      with reset(rst):
        mem[1] = val
      # Subclocked writes in `match` arms stay explicit inside clock clusters.
      with match(wr):
        with case(True):
          d['a'] = val
        with case(False):
          d['b'] = 99
      # Scoped `@psyre_node` write and dynamic-producer target stay explicit.
      @psyre_node('blk')
      def scoped_write(v):
        mem[2] = v
        return v

      row = grid[0]
      row[1] = val
      return scoped_write(val), mem[0], d['a'], d['b'], grid[0][1]

    g = build_graph(prog, optimize=False)
    svg = visualize.render_svg(g, rankdir='LR')
    root = ET.fromstring(svg)
    node_info: dict[str, tuple[str, list[str]]] = {}
    for el in root.iter(f'{_SVG_NS}g'):
      if el.get('class') != 'node':
        continue
      info = el.get('data-psyre-info', '')
      pins = [
          ''.join(t.itertext()).strip()
          for t in el.findall(f'.//{_SVG_NS}text')
          if t.get('class') == 'psyre-port-pin'
      ]
      texts = [
          ''.join(t.itertext()).strip()
          for t in el.findall(f'.//{_SVG_NS}text')
          if t.get('class') != 'psyre-port-pin'
      ]
      if 'op=__setitem__' in info:
        node_info[el.get('id', '')] = (' '.join(texts), pins)

    # All 10 explicit `__setitem__` nodes remain visible with compact labels.
    self.assertLen(node_info, 10)
    pairs = list(node_info.values())
    for expected in (
        ('[·] ←', ['obj', 'key', 'val']),
        ('[·:·] ← [5]', ['obj', 'k0', 'k1']),
        ('[·, ·] ←', ['obj', 'k0', 'k1', 'val']),
        ('[[·, 0]] ←', ['obj', 'key', 'val']),
        ('[0] ←', ['obj', 'v0', 'v1']),
        ('[1] ←', ['obj', 'val', 'rst']),
        ('[1] ←', ['obj', 'val']),
        ('[2] ←', ['obj', 'val']),
        ("['a'] ←", ['obj', 'val', 'rst']),
        ("['b'] ← 99", ['obj', 'rst']),
    ):
      self.assertIn(expected, pairs)
    self.assertNotIn('>__setitem__<', svg)
    self.assertNotIn('DynamicSlot', svg)
    # Collapsed `@psyre_node('blk')` exposes shared `mem` as an external port.
    collapsed_svg = visualize.render_svg(g, collapse_automata=True)
    self.assertIn('mutable=mem', collapsed_svg)
    self.assertIn('⊞ blk', collapsed_svg)

  def test_legend_swatches_and_lr_merge_outgoing_edge_attachment(self):
    def merge_fanout_prog():
      mode = Stream([0, 1, 2, 3], name='mode')
      x = Stream([1, 2, 3, 4], name='x')
      with match(mode) as m:
        with case(0):
          m.y = x + 10
        with case(1):
          m.y = x + 20
        with case(2):
          m.y = x + 30
        with case(3):
          m.y = x + 40
      y = m.y
      return y + 1, y + 2, y + 3, y + 4, fby(0, y)

    g = build_graph(merge_fanout_prog, optimize=False)
    html_out = visualize.render_html(g)
    self.assertIn(
        'border-top:2px dotted #E11D48;width:16px;height:0;border-radius:0'
        '"></i>reset',
        html_out,
    )
    self.assertIn(
        'border:1px dashed #94A3B8;width:13px;border-radius:4px'
        '"></i>clock domain',
        html_out,
    )
    self.assertNotIn('>cycle<', html_out)
    self.assertNotIn('causality cycle', html_out)

    for splines in ('spline', 'rounded', 'ortho'):
      svg = visualize.render_svg(g, rankdir='LR', splines=splines)
      root = ET.fromstring(svg)
      merge_nodes = {
          el.get('data-psyre-key', ''): el
          for el in root.iter(f'{_SVG_NS}g')
          if el.get('data-psyre-kind') == 'merge'
      }
      self.assertNotEmpty(merge_nodes)
      checked = 0
      for m_key, m_el in merge_nodes.items():
        poly = m_el.find(f'.//{_SVG_NS}polygon')
        self.assertIsNotNone(poly)
        pts = [
            tuple(float(v) for v in p.split(','))
            for p in poly.get('points', '').split()
        ]
        # LR mux-trapezoid right vertical face spans `pts[1]` -> `pts[2]`.
        x1, y_top = pts[1]
        _, y_bot = pts[2]
        for edge_g in root.iter(f'{_SVG_NS}g'):
          if (
              edge_g.get('class') != 'edge'
              or edge_g.get('data-psyre-src') != m_key
          ):
            continue
          path_el = edge_g.find(f'.//{_SVG_NS}path')
          self.assertIsNotNone(path_el)
          coords = gui._extract_path_coords(path_el.get('d', ''))  # pylint: disable=protected-access
          self.assertNotEmpty(coords)
          # Check whichever endpoint sits at the merge source (`coords[0]` for
          # forward edges, `coords[-1]` for reversed dashed back-edges).
          px, py = min(
              (coords[0], coords[-1]),
              key=lambda pt, rx=x1: abs(pt[0] - rx),
          )
          self.assertAlmostEqual(px, x1, delta=1.5)
          self.assertGreaterEqual(py, y_top - 0.5)
          self.assertLessEqual(py, y_bot + 0.5)
          checked += 1
      self.assertGreaterEqual(checked, 5)

    # Graphs with a causality cycle show the explicit `causality cycle` swatch.
    def cyclic_prog():
      s: Stream
      with reset(lambda: s):
        s = Stream([True, False], name='cyc')
      return s

    cyc_html = visualize.render_html(build_graph(cyclic_prog, optimize=False))
    self.assertIn('causality cycle', cyc_html)

  def test_signature_metadata_on_nodes_boxes_and_clusters(self):
    def sig_viz_prog():
      w_en = Stream.on_base([True, False, True, False], name='w_en')
      r_en = Stream.on_base([False, True, False, True], name='r_en')
      x = counter(0, name='x')

      @psyre_node('worker')
      def work(data_in, w_p, r_p):
        sampled = when(w_p, data_in, name='sampled')
        q = psyre_buffer(sampled, w_p, r_p, size=2, name='fifo')
        return current(r_p, q, default=0, name='held')

      return work(x, w_en, r_en)

    g = build_graph(sig_viz_prog, optimize=False)

    # Collapsed `@psyre_node` box carries full `data-psyre-signature` and
    # `sig=` inside `data-psyre-info` / `<title>`.
    svg_col = visualize.render_svg(g, collapse_automata=True)
    root_col = ET.fromstring(svg_col)
    box_el = next(
        el
        for el in root_col.iter(f'{_SVG_NS}g')
        if el.get('data-psyre-fsm-box') == 'worker'
        and el.get('id', '').startswith('psyre_fsm_box_')
    )
    box_sig = box_el.get('data-psyre-signature', '')
    box_info = box_el.get('data-psyre-info', '')
    self.assertEqual(
        box_sig,
        '@psyre_node worker [work](data_in: base, w_p: base, r_p: base) '
        '-> (held: base)',
    )
    self.assertIn('scope=worker', box_info)
    self.assertIn(
        'sig=(data_in: base, w_p: base, r_p: base) -> (held: base)', box_info
    )
    self.assertIn('Click to expand', box_info)
    box_title = box_el.find(f'{_SVG_NS}title')
    self.assertIsNotNone(box_title)
    self.assertEqual(box_title.text, box_info)

    # Expanded `@psyre_node` cluster and interior primitive nodes carry
    # `data-psyre-signature` and `sig=` tooltips in extended clock syntax.
    svg_exp = visualize.render_svg(g, collapse_automata=False)
    root_exp = ET.fromstring(svg_exp)
    cluster_el = next(
        el
        for el in root_exp.iter(f'{_SVG_NS}g')
        if el.get('data-psyre-fsm-cluster') == 'worker'
        and el.get('id', '').startswith('psyre_fsm_cluster_')
    )
    self.assertEqual(cluster_el.get('data-psyre-signature'), box_sig)
    cluster_info = cluster_el.get('data-psyre-info', '')
    self.assertIn('scope=worker', cluster_info)
    self.assertIn(
        'sig=(data_in: base, w_p: base, r_p: base) -> (held: base)',
        cluster_info,
    )
    self.assertIn('Click header or box to collapse', cluster_info)

    by_name = {n.name: n for n in g.nodes}
    g_by_id = {el.get('id', ''): el for el in root_exp.iter(f'{_SVG_NS}g')}
    fifo_el = g_by_id[f"psyre_n_{by_name['worker/fifo'].id}"]
    self.assertEqual(
        fifo_el.get('data-psyre-signature'),
        'buffer(clock(w_en), base, base) -> clock(r_en)',
    )
    self.assertIn(
        'sig=(clock(w_en), base, base) -> clock(r_en)',
        fifo_el.get('data-psyre-info', ''),
    )
    when_el = g_by_id[f"psyre_n_{by_name['worker/sampled'].id}"]
    self.assertEqual(
        when_el.get('data-psyre-signature'),
        'when(base, base) -> clock(w_en)',
    )
    self.assertIn(
        'sig=(base, base) -> clock(w_en)',
        when_el.get('data-psyre-info', ''),
    )

  def test_2d_grid_elastic_ready_valid_backpressure_and_partial_expand(self):
    # Elastic 3x3 systolic mesh: forward East/South data enters a registered
    # `fby` FIFO inside each tile while backward West/North `ready` bypass is
    # combinational (`0`-delay), instantiated bottom-right -> top-left in
    # reverse topological order. Also nests mutually spanning sub-clusters
    # (`reg_file -> alu -> reg_file`) to cover `newrank=true` partial expansion.
    def elastic_mesh_prog():
      @psyre_node('mesh')
      def make_mesh():
        rows = [[None] * 3 for _ in range(3)]
        rdy_e = [[None] * 3 for _ in range(3)]
        rdy_s = [[None] * 3 for _ in range(3)]
        boxes = [[{} for _ in range(3)] for _ in range(3)]

        for r in range(2, -1, -1):
          for c in range(2, -1, -1):
            rr = (
                Stream([True, True], name=f'rr_{r}')
                if c == 2
                else rdy_e[r][c + 1]
            )
            br = (
                Stream([True, True], name=f'br_{c}')
                if r == 2
                else rdy_s[r + 1][c]
            )

            @psyre_node(f'cell_{r}_{c}')
            def make_tile(r_idx=r, c_idx=c, rgt_r=rr, bot_r=br):
              @psyre_node('link_fifos')
              def make_links():
                box = boxes[r_idx][c_idx]
                if c_idx == 0:
                  w_s = Stream([1, 2], name=f'w_{r_idx}')
                else:
                  w_s = fby(0, lambda: box['w'], name=f'hf_{r_idx}_{c_idx}')
                if r_idx == 0:
                  n_s = Stream([3, 4], name=f'n_{c_idx}')
                else:
                  n_s = fby(0, lambda: box['n'], name=f'vf_{r_idx}_{c_idx}')
                return w_s, n_s

              w_val, n_val = make_links()

              @psyre_node('pe')
              def make_pe():
                @psyre_node('reg_file')
                def rf_read():
                  acc = fby(0, lambda: rf_wr, name='rf')
                  return acc

                acc = rf_read()

                @psyre_node('alu')
                def eval_alu():
                  fire = rgt_r & bot_r
                  out_v = ifthenelse(fire, w_val + n_val + acc, acc)
                  return out_v, fire

                out_v, fire = eval_alu()

                @psyre_node('reg_file')
                def rf_write():
                  return out_v + 1

                rf_wr = rf_write()
                return out_v, fire

              out_v, fire = make_pe()
              return out_v, fire | (w_val > 0), fire | (n_val > 0)

            out_v, re_out, rs_out = make_tile()
            rows[r][c] = out_v
            rdy_e[r][c] = re_out
            rdy_s[r][c] = rs_out

        for r in range(3):
          for c in range(3):
            if c > 0:
              boxes[r][c]['w'] = rows[r][c - 1]
            if r > 0:
              boxes[r][c]['n'] = rows[r - 1][c]
        return tuple(rows[2]) + tuple(rows[r][2] for r in range(3))

      return make_mesh()

    g = build_graph(elastic_mesh_prog, optimize=False)
    for rankdir in ('LR', 'TB'):
      svg = visualize.render_svg(
          g,
          rankdir=rankdir,
          collapse_automata=True,
          expanded_automata=('mesh',),
      )
      root = ET.fromstring(svg)
      centers: dict[tuple[int, int], tuple[float, float]] = {}
      for el in root.iter(f'{_SVG_NS}g'):
        box = el.get('data-psyre-fsm-box', '')
        m = re.fullmatch(r'mesh/cell_(\d+)_(\d+)', box)
        if not m:
          continue
        path = el.find(f'{_SVG_NS}path')
        self.assertIsNotNone(path)
        pts = [
            (float(mx), float(my))
            for mx, my in re.findall(
                r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)', path.get('d', '')
            )
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        centers[(int(m.group(1)), int(m.group(2)))] = (
            0.5 * (min(xs) + max(xs)),
            0.5 * (min(ys) + max(ys)),
        )
      self.assertLen(centers, 9)
      for r in range(3):
        row_xs = [centers[(r, c)][0] for c in range(3)]
        row_ys = [centers[(r, c)][1] for c in range(3)]
        self.assertAlmostEqual(min(row_ys), max(row_ys), delta=3.0)
        self.assertEqual(row_xs, sorted(row_xs))
        self.assertGreater(row_xs[2], row_xs[0])
      for c in range(3):
        col_xs = [centers[(r, c)][0] for r in range(3)]
        col_ys = [centers[(r, c)][1] for r in range(3)]
        self.assertAlmostEqual(min(col_xs), max(col_xs), delta=3.0)
        self.assertEqual(col_ys, sorted(col_ys))
        self.assertGreater(col_ys[2], col_ys[0])

    # Partial expansion of an interior tile down to nested `reg_file`/`alu`
    # sub-clusters must render cleanly without Graphviz `init_rank` errors.
    partial_svg = visualize.render_svg(
        g,
        rankdir='LR',
        collapse_automata=True,
        expanded_automata=(
            'mesh',
            'mesh/cell_1_1',
            'mesh/cell_1_1/pe',
            'mesh/cell_1_1/pe/reg_file',
            'mesh/cell_1_1/pe/alu',
        ),
    )
    self.assertIn('<svg', partial_svg)
    self.assertIn('mesh/cell_1_1/pe/reg_file', partial_svg)
    self.assertIn('mesh/cell_1_1/pe/alu', partial_svg)

  def test_2d_grid_nested_inner_grid_cross_cell_backpressure(self):
    # Outer 2x2 elastic mesh where expanded `cell_0_0` contains a nested 2x2
    # grid `sub_0_0 .. sub_1_1`. Edges crossing between `cell_0_0/sub_*` and
    # sibling outer cells (`cell_0_1`, `cell_1_0`) must resolve via the shared
    # outer grid rather than stopping at the inner `sub` grid.
    def nested_mesh_prog():
      @psyre_node('mesh')
      def make_mesh():
        outs = [[None] * 2 for _ in range(2)]
        rdy_e = [[None] * 2 for _ in range(2)]
        rdy_s = [[None] * 2 for _ in range(2)]
        boxes = [[{} for _ in range(2)] for _ in range(2)]

        for r in range(1, -1, -1):
          for c in range(1, -1, -1):
            if c == 1:
              rr = Stream([True, True], name=f'rr_{r}')
            else:
              rr = rdy_e[r][c + 1]
            if r == 1:
              br = Stream([True, True], name=f'br_{c}')
            else:
              br = rdy_s[r + 1][c]

            if r == 0 and c == 0:
              @psyre_node('cell_0_0')
              def make_nested_cell(rgt_r=rr, bot_r=br):
                s_out = [[None] * 2 for _ in range(2)]
                s_re = [[None] * 2 for _ in range(2)]
                s_rs = [[None] * 2 for _ in range(2)]
                s_box = [[{} for _ in range(2)] for _ in range(2)]
                for sr in range(1, -1, -1):
                  for sc in range(1, -1, -1):
                    sr_r = rgt_r if sc == 1 else s_re[sr][sc + 1]
                    sb_r = bot_r if sr == 1 else s_rs[sr + 1][sc]

                    @psyre_node(f'sub_{sr}_{sc}')
                    def make_sub(sr_i=sr, sc_i=sc, e_r=sr_r, s_r=sb_r):
                      sb = s_box[sr_i][sc_i]
                      if sc_i == 0:
                        w_in = Stream([1, 2], name=f'sw_{sr_i}')
                      else:
                        w_in = fby(0, lambda: sb['w'], name=f'sh_{sr_i}_{sc_i}')
                      if sr_i == 0:
                        n_in = Stream([3, 4], name=f'sn_{sc_i}')
                      else:
                        n_in = fby(0, lambda: sb['n'], name=f'sv_{sr_i}_{sc_i}')
                      fire = e_r & s_r
                      val = ifthenelse(fire, w_in + n_in, w_in)
                      return val, fire | (w_in > 0), fire | (n_in > 0)

                    sv, sre, srs = make_sub()
                    s_out[sr][sc] = sv
                    s_re[sr][sc] = sre
                    s_rs[sr][sc] = srs
                for sr in range(2):
                  for sc in range(2):
                    if sc > 0:
                      s_box[sr][sc]['w'] = s_out[sr][sc - 1]
                    if sr > 0:
                      s_box[sr][sc]['n'] = s_out[sr - 1][sc]
                return s_out[0][1], s_out[1][0], s_re[0][0], s_rs[0][0]

              out_e, out_s, re_out, rs_out = make_nested_cell()
              outs[0][0] = (out_e, out_s)
              rdy_e[0][0] = re_out
              rdy_s[0][0] = rs_out
              continue

            @psyre_node(f'cell_{r}_{c}')
            def make_leaf_cell(r_i=r, c_i=c, rgt_r=rr, bot_r=br):
              box = boxes[r_i][c_i]
              if c_i == 0:
                w_in = Stream([1, 2], name=f'ow_{r_i}')
              else:
                w_in = fby(0, lambda: box['w'], name=f'oh_{r_i}_{c_i}')
              if r_i == 0:
                n_in = Stream([3, 4], name=f'on_{c_i}')
              else:
                n_in = fby(0, lambda: box['n'], name=f'ov_{r_i}_{c_i}')
              fire = rgt_r & bot_r
              val = ifthenelse(fire, w_in + n_in, w_in)
              return val, fire | (w_in > 0), fire | (n_in > 0)

            ov, re_out, rs_out = make_leaf_cell()
            outs[r][c] = (ov, ov)
            rdy_e[r][c] = re_out
            rdy_s[r][c] = rs_out

        boxes[0][1]['w'] = outs[0][0][0]
        boxes[1][0]['n'] = outs[0][0][1]
        boxes[1][1]['w'] = outs[1][0][0]
        boxes[1][1]['n'] = outs[0][1][1]
        return (outs[0][1][0], outs[1][0][1], outs[1][1][0])

      return make_mesh()

    g = build_graph(nested_mesh_prog, optimize=False)

    def box_centers(svg_text: str) -> dict[str, tuple[float, float]]:
      root = ET.fromstring(svg_text)
      out: dict[str, tuple[float, float]] = {}
      for el in root.iter(f'{_SVG_NS}g'):
        box = el.get('data-psyre-fsm-box', '')
        if not box:
          continue
        path = el.find(f'{_SVG_NS}path')
        if path is None:
          continue
        pts = [
            (float(mx), float(my))
            for mx, my in re.findall(
                r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)', path.get('d', '')
            )
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out[box] = (0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)))
      return out

    # Expand outer `mesh` and `mesh/cell_0_0`: nested `sub_*` grid keeps its
    # 2D order and sibling outer `cell_0_1` stays strictly right of `sub_0_1`
    # while `cell_1_0` stays strictly below `sub_1_0`.
    svg = visualize.render_svg(
        g,
        rankdir='LR',
        collapse_automata=True,
        expanded_automata=('mesh', 'mesh/cell_0_0'),
    )
    centers = box_centers(svg)
    self.assertLess(
        centers['mesh/cell_0_0/sub_0_0'][0],
        centers['mesh/cell_0_0/sub_0_1'][0],
    )
    self.assertLess(
        centers['mesh/cell_0_0/sub_0_0'][1],
        centers['mesh/cell_0_0/sub_1_0'][1],
    )
    self.assertLess(
        centers['mesh/cell_0_0/sub_0_1'][0],
        centers['mesh/cell_0_1'][0],
    )
    self.assertLess(
        centers['mesh/cell_0_0/sub_1_0'][1],
        centers['mesh/cell_1_0'][1],
    )

    # Check rendered SVG edge styling: `cell_0_1 -> cell_0_0/sub_0_1` is dashed
    # purple backpressure and `cell_0_0/sub_0_1 -> cell_0_1` is solid forward
    # data (matching the shared outer `mesh` grid).
    root = ET.fromstring(svg)
    box_key = {
        el.get('data-psyre-fsm-box', ''): el.get('data-psyre-key', '')
        for el in root.iter(f'{_SVG_NS}g')
        if el.get('data-psyre-fsm-box')
    }
    sub01_key = box_key['mesh/cell_0_0/sub_0_1']
    cell01_key = box_key['mesh/cell_0_1']
    back_strokes = []
    fwd_strokes = []
    for grp in root.iter(f'{_SVG_NS}g'):
      if grp.get('class') != 'edge':
        continue
      path = grp.find(f'.//{_SVG_NS}path')
      if path is None:
        continue
      src_key = grp.get('data-psyre-src', '')
      dst_key = grp.get('data-psyre-dst', '')
      stroke_info = (
          path.get('stroke', '').lower(),
          bool(path.get('stroke-dasharray')),
      )
      if src_key == cell01_key and dst_key == sub01_key:
        back_strokes.append(stroke_info)
      elif src_key == sub01_key and dst_key == cell01_key:
        fwd_strokes.append(stroke_info)
    self.assertIn(('#7c3aed', True), back_strokes)
    self.assertIn(('#334155', False), fwd_strokes)

    # Expanding an inner cell (`mesh/cell_0_0/sub_0_1`) also preserves outer
    # ordering (`cell_0_1` stays right of `sub_0_0` and `cell_1_1` right of
    # `cell_1_0`).
    svg_inner_exp = visualize.render_svg(
        g,
        rankdir='LR',
        collapse_automata=True,
        expanded_automata=('mesh', 'mesh/cell_0_0', 'mesh/cell_0_0/sub_0_1'),
    )
    centers_inner = box_centers(svg_inner_exp)
    self.assertLess(
        centers_inner['mesh/cell_0_0/sub_0_0'][0],
        centers_inner['mesh/cell_0_1'][0],
    )
    self.assertLess(
        centers_inner['mesh/cell_1_0'][0],
        centers_inner['mesh/cell_1_1'][0],
    )

  def test_same_name_chains_link_causal_stages_not_parallel_ops(self):
    @psyre_comb
    def slice_op(v, idx):
      return v + idx

    def prog():
      x = Stream([1, 2, 3], name='x')
      # 1. Parallel independent ops sharing one custom local name must NOT be
      #    serialized into a rank staircase.
      par = tuple(slice_op(x, i, name='slice_op') for i in range(8))
      # 2. Genuine 3-stage causal pipeline (including `fby -> comb -> fby`)
      #    sharing custom name `'pipe'` stays collinear.
      p0 = fby(0, x, name='pipe')
      mid = p0 + 1
      p1 = fby(0, mid, name='pipe')
      p2 = fby(0, p1, name='pipe')
      # 3. Two independent 2-stage pipelines sharing `'lane'` get distinct
      #    DOT groups and no cross-lane invisible edge.
      a0 = fby(0, x, name='lane')
      a1 = fby(0, a0, name='lane')
      b0 = fby(0, x, name='lane')
      b1 = fby(0, b0, name='lane')
      return par, p2, a1, b1

    g = build_graph(prog, optimize=False)
    dot_src = visualize.build_pydot(g, rankdir='LR').to_string()

    # No `same_name` group or invisible serialization edges for parallel ops.
    self.assertNotIn('_slice_op"', dot_src)
    slice_ids = [n.id for n in g.nodes if n.name == 'slice_op']
    self.assertLen(slice_ids, 8)
    for sid in slice_ids:
      self.assertNotRegex(
          dot_src, rf'\bn_{sid}\b[^\n]*group="same_name_'
      )

    # All 3 `'pipe'` stages share one group and have 2 invisible edges.
    pipe_ids = [n.id for n in g.nodes if n.name == 'pipe']
    self.assertLen(pipe_ids, 3)
    pipe_groups = set()
    for pid in pipe_ids:
      m = re.search(rf'\bn_{pid}\b[^\n]*group="([^"]+)"', dot_src)
      self.assertIsNotNone(m)
      pipe_groups.add(m.group(1))
    self.assertLen(pipe_groups, 1)
    for u_id, v_id in zip(pipe_ids, pipe_ids[1:]):
      self.assertRegex(
          dot_src, rf'\bn_{u_id}\s*->\s*n_{v_id}\b[^\n]*invis'
      )

    # The two independent `'lane'` pipelines get 2 distinct groups and no
    # cross-lane link between `a1` and `b0`.
    lane_ids = [n.id for n in g.nodes if n.name == 'lane']
    self.assertLen(lane_ids, 4)
    lane_groups = []
    for lid in lane_ids:
      m = re.search(rf'\bn_{lid}\b[^\n]*group="([^"]+)"', dot_src)
      self.assertIsNotNone(m)
      lane_groups.append(m.group(1))
    self.assertEqual(lane_groups[0], lane_groups[1])
    self.assertEqual(lane_groups[2], lane_groups[3])
    self.assertNotEqual(lane_groups[0], lane_groups[2])
    self.assertNotRegex(
        dot_src, rf'\bn_{lane_ids[1]}\s*->\s*n_{lane_ids[2]}\b[^\n]*invis'
    )

  def test_wide_scope_signature_tooltip_summarized_and_large_view_bounds(self):
    def wide_prog():
      ins = tuple(Stream(name=f'port_in_{i:02d}') for i in range(20))

      @psyre_node('wide_block')
      def wide_block(*xs):
        return tuple(x + 1 for x in xs)

      return wide_block(*ins)

    g_wide = build_graph(wide_prog, optimize=False)
    svg = visualize.render_svg(g_wide, collapse_automata=True)
    root = ET.fromstring(svg)
    box_el = next(
        el
        for el in root.iter(f'{_SVG_NS}g')
        if el.get('data-psyre-fsm-box') == 'wide_block'
        and el.get('id', '').startswith('psyre_fsm_box_')
    )
    full_sig = box_el.get('data-psyre-signature', '')
    box_info = box_el.get('data-psyre-info', '')
    # Full signature stays intact on `data-psyre-signature`.
    self.assertIn('xs[0]: base', full_sig)
    self.assertIn('xs[19]: base', full_sig)
    self.assertIn('out[19]: base', full_sig)
    # Tooltip summarizes wide port lists concisely.
    self.assertIn('… +17 more', box_info)
    self.assertLess(len(box_info), len(full_sig))

    # Non-grid views exceeding 200 visible nodes apply conservative `mclimit`.
    @psyre_comb
    def tap(v, idx):
      return v + idx

    def big_flat_prog():
      x = Stream([1], name='x')
      return tuple(tap(x, i, name='tap') for i in range(210))

    g_big = build_graph(big_flat_prog, optimize=False)
    dot_big = visualize.build_pydot(g_big, rankdir='LR').to_string()
    self.assertIn('mclimit=0.25', dot_big)
    self.assertNotIn('_tap"', dot_big)

  def test_shift_and_auto_buffer_visualization(self):
    """Renders `shift (k)`, `auto` buffer plans, and Moore cycles."""
    def prog():
      data = Stream([1, 2, 3, 4], period=[5], name='data')
      c = Stream([True, False, True, True], name='c')
      x = when(P('(tftffttf)*'), data)
      fifo_y = auto(x, to=P('(ft)*'), name='adapt_fifo')
      sr_y = shift(fifo_y, stages=2, name='pipe_sr')
      buf_sr = auto(when(c, data), delay=1, name='align_sr')
      wire_y = auto(buf_sr, name='wire_buf')
      # Cyclic pure Moore buffer (must NOT be highlighted as a causality cycle).
      sel_init = with_clock(Stream(P('t(f)*')), P('(tf)*'))
      loop_in = merge(sel_init, Stream(1), lambda: back)
      b1 = auto(loop_in, to=P('(ft)*'), ordering='moore', name='moore_b1')
      back = auto(b1 + 10, to=P('f2(tf)*'), ordering='moore', name='moore_b2')
      return (sr_y, wire_y, b1)

    g = build_graph(prog, timing=Timing.SYNC)
    svg = visualize.render_svg(g, rankdir='LR')
    root = ET.fromstring(svg)
    by_name = {n.name: n for n in g.nodes}
    g_by_id = {el.get('id', ''): el for el in root.iter(f'{_SVG_NS}g')}

    sr_el = g_by_id[f"psyre_n_{by_name['pipe_sr'].id}"]
    self.assertIn('stages=2', sr_el.get('data-psyre-info', ''))
    self.assertEqual(sr_el.get('data-psyre-kind'), 'shift')
    sr_text = ''.join(sr_el.itertext())
    self.assertIn('pipe_sr (2)', sr_text)
    sr_poly = sr_el.find(f'{_SVG_NS}polygon')
    self.assertIsNotNone(sr_poly)
    self.assertEqual(sr_poly.get('data-psyre-shape'), 'shift-reg-trapezoid')
    sr_xml = ET.tostring(sr_el, encoding='unicode')
    self.assertIn('psyre-shift-reg-wing', sr_xml)
    self.assertIn('psyre-shift-reg-divider', sr_xml)
    self.assertIn('psyre-fby-hat', sr_xml)
    svg_tb = visualize.render_svg(g, rankdir='TB')
    self.assertIn('data-psyre-shape="shift-reg-trapezoid"', svg_tb)
    self.assertIn('psyre-shift-reg-wing', svg_tb)
    html_out = visualize.render_html(g, collapse_automata=False)
    self.assertIn('shift (∨»)', html_out)

    fifo_el = g_by_id[f"psyre_n_{by_name['adapt_fifo'].id}"]
    self.assertIn(
        'plan=fifo(size=1, mealy)', fifo_el.get('data-psyre-info', '')
    )
    self.assertIn('adapt_fifo (1, mealy)', ''.join(fifo_el.itertext()))

    buf_sr_el = g_by_id[f"psyre_n_{by_name['align_sr'].id}"]
    self.assertIn('plan=shift(stages=1)', buf_sr_el.get('data-psyre-info', ''))
    self.assertIn('align_sr (sr:1)', ''.join(buf_sr_el.itertext()))

    wire_el = g_by_id[f"psyre_n_{by_name['wire_buf'].id}"]
    self.assertIn('plan=wire', wire_el.get('data-psyre-info', ''))
    self.assertIn('clock=f(t)* >> clock(c)', wire_el.get('data-psyre-info', ''))
    self.assertIn('wire_buf (wire)', ''.join(wire_el.itertext()))
    # Activity cluster label must match node clock without double-printing it.
    self.assertIn('clock: f(t)* &gt;&gt; clock(c)', svg)
    self.assertNotIn('shift(c, 1)', svg)

    # Scoped @psyre_node on a left-shifted dependent clock keeps cluster labels,
    # expanded scope tooltips, and collapsed box tooltips consistent.
    @psyre_node('shifted_scope')
    def shifted_scope(inp):
      return inp + 1

    def scoped_shifted_prog():
      data = Stream([1, 2, 3, 4], period=[5], name='data')
      c = Stream([True, False, True, True], name='c')
      shifted = shift(when(c, data), stages=1, name='sr_c')
      return shifted_scope(shifted)

    g_scoped = build_graph(scoped_shifted_prog, timing=Timing.SYNC)
    svg_expanded = visualize.render_svg(
        g_scoped, rankdir='LR', collapse_automata=False
    )
    self.assertIn('clock: f(t)* &gt;&gt; clock(c)', svg_expanded)
    self.assertNotIn('shift(c, 1)', svg_expanded)
    root_exp = ET.fromstring(svg_expanded)
    scope_cluster = next(
        el
        for el in root_exp.iter(f'{_SVG_NS}g')
        if el.get('id', '').startswith('psyre_fsm_cluster_')
    )
    self.assertIn(
        'clock=f(t)* >> clock(c)', scope_cluster.get('data-psyre-info', '')
    )

    svg_collapsed = visualize.render_svg(
        g_scoped, rankdir='LR', collapse_automata=True
    )
    self.assertNotIn('shift(c, 1)', svg_collapsed)
    root_col = ET.fromstring(svg_collapsed)
    scope_box = next(
        el
        for el in root_col.iter(f'{_SVG_NS}g')
        if el.get('id', '').startswith('psyre_fsm_box_')
    )
    self.assertIn(
        'clock=f(t)* >> clock(c)', scope_box.get('data-psyre-info', '')
    )

    # Polymorphic left-shifted dependent clock suppresses matching shift, while
    # reset-scoped leading delay preserves `shift` to match node tooltips.
    def poly_and_reset_shifted_prog():
      a = ClockVar('a')
      c = Stream([True, False, True, True], name='c')
      s = Stream([1, 2, 3], period=[4], name='s', clock=a)
      poly_shifted = shift(when(c, s), stages=1, name='poly_sr') + 1
      r = Stream.on_base([False, False, True, False], name='r')
      c_base = Stream.on_base([True, False, True, True], name='c_base')
      x_base = Stream.on_base([1, 2, 3, 4], name='x_base')
      with reset(r):
        rst_shifted = (
            when(
                shift(c_base, stages=1),
                shift(x_base, stages=1),
            )
            + 1
        )
      return (poly_shifted, rst_shifted)

    g_pr = build_graph(
        poly_and_reset_shifted_prog, timing=Timing.SYNC, optimize=False
    )
    svg_pr = visualize.render_svg(g_pr, rankdir='LR')
    self.assertIn('clock: f(t)* &gt;&gt; ?a &gt;&gt; clock(c)', svg_pr)
    self.assertNotIn('shift(c, 1)', svg_pr)
    self.assertIn('clock: f(t)* &gt;&gt; clock(shift(c_base, 1))', svg_pr)

    # Cyclic Moore buffers break causality cycles cleanly (no CAUSALITY_CYCLE).
    for nm in ('moore_b1', 'moore_b2'):
      el = g_by_id[f'psyre_n_{by_name[nm].id}']
      self.assertNotIn('CAUSALITY_CYCLE', el.get('data-psyre-info', ''))
      self.assertIn('plan=fifo(size=1, moore)', el.get('data-psyre-info', ''))

  def test_polymorphic_clusters_and_moore_box_back_edges(self):
    """Keeps polymorphic clock clusters distinct and classifies Moore edges."""
    def poly_prog():
      a = ClockVar('a')
      b = ClockVar('b')
      s1 = Stream([1, 2, 3], period=[4], name='s1', clock=a)
      s2 = Stream([10, 20, 30], period=[40], name='s2', clock=b)
      y1 = when(P('(tf)*'), s1) + 1
      y2 = when(P('(tf)*'), s2) + 2
      y3 = when(P('(tf)*'), counter(1)) + 3
      return (y1, y2, y3)

    g_poly = build_graph(poly_prog, timing=Timing.SYNC)
    svg_poly = visualize.render_svg(g_poly, rankdir='LR')
    # Distinct polymorphic variables must render as separate clock clusters.
    self.assertIn('clock: ?a &gt;&gt; (tf)*', svg_poly)
    self.assertIn('clock: ?b &gt;&gt; (tf)*', svg_poly)
    self.assertIn('clock: (tf)*', svg_poly)

    # Concrete Moore buffer data edge is delayed, and collapsed @psyre_node box
    # breaking a feedback loop via shift marks the incoming edge back-edge.
    @psyre_node('stage')
    def delayed_stage(inp):
      return shift(inp, stages=1, name='inner_sr')

    def box_prog():
      p_in = Stream.on_base(
          Stream([True, False], period=[True, False]), name='p_in'
      )
      p_out = ~p_in
      loop_val = merge(p_in, Stream(1), lambda: b_out)
      b_out = psyre_buffer(
          when(p_in, loop_val),
          p_in,
          p_out,
          size=1,
          ordering='moore',
          name='conc_moore',
      )
      fb = delayed_stage(
          merge(P('t(f)*'), Stream(1), lambda: fb + 1)
      )
      return (b_out, fb)

    g_box = build_graph(box_prog, timing=Timing.SYNC, optimize=False)
    svg_box = visualize.render_svg(g_box, rankdir='LR')
    dot_box = visualize.build_pydot(g_box, rankdir='LR').to_string()
    self.assertNotIn('CAUSALITY_CYCLE', svg_box)
    # Concrete Moore buffer data port 0 is classified as delayed (dashed).
    delayed_infos = [e.get('info', '') for e in _delayed_edges(svg_box)]
    self.assertTrue(
        any('-> conc_moore.delayed_next' in info for info in delayed_infos),
        msg=f'Missing delayed conc_moore edge in {delayed_infos}',
    )
    moore_nid = next(
        n.id for n in g_box.nodes if n.name.endswith('conc_moore')
    )
    self.assertTrue(
        any(
            f'n_{moore_nid}' in line and '#7C3AED' in line and 'dashed' in line
            for line in dot_box.splitlines()
        ),
        msg='Expected dashed #7C3AED back-edge on conc_moore data port.',
    )

    # Collapsed `@psyre_node('stage')` box breaking a feedback loop via
    # `shift` marks its incoming feedback edge as a dashed `#7C3AED`
    # back-edge (`is_box_back_edge`).
    svg_col = visualize.render_svg(
        g_box, rankdir='LR', collapse_automata=True
    )
    dot_col = visualize.build_pydot(
        g_box, rankdir='LR', collapse_automata=True
    ).to_string()
    self.assertNotIn('CAUSALITY_CYCLE', svg_col)
    self.assertTrue(
        any(
            'box_' in line and '#7C3AED' in line and 'dashed' in line
            for line in dot_col.splitlines()
        ),
        msg='Expected dashed #7C3AED back-edge entering collapsed stage box.',
    )
    col_edges = _parse_edge_metadata(svg_col)
    self.assertTrue(
        any('-> stage' in e.get('info', '') for e in col_edges),
        msg=f'Expected collapsed stage box target in {col_edges}',
    )

  def test_wavefront_2d_grid_keeps_heterogeneous_cells_aligned_without_refs(
      self,
  ):
    step1 = delay(1)

    @psyre_node('mesh')
    def wavefront_mesh():
      row_in = [
          Stream([1, 2], name=f'r{i}')
          if i == 0
          else shift(Stream([1, 2], name=f'r{i}'), stages=i)
          for i in range(4)
      ]
      col_in = [
          Stream([3, 4], name=f'c{j}')
          if j == 0
          else shift(Stream([3, 4], name=f'c{j}'), stages=j)
          for j in range(4)
      ]
      mode = Stream([True, False], name='mode')
      mode_row = [mode]
      for j in range(1, 4):
        mode_row.append(shift(mode_row[-1], stages=1, name=f'mode_col_{j}'))

      with reset(Stream(False)):
        grid = []
        for i in range(4):
          if i > 0:
            mode_row = [when(step1, m) for m in mode_row]
          row_out = []
          for j in range(4):
            r_s = row_in[i] if j == 0 else row_out[j - 1][0]
            c_s = col_in[j] if i == 0 else grid[i - 1][j][1]
            ps_s = None if i == 0 else when(step1, grid[i - 1][j][2])
            m_s = mode_row[j]

            @psyre_node(f'pe_{i}_{j}')
            def pe(a, b, m, ps, *, east=j < 3, south=i < 3):
              acc = fby(0, lambda: nxt, name='acc')
              val = ifthenelse(m, a + b, acc)
              nxt = val if ps is None else val + ps
              out_r = shift(a, stages=1, name='row_reg') if east else a
              out_c = shift(b, stages=1, name='col_reg') if south else b
              return out_r, out_c, nxt

            row_out.append(pe(r_s, c_s, m_s, ps_s))
          grid.append(row_out)
      return tuple(cell[2] for cell in grid[-1])

    g = build_graph(wavefront_mesh, timing=Timing.SYNC)
    # Expanding `mesh` shows all 16 PEs plus >20 `when(delay(1), ...)` glue
    # nodes; `pe_3_3` has `base_act = f6(t)*` while `pe_0_0..pe_3_2` have
    # `base` due to their `shift` outputs.
    svg = visualize.render_svg(
        g, rankdir='LR', collapse_automata=True, expanded_automata=('mesh',)
    )
    self.assertNotIn('↪ ', svg)
    self.assertNotIn('clock: f6(t)*', svg)
    self.assertNotIn('clock: f3(t)*', svg)

    root = ET.fromstring(svg)
    centers: dict[tuple[int, int], tuple[float, float]] = {}
    pe33_info = ''
    for el in root.iter(f'{_SVG_NS}g'):
      box = el.get('data-psyre-fsm-box', '')
      m = re.fullmatch(r'mesh/pe_(\d+)_(\d+)', box)
      if not m or not el.get('id', '').startswith('psyre_fsm_box_'):
        continue
      if box == 'mesh/pe_3_3':
        pe33_info = el.get('data-psyre-info', '')
      path = el.find(f'{_SVG_NS}path')
      self.assertIsNotNone(path)
      pts = [
          (float(mx), float(my))
          for mx, my in re.findall(
              r'(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)', path.get('d', '')
          )
      ]
      centers[(int(m.group(1)), int(m.group(2)))] = (
          0.5 * (min(p[0] for p in pts) + max(p[0] for p in pts)),
          0.5 * (min(p[1] for p in pts) + max(p[1] for p in pts)),
      )
    self.assertLen(centers, 16)
    self.assertIn('clock=f6(t)*', pe33_info)
    for i in range(4):
      row_ys = [centers[(i, j)][1] for j in range(4)]
      row_xs = [centers[(i, j)][0] for j in range(4)]
      self.assertAlmostEqual(min(row_ys), max(row_ys), delta=2.0)
      self.assertEqual(row_xs, sorted(row_xs))
      self.assertGreater(row_xs[-1], row_xs[0])
    for j in range(4):
      col_xs = [centers[(i, j)][0] for i in range(4)]
      col_ys = [centers[(i, j)][1] for i in range(4)]
      self.assertAlmostEqual(min(col_xs), max(col_xs), delta=2.0)
      self.assertEqual(col_ys, sorted(col_ys))
      self.assertGreater(col_ys[-1], col_ys[0])

    # Expanding one interior PE still shows its own inner `clock: f3(t)*` box.
    svg_pe12 = visualize.render_svg(
        g,
        rankdir='LR',
        collapse_automata=True,
        expanded_automata=('mesh', 'mesh/pe_1_2'),
    )
    self.assertNotIn('↪ ', svg_pe12)
    self.assertIn('clock: f3(t)*', svg_pe12)

    # Fully expanding the 4x4 mesh also renders without dangling net-ref stubs.
    svg_full = visualize.render_svg(g, rankdir='LR', collapse_automata=False)
    self.assertNotIn('↪ ', svg_full)
    self.assertIn('clock: f5(t)*', svg_full)
    self.assertIn('clock=f6(t)*', svg_full)

    # Collapsed `mesh` deduplicates repeated unnamed `[False][True]*` selectors
    # into a single inline port instead of one pin per `when(delay(1), ...)`.
    svg_col = visualize.render_svg(g, rankdir='LR', collapse_automata=True)
    root_col = ET.fromstring(svg_col)
    inline_delay_stubs = [
        el
        for el in root_col.iter(f'{_SVG_NS}g')
        if el.get('data-psyre-kind') == 'static_stream'
        and '[False][True]*' in ''.join(el.itertext())
    ]
    self.assertLen(inline_delay_stubs, 1)

  def test_compact_pruning_embed_document_and_max_workers(self):
    def nested_sys():
      x = Stream([1, 2, 3], name='x')

      @psyre_node('leaf_a')
      def leaf_a(v):
        return fby(0, v) + 1

      @psyre_node('leaf_b')
      def leaf_b(v):
        return fby(0, v) + 2

      @psyre_node('outer')
      def outer(v):
        return leaf_a(v) + leaf_b(v)

      @psyre_node('side')
      def side(v):
        return v + 3

      return outer(x) + side(x)

    def _parse_js_lists(html_text: str) -> tuple[list[str], list[str]]:
      m_pfx = re.search(
          r'const allPrefixes = (\[[^\n]*\]), allPrefixSet', html_text
      )
      m_keys = re.search(
          r'const availableKeys = (\[[^\n]*\]), availableKeySet', html_text
      )
      self.assertIsNotNone(m_pfx)
      self.assertIsNotNone(m_keys)
      return json.loads(m_pfx.group(1)), json.loads(m_keys.group(1))

    g = build_graph(nested_sys, timing=Timing.SYNC)

    # Default unpruned render preserves legacy JS hooks and fragment output.
    html_default = visualize.render_html(g, max_workers=1)
    self.assertFalse(html_default.startswith('<!DOCTYPE html>'))
    self.assertIn('let bestKey = encodeStateKey(curPrefixes)', html_default)
    self.assertIn(
        'switchView(encodeStateKey(allPrefixes), "Expanded all blocks")',
        html_default,
    )

    # skip_prefix_roots keeps `outer` expandable while pruning `outer/leaf_*`,
    # and max_workers=1 runs sequentially without spawning ThreadPoolExecutor.
    with mock.patch.object(
        visualize.concurrent.futures,
        'ThreadPoolExecutor',
        side_effect=AssertionError('max_workers=1 must run sequentially'),
    ):
      viz = visualize.visualize_graph(
          g,
          skip_prefix_roots=('outer',),
          embed_document=True,
          max_workers=1,
      )
    self.assertTrue(viz.html.startswith('<!DOCTYPE html>\n'))
    self.assertTrue(viz.html.endswith('</html>\n'))
    self.assertIn('.psyre-viz-card{margin:0!important;}', viz.html)
    self.assertIn(
        'switchView("outer|side", "Expanded available blocks")', viz.html
    )
    self.assertIn('if (bestLen === Infinity)', viz.html)
    kept_pfxs, avail_keys = _parse_js_lists(viz.html)
    self.assertEqual(kept_pfxs, ['outer', 'side'])
    self.assertIn('outer|side', avail_keys)
    self.assertFalse(any('outer/' in k for k in avail_keys))
    self.assertIn('data-act="expand-all"', viz.html)
    # save_html() on embed_document=True does not emit duplicate DOCTYPEs.
    with open(viz.save_html(), encoding='utf-8') as f:
      self.assertEqual(f.read().count('<!DOCTYPE html>'), 1)

    # collapse_automata=False expands kept prefixes even with
    # include_expand_all=False, leaving pruned leaves collapsed and still
    # omitting the Expand All button.
    viz_open = visualize.visualize_graph(
        g,
        collapse_automata=False,
        skip_prefix_roots=('outer',),
        include_expand_all=False,
        max_workers=1,
    )
    self.assertIn('data-psyre-fsm-cluster="outer"', viz_open.svg)
    self.assertIn('data-psyre-fsm-cluster="side"', viz_open.svg)
    self.assertIn('data-psyre-fsm-box="outer/leaf_a"', viz_open.svg)
    self.assertIn('setExpandedFromKey("outer|side")', viz_open.html)
    self.assertNotIn('data-act="expand-all"', viz_open.html)

    # include_expand_all=False omits multi-branch unions while preserving
    # ancestor-closed single-branch nested paths.
    html_no_all = visualize.render_html(
        g, include_expand_all=False, max_workers=1
    )
    _, keys_no_all = _parse_js_lists(html_no_all)
    self.assertEqual(
        keys_no_all,
        ['', 'outer', 'outer|outer/leaf_a', 'outer|outer/leaf_b', 'side'],
    )
    self.assertNotIn('data-act="expand-all"', html_no_all)
    self.assertIn('data-act="collapse-all"', html_no_all)

    # skip_exact_prefixes preserves unpruned siblings; a single remaining branch
    # still omits Expand All when include_expand_all=False, and pruning all
    # omits both hierarchy buttons while keeping the legend swatch.
    html_partial = visualize.render_html(
        g,
        skip_exact_prefixes=('outer',),
        include_expand_all=False,
        max_workers=1,
    )
    self.assertEqual(_parse_js_lists(html_partial), (['side'], ['', 'side']))
    self.assertNotIn('data-act="expand-all"', html_partial)
    html_exact = visualize.render_html(
        g, skip_exact_prefixes=('outer', 'side'), max_workers=1
    )
    self.assertEqual(_parse_js_lists(html_exact)[0], [])
    self.assertNotIn('data-act="expand-all"', html_exact)
    self.assertNotIn('data-act="collapse-all"', html_exact)
    self.assertIn('automaton / node', html_exact)

    # Direct SchematicBundle: default include_expand_all=True preserves the
    # Expand All button for partial-view callers, while include_expand_all=False
    # omits it, and placeholder-like prefix names cannot re-expand in JS.
    base_view = gui.SchematicView(raw_svg=viz.svg, dot_src=viz.dot)
    legacy_html = gui.render_bundle_html(
        gui.SchematicBundle(
            views={'': base_view},
            fsm_prefixes=('a', 'b'),
        )
    )
    self.assertIn('data-act="expand-all"', legacy_html)
    self.assertIn(
        'switchView(encodeStateKey(allPrefixes), "Expanded all blocks")',
        legacy_html,
    )
    direct_embed = gui.render_bundle_html(
        gui.SchematicBundle(
            views={'': base_view},
            fsm_prefixes=('__EXPAND_ALL_MSG__',),
            embed_document=True,
            has_pruned_prefixes=True,
            include_expand_all=False,
        )
    )
    self.assertTrue(direct_embed.startswith('<!DOCTYPE html>\n'))
    self.assertNotIn('data-act="expand-all"', direct_embed)
    self.assertIn('automaton / node', direct_embed)
    self.assertEqual(_parse_js_lists(direct_embed)[0], ['__EXPAND_ALL_MSG__'])

    # Filter normalization handles slashes, raw vs `%25`-encoded `%`, and
    # rejects bare strings; pruning an active initial prefix raises ValueError.
    # pylint: disable=protected-access
    norm = visualize._normalize_prefix_filters
    avail = ('outer', 'outer/leaf_a', 'rate%251', 'rate%251/sub')
    self.assertEqual(norm(('/outer/', '/', ''), avail), frozenset({'outer'}))
    self.assertEqual(
        norm(('rate%1', '/rate%1//sub/'), avail),
        frozenset({'rate%251', 'rate%251/sub'}),
    )
    self.assertEqual(norm(('rate%251',), avail), frozenset({'rate%251'}))
    # pylint: enable=protected-access
    with self.assertRaisesRegex(TypeError, 'skip_prefix_roots'):
      visualize.visualize_graph(g, skip_prefix_roots='outer')
    with self.assertRaisesRegex(TypeError, 'skip_exact_prefixes'):
      visualize.visualize_graph(g, skip_exact_prefixes='outer')
    with self.assertRaisesRegex(ValueError, 'Cannot prune active initial view'):
      visualize.visualize_graph(
          g,
          expanded_automata=('outer/leaf_a',),
          skip_prefix_roots=('outer',),
      )
    with self.assertRaisesRegex(TypeError, 'max_workers'):
      visualize.visualize_graph(g, max_workers=True)
    with self.assertRaisesRegex(ValueError, 'max_workers'):
      visualize.visualize_graph(g, max_workers=0)

    # max_expand_depth prunes scopes before invoking Graphviz `dot`, and
    # composes with max_expand_all_nodes to omit simultaneous union views.
    with mock.patch.object(
        visualize, '_run_dot_svg', wraps=visualize._run_dot_svg
    ) as dot_spy:
      html_d0 = visualize.render_html(g, max_expand_depth=0, max_workers=1)
      self.assertEqual(dot_spy.call_count, 1)
      dot_spy.reset_mock()
      html_d1 = visualize.render_html(
          g, max_expand_depth=1, max_expand_all_nodes=0, max_workers=1
      )
      self.assertEqual(dot_spy.call_count, 3)
      dot_spy.reset_mock()
      html_d1_all = visualize.render_html(
          g,
          max_expand_depth=1,
          max_expand_all_nodes=len(g.nodes),
          max_workers=1,
      )
      self.assertEqual(dot_spy.call_count, 4)
    self.assertEqual(_parse_js_lists(html_d0), ([], ['']))
    self.assertIn('automaton / node', html_d0)
    self.assertEqual(
        _parse_js_lists(html_d1),
        (['outer', 'side'], ['', 'outer', 'side']),
    )
    self.assertNotIn('data-act="expand-all"', html_d1)
    self.assertIn('outer|side', _parse_js_lists(html_d1_all)[1])
    self.assertIn('data-act="expand-all"', html_d1_all)
    self.assertIn('aria-valuemax', html_d1)
    self.assertIn('formatPct(scale)', html_d1)

    with self.assertRaisesRegex(ValueError, 'Cannot prune active initial view'):
      visualize.visualize_graph(
          g, expanded_automata=('outer/leaf_a',), max_expand_depth=1
      )
    for kwarg in ('max_expand_depth', 'max_expand_all_nodes'):
      with self.assertRaisesRegex(TypeError, kwarg):
        visualize.visualize_graph(g, **{kwarg: False})
      with self.assertRaisesRegex(ValueError, kwarg):
        visualize.visualize_graph(g, **{kwarg: -1})

  def test_hierarchical_breadcrumb_drilldown_and_deduplication(self):
    @psyre_node('alu')
    def alu(x):
      return fby(0, (x + 1) * 2)

    @psyre_node('pe')
    def pe(x):
      return alu(x) + 3

    @psyre_node('tile')
    def tile(x):
      c0 = pe(x, name='cell_0_0')
      c1 = pe(c0, name='cell_0_1')
      return c0 + c1

    @psyre_node('array')
    def array(x):
      t00 = tile(x, name='tile_0_0')
      t01 = tile(t00, name='tile_0_1')
      t10 = tile(t00, name='tile_1_0')
      t11 = tile(t01 + t10, name='tile_1_1')
      return t11

    pe_graph = build_graph(lambda: pe(Stream(name='x')), timing=Timing.SYNC)
    tile_graph = build_graph(lambda: tile(Stream(name='x')), timing=Timing.SYNC)
    arr_graph = build_graph(lambda: array(Stream(name='x')), timing=Timing.SYNC)

    # 3-level hierarchy: 4 tiles -> 1 shared tile template -> 2 cells -> 1 PE.
    pe_bundle = visualize.build_bundle(
        pe_graph,
        label='PE',
        expanded_automata=('pe',),
        max_workers=1,
    )
    # Nested template registration + a duplicate alias verifying SVG content
    # deduplication across distinct template IDs.
    tile_bundle = visualize.build_bundle(
        tile_graph,
        label='1x2 tile',
        expanded_automata=('tile',),
        drilldown_targets={
            'tile/cell_0_0': 'pe_tpl',
            'tile/cell_0_1': 'pe_alias',
        },
        templates={'pe_tpl': pe_bundle, 'pe_alias': pe_bundle},
        max_workers=1,
    )
    tile_targets = {}
    for r in range(2):
      for c in range(2):
        tile_targets[f'array/tile_{r}_{c}'] = 'tile_tpl'
    with mock.patch.object(
        visualize, '_run_dot_svg', wraps=visualize._run_dot_svg
    ) as dot_spy:
      viz = visualize.visualize_graph(
          arr_graph,
          title='2x2 Tiled Array',
          label='array',
          expanded_automata=('array',),
          drilldown_targets=tile_targets,
          templates={'tile_tpl': tile_bundle},
          embed_document=True,
          max_workers=1,
      )
    # Only '' and 'array' are rendered for root; none of the 4 tile instances
    # are expanded in place by Graphviz.
    self.assertEqual(dot_spy.call_count, 2)
    self.assertIn('class="psyre-viz-crumbs"', viz.html)
    self.assertIn('aria-label="Hierarchy breadcrumb"', viz.html)
    self.assertIn('data-psyre-drilldown="tile_tpl"', viz.svg)
    self.assertIn('↗ tile_0_0', viz.svg)
    self.assertIn('(1x2 tile)', viz.svg)
    self.assertIn('Click to open tile_tpl', viz.svg)
    self.assertIn('automaton / node (⊞/⊟/↗)', viz.html)

    # Single-level viewer omits the breadcrumb bar entirely.
    flat_html = gui.render_bundle_html(pe_bundle)
    self.assertNotIn('class="psyre-viz-crumbs"', flat_html)
    self.assertIn('const levels = JSON.parse("{}");', flat_html)

    # Verify serialized `levels` metadata, unprefixed root keys, and SVG
    # content deduplication between `pe_tpl` and `pe_alias`.
    m_levels = re.search(
        r'const levels = JSON\.parse\(("[^\n]*")\);', viz.html
    )
    self.assertIsNotNone(m_levels)
    levels = json.loads(json.loads(m_levels.group(1)))
    self.assertCountEqual(levels.keys(), ['', 'tile_tpl', 'pe_tpl', 'pe_alias'])
    self.assertEqual(levels['']['label'], 'array')
    self.assertEqual(levels['']['viewIds'], {'': '', 'array': 'array'})
    self.assertEqual(levels['']['drilldown'], tile_targets)
    self.assertEqual(levels['tile_tpl']['label'], '1x2 tile')
    self.assertEqual(
        levels['pe_tpl']['viewIds'], levels['pe_alias']['viewIds']
    )
    self.assertTrue(levels['pe_tpl']['showExpand'])
    self.assertIn('pe|pe/alu', levels['pe_tpl']['keys'])

    # Direct SchematicBundle: root with no expandable prefixes still emits
    # hidden expand/collapse buttons when a child template can expand in place,
    # and render_view_svg rewrites 'Click to expand' on drilldown boxes.
    raw_view = gui.SchematicView(
        raw_svg=(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">'
            '<g id="graph0"><g id="b0" class="node"><title>b0</title>'
            '<polygon points="0,0 80,0 80,30 0,30"/></g></g></svg>'
        ),
        dot_src='',
        fsm_box_by_dom_id={'b0': 'sub'},
        info_by_dom_id={'b0': 'scope=sub | Click to expand'},
    )
    direct_viz = gui.build_visualization(
        gui.SchematicBundle(
            views={'': raw_view},
            drilldown_targets={'sub': 'pe_tpl'},
            templates={'pe_tpl': pe_bundle},
        )
    )
    self.assertIn('data-psyre-drilldown="pe_tpl"', direct_viz.svg)
    self.assertIn('Click to open pe_tpl', direct_viz.svg)
    self.assertIn(
        'data-act="expand-all" title="Expand all blocks" hidden',
        direct_viz.html,
    )
    self.assertIn(
        'data-act="collapse-all" title="Collapse all blocks" hidden',
        direct_viz.html,
    )
    # Caller keys named "__proto__" serialize via JSON.parse() without mutating
    # Object.prototype under JS Annex B.3.1.
    proto_viz = gui.build_visualization(
        gui.SchematicBundle(
            views={'': raw_view},
            drilldown_targets={'__proto__': '__proto__'},
            templates={'__proto__': pe_bundle},
        )
    )
    m_proto = re.search(
        r'const levels = JSON\.parse\(("[^\n]*")\);', proto_viz.html
    )
    self.assertIsNotNone(m_proto)
    proto_levels = json.loads(json.loads(m_proto.group(1)))
    self.assertIn('__proto__', proto_levels)
    self.assertEqual(proto_levels['']['drilldown'], {'__proto__': '__proto__'})
    self.assertIn('hasOwn(gzViews, key)', proto_viz.html)

    # Validation: unknown prefix, empty ID, active initial prefix, dangling
    # template reference, empty template ID, and conflicting template defs.
    for kwargs, err_re in (
        (dict(drilldown_targets={'array/missing': 'tile_tpl'}), 'Unknown'),
        (dict(drilldown_targets={'array': ''}), 'non-empty template ID'),
        (
            dict(
                expanded_automata=('array',),
                drilldown_targets={'array': 'tile_tpl'},
            ),
            'Cannot prune active initial view',
        ),
    ):
      with self.assertRaisesRegex(ValueError, err_re):
        visualize.build_bundle(arr_graph, **kwargs)
    other_pe = dataclasses.replace(pe_bundle, label='Different PE')
    for kwargs, err_re in (
        (dict(drilldown_targets={'sub': 'missing'}), 'Unknown drill-down'),
        (dict(templates={'': pe_bundle}), 'non-empty string'),
        (
            dict(templates={'tile_tpl': tile_bundle, 'pe_tpl': other_pe}),
            'Conflicting template definitions',
        ),
    ):
      with self.assertRaisesRegex(ValueError, err_re):
        gui.build_visualization(
            gui.SchematicBundle(views={'': raw_view}, **kwargs)
        )


if __name__ == '__main__':
  absltest.main()
