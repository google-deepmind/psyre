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
"""Tests for the causality check in the Scott domain.

Under `Domain.SCOTT` the data input of `post` is not instantaneous, so a cycle
through `post` is causal; under `Domain.KAHN` it is a `CausalityError`. A cycle
with no delay, or one through a reset of `post`, is a `CausalityError` in both
domains. The check of signed delays around cycles through `post` applies under
`Domain.KAHN` only. The static passes that walk instantaneous edges are run on
Scott graphs with a cycle through `post`.
"""

# pylint: disable=undefined-variable,used-before-assignment

from collections.abc import Callable, Iterable
import logging
import re
from typing import Any

from absl.testing import absltest

# pylint: disable=g-import-not-at-top
try:
  import jax
except ImportError:
  jax = None

if jax is not None:
  from psyre import jax as pjax
else:  # pragma: no cover
  pjax = None

# pylint: disable=g-importing-member,g-multiple-import
from psyre import visualize
from psyre.analysis import (
    CausalityError,
    causal_node_order,
    check_causality,
    find_instantaneous_cycle,
    topological_sort,
)
from psyre.builder import build_graph, lower_resets
from psyre.clock import check_clocks
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    counter,
    fby,
    logger,
    merge,
    post,
    pre,
    psyre_comb,
    psyre_node,
    reset,
    when,
    whennot,
)
from psyre.equations import CircularEquationError, psyre_equations
from psyre.graph import Graph, Node
from psyre.match import case, match
from psyre.optimization import optimize_graph
from psyre.scheduler import Scheduler
from psyre.stream import Stream

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import

_BACKFILL_TRACE = [8, 8, 8, 5, 4, 4]


def _backfill_cycle() -> Stream:
  """The recursive `backfill` on the paper's inputs."""
  c = Stream([False, False, True, True, False, True])
  i = Stream([2, 6, 8, 5, 1, 4])
  o = merge(c, when(c, i), whennot(c, post(lambda: o)))
  return o


@psyre_comb
def _plus_one(v):
  return v + 1


def _increment_cycle() -> Stream:
  """`o = o + 1`: a cycle with no delay."""
  o = _plus_one(lambda: o)
  return o


def _post_reset_cycle() -> Stream:
  """A `post` whose reset reads its own output at the same tick."""
  x = counter()
  with reset(lambda: p > 2):
    p = post(x)
  return p


def _post_plus_one_cycle() -> Stream:
  """`o = post(o) + 1`: well delayed, but no value is ever defined."""
  o = post(lambda: o) + 1
  return o


def _post_fby_cycle() -> Stream:
  """`o = post(fby(0, o))`: each value waits for itself."""
  o = post(fby(0, lambda: o))
  return o


def _fby_post_cycle() -> Stream:
  """`x = fby(0, post(x))`: no instantaneous cycle; delays add up to zero."""
  x = fby(0, post(lambda: x))
  return x


def _fby_cycle() -> Stream:
  """`o = fby(0, o + 1)`: an ordinary forward cycle."""
  o = fby(0, lambda: o + 1)
  return o


def _backfill_cycle_in_arm() -> Stream:
  """The recursive `backfill` inside a `match` arm."""
  c = Stream([True, True, False, True, True, True, False, True])
  bp = Stream([False, True, False, False, True, True])
  i = counter(start=1)
  with match(c) as m:
    with case(True):
      m.o = merge(bp, when(bp, i), whennot(bp, post(lambda: m.o)))
    with case(False):
      m.o = -1
  return m.o


def _backfill_unrolled_in_arm() -> Stream:
  """`_backfill_cycle_in_arm` with `post` applied twice instead of a cycle."""
  c = Stream([True, True, False, True, True, True, False, True])
  bp = Stream([False, True, False, False, True, True])
  i = counter(start=1)
  with match(c) as m:
    with case(True):
      seg = merge(bp, when(bp, i), whennot(bp, post(i)))
      m.o = merge(bp, when(bp, i), whennot(bp, post(seg)))
    with case(False):
      m.o = -1
  return m.o


def _backfill_cycle_on_subclock() -> Stream:
  """The recursive `backfill` on a subclock, in an activation scope."""
  c = Stream([True, False, True, True, False, True])
  bp = when(c, Stream([False, True, True, False, True, True]))
  i = when(c, counter())
  with reset(when(c, Stream(False))):
    o = merge(bp, when(bp, i), whennot(bp, post(lambda: o)))
  return o


@psyre_node('tail')
def _post_tail(c: Stream, o: Callable[[], Stream]) -> Stream:
  """The tail of the recursive `backfill`, in a box of its own."""
  return whennot(c, post(o))


@psyre_node('tail')
def _post_tail_after_op(c: Stream, o: Callable[[], Stream]) -> Stream:
  """`_post_tail`, with an operator between the input of the box and `post`."""
  return whennot(c, post(lambda: o() * 1))


@psyre_node('tail')
def _fby_tail(c: Stream, o: Callable[[], Stream]) -> Stream:
  """`_post_tail` with `fby(0, ...)` in place of `post`."""
  return whennot(c, fby(0, o))


def _boxed_cycle(
    tail: Callable[[Stream, Callable[[], Stream]], Stream],
) -> Stream:
  """The recursive `backfill`, whose cycle enters the box of `tail`."""
  c = Stream([False, False, True, True, False, True])
  i = Stream([2, 6, 8, 5, 1, 4])
  o = merge(c, when(c, i), tail(c, lambda: o))
  return o


def _ids(streams: Iterable[Stream]) -> list[int]:
  return [s.id for s in streams]


def _ops(nodes: Iterable[Node]) -> list[str]:
  return [node.op for node in nodes]


def _node(graph: Graph, op: str) -> Node:
  (node,) = (node for node in graph.nodes if node.op == op)
  return node


class ClassificationTest(absltest.TestCase):
  """Which inputs are instantaneous, in each domain."""

  def test_instantaneous_input_streams(self):
    def prog() -> dict[str, Stream]:
      x = counter()
      with reset(Stream([False, True, False])):
        p = post(x)
      return {'p': p, 'f': fby(0, lambda: p), 'q': pre(x)}

    for graph_domain in Domain:
      with self.subTest(graph_domain=graph_domain):
        graph = build_graph(prog, domain=graph_domain)
        post_node = _node(graph, 'post')
        (data,) = post_node.inputs
        (rst,) = post_node.resets
        # The argument decides, not the domain the node was built in.
        self.assertEqual(
            _ids(post_node.instantaneous_input_streams()), [data.id, rst.id]
        )
        self.assertEqual(
            _ids(post_node.instantaneous_input_streams(Domain.KAHN)),
            [data.id, rst.id],
        )
        self.assertEqual(
            _ids(post_node.instantaneous_input_streams(Domain.SCOTT)),
            [rst.id],
        )
        fby_node, pre_node = _node(graph, 'fby'), _node(graph, 'pre')
        for domain in Domain:
          self.assertEqual(
              _ids(fby_node.instantaneous_input_streams(domain)),
              _ids(fby_node.inputs[:1]),
          )
          self.assertEmpty(pre_node.instantaneous_input_streams(domain))

  def test_predecessors_and_successors_follow_the_graph_domain(self):
    for domain in Domain:
      with self.subTest(domain=domain):
        graph = build_graph(_backfill_cycle, domain=domain)
        post_node, merge_node = _node(graph, 'post'), _node(graph, 'merge')
        whennot_node = _node(graph, 'whennot')
        self.assertEqual(graph.predecessors(post_node), (merge_node,))
        self.assertEqual(graph.successors(merge_node), (post_node,))
        expected = (merge_node,) if domain is Domain.KAHN else ()
        self.assertEqual(
            graph.predecessors(post_node, instantaneous_only=True), expected
        )
        expected = (post_node,) if domain is Domain.KAHN else ()
        self.assertEqual(
            graph.successors(merge_node, instantaneous_only=True), expected
        )
        # The output of `post` is read at the same tick in both domains.
        self.assertIn(
            post_node,
            graph.predecessors(whennot_node, instantaneous_only=True),
        )


class CausalityCheckTest(absltest.TestCase):
  """`find_instantaneous_cycle`, `check_causality` and `Scheduler.run`."""

  def setUp(self):
    super().setUp()
    logger.setLevel(logging.WARNING)

  def _assert_rejected(
      self, prog: Callable[[], Any], domain: Domain
  ) -> tuple[Node, ...]:
    """Asserts that `prog` is a causality cycle in `domain`; returns it."""
    graph = build_graph(prog, domain=domain)
    cycle = find_instantaneous_cycle(graph)
    self.assertIsNotNone(cycle)
    with self.assertRaises(CausalityError):
      check_causality(graph)
    with self.assertRaises(CausalityError):
      topological_sort(graph)
    with self.assertRaises(CausalityError) as ctx:
      Scheduler.run(prog, horizon=4, domain=domain)
    self.assertEqual(_ops(ctx.exception.cycle), _ops(cycle))
    return cycle

  def _assert_accepted(
      self, prog: Callable[[], Any], domain: Domain, horizon: int
  ) -> Any:
    """Asserts that `prog` is causal in `domain`; returns its trace."""
    graph = build_graph(prog, domain=domain)
    self.assertIsNone(find_instantaneous_cycle(graph))
    check_causality(graph)
    order = topological_sort(graph)
    self.assertEqual(causal_node_order(graph), order)
    rank = {node.id: idx for idx, node in enumerate(order)}
    for node in graph.nodes:
      for pred in graph.predecessors(node, instantaneous_only=True):
        self.assertLess(rank[pred.id], rank[node.id])
    return Scheduler.run(prog, horizon=horizon, domain=domain)

  def test_backfill_cycle_rejected_under_kahn_accepted_under_scott(self):
    cycle = self._assert_rejected(_backfill_cycle, Domain.KAHN)
    self.assertEqual(_ops(cycle), ['post', 'whennot', 'merge'])
    self.assertEqual(
        self._assert_accepted(_backfill_cycle, Domain.SCOTT, 6), _BACKFILL_TRACE
    )
    self.assertFalse(Scheduler.deadlocked)
    # The domain of the graph is the default; an explicit one overrides it.
    scott_graph = build_graph(_backfill_cycle, domain=Domain.SCOTT)
    self.assertIsNotNone(
        find_instantaneous_cycle(scott_graph, domain=Domain.KAHN)
    )
    with self.assertRaises(CausalityError):
      check_causality(scott_graph, domain=Domain.KAHN)
    kahn_graph = build_graph(_backfill_cycle)
    check_causality(kahn_graph, domain=Domain.SCOTT)
    self.assertLen(
        causal_node_order(kahn_graph, domain=Domain.SCOTT),
        len(kahn_graph.nodes),
    )

  def test_cycle_without_delay_rejected_in_both_domains(self):
    for domain in Domain:
      with self.subTest(domain=domain):
        cycle = self._assert_rejected(_increment_cycle, domain)
        self.assertEqual(_ops(cycle), ['_plus_one'])
        # Written as an equation, the cycle is already caught while building.
        with self.assertRaises(CircularEquationError):
          with psyre_equations(domain=domain):

            class _:
              o = o + 1
              __output__ = o

  def test_cycle_through_post_reset_rejected_in_both_domains(self):
    for domain in Domain:
      with self.subTest(domain=domain):
        cycle = self._assert_rejected(_post_reset_cycle, domain)
        self.assertEqual(_ops(cycle), ['post', '__gt__'])
        post_node, gt_node = cycle
        # The cycle enters `post` through its reset, not its data input.
        self.assertEqual(_ids(post_node.resets), [gt_node.output.id])
        self.assertNotIn(gt_node.output.id, _ids(post_node.inputs))

  def test_signed_delay_check_applies_under_kahn_only(self):
    # Under Kahn, `x = fby(0, post(x))` has no instantaneous cycle, but its
    # delays add up to zero (`fby` +1, `post` -1), so the check rejects it.
    kahn_graph = build_graph(_fby_post_cycle)
    fby_node = _node(kahn_graph, 'fby')
    self.assertEmpty(kahn_graph.predecessors(fby_node, instantaneous_only=True))
    cycle = self._assert_rejected(_fby_post_cycle, Domain.KAHN)
    self.assertCountEqual(_ops(cycle), ['fby', 'post'])
    # Under Scott the check is not applied: the cycle is accepted, and its
    # values after tick 0 wait for themselves.
    self.assertEqual(
        self._assert_accepted(_fby_post_cycle, Domain.SCOTT, 4),
        [0, Bottom, Bottom, Bottom],
    )
    # An explicit domain overrides the domain of the graph.
    check_causality(kahn_graph, domain=Domain.SCOTT)
    topological_sort(kahn_graph, domain=Domain.SCOTT)
    scott_graph = build_graph(_fby_post_cycle, domain=Domain.SCOTT)
    self.assertIsNotNone(
        find_instantaneous_cycle(scott_graph, domain=Domain.KAHN)
    )
    with self.assertRaises(CausalityError):
      topological_sort(scott_graph, domain=Domain.KAHN)

  def test_non_productive_post_cycles_accepted_under_scott(self):
    for prog in (_post_plus_one_cycle, _post_fby_cycle):
      with self.subTest(prog=prog.__name__):
        self.assertEqual(
            self._assert_accepted(prog, Domain.SCOTT, 4), [Bottom] * 4
        )
    self._assert_rejected(_post_plus_one_cycle, Domain.KAHN)

  def test_fby_cycle_accepted_in_both_domains(self):
    for domain in Domain:
      with self.subTest(domain=domain):
        self.assertEqual(
            self._assert_accepted(_fby_cycle, domain, 4), [0, 1, 2, 3]
        )

  def test_lowered_graph_agrees_with_built_graph(self):
    # The engine starts the computations of a tick in the causal order of the
    # lowered graph: under Scott it is a topological order of the whole graph.
    for prog in (
        _backfill_cycle,
        _backfill_cycle_in_arm,
        _backfill_cycle_on_subclock,
        _post_reset_cycle,
        _increment_cycle,
        _post_plus_one_cycle,
        _fby_post_cycle,
        _fby_cycle,
    ):
      for domain in Domain:
        with self.subTest(prog=prog.__name__, domain=domain):
          graph = build_graph(prog, domain=domain)
          lowered = lower_resets(graph, check_clocks(graph))
          self.assertIs(lowered.domain, domain)
          self.assertEqual(
              find_instantaneous_cycle(lowered) is None,
              find_instantaneous_cycle(graph) is None,
          )
          if find_instantaneous_cycle(lowered) is None:
            self.assertEqual(
                causal_node_order(lowered), topological_sort(lowered)
            )
    # In an arm, the lowered `post` gets the activation of the arm as a reset.
    graph = build_graph(_backfill_cycle_in_arm, domain=Domain.SCOTT)
    lowered = lower_resets(graph, check_clocks(graph))
    self.assertNotEmpty(_node(lowered, 'post').resets)
    self.assertEqual(
        Scheduler.run(
            _backfill_cycle_on_subclock, horizon=6, domain=Domain.SCOTT
        ),
        [2, Absent, 2, 5, Absent, 5],
    )


class StaticPassesTest(absltest.TestCase):
  """Static passes on a Scott graph with a cycle through `post`."""

  def setUp(self):
    super().setUp()
    logger.setLevel(logging.WARNING)

  def test_visualizer_flags_a_post_cycle_under_kahn_only(self):
    for domain in Domain:
      with self.subTest(domain=domain):
        graph = build_graph(_backfill_cycle, domain=domain)
        svg = visualize.render_svg(graph)
        self.assertIn('<svg', svg)
        self.assertEqual(
            'CAUSALITY_CYCLE=true' in svg, domain is Domain.KAHN
        )

  def test_visualizer_draws_a_post_cycle_dashed_under_scott_only(self):
    def dashed_arrows(prog: Callable[[], Any], domain: Domain) -> int:
      svg = visualize.render_svg(build_graph(prog, domain=domain))
      return svg.count('stroke-dasharray')

    self.assertEqual(dashed_arrows(_backfill_cycle, Domain.SCOTT), 1)
    # Under Kahn the cycle is drawn as an error instead.
    self.assertEqual(dashed_arrows(_backfill_cycle, Domain.KAHN), 0)
    for domain in Domain:
      with self.subTest(domain=domain):
        # A `post` outside a cycle is an ordinary arrow.
        self.assertEqual(dashed_arrows(lambda: post(counter()), domain), 0)
        # A cycle through `fby` is dashed in both domains, as before.
        self.assertEqual(dashed_arrows(_fby_cycle, domain), 1)

  def test_visualizer_draws_a_post_cycle_into_a_collapsed_box_dashed(self):
    def dashed_box_arrows(
        tail: Callable[..., Stream], domain: Domain
    ) -> tuple[int, bool]:
      graph = build_graph(_boxed_cycle, tail, domain=domain)
      dot = visualize.build_pydot(graph, collapse_automata=True).to_string()
      svg = visualize.render_svg(graph, collapse_automata=True)
      dashed = [
          line
          for line in dot.splitlines()
          if 'psyre_e_fsm_box_' in line and 'style="dashed"' in line
      ]
      return len(dashed), 'CAUSALITY_CYCLE=true' in svg

    for tail in (_post_tail, _post_tail_after_op):
      with self.subTest(tail=tail.__name__):
        # The arrow from the collapsed box back to `merge` closes the cycle.
        self.assertEqual(dashed_box_arrows(tail, Domain.SCOTT), (1, False))
        self.assertEqual(dashed_box_arrows(tail, Domain.KAHN), (0, True))
        self.assertEqual(
            Scheduler.run(_boxed_cycle, tail, horizon=6, domain=Domain.SCOTT),
            _BACKFILL_TRACE,
        )
    # With `fby` in place of `post`, the same arrow is dashed in both domains.
    for domain in Domain:
      with self.subTest(domain=domain):
        self.assertEqual(dashed_box_arrows(_fby_tail, domain), (1, False))

  def test_visualizer_names_the_input_of_post_lookahead_under_scott(self):
    def prog() -> dict[str, Stream]:
      o = _backfill_cycle()
      return {'o': o, 'f': fby(0, o)}

    def edge_infos(domain: Domain) -> list[str]:
      svg = visualize.render_svg(build_graph(prog, domain=domain))
      return [
          info
          for info in re.findall(r'data-psyre-info="([^"]*)"', svg)
          if info.startswith('edge ')
      ]

    infos = edge_infos(Domain.SCOTT)
    # The arrow into `post` carries `lookahead`.
    self.assertLen([info for info in infos if 'post.lookahead |' in info], 1)
    self.assertEmpty([info for info in infos if 'post.in[0] |' in info])
    # The arrow into the second input of `fby` still carries `delayed_next`.
    self.assertLen([info for info in infos if 'fby.delayed_next |' in info], 1)
    # Under Kahn the input of `post` is not delayed: no arrow carries
    # `lookahead`.
    infos = edge_infos(Domain.KAHN)
    self.assertEmpty([info for info in infos if 'lookahead' in info])
    self.assertLen([info for info in infos if 'post.in[0] |' in info], 1)
    self.assertLen([info for info in infos if 'fby.delayed_next |' in info], 1)

  def test_optimizer_leaves_a_post_cycle_unoptimized(self):
    def prog(cycle: bool = True) -> dict[str, Stream]:
      c = Stream([False, False, True, True, False, True])
      i = Stream([2, 6, 8, 5, 1, 4])
      later = post(lambda: o) if cycle else post(i)
      o = merge(c, when(c, i), whennot(c, later))
      # Two equal products, which common subexpression elimination merges.
      return {'o': o, 'd': (i * 2) + (i * 2)}

    unoptimized = [
        'post', 'when', 'whennot', 'merge', '__mul__', '__mul__', '__add__'
    ]
    # Without the cycle, the optimizer merges the products in both domains.
    for domain in Domain:
      with self.subTest(domain=domain):
        graph = build_graph(lambda: prog(False), domain=domain, optimize=False)
        self.assertEqual(_ops(graph.nodes), unoptimized)
        self.assertLess(len(optimize_graph(graph).nodes), len(unoptimized))
    # With the cycle, a Scott graph comes out as it went in.
    graph = build_graph(prog, domain=Domain.SCOTT, optimize=False)
    self.assertIs(optimize_graph(graph), graph)
    self.assertEqual(_ops(graph.nodes), unoptimized)
    self.assertEqual(
        _ops(build_graph(prog, domain=Domain.SCOTT).nodes), unoptimized
    )
    expected = {'o': _BACKFILL_TRACE, 'd': [8, 24, 32, 20, 4, 16]}
    for optimize in (True, False):
      with self.subTest(optimize=optimize):
        self.assertEqual(
            Scheduler.run(
                prog, horizon=6, domain=Domain.SCOTT, optimize=optimize
            ),
            expected,
        )

  def test_optimizer_keeps_the_merges_of_a_graph_with_a_post_cycle(self):
    def prog(cycle: bool = True) -> dict[str, Stream]:
      c = Stream([False, False, True, True, False, True])
      i = Stream([2, 6, 8, 5, 1, 4])
      later = post(lambda: o) if cycle else post(i)
      o = merge(c, when(c, i), whennot(c, later))
      # Both arms are total, so the optimizer turns this `merge` into a
      # `switch`.
      m = merge(c, when(c, i), whennot(c, i * 2))
      return {'o': o, 'm': m}

    # Without the cycle, it does so in both domains.
    for domain in Domain:
      with self.subTest(domain=domain):
        ops = _ops(build_graph(lambda: prog(False), domain=domain).nodes)
        self.assertEqual((ops.count('merge'), ops.count('switch')), (1, 1))
    # With the cycle, a Scott graph keeps both of its `merge` nodes.
    ops = _ops(build_graph(prog, domain=Domain.SCOTT).nodes)
    self.assertEqual((ops.count('merge'), ops.count('switch')), (2, 0))
    expected = {'o': _BACKFILL_TRACE, 'm': [4, 12, 8, 5, 2, 4]}
    for optimize in (True, False):
      with self.subTest(optimize=optimize):
        self.assertEqual(
            Scheduler.run(
                prog, horizon=6, domain=Domain.SCOTT, optimize=optimize
            ),
            expected,
        )
    # The recursive `backfill` alone, built with `optimize=True`.
    graph = build_graph(_backfill_cycle, domain=Domain.SCOTT, optimize=True)
    self.assertEqual(_ops(graph.nodes), ['when', 'post', 'whennot', 'merge'])
    self.assertEqual(
        Scheduler.run(
            _backfill_cycle, horizon=6, domain=Domain.SCOTT, optimize=True
        ),
        _BACKFILL_TRACE,
    )

  def test_post_cycle_in_a_match_arm(self):
    with self.assertRaises(CausalityError):
      Scheduler.run(_backfill_cycle_in_arm, horizon=8)
    expected = Scheduler.run(_backfill_unrolled_in_arm, horizon=8)
    self.assertEqual(expected, [2, 2, -1, 6, 6, 6, -1, 8])
    self.assertEqual(
        Scheduler.run(_backfill_cycle_in_arm, horizon=8, domain=Domain.SCOTT),
        expected,
    )

  def test_post_cycle_in_equations(self):
    graphs = {}
    for domain in Domain:
      with psyre_equations(domain=domain) as eq:

        class _:
          c = Stream([False, False, True, True, False, True])
          i = Stream([2, 6, 8, 5, 1, 4])
          o = merge(c, when(c, i), whennot(c, post(o)))
          __output__ = o

      assert eq.graph is not None
      graphs[domain] = eq.graph
    with self.assertRaises(CausalityError):
      check_causality(graphs[Domain.KAHN])
    check_causality(graphs[Domain.SCOTT])
    self.assertEqual(
        Scheduler.run_graph(graphs[Domain.SCOTT], horizon=6), _BACKFILL_TRACE
    )

  @absltest.skipIf(jax is None, 'jax is not installed')
  def test_jit_islands_on_a_post_cycle(self):
    def prog() -> dict[str, Stream]:
      c = Stream([False, False, True, True, False, True])
      a = pjax.jnp.tanh(Stream([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
      o = merge(c, when(c, a), whennot(c, post(lambda: o)))
      return {
          # `tanh` and this `add` are not fused: a path through `post` also
          # joins them.
          'b': pjax.jnp.add(a, post(a)),
          'd': pjax.jnp.multiply(pjax.jnp.add(o, a), 2.0),
      }

    def floats(traces: dict[str, list[Any]]) -> dict[str, list[Any]]:
      return {
          name: [v if v is Bottom else float(v) for v in trace]
          for name, trace in traces.items()
      }

    graph = build_graph(prog, domain=Domain.SCOTT)
    fused, islands = pjax.fuse_jit_islands(graph)
    self.assertEqual(
        [island.node_names for island in islands], [('add', 'multiply')]
    )
    self.assertIs(fused.domain, Domain.SCOTT)
    check_causality(fused)
    expected = floats(Scheduler.run_graph(graph, horizon=6))
    self.assertNotIn(Bottom, expected['d'])
    self.assertEqual(
        [v is Bottom for v in expected['b']], [False] * 5 + [True]
    )
    self.assertEqual(floats(Scheduler.run_graph(fused, horizon=6)), expected)


if __name__ == '__main__':
  absltest.main()
