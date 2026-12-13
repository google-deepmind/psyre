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
"""Tests for the `Timing` and `Domain` axes and the former `Semantics` name."""

import re
import types
from unittest import mock

from absl.testing import absltest

import psyre
# pylint: disable=g-importing-member,g-multiple-import
from psyre import common, visualize
from psyre.builder import GraphBuilder, build_graph, lower_resets
from psyre.clock import check_clocks
from psyre.common import (
    Absent,
    Domain,
    Semantics,
    Timing,
    counter,
    is_building,
    prefix_sum,
    register_primitives,
    require_sync_semantics,
    reset,
    when,
)
from psyre.equations import psyre_equations
from psyre.graph import Graph
from psyre.scheduler import Scheduler
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import


def _sampled_counter():
  """`counter()` sampled on `T F T T`; only `Timing.SYNC` shows `Absent`."""
  return when(Stream([True, False, True, True]), counter())


def _reset_on_subclock():
  """Base-clock reset of a subclocked `prefix_sum`; `lower_resets` copies."""
  c = Stream([True, False, True, True])
  r = Stream([False, False, True, False])
  with reset(r):
    return prefix_sum(when(c, Stream([1, 2, 3, 4])))


def _graph_with_one_stream(timing: Timing | None, domain: Domain) -> Graph:
  """Returns a finalized node-less Graph whose output is one static Stream."""
  graph = Graph(timing, domain=domain)
  graph.set_output(graph.add_stream(Stream([1, 2])))
  graph.mark_finalized()
  return graph


_TRACES = {
    Timing.SYNC: [0, Absent, 2, 3],
    Timing.ASYNC: [0, 2, 3],
}

_OLD_TO_NEW = (
    (Semantics.SYNC, Timing.SYNC),
    (Semantics.KAHN, Timing.ASYNC),
)


class TimingDomainTest(absltest.TestCase):

  def test_enums_are_exported(self):
    self.assertEqual([m.name for m in Timing], ['SYNC', 'ASYNC'])
    self.assertEqual([m.name for m in Domain], ['KAHN', 'SCOTT'])
    self.assertEqual({m.name for m in Semantics}, {'SYNC', 'KAHN'})
    for name, enum_cls in (
        ('Timing', Timing),
        ('Domain', Domain),
        ('Semantics', Semantics),
    ):
      with self.subTest(name=name):
        self.assertIn(name, psyre.__all__)
        self.assertIs(getattr(psyre, name), enum_cls)

  def test_defaults_are_sync_timing_and_kahn_domain(self):
    graph = build_graph(_sampled_counter)
    self.assertEqual((graph.timing, graph.domain), (Timing.SYNC, Domain.KAHN))
    sched = Scheduler()
    self.assertEqual((sched.timing, sched.domain), (Timing.SYNC, Domain.KAHN))
    self.assertEqual(
        (sched.graph.timing, sched.graph.domain), (Timing.SYNC, Domain.KAHN)
    )
    self.assertEqual(
        Scheduler.run(_sampled_counter, horizon=4), _TRACES[Timing.SYNC]
    )
    # `Graph` and `GraphBuilder` leave the timing unspecified, as before.
    for graph_or_builder in (Graph(), GraphBuilder()):
      with self.subTest(type=type(graph_or_builder).__name__):
        self.assertIsNone(graph_or_builder.timing)
        self.assertIs(graph_or_builder.domain, Domain.KAHN)
        self.assertIsNone(graph_or_builder.semantics)

  def test_entry_points_take_timing_and_domain(self):
    for timing, expected in _TRACES.items():
      with self.subTest(timing=timing):
        self.assertEqual(
            Scheduler.run(
                _sampled_counter, horizon=4, timing=timing, domain=Domain.KAHN
            ),
            expected,
        )
        graph = build_graph(_sampled_counter, timing=timing, domain=Domain.KAHN)
        self.assertEqual((graph.timing, graph.domain), (timing, Domain.KAHN))
        self.assertEqual(Scheduler.run_graph(graph, horizon=4), expected)
        self.assertIs(Scheduler.timing, timing)
        self.assertIs(Scheduler.domain, Domain.KAHN)

        sched = Scheduler(timing, 7, domain=Domain.KAHN)
        self.assertEqual((sched.timing, sched.domain), (timing, Domain.KAHN))
        self.assertEqual(sched._horizon, 7)  # pylint: disable=protected-access
        self.assertEqual(
            (sched.graph.timing, sched.graph.domain), (timing, Domain.KAHN)
        )

        builder = GraphBuilder(timing, domain=Domain.KAHN)
        self.assertEqual(
            (builder.timing, builder.domain), (timing, Domain.KAHN)
        )
        self.assertEqual(
            (builder.graph.timing, builder.graph.domain), (timing, Domain.KAHN)
        )
        self.assertIs(GraphBuilder(graph=graph).timing, timing)

        with psyre_equations(timing=timing, domain=Domain.KAHN) as eq:

          class _:
            __output__ = _sampled_counter()

        assert eq.graph is not None
        self.assertEqual(
            (eq.graph.timing, eq.graph.domain), (timing, Domain.KAHN)
        )
        self.assertEqual(Scheduler.run_graph(eq.graph, horizon=4), expected)

  def test_old_spelling_translates_to_timing_in_kahn_domain(self):
    for semantics, timing in _OLD_TO_NEW:
      with self.subTest(semantics=semantics):
        self.assertEqual(
            Scheduler.run(_sampled_counter, horizon=4, semantics=semantics),
            _TRACES[timing],
        )
        self.assertIs(Scheduler.timing, timing)
        self.assertIs(Scheduler.domain, Domain.KAHN)
        graph = build_graph(_sampled_counter, semantics=semantics)
        self.assertEqual((graph.timing, graph.domain), (timing, Domain.KAHN))
        for name, made in (
            ('Graph', Graph(semantics=semantics)),
            ('Graph positional', Graph(semantics)),
            ('GraphBuilder', GraphBuilder(semantics=semantics)),
            ('GraphBuilder positional', GraphBuilder(semantics)),
            ('Scheduler', Scheduler(semantics=semantics)),
            ('Scheduler positional', Scheduler(semantics, 7)),
        ):
          with self.subTest(name=name):
            self.assertEqual((made.timing, made.domain), (timing, Domain.KAHN))
        positional = Scheduler(semantics, 7)
        self.assertEqual(positional._horizon, 7)  # pylint: disable=protected-access
        with psyre_equations(semantics=semantics) as eq:

          class _:
            __output__ = Stream([1])

        assert eq.graph is not None
        self.assertEqual(
            (eq.graph.timing, eq.graph.domain), (timing, Domain.KAHN)
        )
    # `semantics=None` still leaves the timing unspecified (it runs as SYNC).
    self.assertIsNone(Graph(semantics=None).timing)
    self.assertIsNone(GraphBuilder(semantics=None).timing)
    graph = build_graph(_sampled_counter, semantics=None)
    self.assertEqual((graph.timing, graph.domain), (None, Domain.KAHN))
    self.assertEqual(
        Scheduler.run_graph(graph, horizon=4), _TRACES[Timing.SYNC]
    )

  def test_semantics_attributes_derive_from_timing(self):
    for semantics, timing in _OLD_TO_NEW:
      with self.subTest(timing=timing):
        graph = build_graph(_sampled_counter, timing=timing)
        self.assertIs(graph.semantics, semantics)
        self.assertIs(GraphBuilder(timing).semantics, semantics)
        self.assertIs(GraphBuilder(graph=graph).semantics, semantics)
        self.assertIs(Scheduler(timing).semantics, semantics)
        Scheduler.run_graph(graph, horizon=1)
        self.assertIs(Scheduler.semantics, semantics)
    # `GraphBuilder.semantics` was already read-only before the two axes.
    with self.assertRaises(AttributeError):
      GraphBuilder().semantics = Semantics.SYNC  # type: ignore[misc]

  def test_assigning_semantics_sets_the_timing_only(self):
    for semantics, timing in _OLD_TO_NEW:
      with self.subTest(semantics=semantics):
        graph = Graph(domain=Domain.SCOTT)
        graph.semantics = semantics
        self.assertEqual((graph.timing, graph.domain), (timing, Domain.SCOTT))
        self.assertIs(graph.semantics, semantics)
        sched = Scheduler(domain=Domain.KAHN)
        sched.semantics = semantics
        self.assertEqual((sched.timing, sched.domain), (timing, Domain.KAHN))
        self.assertIs(sched.semantics, semantics)
    # A graph may have an unspecified timing, as with `Graph(semantics=None)`.
    graph = Graph(Timing.SYNC)
    graph.semantics = None
    self.assertIsNone(graph.timing)
    with self.assertRaisesRegex(
        TypeError, r'Graph\.semantics must be a Semantics value, got Timing'
    ):
      graph.semantics = Timing.SYNC
    self.assertIsNone(graph.timing)
    sched = Scheduler(Timing.ASYNC)
    with self.assertRaisesRegex(
        TypeError, r'Scheduler\.semantics must be a Semantics value, got str'
    ):
      sched.semantics = 'SYNC'
    self.assertIs(sched.timing, Timing.ASYNC)
    scott = Scheduler(domain=Domain.SCOTT)
    with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
      scott.semantics = Semantics.KAHN
    self.assertIs(scott.timing, Timing.SYNC)

  def test_lowering_marks_and_registry_take_either_spelling(self):
    graph = Graph()
    graph.mark_resets_lowered(Timing.SYNC)
    self.assertTrue(graph.is_resets_lowered_for(Semantics.SYNC))
    self.assertFalse(graph.is_resets_lowered_for(Timing.ASYNC))
    graph.mark_resets_lowered(Semantics.KAHN)
    self.assertTrue(graph.is_resets_lowered_for(Timing.ASYNC))

    self.assertEqual(
        set(common.primitives_registry),
        {Timing.SYNC, Timing.ASYNC, (Timing.SYNC, Domain.SCOTT)},
    )
    fake = types.ModuleType('fake_primitives')
    with mock.patch.dict(common.primitives_registry):
      register_primitives(Semantics.KAHN, fake)
      self.assertIs(common.primitives_registry[Timing.ASYNC], vars(fake))
      register_primitives(timing=Timing.SYNC, module=fake)
      self.assertIs(common.primitives_registry[Timing.SYNC], vars(fake))

  def test_require_sync_semantics_tests_timing(self):
    def prog():
      require_sync_semantics('prog')
      return counter()

    self.assertEqual(Scheduler.run(prog, horizon=2, timing=Timing.SYNC), [0, 1])
    with self.assertRaisesRegex(RuntimeError, 'prog is only supported'):
      build_graph(prog, timing=Timing.ASYNC)

  def test_semantics_with_timing_or_domain_is_a_type_error(self):
    sem = Semantics.SYNC
    calls = {
        'Scheduler.run timing': lambda: Scheduler.run(
            _sampled_counter, semantics=sem, timing=Timing.SYNC
        ),
        'Scheduler.run domain': lambda: Scheduler.run(
            _sampled_counter, semantics=sem, domain=Domain.KAHN
        ),
        'build_graph timing': lambda: build_graph(
            _sampled_counter, semantics=sem, timing=Timing.SYNC
        ),
        'build_graph domain': lambda: build_graph(
            _sampled_counter, semantics=sem, domain=Domain.KAHN
        ),
        'Scheduler keywords': lambda: Scheduler(
            semantics=sem, timing=Timing.SYNC
        ),
        'Scheduler positional timing': lambda: Scheduler(
            Timing.SYNC, semantics=sem
        ),
        'Scheduler positional semantics': lambda: Scheduler(
            sem, domain=Domain.KAHN
        ),
        'GraphBuilder': lambda: GraphBuilder(
            semantics=sem, domain=Domain.KAHN
        ),
        'Graph': lambda: Graph(sem, timing=Timing.SYNC),
        'mark_resets_lowered': lambda: Graph().mark_resets_lowered(
            Timing.SYNC, semantics=sem
        ),
        'psyre_equations': lambda: psyre_equations(
            semantics=sem, domain=Domain.KAHN
        ),
    }
    for name, call in calls.items():
      with self.subTest(call=name):
        with self.assertRaisesRegex(
            TypeError, 'either semantics= or timing=/domain=, not both'
        ):
          call()
    with self.assertRaisesRegex(TypeError, 'must be a Semantics value'):
      build_graph(_sampled_counter, semantics='SYNC')
    self.assertFalse(is_building())

  def test_timing_and_domain_are_type_checked(self):
    calls = {
        'Scheduler.run': lambda **kw: Scheduler.run(_sampled_counter, **kw),
        'build_graph': lambda **kw: build_graph(_sampled_counter, **kw),
        'Scheduler': lambda **kw: Scheduler(**kw),
        'GraphBuilder': lambda **kw: GraphBuilder(**kw),
        'Graph': lambda **kw: Graph(**kw),
    }
    forwards_kwargs = ('Scheduler.run', 'build_graph')
    for name, call in calls.items():
      for arg, value, expected in (
          ('timing', 3, 'Timing'),
          ('timing', 'SYNC', 'Timing'),
          ('timing', Domain.KAHN, 'Timing'),
          ('domain', 10, 'Domain'),
          ('domain', 'SCOTT', 'Domain'),
          ('domain', None, 'Domain'),
          ('domain', Timing.SYNC, 'Domain'),
      ):
        with self.subTest(call=name, arg=arg, value=value):
          with self.assertRaisesRegex(
              TypeError,
              rf'^{re.escape(name)}\({arg}=\.\.\.\) must be a {expected} '
              rf'value \({expected}\.\w+ or {expected}\.\w+\)',
          ) as ctx:
            call(**{arg: value})
          self.assertEqual(
              'not passed on to the program' in str(ctx.exception),
              name in forwards_kwargs,
          )
          self.assertFalse(is_building())
    # `None` stays an unspecified timing wherever it was one: everywhere but
    # in a `Scheduler`, whose timing is the one it runs.
    self.assertEqual(
        Scheduler.run(_sampled_counter, horizon=4, timing=None),
        _TRACES[Timing.SYNC],
    )
    self.assertIsNone(build_graph(_sampled_counter, timing=None).timing)
    self.assertIsNone(GraphBuilder(timing=None).timing)
    self.assertIsNone(Graph(timing=None).timing)
    with self.assertRaisesRegex(
        TypeError, r'^Scheduler\(timing=\.\.\.\) must be a Timing value'
    ):
      Scheduler(None)  # type: ignore[arg-type]

  def test_clock_calculus_false_needs_async_timing(self):
    # `timing=None` runs as `Timing.SYNC`, so clock analysis stays mandatory.
    for timing in (Timing.SYNC, None):
      with self.subTest(timing=timing):
        with self.assertRaisesRegex(ValueError, 'Clock analysis is mandatory'):
          Scheduler.run(
              _sampled_counter, horizon=4, timing=timing, clock_calculus=False
          )
        self.assertFalse(is_building())
    self.assertEqual(
        Scheduler.run(
            _sampled_counter,
            horizon=4,
            timing=Timing.ASYNC,
            clock_calculus=False,
        ),
        _TRACES[Timing.ASYNC],
    )

  def test_program_parameter_named_like_an_axis(self):
    # `timing=` and `domain=` belong to `Scheduler.run` and `build_graph`;
    # they no longer reach a program parameter of the same name.
    def prog(domain=1):
      return counter() + domain

    self.assertEqual(Scheduler.run(prog, horizon=3), [1, 2, 3])
    self.assertEqual(
        Scheduler.run(prog, horizon=3, domain=Domain.KAHN), [1, 2, 3]
    )
    for run in (Scheduler.run, build_graph):
      with self.subTest(run=run.__qualname__):
        with self.assertRaisesRegex(
            TypeError,
            r'domain=\.\.\.\) must be a Domain value .*got int\. timing= and '
            r'domain= are arguments of .*\(\) itself: they are not passed on '
            'to the program',
        ):
          run(prog, domain=10)

  def test_nested_psyre_equations_checks_timing_and_domain(self):
    with psyre_equations(timing=Timing.ASYNC):
      with self.assertRaisesRegex(
          ValueError, 'conflicts with active GraphBuilder timing'
      ):
        with psyre_equations(timing=Timing.SYNC):
          pass
      with self.assertRaisesRegex(
          ValueError, 'conflicts with active GraphBuilder domain'
      ):
        with psyre_equations(domain=Domain.SCOTT):
          pass
      with psyre_equations(timing=Timing.ASYNC, domain=Domain.KAHN):

        class _:
          __output__ = Stream([1])

    with self.assertRaisesRegex(TypeError, 'must be a Timing value'):
      with psyre_equations(timing='SYNC'):  # type: ignore[arg-type]
        pass
    with self.assertRaisesRegex(TypeError, 'must be a Domain value'):
      with psyre_equations(domain='KAHN'):  # type: ignore[arg-type]
        pass

  def test_scott_domain_guard_at_build(self):
    for timing in (Timing.ASYNC,):
      with self.subTest(timing=timing):
        with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
          build_graph(_sampled_counter, timing=timing, domain=Domain.SCOTT)
        with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
          Scheduler.run(
              _sampled_counter, horizon=4, timing=timing, domain=Domain.SCOTT
          )
        with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
          GraphBuilder(timing, domain=Domain.SCOTT)
        with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
          with psyre_equations(timing=timing, domain=Domain.SCOTT):
            pass
        self.assertFalse(is_building())
    # Under `Timing.SYNC`, `Domain.SCOTT` builds and runs.
    graph = build_graph(_sampled_counter, domain=Domain.SCOTT)
    self.assertIs(graph.domain, Domain.SCOTT)
    self.assertEqual(
        Scheduler.run(_sampled_counter, horizon=4, domain=Domain.SCOTT),
        _TRACES[Timing.SYNC],
    )

  def test_scott_domain_guard_at_run(self):
    for timing in (Timing.ASYNC,):
      with self.subTest(timing=timing):
        graph = _graph_with_one_stream(timing, Domain.SCOTT)
        with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
          Scheduler.run_graph(graph, horizon=2)
        with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
          Scheduler(timing, domain=Domain.SCOTT)
        with self.assertRaisesRegex(NotImplementedError, 'Domain.SCOTT'):
          GraphBuilder(graph=graph)
    # Under `Timing.SYNC`, `Domain.SCOTT` runs.
    graph = _graph_with_one_stream(Timing.SYNC, Domain.SCOTT)
    self.assertEqual(Scheduler.run_graph(graph, horizon=2), [1, 2])
    self.assertIs(Scheduler.domain, Domain.SCOTT)

  def test_graph_copies_keep_timing_and_domain(self):
    for timing in (None, *Timing):
      for domain in Domain:
        with self.subTest(timing=timing, domain=domain):
          graph = _graph_with_one_stream(timing, domain)
          for name, copy in (
              ('empty_like', graph.empty_like()),
              ('clone_unfinalized', graph.clone_unfinalized()),
              ('clone_streams', graph.clone_streams()[0]),
          ):
            with self.subTest(copy=name):
              self.assertEqual((copy.timing, copy.domain), (timing, domain))

  def test_lower_resets_keeps_timing_and_domain(self):
    for timing in Timing:
      with self.subTest(timing=timing):
        graph = build_graph(_reset_on_subclock, timing=timing)
        lowered = lower_resets(graph, check_clocks(graph))
        self.assertIsNot(lowered, graph)
        self.assertEqual(
            (lowered.timing, lowered.domain), (timing, Domain.KAHN)
        )
        self.assertTrue(lowered.is_resets_lowered_for(timing))

  def test_schematic_badge_names_timing_and_domain(self):
    for timing, domain, label in (
        (None, Domain.KAHN, 'Psyre'),
        (Timing.SYNC, Domain.KAHN, 'SYNC + KAHN'),
        (Timing.ASYNC, Domain.KAHN, 'ASYNC + KAHN'),
        (Timing.SYNC, Domain.SCOTT, 'SYNC + SCOTT'),
    ):
      with self.subTest(timing=timing, domain=domain):
        graph = build_graph(_sampled_counter, timing=timing, domain=domain)
        self.assertIn(
            f'psyre-viz-badge">{label} · {len(graph.nodes)} nodes<',
            visualize.visualize_graph(graph).html,
        )


if __name__ == '__main__':
  absltest.main()
