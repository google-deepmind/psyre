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
"""Psyre reactive dataflow DSL in Python.

Unifies synchronous Lustre / Lucid Synchrone semantics (`Timing.SYNC`;
Halbwachs et al., *Proc. IEEE* 1991; Caspi & Pouzet, *ICFP* 1996; Hamon &
Pouzet, *PPDP* 2000; Cohen et al., *POPL* 2006) with asynchronous deterministic
Kahn Process Networks (`Timing.ASYNC`; Kahn, *IFIP* 1974; Kahn & MacQueen,
*IFIP* 1977) and bidirectional ML dataflow extensions (`post` lookahead and
bounded buffers; Potop-Butucaru, Cohen, Plotkin & Pompougnac, 2023,
arXiv:2311.16977). Independently of the timing, the domain says in which order
the values of a stream are computed: in index order (`Domain.KAHN`, the
default) or each on its own (`Domain.SCOTT`, under `Timing.SYNC`), so that a
stream may be defined through `post` of itself.

Top-level export tiers (see `__all__`):
- **Core DSL & Streams:** `Stream`, `Absent`, `Bottom`, `Timing`, `Domain`,
  `EMPTY_WORD`, `StaticWord`, `StaticSequence`, `repeat`, `word_concat`, 22
  built-in primitives, and scalar/tuple math helpers (`axpy`, `exp`, `sumprod`,
  `tanh`, `random_stream`, `top2_softmax`, `grad_top2_softmax`).
- **Control:** `match` / `automaton` submodules (kept as submodules so
  `from psyre import match` never shadows `psyre.match`), plus top-level
  `reset`, `case`, `default`, `last`, `state`, `unless`, `until`.
- **Decorators:** `psyre_comb`, `psyre_sequ`, `psyre_loop`, `psyre_node`.
- **Build & Run:** `Graph`, `Node`, `NodeScope`, `GraphBuilder`, `build_graph`,
  `lower_resets`, `materialize_unifiers`, `lower_buffers`,
  `stream_unifier_controller`, `Scheduler`.
- **Analysis & Optimization:** `BASE_CLOCK`, `BASE_CLOCK_EXPR`, `BufferPlan`,
  `Clock`, `ClockAnalysis`, `ClockAnnotation`, `ClockConstraint`,
  `ClockContext`, `ClockEqConstraint`, `ClockError`, `ClockExpr`, `ClockStep`,
  `ClockSym`, `ClockSymStep`, `ClockVar`, `ExclusiveConstraint`,
  `NodeSignature`, `P`, `PartitionConstraint`, `PeriodicStep`, `PeriodicWord`,
  `PortClock`, `StreamUnifier`, `SubgraphInfo`, `SubgraphNodeInfo`,
  `SubgraphStreamInfo`, `ALWAYS_TRUE`, `ALWAYS_FALSE`, `always`, `never`,
  `every`, `burst`, `delay`, `clk`, `clock` (submodule), `clock_on`,
  `with_clock`, `check_clock`, `clock_eq`, `assume_exclusive`,
  `check_exclusive`, `check_partition`, `check_clocks`, `format_clock_expr`,
  `format_clock_step_expr`, `CausalityError`, `check_causality`,
  `find_instantaneous_cycle`, `causal_node_order`, `optimize_graph`,
  `eliminate_dead_code`, `find_live_nodes`, `find_dead_nodes`.
- **Trace Formatting:** `is_present`, `is_absent`, `is_bottom`,
  `present_values`, `format_cell`, `format_chronogram`, `print_chronogram`.
- **Extension Hooks:** `LazyThunk`, `is_thunk`, `force_thunk`, `resolve_stream`,
  `is_building`, `is_pure_step_func`, `register_primitives`,
  `require_sync_semantics`, `register_pytree_node`, `unregister_pytree_node`,
  `logger`, `__version__`.
"""

__version__ = '0.1.0'

# pylint: disable=g-importing-member,g-multiple-import
from psyre import async_primitives as _async_primitives  # pylint: disable=unused-import
from psyre import automaton
from psyre import clock
from psyre import match
from psyre import sync_primitives as _sync_primitives  # pylint: disable=unused-import
from psyre import sync_scott_primitives as _sync_scott_primitives  # pylint: disable=unused-import
from psyre.analysis import (
    CausalityError,
    causal_node_order,
    check_causality,
    find_instantaneous_cycle,
    topological_sort,
)
from psyre.automaton import state, unless, until
from psyre.builder import GraphBuilder, build_graph, lower_resets
from psyre.clock import (
    BASE_CLOCK,
    BufferPlan,
    Clock,
    ClockAnalysis,
    ClockContext,
    ClockError,
    ClockStep,
    ClockSymStep,
    NodeSignature,
    PeriodicStep,
    PortClock,
    StreamUnifier,
    SubgraphInfo,
    SubgraphNodeInfo,
    SubgraphStreamInfo,
    check_clocks,
    format_clock_expr,
    format_clock_step_expr,
)
from psyre.clock_expr import (
    BASE_CLOCK_EXPR,
    ClockAnnotation,
    ClockConstraint,
    ClockEqConstraint,
    ClockExpr,
    ClockSym,
    ClockVar,
    ExclusiveConstraint,
    PartitionConstraint,
    assume_exclusive,
    check_clock,
    check_exclusive,
    check_partition,
    clk,
    clock_eq,
    clock_on,
    with_clock,
)
from psyre.clock_lowering import (
    lower_buffers,
    materialize_unifiers,
    stream_unifier_controller,
)
from psyre.common import (
    Absent,
    Bottom,
    Domain,
    LazyThunk,
    Timing,
    buffer,
    counter,
    current,
    fby,
    fby_pytree,
    force_thunk,
    ifthenelse,
    is_,
    is_building,
    is_not,
    is_pure_step_func,
    is_thunk,
    logger,
    merge,
    morph,
    mux_pytree,
    pack_stream,
    post,
    pre,
    prefix_sum,
    psyre_comb,
    psyre_loop,
    psyre_node,
    psyre_sequ,
    register_primitives,
    require_sync_semantics,
    reset,
    scan,
    shift_reg,
    switch,
    to_bool,
    to_float,
    to_int,
    tree_reduce,
    unpack_stream,
    when,
    whennot,
)
from psyre.graph import Graph, Node, NodeScope
from psyre.match import case, default, last
from psyre.math import (
    axpy,
    exp,
    grad_top2_softmax,
    random_stream,
    sumprod,
    tanh,
    top2_softmax,
)
from psyre.optimization import (
    eliminate_dead_code,
    find_dead_nodes,
    find_live_nodes,
    optimize_graph,
)
from psyre.payload import (
    register_pytree_node,
    unregister_pytree_node,
)
from psyre.periodic_clock import (
    ALWAYS_FALSE,
    ALWAYS_TRUE,
    P,
    PeriodicWord,
    always,
    burst,
    delay,
    every,
    never,
)
from psyre.scheduler import Scheduler
from psyre.static_stream import (
    EMPTY_WORD,
    StaticSequence,
    StaticWord,
    repeat,
    word_concat,
)
from psyre.stream import (
    Stream,
    resolve_stream,
)
from psyre.trace import (
    format_cell,
    format_chronogram,
    is_absent,
    is_bottom,
    is_present,
    present_values,
    print_chronogram,
    slice_trace_at,
)

# pylint: enable=g-importing-member,g-multiple-import

__all__ = (
    # Core DSL & Streams
    'Absent',
    'Bottom',
    'Domain',
    'EMPTY_WORD',
    'StaticSequence',
    'StaticWord',
    'Stream',
    'Timing',
    'axpy',
    'buffer',
    'counter',
    'current',
    'exp',
    'fby',
    'fby_pytree',
    'grad_top2_softmax',
    'ifthenelse',
    'is_',
    'is_not',
    'merge',
    'morph',
    'mux_pytree',
    'pack_stream',
    'post',
    'pre',
    'prefix_sum',
    'random_stream',
    'repeat',
    'scan',
    'shift_reg',
    'sumprod',
    'switch',
    'tanh',
    'to_bool',
    'to_float',
    'to_int',
    'top2_softmax',
    'tree_reduce',
    'unpack_stream',
    'when',
    'whennot',
    'word_concat',
    # Control
    'automaton',
    'case',
    'default',
    'last',
    'match',
    'reset',
    'state',
    'unless',
    'until',
    # Decorators
    'psyre_comb',
    'psyre_loop',
    'psyre_node',
    'psyre_sequ',
    # Build & Run
    'Graph',
    'GraphBuilder',
    'Node',
    'NodeScope',
    'Scheduler',
    'build_graph',
    'lower_buffers',
    'lower_resets',
    'materialize_unifiers',
    'stream_unifier_controller',
    # Analysis & Optimization
    'ALWAYS_FALSE',
    'ALWAYS_TRUE',
    'BASE_CLOCK',
    'BASE_CLOCK_EXPR',
    'BufferPlan',
    'CausalityError',
    'Clock',
    'ClockAnalysis',
    'ClockAnnotation',
    'ClockConstraint',
    'ClockContext',
    'ClockEqConstraint',
    'ClockError',
    'ClockExpr',
    'ClockStep',
    'ClockSym',
    'ClockSymStep',
    'ClockVar',
    'ExclusiveConstraint',
    'NodeSignature',
    'P',
    'PartitionConstraint',
    'PeriodicStep',
    'PeriodicWord',
    'PortClock',
    'StreamUnifier',
    'SubgraphInfo',
    'SubgraphNodeInfo',
    'SubgraphStreamInfo',
    'always',
    'assume_exclusive',
    'burst',
    'causal_node_order',
    'check_causality',
    'check_clock',
    'check_clocks',
    'check_exclusive',
    'check_partition',
    'clk',
    'clock',
    'clock_eq',
    'clock_on',
    'delay',
    'eliminate_dead_code',
    'every',
    'find_dead_nodes',
    'find_instantaneous_cycle',
    'find_live_nodes',
    'format_clock_expr',
    'format_clock_step_expr',
    'never',
    'optimize_graph',
    'topological_sort',
    'with_clock',
    # Trace Formatting
    'format_cell',
    'format_chronogram',
    'is_absent',
    'is_bottom',
    'is_present',
    'present_values',
    'print_chronogram',
    'slice_trace_at',
    # Extension Hooks & Metadata
    'LazyThunk',
    '__version__',
    'force_thunk',
    'is_building',
    'is_pure_step_func',
    'is_thunk',
    'logger',
    'register_primitives',
    'register_pytree_node',
    'require_sync_semantics',
    'resolve_stream',
    'unregister_pytree_node',
)
