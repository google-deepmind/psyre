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
"""Graphviz/DOT schematic layout builder for Psyre Graphs.

Clusters nodes hierarchically by automaton scope and synchronous `>>` subclock
steps (Halbwachs et al., 1991), routing delayed feedback cycles via `dir=back`
and delegating custom glyph SVG post-processing to `psyre.gui`.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import dataclasses
import html
import itertools
import math
import os
import re
import shutil
import subprocess
import threading
from typing import Any

from psyre import analysis
from psyre import clock
from psyre import common
from psyre import graph as graph_lib
from psyre import gui
from psyre import payload
from psyre import stream as stream_lib
import pydot

RankDir = gui.RankDir
SplineMode = gui.SplineMode
GraphVisualization = gui.GraphVisualization

_DOT_SPLINE_MODES: Mapping[str, str] = {
    'spline': 'true',
    'rounded': 'polyline',
    'polyline': 'polyline',
    'curved': 'curved',
    'ortho': 'ortho',
    'line': 'line',
}

_SELECTOR_OPS = ('when', 'whennot')
_MUX_OPS = ('merge', 'switch')
_FBY_LIKE_OPS = ('fby', 'pre')
_COUNTED_STATEFUL_OPS = (*_FBY_LIKE_OPS, 'post', 'morph')
_COUNTER_PORT_LABELS: Mapping[int, str] = {
    0: 'start',
    1: 'tick',
    2: 'max',
    3: '%',
}
_NET_REF_THRESHOLD = 600
_BROADCAST_FANOUT_THRESHOLD = 8
_NODE_BROADCAST_FANOUT_THRESHOLD = 16
_MAX_SINGLETON_LEAVES = 24
_FONT = '"Helvetica"'
_SLUG_RE = re.compile(r'[^A-Za-z0-9_]+')
_GRID_NAME_RE = re.compile(r'^(?P<stem>.+)_(?P<row>\d+)_(?P<col>\d+)$')
_ANON_OUT_RE = re.compile(r'out(\[\d+\])*')

_BINARY_OP_GLYPHS: Mapping[str, str] = {
    'add': '+',
    'sub': '-',
    'mul': '×',
    'matmul': '@',
    'truediv': '/',
    'floordiv': '//',
    'mod': '%',
    'pow': '**',
    'lshift': '<<',
    'rshift': '>>',
    'and': '∧',
    'or': '∨',
    'xor': '⊕',
}
_DUNDER_OP_GLYPHS: Mapping[str, str] = {
    **{f'__{op}__': glyph for op, glyph in _BINARY_OP_GLYPHS.items()},
    **{f'__r{op}__': glyph for op, glyph in _BINARY_OP_GLYPHS.items()},
    '__pos__': '+',
    '__neg__': '-',
    '__invert__': '¬',
    '__abs__': '|·|',
    '__lt__': '<',
    '__le__': '≤',
    '__eq__': '=',
    '__ne__': '≠',
    '__gt__': '>',
    '__ge__': '≥',
}
_DUNDER_GLYPH_SET = frozenset(_DUNDER_OP_GLYPHS.values())
_LOGIC_GATE_OPS: Mapping[str, gui.NodeKind] = {
    '__and__': 'and_gate',
    '__rand__': 'and_gate',
    '__or__': 'or_gate',
    '__ror__': 'or_gate',
    '__invert__': 'not_gate',
}
_LOGIC_GATE_KINDS = frozenset(_LOGIC_GATE_OPS.values())

_DEFAULT_NODE_LOCAL_NAMES = frozenset({
    'case',
    'last',
    'pnr',
    'pns',
    'state',
    'state_nr',
    'state_ns',
    'state_r',
    'state_s',
    'switch',
    'whennot',
})

_DOT_INSTALL_HINT = (
    'Install Graphviz so `dot` is on PATH (e.g. `apt install graphviz` or '
    '`brew install graphviz`), or pass `dot_prog=/path/to/dot`.'
)


def _fmt_dot_attrs(attrs: Mapping[str, Any]) -> str:
  if not attrs:
    return ''
  return ' [' + ', '.join(f'{k}={v}' for k, v in attrs.items()) + ']'


class _FastNode:
  """Lightweight direct-DOT node stand-in avoiding `pydot` quoting overhead."""

  __slots__ = ('name', 'attrs')

  def __init__(self, name: str, **attrs: Any) -> None:
    self.name = name
    self.attrs = attrs

  def set(self, key: str, value: Any) -> None:
    self.attrs[key] = value

  def write_to(self, out: list[str]) -> None:
    out.append(f'{self.name}{_fmt_dot_attrs(self.attrs)};')


class _FastGraph:
  """Lightweight direct-DOT container for `digraph`, `cluster`, and `subgraph`."""

  __slots__ = ('header', 'attrs', 'items')

  def __init__(self, header: str, **attrs: Any) -> None:
    self.header, self.attrs, self.items = header, attrs, []

  def add_node(self, node: _FastNode) -> None:
    self.items.append(node)

  def add_edge(self, edge: str) -> None:
    self.items.append(edge)

  def add_subgraph(self, sg: '_FastGraph') -> None:
    self.items.append(sg)

  def set(self, key: str, value: Any) -> None:
    self.attrs[key] = value

  def write_to(self, out: list[str]) -> None:
    out.append(f'{self.header} {{')
    out.extend(f'{k}={v};' for k, v in self.attrs.items())
    for item in self.items:
      if isinstance(item, str):
        out.append(item)
      else:
        item.write_to(out)
    out.append('}')

  def to_string(self) -> str:
    out: list[str] = []
    self.write_to(out)
    return '\n'.join(out)


class _ReachDAG:
  """Incremental bitset reachability tracker over DOT node identifiers."""

  __slots__ = ('_ids', '_reach', '_rev')

  def __init__(self) -> None:
    self._ids: dict[str, int] = {}
    self._reach: list[int] = []
    self._rev: list[list[int]] = []

  def _idx(self, key: str) -> int:
    idx = self._ids.get(key)
    if idx is None:
      idx = len(self._reach)
      self._ids[key] = idx
      self._reach.append(0)
      self._rev.append([])
    return idx

  def bit_of(self, key: str) -> int:
    """Returns the bitmask bit for `key`, or `0` if untracked."""
    idx = self._ids.get(key)
    return 0 if idx is None else (1 << idx)

  def reach_mask(self, key: str) -> int:
    """Returns the reachable-node bitmask from `key`, or `0` if untracked."""
    idx = self._ids.get(key)
    return 0 if idx is None else self._reach[idx]

  def can_reach(self, start: str, target: str) -> bool:
    if start == target:
      return True
    u, v = self._ids.get(start), self._ids.get(target)
    return u is not None and v is not None and bool((self._reach[u] >> v) & 1)

  def add_edge(self, src: str, dst: str) -> None:
    """Records constrained edge `src -> dst` and propagates reachability."""
    if src == dst:
      return
    u, v = self._idx(src), self._idx(dst)
    add_mask = (1 << v) | self._reach[v]
    if (self._reach[u] & add_mask) == add_mask:
      return
    self._rev[v].append(u)
    stack = [u]
    while stack:
      curr = stack.pop()
      cur_mask = self._reach[curr]
      new_mask = cur_mask | add_mask
      if new_mask != cur_mask:
        self._reach[curr] = new_mask
        stack.extend(self._rev[curr])


def _get_dot_binary(dot_prog: str | None = None) -> str:
  """Resolves the Graphviz `dot` executable from bundled path or PATH."""
  if dot_prog is not None:
    return dot_prog
  bundled = os.path.abspath(
      os.path.join(os.path.dirname(__file__), '..', '..', 'graphviz', 'dot')
  )
  if os.path.isfile(bundled) and os.access(bundled, os.X_OK):
    return bundled
  if (found := shutil.which('dot')) is not None:
    return found
  raise FileNotFoundError(
      f'Graphviz `dot` executable not found on PATH. {_DOT_INSTALL_HINT}'
  )


def _run_dot_svg(dot_src: str, prog: str) -> str:
  """Runs Graphviz `dot -Tsvg` on `dot_src` and returns UTF-8 SVG markup."""
  try:
    proc = subprocess.run(
        [prog, '-Tsvg'],
        input=dot_src.encode('utf-8'),
        capture_output=True,
        check=False,
    )
  except FileNotFoundError as err:
    raise FileNotFoundError(
        f'Graphviz executable {prog!r} not found. {_DOT_INSTALL_HINT}'
    ) from err
  err_msg = proc.stderr.decode('utf-8', errors='replace').strip()
  if b'<svg' not in proc.stdout or b'</svg>' not in proc.stdout:
    raise RuntimeError(
        f'Graphviz dot failed (code {proc.returncode}): '
        f'{err_msg or "missing <svg> output"}'
    )
  if proc.returncode != 0:
    common.logger.warning(
        'Graphviz dot exited with code %d but produced valid SVG: %s',
        proc.returncode,
        err_msg or '(no stderr)',
    )
  return proc.stdout.decode('utf-8')


def _quote_dot(text: str) -> str:
  """Quotes an arbitrary string safely for Graphviz DOT syntax."""
  escaped = (
      text.replace('\\', '\\\\')
      .replace('"', '\\"')
      .replace('\r', '')
      .replace('\n', '\\n')
  )
  return f'"{escaped}"'


def _left_port_col_pt(port_labels: tuple[str, ...]) -> float:
  """Returns reserved left-column width in points for interior pin labels."""
  non_empty = [p for p in port_labels if p]
  if not non_empty:
    return 0.0
  return (
      max((10.0 if p == 'tick' else 4.5) + 4.8 * len(p) for p in non_empty)
      + 6.0
  )


def _format_dot_label(
    label: str,
    num_left_inputs: int,
    rankdir: RankDir,
    *,
    min_width_in: float = 0.0,
    min_height_in: float = 0.0,
    pad_pt: int = 6,
    left_pad_pt: int = 0,
) -> str:
  """Formats a DOT node label, adding vertical left input ports in LR mode."""
  if rankdir != 'LR' or num_left_inputs < 2:
    return _quote_dot(label)
  escaped = html.escape(label).replace('\n', '<BR/>')
  w_pt = max(0, round(min_width_in * 72.0) - left_pad_pt)
  h_pt = max(14 * num_left_inputs, round(min_height_in * 72.0))
  row_h = max(12, h_pt // num_left_inputs)
  td_attrs = f'ROWSPAN="{num_left_inputs}" HEIGHT="{h_pt}"'
  if w_pt > 0:
    td_attrs += f' WIDTH="{w_pt}"'
  if label:
    td_attrs += f' CELLPADDING="{pad_pt}"'
  rows = [
      f'<TR><TD PORT="in0" WIDTH="{left_pad_pt}" HEIGHT="{row_h}"></TD>'
      f'<TD {td_attrs}>{escaped}</TD></TR>'
  ]
  rows.extend(
      f'<TR><TD PORT="in{idx}" WIDTH="{left_pad_pt}"'
      f' HEIGHT="{row_h}"></TD></TR>'
      for idx in range(1, num_left_inputs)
  )
  return (
      '<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0">'
      + ''.join(rows)
      + '</TABLE>>'
  )


def _join_truncated(items: Sequence[str], limit: int, sep: str) -> str:
  joined = sep.join(items[:limit])
  return f'{joined}{sep}…' if len(items) > limit else joined


def _slug(text: str) -> str:
  return _SLUG_RE.sub('_', text)


def _decode_prefix_label(pfx: str) -> str:
  """Decodes percent-escaped scope prefix segments for human-readable labels."""
  return pfx.replace('%2F', '/').replace('%25', '%')


def _parent_prefix(pfx: str) -> str:
  return pfx.rsplit('/', 1)[0] if '/' in pfx else ''


def _ancestor_prefixes(pfx: str) -> tuple[str, ...]:
  if not pfx:
    return ()
  parts = [part for part in pfx.split('/') if part]
  return tuple('/'.join(parts[:depth]) for depth in range(1, len(parts) + 1))


_SCOPE_SIG_TOOLTIP_MAX_CHARS = 240
_SCOPE_SIG_TOOLTIP_MAX_PORTS = 3


def _format_port_list_summary(
    ports: Sequence[clock.PortClock], *, max_ports: int
) -> str:
  """Formats a port list concisely when a scope has many ports."""
  items = [f'{p.name}: {p.clock_expr}' for p in ports[:max_ports]]
  remaining = len(ports) - len(items)
  if remaining > 0:
    items.append(f'… +{remaining} more')
  return ', '.join(items)


def _format_scope_sig_tooltip(sig: clock.NodeSignature) -> str:
  """Returns concise tooltip signature text (full signature stays in data attr)."""
  body = sig.format_compact(include_header=False)
  if len(body) <= _SCOPE_SIG_TOOLTIP_MAX_CHARS:
    return body
  in_str = _format_port_list_summary(
      sig.inputs, max_ports=_SCOPE_SIG_TOOLTIP_MAX_PORTS
  )
  out_str = _format_port_list_summary(
      sig.outputs, max_ports=_SCOPE_SIG_TOOLTIP_MAX_PORTS
  )
  clauses: list[str] = []
  if sig.resets:
    rst_str = _format_port_list_summary(
        sig.resets, max_ports=_SCOPE_SIG_TOOLTIP_MAX_PORTS
    )
    clauses.append(f'[reset: {rst_str}]')
  if sig.captured:
    cap_str = _format_port_list_summary(
        sig.captured, max_ports=_SCOPE_SIG_TOOLTIP_MAX_PORTS
    )
    clauses.append(f'[captured: {cap_str}]')
  extra = f" {' '.join(clauses)}" if clauses else ''
  return f'({in_str}){extra} -> ({out_str})'


_ActKey = tuple[clock.ClockStepLike | str, ...]


def _act_key_for_clock(clk: clock.Clock) -> _ActKey:
  """Extracts the ordered cluster step key for an extended `Clock`."""
  if clk.is_never:
    return (clock.PeriodicStep(clock.ALWAYS_FALSE),)
  if not clk.is_polymorphic:
    return clock.BASE_CLOCK.relative_steps(clk) or ()
  lp = clk.leading_periodic
  prefix = (clock.PeriodicStep(lp),) if lp is not None else ()
  assert clk.var is not None
  return (*prefix, *clk.left_steps, clk.var, *clk.steps)


def _lcp_act_keys(keys: Sequence[_ActKey]) -> _ActKey:
  """Returns the longest common prefix across non-empty activity `keys`."""
  common_key = keys[0]
  for key in keys[1:]:
    lim = min(len(common_key), len(key))
    lcp = next((i for i in range(lim) if common_key[i] != key[i]), lim)
    common_key = common_key[:lcp]
    if not common_key:
      break
  return common_key


def _compute_scope_grid_containers(
    fsm_prefixes: Sequence[str],
    base_act: Mapping[str, _ActKey],
) -> tuple[dict[str, _ActKey], frozenset[tuple[str, _ActKey]]]:
  """Maps 2D scope-grid cells to their shared parent activity clock.

  Child scopes matching `<stem>_<row>_<col>` under the same parent scope with
  unique coordinates spanning at least 2 rows and 2 columns are placed in one
  shared `(parent_pfx, common_act)` container so heterogeneous per-cell clocks
  (such as wavefront `delay(i + j)` clocks or DCE'd boundary registers) do not
  eject cells from the 2D grid.

  Args:
    fsm_prefixes: Encoded hierarchy prefixes present in the graph.
    base_act: Per-prefix base activity clock keys.

  Returns:
    `(scope_parent_act, grid_parents)` mapping each 2D grid cell prefix to its
    shared parent container activity key, plus the set of `(parent_pfx, act)`
    containers directly owning a 2D scope grid.
  """
  by_parent_stem: dict[tuple[str, str], list[tuple[int, int, str]]] = {}
  for pfx in fsm_prefixes:
    local = _decode_prefix_label(pfx.rsplit('/', 1)[-1])
    if (m := _GRID_NAME_RE.fullmatch(local)) is None:
      continue
    by_parent_stem.setdefault(
        (_parent_prefix(pfx), m.group('stem')), []
    ).append((int(m.group('row')), int(m.group('col')), pfx))
  scope_parent_act: dict[str, _ActKey] = {}
  grid_parents: set[tuple[str, _ActKey]] = set()
  for (parent_pfx, _), entries in by_parent_stem.items():
    coords = {(r, c) for r, c, _ in entries}
    rows = {r for r, _, _ in entries}
    cols = {c for _, c, _ in entries}
    if len(coords) != len(entries) or len(rows) < 2 or len(cols) < 2:
      continue
    common_act = _lcp_act_keys([base_act[pfx] for _, _, pfx in entries])
    parent_base = base_act.get(parent_pfx, ()) if parent_pfx else ()
    if common_act[: len(parent_base)] != parent_base:
      common_act = parent_base
    for _, _, pfx in entries:
      scope_parent_act[pfx] = common_act
    grid_parents.add((parent_pfx, common_act))
  return scope_parent_act, frozenset(grid_parents)


def _format_act_clock(
    act_key: _ActKey,
    graph: graph_lib.Graph | None = None,
) -> str:
  """Formats an activity-cluster `_ActKey` in unified Psyre clock syntax."""
  if not act_key:
    return 'base'
  enclosing_shift = clock.leading_pure_shift(act_key)
  parts: list[str] = []
  for tok in act_key:
    if isinstance(tok, str):
      parts.append(tok)
    else:
      step_str = clock.format_clock_step_expr(
          tok, graph=graph, enclosing_shift=enclosing_shift
      )
      if step_str == '(f)*':
        return '(f)*'
      if step_str != 'base':
        parts.append(step_str)
  return ' >> '.join(parts) if parts else 'base'


def _format_static_stream(stream: stream_lib.Stream) -> str:
  spec = stream.static_sequence
  return '' if spec is None else spec.format_compact()


def _has_static_seq_exp(stream: stream_lib.Stream) -> bool:
  """Returns True when `_format_static_stream(stream)` carries `k`/`*`."""
  spec = stream.static_sequence
  return spec is not None and not spec.is_one_periodic


def _node_displays_static_seq(node: graph_lib.Node, local: str) -> bool:
  """Returns True when `node`'s display name is a non-1-periodic sequence."""
  if not node.is_static_stream() or (local or node.op) != 'static_stream':
    return False
  src = node.kwargs.get('source')
  return isinstance(src, stream_lib.Stream) and _has_static_seq_exp(src)


def _static_seq_prefix_offset(prefix: str) -> int:
  """Returns the character offset on the last line after `prefix`."""
  return len(prefix.rsplit('\n', 1)[-1].replace('\r', ''))


def _encode_scope_prefix(prefixes: Sequence[str]) -> str:
  if not prefixes:
    return ''
  return '/'.join(
      seg.replace('%', '%25').replace('/', '%2F') for seg in prefixes
  )


def _node_automaton_prefix(node: graph_lib.Node) -> str:
  if not node.prefixes:
    return ''
  return _encode_scope_prefix([seg for seg, _ in node.prefixes])


def _node_local_name(
    node: graph_lib.Node, raw_pfx: str | None = None
) -> str:
  """Returns `node.name` stripped of its enclosing hierarchy prefix."""
  if not node.name:
    return ''
  if node.prefixes:
    pfx = (
        '/'.join(seg for seg, _ in node.prefixes)
        if raw_pfx is None
        else raw_pfx
    )
    if pfx and node.name.startswith(f'{pfx}/'):
      return node.name[len(pfx) + 1 :]
  return node.name


def _is_custom_local_name(local: str, op: str) -> bool:
  return bool(local) and local != op and local not in _DEFAULT_NODE_LOCAL_NAMES


def _is_stream_getitem_node(node: graph_lib.Node) -> bool:
  """Returns True when `node` is a `Stream.__getitem__` projection op."""
  return node.op == '__getitem__' and common.is_step_of(
      stream_lib.Stream, '__getitem__', node.step_func
  )


def _static_tuple_projection(
    node: graph_lib.Node,
) -> tuple[stream_lib.Stream, int] | None:
  """Returns `(source_stream, index)` for a static non-negative `s[i]` op."""
  if (
      node.is_stateful
      or node.resets
      or not _is_stream_getitem_node(node)
      or _is_custom_local_name(_node_local_name(node), node.op)
  ):
    return None
  call_args, call_kwargs = payload.materialize_comb_call(
      node.kwargs, node.inputs
  )
  if call_kwargs or len(call_args) != 2:
    return None
  target, key = call_args
  if (
      isinstance(target, stream_lib.Stream)
      and isinstance(key, int)
      and not isinstance(key, bool)
      and key >= 0
  ):
    return target, key
  return None


def _collapse_tuple_projections(
    target_graph: graph_lib.Graph,
    clocks: clock.ClockAnalysis,
) -> dict[int, tuple[graph_lib.Node, int]]:
  """Maps collapsible static `s[i]` projection node IDs to `(producer, i)`."""
  raw_nodes = target_graph.nodes
  output_leaf_sids = {
      s.id for s in graph_lib.iter_output_leaves(target_graph.output)
  }
  reset_sids: set[int] = set()
  for n in raw_nodes:
    for r in n.resets:
      reset_sids.add(r.id)
  proj_map: dict[int, tuple[graph_lib.Node, int]] = {}
  for prod in raw_nodes:
    if (
        prod.builtin_op() is not None
        or _is_stream_getitem_node(prod)
        or prod.output.id in output_leaf_sids
        or prod.output.id in reset_sids
    ):
      continue
    consumers = target_graph.consumers(prod.output)
    if not consumers:
      continue
    prod_clk = clocks.node_clock(prod)
    candidate: list[tuple[int, int]] = []
    all_collapsible = True
    for cons in consumers:
      proj = _static_tuple_projection(cons)
      if (
          proj is None
          or proj[0].id != prod.output.id
          or cons.prefixes != prod.prefixes
          or clocks.node_clock(cons) != prod_clk
      ):
        all_collapsible = False
        break
      candidate.append((cons.id, proj[1]))
    if all_collapsible:
      for cons_id, proj_idx in candidate:
        proj_map[cons_id] = (prod, proj_idx)
  return proj_map


class _DynPlaceholder:
  """Sentinel materialized into container keys to render dynamic slots as `·`."""

  def __repr__(self) -> str:
    return '·'


_DYN_PLACEHOLDER = _DynPlaceholder()


@dataclasses.dataclass(frozen=True, slots=True)
class _SetitemInfo:
  """Parsed operands and display metadata for a `Stream.__setitem__` node."""

  key_ports: tuple[int, ...]
  val_ports: tuple[int, ...]
  key_label: str
  val_static_label: str
  val_stream: stream_lib.Stream | None


@dataclasses.dataclass(frozen=True, slots=True)
class _WriteEdge:
  """Resolved source and routing flags for one collapsed write edge."""

  write_id: int
  key_label: str
  edge_label: str
  src_ep: str
  tip: str
  is_inline: bool
  is_back: bool
  is_self: bool


def _format_key(key: Any) -> str:
  """Formats a `Stream.__setitem__` key concisely for schematic labels."""
  if isinstance(key, slice):
    s0 = '' if key.start is None else _format_key(key.start)
    s1 = '' if key.stop is None else _format_key(key.stop)
    return (
        f'{s0}:{s1}'
        if key.step is None
        else f'{s0}:{s1}:{_format_key(key.step)}'
    )
  if isinstance(key, tuple) and not common.is_namedtuple(key):
    if len(key) == 1:
      return f'{_format_key(key[0])},'
    return ', '.join(_format_key(x) for x in key) if key else '()'
  return common.format_tag(key, 16)


def _parse_setitem_node(node: graph_lib.Node) -> _SetitemInfo | None:
  """Extracts key/value templates from a `Stream.__setitem__` node."""
  if not (
      node.op == '__setitem__'
      and node.inputs
      and common.is_step_of(stream_lib, '_stream_setitem', node.step_func)
  ):
    return None
  plan = node.kwargs.get(payload.CALL_PLAN_KWARG)
  if isinstance(plan, payload.CombCallPlan):
    if (
        plan.kwargs_template
        or len(plan.args_template) != 3
        or plan.args_template[0] != payload.DynamicSlot(0)
    ):
      return None
    _, key_tmpl, val_tmpl = plan.args_template
  elif not node.kwargs and len(node.inputs) == 3:
    key_tmpl, val_tmpl = payload.DynamicSlot(1), payload.DynamicSlot(2)
  else:
    return None
  key_ports = tuple(payload.iter_plan_slots(key_tmpl))
  val_ports = tuple(payload.iter_plan_slots(val_tmpl))
  if isinstance(key_tmpl, payload.DynamicSlot):
    key_obj: Any = _DYN_PLACEHOLDER
  elif isinstance(key_tmpl, payload.ContainerTemplate):
    try:
      key_obj = key_tmpl.materialize((_DYN_PLACEHOLDER,) * len(node.inputs))
    except (TypeError, ValueError):
      key_obj = _DYN_PLACEHOLDER
  else:
    key_obj = key_tmpl
  val_stream = None
  if (
      isinstance(val_tmpl, payload.DynamicSlot)
      and 0 <= val_tmpl.index < len(node.inputs)
  ):
    val_stream = node.inputs[val_tmpl.index]
  return _SetitemInfo(
      key_ports=key_ports,
      val_ports=val_ports,
      key_label=_format_key(key_obj),
      val_static_label='' if val_ports else common.format_tag(val_tmpl, 16),
      val_stream=val_stream,
  )


def _setitem_port_label(info: _SetitemInfo, port_idx: int) -> str:
  """Returns the semantic pin/role label for one `__setitem__` input port."""
  if port_idx == 0:
    return 'obj'
  for ports, single, multi in (
      (info.key_ports, 'key', 'k'),
      (info.val_ports, 'val', 'v'),
  ):
    if port_idx in ports:
      return single if len(ports) == 1 else f'{multi}{ports.index(port_idx)}'
  return f'in{port_idx}'


def _analyze_setitem_nodes(
    target_graph: graph_lib.Graph,
    clocks: clock.ClockAnalysis,
    cycle_ids: set[int],
) -> tuple[
    dict[int, _SetitemInfo],
    dict[int, stream_lib.Stream],
    dict[int, tuple[graph_lib.Node, ...]],
]:
  """Identifies mutable container targets and collapsible static writes."""
  output_leaf_sids = {
      s.id for s in graph_lib.iter_output_leaves(target_graph.output)
  }
  info_by_nid: dict[int, _SetitemInfo] = {}
  containers: dict[int, stream_lib.Stream] = {}
  writes_by_sid: dict[int, list[graph_lib.Node]] = {}
  for node in target_graph.nodes:
    info = _parse_setitem_node(node)
    if info is None:
      continue
    info_by_nid[node.id] = info
    target = node.inputs[0]
    if target_graph.producer(target) is not None:
      continue
    containers[target.id] = target
    if (
        not info.key_ports
        and (info.val_stream is not None or not info.val_ports)
        and not node.prefixes
        and clocks.node_clock(node).is_base
        and not node.resets
        and not _is_custom_local_name(_node_local_name(node), node.op)
        and node.id not in cycle_ids
        and node.output.id not in output_leaf_sids
        and not target_graph.consumers(node.output)
    ):
      writes_by_sid.setdefault(target.id, []).append(node)
  return (
      info_by_nid,
      containers,
      {sid: tuple(ws) for sid, ws in writes_by_sid.items()},
  )


def _counted_delay(node: graph_lib.Node) -> int | None:
  """Returns `n > 1` for counted stateful ops (`fby`/`pre`/`post`/`morph`)."""
  if not node.is_primitive(*_COUNTED_STATEFUL_OPS):
    return None
  n_val = node.kwargs.get('n', 1)
  if isinstance(n_val, int) and not isinstance(n_val, bool) and n_val > 1:
    return n_val
  return None


def _node_display_name(
    node: graph_lib.Node,
    local: str | None = None,
    *,
    setitem_info: _SetitemInfo | None = None,
) -> str:
  """Returns the short display label rendered inside a primitive node."""
  key = (_node_local_name(node) if local is None else local) or node.op
  if node.is_static_stream() and key == 'static_stream':
    src = node.kwargs.get('source')
    if isinstance(src, stream_lib.Stream):
      return _format_static_stream(src)
  if setitem_info is not None and not _is_custom_local_name(key, node.op):
    if setitem_info.val_static_label:
      return f'[{setitem_info.key_label}] ← {setitem_info.val_static_label}'
    return f'[{setitem_info.key_label}] ←'
  return _DUNDER_OP_GLYPHS.get(key, key)


def _label_line_metrics(text: str) -> tuple[int, int]:
  """Returns `(num_lines, max_line_len)` for a node label."""
  lines = text.splitlines() or [text]
  return len(lines), max(len(line) for line in lines)


def _is_counter_elided_none(
    node: graph_lib.Node,
    port_idx: int,
    stream: stream_lib.Stream,
    producer_by_sid: Mapping[int, graph_lib.Node],
    stream_names: Mapping[int, str],
) -> bool:
  """Returns True for `counter`'s unused static `None` slot when `mod_val` is set."""
  return (
      port_idx == 2
      and len(node.inputs) >= 4
      and node.is_primitive('counter')
      and stream.id not in producer_by_sid
      and stream.id not in stream_names
      and stream.is_one_periodic
      and stream.const_value is None
  )


def _explicit_stream_names(
    target_graph: graph_lib.Graph,
    producer_by_sid: Mapping[int, graph_lib.Node],
) -> dict[int, str]:
  """Maps stream IDs to explicit user-assigned names in a single scan."""
  names: dict[int, str] = {}
  for stream in target_graph.streams:
    prod = producer_by_sid.get(stream.id)
    first_explicit = ''
    for s_name in target_graph.stream_names(stream):
      if not target_graph.is_explicit_stream_name(stream, s_name):
        continue
      if not first_explicit:
        first_explicit = s_name
      if prod is not None and s_name != prod.name:
        names[stream.id] = s_name
        break
    else:
      if first_explicit:
        names[stream.id] = first_explicit
  return names


def _iter_output_paths(
    value: Any,
    prefix: str = 'out',
    stream_names: Mapping[int, str] | None = None,
    seen: set[int] | None = None,
) -> Iterator[tuple[str, stream_lib.Stream]]:
  """Yields `(label_path, Stream)` pairs for leaves of `graph.output`."""
  if value is None:
    return
  is_anon = bool(_ANON_OUT_RE.fullmatch(prefix))
  if isinstance(value, stream_lib.Stream):
    if is_anon and stream_names and value.id in stream_names:
      yield stream_names[value.id].rsplit('/', 1)[-1], value
    else:
      yield prefix, value
    return
  reg = graph_lib.decompose_registered_pytree(value)
  if reg is None and not isinstance(value, (tuple, list, Mapping)):
    return
  active = set() if seen is None else seen
  obj_id = id(value)
  if obj_id in active:
    raise ValueError('Cyclic container detected in Psyre output.')
  active.add(obj_id)
  try:
    if common.is_namedtuple(value):
      for field_name, item in zip(value._fields, value):  # pylint: disable=protected-access
        sub = field_name if is_anon else f'{prefix}.{field_name}'
        yield from _iter_output_paths(item, sub, stream_names, active)
    elif reg is not None:
      for idx, item in enumerate(reg[1]):
        yield from _iter_output_paths(
            item, f'{prefix}[{idx}]', stream_names, active
        )
    elif isinstance(value, Mapping):
      for key, item in value.items():
        key_str = str(key)
        sub = key_str if is_anon else f'{prefix}.{key_str}'
        yield from _iter_output_paths(item, sub, stream_names, active)
    else:
      for idx, item in enumerate(value):
        yield from _iter_output_paths(
            item, f'{prefix}[{idx}]', stream_names, active
        )
  finally:
    active.discard(obj_id)


def _merge_arm_labels(node: graph_lib.Node) -> dict[int, str]:
  """Extracts concise arm tag labels for a `merge`/`switch` node's inputs."""
  lookup = node.kwargs.get('lookup')
  if not isinstance(lookup, common.MergeSelector):
    return {}
  if lookup.is_boolean:
    return {1: 'T', 2: 'F'}
  by_arm: dict[int, list[str]] = {}
  for (_, tag), arm_idx in lookup.arms.items():
    by_arm.setdefault(arm_idx, []).append(common.format_tag(tag, 12))
  labels = {
      arm_idx + 1: _join_truncated(tags, 2, ',')
      for arm_idx, tags in by_arm.items()
  }
  if lookup.default_index is not None:
    port = lookup.default_index + 1
    existing = labels.get(port)
    labels[port] = f'{existing}|_' if existing else '_'
  return labels


def _when_selector_label(node: graph_lib.Node) -> str:
  """Extracts a concise tag predicate label for a multi-valued `when` node."""
  selector = node.kwargs.get('selector')
  if not isinstance(selector, common.WhenSelector) or selector.is_boolean:
    return ''
  tags = [
      common.format_tag(tag, 12)
      for _, tag in sorted(selector.values, key=repr)
  ]
  if not tags:
    return '*' if selector.negated else '∅'
  if len(tags) == 1:
    return f'≠{tags[0]}' if selector.negated else f'={tags[0]}'
  joined = _join_truncated(tags, 2, ',')
  return f'∉{{{joined}}}' if selector.negated else f'∈{{{joined}}}'


def _node_palette(node: graph_lib.Node, in_cycle: bool) -> tuple[str, str, str]:
  """Returns `(fill, border, text)` hex colors for a primitive Node."""
  if in_cycle:
    return gui.STYLE_CYCLE
  if node.is_primitive(*_SELECTOR_OPS):
    return gui.STYLE_SELECTOR
  if node.is_primitive(*_MUX_OPS, 'current'):
    return gui.STYLE_MUX
  if node.is_primitive(*_FBY_LIKE_OPS, 'shift'):
    return gui.STYLE_FBY
  if node.is_primitive('post'):
    return gui.STYLE_POST
  if node.is_static_stream():
    return gui.STYLE_STATIC_STREAM
  if node.is_stateful:
    return gui.STYLE_STATEFUL
  return gui.STYLE_COMB


def _node_tooltip(
    node: graph_lib.Node,
    disp_name: str,
    full_name: str,
    clk_str: str,
    stream_names: Mapping[int, str],
    in_cycle: bool,
    sig_str: str = '',
    proj_indices: tuple[int, ...] = (),
    setitem_info: _SetitemInfo | None = None,
    buf_plan: clock.BufferPlan | None = None,
) -> str:
  """Builds a multi-field summary string for tooltips and node inspection."""
  parts: list[str] = []
  if full_name != node.op:
    parts.append(f'name={full_name}')
  parts.extend((f'op={node.op}', f'id=#{node.id}', f'clock={clk_str}'))
  if sig_str:
    parts.append(f'sig={sig_str}')
  out_name = stream_names.get(node.output.id, '')
  if out_name and out_name not in {disp_name, full_name, node.name}:
    parts.append(f'stream={out_name}')
  if proj_indices:
    idx_str = _join_truncated([str(i) for i in proj_indices], 8, ',')
    parts.append(f'outputs=[{idx_str}]')
  if setitem_info is not None:
    parts.append(f'key=[{setitem_info.key_label}]')
    if setitem_info.val_static_label:
      parts.append(f'value={setitem_info.val_static_label}')
  if node.is_primitive('when') and (sel_lbl := _when_selector_label(node)):
    parts.append(f'match={sel_lbl}')
  if (n_val := _counted_delay(node)) is not None:
    parts.append(f'n={n_val}')
  if node.is_primitive('shift'):
    parts.append(f"stages={node.kwargs.get('stages', 1)}")
  if buf_plan is not None:
    parts.append(buf_plan.format_detail())
  if node.is_static_stream():
    src = node.kwargs.get('source')
    if isinstance(src, stream_lib.Stream):
      parts.append(f'values={_format_static_stream(src)}')
  if node.resets:
    parts.append(f'resets={len(node.resets)}')
  if in_cycle:
    parts.append('CAUSALITY_CYCLE=true')
  return ' | '.join(parts)


def _is_selector_input_port(node: graph_lib.Node, port_idx: int) -> bool:
  return port_idx == 0 and node.is_primitive(
      *_SELECTOR_OPS, *_MUX_OPS, 'current', 'ifthenelse'
  )


def _format_fifo_label(
    disp_name: str, buf_plan: clock.BufferPlan | None
) -> str:
  """Formats the schematic label rendered above an `auto`/`buffer` FIFO glyph."""
  if buf_plan is None:
    return disp_name
  if buf_plan.kind == 'wire':
    return f'{disp_name} (wire)'
  if buf_plan.kind == 'shift':
    return f'{disp_name} (sr:{buf_plan.stages})'
  return f'{disp_name} ({buf_plan.size}, {buf_plan.ordering})'


def _make_op_node_attrs(
    node: graph_lib.Node,
    *,
    rankdir: RankDir,
    disp_name: str,
    full_name: str,
    clk_str: str,
    sig_str: str = '',
    stream_names: Mapping[int, str],
    in_cycle: bool,
    num_left_inputs: int,
    left_port_labels: tuple[str, ...] = (),
    proj_indices: tuple[int, ...] = (),
    setitem_info: _SetitemInfo | None = None,
    buf_plan: clock.BufferPlan | None = None,
) -> tuple[dict[str, Any], gui.NodeShapeSpec, str]:
  """Computes DOT attrs, `NodeShapeSpec`, and tooltip for a primitive Node."""
  dom_id = f'psyre_n_{node.id}'
  fill, border, text_color = _node_palette(node, in_cycle)
  tooltip = _node_tooltip(
      node,
      disp_name,
      full_name,
      clk_str,
      stream_names,
      in_cycle,
      sig_str=sig_str,
      proj_indices=proj_indices,
      setitem_info=setitem_info,
      buf_plan=buf_plan,
  )
  use_table_ports = (
      rankdir == 'LR'
      and num_left_inputs >= 2
      and not node.is_primitive('ifthenelse')
  )
  min_left_h = (
      (0.22 * (num_left_inputs - 1) + 0.26)
      if (rankdir == 'LR' and num_left_inputs >= 2)
      else 0.0
  )
  n_val = _counted_delay(node)
  attrs: dict[str, Any] = {
      'id': _quote_dot(dom_id),
      'shape': 'box',
      'fontname': _FONT,
      'fontsize': '11',
      'fontcolor': _quote_dot(text_color),
      'style': _quote_dot('filled'),
      'fillcolor': _quote_dot(fill),
      'color': _quote_dot(border),
      'penwidth': '1.6',
  }
  kind: gui.NodeKind = 'other'
  if node.is_primitive('shift'):
    display_label = f"{disp_name} ({node.kwargs.get('stages', 1)})"
  elif n_val is not None:
    display_label = f'{disp_name} (n={n_val})'
  else:
    display_label = disp_name
  left_col_pt = _left_port_col_pt(left_port_labels)
  has_pin_labels = left_col_pt > 0.0
  left_col_in = left_col_pt / 72.0
  min_w_in, min_h_in, pad_pt, left_pad_pt = (
      0.0,
      min_left_h,
      6,
      round(left_col_pt),
  )
  set_wh = False

  if node.is_primitive(*_FBY_LIKE_OPS, 'post', 'shift'):
    if node.op == 'post':
      kind = 'post'
    elif node.op == 'shift':
      kind = 'shift'
    else:
      kind = 'fby'
    n_lines, max_len = _label_line_metrics(display_label)
    text_w_in = 0.095 * max_len + (0.22 if has_pin_labels else 0.34)
    if kind == 'shift':
      # Reserve ~20% on the output side for the tapered clock-shift wing.
      body_w_in = (left_col_in + text_w_in) / 0.80
      cap_in = 2.05 if has_pin_labels else 1.75
    else:
      body_w_in = left_col_in + text_w_in
      cap_in = 1.75 if has_pin_labels else 1.45
    side_in = max(
        0.60,
        min_left_h,
        0.22 * n_lines + 0.30,
        min(cap_in, body_w_in),
    )
    attrs['fixedsize'] = 'true'
    min_w_in = min_h_in = side_in
    set_wh, pad_pt = True, 4
  elif node.is_primitive(*_SELECTOR_OPS, *_MUX_OPS, 'current'):
    if node.is_primitive(*_MUX_OPS, 'current'):
      kind = 'current' if node.is_primitive('current') else 'merge'
      tb_shape = 'invtrapezium'
      base_h = max(0.64, 0.26 * max(2, len(node.inputs) - 1))
    else:
      sel = node.kwargs.get('selector')
      is_neg = (
          isinstance(sel, common.WhenSelector)
          and sel.is_boolean
          and sel.negated
      )
      kind = 'whennot' if (node.op == 'whennot' or is_neg) else 'when'
      tb_shape, base_h = 'trapezium', 0.62
    if rankdir == 'TB':
      attrs['shape'] = tb_shape
      if kind == 'current':
        attrs['peripheries'] = '2'
      attrs['margin'] = _quote_dot('0.14,0.08')
    else:
      if has_pin_labels:
        _, max_len = _label_line_metrics(display_label)
        # Include the concentric inner-trapezoid left inset (~3.4 pt).
        inner_pad_pt = left_col_pt + 4.0
        min_w_in = max(0.68, inner_pad_pt / 72.0 + 0.10 * max_len + 0.28)
        left_pad_pt = round(inner_pad_pt)
        set_wh = True
      else:
        min_w_in = 0.68
      min_h_in = max(base_h, min_left_h)
      attrs['height'] = f'{min_h_in:.2f}'
      attrs['margin'] = _quote_dot('0.14,0.10')
      pad_pt = 8
  elif node.is_primitive('ifthenelse'):
    kind = 'ifthenelse'
    attrs['shape'] = 'diamond'
    attrs['margin'] = _quote_dot('0.09,0.05')
    if min_left_h > 0.0:
      attrs['height'] = f'{max(0.56, min_left_h):.2f}'
  elif node.is_primitive('prefix_sum'):
    kind, display_label = 'sigma', 'Σ'
    attrs['fontsize'] = '18'
    attrs['margin'] = _quote_dot('0.12,0.06')
    min_w_in = (left_col_in + 0.44) if has_pin_labels else 0.54
    min_h_in = max(0.48 if has_pin_labels else 0.42, min_left_h)
    set_wh = has_pin_labels
  elif node.is_primitive('buffer', 'auto'):
    kind, display_label = 'fifo', ''
    attrs['fixedsize'] = 'true'
    min_w_in, min_h_in = (
        (0.32, 0.68) if rankdir == 'TB' else (0.68, max(0.32, min_left_h))
    )
    set_wh = True
  elif node.is_primitive('counter'):
    kind = 'counter'
    attrs['fixedsize'] = 'true'
    n_lines, max_len = _label_line_metrics(display_label)
    if has_pin_labels:
      min_h_in = max(
          0.56, 0.24 * len(left_port_labels) + 0.08, 0.22 * n_lines + 0.22
      )
    else:
      min_h_in = max(0.44, 0.22 * n_lines + 0.22)
    min_w_in = left_col_in + max(0.54, 0.095 * max_len + 0.20)
    set_wh = True
  elif node.is_static_stream():
    kind = 'static_stream_node'
    n_lines, max_len = _label_line_metrics(display_label)
    min_w_in = left_col_in + max(1.04, 0.105 * max_len + 0.66)
    min_h_in = max(0.56, 0.24 * n_lines + 0.30, min_left_h)
    attrs['margin'] = _quote_dot('0.18,0.12')
    set_wh = True
  elif node.is_stateful:
    attrs['peripheries'] = '2'
    attrs['margin'] = _quote_dot('0.12,0.08')
    if has_pin_labels:
      n_lines, max_len = _label_line_metrics(display_label)
      min_w_in = left_col_in + max(0.56, 0.10 * max_len + 0.28)
      min_h_in = max(0.48, 0.22 * n_lines + 0.22, min_left_h)
      set_wh = True
    else:
      min_w_in, min_h_in = 0.62, max(0.42, min_left_h)
  elif (
      gate_kind := _LOGIC_GATE_OPS.get(node.op)
  ) is not None and common.is_step_of(
      stream_lib.Stream, node.op, node.step_func
  ):
    kind = gate_kind
    is_glyph = disp_name in _DUNDER_GLYPH_SET
    if is_glyph:
      attrs['fontsize'] = '13'
    attrs['margin'] = _quote_dot('0.10,0.06')
    if kind == 'not_gate':
      min_w_in, min_h_in, pad_pt = 0.56, max(0.38, min_left_h), 5
    else:
      min_w_in, min_h_in, pad_pt = 0.58, max(0.42, min_left_h), 6
    if not is_glyph:
      _, max_len = _label_line_metrics(display_label)
      min_w_in = max(min_w_in, 0.10 * max_len + 0.34)
    set_wh = True
  elif disp_name in _DUNDER_GLYPH_SET:
    attrs['style'] = _quote_dot('rounded,filled')
    attrs['fontsize'] = '13'
    attrs['margin'] = _quote_dot('0.08,0.05')
    min_w_in, min_h_in, set_wh, pad_pt = 0.42, max(0.36, min_left_h), True, 5
  else:
    attrs['style'] = _quote_dot('rounded,filled')
    attrs['margin'] = _quote_dot('0.12,0.08')
    min_w_in, min_h_in = 0.56, max(0.38, min_left_h)

  if use_table_ports:
    attrs.pop('fixedsize', None)
    attrs['width'] = attrs['height'] = '0'
    attrs['margin'] = _quote_dot('0,0')
    attrs['label'] = _format_dot_label(
        display_label,
        num_left_inputs,
        rankdir,
        min_width_in=min_w_in,
        min_height_in=min_h_in,
        pad_pt=pad_pt,
        left_pad_pt=left_pad_pt,
    )
  else:
    if set_wh:
      attrs['width'] = f'{min_w_in:.2f}'
      attrs['height'] = f'{min_h_in:.2f}'
    attrs['label'] = _quote_dot(display_label)
  if kind == 'fifo':
    spec_label = _format_fifo_label(disp_name, buf_plan)
  elif kind == 'counter':
    spec_label = disp_name
  else:
    spec_label = ''
  spec = gui.NodeShapeSpec(
      kind=kind,
      border_color=border,
      label=spec_label,
      text_color=(
          text_color if (kind in ('fifo', 'counter') or has_pin_labels) else ''
      ),
      port_labels=left_port_labels,
  )
  return attrs, spec, tooltip


def _terminal_node_attrs(
    dom_id: str,
    label: str,
    palette: tuple[str, str, str],
    *,
    compact: bool = False,
    peripheries: str = '',
    num_left_inputs: int = 0,
    rankdir: RankDir = 'TB',
) -> dict[str, Any]:
  """Returns DOT attributes for a styled input, ref, or output terminal."""
  fill, border, text_color = palette
  use_table = rankdir == 'LR' and num_left_inputs >= 2
  if use_table:
    dot_label = _format_dot_label(
        label,
        num_left_inputs,
        rankdir,
        min_height_in=max(0.36, 0.22 * (num_left_inputs - 1) + 0.26),
        pad_pt=7,
    )
  else:
    dot_label = _quote_dot(label)
  attrs: dict[str, Any] = {
      'id': _quote_dot(dom_id),
      'label': dot_label,
      'shape': 'box',
      'style': _quote_dot('rounded,filled'),
      'fillcolor': _quote_dot(fill),
      'color': _quote_dot(border),
      'fontcolor': _quote_dot(text_color),
      'fontname': _FONT,
      'fontsize': '9.5' if compact else '10.5',
      'penwidth': '1.5' if peripheries else '1.2',
      'height': '0' if use_table else ('0.28' if compact else '0.36'),
      'margin': _quote_dot(
          '0,0' if use_table else ('0.07,0.04' if compact else '0.10,0.06')
      ),
  }
  if use_table:
    attrs['width'] = '0'
  if peripheries:
    attrs['peripheries'] = peripheries
  return attrs


def _valid_expansion_states(
    fsm_prefixes: Sequence[str],
    *,
    include_expand_all: bool = True,
) -> list[frozenset[str]]:
  """Returns valid hierarchical sets of expanded automaton/node prefixes."""
  clean_prefixes = [pfx for pfx in fsm_prefixes if pfx]
  if not clean_prefixes:
    return [frozenset()]
  if not include_expand_all:
    kept_set = frozenset(clean_prefixes)
    chains = [
        kept_set.intersection(_ancestor_prefixes(pfx))
        for pfx in clean_prefixes
    ]
    return list(dict.fromkeys([frozenset(), *chains]))
  children: dict[str, list[str]] = {'': []}
  for pfx in clean_prefixes:
    children.setdefault(pfx, [])
    children.setdefault(_parent_prefix(pfx), []).append(pfx)

  def subtree_states(root: str) -> list[frozenset[str]]:
    direct = children.get(root, ())
    leaves = [c for c in direct if not children.get(c)]
    branches = [c for c in direct if children.get(c)]
    if len(leaves) > 4:
      child_lists = [subtree_states(c) for c in branches]
      leaf_opts = [frozenset(), frozenset(leaves)]
      if len(leaves) <= _MAX_SINGLETON_LEAVES:
        leaf_opts[1:1] = (frozenset({c}) for c in leaves)
      child_lists.append(leaf_opts)
    else:
      child_lists = [subtree_states(c) for c in direct]
    if math.prod(max(1, len(opts)) for opts in child_lists) <= 8:
      combos = [
          frozenset(itertools.chain.from_iterable(parts))
          for parts in itertools.product(*child_lists)
      ]
    else:
      combos = list(
          dict.fromkeys(
              itertools.chain(
                  (frozenset(),),
                  itertools.chain.from_iterable(child_lists),
                  (frozenset(direct),),
              )
          )
      )
    if not root:
      return combos
    return [frozenset(), *(frozenset({root}) | c for c in combos)]

  states = subtree_states('')
  full = frozenset(clean_prefixes)
  if full not in states:
    states.append(full)
  return states


@dataclasses.dataclass(frozen=True)
class _LayoutOptions:
  rankdir: RankDir = 'LR'
  splines: SplineMode = 'spline'
  show_constants: bool = True
  group_by_activity: bool = True
  show_reset_edges: bool = True
  collapse_automata: bool = False
  expanded_automata: Iterable[str] | None = None
  drilldown_labels: Mapping[str, tuple[str, str]] = dataclasses.field(
      default_factory=dict
  )


def _net_ref_label(
    stream: stream_lib.Stream,
    prod: graph_lib.Node | None,
    stream_names: Mapping[int, str],
    disp_names: Mapping[int, str],
    collapsed_disp: str | None = None,
    *,
    short: bool = False,
    proj_idx: int | None = None,
    static_seq_disp_nids: frozenset[int] = frozenset(),
) -> tuple[str, int | None]:
  """Formats a schematic net-reference badge label and static-seq offset."""
  explicit = stream_names.get(stream.id, '')
  if prod is not None:
    is_static_seq = False
    if explicit:
      base = explicit
    elif proj_idx is not None:
      base = f'{disp_names[prod.id]}[{proj_idx}]'
      is_static_seq = prod.id in static_seq_disp_nids
    else:
      base = disp_names[prod.id]
      is_static_seq = prod.id in static_seq_disp_nids
    if short:
      tail = base if is_static_seq else base.rsplit('/', 1)[-1]
      return f'↪ {tail}', (2 if is_static_seq else None)
    if collapsed_disp:
      pfx = f'↪ {collapsed_disp}.'
      tail = (
          base if is_static_seq else base.removeprefix(f'{collapsed_disp}/')
      )
      return (
          f'{pfx}{tail}',
          (_static_seq_prefix_offset(pfx) if is_static_seq else None),
      )
    return f'↪ {base}#{prod.id}', (2 if is_static_seq else None)
  if not explicit and _has_static_seq_exp(stream):
    return f'↪ {_format_static_stream(stream)}', 2
  fallback = _format_static_stream(stream) if stream.static else ''
  return f'↪ {explicit or fallback or f"S_{stream.id}"}', None


@dataclasses.dataclass(frozen=True)
class _InputEdgeInfo:
  prod: graph_lib.Node | None
  is_inline_src: bool
  is_delayed: bool
  prod_collapsed_pfx: str | None
  prod_box_dot: str | None
  prod_key: str | None
  on_cycle: bool
  same_cluster: bool
  is_fby_immediate: bool
  use_net_ref: bool


class _GraphVizContext:
  """Precomputed graph-wide analysis & lazy caches shared across all views."""

  def __init__(self, target_graph: graph_lib.Graph) -> None:
    target_graph.require_finalized()
    self.graph = target_graph
    self.domain = target_graph.domain
    self.clocks = clock.check_clocks(target_graph)
    raw_nodes = target_graph.nodes
    proj_map = _collapse_tuple_projections(target_graph, self.clocks)
    cycle = analysis.find_instantaneous_cycle(target_graph, clocks=self.clocks)
    self.cycle_ids: set[int] = set()
    self.cycle_edges: set[tuple[int, int]] = set()
    if cycle is not None:
      dedup_cycle: list[int] = []
      for n in cycle:
        nid = proj_map[n.id][0].id if n.id in proj_map else n.id
        if not dedup_cycle or dedup_cycle[-1] != nid:
          dedup_cycle.append(nid)
      if len(dedup_cycle) > 1 and dedup_cycle[0] == dedup_cycle[-1]:
        dedup_cycle.pop()
      self.cycle_ids = set(dedup_cycle)
      for idx, src_id in enumerate(dedup_cycle):
        self.cycle_edges.add(
            (src_id, dedup_cycle[(idx + 1) % len(dedup_cycle)])
        )
    (
        self.setitem_info_by_nid,
        self.mutable_containers,
        self.collapsed_writes_by_sid,
    ) = _analyze_setitem_nodes(target_graph, self.clocks, self.cycle_ids)
    excluded_ids: set[int] = set(proj_map)
    for ws in self.collapsed_writes_by_sid.values():
      excluded_ids.update(w.id for w in ws)
    self.nodes = (
        tuple(n for n in raw_nodes if n.id not in excluded_ids)
        if excluded_ids
        else raw_nodes
    )
    self.producer_by_sid: dict[int, graph_lib.Node] = {
        n.output.id: n for n in self.nodes
    }
    self.stream_by_sid: dict[int, stream_lib.Stream] = {
        s.id: s for s in target_graph.streams
    }
    self.stream_proj_index: dict[int, int] = {}
    proj_outputs_by_pid: dict[int, list[stream_lib.Stream]] = {}
    proj_indices_by_pid: dict[int, list[int]] = {}
    for g in raw_nodes:
      if (entry := proj_map.get(g.id)) is not None:
        prod, proj_idx = entry
        self.producer_by_sid[g.output.id] = prod
        self.stream_proj_index[g.output.id] = proj_idx
        proj_outputs_by_pid.setdefault(prod.id, []).append(g.output)
        proj_indices_by_pid.setdefault(prod.id, []).append(proj_idx)
    self.proj_indices_by_pid: dict[int, tuple[int, ...]] = {
        pid: tuple(sorted(set(indices)))
        for pid, indices in proj_indices_by_pid.items()
    }
    self.stream_names = _explicit_stream_names(
        target_graph, self.producer_by_sid
    )
    self.consumers_by_sid: dict[int, tuple[graph_lib.Node, ...]] = {}
    for n in self.nodes:
      if (proj_outs := proj_outputs_by_pid.get(n.id)) is not None:
        seen_cids: set[int] = set()
        merged: list[graph_lib.Node] = []
        for p_out in proj_outs:
          for cons in target_graph.consumers(p_out):
            if cons.id not in excluded_ids and cons.id not in seen_cids:
              seen_cids.add(cons.id)
              merged.append(cons)
        self.consumers_by_sid[n.output.id] = tuple(merged)
      else:
        cons = target_graph.consumers(n.output)
        if excluded_ids:
          cons = tuple(c for c in cons if c.id not in excluded_ids)
        self.consumers_by_sid[n.output.id] = cons

    self.stream_fanout: dict[int, int] = {}
    self.descendant_nodes: dict[str, list[graph_lib.Node]] = {}
    self.encoded_pfx_by_nid: dict[int, str] = {}
    self.ancestors_by_pfx: dict[str, tuple[str, ...]] = {'': ()}
    self.decoded_pfx_by_pfx: dict[str, str] = {'': ''}
    self.local_name_by_nid: dict[int, str] = {}
    self.disp_name_by_nid: dict[int, str] = {}
    self.full_name_by_nid: dict[int, str] = {}
    self.act_by_nid: dict[int, _ActKey] = {}
    self.nid_to_bit: dict[int, int] = {}
    unnamed_consts: set[int] = set()
    static_seq_disp_nids: set[int] = set()

    def record_const(s: stream_lib.Stream) -> None:
      if (
          s.id not in self.producer_by_sid
          and s.id not in self.mutable_containers
          and s.is_one_periodic
          and s.id not in self.stream_names
      ):
        unnamed_consts.add(s.id)

    for bit_idx, node in enumerate(self.nodes):
      self.nid_to_bit[node.id] = 1 << bit_idx
      pfx = _node_automaton_prefix(node)
      self.encoded_pfx_by_nid[node.id] = pfx
      if pfx not in self.ancestors_by_pfx:
        self.ancestors_by_pfx[pfx] = _ancestor_prefixes(pfx)
        self.decoded_pfx_by_pfx[pfx] = _decode_prefix_label(pfx)
      ancs = self.ancestors_by_pfx[pfx]
      dec_pfx = self.decoded_pfx_by_pfx[pfx]
      local = _node_local_name(node, dec_pfx)
      disp = _node_display_name(
          node, local, setitem_info=self.setitem_info_by_nid.get(node.id)
      )
      self.local_name_by_nid[node.id] = local
      self.disp_name_by_nid[node.id] = disp
      if _node_displays_static_seq(node, local):
        static_seq_disp_nids.add(node.id)
      self.full_name_by_nid[node.id] = f'{dec_pfx}/{disp}' if dec_pfx else disp
      self.act_by_nid[node.id] = _act_key_for_clock(
          self.clocks.node_clock(node)
      )
      for port_idx, s in enumerate(node.inputs):
        if not _is_counter_elided_none(
            node, port_idx, s, self.producer_by_sid, self.stream_names
        ):
          self.stream_fanout[s.id] = self.stream_fanout.get(s.id, 0) + 1
        record_const(s)
      for r in node.resets:
        record_const(r)
      for depth, anc in enumerate(ancs, 1):
        if anc not in self.decoded_pfx_by_pfx:
          self.decoded_pfx_by_pfx[anc] = _decode_prefix_label(anc)
        if anc not in self.ancestors_by_pfx:
          self.ancestors_by_pfx[anc] = ancs[:depth]
        self.descendant_nodes.setdefault(anc, []).append(node)
    for writes in self.collapsed_writes_by_sid.values():
      for w in writes:
        if (val_s := self.setitem_info_by_nid[w.id].val_stream) is not None:
          self.stream_fanout[val_s.id] = self.stream_fanout.get(val_s.id, 0) + 1
          record_const(val_s)
    for out_s in graph_lib.iter_output_leaves(target_graph.output):
      self.stream_fanout[out_s.id] = self.stream_fanout.get(out_s.id, 0) + 1
      record_const(out_s)

    self.unnamed_const_sids = frozenset(unnamed_consts)
    self.static_seq_disp_nids = frozenset(static_seq_disp_nids)
    self.fsm_prefixes = list(self.descendant_nodes)
    self.fsm_prefix_index = {pfx: i for i, pfx in enumerate(self.fsm_prefixes)}
    self.descendant_node_ids = {
        pfx: frozenset(n.id for n in members)
        for pfx, members in self.descendant_nodes.items()
    }
    self.base_act: dict[str, _ActKey] = {}
    for pfx, members in self.descendant_nodes.items():
      clocked = [n for n in members if n.inputs or n.resets] or members
      self.base_act[pfx] = _lcp_act_keys(
          [self.act_by_nid[m.id] for m in clocked]
      )
    self.scope_grid_parent_act, self.grid_parent_containers = (
        _compute_scope_grid_containers(self.fsm_prefixes, self.base_act)
    )

    sigs_by_pfx: dict[str, list[clock.NodeSignature]] = {}
    for sig in self.clocks.node_signatures():
      if s_pfx := _encode_scope_prefix(sig.scope.prefixes):
        sigs_by_pfx.setdefault(s_pfx, []).append(sig)
    self.scope_sig_by_pfx: dict[str, str] = {
        s_pfx: ' ; '.join(s.format_compact(include_header=True) for s in sigs)
        for s_pfx, sigs in sigs_by_pfx.items()
    }
    self.scope_sig_body_by_pfx: dict[str, str] = {
        s_pfx: ' ; '.join(_format_scope_sig_tooltip(s) for s in sigs)
        for s_pfx, sigs in sigs_by_pfx.items()
    }

    self._lock = threading.Lock()
    self._clock_str_by_sid: dict[int, str] = {}
    self._node_clk_str_by_nid: dict[int, str] = {}
    self._node_sig_by_nid: dict[int, tuple[str, str]] = {}
    self._downstream_bits: dict[int, int] = {}
    self._box_reach_bits: dict[str, int] = {}
    self._box_node_bits: dict[str, int] = {}
    self._box_ports_cache: dict[
        tuple[str, bool],
        list[tuple[bool, stream_lib.Stream, tuple[graph_lib.Node, ...]]],
    ] = {}
    self._box_back_cache: dict[tuple[str, int], bool] = {}

  def is_inline_static_source(
      self,
      stream: stream_lib.Stream,
      prod: graph_lib.Node | None = None,
  ) -> bool:
    """Returns True when `stream` renders as a duplicated inline constant."""
    return (
        prod is None
        and stream.static
        and stream.id not in self.mutable_containers
    )

  def stream_clock_str(self, stream: stream_lib.Stream) -> str:
    with self._lock:
      s_str = self._clock_str_by_sid.get(stream.id)
      if s_str is None:
        s_str = self.clocks.format_clock(self.clocks.stream_clock(stream))
        self._clock_str_by_sid[stream.id] = s_str
      return s_str

  def node_clock_str(self, node: graph_lib.Node) -> str:
    with self._lock:
      n_str = self._node_clk_str_by_nid.get(node.id)
      if n_str is None:
        n_str = self.clocks.format_clock(self.clocks.node_clock(node))
        self._node_clk_str_by_nid[node.id] = n_str
      return n_str

  def node_sig_strs(self, node: graph_lib.Node) -> tuple[str, str]:
    """Returns cached `(full_sig, body_sig)` extended clock signatures."""
    with self._lock:
      cached = self._node_sig_by_nid.get(node.id)
      if cached is None:
        body = self.clocks.format_node_op_signature(node, include_op=False)
        cached = (f'{node.op}{body}', body)
        self._node_sig_by_nid[node.id] = cached
      return cached

  def downstream_mask(self, seeds: Iterable[graph_lib.Node]) -> int:
    """Returns bitmask of node IDs reachable forward from `seeds`."""
    mask = 0
    with self._lock:
      for seed in seeds:
        cached = self._downstream_bits.get(seed.id)
        if cached is not None:
          mask |= cached
          continue
        # Lazy iterative Tarjan SCC propagation: visits each uncached reachable
        # node/edge once and assigns one shared reachability bitmask per SCC.
        next_idx = 0
        index_by_id: dict[int, int] = {}
        low_by_id: dict[int, int] = {}
        on_stack: set[int] = set()
        tarjan_stack: list[graph_lib.Node] = []
        call_stack: list[tuple[graph_lib.Node, int]] = [(seed, 0)]
        while call_stack:
          u, ci = call_stack[-1]
          u_id = u.id
          if ci == 0 and u_id not in index_by_id:
            index_by_id[u_id] = low_by_id[u_id] = next_idx
            next_idx += 1
            tarjan_stack.append(u)
            on_stack.add(u_id)
          cons_list = self.consumers_by_sid.get(u.output.id, ())
          if ci < len(cons_list):
            call_stack[-1] = (u, ci + 1)
            v = cons_list[ci]
            v_id = v.id
            if v_id in self._downstream_bits:
              continue
            if v_id not in index_by_id:
              call_stack.append((v, 0))
            elif v_id in on_stack and index_by_id[v_id] < low_by_id[u_id]:
              low_by_id[u_id] = index_by_id[v_id]
          else:
            call_stack.pop()
            if call_stack:
              p_id = call_stack[-1][0].id
              if low_by_id[u_id] < low_by_id[p_id]:
                low_by_id[p_id] = low_by_id[u_id]
            if low_by_id[u_id] == index_by_id[u_id]:
              comp: list[graph_lib.Node] = []
              while True:
                w = tarjan_stack.pop()
                on_stack.remove(w.id)
                comp.append(w)
                if w.id == u_id:
                  break
              scc_mask = 0
              for w in comp:
                scc_mask |= self.nid_to_bit[w.id]
              for w in comp:
                for cons in self.consumers_by_sid.get(w.output.id, ()):
                  if (c_mask := self._downstream_bits.get(cons.id)) is not None:
                    scc_mask |= c_mask
              for w in comp:
                self._downstream_bits[w.id] = scc_mask
        mask |= self._downstream_bits[seed.id]
    return mask

  def box_ports(
      self, pfx: str, show_reset_edges: bool
  ) -> list[tuple[bool, stream_lib.Stream, tuple[graph_lib.Node, ...]]]:
    """Returns cached deduplicated external ports for collapsed box `pfx`."""
    key = (pfx, show_reset_edges)
    with self._lock:
      cached = self._box_ports_cache.get(key)
      if cached is not None:
        return cached
    pfx_ids = self.descendant_node_ids[pfx]
    port_order: list[tuple[bool, stream_lib.Stream, tuple[Any, ...]]] = []
    members_by_key: dict[tuple[Any, ...], list[graph_lib.Node]] = {}
    for member in self.descendant_nodes[pfx]:
      groups: list[tuple[bool, Sequence[stream_lib.Stream]]] = [
          (False, member.inputs)
      ]
      if show_reset_edges and member.is_stateful:
        groups.append((True, member.resets))
      for is_reset, streams in groups:
        for stream in streams:
          if stream.id in self.unnamed_const_sids:
            continue
          prod = self.producer_by_sid.get(stream.id)
          if prod is not None and prod.id in pfx_ids:
            continue
          if (
              self.is_inline_static_source(stream, prod)
              and stream.id not in self.stream_names
          ):
            p_key: tuple[Any, ...] = (
                is_reset,
                'inline',
                _format_static_stream(stream),
            )
          else:
            p_key = (is_reset, stream.id)
          if p_key not in members_by_key:
            members_by_key[p_key] = [member]
            port_order.append((is_reset, stream, p_key))
          elif members_by_key[p_key][-1] is not member:
            members_by_key[p_key].append(member)
    result = [
        (is_r, s, tuple(members_by_key[p_key]))
        for is_r, s, p_key in port_order
    ]
    with self._lock:
      self._box_ports_cache[key] = result
    return result

  def is_box_back_edge(
      self,
      pfx: str,
      prod: graph_lib.Node | None,
      members: Sequence[graph_lib.Node],
      stream: stream_lib.Stream,
  ) -> bool:
    """Returns True when `prod -> members` feeds back into collapsed `pfx`."""
    if prod is None:
      return False
    cache_key = (pfx, stream.id)
    with self._lock:
      if (cached := self._box_back_cache.get(cache_key)) is not None:
        return cached
      box_reach = self._box_reach_bits.get(pfx)
    if box_reach is None:
      box_reach = self.downstream_mask(self.descendant_nodes[pfx])
      with self._lock:
        self._box_reach_bits[pfx] = box_reach
    prod_bit = self.nid_to_bit[prod.id]
    if not (box_reach & prod_bit):
      res = False
    else:
      pfx_ids = self.descendant_node_ids[pfx]
      inst_seeds: list[graph_lib.Node] = []
      for member in members:
        inst_ports = (
            ()
            if self.is_cycle_breaking_buf(member)
            else member.instantaneous_data_inputs(self.domain)
        )
        if any(inp is stream for inp in inst_ports):
          inst_seeds.append(member)
      if not inst_seeds:
        res = True
      else:
        inst_seen = {m.id for m in inst_seeds}
        stack = list(inst_seeds)
        exits: list[graph_lib.Node] = []
        while stack:
          curr = stack.pop()
          for cons in self.consumers_by_sid.get(curr.output.id, ()):
            if cons.id not in pfx_ids:
              exits.append(cons)
            elif cons.id not in inst_seen:
              cons_inst = (
                  cons.resets
                  if self.is_cycle_breaking_buf(cons)
                  else cons.instantaneous_input_streams(self.domain)
              )
              if any(
                  self.producer_by_sid.get(inp.id) is curr
                  for inp in cons_inst
              ):
                inst_seen.add(cons.id)
                stack.append(cons)
        res = not exits or not (self.downstream_mask(exits) & prod_bit)
    with self._lock:
      self._box_back_cache[cache_key] = res
    return res

  def is_cycle_breaking_buf(self, node: graph_lib.Node) -> bool:
    """Returns True when `node` is an `auto` adapter breaking cycles."""
    plan = self.clocks.buffer_plan(node)
    return plan is not None and plan.is_cycle_breaking

  def boxes_mutually_reachable(self, src_pfx: str, dst_pfx: str) -> bool:
    """Returns True when collapsed boxes `src_pfx` and `dst_pfx` reach each other."""
    if src_pfx == dst_pfx:
      return False

    def _box_bits(pfx: str) -> tuple[int, int]:
      with self._lock:
        reach = self._box_reach_bits.get(pfx)
        nodes = self._box_node_bits.get(pfx)
      if reach is None:
        reach = self.downstream_mask(self.descendant_nodes[pfx])
        with self._lock:
          self._box_reach_bits[pfx] = reach
      if nodes is None:
        nodes = 0
        for member in self.descendant_nodes[pfx]:
          nodes |= self.nid_to_bit[member.id]
        with self._lock:
          self._box_node_bits[pfx] = nodes
      return reach, nodes

    src_reach, src_nodes = _box_bits(src_pfx)
    dst_reach, dst_nodes = _box_bits(dst_pfx)
    return bool((src_reach & dst_nodes) and (dst_reach & src_nodes))


def _validate_expanded_automata(
    expanded: Iterable[str], available: Iterable[str]
) -> set[str]:
  req = set(expanded)
  avail_set = set(available)
  if unknown := sorted(req - avail_set):
    raise ValueError(
        f'Unknown expanded_automata prefix(es): {unknown!r}. '
        f'Available: {sorted(avail_set)!r}.'
    )
  return req


class _DotBuilder:
  """Constructs a DOT schematic (`pydot.Dot` or `_FastGraph`) and metadata."""

  def __init__(
      self,
      target_graph: graph_lib.Graph,
      ctx: _GraphVizContext,
      opts: _LayoutOptions,
      *,
      use_pydot: bool = False,
  ) -> None:
    if opts.rankdir not in ('LR', 'TB'):
      raise ValueError(
          f"rankdir must be 'LR' or 'TB', got {opts.rankdir!r}."
      )
    if opts.splines not in _DOT_SPLINE_MODES:
      raise ValueError(
          f'splines must be one of {tuple(_DOT_SPLINE_MODES)!r}, '
          f'got {opts.splines!r}.'
      )
    self.graph = target_graph
    self.ctx = ctx
    self.opts = opts
    self.use_pydot = use_pydot
    self.in_port = 'w' if opts.rankdir == 'LR' else 'n'
    self.out_port = 'e' if opts.rankdir == 'LR' else 's'
    self.sel_port = 'n' if opts.rankdir == 'LR' else 'w'

    if opts.expanded_automata is not None:
      self.expanded_set = _validate_expanded_automata(
          opts.expanded_automata, ctx.fsm_prefix_index
      )
    elif opts.collapse_automata:
      self.expanded_set = set()
    else:
      self.expanded_set = set(ctx.fsm_prefixes)

    self.collapsed_owner: dict[int, str | None] = {
        n.id: next(
            (
                anc
                for anc in ctx.ancestors_by_pfx[ctx.encoded_pfx_by_nid[n.id]]
                if anc not in self.expanded_set
            ),
            None,
        )
        for n in ctx.nodes
    }
    owned = set(self.collapsed_owner.values())
    self.active_collapsed = [p for p in ctx.fsm_prefixes if p in owned]
    self.visible_nodes = [
        n for n in ctx.nodes if self.collapsed_owner[n.id] is None
    ]
    self.large_graph = (
        len(self.visible_nodes) + len(self.active_collapsed)
    ) > _NET_REF_THRESHOLD

    graph_attrs = {
        'rankdir': opts.rankdir,
        'newrank': 'true',
        'splines': _DOT_SPLINE_MODES[opts.splines],
        'outputorder': 'edgesfirst',
        'nodesep': '0.38',
        'ranksep': '0.58',
        'pad': '0.24',
        'bgcolor': _quote_dot('#FFFFFF'),
        'fontname': _FONT,
    }
    self.dot: Any = (
        pydot.Dot('psyre_graph', graph_type='digraph', **graph_attrs)
        if use_pydot
        else _FastGraph('digraph psyre_graph', **graph_attrs)
    )
    self.shape_specs: dict[str, gui.NodeShapeSpec] = {}
    self.info_by_dom_id: dict[str, str] = {}
    self.signature_by_dom_id: dict[str, str] = {}
    self.net_by_dom_id: dict[str, str] = {}
    self.fsm_box_by_dom_id: dict[str, str] = {}
    self.fsm_cluster_by_dom_id: dict[str, str] = {}
    self.static_edge_to_node: dict[str, str] = {}
    self.static_seq_start_by_dom_id: dict[str, int] = {}
    self.reversed_edge_ids: set[str] = set()
    self.containers: dict[tuple[str, _ActKey], Any] = {}
    self._next_act_idx = 0
    self.box_dot_by_prefix: dict[str, str] = {}
    self.box_container_by_prefix: dict[str, Any] = {}
    self.box_ports_by_prefix: dict[
        str, list[tuple[bool, stream_lib.Stream, tuple[graph_lib.Node, ...]]]
    ] = {}
    self.box_port_groups: dict[
        str, list[tuple[bool, bool, list[stream_lib.Stream]]]
    ] = {}
    self.box_left_inputs: dict[str, int] = {}
    self.node_containers: dict[int, Any] = {}
    self.visible_inputs_by_id: dict[
        int, list[tuple[int, stream_lib.Stream]]
    ] = {}
    self.visible_resets_by_id: dict[
        int, list[tuple[int, stream_lib.Stream]]
    ] = {}
    self.left_inputs_by_id: dict[int, int] = {}
    self.same_name_groups: dict[
        tuple[int, str], list[tuple[graph_lib.Node, Any]]
    ] = {}
    self.grid_candidates: dict[
        tuple[int, bool, str], list[tuple[int, int, str]]
    ] = {}
    self.scope_grid_candidates: dict[
        tuple[int, str], list[tuple[int, int, str]]
    ] = {}
    self.grid_containers: dict[int, Any] = {}
    self.valid_grids: list[
        tuple[int, dict[tuple[int, int], str], list[int], list[int]]
    ] = []
    self.grid_coords: dict[str, tuple[int, bool, str, int, int]] = {}
    self.grid_scope_coords: dict[str, tuple[int, str, int, int]] = {}
    self.fby_primary_consumer: dict[int, int] = {}
    self.ext_sources: set[int] = set()
    self.direct_out_producers: set[str] = set()
    self.net_ref_by_source: dict[str, dict[int, int]] = {}
    self.reach = _ReachDAG()
    self._edge_infos: dict[tuple[int, int], _InputEdgeInfo] = {}
    self.box_stream_fanout: dict[int, int] = {}
    self.visible_stream_fanout: dict[int, int] = {}
    self.visible_reset_fanout: dict[int, int] = {}
    self._max_grid_stub_chars = 0
    self.reset_edge_ids: set[str] = set()
    self._pending_reset_edges: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

  def _node(self, name: str, **attrs: Any) -> Any:
    cls = pydot.Node if self.use_pydot else _FastNode
    return cls(name, **attrs)

  def _edge(self, src: str, dst: str, **attrs: Any) -> Any:
    if self.use_pydot:
      return pydot.Edge(src, dst, **attrs)
    return f'{src} -> {dst}{_fmt_dot_attrs(attrs)};'

  def _cluster(self, name: str, **attrs: Any) -> Any:
    if self.use_pydot:
      return pydot.Cluster(name, **attrs)
    return _FastGraph(f'subgraph cluster_{name}', **attrs)

  def _subgraph(self, name: str, **attrs: Any) -> Any:
    if self.use_pydot:
      return pydot.Subgraph(name, **attrs)
    return _FastGraph(f'subgraph {name}', **attrs)

  def _add_invis_edge(
      self,
      container: Any,
      src: str,
      dst: str,
      *,
      weight: str = '',
      count: int = 1,
  ) -> None:
    """Appends `count` constrained invisible layout edges to `container`."""
    attrs: dict[str, Any] = {'style': '"invis"', 'constraint': 'true'}
    if weight:
      attrs['weight'] = weight
    if not self.use_pydot:
      edge_str = f'{src} -> {dst}{_fmt_dot_attrs(attrs)};'
      if count == 1:
        container.items.append(edge_str)
      else:
        container.items.extend([edge_str] * count)
      return
    for _ in range(count):
      container.add_edge(pydot.Edge(src, dst, **attrs))

  def _add_terminal(
      self,
      container: Any,
      dot_name: str,
      label: str,
      palette: tuple[str, str, str],
      info: str,
      *,
      compact: bool = False,
      net_key: str | None = None,
      fsm_pfx: str | None = None,
      peripheries: str = '',
      num_left_inputs: int = 0,
      static_exp_start: int | None = None,
  ) -> str:
    """Adds a styled terminal/badge node and records its DOM metadata."""
    dom_id = f'psyre_{dot_name}'
    attrs = _terminal_node_attrs(
        dom_id,
        label,
        palette,
        compact=compact,
        peripheries=peripheries,
        num_left_inputs=num_left_inputs,
        rankdir=self.opts.rankdir,
    )
    container.add_node(self._node(dot_name, **attrs))
    self.info_by_dom_id[dom_id] = info
    if net_key is not None:
      self.net_by_dom_id[dom_id] = net_key
    if fsm_pfx is not None:
      self.fsm_box_by_dom_id[dom_id] = fsm_pfx
    if static_exp_start is not None:
      self.static_seq_start_by_dom_id[dom_id] = static_exp_start
    return dot_name

  def _add_reset_edge(
      self,
      parent: Any,
      src_ep: str,
      dst_ep: str,
      e_dom: str,
      info: str,
      *,
      is_inline: bool,
      constraint: str,
      on_cycle: bool = False,
      label: str = 'rst',
      penwidth: str = '',
      stub_node: str = '',
  ) -> None:
    """Queues a dotted reset edge so all reset wires emit after data edges."""
    self.reset_edge_ids.add(e_dom)
    self._pending_reset_edges.append((
        (parent, src_ep, dst_ep, e_dom, info),
        {
            'color': '#DC2626' if on_cycle else '#E11D48',
            'style': 'dotted',
            'penwidth': penwidth or ('2.0' if on_cycle else '1.2'),
            'arrowsize': '0.6',
            'is_inline': is_inline,
            'constraint': constraint,
            'label': label,
            'fontsize': '8.5',
            'fontcolor': '#DC2626' if on_cycle else '#BE123C',
            'stub_node': stub_node,
        },
    ))

  def _adjust_grid_stub_ranksep(self) -> None:
    """Widens LR `ranksep` when virtual 2D-grid stubs need extra clearance."""
    if self.opts.rankdir != 'LR' or not self._max_grid_stub_chars:
      return
    needed_in = (30.0 + 5.6 * self._max_grid_stub_chars) / 72.0
    if needed_in > 0.58:
      self.dot.set('ranksep', f'{needed_in:.2f}')

  def _flush_pending_reset_edges(self) -> None:
    """Emits deferred reset edges after all primary data and badge edges."""
    for args, kwargs in self._pending_reset_edges:
      self._add_edge(*args, **kwargs)
    self._pending_reset_edges.clear()

  def build(self) -> Any:
    """Populates and returns the schematic DOT graph."""
    self._init_clusters()
    self._add_visible_nodes()
    self._prepare_collapsed_boxes()
    self._identify_2d_grids()
    if not self.valid_grids:
      vis_count = len(self.visible_nodes) + len(self.active_collapsed)
      if vis_count > 200:
        self.dot.set('mclimit', '0.25')
      if vis_count > 400:
        self.dot.set('nslimit', '2')
    self._add_collapsed_boxes()
    self._compute_fby_primary_consumers()
    self._prepopulate_constrained_adj()
    self._add_same_name_chains()
    self._emit_2d_grid_constraints()
    self._add_mutable_containers_and_writes()
    for node in self.visible_nodes:
      self._add_edges_for_node(node)
    self._add_collapsed_box_edges()
    self._add_output_terminals()
    self._add_net_out_badges()
    self._adjust_grid_stub_ranksep()
    self._flush_pending_reset_edges()
    return self.dot

  def to_schematic_view(self, raw_svg: str, dot_src: str) -> gui.SchematicView:
    """Packages rendered SVG and collected DOM metadata into `SchematicView`."""
    return gui.SchematicView(
        raw_svg=raw_svg,
        dot_src=dot_src,
        rankdir=self.opts.rankdir,
        shape_specs=self.shape_specs,
        info_by_dom_id=self.info_by_dom_id,
        signature_by_dom_id=self.signature_by_dom_id,
        net_by_dom_id=self.net_by_dom_id,
        fsm_box_by_dom_id=self.fsm_box_by_dom_id,
        fsm_cluster_by_dom_id=self.fsm_cluster_by_dom_id,
        static_edge_to_node=self.static_edge_to_node,
        static_seq_start_by_dom_id=self.static_seq_start_by_dom_id,
        reversed_edge_ids=frozenset(self.reversed_edge_ids),
        reset_edge_ids=frozenset(self.reset_edge_ids),
        round_edge_corners=self.opts.splines == 'rounded',
    )

  def _get_container(self, fsm_pfx: str, act_key: _ActKey) -> Any:
    """Returns or creates the nested DOT cluster for `(fsm_pfx, act_key)`."""
    ctx = self.ctx
    group_act = self.opts.group_by_activity
    b_act = ctx.base_act.get(fsm_pfx, ()) if (fsm_pfx and group_act) else ()
    eff_act = act_key if group_act else ()
    if eff_act[: len(b_act)] != b_act:
      eff_act = b_act
    if not fsm_pfx and not eff_act:
      return self.dot
    key = (fsm_pfx, eff_act)
    if (existing := self.containers.get(key)) is not None:
      return existing
    disp_pfx = ctx.decoded_pfx_by_pfx.get(fsm_pfx, '')
    if len(eff_act) > len(b_act):
      parent = self._get_container(fsm_pfx, eff_act[:-1])
      scope_clk = _format_act_clock(eff_act, graph=ctx.graph)
      act_idx = self._next_act_idx
      self._next_act_idx += 1
      dom_id = f'psyre_act_cluster_{act_idx}'
      act_slug = _slug('_'.join(str(step) for step in eff_act))
      cluster = self._cluster(
          f'act_{act_idx}_{_slug(fsm_pfx) if fsm_pfx else "root"}_{act_slug}',
          id=_quote_dot(dom_id),
          label=_quote_dot(f'clock: {scope_clk}'),
          style=_quote_dot('rounded,dashed,filled'),
          color=_quote_dot('#CBD5E1'),
          fillcolor=_quote_dot('#F8FAFC'),
          fontname=_FONT,
          fontsize='9.5',
          fontcolor=_quote_dot('#475569'),
          margin='10',
      )
      if fsm_pfx:
        self.fsm_cluster_by_dom_id[dom_id] = fsm_pfx
        self.info_by_dom_id[dom_id] = (
            f'scope={disp_pfx} | clock={scope_clk} | Click to collapse'
        )
    else:
      parent_act = (
          ctx.scope_grid_parent_act.get(fsm_pfx, b_act) if group_act else ()
      )
      parent = self._get_container(_parent_prefix(fsm_pfx), parent_act)
      fsm_idx = ctx.fsm_prefix_index[fsm_pfx]
      dom_id = f'psyre_fsm_cluster_{fsm_idx}'
      members = ctx.descendant_nodes[fsm_pfx]
      cluster = self._cluster(
          f'fsm_{fsm_idx}_{_slug(fsm_pfx)}',
          id=_quote_dot(dom_id),
          label=_quote_dot(f'⊟ {disp_pfx} ({len(members)} nodes)'),
          style=_quote_dot('rounded,filled'),
          color=_quote_dot(gui.STYLE_AGGREGATE_CLUSTER[1]),
          fillcolor=_quote_dot(gui.STYLE_AGGREGATE_CLUSTER[0]),
          penwidth='1.8',
          fontname=_quote_dot('Helvetica-Bold'),
          fontsize='10.5',
          fontcolor=_quote_dot(gui.STYLE_AGGREGATE_CLUSTER[2]),
          margin='12',
      )
      self.fsm_cluster_by_dom_id[dom_id] = fsm_pfx
      sig_part = ''
      if (scope_sig := ctx.scope_sig_by_pfx.get(fsm_pfx)) is not None:
        self.signature_by_dom_id[dom_id] = scope_sig
        sig_part = f' | sig={ctx.scope_sig_body_by_pfx[fsm_pfx]}'
      self.info_by_dom_id[dom_id] = (
          f'scope={disp_pfx} | nodes={len(members)} | '
          f'clock={_format_act_clock(b_act, graph=ctx.graph)}{sig_part} | '
          'Click header or box to collapse'
      )
    parent.add_subgraph(cluster)
    self.containers[key] = cluster
    return cluster

  def _collapsed_box_for_prod(
      self, prod: graph_lib.Node | None
  ) -> tuple[str | None, str | None]:
    if prod is None:
      return None, None
    if (pfx := self.collapsed_owner.get(prod.id)) is None:
      return None, None
    return pfx, self.box_dot_by_prefix.get(pfx)

  def _register_virtual_stub(
      self,
      dot_name: str,
      label: str,
      text_color: str,
      info: str,
      *,
      net_key: str,
      fsm_pfx: str | None = None,
      static_exp_start: int | None = None,
  ) -> str:
    """Records metadata for a port self-loop stub materialized in SVG."""
    dom_id = f'psyre_{dot_name}'
    self.shape_specs[dom_id] = gui.NodeShapeSpec(
        kind='static_stream', border_color=text_color, label=label
    )
    self.info_by_dom_id[dom_id] = info
    self.net_by_dom_id[dom_id] = net_key
    if fsm_pfx is not None:
      self.fsm_box_by_dom_id[dom_id] = fsm_pfx
    if static_exp_start is not None:
      self.static_seq_start_by_dom_id[dom_id] = static_exp_start
    self._max_grid_stub_chars = max(self._max_grid_stub_chars, len(label))
    return dot_name

  def _emit_net_ref_endpoint(
      self,
      container: Any,
      *,
      ref_dot: str,
      stream: stream_lib.Stream,
      prod: graph_lib.Node | None,
      palette: tuple[str, str, str],
      collapsed_pfx: str | None = None,
      collapsed_box_dot: str | None = None,
      register_fsm_box: bool = True,
      virtual: bool = False,
  ) -> str:
    """Emits a compact net-reference badge (or virtual SVG stub) for a port."""
    ctx = self.ctx
    dec_pfx = ctx.decoded_pfx_by_pfx[collapsed_pfx] if collapsed_pfx else None
    proj_idx = ctx.stream_proj_index.get(stream.id)
    ref_label, static_exp_start = _net_ref_label(
        stream,
        prod,
        ctx.stream_names,
        ctx.disp_name_by_nid,
        dec_pfx,
        short=virtual,
        proj_idx=proj_idx,
        static_seq_disp_nids=ctx.static_seq_disp_nids,
    )
    if prod is not None:
      src_key = collapsed_box_dot or f'n_{prod.id}'
      counts = self.net_ref_by_source.setdefault(src_key, {})
      counts[stream.id] = counts.get(stream.id, 0) + 1
    fsm_pfx = None
    if collapsed_pfx and collapsed_box_dot:
      net_key, src_desc = collapsed_box_dot, dec_pfx
      fsm_pfx = collapsed_pfx if register_fsm_box else None
    elif prod is not None:
      net_key = f'n_{prod.id}'
      proj_tag = f'[{proj_idx}]' if proj_idx is not None else ''
      src_desc = f'{ctx.full_name_by_nid[prod.id]}{proj_tag}#{prod.id}'
    else:
      net_key = f'in_{stream.id}'
      src_desc = ctx.stream_names.get(stream.id) or f'S_{stream.id}'
    info = (
        f'net_ref={src_desc} | stream=S_{stream.id} | '
        f'clock={ctx.stream_clock_str(stream)}'
    )
    if virtual:
      return self._register_virtual_stub(
          ref_dot,
          ref_label,
          palette[2],
          info,
          net_key=net_key,
          fsm_pfx=fsm_pfx,
          static_exp_start=static_exp_start,
      )
    return self._add_terminal(
        container,
        ref_dot,
        ref_label,
        palette,
        info,
        compact=True,
        net_key=net_key,
        fsm_pfx=fsm_pfx,
        static_exp_start=static_exp_start,
    )

  def _add_inline_static_node(
      self,
      container: Any,
      c_dot: str,
      label: str,
      text_color: str,
      tip: str,
      net_key: str,
      *,
      static_exp_start: int | None = None,
  ) -> str:
    """Emits a boxless inline static-stream/constant node and its metadata."""
    c_dom = f'psyre_{c_dot}'
    container.add_node(
        self._node(
            c_dot,
            id=_quote_dot(c_dom),
            label=_quote_dot(label),
            shape='plaintext',
            fontcolor=_quote_dot(text_color),
            fontname=_FONT,
            fontsize='9.5',
            width='0.36',
            height='0.26',
            margin=_quote_dot('0.08,0.04'),
        )
    )
    self.shape_specs[c_dom] = gui.NodeShapeSpec(
        kind='static_stream', border_color=text_color
    )
    self.info_by_dom_id[c_dom] = tip
    self.net_by_dom_id[c_dom] = net_key
    if static_exp_start is not None:
      self.static_seq_start_by_dom_id[c_dom] = static_exp_start
    return c_dot

  def _resolve_source(
      self,
      local_container: Any,
      stream: stream_lib.Stream,
      tag_suffix: str,
      *,
      virtual: bool = False,
  ) -> str:
    """Returns the DOT source ID, creating inline/external nodes as needed."""
    ctx = self.ctx
    prod = ctx.producer_by_sid.get(stream.id)
    if prod is not None:
      _, prod_box_dot = self._collapsed_box_for_prod(prod)
      return prod_box_dot or f'n_{prod.id}'
    s_clk = ctx.stream_clock_str(stream)
    if ctx.is_inline_static_source(stream, prod):
      c_dot = f'c_{tag_suffix}'
      s_name = ctx.stream_names.get(stream.id, '')
      seq_str = _format_static_stream(stream)
      c_label = s_name or seq_str
      static_exp_start = (
          0 if (not s_name and _has_static_seq_exp(stream)) else None
      )
      if stream.id in ctx.unnamed_const_sids:
        c_tip = f'constant={c_label} | stream=S_{stream.id} | clock={s_clk}'
        text_color = gui.STYLE_CONST[2]
      else:
        c_tip = (
            f'static_stream={c_label} | stream=S_{stream.id} | clock={s_clk}'
        )
        if s_name:
          c_tip = f'{c_tip} | values={seq_str}'
        text_color = gui.STYLE_INPUT[2]
      if virtual:
        return self._register_virtual_stub(
            c_dot,
            c_label,
            text_color,
            c_tip,
            net_key=f'in_{stream.id}',
            static_exp_start=static_exp_start,
        )
      return self._add_inline_static_node(
          local_container,
          c_dot,
          c_label,
          text_color,
          c_tip,
          f'in_{stream.id}',
          static_exp_start=static_exp_start,
      )
    src_dot = f'in_{stream.id}'
    if stream.id not in self.ext_sources:
      self.ext_sources.add(stream.id)
      in_lbl = ctx.stream_names.get(stream.id) or f'in_{stream.id}'
      info = f'input={in_lbl} | stream=S_{stream.id} | clock={s_clk}'
      self._add_terminal(
          self.dot, src_dot, in_lbl, gui.STYLE_INPUT, info, net_key=src_dot
      )
    return src_dot

  def _add_edge(
      self,
      parent: Any,
      src_ep: str,
      dst_ep: str,
      e_dom: str,
      info_text: str,
      *,
      color: str,
      style: str = '',
      penwidth: str = '1.3',
      arrowsize: str = '0.7',
      is_inline: bool = False,
      constraint: str = '',
      label: str = '',
      fontsize: str = '9',
      fontcolor: str = '',
      weight: str = '',
      reverse_in_dot: bool = False,
      stub_node: str = '',
  ) -> None:
    """Adds a styled DOT edge and registers its DOM metadata."""
    self.info_by_dom_id[e_dom] = info_text
    if stub_node:
      self.static_edge_to_node[e_dom] = f'psyre_{stub_node}'
      src_ep, constraint = dst_ep, 'false'
    else:
      base_src = src_ep.split(':', 1)[0]
      src_spec = self.shape_specs.get(f'psyre_{base_src}')
      if src_spec is not None and (
          src_spec.kind in _LOGIC_GATE_KINDS
          or (
              self.opts.rankdir == 'LR'
              and ':' not in src_ep
              and src_spec.kind in ('merge', 'current', 'shift')
          )
      ):
        src_ep = f'{base_src}:{self.out_port}'
      elif (
          not is_inline
          and ':' not in src_ep
          and (reverse_in_dot or style == 'dashed')
      ):
        # Anchor back-edge sources on the output side (`:e` in LR, `:s` in TB)
        # so dashed feedback wires leave nodes/boxes like ordinary edges.
        src_ep = f'{base_src}:{self.out_port}'
      if is_inline:
        self.static_edge_to_node[e_dom] = f'psyre_{src_ep}'
    attrs: dict[str, Any] = {
        'id': _quote_dot(e_dom),
        'color': _quote_dot(color),
        'penwidth': penwidth,
        'arrowsize': arrowsize,
    }
    if style:
      attrs['style'] = _quote_dot(style)
    if constraint:
      attrs['constraint'] = constraint
    if label:
      # Use `xlabel` on unconstrained non-stub edges so Graphviz does not
      # insert virtual label nodes into `ns.c:init_rank`.
      if constraint == 'false' and not stub_node:
        label_key, label_val = 'xlabel', label
      else:
        label_key, label_val = 'label', f' {label} '
      attrs.update({
          label_key: _quote_dot(label_val),
          'fontname': _FONT,
          'fontsize': fontsize,
          'fontcolor': _quote_dot(fontcolor or color),
      })
    if weight:
      attrs['weight'] = weight
    if reverse_in_dot:
      attrs['dir'] = _quote_dot('back')
      self.reversed_edge_ids.add(e_dom)
      parent.add_edge(self._edge(dst_ep, src_ep, **attrs))
    else:
      parent.add_edge(self._edge(src_ep, dst_ep, **attrs))

  def _classify_input_edge(
      self, node: graph_lib.Node, port_idx: int, stream: stream_lib.Stream
  ) -> _InputEdgeInfo:
    """Classifies delay, cycle, cluster locality, and net-ref routing."""
    ctx = self.ctx
    is_delayed = (
        (node.is_primitive('fby') and port_idx >= 1)
        or node.is_primitive('pre')
        or (
            node.is_primitive('post')
            and self.graph.domain is common.Domain.SCOTT
        )
        or node.is_positive_shift()
        or (node.is_concrete_moore_buffer() and port_idx == 0)
        or (port_idx == 0 and ctx.is_cycle_breaking_buf(node))
    )
    prod = ctx.producer_by_sid.get(stream.id)
    is_inline_src = ctx.is_inline_static_source(stream, prod)
    prod_pfx, prod_box_dot = self._collapsed_box_for_prod(prod)
    on_cycle = (
        not is_delayed
        and prod is not None
        and prod_pfx is None
        and (prod.id, node.id) in ctx.cycle_edges
    )
    node_cont = self.node_containers[node.id]
    same_cluster = False
    if prod is not None:
      src_cont = (
          self.box_container_by_prefix[prod_pfx]
          if prod_pfx is not None
          else self.node_containers.get(prod.id, self.dot)
      )
      same_cluster = src_cont is node_cont
    is_fby_prod = (
        prod is not None
        and prod.is_primitive(*_FBY_LIKE_OPS)
        and prod_pfx is None
    )
    is_fby_imm = (
        is_fby_prod
        and same_cluster
        and prod is not None
        and self.fby_primary_consumer.get(prod.id) == node.id
    )
    if is_fby_imm or on_cycle or is_inline_src:
      use_net_ref = False
    elif not self.large_graph:
      use_net_ref = (
          self.visible_stream_fanout.get(stream.id, 0)
          > _NODE_BROADCAST_FANOUT_THRESHOLD
      )
    elif is_fby_prod or (node.is_primitive('fby') and port_idx == 0):
      use_net_ref = True
    elif prod is None:
      use_net_ref = (
          is_delayed
          or (node_cont is not self.dot)
          or ctx.stream_fanout.get(stream.id, 0) > 6
      )
    else:
      use_net_ref = (
          (not same_cluster)
          or prod.id >= node.id
          or (node.id - prod.id) > 16
          or ctx.stream_fanout.get(stream.id, 0) > _BROADCAST_FANOUT_THRESHOLD
      )
    return _InputEdgeInfo(
        prod=prod,
        is_inline_src=is_inline_src,
        is_delayed=is_delayed,
        prod_collapsed_pfx=prod_pfx,
        prod_box_dot=prod_box_dot,
        prod_key=(prod_box_dot or f'n_{prod.id}') if prod is not None else None,
        on_cycle=on_cycle,
        same_cluster=same_cluster,
        is_fby_immediate=is_fby_imm,
        use_net_ref=use_net_ref,
    )

  def _node_container_act(self, node: graph_lib.Node) -> _ActKey:
    """Returns the activity key used to place `node` in a DOT cluster."""
    ctx = self.ctx
    pfx = ctx.encoded_pfx_by_nid[node.id]
    act_key = ctx.act_by_nid[node.id]
    if not self.opts.group_by_activity or not ctx.grid_parent_containers:
      return act_key
    b_act = ctx.base_act.get(pfx, ()) if pfx else ()
    eff_act = act_key if act_key[: len(b_act)] == b_act else b_act
    for k in range(len(b_act), len(eff_act) + 1):
      if (pfx, eff_act[:k]) in ctx.grid_parent_containers:
        return eff_act[:k]
    return eff_act

  def _init_clusters(self) -> None:
    ctx = self.ctx
    for pfx in ctx.fsm_prefixes:
      if all(anc in self.expanded_set for anc in ctx.ancestors_by_pfx[pfx]):
        self._get_container(pfx, ctx.base_act[pfx])
    for node in sorted(
        self.visible_nodes,
        key=lambda n: (len(n.prefixes), len(ctx.act_by_nid[n.id])),
    ):
      self._get_container(
          ctx.encoded_pfx_by_nid[node.id], self._node_container_act(node)
      )

  def _record_grid_candidate(
      self, container: Any, is_box: bool, local_name: str, dot_key: str
  ) -> None:
    if (m := _GRID_NAME_RE.fullmatch(local_name)) is None:
      return
    cont_id = id(container)
    self.grid_containers[cont_id] = container
    self.grid_candidates.setdefault(
        (cont_id, is_box, m.group('stem')), []
    ).append((int(m.group('row')), int(m.group('col')), dot_key))

  def _record_scope_grid_candidate(
      self, container: Any, local_name: str, pfx: str
  ) -> None:
    if (m := _GRID_NAME_RE.fullmatch(local_name)) is None:
      return
    self.scope_grid_candidates.setdefault(
        (id(container), m.group('stem')), []
    ).append((int(m.group('row')), int(m.group('col')), pfx))

  def _grid_scope_edge_relation(
      self, src_pfx: str, dst_pfx: str
  ) -> tuple[bool, bool | None, bool] | None:
    """Returns `(same_rank, override_is_back, touches_expanded)` across cells.

    Applies when `src_pfx` and `dst_pfx` belong to distinct cells of the same
    2D scope grid (whether each cell is currently collapsed or expanded),
    selecting the innermost shared grid when 2D grids are nested. Returns
    `None` when the edge does not cross distinct cells of one grid.

    Args:
      src_pfx: Encoded scope prefix of the edge source.
      dst_pfx: Encoded scope prefix of the edge destination.
    """
    if not self.grid_scope_coords or src_pfx == dst_pfx:
      return None
    dst_by_grid: dict[tuple[int, str], tuple[str, int, int]] = {}
    for cand in reversed(self.ctx.ancestors_by_pfx.get(dst_pfx, ())):
      if (coords := self.grid_scope_coords.get(cand)) is not None:
        cont_id, stem, row, col = coords
        dst_by_grid[(cont_id, stem)] = (cand, row, col)
    if not dst_by_grid:
      return None
    match = None
    for cand in reversed(self.ctx.ancestors_by_pfx.get(src_pfx, ())):
      if (coords := self.grid_scope_coords.get(cand)) is None:
        continue
      cont_id, stem, src_r, src_c = coords
      if (dst_hit := dst_by_grid.get((cont_id, stem))) is None:
        continue
      dst_cell, dst_r, dst_c = dst_hit
      if cand == dst_cell:
        return None
      match = (cand, src_r, src_c, dst_cell, dst_r, dst_c)
      break
    if match is None:
      return None
    src_cell, src_r, src_c, dst_cell, dst_r, dst_c = match
    touches_expanded = (
        src_cell in self.expanded_set or dst_cell in self.expanded_set
    )
    is_lr = self.opts.rankdir == 'LR'
    src_rank, dst_rank = (src_c, dst_c) if is_lr else (src_r, dst_r)
    src_lane, dst_lane = (src_r, dst_r) if is_lr else (src_c, dst_c)
    mutual = self.ctx.boxes_mutually_reachable(src_cell, dst_cell)
    if src_rank == dst_rank:
      return (True, (src_lane > dst_lane) if mutual else None, touches_expanded)
    if mutual:
      return (False, src_rank > dst_rank, touches_expanded)
    return (False, None, touches_expanded)

  def _is_box_port_back(
      self,
      pfx: str,
      prod: graph_lib.Node | None,
      members: Sequence[graph_lib.Node],
      stream: stream_lib.Stream,
  ) -> bool:
    """Classifies whether `prod -> pfx` is a feedback edge for box layout."""
    ctx = self.ctx
    if prod is None:
      return False
    default = ctx.is_box_back_edge(pfx, prod, members, stream)
    rel = self._grid_scope_edge_relation(ctx.encoded_pfx_by_nid[prod.id], pfx)
    if rel is not None and rel[1] is not None:
      return rel[1]
    return default

  def _group_box_ports(
      self, pfx: str
  ) -> list[tuple[bool, bool, list[stream_lib.Stream]]]:
    """Bundles parallel direct streams sharing `(src_key, is_reset, is_back)`."""
    ctx = self.ctx
    groups: list[tuple[bool, bool, list[stream_lib.Stream]]] = []
    bundle_idx: dict[tuple[str, bool, bool], int] = {}
    for is_reset, stream, members in self.box_ports_by_prefix[pfx]:
      prod = ctx.producer_by_sid.get(stream.id)
      is_inline = ctx.is_inline_static_source(stream, prod)
      use_ref = self._use_box_net_ref(pfx, stream, prod)
      is_back = (not is_reset) and self._is_box_port_back(
          pfx, prod, members, stream
      )
      if is_inline or use_ref or prod is None:
        groups.append((is_reset, is_back, [stream]))
        continue
      _, prod_box_dot = self._collapsed_box_for_prod(prod)
      key = (prod_box_dot or f'n_{prod.id}', is_reset, is_back)
      if (idx := bundle_idx.get(key)) is not None:
        groups[idx][2].append(stream)
      else:
        bundle_idx[key] = len(groups)
        groups.append((is_reset, is_back, [stream]))
    return groups

  def _prepare_collapsed_boxes(self) -> None:
    """Indexes collapsed boxes, ports, fanout, and 2D-grid candidates."""
    ctx = self.ctx
    box_fanout: dict[int, int] = {}
    for pfx in self.active_collapsed:
      box_dot = f'fsm_box_{ctx.fsm_prefix_index[pfx]}'
      box_container = self._get_container(
          _parent_prefix(pfx),
          ctx.scope_grid_parent_act.get(pfx, ctx.base_act[pfx]),
      )
      self.box_dot_by_prefix[pfx] = box_dot
      self.box_container_by_prefix[pfx] = box_container
      local_label = _decode_prefix_label(pfx.rsplit('/', 1)[-1])
      self._record_grid_candidate(box_container, True, local_label, box_dot)
      self._record_scope_grid_candidate(box_container, local_label, pfx)
      ports = ctx.box_ports(pfx, self.opts.show_reset_edges)
      self.box_ports_by_prefix[pfx] = ports
      for _, stream, _ in ports:
        box_fanout[stream.id] = box_fanout.get(stream.id, 0) + 1
    for pfx in ctx.fsm_prefixes:
      if pfx in self.expanded_set and all(
          anc in self.expanded_set for anc in ctx.ancestors_by_pfx[pfx]
      ):
        parent_cont = self._get_container(
            _parent_prefix(pfx),
            ctx.scope_grid_parent_act.get(pfx, ctx.base_act[pfx]),
        )
        local_label = _decode_prefix_label(pfx.rsplit('/', 1)[-1])
        self._record_scope_grid_candidate(parent_cont, local_label, pfx)
    self.box_stream_fanout = box_fanout

  def _box_group_uses_left_port(
      self, pfx: str, is_reset: bool, is_back: bool, stream: stream_lib.Stream
  ) -> bool:
    """Returns True when a collapsed-box port group binds to a `:in<k>:w` row."""
    ctx = self.ctx
    prod = ctx.producer_by_sid.get(stream.id)
    is_inline = ctx.is_inline_static_source(stream, prod)
    use_ref = self._use_box_net_ref(pfx, stream, prod)
    if is_inline or use_ref:
      return True
    if is_reset or is_back:
      return False
    if prod is not None:
      _, prod_box_dot = self._collapsed_box_for_prod(prod)
      src_key = prod_box_dot or f'n_{prod.id}'
      if (
          self._same_rank_grid_endpoints(src_key, self.box_dot_by_prefix[pfx])
          is not None
      ):
        return False
    return True

  def _add_collapsed_boxes(self) -> None:
    """Emits aggregate double-bordered box nodes for collapsed scopes."""
    ctx = self.ctx
    rankdir = self.opts.rankdir
    for pfx in self.active_collapsed:
      box_dot = self.box_dot_by_prefix[pfx]
      box_dom = f'psyre_{box_dot}'
      members = ctx.descendant_nodes[pfx]
      b_act = ctx.base_act[pfx]
      box_container = self.box_container_by_prefix[pfx]
      groups = self._group_box_ports(pfx)
      self.box_port_groups[pfx] = groups
      box_left_in = sum(
          1
          for is_reset, is_back, streams in groups
          if self._box_group_uses_left_port(pfx, is_reset, is_back, streams[0])
      )
      self.box_left_inputs[pfx] = box_left_in
      use_box_table = rankdir == 'LR' and box_left_in >= 2
      dec_pfx = ctx.decoded_pfx_by_pfx[pfx]
      drill_info = self.opts.drilldown_labels.get(pfx)
      if drill_info is not None:
        target_id, tpl_label = drill_info
        local_pfx = _decode_prefix_label(pfx.rsplit('/', 1)[-1])
        box_label = f'↗ {local_pfx}\n({tpl_label})'
      else:
        target_id = ''
        box_label = f'⊞ {dec_pfx}\n({len(members)} nodes)'
      box_node = self._node(
          box_dot,
          id=_quote_dot(box_dom),
          label=_format_dot_label(
              box_label,
              box_left_in,
              rankdir,
              min_width_in=1.10,
              min_height_in=max(0.52, 0.22 * (box_left_in - 1) + 0.28),
              pad_pt=10,
          ),
          shape='box',
          peripheries='2',
          style=_quote_dot('rounded,filled'),
          fillcolor=_quote_dot(gui.STYLE_AGGREGATE[0]),
          color=_quote_dot(gui.STYLE_AGGREGATE[1]),
          fontcolor=_quote_dot(gui.STYLE_AGGREGATE[2]),
          fontname=_quote_dot('Helvetica-Bold'),
          fontsize='11',
          penwidth='1.8',
          width='0' if use_box_table else '1.10',
          height='0' if use_box_table else '0.52',
          margin=_quote_dot('0,0' if use_box_table else '0.16,0.10'),
      )
      box_container.add_node(box_node)
      self.fsm_box_by_dom_id[box_dom] = pfx
      self.net_by_dom_id[box_dom] = box_dot
      sig_part = ''
      if (scope_sig := ctx.scope_sig_by_pfx.get(pfx)) is not None:
        self.signature_by_dom_id[box_dom] = scope_sig
        sig_part = f' | sig={ctx.scope_sig_body_by_pfx[pfx]}'
      clk_desc = _format_act_clock(b_act, graph=ctx.graph)
      if drill_info is not None:
        self.info_by_dom_id[box_dom] = (
            f'scope={dec_pfx} | template={target_id} | '
            f'clock={clk_desc}{sig_part} | Click to open {target_id}'
        )
      else:
        self.info_by_dom_id[box_dom] = (
            f'scope={dec_pfx} | nodes={len(members)} | '
            f'clock={clk_desc}{sig_part} | Click to expand'
        )

  def _add_visible_nodes(self) -> None:
    """Emits DOT nodes and port specs for all uncollapsed nodes."""
    ctx = self.ctx
    show_c = self.opts.show_constants
    show_r = self.opts.show_reset_edges
    is_lr = self.opts.rankdir == 'LR'
    for node in self.visible_nodes:
      is_counter = node.is_primitive('counter')
      vis_in: list[tuple[int, stream_lib.Stream]] = []
      for port_idx, s in enumerate(node.inputs):
        if (
            is_counter
            and port_idx == 2
            and _is_counter_elided_none(
                node, port_idx, s, ctx.producer_by_sid, ctx.stream_names
            )
        ):
          continue
        if not show_c and s.id in ctx.unnamed_const_sids:
          continue
        vis_in.append((port_idx, s))
      vis_rst: list[tuple[int, stream_lib.Stream]] = []
      if show_r and node.is_stateful:
        vis_rst = [
            (idx, r)
            for idx, r in enumerate(node.resets)
            if show_c or r.id not in ctx.unnamed_const_sids
        ]
      self.visible_inputs_by_id[node.id] = vis_in
      self.visible_resets_by_id[node.id] = vis_rst
      for _, s in vis_in:
        if not ctx.is_inline_static_source(s, ctx.producer_by_sid.get(s.id)):
          self.visible_stream_fanout[s.id] = (
              self.visible_stream_fanout.get(s.id, 0) + 1
          )
      for _, r in vis_rst:
        if not ctx.is_inline_static_source(r, ctx.producer_by_sid.get(r.id)):
          self.visible_reset_fanout[r.id] = (
              self.visible_reset_fanout.get(r.id, 0) + 1
          )
      non_sel = [
          p_idx
          for p_idx, _ in vis_in
          if not _is_selector_input_port(node, p_idx)
      ]
      num_left_in = len(non_sel) + len(vis_rst)
      self.left_inputs_by_id[node.id] = num_left_in
      setitem_info = ctx.setitem_info_by_nid.get(node.id)
      port_labels: tuple[str, ...] = ()
      if is_lr:
        if is_counter:
          port_labels = tuple(
              [_COUNTER_PORT_LABELS.get(p, f'in{p}') for p in non_sel]
              + ['rst'] * len(vis_rst)
          )
        elif setitem_info is not None and num_left_in >= 2:
          port_labels = tuple(
              [_setitem_port_label(setitem_info, p) for p in non_sel]
              + ['rst'] * len(vis_rst)
          )
        elif (
            node.is_stateful
            and not node.is_primitive('buffer', 'auto')
            and vis_rst
        ):
          port_labels = tuple([''] * len(non_sel) + ['rst'] * len(vis_rst))
      full_sig, body_sig = ctx.node_sig_strs(node)
      buf_plan = ctx.clocks.buffer_plan(node)
      node_attrs, spec, tooltip = _make_op_node_attrs(
          node,
          rankdir=self.opts.rankdir,
          disp_name=ctx.disp_name_by_nid[node.id],
          full_name=ctx.full_name_by_nid[node.id],
          clk_str=ctx.node_clock_str(node),
          sig_str=body_sig,
          stream_names=ctx.stream_names,
          in_cycle=node.id in ctx.cycle_ids,
          num_left_inputs=num_left_in,
          left_port_labels=port_labels,
          proj_indices=ctx.proj_indices_by_pid.get(node.id, ()),
          setitem_info=setitem_info,
          buf_plan=buf_plan,
      )
      p_node = self._node(f'n_{node.id}', **node_attrs)
      dom_id = f'psyre_n_{node.id}'
      self.shape_specs[dom_id] = spec
      if node.id in ctx.static_seq_disp_nids:
        self.static_seq_start_by_dom_id[dom_id] = 0
      self.info_by_dom_id[dom_id] = tooltip
      self.signature_by_dom_id[dom_id] = full_sig
      self.net_by_dom_id[dom_id] = f'n_{node.id}'
      container = self._get_container(
          ctx.encoded_pfx_by_nid[node.id], self._node_container_act(node)
      )
      self.node_containers[node.id] = container
      local_name = ctx.local_name_by_nid[node.id]
      if _is_custom_local_name(local_name, node.op):
        self.same_name_groups.setdefault((id(container), node.name), []).append(
            (node, p_node)
        )
        self._record_grid_candidate(
            container, False, local_name, f'n_{node.id}'
        )
      container.add_node(p_node)

  def _add_same_name_chains(self) -> None:
    """Aligns causally ordered same-named stages within each cluster."""
    for (cont_id, same_name), group in self.same_name_groups.items():
      if len(group) < 2:
        continue
      keys = [f'n_{u.id}' for u, _ in group]
      key_to_idx = {k: idx for idx, k in enumerate(keys)}
      direct_group_bits = 0
      bit_to_group_idx: dict[int, int] = {}
      delayed_pred_bits = 0
      delayed_targets_by_bit: dict[int, list[int]] = {}
      delayed_targets_by_idx: dict[int, list[int]] = {}

      for idx, (u, _) in enumerate(group):
        if (bit := self.reach.bit_of(keys[idx])) != 0:
          direct_group_bits |= bit
          bit_to_group_idx[bit] = idx
        for port_idx, _ in self.visible_inputs_by_id[u.id]:
          info = self._edge_infos[(u.id, port_idx)]
          if (
              info.is_delayed
              and not info.is_fby_immediate
              and not info.use_net_ref
              and not info.on_cycle
              and info.prod_key is not None
              and info.prod_key != keys[idx]
          ):
            if (p_bit := self.reach.bit_of(info.prod_key)) != 0:
              delayed_pred_bits |= p_bit
              delayed_targets_by_bit.setdefault(p_bit, []).append(idx)
            elif (p_idx := key_to_idx.get(info.prod_key)) is not None:
              delayed_targets_by_idx.setdefault(p_idx, []).append(idx)

      if (
          not direct_group_bits
          and not delayed_pred_bits
          and not delayed_targets_by_idx
      ):
        continue

      succs: list[list[int]] = [[] for _ in group]
      succ_sets: list[set[int]] = [set() for _ in group]
      has_pred = [False] * len(group)
      for idx, k_u in enumerate(keys):
        u_bit = self.reach.bit_of(k_u)
        r_mask = self.reach.reach_mask(k_u)
        cands: set[int] = set()
        rem = r_mask & direct_group_bits & ~u_bit
        while rem:
          lsb = rem & -rem
          rem ^= lsb
          cands.add(bit_to_group_idx[lsb])
        rem_d = (r_mask | u_bit) & delayed_pred_bits
        while rem_d:
          lsb = rem_d & -rem_d
          rem_d ^= lsb
          for target_idx in delayed_targets_by_bit[lsb]:
            if target_idx != idx:
              cands.add(target_idx)
        for target_idx in delayed_targets_by_idx.get(idx, ()):
          if target_idx != idx:
            cands.add(target_idx)
        if not cands:
          continue
        for target_idx in sorted(cands):
          if not self.reach.can_reach(keys[target_idx], k_u):
            succs[idx].append(target_idx)
            succ_sets[idx].add(target_idx)
            has_pred[target_idx] = True

      used = [False] * len(group)
      chains: list[list[int]] = []
      starts = [i for i in range(len(group)) if not has_pred[i] and succs[i]]
      starts.extend(i for i in range(len(group)) if has_pred[i] and succs[i])
      for start in starts:
        if used[start]:
          continue
        chain = [start]
        used[start] = True
        curr = start
        while True:
          unused_succs = [
              t
              for t in succs[curr]
              if not used[t] and not self.reach.can_reach(keys[t], keys[curr])
          ]
          if not unused_succs:
            break
          active_others = [o for o in unused_succs if succ_sets[o]]
          nxt = next(
              (
                  t
                  for t in unused_succs
                  if not any(
                      t != o and t in succ_sets[o] for o in active_others
                  )
              ),
              unused_succs[0],
          )
          used[nxt] = True
          chain.append(nxt)
          curr = nxt
        if len(chain) >= 2:
          chains.append(chain)

      if not chains:
        continue
      container = self.node_containers[group[0][0].id]
      for chain_idx, chain in enumerate(chains):
        suffix = f'_{chain_idx}' if len(chains) > 1 else ''
        group_attr = _quote_dot(f'same_name_{cont_id}_{same_name}{suffix}')
        for idx in chain:
          group[idx][1].set('group', group_attr)
        for prev_i, curr_i in zip(chain, chain[1:]):
          prev_k, curr_k = keys[prev_i], keys[curr_i]
          if not self.reach.can_reach(curr_k, prev_k):
            self.reach.add_edge(prev_k, curr_k)
            self._add_invis_edge(container, prev_k, curr_k, weight='20')

  def _identify_2d_grids(self) -> None:
    """Validates `<stem>_<row>_<col>` groups and populates `grid_coords`."""
    is_lr = self.opts.rankdir == 'LR'
    for (cont_id, is_box, stem), entries in self.grid_candidates.items():
      cells: dict[tuple[int, int], str] = {}
      has_dup = False
      for row, col, dot_key in entries:
        lr_key = (row, col) if is_lr else (col, row)
        if lr_key in cells:
          has_dup = True
          break
        cells[lr_key] = dot_key
      lanes = sorted({k[0] for k in cells})
      ranks = sorted({k[1] for k in cells})
      if has_dup or len(lanes) < 2 or len(ranks) < 2:
        continue
      for (l_k, r_k), dot_key in cells.items():
        row, col = (l_k, r_k) if is_lr else (r_k, l_k)
        self.grid_coords[dot_key] = (cont_id, is_box, stem, row, col)
      self.valid_grids.append((cont_id, cells, lanes, ranks))
    for (cont_id, stem), entries in self.scope_grid_candidates.items():
      sc_cells: dict[tuple[int, int], str] = {}
      has_dup = False
      for row, col, pfx in entries:
        if (row, col) in sc_cells:
          has_dup = True
          break
        sc_cells[(row, col)] = pfx
      rows = {k[0] for k in sc_cells}
      cols = {k[1] for k in sc_cells}
      if has_dup or len(rows) < 2 or len(cols) < 2:
        continue
      for (row, col), pfx in sc_cells.items():
        self.grid_scope_coords[pfx] = (cont_id, stem, row, col)

  def _emit_2d_grid_constraints(self) -> None:
    """Emits `rank=same`, ordered table anchors, and collinear lane chains."""
    # Invisible HTML `<TABLE>` anchors give Graphviz strictly monotonic port
    # coordinates in both `LR` (top-to-bottom rows) and `TB` (left-to-right
    # columns), both inside clusters and at root level. A second `rank=same`
    # tier of invisible point proxies (`h{l}` / `t{l}`) sits between each
    # `<TABLE>` anchor and the grid boundary so `mincross`'s `medianvalue()`
    # pass sees distinct strictly ordered neighbor indices per lane (rather than
    # one shared table node), sorting lanes globally across interleaved glue
    # nodes (`when`, `shift`) that would otherwise trap adjacent-only
    # `transpose_step()` swaps. Avoid setting `group` on lanes: `dot` gives
    # same-group edges `ED_xpenalty = CL_CROSS (1000)`, locking sweeps into
    # scrambled initial BFS permutations. Tapering parallel lane-edge counts
    # strictly downward from head to tail breaks interior-column ties cleanly.
    is_lr = self.opts.rankdir == 'LR'
    for grid_idx, (cont_id, cells, lanes, ranks) in enumerate(self.valid_grids):
      n_steps = max(1, len(ranks) - 1)
      step_gap = 4
      min_step_copies = 8
      first_step_copies = min(20, min_step_copies + step_gap * (n_steps - 1))
      anchor_copies = first_step_copies + 6
      table_copies = anchor_copies + step_gap
      container = self.grid_containers[cont_id]
      head_dot, tail_dot = f'grid_{grid_idx}_head', f'grid_{grid_idx}_tail'
      if is_lr:
        tbl_body = ''.join(
            f'<TR><TD PORT="p{i}" WIDTH="1" HEIGHT="2"></TD></TR>'
            for i in range(len(lanes))
        )
      else:
        tbl_body = (
            '<TR>'
            + ''.join(
                f'<TD PORT="p{i}" WIDTH="2" HEIGHT="1"></TD>'
                for i in range(len(lanes))
            )
            + '</TR>'
        )
      tbl_label = (
          '<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0">'
          + tbl_body
          + '</TABLE>>'
      )
      for anc_dot in (head_dot, tail_dot):
        container.add_node(
            self._node(
                anc_dot,
                shape='plaintext',
                style=_quote_dot('invis'),
                width='0',
                height='0',
                margin='0',
                label=tbl_label,
            )
        )
      head_proxies: list[str] = []
      tail_proxies: list[str] = []
      for l_idx, l_key in enumerate(lanes):
        lane = [cells[(l_key, r_k)] for r_k in ranks if (l_key, r_k) in cells]
        if not lane:
          continue
        head_p = f'grid_{grid_idx}_h{l_idx}'
        tail_p = f'grid_{grid_idx}_t{l_idx}'
        head_proxies.append(head_p)
        tail_proxies.append(tail_p)
        for proxy_dot in (head_p, tail_p):
          container.add_node(
              self._node(
                  proxy_dot,
                  shape='point',
                  style=_quote_dot('invis'),
                  width='0',
                  height='0',
                  margin='0',
              )
          )
        self._add_invis_edge(
            container, f'{head_dot}:p{l_idx}', head_p, count=table_copies
        )
        self._add_invis_edge(
            container, head_p, lane[0], count=anchor_copies
        )
        self._add_invis_edge(
            container, lane[-1], tail_p, count=anchor_copies
        )
        self._add_invis_edge(
            container, tail_p, f'{tail_dot}:p{l_idx}', count=table_copies
        )
        for step_idx, (prev_k, curr_k) in enumerate(zip(lane, lane[1:])):
          if not self.reach.can_reach(curr_k, prev_k):
            self.reach.add_edge(prev_k, curr_k)
            step_copies = max(
                min_step_copies, first_step_copies - step_gap * step_idx
            )
            self._add_invis_edge(
                container, prev_k, curr_k, weight='50', count=step_copies
            )
      for sg_name, members in (
          (f'grid_{grid_idx}_h_rank', head_proxies),
          (f'grid_{grid_idx}_t_rank', tail_proxies),
      ):
        if len(members) >= 2:
          proxy_sg = self._subgraph(sg_name, rank='same')
          for dot_key in members:
            proxy_sg.add_node(self._node(dot_key))
          container.add_subgraph(proxy_sg)
      for r_key in ranks:
        members = [
            cells[(l_k, r_key)] for l_k in lanes if (l_k, r_key) in cells
        ]
        if len(members) < 2:
          continue
        rank_sg = self._subgraph(f'grid_{grid_idx}_rank_{r_key}', rank='same')
        for dot_key in members:
          rank_sg.add_node(self._node(dot_key))
        container.add_subgraph(rank_sg)

  def _same_rank_grid_endpoints(
      self, src_key: str, dst_key: str
  ) -> tuple[str, str] | None:
    """Returns compass endpoints for an intra-rank 2D grid edge, or None."""
    src_gc = self.grid_coords.get(src_key)
    dst_gc = self.grid_coords.get(dst_key)
    if src_gc is None or dst_gc is None or src_gc[:3] != dst_gc[:3]:
      return None
    _, _, _, src_r, src_c = src_gc
    _, _, _, dst_r, dst_c = dst_gc
    if self.opts.rankdir == 'LR' and src_c == dst_c and src_r != dst_r:
      return (
          (f'{src_key}:s', f'{dst_key}:n')
          if src_r < dst_r
          else (f'{src_key}:n', f'{dst_key}:s')
      )
    if self.opts.rankdir == 'TB' and src_r == dst_r and src_c != dst_c:
      return (
          (f'{src_key}:e', f'{dst_key}:w')
          if src_c < dst_c
          else (f'{src_key}:w', f'{dst_key}:e')
      )
    return None

  def _compute_fby_primary_consumers(self) -> None:
    """Picks each `fby`/`pre` node's immediate same-cluster consumer."""
    ctx = self.ctx
    for u_node in self.visible_nodes:
      if not u_node.is_primitive(*_FBY_LIKE_OPS):
        continue
      u_cont = self.node_containers[u_node.id]
      fwd = [
          v.id
          for v in ctx.consumers_by_sid.get(u_node.output.id, ())
          if v.id > u_node.id
          and self.node_containers.get(v.id) is u_cont
          and (u_node.id, v.id) not in ctx.cycle_edges
          and any(s is u_node.output for s in v.inputs)
      ]
      if fwd:
        self.fby_primary_consumer[u_node.id] = min(fwd)

  def _use_box_net_ref(
      self,
      pfx: str,
      stream: stream_lib.Stream,
      prod: graph_lib.Node | None,
  ) -> bool:
    """Returns whether a collapsed-box port should use a local net-ref stub."""
    if self.ctx.is_inline_static_source(stream, prod):
      return False
    if self.box_stream_fanout.get(stream.id, 0) > _BROADCAST_FANOUT_THRESHOLD:
      return True
    box_cont = self.box_container_by_prefix[pfx]
    if prod is None:
      if (gc := self.grid_coords.get(self.box_dot_by_prefix[pfx])) is not None:
        _, _, _, row, col = gc
        rank_idx = col if self.opts.rankdir == 'LR' else row
        if rank_idx > 0 and box_cont is not self.dot:
          return True
      return self.large_graph and (box_cont is not self.dot)
    if not self.large_graph:
      return False
    prod_pfx, _ = self._collapsed_box_for_prod(prod)
    src_cont = (
        self.box_container_by_prefix[prod_pfx]
        if prod_pfx is not None
        else self.node_containers.get(prod.id, self.dot)
    )
    return src_cont is not box_cont

  def _prepopulate_constrained_adj(self) -> None:
    """Seeds `self.reach` with forward constrained edges before layout."""
    ctx = self.ctx
    for pfx in self.active_collapsed:
      box_dot = self.box_dot_by_prefix[pfx]
      for is_reset, stream, members in self.box_ports_by_prefix[pfx]:
        if is_reset:
          continue
        prod = ctx.producer_by_sid.get(stream.id)
        if self._use_box_net_ref(pfx, stream, prod):
          continue
        if prod is None:
          if stream.id in ctx.mutable_containers:
            self.reach.add_edge(f'in_{stream.id}', box_dot)
          continue
        if self._is_box_port_back(pfx, prod, members, stream):
          continue
        grid_rel = self._grid_scope_edge_relation(
            ctx.encoded_pfx_by_nid[prod.id], pfx
        )
        if grid_rel is not None and grid_rel[0]:
          continue
        _, prod_box_dot = self._collapsed_box_for_prod(prod)
        src_key = prod_box_dot or f'n_{prod.id}'
        if (
            src_key != box_dot
            and self._same_rank_grid_endpoints(src_key, box_dot) is None
        ):
          self.reach.add_edge(src_key, box_dot)
    for node in self.visible_nodes:
      dst_key = f'n_{node.id}'
      dst_pfx = ctx.encoded_pfx_by_nid[node.id]
      for port_idx, stream in self.visible_inputs_by_id[node.id]:
        info = self._classify_input_edge(node, port_idx, stream)
        self._edge_infos[(node.id, port_idx)] = info
        if (
            info.on_cycle
            or info.use_net_ref
            or (info.is_delayed and not info.is_fby_immediate)
        ):
          continue
        if info.prod is None:
          if stream.id in ctx.mutable_containers:
            self.reach.add_edge(f'in_{stream.id}', dst_key)
          continue
        grid_rel = self._grid_scope_edge_relation(
            ctx.encoded_pfx_by_nid[info.prod.id], dst_pfx
        )
        if grid_rel is not None and (grid_rel[0] or bool(grid_rel[1])):
          continue
        src_key = info.prod_key
        if (
            src_key is not None
            and src_key != dst_key
            and self._same_rank_grid_endpoints(src_key, dst_key) is None
        ):
          self.reach.add_edge(src_key, dst_key)

  def _resolve_root_source(
      self,
      stream: stream_lib.Stream,
      tag_suffix: str,
      *,
      target_dot: str = '',
  ) -> tuple[str, bool, bool, bool]:
    """Resolves a root source -> `(src_ep, is_back, is_self, direct_prod)`."""
    ctx = self.ctx
    prod = ctx.producer_by_sid.get(stream.id)
    if prod is None:
      prod_pfx, prod_box_dot, src_key = None, None, f'in_{stream.id}'
      use_ref = (
          bool(target_dot)
          and self.large_graph
          and ctx.stream_fanout.get(stream.id, 0) > 6
      )
    else:
      prod_pfx, prod_box_dot = self._collapsed_box_for_prod(prod)
      src_key = prod_box_dot or f'n_{prod.id}'
      use_ref = self.large_graph and (
          self.node_containers.get(prod.id, self.dot) is not self.dot
          or prod_pfx is not None
          or ctx.stream_fanout.get(stream.id, 0) > _BROADCAST_FANOUT_THRESHOLD
      )
    is_self = bool(target_dot) and src_key == target_dot
    is_wb = is_self or (
        bool(target_dot) and self.reach.can_reach(target_dot, src_key)
    )
    is_back = is_wb and not use_ref
    if use_ref:
      ref_pal = (
          gui.STYLE_INPUT
          if prod is None
          else (gui.STYLE_FBY if is_wb else gui.STYLE_NET_REF)
      )
      src_ep = self._emit_net_ref_endpoint(
          self.dot,
          ref_dot=f'ref_{tag_suffix}',
          stream=stream,
          prod=prod,
          palette=ref_pal,
          collapsed_pfx=prod_pfx,
          collapsed_box_dot=prod_box_dot,
      )
    else:
      src_ep = self._resolve_source(self.dot, stream, tag_suffix)
      if not is_self and (prod is not None or target_dot):
        self.direct_out_producers.add(src_ep)
      if target_dot and not is_self:
        self.reach.add_edge(
            *((target_dot, src_key) if is_back else (src_key, target_dot))
        )
    return src_ep, is_back, is_self, (not use_ref and prod_pfx is None)

  def _add_mutable_containers_and_writes(self) -> None:
    """Emits shared mutable container nodes and collapsed static-key writes."""
    ctx = self.ctx
    if not ctx.mutable_containers:
      return
    self.ext_sources.update(ctx.mutable_containers)
    text_color = gui.STYLE_STATEFUL[2]
    for sid, stream in ctx.mutable_containers.items():
      target_dot = f'in_{sid}'
      s_name = ctx.stream_names.get(sid, '')
      seq_str = _format_static_stream(stream) if stream.static else ''
      label = s_name or seq_str or target_dot
      writes = ctx.collapsed_writes_by_sid.get(sid, ())

      pending_edges: list[_WriteEdge] = []
      for w in writes:
        info = ctx.setitem_info_by_nid[w.id]
        val_s = info.val_stream
        key_lbl = info.key_label
        is_inline = val_s is None or ctx.is_inline_static_source(
            val_s, ctx.producer_by_sid.get(val_s.id)
        )
        stream_meta = (
            ''
            if val_s is None
            else f' | stream=S_{val_s.id} | clock={ctx.stream_clock_str(val_s)}'
        )
        if is_inline:
          key_prefix = f'[{key_lbl}]='
          if val_s is None:
            val_text = info.val_static_label
            val_exp_start = None
          else:
            val_name = ctx.stream_names.get(val_s.id)
            val_text = val_name or _format_static_stream(val_s)
            val_exp_start = (
                _static_seq_prefix_offset(key_prefix)
                if (not val_name and _has_static_seq_exp(val_s))
                else None
            )
          edge_tip = (
              f'write[{key_lbl}]={val_text} -> {label} | '
              f'op=__setitem__ | id=#{w.id}{stream_meta}'
          )
          src_ep = self._add_inline_static_node(
              self.dot,
              f'c_sw_{w.id}',
              f'{key_prefix}{val_text}',
              text_color,
              edge_tip,
              f'in_{val_s.id}' if val_s is not None else f'c_sw_{w.id}',
              static_exp_start=val_exp_start,
          )
          edge_label = ''
          is_back = is_self = False
        else:
          assert val_s is not None
          proj_idx = ctx.stream_proj_index.get(val_s.id)
          edge_tip = (
              f'write[{key_lbl}] -> {label} | '
              f'op=__setitem__ | id=#{w.id}{stream_meta}'
          )
          if proj_idx is not None:
            edge_tip = f'{edge_tip} | out=[{proj_idx}]'
          src_ep, is_back, is_self, direct_prod = self._resolve_root_source(
              val_s, f'sw_{w.id}', target_dot=target_dot
          )
          edge_label = (
              f'[{proj_idx}] [{key_lbl}]='
              if (proj_idx is not None and direct_prod)
              else f'[{key_lbl}]='
          )
        pending_edges.append(
            _WriteEdge(
                w.id,
                key_lbl,
                edge_label,
                src_ep,
                edge_tip,
                is_inline,
                is_back,
                is_self,
            )
        )

      num_left_in = sum(not e.is_back for e in pending_edges)
      tip = [
          f'mutable={label}',
          f'stream=S_{sid}',
          f'clock={ctx.stream_clock_str(stream)}',
      ]
      if s_name and seq_str:
        tip.append(f'values={seq_str}')
      if pending_edges:
        keys = _join_truncated([e.key_label for e in pending_edges], 8, ',')
        tip.append(f'writes=[{keys}]')
      self._add_terminal(
          self.dot,
          target_dot,
          label,
          gui.STYLE_STATEFUL,
          ' | '.join(tip),
          net_key=target_dot,
          peripheries='2',
          num_left_inputs=num_left_in,
          static_exp_start=(
              0 if (not s_name and _has_static_seq_exp(stream)) else None
          ),
      )

      use_left_ports = self.opts.rankdir == 'LR' and num_left_in >= 2
      left_idx = 0
      for e in pending_edges:
        if e.is_back:
          dst_ep = target_dot
        elif use_left_ports:
          dst_ep = f'{target_dot}:in{left_idx}:w'
          left_idx += 1
        else:
          dst_ep = f'{target_dot}:{self.in_port}'
        self._add_edge(
            self.dot,
            e.src_ep,
            dst_ep,
            f'psyre_e_sw_{e.write_id}',
            e.tip,
            color='#7C3AED',
            style='dashed' if e.is_back else ('' if e.is_inline else 'solid'),
            penwidth='1.5' if e.is_back else '1.4',
            arrowsize='0.65' if e.is_inline else '0.7',
            is_inline=e.is_inline,
            constraint='false' if (e.is_back and e.is_self) else 'true',
            label=e.edge_label,
            weight='2' if (e.is_back and not e.is_self) else '',
            reverse_in_dot=e.is_back and not e.is_self,
        )

  def _add_collapsed_box_edges(self) -> None:
    """Emits external data and reset edges targeting collapsed boxes."""
    ctx = self.ctx
    for pfx in self.active_collapsed:
      box_dot = self.box_dot_by_prefix[pfx]
      box_container = self.box_container_by_prefix[pfx]
      in_grid = box_dot in self.grid_coords
      groups = self.box_port_groups[pfx]
      dec_pfx = ctx.decoded_pfx_by_pfx[pfx]
      use_left_ports = (
          self.opts.rankdir == 'LR' and self.box_left_inputs[pfx] >= 2
      )
      left_idx = in_idx = rst_idx = 0
      for is_reset, is_back, streams in groups:
        stream = streams[0]
        count = len(streams)
        prod = ctx.producer_by_sid.get(stream.id)
        prod_pfx, prod_box_dot = self._collapsed_box_for_prod(prod)
        is_inline = ctx.is_inline_static_source(stream, prod)
        use_ref = self._use_box_net_ref(pfx, stream, prod)
        if is_reset:
          rst_idx += 1
          suffix = f'{box_dot}_rst{rst_idx}'
        else:
          suffix = f'{box_dot}_in{in_idx}'
        is_virtual = in_grid and (is_inline or use_ref)
        if use_ref:
          if is_reset:
            ref_pal = gui.STYLE_RST_REF
          elif prod is None:
            ref_pal = gui.STYLE_INPUT
          elif is_back:
            ref_pal = gui.STYLE_FBY
          else:
            ref_pal = gui.STYLE_NET_REF
          src_ep = self._emit_net_ref_endpoint(
              box_container,
              ref_dot=f'ref_{suffix}',
              stream=stream,
              prod=prod,
              palette=ref_pal,
              collapsed_pfx=prod_pfx,
              collapsed_box_dot=prod_box_dot,
              register_fsm_box=not is_reset,
              virtual=is_virtual,
          )
        else:
          src_ep = self._resolve_source(
              box_container, stream, suffix, virtual=is_virtual
          )
          if src_ep != box_dot:
            self.direct_out_producers.add(src_ep)
        grid_eps = (
            None
            if (is_reset or is_inline or use_ref)
            else self._same_rank_grid_endpoints(src_ep, box_dot)
        )
        if grid_eps is not None:
          dst_ep = grid_eps[1]
        elif use_left_ports and self._box_group_uses_left_port(
            pfx, is_reset, is_back, stream
        ):
          dst_ep = f'{box_dot}:in{left_idx}:w'
          left_idx += 1
        else:
          dst_ep = f'{box_dot}:{self.in_port}'
        proj_idx = ctx.stream_proj_index.get(stream.id)
        if count > 1:
          parts: list[str] = []
          for s in streams:
            if explicit := ctx.stream_names.get(s.id):
              parts.append(explicit)
            else:
              disp = ctx.disp_name_by_nid[ctx.producer_by_sid[s.id].id]
              s_proj = ctx.stream_proj_index.get(s.id)
              parts.append(f'{disp}[{s_proj}]' if s_proj is not None else disp)
          names = ', '.join(parts)
        else:
          names = ''
        if is_reset:
          if count > 1:
            rst_info = f'reset bus (×{count}) -> {dec_pfx} | streams={names}'
            rst_label = f'rst ×{count}'
          else:
            rst_info = f'reset -> {dec_pfx} | stream=S_{stream.id}'
            if proj_idx is not None:
              rst_info = f'{rst_info} | out=[{proj_idx}]'
            rst_label = (
                f'[{proj_idx}] rst'
                if (proj_idx is not None and not use_ref and prod_pfx is None)
                else 'rst'
            )
          self._add_reset_edge(
              self.dot,
              src_ep,
              dst_ep if (is_inline or use_ref) else box_dot,
              f'psyre_e_{box_dot}_rst{rst_idx}',
              rst_info,
              is_inline=is_inline,
              constraint='true' if (is_inline or use_ref) else 'false',
              label=rst_label,
              penwidth='2.0' if count > 1 else '',
              stub_node=src_ep if is_virtual else '',
          )
          continue
        e_dom = f'psyre_e_{box_dot}_in{in_idx}'
        in_idx += 1
        if use_ref or is_inline or prod is None:
          grid_rel = None
        else:
          grid_rel = self._grid_scope_edge_relation(
              ctx.encoded_pfx_by_nid[prod.id], pfx
          )
        if use_ref or is_inline:
          reverse_box_back = False
          edge_constraint = 'false' if is_virtual else 'true'
          edge_parent = self.dot if is_virtual else box_container
          final_dst = dst_ep
        elif grid_eps is not None:
          src_ep, final_dst = grid_eps
          reverse_box_back, edge_constraint, edge_parent = (
              False, 'false', self.dot,
          )
        elif grid_rel is not None and (
            grid_rel[0] or (is_back and grid_rel[2])
        ):
          reverse_box_back = False
          edge_constraint = 'false'
          edge_parent = self.dot
          final_dst = box_dot if is_back else dst_ep
        else:
          reverse_box_back = (
              is_back
              and src_ep != box_dot
              and not self.reach.can_reach(src_ep, box_dot)
          )
          if reverse_box_back:
            self.reach.add_edge(box_dot, src_ep)
          edge_constraint = (
              'true' if (reverse_box_back or not is_back) else 'false'
          )
          edge_parent = self.dot
          final_dst = box_dot if is_back else dst_ep
        if count > 1:
          edge_info = f'bus (×{count}) -> {dec_pfx} | streams={names}'
          edge_penwidth = '2.0'
          edge_label = f'×{count}'
        else:
          edge_info = (
              f'edge -> {dec_pfx} | stream=S_{stream.id} | '
              f'clock={ctx.stream_clock_str(stream)}'
          )
          if proj_idx is not None:
            edge_info = f'{edge_info} | out=[{proj_idx}]'
          edge_penwidth = '1.5' if is_back else '1.4'
          edge_label = (
              f'[{proj_idx}]'
              if (proj_idx is not None and not use_ref and prod_pfx is None)
              else ''
          )
        self._add_edge(
            edge_parent,
            src_ep,
            final_dst,
            e_dom,
            edge_info,
            color='#7C3AED' if is_back else '#334155',
            style='dashed' if is_back else 'solid',
            penwidth=edge_penwidth,
            arrowsize='0.65' if (is_inline or is_virtual) else '0.7',
            is_inline=is_inline,
            constraint=edge_constraint,
            label=edge_label,
            weight='2' if reverse_box_back else '',
            reverse_in_dot=reverse_box_back,
            stub_node=src_ep if is_virtual else '',
        )

  def _add_edges_for_node(self, node: graph_lib.Node) -> None:
    """Emits all visible data, selector, and reset edges for `node`."""
    ctx = self.ctx
    node_container = self.node_containers[node.id]
    num_left_inputs = self.left_inputs_by_id[node.id]
    dst_name = f'n_{node.id}'
    in_grid = dst_name in self.grid_coords
    full_name = ctx.full_name_by_nid[node.id]
    if node.is_primitive(*_MUX_OPS):
      arm_labels = _merge_arm_labels(node)
    elif node.is_primitive('ifthenelse'):
      arm_labels = {1: 'T', 2: 'F'}
    elif node.is_primitive('when') and (sel_lbl := _when_selector_label(node)):
      arm_labels = {0: sel_lbl}
    else:
      arm_labels = {}
    use_left_ports = self.opts.rankdir == 'LR' and num_left_inputs >= 2
    left_idx = 0

    def next_left_dst_ep() -> str:
      nonlocal left_idx
      if not use_left_ports:
        return f'{dst_name}:{self.in_port}'
      if node.is_primitive('ifthenelse'):
        compass = 'nw' if left_idx == 0 else ('sw' if left_idx == 1 else 'w')
        left_idx += 1
        return f'{dst_name}:{compass}'
      ep = f'{dst_name}:in{left_idx}:w'
      left_idx += 1
      return ep

    for port_idx, stream in self.visible_inputs_by_id[node.id]:
      is_sel = _is_selector_input_port(node, port_idx)
      info = self._edge_infos[(node.id, port_idx)]
      prod_key = info.prod_key
      if info.use_net_ref or info.is_inline_src or info.prod is None:
        node_grid_rel = None
      else:
        node_grid_rel = self._grid_scope_edge_relation(
            ctx.encoded_pfx_by_nid[info.prod.id],
            ctx.encoded_pfx_by_nid[node.id],
        )
      is_self_loop = info.is_delayed and prod_key == dst_name
      if node_grid_rel is not None and node_grid_rel[1] is not None:
        is_delayed_fb = bool(node_grid_rel[1])
      else:
        is_delayed_fb = (
            info.is_delayed
            and not info.is_fby_immediate
            and prod_key is not None
            and info.prod is not None
            and not is_self_loop
            and (
                self.reach.can_reach(dst_name, prod_key)
                or (
                    info.prod.id > node.id
                    and not self.reach.can_reach(prod_key, dst_name)
                )
            )
        )
      is_back = is_self_loop or is_delayed_fb
      is_virtual = in_grid and (info.use_net_ref or info.is_inline_src)
      if info.use_net_ref:
        ref_pal = (
            gui.STYLE_INPUT
            if info.prod is None
            else (gui.STYLE_FBY if is_back else gui.STYLE_NET_REF)
        )
        src_ep = self._emit_net_ref_endpoint(
            node_container,
            ref_dot=f'ref_{node.id}_p{port_idx}',
            stream=stream,
            prod=info.prod,
            palette=ref_pal,
            collapsed_pfx=info.prod_collapsed_pfx,
            collapsed_box_dot=info.prod_box_dot,
            virtual=is_virtual,
        )
      else:
        if prod_key is not None:
          src_ep = prod_key
        else:
          src_ep = self._resolve_source(
              node_container, stream, f'{node.id}_p{port_idx}',
              virtual=is_virtual,
          )
        if src_ep != dst_name:
          self.direct_out_producers.add(src_ep)

      dst_ep = (
          f'{dst_name}:{self.sel_port}' if is_sel else next_left_dst_ep()
      )
      edge_color, edge_style, penwidth = '#334155', 'solid', '1.3'
      constraint = 'false' if is_virtual else 'true'
      reverse_in_dot = False
      grid_eps = None
      if not (info.use_net_ref or info.is_inline_src or is_self_loop):
        grid_eps = self._same_rank_grid_endpoints(src_ep, dst_name)

      if info.on_cycle:
        edge_color, penwidth = '#DC2626', '2.0'
      elif info.is_delayed:
        if is_back:
          edge_color, edge_style, penwidth = '#7C3AED', 'dashed', '1.5'
        if (
            not info.use_net_ref
            and not info.is_fby_immediate
            and info.prod is not None
        ):
          if is_self_loop:
            constraint, dst_ep = 'false', dst_name
          elif grid_eps is not None or (
              node_grid_rel is not None
              and (node_grid_rel[0] or bool(node_grid_rel[1]))
          ):
            constraint = 'false'
          elif is_delayed_fb:
            if not self.reach.can_reach(src_ep, dst_name):
              reverse_in_dot, dst_ep = True, dst_name
              self.reach.add_edge(dst_name, src_ep)
            else:
              constraint, dst_ep = 'false', dst_name
          elif not self.reach.can_reach(dst_name, src_ep):
            self.reach.add_edge(src_ep, dst_name)
          else:
            constraint = 'false'
      elif is_sel:
        edge_color = (
            '#B45309' if node.is_primitive(*_SELECTOR_OPS) else '#0F766E'
        )
      if grid_eps is not None:
        if not is_sel:
          src_ep, dst_ep = grid_eps
        constraint = 'false'
      elif node_grid_rel is not None and (
          node_grid_rel[0] or bool(node_grid_rel[1])
      ):
        constraint = 'false'
        reverse_in_dot = False
        if bool(node_grid_rel[1]) and not info.on_cycle:
          edge_color, edge_style, penwidth = '#7C3AED', 'dashed', '1.5'
      elif (
          not is_sel
          and not info.use_net_ref
          and not info.is_inline_src
          and info.prod is not None
          and info.prod.id > node.id
          and src_ep != dst_name
          and (info.on_cycle or self.reach.can_reach(dst_name, src_ep))
      ):
        dst_ep = dst_name

      setitem_info = ctx.setitem_info_by_nid.get(node.id)
      if info.is_delayed:
        role = 'lookahead' if node.is_primitive('post') else 'delayed_next'
      elif is_sel:
        role = 'selector'
      elif setitem_info is not None:
        role = _setitem_port_label(setitem_info, port_idx)
      else:
        role = f'in[{port_idx}]'
      is_local = constraint == 'true' and (
          info.use_net_ref or info.is_inline_src or info.same_cluster
      )
      weight = (
          '10' if info.is_fby_immediate else ('2' if reverse_in_dot else '')
      )
      proj_idx = ctx.stream_proj_index.get(stream.id)
      edge_label = arm_labels.get(port_idx, '')
      if (
          proj_idx is not None
          and not info.use_net_ref
          and info.prod_collapsed_pfx is None
      ):
        proj_tag = f'[{proj_idx}]'
        edge_label = f'{proj_tag} {edge_label}' if edge_label else proj_tag
      edge_info = (
          f'edge -> {full_name}.{role} | stream=S_{stream.id} | '
          f'clock={ctx.stream_clock_str(stream)}'
      )
      if proj_idx is not None:
        edge_info = f'{edge_info} | out=[{proj_idx}]'
      self._add_edge(
          node_container if is_local else self.dot,
          src_ep,
          dst_ep,
          f'psyre_e_{node.id}_p{port_idx}',
          edge_info,
          color=edge_color,
          style=edge_style,
          penwidth=penwidth,
          arrowsize='0.65' if (info.is_inline_src or is_virtual) else '0.7',
          is_inline=info.is_inline_src,
          constraint=constraint,
          label=edge_label,
          weight=weight,
          reverse_in_dot=reverse_in_dot,
          stub_node=src_ep if is_virtual else '',
      )

    for rst_idx, rst_s in self.visible_resets_by_id[node.id]:
      rst_prod = ctx.producer_by_sid.get(rst_s.id)
      rst_inline = ctx.is_inline_static_source(rst_s, rst_prod)
      rst_pfx, rst_box_dot = self._collapsed_box_for_prod(rst_prod)
      rst_on_cycle = (
          rst_prod is not None
          and rst_pfx is None
          and (rst_prod.id, node.id) in ctx.cycle_edges
      )
      use_rst_ref = (
          not rst_inline
          and not rst_on_cycle
          and (
              self.large_graph
              or self.visible_reset_fanout.get(rst_s.id, 0)
              > _NODE_BROADCAST_FANOUT_THRESHOLD
          )
      )
      rst_virtual = in_grid and (rst_inline or use_rst_ref)
      rst_dst_ep = next_left_dst_ep()
      if use_rst_ref:
        src_ep = self._emit_net_ref_endpoint(
            node_container,
            ref_dot=f'ref_{node.id}_rst{rst_idx}',
            stream=rst_s,
            prod=rst_prod,
            palette=gui.STYLE_RST_REF,
            collapsed_pfx=rst_pfx,
            collapsed_box_dot=rst_box_dot,
            register_fsm_box=False,
            virtual=rst_virtual,
        )
        rst_constraint = 'true'
      else:
        src_ep = self._resolve_source(
            node_container, rst_s, f'{node.id}_rst{rst_idx}',
            virtual=rst_virtual,
        )
        if src_ep != dst_name:
          self.direct_out_producers.add(src_ep)
        same_rank = (
            not rst_inline
            and self._same_rank_grid_endpoints(src_ep, dst_name) is not None
        )
        is_forward = rst_inline or (
            not same_rank
            and not rst_on_cycle
            and src_ep != dst_name
            and not self.reach.can_reach(dst_name, src_ep)
        )
        rst_constraint = 'true' if rst_inline else 'false'
        if not is_forward:
          rst_dst_ep = dst_name
      rst_proj_idx = ctx.stream_proj_index.get(rst_s.id)
      rst_info = f'reset[{rst_idx}] -> {full_name} | stream=S_{rst_s.id}'
      if rst_proj_idx is not None:
        rst_info = f'{rst_info} | out=[{rst_proj_idx}]'
      rst_label = (
          f'[{rst_proj_idx}] rst'
          if (rst_proj_idx is not None and not use_rst_ref and rst_pfx is None)
          else 'rst'
      )
      self._add_reset_edge(
          self.dot,
          src_ep,
          rst_dst_ep,
          f'psyre_e_{node.id}_rst{rst_idx}',
          rst_info,
          is_inline=rst_inline,
          constraint=rst_constraint,
          on_cycle=rst_on_cycle,
          label=rst_label,
          stub_node=src_ep if rst_virtual else '',
      )

  def _add_output_terminals(self) -> None:
    """Emits terminal output badges and connecting edges."""
    ctx = self.ctx
    out_dots: list[str] = []
    for out_idx, (out_label, out_s) in enumerate(
        _iter_output_paths(self.graph.output, stream_names=ctx.stream_names)
    ):
      out_dot = f'out_{out_idx}'
      out_dots.append(out_dot)
      proj_idx = ctx.stream_proj_index.get(out_s.id)
      out_tip = (
          f'output={out_label} | stream=S_{out_s.id} | '
          f'clock={ctx.stream_clock_str(out_s)}'
      )
      if proj_idx is not None:
        out_tip = f'{out_tip} | out=[{proj_idx}]'
      self._add_terminal(
          self.dot, out_dot, out_label, gui.STYLE_OUTPUT, out_tip
      )
      is_inline_out = ctx.is_inline_static_source(
          out_s, ctx.producer_by_sid.get(out_s.id)
      )
      src_ep, _, _, direct_prod = self._resolve_root_source(
          out_s, f'out_{out_idx}'
      )
      out_edge_label = (
          f'[{proj_idx}]' if (proj_idx is not None and direct_prod) else ''
      )
      self._add_edge(
          self.dot,
          src_ep,
          f'{out_dot}:{self.in_port}',
          f'psyre_e_out_{out_idx}',
          out_tip,
          color='#2563EB',
          penwidth='1.4',
          arrowsize='0.65' if is_inline_out else '0.7',
          is_inline=is_inline_out,
          label=out_edge_label,
      )
    if self.valid_grids:
      in_dots = [
          f'in_{sid}'
          for sid in sorted(self.ext_sources)
          if sid not in ctx.mutable_containers
      ]
      if in_dots:
        if len(in_dots) >= 2:
          src_sg = self._subgraph('psyre_inputs_source', rank='same')
          for in_dot in in_dots:
            src_sg.add_node(self._node(in_dot))
          self.dot.add_subgraph(src_sg)
        for grid_idx in range(len(self.valid_grids)):
          self._add_invis_edge(self.dot, in_dots[0], f'grid_{grid_idx}_head')
      if out_dots:
        sink_sg = self._subgraph('psyre_outputs_sink', rank='same')
        for out_dot in out_dots:
          sink_sg.add_node(self._node(out_dot))
        self.dot.add_subgraph(sink_sg)
        for grid_idx in range(len(self.valid_grids)):
          self._add_invis_edge(self.dot, f'grid_{grid_idx}_tail', out_dots[0])

  def _add_net_out_badge(
      self,
      container: Any,
      *,
      src_key: str,
      out_ref_dot: str,
      ref_label: str,
      palette: tuple[str, str, str],
      out_tip: str,
      edge_color: str,
      penwidth: str,
      fsm_pfx: str | None = None,
      static_exp_start: int | None = None,
  ) -> None:
    """Emits an outgoing net-reference badge attached to `src_key`."""
    self._add_terminal(
        container,
        out_ref_dot,
        ref_label,
        palette,
        out_tip,
        compact=True,
        net_key=src_key,
        fsm_pfx=fsm_pfx,
        static_exp_start=static_exp_start,
    )
    self._add_edge(
        container,
        src_key,
        f'{out_ref_dot}:{self.in_port}',
        f'psyre_e_{out_ref_dot}',
        out_tip,
        color=edge_color,
        penwidth=penwidth,
        arrowsize='0.65',
    )

  def _add_net_out_badges(self) -> None:
    """Emits net-out badges for producers reached only via net-refs."""
    ctx = self.ctx
    for node in self.visible_nodes:
      src_key = f'n_{node.id}'
      if (
          src_key in self.direct_out_producers
          or src_key not in self.net_ref_by_source
      ):
        continue
      streams_dict = self.net_ref_by_source[src_key]
      total_refs = sum(streams_dict.values())
      num_streams = len(streams_dict)
      out_s = node.output
      if num_streams == 1:
        only_sid = next(iter(streams_dict))
        only_stream = ctx.stream_by_sid.get(only_sid, out_s)
        only_proj = ctx.stream_proj_index.get(only_sid)
        base_label, static_exp_start = _net_ref_label(
            only_stream,
            node,
            ctx.stream_names,
            ctx.disp_name_by_nid,
            proj_idx=only_proj,
            static_seq_disp_nids=ctx.static_seq_disp_nids,
        )
        ref_label = (
            base_label if total_refs <= 1 else f'{base_label} (×{total_refs})'
        )
        proj_tag = f'[{only_proj}]' if only_proj is not None else ''
        out_tip = (
            f'net_out={ctx.full_name_by_nid[node.id]}{proj_tag}#{node.id} | '
            f'fanout={total_refs} | stream=S_{only_stream.id} | '
            f'clock={ctx.stream_clock_str(only_stream)}'
        )
      else:
        base_label, static_exp_start = _net_ref_label(
            out_s,
            node,
            ctx.stream_names,
            ctx.disp_name_by_nid,
            static_seq_disp_nids=ctx.static_seq_disp_nids,
        )
        ref_label = f'{base_label} ({num_streams} outs, ×{total_refs})'
        out_tip = (
            f'net_out={ctx.full_name_by_nid[node.id]}#{node.id} | '
            f'outs={num_streams} | fanout={total_refs} | '
            f'stream=S_{out_s.id} | clock={ctx.stream_clock_str(out_s)}'
        )
      is_fby = node.is_primitive(*_FBY_LIKE_OPS)
      self._add_net_out_badge(
          self.node_containers[node.id],
          src_key=src_key,
          out_ref_dot=f'out_ref_{node.id}',
          ref_label=ref_label,
          palette=gui.STYLE_FBY if is_fby else gui.STYLE_NET_REF,
          out_tip=out_tip,
          edge_color='#7C3AED' if is_fby else '#475569',
          penwidth='1.3',
          static_exp_start=static_exp_start,
      )
    for pfx in self.active_collapsed:
      box_dot = self.box_dot_by_prefix[pfx]
      if (
          box_dot in self.direct_out_producers
          or box_dot not in self.net_ref_by_source
      ):
        continue
      streams_dict = self.net_ref_by_source[box_dot]
      total_refs, num_streams = sum(streams_dict.values()), len(streams_dict)
      dec_pfx = ctx.decoded_pfx_by_pfx[pfx]
      ref_label = (
          f'↪ {dec_pfx} ({num_streams} nets, ×{total_refs})'
          if num_streams > 1
          else f'↪ {dec_pfx} (×{total_refs})'
      )
      self._add_net_out_badge(
          self.box_container_by_prefix[pfx],
          src_key=box_dot,
          out_ref_dot=f'out_ref_{box_dot}',
          ref_label=ref_label,
          palette=gui.STYLE_NET_REF,
          out_tip=(
              f'net_out={dec_pfx} | nets={num_streams} | '
              f'consumers={total_refs} | Click to expand'
          ),
          edge_color=gui.STYLE_AGGREGATE[1],
          penwidth='1.4',
          fsm_pfx=pfx,
      )


def _build_schematic_view(
    target_graph: graph_lib.Graph,
    opts: _LayoutOptions,
    *,
    prog: str,
    viz_ctx: _GraphVizContext | None = None,
    keep_dot_src: bool = True,
) -> gui.SchematicView:
  """Builds a `gui.SchematicView` via direct DOT emission and `dot -Tsvg`."""
  ctx = _GraphVizContext(target_graph) if viz_ctx is None else viz_ctx
  builder = _DotBuilder(target_graph, ctx, opts, use_pydot=False)
  dot_src = builder.build().to_string()
  return builder.to_schematic_view(
      _run_dot_svg(dot_src, prog), dot_src if keep_dot_src else ''
  )


def _normalize_one_prefix(raw: str, avail_ancestors: set[str]) -> str:
  """Normalizes one raw prefix path against encoded `avail_ancestors`."""
  direct = re.sub(r'/+', '/', raw.strip('/'))
  if not direct:
    return ''
  if direct in avail_ancestors:
    return direct
  return direct.replace('%', '%25')


def _normalize_prefix_filters(
    prefixes: Iterable[str],
    available: Sequence[str],
    *,
    param_name: str = 'prefixes',
) -> frozenset[str]:
  """Normalizes prefix path filters to match encoded `fsm_prefixes`."""
  if isinstance(prefixes, (str, bytes, bytearray)):
    raise TypeError(
        f'{param_name} must be an iterable of prefix strings, not a bare '
        f'{type(prefixes).__name__}.'
    )
  avail_ancestors: set[str] = set()
  for pfx in available:
    avail_ancestors.update(_ancestor_prefixes(pfx))
  result: set[str] = set()
  for raw in prefixes:
    if norm := _normalize_one_prefix(raw, avail_ancestors):
      result.add(norm)
  return frozenset(result)


def _normalize_drilldown_targets(
    targets: Mapping[str, str] | None,
    available: Sequence[str],
) -> dict[str, str]:
  """Validates and normalizes `drilldown_targets` keys against `available`."""
  if not targets:
    return {}
  avail_set = set(available)
  normalized: dict[str, str] = {}
  for raw_pfx, target_id in targets.items():
    if not isinstance(target_id, str) or not target_id:
      raise ValueError(
          f'drilldown_targets[{raw_pfx!r}] must be a non-empty template ID '
          f'string, got {target_id!r}.'
      )
    norm = _normalize_one_prefix(raw_pfx, avail_set)
    if norm not in avail_set:
      raise ValueError(
          f'Unknown drilldown_targets prefix {raw_pfx!r}; '
          f'available prefixes: {sorted(avail_set)}.'
      )
    normalized[norm] = target_id
  return normalized


def _is_pruned_prefix(
    prefix: str,
    skip_exact: frozenset[str],
    skip_ancestors: frozenset[str],
    ancestors: Sequence[str] | None = None,
    max_expand_depth: int | None = None,
) -> bool:
  """Returns True when `prefix` is omitted from interactive expansion views."""
  if prefix in skip_exact:
    return True
  ancs = _ancestor_prefixes(prefix) if ancestors is None else ancestors
  if max_expand_depth is not None and len(ancs) > max_expand_depth:
    return True
  return any(anc in skip_ancestors for anc in ancs[:-1])


def _validate_optional_int(
    value: int | None, name: str, *, min_value: int
) -> int | None:
  """Validates an optional plain `int` (rejecting `bool`) with a lower bound."""
  if value is None:
    return None
  if isinstance(value, bool) or not isinstance(value, int):
    kind = 'positive' if min_value >= 1 else 'non-negative'
    raise TypeError(
        f'{name} must be a {kind} int or None, got {type(value).__name__}.'
    )
  if value < min_value:
    cmp_desc = '> 0' if min_value == 1 else f'>= {min_value}'
    raise ValueError(f'{name} must be {cmp_desc}, got {value}.')
  return value


def build_bundle(
    target_graph: graph_lib.Graph,
    *,
    title: str = '',
    height_px: int = 560,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = True,
    expanded_automata: Iterable[str] | None = None,
    skip_prefix_roots: Iterable[str] = (),
    skip_exact_prefixes: Iterable[str] = (),
    max_expand_depth: int | None = None,
    include_expand_all: bool = True,
    max_expand_all_nodes: int | None = None,
    max_workers: int | None = None,
    embed_document: bool = False,
    label: str = '',
    drilldown_targets: Mapping[str, str] | None = None,
    templates: Mapping[str, gui.SchematicBundle] | None = None,
    dot_prog: str | None = None,
) -> gui.SchematicBundle:
  """Builds a reusable `gui.SchematicBundle` for a Stage-1 Psyre `Graph`."""
  gui.validate_height_px(height_px)
  _validate_optional_int(max_workers, 'max_workers', min_value=1)
  _validate_optional_int(max_expand_depth, 'max_expand_depth', min_value=0)
  _validate_optional_int(
      max_expand_all_nodes, 'max_expand_all_nodes', min_value=0
  )
  opts = _LayoutOptions(
      rankdir=rankdir,
      splines=splines,
      show_constants=show_constants,
      group_by_activity=group_by_activity,
      show_reset_edges=show_reset_edges,
      collapse_automata=collapse_automata,
      expanded_automata=expanded_automata,
  )
  viz_ctx = _GraphVizContext(target_graph)
  fsm_prefixes = viz_ctx.fsm_prefixes
  norm_targets = _normalize_drilldown_targets(drilldown_targets, fsm_prefixes)
  tpl_map = dict(templates) if templates else {}
  drill_labels = {
      pfx: (
          tid,
          (tpl_map[tid].label or tpl_map[tid].title or tid)
          if tid in tpl_map
          else tid,
      )
      for pfx, tid in norm_targets.items()
  }
  if drill_labels:
    opts = dataclasses.replace(opts, drilldown_labels=drill_labels)
  skip_desc = _normalize_prefix_filters(
      skip_prefix_roots, fsm_prefixes, param_name='skip_prefix_roots'
  )
  skip_ex = _normalize_prefix_filters(
      skip_exact_prefixes, fsm_prefixes, param_name='skip_exact_prefixes'
  ) | frozenset(norm_targets)
  skip_ancestors = skip_desc | skip_ex
  kept_prefixes = tuple(
      pfx
      for pfx in fsm_prefixes
      if not _is_pruned_prefix(
          pfx,
          skip_ex,
          skip_ancestors,
          viz_ctx.ancestors_by_pfx.get(pfx),
          max_expand_depth=max_expand_depth,
      )
  )
  kept_set = frozenset(kept_prefixes)
  has_pruned_prefixes = len(kept_prefixes) < len(fsm_prefixes)
  eff_include_expand_all = include_expand_all and (
      max_expand_all_nodes is None
      or len(viz_ctx.nodes) <= max_expand_all_nodes
  )
  valid_states = _valid_expansion_states(
      kept_prefixes, include_expand_all=eff_include_expand_all
  )
  if opts.expanded_automata is not None:
    req = _validate_expanded_automata(opts.expanded_automata, fsm_prefixes)
    closed_req: set[str] = set()
    for pfx in req:
      closed_req.update(
          anc
          for anc in viz_ctx.ancestors_by_pfx.get(pfx, ())
          if anc in viz_ctx.fsm_prefix_index
      )
    if pruned_req := sorted(closed_req - kept_set):
      raise ValueError(
          f'Cannot prune active initial view prefix(es): {pruned_req!r}.'
      )
    initial_state = frozenset(closed_req)
    initial_key = gui.canonical_state_key(initial_state)
  elif opts.collapse_automata or not kept_prefixes:
    initial_state = frozenset()
    initial_key = ''
  else:
    initial_state = frozenset(kept_prefixes)
    initial_key = gui.canonical_state_key(initial_state)
  if initial_state not in valid_states:
    valid_states.append(initial_state)
  prog = _get_dot_binary(dot_prog)
  sem = (
      f'{target_graph.timing.name} + {target_graph.domain.name}'
      if target_graph.timing is not None
      else 'Psyre'
  )

  def render_state(state: frozenset[str]) -> tuple[str, gui.SchematicView]:
    key = gui.canonical_state_key(state)
    return (
        key,
        _build_schematic_view(
            target_graph,
            dataclasses.replace(
                opts, collapse_automata=True, expanded_automata=state
            ),
            prog=prog,
            viz_ctx=viz_ctx,
            keep_dot_src=(key == initial_key),
        ),
    )

  worker_cap = (
      min(8, os.cpu_count() or 4) if max_workers is None else max_workers
  )
  workers = min(worker_cap, len(valid_states))
  if workers > 1:
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=workers
    ) as executor:
      views = dict(executor.map(render_state, valid_states))
  else:
    views = dict(render_state(state) for state in valid_states)
  return gui.SchematicBundle(
      views=views,
      initial_view_key=initial_key,
      fsm_prefixes=kept_prefixes,
      title=title,
      semantics_label=sem,
      node_count=len(viz_ctx.nodes),
      height_px=height_px,
      embed_document=embed_document,
      has_pruned_prefixes=has_pruned_prefixes,
      include_expand_all=eff_include_expand_all,
      label=label,
      drilldown_targets=norm_targets,
      templates=tpl_map,
  )


def build_pydot(
    target_graph: graph_lib.Graph,
    *,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = False,
    expanded_automata: Iterable[str] | None = None,
) -> pydot.Dot:
  """Builds the `pydot.Dot` representation of a Stage-1 finalized Psyre `Graph`."""
  opts = _LayoutOptions(
      rankdir=rankdir,
      splines=splines,
      show_constants=show_constants,
      group_by_activity=group_by_activity,
      show_reset_edges=show_reset_edges,
      collapse_automata=collapse_automata,
      expanded_automata=expanded_automata,
  )
  return _DotBuilder(
      target_graph, _GraphVizContext(target_graph), opts, use_pydot=True
  ).build()


def render_svg(
    target_graph: graph_lib.Graph,
    *,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = False,
    expanded_automata: Iterable[str] | None = None,
    dot_prog: str | None = None,
) -> str:
  """Renders a Stage-1 Psyre `Graph` as a custom schematic SVG string."""
  view = _build_schematic_view(
      target_graph,
      _LayoutOptions(
          rankdir=rankdir,
          splines=splines,
          show_constants=show_constants,
          group_by_activity=group_by_activity,
          show_reset_edges=show_reset_edges,
          collapse_automata=collapse_automata,
          expanded_automata=expanded_automata,
      ),
      prog=_get_dot_binary(dot_prog),
  )
  return gui.render_view_svg(view)


def render_html(
    target_graph: graph_lib.Graph,
    *,
    title: str = '',
    height_px: int = 560,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = True,
    expanded_automata: Iterable[str] | None = None,
    skip_prefix_roots: Iterable[str] = (),
    skip_exact_prefixes: Iterable[str] = (),
    max_expand_depth: int | None = None,
    include_expand_all: bool = True,
    max_expand_all_nodes: int | None = None,
    max_workers: int | None = None,
    embed_document: bool = False,
    label: str = '',
    drilldown_targets: Mapping[str, str] | None = None,
    templates: Mapping[str, gui.SchematicBundle] | None = None,
    dot_prog: str | None = None,
) -> str:
  """Renders a Stage-1 Psyre `Graph` as a self-contained interactive HTML viewer."""
  return visualize_graph(
      target_graph,
      title=title,
      height_px=height_px,
      rankdir=rankdir,
      splines=splines,
      show_constants=show_constants,
      group_by_activity=group_by_activity,
      show_reset_edges=show_reset_edges,
      collapse_automata=collapse_automata,
      expanded_automata=expanded_automata,
      skip_prefix_roots=skip_prefix_roots,
      skip_exact_prefixes=skip_exact_prefixes,
      max_expand_depth=max_expand_depth,
      include_expand_all=include_expand_all,
      max_expand_all_nodes=max_expand_all_nodes,
      max_workers=max_workers,
      embed_document=embed_document,
      label=label,
      drilldown_targets=drilldown_targets,
      templates=templates,
      dot_prog=dot_prog,
  ).html


def visualize_graph(
    target_graph: graph_lib.Graph,
    *,
    title: str = '',
    height_px: int = 560,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = True,
    expanded_automata: Iterable[str] | None = None,
    skip_prefix_roots: Iterable[str] = (),
    skip_exact_prefixes: Iterable[str] = (),
    max_expand_depth: int | None = None,
    include_expand_all: bool = True,
    max_expand_all_nodes: int | None = None,
    max_workers: int | None = None,
    embed_document: bool = False,
    label: str = '',
    drilldown_targets: Mapping[str, str] | None = None,
    templates: Mapping[str, gui.SchematicBundle] | None = None,
    dot_prog: str | None = None,
) -> GraphVisualization:
  """Builds an interactive `GraphVisualization` for a Stage-1 Psyre `Graph`."""
  return gui.build_visualization(
      build_bundle(
          target_graph,
          title=title,
          height_px=height_px,
          rankdir=rankdir,
          splines=splines,
          show_constants=show_constants,
          group_by_activity=group_by_activity,
          show_reset_edges=show_reset_edges,
          collapse_automata=collapse_automata,
          expanded_automata=expanded_automata,
          skip_prefix_roots=skip_prefix_roots,
          skip_exact_prefixes=skip_exact_prefixes,
          max_expand_depth=max_expand_depth,
          include_expand_all=include_expand_all,
          max_expand_all_nodes=max_expand_all_nodes,
          max_workers=max_workers,
          embed_document=embed_document,
          label=label,
          drilldown_targets=drilldown_targets,
          templates=templates,
          dot_prog=dot_prog,
      )
  )
