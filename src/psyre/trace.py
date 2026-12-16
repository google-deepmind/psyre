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
"""Post-run trace inspection and chronogram formatting helpers for Psyre."""

from collections.abc import Mapping, Sequence
import math
import operator
from typing import Any, TextIO

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    Absent,
    Bottom,
    active_builder,
    active_scheduler,
    is_namedtuple,
)
from psyre.payload import decompose_registered_pytree

# pylint: enable=g-importing-member,g-multiple-import


def _check_outside_scheduler_run(caller: str) -> None:
  """Raises RuntimeError if called during Stage-1 build or Stage-2 run."""
  sched = active_scheduler.get()
  if active_builder.get() is not None or (
      sched is not None and sched.is_active_run()
  ):
    raise RuntimeError(f'{caller}() can only be used outside a Scheduler run.')


def _validate_post_run_trace(trace: Any, caller: str) -> Sequence[Any]:
  """Validates that trace is a post-run Sequence inspected outside Scheduler."""
  _check_outside_scheduler_run(caller)
  # str/bytes/bytearray implement Sequence, so reject them explicitly.
  if isinstance(trace, (str, bytes, bytearray)) or not isinstance(
      trace, Sequence
  ):
    raise TypeError(
        f'{caller}() expects a post-run trace Sequence, got '
        f'{type(trace).__name__}.'
    )
  return trace


def _validate_trace_index(
    index: Any, caller: str, arg_name: str = 'index'
) -> int:
  """Normalizes an integer trace index, rejecting booleans and slices."""
  if isinstance(index, bool):
    raise TypeError(
        f'{caller}() {arg_name} must be an integer, got {type(index).__name__}.'
    )
  return operator.index(index)


def is_present(trace: Sequence[Any], index: int) -> bool:
  """Checks whether element `index` of a post-run trace is present.

  Args:
    trace: Completed trace `Sequence` returned after a Scheduler run.
    index: Tick index in `trace` (supports standard Python indexing).

  Returns:
    `True` if `trace[index]` is neither `Absent` nor `Bottom`, `False`
    otherwise.

  Raises:
    RuntimeError: If called during a Scheduler Stage-1 build or Stage-2 run.
    TypeError: If `trace` is a Psyre `Stream` or not a `Sequence`, or if
      `index` is a `bool`, `slice`, or non-integer.
    IndexError: If `index` is out of range for `trace`.
  """
  validated = _validate_post_run_trace(trace, 'is_present')
  val = validated[_validate_trace_index(index, 'is_present')]
  return val is not Absent and val is not Bottom


def is_absent(trace: Sequence[Any], index: int) -> bool:
  """Checks whether element `index` of a post-run trace is `Absent`.

  Args:
    trace: Completed trace `Sequence` returned after a Scheduler run.
    index: Tick index in `trace` (supports standard Python indexing).

  Returns:
    `True` if `trace[index]` is `Absent`, `False` otherwise.

  Raises:
    RuntimeError: If called during a Scheduler Stage-1 build or Stage-2 run.
    TypeError: If `trace` is a Psyre `Stream` or not a `Sequence`, or if
      `index` is a `bool`, `slice`, or non-integer.
    IndexError: If `index` is out of range for `trace`.
  """
  validated = _validate_post_run_trace(trace, 'is_absent')
  return validated[_validate_trace_index(index, 'is_absent')] is Absent


def is_bottom(trace: Sequence[Any], index: int) -> bool:
  """Checks whether element `index` of a post-run trace is `Bottom`.

  Args:
    trace: Completed trace `Sequence` returned after a Scheduler run.
    index: Tick index in `trace` (supports standard Python indexing).

  Returns:
    `True` if `trace[index]` is `Bottom`, `False` otherwise.

  Raises:
    RuntimeError: If called during a Scheduler Stage-1 build or Stage-2 run.
    TypeError: If `trace` is a Psyre `Stream` or not a `Sequence`, or if
      `index` is a `bool`, `slice`, or non-integer.
    IndexError: If `index` is out of range for `trace`.
  """
  validated = _validate_post_run_trace(trace, 'is_bottom')
  return validated[_validate_trace_index(index, 'is_bottom')] is Bottom


def present_values(trace: Sequence[Any]) -> list[Any]:
  """Extracts all present (non-`Absent`, non-`Bottom`) elements from a trace.

  Args:
    trace: Completed trace `Sequence` returned after a Scheduler run.

  Returns:
    A list of all elements `v` in `trace` such that `v is not Absent` and
    `v is not Bottom`.

  Raises:
    RuntimeError: If called during a Scheduler Stage-1 build or Stage-2 run.
    TypeError: If `trace` is a Psyre `Stream` or not a `Sequence`.
  """
  validated = _validate_post_run_trace(trace, 'present_values')
  return [
      item for item in validated if item is not Absent and item is not Bottom
  ]


def format_cell(val: Any) -> str:
  """Formats a single trace value for chronogram display.

  Uses identity checks against `Absent` (`'□'`) and `Bottom` (`'⊥'`) so custom
  payload `__eq__` implementations (e.g. NumPy/JAX arrays) are never invoked.
  Booleans format as `'T'` / `'F'`; finite floats format with up to 2 decimal
  places (keeping `'.0'` for integer-valued floats).

  Args:
    val: A single materialized tick value from a post-run trace.

  Returns:
    Compact string representation of `val`.
  """
  if val is Absent:
    return '□'
  if val is Bottom:
    return '⊥'
  if isinstance(val, bool):
    return 'T' if val else 'F'
  if isinstance(val, float):
    if not math.isfinite(val):
      return str(val)
    if abs(val) >= 1e6:
      return f'{val:.2e}'
    rounded = round(val, 2)
    if rounded == 0.0:
      return '0.0'
    text = f'{rounded:.2f}'.rstrip('0')
    return f'{text}0' if text.endswith('.') else text
  text = str(val)
  if '\n' in text:
    return ' '.join(line.strip() for line in text.splitlines())
  return text


def format_chronogram(
    title: str,
    traces: Mapping[str, Sequence[Any]],
    *,
    horizon: int | None = None,
    clocks: Mapping[str, Any] | None = None,
) -> str:
  """Formats an aligned multi-cycle chronogram table across cycles `0..n-1`.

  Args:
    title: Header banner text (`=== {title} ===`).
    traces: Mapping from row labels to completed post-run trace `Sequence`s.
    horizon: Optional explicit cycle count; defaults to the longest trace.
      Shorter traces are padded with `'·'`.
    clocks: Optional mapping from row labels to clock objects/strings appended
      as `'{name} :: {clock}'`.

  Returns:
    The formatted multi-line table, or `''` when `traces` is empty.

  Raises:
    RuntimeError: If called during a Scheduler Stage-1 build or Stage-2 run.
    TypeError: If any trace is not a post-run `Sequence`, or `horizon` is a
      `bool` or non-integer.
    ValueError: If `horizon` is negative.
  """
  _check_outside_scheduler_run('format_chronogram')
  if horizon is not None:
    n_steps = _validate_trace_index(
        horizon, 'format_chronogram', arg_name='horizon'
    )
    if n_steps < 0:
      raise ValueError(
          f'format_chronogram() horizon must be non-negative, got {n_steps}.'
      )
  else:
    n_steps = None
  if not traces:
    return ''
  validated = {
      name: _validate_post_run_trace(seq, 'format_chronogram')
      for name, seq in traces.items()
  }
  if n_steps is None:
    n_steps = max((len(seq) for seq in validated.values()), default=0)

  formatted_rows = {
      name: [
          format_cell(seq[k]) if k < len(seq) else '·' for k in range(n_steps)
      ]
      for name, seq in validated.items()
  }
  label_map = {
      name: (f'{name} :: {clocks[name]}' if clocks and name in clocks else name)
      for name in validated
  }
  name_w = max(len('cycle'), *(len(lbl) for lbl in label_map.values()))
  col_widths = [
      max(len(str(k)), *(len(formatted_rows[name][k]) for name in validated), 3)
      for k in range(n_steps)
  ]
  header_cells = ' | '.join(f'{k:>{col_widths[k]}}' for k in range(n_steps))
  header = f"{'cycle':<{name_w}} | {header_cells}"
  lines = [f'=== {title} ===', header, '-' * len(header)]
  for name, row in formatted_rows.items():
    cells = ' | '.join(f'{row[k]:>{col_widths[k]}}' for k in range(n_steps))
    lines.append(f'{label_map[name]:<{name_w}} | {cells}')
  return '\n'.join(lines)


def print_chronogram(
    title: str,
    traces: Mapping[str, Sequence[Any]],
    *,
    horizon: int | None = None,
    clocks: Mapping[str, Any] | None = None,
    file: TextIO | None = None,
) -> None:
  """Prints `format_chronogram(...)` followed by a blank line when non-empty."""
  table = format_chronogram(title, traces, horizon=horizon, clocks=clocks)
  if table:
    print(f'{table}\n', file=file)


def _slice_trace_rec(outputs: Any, idx: int, seen: set[int]) -> Any:
  """Recursively extracts tick `idx` while rejecting cyclic containers."""
  decomposed = decompose_registered_pytree(outputs)
  if decomposed is None and not isinstance(outputs, (tuple, Mapping)):
    return _validate_post_run_trace(outputs, 'slice_trace_at')[idx]
  obj_id = id(outputs)
  if obj_id in seen:
    raise ValueError('Cyclic container detected in slice_trace_at.')
  seen.add(obj_id)
  try:
    if decomposed is not None:
      _, children, aux, unflatten_fn = decomposed
      return unflatten_fn(
          aux, tuple(_slice_trace_rec(c, idx, seen) for c in children)
      )
    if isinstance(outputs, tuple):
      mapped = (_slice_trace_rec(item, idx, seen) for item in outputs)
      if is_namedtuple(outputs):
        return type(outputs)(*mapped)
      return tuple(mapped)
    return {k: _slice_trace_rec(v, idx, seen) for k, v in outputs.items()}
  finally:
    seen.discard(obj_id)


def slice_trace_at(outputs: Any, index: int) -> Any:
  """Extracts tick `index` from a trace or nested tuple/NamedTuple/dict."""
  _check_outside_scheduler_run('slice_trace_at')
  idx = _validate_trace_index(index, 'slice_trace_at')
  return _slice_trace_rec(outputs, idx, set())
