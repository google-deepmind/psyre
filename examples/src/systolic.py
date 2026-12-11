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
"""Decoupled HW/SW 4x4 systolic array in Psyre with WS and OS execution modes.

Models a 4x4 systolic array (Kung & Leiserson, 1979; Kung, 1982) as two
decoupled layers written entirely in Psyre and synchronized solely through
static synchronous clocks:

- **Hardware (`systolic_pe`, `systolic_array`)**: operates strictly on scalar
  wires on the fast hardware base clock (`base`). Each PE holds 4 `fby`
  registers
  (`row_reg`, `col_reg`, merged stationary weight/accumulator `acc_reg`, and
  countdown `phase_reg` where `0` = idle, `1` = WS active, and `3 -> 2 -> 1` =
  remaining OS accumulation steps). The array accepts pre-skewed West/North
  data and a scalar corner `valid_inputs` wavefront (propagated South along
  column 0 via `wave_north` and East across every row via `wave_west`) and
  emits skewed South `col_outputs` plus `col_valid` / `output_valid`.
- **Software (`delay_padded`, `skew`, `deskew`, `software_controller`,
  `software_feed`, `software_drain`)**: controls the systolic array on slow
  subclocks (`software_controller`), serializes and diagonally skews rows and
  OS-only columns via `fby(..., n=k)` (`software_feed`), deskews South outputs
  onto `clock(output_valid)` and collects 4 consecutive rows into a 4x4 matrix
  (`actual_matrix`) with `matrix_ready` (`software_drain`), automatically
  reuses loaded WS weights when consecutive WS jobs share `rhs`, and
  drains/reloads otherwise (including whenever returning from OS mode, which
  shares `acc_reg`).
- **Host boilerplate (`host_job_source`, `host_verify`)** and top-level
  **`systolic_system`**: keeps workload construction and golden-reference
  checking outside the systolic array's own software control:
  - `clock(fetch_job)`: `host_job_source` emits the next `MatmulJob | None` (at
    startup and on the final feed cycle of each active job, enabling
    zero-bubble pipelining).
  - `clock(job_launch)`: `host_job_source` emits the host-precomputed
    `reference_matmul(lhs, rhs)` once per launched job.
  - `clock(output_valid)`: `software_drain` collects 4 consecutive deskewed
    hardware output rows into a 4x4 matrix via a 3-register shift line and
    raises `matrix_ready`.
  - `clock(matrix_ready)`: `host_verify` pops the matching expected matrix from
    a bounded `buffer` FIFO and checks exact equality inside Psyre.

Stage-1 `@psyre_node` clock signatures (via
`check_clocks(g).format_node_signatures()` on `systolic_system(...)`):

```text
@psyre_node host_job_source(fetch_job: base) -> (
  fetched_job: clock(software_controller/fetch_job),
  job_launch: base,
  expected_matrix: clock(host_job_source/job_launch),
)
@psyre_node software_feed(
  fetched_job: clock(software_controller/fetch_job),
  fetch_job: base, mode: base, load_weights: base, input_valid: base,
) -> (
  row_inputs[0..3]: base, col_inputs[0..3]: base,
  fetched_mode: base, same_rhs: base,
)
@psyre_node software_controller(fetched_mode: base, same_rhs: base) -> (
  control.mode: base, control.load_weights: base,
  input_valid: base, fetch_job: base,
)
@psyre_node systolic_array(
  row_inputs[0..3]: base, col_inputs[0..3]: base,
  mode: base, load_weights: base, valid_inputs: base,
) -> (col_valid[0..3]: base, output_valid: base, col_outputs[0..3]: base)
  # Contains 16 nested `@psyre_node systolic_array/pe_r_c [systolic_pe]`
  # scopes (East/South unused `row_out`/`col_out` ports show `<pruned>`).
@psyre_node software_drain(col_outputs[0..3]: base, output_valid: base) -> (
  matrix_ready: base,
  actual_matrix: clock(software_drain/matrix_ready),
)
@psyre_node host_verify(
  actual_matrix: clock(software_drain/matrix_ready),
  matrix_ready: base,
  expected_on_launch: clock(host_job_source/job_launch),
  job_launch: base,
) -> (verified: clock(software_drain/matrix_ready))
```
"""

from collections.abc import Callable, Sequence
import enum
from typing import NamedTuple

# pylint: disable=g-importing-member,g-multiple-import
from psyre.automaton import (
    automaton,
    state,
    unless,
    until,
)
from psyre.common import (
    buffer,
    counter,
    current,
    fby,
    ifthenelse,
    is_,
    is_not,
    merge,
    pack_stream,
    psyre_node,
    reset,
    switch,
    to_bool,
    to_float,
    unpack_stream,
    when,
)
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

ARRAY_SIZE = 4
DRAIN_CYCLES = 2 * (ARRAY_SIZE - 1)

Matrix = Sequence[Sequence[float | int]]
MatrixTuple = tuple[tuple[float, ...], ...]
StreamRow = tuple[Stream, ...]


class SystolicMode(enum.Enum):
  """Top-level operating modes of the 4x4 systolic array (WS / OS)."""

  WS = enum.auto()
  OS = enum.auto()


class _SwPhase(enum.Enum):
  """States of the software controller automaton (`sw_ctrl`)."""

  WS_LOAD = enum.auto()
  FEED = enum.auto()
  DRAIN = enum.auto()
  IDLE = enum.auto()


class HardwareControl(NamedTuple):
  """Broadcast scalar hardware control pins driven by software on `.`."""

  mode: Stream
  load_weights: Stream


class PEOutputs(NamedTuple):
  """Output wires of a single systolic Processing Element (PE)."""

  row_out: Stream
  col_out: Stream
  ps_out: Stream
  acc: Stream
  phase: Stream
  valid: Stream
  wave_out: Stream


class SystolicOutputs(NamedTuple):
  """Boundary output wires of the 4x4 hardware systolic array (bottom row)."""

  col_valid: StreamRow
  output_valid: Stream
  col_outputs: StreamRow


class MatmulJob(NamedTuple):
  """High-level 4x4 matrix-multiplication command issued by software."""

  mode: SystolicMode
  lhs: Matrix
  rhs: Matrix


class JobSourceOutputs(NamedTuple):
  """Outputs of the host workload producer and reference-matrix generator."""

  fetched_job: Stream
  job_launch: Stream
  expected_matrix: Stream


class SoftwareControlOutputs(NamedTuple):
  """Pure scalar control outputs emitted by `software_controller`."""

  control: HardwareControl
  input_valid: Stream
  fetch_job: Stream


class SoftwareFeedOutputs(NamedTuple):
  """Skewed scalar array inputs plus control metadata from `software_feed`."""

  row_inputs: StreamRow
  col_inputs: StreamRow
  fetched_mode: Stream
  same_rhs: Stream


class DrainOutputs(NamedTuple):
  """Clock-synchronized software deskew and 4x4 matrix assembly outputs."""

  matrix_ready: Stream
  actual_matrix: Stream


class SystemOutputs(NamedTuple):
  """Combined outputs of the host + SW + HW systolic system."""

  source: JobSourceOutputs
  ctrl: SoftwareControlOutputs
  feed: SoftwareFeedOutputs
  hw: SystolicOutputs
  drain: DrainOutputs
  verified: Stream


def _normalize_matrix(mat: Matrix) -> MatrixTuple:
  """Validates `4x4` shape and converts `mat` to immutable float tuples."""
  if len(mat) != ARRAY_SIZE or any(len(row) != ARRAY_SIZE for row in mat):
    raise ValueError(
        f'Expected a {ARRAY_SIZE}x{ARRAY_SIZE} matrix, got '
        f'{len(mat)} rows with lengths {[len(row) for row in mat]}.'
    )
  return tuple(tuple(float(v) for v in row) for row in mat)


def _can_reuse_state(prev: MatmulJob | None, nxt: MatmulJob | None) -> bool:
  """Returns True if `nxt` can pipeline directly after `prev` without drain."""
  if prev is None or nxt is None or nxt.mode != prev.mode:
    return False
  if nxt.mode == SystolicMode.OS:
    return True
  return prev.rhs is nxt.rhs or _normalize_matrix(
      prev.rhs
  ) == _normalize_matrix(nxt.rhs)


def reference_matmul(mat_a: Matrix, mat_b: Matrix) -> MatrixTuple:
  """Computes exact left-to-right float 4x4 matrix product `mat_a @ mat_b`."""
  a = _normalize_matrix(mat_a)
  b = _normalize_matrix(mat_b)
  rows: list[tuple[float, ...]] = []
  for i in range(ARRAY_SIZE):
    row: list[float] = []
    for j in range(ARRAY_SIZE):
      acc = a[i][0] * b[0][j]
      for k in range(1, ARRAY_SIZE):
        acc += a[i][k] * b[k][j]
      row.append(acc)
    rows.append(tuple(row))
  return tuple(rows)


def workload_horizon(jobs: Sequence[MatmulJob]) -> int:
  """Returns the exact hardware cycle count required to finish `jobs`."""
  if not jobs:
    return 0
  total = 0
  prev: MatmulJob | None = None
  for job in jobs:
    if not _can_reuse_state(prev, job):
      if prev is not None:
        total += DRAIN_CYCLES
      if job.mode == SystolicMode.WS:
        total += ARRAY_SIZE
    total += ARRAY_SIZE
    prev = job
  return total + DRAIN_CYCLES


# ---------------------------------------------------------------------------
# Hardware layer (strictly scalar streams on the base clock `.`).
# ---------------------------------------------------------------------------


@psyre_node('systolic_pe')
def systolic_pe(
    row_in: Stream,
    col_in: Stream,
    *,
    mode: Stream | None = None,
    load_weights: Stream | None = None,
    wave_west: Stream | None = None,
    wave_north: Stream | None = None,
    ps_in: Stream | None = None,
    valid_in: Stream | None = None,
    is_top_row: bool = False,
    is_right_col: bool = False,
) -> PEOutputs:
  """Instantiates one 4-register PE (`row_reg`, `col_reg`, `acc_reg`, `phase_reg`)."""
  mode_s = Stream(SystolicMode.WS) if mode is None else mode
  load_s = Stream(False) if load_weights is None else load_weights
  ww_s = Stream(True) if wave_west is None else wave_west
  wn_s = Stream(True) if wave_north is None else wave_north

  is_ws = mode_s == SystolicMode.WS
  wave_in = ww_s & wn_s
  ws_active = ifthenelse(load_s, False, wave_in)

  # Countdown phase register: 0 = IDLE; 1 = WS active; 3 -> 2 -> 1 = remaining
  # OS steps (returning automatically to 0 after step 1 without a wrap mux).
  # Keeping `ws_next = 0` on the East boundary (`is_right_col`, whose
  # `wave_out` has no consumer) ensures `pe_3_3.phase_reg` is already 0 at the
  # end of `DRAIN_CYCLES`, removing any need for a separate `datapath_reset`.
  next_phase: Stream
  phase = fby(0, lambda: next_phase, name='phase_reg')
  wave_out = phase != 0
  os_start_next = ifthenelse(wave_in, ARRAY_SIZE - 1, 0)
  os_next = ifthenelse(wave_out, phase - 1, os_start_next)
  ws_next = 0 if is_right_col else ifthenelse(ws_active, 1, 0)
  next_phase = ifthenelse(is_ws, ws_next, os_next)

  pe_valid = ifthenelse(is_ws, ws_active, phase == 1)

  acc_curr: Stream
  acc_prev = fby(0.0, lambda: acc_curr, name='acc_reg')
  row_out = fby(0.0, row_in, name='row_reg')
  prod = row_in * ifthenelse(is_ws, acc_prev, col_in, name='rhs_mux')
  os_base = ifthenelse(wave_out, acc_prev, 0.0, name='os_base_mux')
  base = ifthenelse(
      is_ws, 0.0 if is_top_row else col_in, os_base, name='base_mux'
  )
  mac_out = base + prod
  acc_curr = ifthenelse(
      is_ws,
      ifthenelse(load_s, col_in, acc_prev, name='ws_acc_mux'),
      mac_out,
      name='mode_acc_mux',
  )
  col_next = ifthenelse(
      is_ws,
      ifthenelse(load_s, col_in, mac_out, name='ws_col_mux'),
      col_in,
      name='mode_col_mux',
  )
  col_out = fby(0.0, col_next, name='col_reg')

  # Neighbor-only North-to-South readout chain so interior PEs never export
  # wires outside the mesh (only bottom-row PEs drive array outputs).
  ps_out = (
      mac_out
      if ps_in is None
      else ifthenelse(pe_valid, mac_out, ps_in, name='ps_mux')
  )
  out_valid = (
      pe_valid
      if valid_in is None
      else ifthenelse(is_ws, pe_valid, pe_valid | valid_in, name='valid_mux')
  )

  return PEOutputs(
      row_out=row_out,
      col_out=col_out,
      ps_out=ps_out,
      acc=acc_curr,
      phase=phase,
      valid=out_valid,
      wave_out=wave_out,
  )


@psyre_node('systolic_array')
def systolic_array(
    row_inputs: Sequence[Stream],
    col_inputs: Sequence[Stream],
    *,
    mode: Stream | None = None,
    load_weights: Stream | None = None,
    valid_inputs: Sequence[Stream] | Stream | None = None,
    reset_stream: Stream | None = None,
    pe_fn: Callable[..., PEOutputs] | None = None,
) -> SystolicOutputs:
  """Pure 4x4 hardware systolic PE mesh (boundary skew/deskew live in SW).

  Data inputs enter strictly through the West (`j == 0`) and North (`i == 0`)
  edges (`row_inputs`, `col_inputs`). A scalar `valid_inputs` stream enters the
  Northwest corner (`pe_0_0`) and propagates South along column 0 (`wave_north`)
  and East across every row (`wave_west`) via each PE's `phase_reg` (an explicit
  4-lane sequence is also accepted). Broadcast scalar control pins (`mode`,
  `load_weights`) drive all PEs synchronously on `.`, and outputs
  (`col_outputs`, `col_valid`, `output_valid`) exit from the South edge.
  """
  build_pe = systolic_pe if pe_fn is None else pe_fn
  mode_s = Stream(SystolicMode.WS) if mode is None else mode
  load_s = Stream(False) if load_weights is None else load_weights
  if valid_inputs is None:
    mesh_valid: StreamRow | None = (Stream(True),) * ARRAY_SIZE
    corner_valid: Stream | None = None
  elif isinstance(valid_inputs, Stream):
    mesh_valid = None
    corner_valid = valid_inputs
  else:
    mesh_valid = tuple(valid_inputs)
    corner_valid = None
  rst_s = Stream(False) if reset_stream is None else reset_stream

  with reset(rst_s):
    pe_grid: list[list[PEOutputs]] = []
    for i in range(ARRAY_SIZE):
      pe_row: list[PEOutputs] = []
      for j in range(ARRAY_SIZE):
        if j > 0:
          w_west, w_north = pe_row[j - 1].wave_out, None
        elif mesh_valid is not None:
          w_west, w_north = mesh_valid[i], None
        elif i == 0:
          w_west, w_north = corner_valid, None
        else:
          w_west, w_north = None, pe_grid[i - 1][0].wave_out
        pe_row.append(
            build_pe(
                row_inputs[i] if j == 0 else pe_row[j - 1].row_out,
                col_inputs[j] if i == 0 else pe_grid[i - 1][j].col_out,
                mode=mode_s,
                load_weights=load_s,
                wave_west=w_west,
                wave_north=w_north,
                ps_in=None if i == 0 else pe_grid[i - 1][j].ps_out,
                valid_in=None if i == 0 else pe_grid[i - 1][j].valid,
                is_top_row=(i == 0),
                is_right_col=(j == ARRAY_SIZE - 1),
                name=f'pe_{i}_{j}',
            )
        )
      pe_grid.append(pe_row)

    south_row = pe_grid[ARRAY_SIZE - 1]
    col_outputs = tuple(pe.ps_out for pe in south_row)
    col_valid = tuple(pe.valid for pe in south_row)
    output_valid = col_valid[ARRAY_SIZE - 1]

  return SystolicOutputs(
      col_valid=col_valid,
      output_valid=output_valid,
      col_outputs=col_outputs,
  )


# ---------------------------------------------------------------------------
# Software control/drain and host workload/verification layers.
# ---------------------------------------------------------------------------


def delay_padded(
    input_stream: Stream,
    k: int,
    pad: Stream | None = None,
    *,
    name: str = 'delay_padded',
) -> Stream:
  """Delays `input_stream` by `k` local ticks, holding `pad` for the first `k`."""
  if k == 0:
    return input_stream
  return fby(Stream(0.0) if pad is None else pad, input_stream, n=k, name=name)


def skew(
    streams: Sequence[Stream],
    *,
    pad: Stream | None = None,
    prefix: str = 'skew',
) -> StreamRow:
  """Skews 4 row or column streams by `0, 1, 2, 3` local ticks via `fby`."""
  return tuple(
      delay_padded(streams[idx], idx, pad=pad, name=f'{prefix}_{idx}')
      for idx in range(ARRAY_SIZE)
  )


def deskew(
    streams: Sequence[Stream],
    *,
    valid: Stream | None = None,
    prefix: str = 'deskew',
) -> StreamRow:
  """Deskews 4 column streams by `3, 2, 1, 0` local ticks onto `clock(valid)`."""
  valid_s = Stream(True) if valid is None else valid
  return tuple(
      when(
          valid_s,
          delay_padded(streams[j], ARRAY_SIZE - 1 - j, name=f'{prefix}_{j}'),
          name=f'{prefix}_valid_{j}',
      )
      for j in range(ARRAY_SIZE)
  )

_ZERO_ROW: tuple[float, ...] = (0.0,) * ARRAY_SIZE
_ZERO_MAT: MatrixTuple = (_ZERO_ROW,) * ARRAY_SIZE
_JOB_MODE, _JOB_LHS, _JOB_RHS = 0, 1, 2
_EMPTY_JOB: tuple[SystolicMode | None, MatrixTuple, MatrixTuple] = (
    None,
    _ZERO_MAT,
    _ZERO_MAT,
)


@psyre_node('host_job_source')
def host_job_source(
    jobs: Sequence[MatmulJob],
    fetch_job: Stream | Callable[[], Stream],
) -> JobSourceOutputs:
  """Host workload producer emitting `MatmulJob`s and reference products.

  Symmetric to `host_verify`: normalizes `jobs` and precomputes
  `reference_matmul(lhs, rhs)` in Python, stepping `fetched_job` and
  `fetched_expected` together on `clock(fetch_job)` (so enclosing
  `with reset(...)` rewinds both cleanly) and gating `expected_matrix` onto
  `clock(job_launch)` outside the systolic array's own `software_controller`.
  """
  raw_jobs = [
      (j.mode, _normalize_matrix(j.lhs), _normalize_matrix(j.rhs))
      for j in jobs
  ]
  expected_mats = [reference_matmul(lhs, rhs) for _, lhs, rhs in raw_jobs]
  # Store `lhs` in step-major order (rows for WS, transposed columns for OS)
  # so `software_feed` slices `active_lhs[step]` uniformly in both modes.
  norm_jobs = [
      MatmulJob(
          mode,
          tuple(zip(*lhs)) if mode == SystolicMode.OS else lhs,
          rhs,
      )
      for mode, lhs, rhs in raw_jobs
  ]
  if norm_jobs:
    fetch_sub_rst = when(fetch_job, Stream(False), name='fetch_sub_rst')
    with reset(fetch_sub_rst):
      fetched_job = Stream.periodic(norm_jobs, [None], name='fetched_job')
      fetched_expected = Stream.periodic(
          expected_mats, [_ZERO_MAT], name='fetched_expected'
      )
  else:
    fetched_job = when(fetch_job, Stream(None), name='fetched_job')
    fetched_expected = when(
        fetch_job, Stream(_ZERO_MAT), name='fetched_expected'
    )

  job_is_valid = is_not(fetched_job, None, name='job_is_valid')
  job_launch = merge(fetch_job, job_is_valid, Stream(False), name='job_launch')
  expected_hold = current(
      fetch_job, fetched_expected, default=_ZERO_MAT, name='expected_hold'
  )
  expected_matrix = when(job_launch, expected_hold, name='expected_matrix')
  return JobSourceOutputs(
      fetched_job=fetched_job,
      job_launch=job_launch,
      expected_matrix=expected_matrix,
  )


@psyre_node('software_feed')
def software_feed(
    fetched_job: Stream,
    fetch_job: Stream | Callable[[], Stream],
    mode: Stream | Callable[[], Stream],
    load_weights: Stream | Callable[[], Stream],
    input_valid: Stream | Callable[[], Stream],
) -> SoftwareFeedOutputs:
  """Latches `MatmulJob`s, emits scalar metadata, and skews array inputs.

  Symmetric to `software_drain`: owns matrix latching (`active_job`), a local
  mod-4 `step` counter gated by `load_weights | input_valid`, row/column
  slicing, and diagonal `fby` skew, exporting only scalar `(fetched_mode,
  same_rhs)` metadata to `software_controller`.
  """
  fetched_raw = current(
      fetch_job, fetched_job, default=None, name='fetched_raw'
  )
  fetched_base = ifthenelse(
      is_not(fetched_raw, None, name='job_is_valid'),
      fetched_raw,
      _EMPTY_JOB,
      name='fetched_base',
  )
  load_s = (
      load_weights
      if isinstance(load_weights, Stream)
      else ifthenelse(load_weights, True, False, name='load_weights')
  )
  valid_s = (
      input_valid
      if isinstance(input_valid, Stream)
      else ifthenelse(input_valid, True, False, name='input_valid')
  )
  drive = load_s | valid_s
  # Active phases (`WS_LOAD`, `FEED`) always run in multiples of `ARRAY_SIZE`,
  # so `step` wraps to 0 before `DRAIN`/`IDLE` and holds 0 while `drive=False`.
  step = counter(0, tick=drive, mod_val=ARRAY_SIZE, name='step')
  # `fetched_base` advances on tick 0 and on the final `FEED` cycle (`step==3`),
  # one tick before the next job starts, so a self-seeded 1-tick `fby` holds the
  # active job across every active tick without an internal feedback loop.
  active_job = fby(fetched_base, fetched_base, name='active_job')
  fetched_mode = fetched_base.__getitem__(_JOB_MODE, name='fetched_mode')
  fetched_rhs = fetched_base.__getitem__(_JOB_RHS, name='fetched_rhs')
  active_lhs = active_job.__getitem__(_JOB_LHS, name='active_lhs')
  active_rhs = active_job.__getitem__(_JOB_RHS, name='active_rhs')
  same_rhs = to_bool(active_rhs == fetched_rhs, name='same_rhs')

  is_ws = is_(mode, SystolicMode.WS, name='is_ws')
  lhs_row = active_lhs.__getitem__(step, name='lhs_row')
  row_vec = ifthenelse(valid_s, lhs_row, _ZERO_ROW, name='row_vec')
  raw_rows = unpack_stream(row_vec, ARRAY_SIZE, name='raw_row')
  col_idx = ifthenelse(load_s, (ARRAY_SIZE - 1) - step, step, name='col_idx')
  col_active = ifthenelse(is_ws, load_s, valid_s, name='col_active')
  rhs_row = active_rhs.__getitem__(col_idx, name='rhs_row')
  col_vec = ifthenelse(col_active, rhs_row, _ZERO_ROW, name='col_vec')
  raw_cols = unpack_stream(col_vec, ARRAY_SIZE, name='raw_col')
  row_inputs = skew(raw_rows, prefix='row_skew')
  skewed_cols = skew(raw_cols, prefix='col_skew')
  col_inputs = (
      raw_cols[0],
      *(
          ifthenelse(is_ws, raw_cols[j], skewed_cols[j], name=f'col_in_{j}')
          for j in range(1, ARRAY_SIZE)
      ),
  )
  return SoftwareFeedOutputs(
      row_inputs=row_inputs,
      col_inputs=col_inputs,
      fetched_mode=fetched_mode,
      same_rhs=same_rhs,
  )


@psyre_node('software_controller')
def software_controller(
    fetched_mode: Stream,
    same_rhs: Stream,
) -> SoftwareControlOutputs:
  """Pure scalar software FSM sequencing jobs and hardware control pins.

  Matrix-free sideband controller: consumes only `(fetched_mode, same_rhs)`
  from `software_feed` and drives `HardwareControl(mode, load_weights)`,
  `input_valid`, and `fetch_job`.
  """
  is_start = Stream.once(0, name='is_start')
  launch_phase = switch(
      fetched_mode,
      {SystolicMode.WS: _SwPhase.WS_LOAD, SystolicMode.OS: _SwPhase.FEED},
      default=_SwPhase.IDLE,
  )
  # Shared resettable `counter(0)` and single mode latch outside `sw_ctrl`:
  # keeping every state stateless lets the compiler elide `pnr`/`state_r`/
  # `state_nr`, and `step_start` (1-tick-delayed `step_reset`) both avoids a
  # combinational counter-reset loop and doubles as the `mode` latch strobe.
  prev_mode = fby(SystolicMode.WS, lambda: mode, name='prev_mode')
  step_start = fby(True, lambda: step_reset, name='step_start')
  with reset(step_start):
    step = counter(0, name='step')
  step_last = step == ARRAY_SIZE - 1
  drain_done = step == DRAIN_CYCLES - 1

  with automaton(init=_SwPhase.IDLE, name='sw_ctrl') as ctrl:
    with state(_SwPhase.IDLE, unless(is_start, launch_phase)):
      pass

    with state(_SwPhase.WS_LOAD):
      until(step_last, _SwPhase.FEED)

    with state(_SwPhase.FEED):
      # At `step_last`, `fetched_mode` already holds the prefetched next job
      # while `prev_mode` still holds the currently running job's mode.
      can_pipe = is_(fetched_mode, prev_mode) & (
          is_(prev_mode, SystolicMode.OS) | same_rhs
      )
      until(step_last & ~can_pipe, _SwPhase.DRAIN)

    with state(_SwPhase.DRAIN):
      until(drain_done, launch_phase)

  phase = ctrl.state
  load_weights = phase == _SwPhase.WS_LOAD
  load_weights.name = 'load_weights'
  input_valid = phase == _SwPhase.FEED
  input_valid.name = 'input_valid'
  # Prefetch one tick early so `fetch_job` is registered (breaks the tick-0
  # cycle through `IDLE`'s `unless(is_start, launch_phase)`).
  fetch_job = fby(
      True,
      lambda: input_valid & (step == ARRAY_SIZE - 2),
      name='fetch_job',
  )
  step_reset = switch(
      phase,
      {_SwPhase.DRAIN: drain_done, _SwPhase.IDLE: True},
      default=step_last,
  )
  mode = ifthenelse(
      (load_weights | input_valid) & step_start,
      fetched_mode,
      prev_mode,
      name='mode',
  )
  return SoftwareControlOutputs(
      control=HardwareControl(mode=mode, load_weights=load_weights),
      input_valid=input_valid,
      fetch_job=fetch_job,
  )


@psyre_node('software_drain')
def software_drain(
    col_outputs: Sequence[Stream],
    output_valid: Stream,
) -> DrainOutputs:
  """Deskews South outputs onto `clock(output_valid)` and packs 4x4 matrices."""
  deskewed = deskew(col_outputs, valid=output_valid, prefix='deskew_out')
  cur_row = pack_stream(tuple(to_float(c) for c in deskewed), name='pack_row')
  sub_rst = when(output_valid, Stream(False), name='drain_sub_rst')
  with reset(sub_rst):
    row_idx = counter(mod_val=ARRAY_SIZE, name='out_row_idx')
    r2 = fby(_ZERO_ROW, cur_row, name='row_buf_2')
    r1 = fby(_ZERO_ROW, r2, name='row_buf_1')
    r0 = fby(_ZERO_ROW, r1, name='row_buf_0')

  packed_mat = pack_stream((r0, r1, r2, cur_row), name='pack_matrix')
  is_last_row = row_idx == ARRAY_SIZE - 1
  matrix_ready = merge(
      output_valid, is_last_row, Stream(False), name='matrix_ready'
  )
  actual_matrix = when(
      matrix_ready,
      current(output_valid, packed_mat, default=()),
      name='actual_matrix',
  )
  return DrainOutputs(matrix_ready=matrix_ready, actual_matrix=actual_matrix)


@psyre_node('host_verify')
def host_verify(
    actual_matrix: Stream,
    matrix_ready: Stream,
    expected_on_launch: Stream,
    job_launch: Stream,
    *,
    max_in_flight: int = ARRAY_SIZE,
) -> Stream:
  """Host verifier aligning expected matrices via FIFO and checking equality."""
  expected_matrix = buffer(
      expected_on_launch,
      job_launch,
      matrix_ready,
      size=max_in_flight,
      name='expected_fifo',
  )
  verified = actual_matrix == expected_matrix
  verified.name = 'verified'
  return verified


def systolic_system(
    jobs: Sequence[MatmulJob],
    *,
    reset_stream: Stream | None = None,
    pe_fn: Callable[..., PEOutputs] | None = None,
) -> SystemOutputs:
  """Wires host source/verifier, SW controller/feed/drain, and HW array."""
  rst_s = Stream(False) if reset_stream is None else reset_stream
  with reset(rst_s):
    # Host-side workload and reference generation.
    source = host_job_source(jobs, lambda: ctrl.fetch_job)
    # Software input latching, serialization, and diagonal skew.
    feed = software_feed(
        source.fetched_job,
        lambda: ctrl.fetch_job,
        lambda: ctrl.control.mode,
        lambda: ctrl.control.load_weights,
        lambda: ctrl.input_valid,
    )
    # Pure scalar software controller.
    ctrl = software_controller(feed.fetched_mode, feed.same_rhs)
    # Hardware PE array.
    hw = systolic_array(
        feed.row_inputs,
        feed.col_inputs,
        mode=ctrl.control.mode,
        load_weights=ctrl.control.load_weights,
        valid_inputs=ctrl.input_valid,
        pe_fn=pe_fn,
    )
    # Software drain.
    drain = software_drain(hw.col_outputs, hw.output_valid)
    # Host-side verification.
    verified = host_verify(
        drain.actual_matrix,
        drain.matrix_ready,
        source.expected_matrix,
        source.job_launch,
    )
  return SystemOutputs(
      source=source,
      ctrl=ctrl,
      feed=feed,
      hw=hw,
      drain=drain,
      verified=verified,
  )
