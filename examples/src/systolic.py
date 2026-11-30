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
  wires on the fast hardware base clock (`.`). Each PE holds 4 `fby` registers
  (`row_reg`, `col_reg`, merged stationary weight/accumulator `acc_reg`, and
  countdown `phase_reg` where `0` = idle, `1` = WS active, and `3 -> 2 -> 1` =
  remaining OS accumulation steps). The array accepts pre-skewed West/North
  data and wavefront `valid_inputs` lanes and emits skewed South `col_outputs`
  plus `col_valid` / `output_valid`.
- **Software (`delay_padded`, `skew`, `deskew`, `software_job_source`,
  `software_controller`, `software_drain_and_verify`, `systolic_system`)**:
  separates host workload generation (`sw_job_source`, symmetric to
  `sw_drain_verify`) from the array's software controller (`sw_controller`).
  Operates on high-level 4x4 `MatmulJob(mode, lhs, rhs)` commands on slow
  subclocks, handles boundary `fby(..., n=k)` diagonal skew (rows, OS-only
  columns, and `input_valid` wavefront) and South deskew onto
  `. on output_valid`, automatically reuses loaded WS weights when consecutive
  WS jobs share `rhs`, and drains/reloads otherwise (including whenever
  returning from OS mode, which shares `acc_reg`):
  - `. on fetch_job`: fetches the next `MatmulJob | None` (at startup and on
    the final feed cycle of each active job, enabling zero-bubble pipelining).
  - `. on job_launch`: emits the host-precomputed `reference_matmul(lhs, rhs)`
    once per launched job and enqueues it in a bounded `buffer` FIFO.
  - `. on output_valid`: collects 4 consecutive deskewed hardware output rows
    into a 4x4 matrix via a 3-register shift line.
  - `. on matrix_ready`: pops the matching expected matrix from the bounded
    FIFO and checks exact equality inside Psyre.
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
    is_not,
    merge,
    pack_stream,
    psyre_node,
    reset,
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
  """Top-level operating modes of the 4x4 systolic array."""

  WEIGHT_STATIONARY = enum.auto()
  OUTPUT_STATIONARY = enum.auto()


class _SwPhase(enum.Enum):
  """States of the software host controller (`sw_ctrl`)."""

  WS_LOAD = enum.auto()
  FEED = enum.auto()
  DRAIN = enum.auto()
  IDLE = enum.auto()


class HardwareControl(NamedTuple):
  """Broadcast scalar hardware control pins driven by software on `.`."""

  mode: Stream
  load_weights: Stream
  datapath_reset: Stream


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


class SoftwareFeedOutputs(NamedTuple):
  """Outputs of the software systolic controller & skewed scalar serializer."""

  control: HardwareControl
  row_inputs: StreamRow
  col_inputs: StreamRow
  valid_inputs: StreamRow
  fetch_job: Stream


class DrainOutputs(NamedTuple):
  """Clock-synchronized software matrix drain and in-graph verification."""

  matrix_ready: Stream
  actual_matrix: Stream
  verified: Stream


class SystemOutputs(NamedTuple):
  """Combined outputs of the clock-synchronized SW + HW systolic system."""

  source: JobSourceOutputs
  sw: SoftwareFeedOutputs
  hw: SystolicOutputs
  drain: DrainOutputs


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
  if nxt.mode == SystolicMode.OUTPUT_STATIONARY:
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
      if job.mode == SystolicMode.WEIGHT_STATIONARY:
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
    datapath_reset: Stream | None = None,
    wave_west: Stream | None = None,
    wave_north: Stream | None = None,
    ps_in: Stream | None = None,
    valid_in: Stream | None = None,
    is_top_row: bool = False,
) -> PEOutputs:
  """Instantiates one 4-register PE (`row_reg`, `col_reg`, `acc_reg`, `phase_reg`)."""
  mode_s = Stream(SystolicMode.WEIGHT_STATIONARY) if mode is None else mode
  load_s = Stream(False) if load_weights is None else load_weights
  dp_rst_s = Stream(False) if datapath_reset is None else datapath_reset
  ww_s = Stream(True) if wave_west is None else wave_west
  wn_s = Stream(True) if wave_north is None else wave_north

  is_ws = mode_s == SystolicMode.WEIGHT_STATIONARY
  wave_in = ww_s & wn_s
  ws_active = ifthenelse(load_s, False, wave_in)

  # Countdown phase register: 0 = IDLE; 1 = WS active; 3 -> 2 -> 1 = remaining
  # OS steps (returning automatically to 0 after step 1 without a wrap mux).
  next_phase: Stream
  with reset(dp_rst_s):
    phase = fby(0, lambda: next_phase, name='phase_reg')
    wave_out = phase != 0
    os_start_next = ifthenelse(wave_in, ARRAY_SIZE - 1, 0)
    os_next = ifthenelse(wave_out, phase - 1, os_start_next)
    ws_next = ifthenelse(ws_active, 1, 0)
    next_phase = ifthenelse(is_ws, ws_next, os_next)

  pe_valid = ifthenelse(is_ws, ws_active, phase == 1)

  # Reset `acc_reg` only on enclosing global `reset(...)` (not `dp_rst_s`), so
  # WS weights survive `WS_LOAD -> FEED`; in OS mode, `dp_rst_s` resets `phase`
  # to 0 so the first tick ignores `acc_prev` (`os_base = 0.0`).
  acc_curr: Stream
  acc_prev = fby(0.0, lambda: acc_curr, name='acc_reg')

  with reset(dp_rst_s):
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
    datapath_reset: Stream | None = None,
    valid_inputs: Sequence[Stream] | Stream | None = None,
    reset_stream: Stream | None = None,
    pe_fn: Callable[..., PEOutputs] | None = None,
) -> SystolicOutputs:
  """Pure 4x4 hardware systolic PE mesh (boundary skew/deskew live in SW).

  Data and wavefront inputs enter strictly through the West (`j == 0`) and
  North (`i == 0`) edges (`row_inputs`, `col_inputs`, `valid_inputs`), while
  broadcast scalar control/reset pins (`mode`, `load_weights`,
  `datapath_reset`) drive all PEs synchronously on `.`. Outputs (`col_outputs`,
  `col_valid`, `output_valid`) exit strictly from the South edge (`i == 3`).
  """
  build_pe = systolic_pe if pe_fn is None else pe_fn
  mode_s = Stream(SystolicMode.WEIGHT_STATIONARY) if mode is None else mode
  load_s = Stream(False) if load_weights is None else load_weights
  dp_rst_s = Stream(False) if datapath_reset is None else datapath_reset
  if valid_inputs is None:
    mesh_valid: StreamRow = (Stream(True),) * ARRAY_SIZE
  elif isinstance(valid_inputs, Stream):
    mesh_valid = (valid_inputs,) * ARRAY_SIZE
  else:
    mesh_valid = tuple(valid_inputs)
  rst_s = Stream(False) if reset_stream is None else reset_stream

  with reset(rst_s):
    pe_grid: list[list[PEOutputs]] = []
    for i in range(ARRAY_SIZE):
      pe_row: list[PEOutputs] = []
      for j in range(ARRAY_SIZE):
        pe_row.append(
            build_pe(
                row_inputs[i] if j == 0 else pe_row[j - 1].row_out,
                col_inputs[j] if i == 0 else pe_grid[i - 1][j].col_out,
                mode=mode_s,
                load_weights=load_s,
                datapath_reset=dp_rst_s,
                wave_west=mesh_valid[i] if j == 0 else pe_row[j - 1].wave_out,
                ps_in=None if i == 0 else pe_grid[i - 1][j].ps_out,
                valid_in=None if i == 0 else pe_grid[i - 1][j].valid,
                is_top_row=(i == 0),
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
# Software layer (boundary skew/deskew, control, drain, and verification).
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
  """Deskews 4 column streams by `3, 2, 1, 0` local ticks onto `. on valid`."""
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


@psyre_node('sw_job_source')
def software_job_source(
    jobs: Sequence[MatmulJob],
    fetch_job: Stream,
) -> JobSourceOutputs:
  """Host workload producer emitting `MatmulJob`s and reference products.

  Symmetric to `software_drain_and_verify`: normalizes `jobs` and precomputes
  `reference_matmul(lhs, rhs)` in Python, stepping `fetched_job` and
  `fetched_expected` together on `. on fetch_job` (so enclosing
  `with reset(...)` rewinds both cleanly) and gating `expected_matrix` onto
  `. on job_launch` outside the systolic array's own software controller
  (`sw_controller`).
  """
  norm_jobs = [
      MatmulJob(j.mode, _normalize_matrix(j.lhs), _normalize_matrix(j.rhs))
      for j in jobs
  ]
  expected_mats = [reference_matmul(j.lhs, j.rhs) for j in norm_jobs]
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


@psyre_node('feed_skew')
def _serialize_and_skew(
    active_job: Stream,
    active_rhs: Stream,
    step: Stream,
    mode: Stream,
    load_weights: Stream,
    input_valid: Stream,
    active_drive: Stream,
    datapath_reset: Stream,
) -> tuple[StreamRow, StreamRow, StreamRow]:
  """Slices row/column vectors for `step` and applies diagonal `fby` skew."""
  safe_step = ifthenelse(active_drive, step, 0, name='safe_step')
  is_ws = mode == SystolicMode.WEIGHT_STATIONARY
  active_lhs = active_job.__getitem__(_JOB_LHS, name='active_lhs')
  ws_lhs_row = active_lhs.__getitem__(safe_step, name='ws_lhs_row')
  lhs_rows = unpack_stream(active_lhs, ARRAY_SIZE, name='active_lhs_row')
  os_lhs_row = pack_stream(
      tuple(
          lhs_rows[i].__getitem__(safe_step, name=f'os_lhs_{i}')
          for i in range(ARRAY_SIZE)
      ),
      name='os_lhs_row',
  )
  lhs_row = ifthenelse(is_ws, ws_lhs_row, os_lhs_row, name='lhs_row')
  row_vec = ifthenelse(input_valid, lhs_row, _ZERO_ROW, name='row_vec')
  raw_rows = unpack_stream(row_vec, ARRAY_SIZE, name='raw_row')
  col_idx = ifthenelse(
      load_weights, (ARRAY_SIZE - 1) - safe_step, safe_step, name='col_idx'
  )
  col_active = load_weights | (input_valid & ~is_ws)
  rhs_row = active_rhs.__getitem__(col_idx, name='rhs_row')
  col_vec = ifthenelse(col_active, rhs_row, _ZERO_ROW, name='col_vec')
  raw_cols = unpack_stream(col_vec, ARRAY_SIZE, name='raw_col')
  with reset(datapath_reset):
    row_inputs = skew(raw_rows, prefix='row_skew')
    skewed_cols = skew(raw_cols, prefix='col_skew')
    valid_inputs = skew(
        [input_valid] * ARRAY_SIZE,
        pad=Stream(False),
        prefix='valid_skew',
    )
  col_inputs = (
      raw_cols[0],
      *(
          ifthenelse(is_ws, raw_cols[j], skewed_cols[j], name=f'col_in_{j}')
          for j in range(1, ARRAY_SIZE)
      ),
  )
  return row_inputs, col_inputs, valid_inputs


@psyre_node('sw_controller')
def software_controller(
    fetched_job: Stream | Callable[[], Stream],
) -> SoftwareFeedOutputs:
  """Software controller generating scalar feeds and hardware control pins.

  Decoupled from workload construction and reference verification: emits
  `fetch_job` on `.` and consumes `MatmulJob | None` payloads from
  `fetched_job` (on `. on fetch_job`, accepting a zero-arg forward-ref thunk so
  the caller can wire `sw_job_source` cleanly). Shares one sequential `step`
  counter, `entering` pulse, and `active_job` latch outside `sw_ctrl` (keeping
  all four automaton states stateless with only four control outputs), and
  encapsulates mode-dependent row/column indexing (WS reverse weight rows and
  OS transposed `lhs` columns), vector unpacking, and diagonal skew inside
  `feed_skew`.
  """
  is_start = Stream.once(0, name='is_start')
  fetch_job = fby(
      True,
      lambda: ctrl.input_valid & (step == ARRAY_SIZE - 2),
      name='fetch_job',
  )
  fetched_raw = current(
      fetch_job, fetched_job, default=None, name='fetched_raw'
  )
  job_is_valid = is_not(fetched_raw, None, name='job_is_valid')
  fetched_base = ifthenelse(
      job_is_valid, fetched_raw, _EMPTY_JOB, name='fetched_base'
  )

  # Shared phase counter, entry pulse, and job latch outside `sw_ctrl`; keeping
  # every `sw_ctrl` state stateless lets the compiler elide `pnr`, `state_r`,
  # and `state_nr`, and avoids per-state `when`/`merge` wiring.
  step = fby(
      0,
      lambda: ifthenelse(ctrl.phase_exit | advance_job, 0, step + 1),
      name='step',
  )
  step_last = step == ARRAY_SIZE - 1
  active_job_reg = fby(
      _EMPTY_JOB,
      lambda: ifthenelse(advance_job, fetched_base, active_job),
      name='active_job_reg',
  )
  active_job = ifthenelse(
      is_start, fetched_base, active_job_reg, name='active_job'
  )
  fetched_mode = fetched_base.__getitem__(_JOB_MODE, name='fetched_mode')
  active_mode = active_job.__getitem__(_JOB_MODE, name='active_mode')
  fetched_rhs = fetched_base.__getitem__(_JOB_RHS, name='fetched_rhs')
  active_rhs = active_job.__getitem__(_JOB_RHS, name='active_rhs')
  entering = fby(True, lambda: ctrl.phase_exit, name='entering')
  prev_mode = fby(
      SystolicMode.WEIGHT_STATIONARY, lambda: ctrl.mode, name='prev_mode'
  )

  with automaton(init=_SwPhase.IDLE, name='sw_ctrl') as ctrl:
    with state(
        _SwPhase.IDLE,
        unless(
            is_start & (fetched_mode == SystolicMode.WEIGHT_STATIONARY),
            _SwPhase.WS_LOAD,
        ),
        unless(
            is_start & (fetched_mode == SystolicMode.OUTPUT_STATIONARY),
            _SwPhase.FEED,
        ),
    ):
      ctrl.mode = SystolicMode.WEIGHT_STATIONARY
      ctrl.load_weights = False
      ctrl.input_valid = False
      ctrl.phase_exit = True

    with state(_SwPhase.WS_LOAD):
      until(step_last, _SwPhase.FEED)
      ctrl.mode = SystolicMode.WEIGHT_STATIONARY
      ctrl.load_weights = True
      ctrl.input_valid = False
      ctrl.phase_exit = step_last

    with state(_SwPhase.FEED):
      can_pipe = (fetched_mode == active_mode) & (
          (active_mode == SystolicMode.OUTPUT_STATIONARY)
          | (active_rhs == fetched_rhs)
      )
      feed_exit = step_last & ~can_pipe
      until(feed_exit, _SwPhase.DRAIN)
      ctrl.mode = active_mode
      ctrl.load_weights = False
      ctrl.input_valid = True
      ctrl.phase_exit = feed_exit

    with state(_SwPhase.DRAIN):
      drain_done = step == DRAIN_CYCLES - 1
      until(
          drain_done & (active_mode == SystolicMode.WEIGHT_STATIONARY),
          _SwPhase.WS_LOAD,
      )
      until(
          drain_done & (active_mode == SystolicMode.OUTPUT_STATIONARY),
          _SwPhase.FEED,
      )
      until(drain_done, _SwPhase.IDLE)
      ctrl.mode = prev_mode
      ctrl.load_weights = False
      ctrl.input_valid = False
      ctrl.phase_exit = drain_done

  advance_job = ctrl.input_valid & step_last
  active_drive = ctrl.load_weights | ctrl.input_valid
  datapath_reset = entering & active_drive
  datapath_reset.name = 'datapath_reset'
  row_inputs, col_inputs, valid_inputs = _serialize_and_skew(
      active_job,
      active_rhs,
      step,
      ctrl.mode,
      ctrl.load_weights,
      ctrl.input_valid,
      active_drive,
      datapath_reset,
  )

  return SoftwareFeedOutputs(
      control=HardwareControl(
          mode=ctrl.mode,
          load_weights=ctrl.load_weights,
          datapath_reset=datapath_reset,
      ),
      row_inputs=row_inputs,
      col_inputs=col_inputs,
      valid_inputs=valid_inputs,
      fetch_job=fetch_job,
  )


@psyre_node('sw_drain_verify')
def software_drain_and_verify(
    col_outputs: Sequence[Stream],
    output_valid: Stream,
    expected_on_launch: Stream,
    job_launch: Stream,
    *,
    max_in_flight: int = ARRAY_SIZE,
) -> DrainOutputs:
  """Deskews South outputs onto `. on output_valid`, packs, and verifies."""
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
  expected_matrix = buffer(
      expected_on_launch,
      job_launch,
      matrix_ready,
      size=max_in_flight,
      name='expected_fifo',
  )
  return DrainOutputs(
      matrix_ready=matrix_ready,
      actual_matrix=actual_matrix,
      verified=actual_matrix == expected_matrix,
  )


def systolic_system(
    jobs: Sequence[MatmulJob],
    *,
    reset_stream: Stream | None = None,
    pe_fn: Callable[..., PEOutputs] | None = None,
) -> SystemOutputs:
  """Connects `sw_job_source`, `sw_controller`, `systolic_array`, and `sw_drain_verify`."""
  rst_s = Stream(False) if reset_stream is None else reset_stream
  with reset(rst_s):
    sw = software_controller(lambda: source.fetched_job)
    source = software_job_source(jobs, sw.fetch_job)
    hw = systolic_array(
        sw.row_inputs,
        sw.col_inputs,
        mode=sw.control.mode,
        load_weights=sw.control.load_weights,
        datapath_reset=sw.control.datapath_reset,
        valid_inputs=sw.valid_inputs,
        pe_fn=pe_fn,
    )
    drain = software_drain_and_verify(
        hw.col_outputs,
        hw.output_valid,
        source.expected_matrix,
        source.job_launch,
    )
  return SystemOutputs(source=source, sw=sw, hw=hw, drain=drain)
