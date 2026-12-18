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
"""Decoupled HW/SW systolic array in Psyre with WS and OS execution modes.

Models an `ARRAY_SIZE`x`ARRAY_SIZE` systolic array (Kung & Leiserson, 1979;
Kung, 1982) as decoupled hardware, software, and host layers synchronized
solely through static synchronous clocks:

- **Hardware (`systolic_pe`, `systolic_array`)**: operates on registered
  nearest-neighbor scalar wires on wavefront periodic clocks (`delay(i + j)` for
  PE `(i, j)`), inferred directly from each non-corner PE's single coalesced
  1-stage `shift_reg` pipeline link (`pipe_reg`, carrying East/South data,
  control, and on non-bottom rows a coalesced 2-cycle/row `drain_delay` `fby`
  for OS readout and top-down weight-load capture). Each PE holds `acc_reg`
  (`fby`), while `os_clear_reg` (`fby`) is computed once at `pe_0_0` and
  forwarded along the wavefront—with zero `when(delay(1), ...)` glue nodes and
  zero top-level nodes inside `systolic_array/`. Weight loading streams
  top-down (`W[0..N-1]`) triggered by a 1-cycle `load_weights` capture pulse
  traveling South along column 0 at 2 cycles/row and East along every row at
  1 cycle/col (`t = 2i + j`); OS accumulation drains bottom-up
  (`pe_3_j`..`pe_0_j`) without collisions over
  `OS_DRAIN_CYCLES = 3 * (ARRAY_SIZE - 1)` ticks. South outputs `col_outputs[j]`
  and `col_valid[j]` emerge on `delay(ARRAY_SIZE - 1 + j)`, with `output_valid`
  on `delay(DRAIN_CYCLES)` (`DRAIN_CYCLES = 2 * (ARRAY_SIZE - 1)`).
- **Software (`software_controller`, `software_feed`, `software_drain`)**:
  sequences WS/OS jobs on `base` (`software_controller`), serializes matrix
  lanes and authorizes diagonal skew buffer inference onto `delay(i)` /
  `delay(j)` via `auto()` (`software_feed`), and authorizes South-edge deskew
  via `auto()` onto `clock(output_valid)` before packing `ARRAY_SIZE` rows into
  `actual_matrix` on `clock(matrix_ready)` (`software_drain`). Consecutive WS
  jobs with identical `rhs` reuse loaded weights without draining.
- **Host (`host_job_source`, `host_verify`)** and **`systolic_system`**: keeps
  workload delivery (`clock(fetch_job)`), reference-product emission
  (`clock(job_launch)`), and in-graph FIFO verification (`buffer` onto
  `clock(matrix_ready)`) outside the systolic array's own controller.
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
    auto,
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
    shift_reg,
    switch,
    to_bool,
    unpack_stream,
    when,
)
from psyre.periodic_clock import delay
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

ARRAY_SIZE = 4
DRAIN_CYCLES = 2 * (ARRAY_SIZE - 1)
OS_DRAIN_CYCLES = 3 * (ARRAY_SIZE - 1)

Matrix = Sequence[Sequence[float | int]]
MatrixTuple = tuple[tuple[float, ...], ...]
StreamRow = tuple[Stream, ...]


class SystolicMode(enum.Enum):
  """Top-level operating modes of the systolic array (WS / OS)."""

  WS = enum.auto()
  OS = enum.auto()


class _SwPhase(enum.Enum):
  """States of the software controller automaton (`sw_ctrl`)."""

  WS_LOAD = enum.auto()
  FEED = enum.auto()
  DRAIN = enum.auto()
  IDLE = enum.auto()


class HardwareControl(NamedTuple):
  """Broadcast scalar hardware control pins driven by software on `base`."""

  mode: Stream
  load_weights: Stream
  valid: Stream


class PEOutputs(NamedTuple):
  """Output wires of a single systolic Processing Element (PE)."""

  row_out: Stream
  col_out: Stream
  ps_out: Stream
  acc: Stream
  valid: Stream
  mode_out: Stream
  load_east: Stream
  load_south: Stream
  wave_out: Stream
  os_clear_out: Stream


class DrainPayload(NamedTuple):
  """Coalesced 2-cycle/row South readout and weight-capture pulse payload."""

  ps: Stream
  valid: Stream
  load: Stream


class PEPipeline(NamedTuple):
  """Coalesced 1-cycle East/South pipeline bundle registered by `pipe_reg`."""

  row: Stream
  col: Stream
  is_ws: Stream
  wave: Stream
  load_east: Stream
  os_clear: Stream
  drain: DrainPayload


PE_PIPE_SPEC = PEPipeline(
    None, None, None, None, None, None, DrainPayload(None, None, None)
)
EAST_PIPE_SPEC = (None, None, None, None, None, None)


class SystolicOutputs(NamedTuple):
  """Boundary output wires of the hardware systolic array (bottom row)."""

  col_valid: StreamRow
  output_valid: Stream
  col_outputs: StreamRow


class MatmulJob(NamedTuple):
  """High-level matrix-multiplication command issued by software."""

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
  is_ws: Stream
  drive: Stream
  input_valid: Stream
  col_valid: Stream
  fetch_job: Stream


class SoftwareFeedOutputs(NamedTuple):
  """Skewed scalar array inputs plus control metadata from `software_feed`."""

  row_inputs: StreamRow
  col_inputs: StreamRow
  fetched_mode: Stream
  same_rhs: Stream


class DrainOutputs(NamedTuple):
  """Clock-synchronized software deskew and matrix assembly outputs."""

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
  """Validates `ARRAY_SIZE`x`ARRAY_SIZE` shape and converts to float tuples."""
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
  """Computes exact left-to-right float matrix product `mat_a @ mat_b`."""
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


def _drain_cycles(mode: SystolicMode) -> int:
  """Returns drain latency for a finished WS (`2(N-1)`) or OS (`3(N-1)`) job."""
  return DRAIN_CYCLES if mode == SystolicMode.WS else OS_DRAIN_CYCLES


def workload_horizon(jobs: Sequence[MatmulJob]) -> int:
  """Returns the exact hardware cycle count required to finish `jobs`."""
  if not jobs:
    return 0
  total = 0
  prev: MatmulJob | None = None
  for job in jobs:
    if not _can_reuse_state(prev, job):
      if prev is not None:
        total += _drain_cycles(prev.mode)
      if job.mode == SystolicMode.WS:
        total += ARRAY_SIZE
    total += ARRAY_SIZE
    prev = job
  assert prev is not None
  return total + _drain_cycles(prev.mode)


# ---------------------------------------------------------------------------
# Hardware layer (strictly scalar streams on wavefront periodic clocks).
# ---------------------------------------------------------------------------


@psyre_node('systolic_pe')
def systolic_pe(
    row_in: Stream,
    col_in: Stream,
    *,
    mode: Stream | None = None,
    is_ws: Stream | None = None,
    load_weights: Stream | None = None,
    wave_in: Stream | None = None,
    os_clear_in: Stream | None = None,
    ps_in: Stream | None = None,
    valid_in: Stream | None = None,
    is_bottom_row: bool = False,
) -> PEOutputs:
  """Instantiates one registered systolic PE with coalesced pipeline regs."""
  if is_ws is not None:
    is_ws_s = is_ws
  elif mode is not None:
    is_ws_s = is_(mode, SystolicMode.WS, name='is_ws')
  else:
    is_ws_s = Stream(True)
  load_s = Stream(False) if load_weights is None else load_weights
  wave_s = Stream(True) if wave_in is None else wave_in
  os_clear = (
      fby(True, is_ws_s | wave_s, name='os_clear_reg')
      if os_clear_in is None
      else os_clear_in
  )

  acc_curr: Stream
  acc_prev = fby(0.0, lambda: acc_curr, name='acc_reg')
  prod = row_in * ifthenelse(is_ws_s, acc_prev, col_in, name='rhs_mux')
  os_base = ifthenelse(os_clear, 0.0, acc_prev, name='os_base_mux')
  base = ifthenelse(is_ws_s, col_in, os_base, name='base_mux')
  mac_out = base + prod
  acc_curr = ifthenelse(
      is_ws_s,
      ifthenelse(load_s, col_in, acc_prev, name='ws_acc_mux'),
      mac_out,
      name='mode_acc_mux',
  )

  # 2-cycle/row South readout (`drain_delay` fby + `pipe_reg` shift_reg(1)) on
  # non-bottom PEs keeps all inter-PE edges registered while preventing OS
  # readout collisions (rows exit bottom-up on consecutive ticks) and stepping
  # the 1-cycle `load_weights` capture pulse South at 2 cycles/row (`t=2i+j`).
  ps_local = (
      mac_out
      if ps_in is None
      else ifthenelse(wave_s, mac_out, ps_in, name='ps_mux')
  )
  valid_os = wave_s if valid_in is None else (wave_s | valid_in)
  if is_bottom_row:
    ps_out = ps_local
    valid_out = (
        wave_s
        if valid_in is None
        else ifthenelse(is_ws_s, wave_s, valid_os, name='valid_mux')
    )
    pipe = shift_reg(
        pack_stream(
            (row_in, col_in, is_ws_s, wave_s, load_s, os_clear),
            name='pipe_pack',
        ),
        1,
        name='pipe_reg',
    )
    row_out, col_out, mode_out, wave_out, load_east, os_clear_out = (
        unpack_stream(pipe, EAST_PIPE_SPEC, name='pipe_unpack')
    )
    load_south = load_east
  else:
    col_next = ifthenelse(is_ws_s, mac_out, col_in, name='col_mux')
    valid_drain = ifthenelse(is_ws_s, False, valid_os, name='os_valid_gate')
    drain_delay = fby(
        DrainPayload(0.0, False, False),
        pack_stream(
            DrainPayload(ps_local, valid_drain, load_s), name='drain_pack'
        ),
        name='drain_delay',
    )
    pipe = shift_reg(
        pack_stream(
            PEPipeline(
                row_in,
                col_next,
                is_ws_s,
                wave_s,
                load_s,
                os_clear,
                drain_delay,
            ),
            name='pipe_pack',
        ),
        1,
        name='pipe_reg',
    )
    u = unpack_stream(pipe, PE_PIPE_SPEC, name='pipe_unpack')
    row_out, col_out = u.row, u.col
    mode_out, wave_out = u.is_ws, u.wave
    load_east, os_clear_out = u.load_east, u.os_clear
    ps_out, valid_out, load_south = u.drain.ps, u.drain.valid, u.drain.load

  return PEOutputs(
      row_out=row_out,
      col_out=col_out,
      ps_out=ps_out,
      acc=acc_curr,
      valid=valid_out,
      mode_out=mode_out,
      load_east=load_east,
      load_south=load_south,
      wave_out=wave_out,
      os_clear_out=os_clear_out,
  )


@psyre_node('systolic_array')
def systolic_array(
    row_inputs: Sequence[Stream],
    col_inputs: Sequence[Stream],
    *,
    mode: Stream | None = None,
    is_ws: Stream | None = None,
    load_weights: Stream | None = None,
    valid_inputs: Sequence[Stream] | Stream | None = None,
    reset_stream: Stream | None = None,
    pe_fn: Callable[..., PEOutputs] | None = None,
) -> SystolicOutputs:
  """Pure hardware `ARRAY_SIZE`x`ARRAY_SIZE` systolic PE mesh on wavefront clocks.

  PE `(i, j)` runs on `delay(i + j)`, inferred solely from each non-corner PE's
  single coalesced 1-stage `shift_reg` (`pipe_reg`)—with zero `when(delay(1))`
  and zero top-level glue nodes inside `systolic_array/`. West `row_inputs[i]`
  (`delay(i)`), North `col_inputs[j]` (`delay(j)`), scalar `mode`/`is_ws`, a
  1-cycle `load_weights` capture pulse (propagating South along column 0 at
  2 cycles/row and East along every row at 1 cycle/col), and scalar or per-row
  `valid_inputs` feed the mesh. South outputs `col_outputs[j]` and
  `col_valid[j]` emerge on `delay(ARRAY_SIZE - 1 + j)`, with `output_valid` on
  `delay(DRAIN_CYCLES)` (WS rows top-down, OS rows bottom-up). When passing a
  non-constant `reset_stream`, enclose matching upstream/downstream `auto()`
  and `software_drain` scopes in `with reset(reset_stream)`.
  """
  build_pe = systolic_pe if pe_fn is None else pe_fn
  if is_ws is not None:
    is_ws_0 = is_ws
  elif mode is not None:
    is_ws_0 = is_(mode, SystolicMode.WS, name='is_ws')
  else:
    is_ws_0 = Stream(True)
  load_s = Stream(False) if load_weights is None else load_weights
  if valid_inputs is None or isinstance(valid_inputs, Stream):
    mesh_valid: StreamRow | None = None
    corner_valid: Stream | None = (
        Stream(True) if valid_inputs is None else valid_inputs
    )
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
          west_pe = pe_row[j - 1]
          is_ws_in = west_pe.mode_out
          load_in = west_pe.load_east
          wave_in = west_pe.wave_out
          os_clear_in = west_pe.os_clear_out
        elif i == 0:
          is_ws_in = is_ws_0
          load_in = load_s
          wave_in = corner_valid if mesh_valid is None else mesh_valid[0]
          os_clear_in = None
        else:
          north_pe = pe_grid[i - 1][0]
          is_ws_in = north_pe.mode_out
          load_in = north_pe.load_south
          if mesh_valid is None:
            wave_in = north_pe.wave_out
            os_clear_in = north_pe.os_clear_out
          else:
            wave_in = mesh_valid[i]
            os_clear_in = None
        pe_row.append(
            build_pe(
                row_inputs[i] if j == 0 else pe_row[j - 1].row_out,
                col_inputs[j] if i == 0 else pe_grid[i - 1][j].col_out,
                is_ws=is_ws_in,
                load_weights=load_in,
                wave_in=wave_in,
                os_clear_in=os_clear_in,
                ps_in=None if i == 0 else pe_grid[i - 1][j].ps_out,
                valid_in=None if i == 0 else pe_grid[i - 1][j].valid,
                is_bottom_row=(i == ARRAY_SIZE - 1),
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
  # Store `lhs` in step-major order (rows for WS; transposed bottom-up columns
  # for OS so the hardware's bottom-up OS drain emits `C` in standard row order
  # without a reversal mux in `software_drain`).
  norm_jobs = [
      MatmulJob(
          mode,
          tuple(zip(*reversed(lhs))) if mode == SystolicMode.OS else lhs,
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
    drive: Stream | Callable[[], Stream],
    row_valid: Stream | Callable[[], Stream],
    col_valid: Stream | Callable[[], Stream],
) -> SoftwareFeedOutputs:
  """Latches `MatmulJob`s, serializes lanes, and skews array inputs via `auto()`.

  Mode-agnostic data plane: owns matrix latching (`active_job`), the
  mod-`ARRAY_SIZE` `step` counter, row/column slicing, and `auto()` boundary
  skew, exporting scalar `(fetched_mode, same_rhs)` metadata to
  `software_controller`.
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
  # `to_bool` proves boolean type so `sw_ctrl` demotes `state_ns` to `switch`.
  same_rhs = to_bool(active_rhs == fetched_rhs, name='same_rhs')

  lhs_row = active_lhs.__getitem__(step, name='lhs_row')
  row_vec = ifthenelse(row_valid, lhs_row, _ZERO_ROW, name='row_vec')
  raw_rows = unpack_stream(row_vec, ARRAY_SIZE, name='raw_row')
  rhs_row = active_rhs.__getitem__(step, name='rhs_row')
  col_vec = ifthenelse(col_valid, rhs_row, _ZERO_ROW, name='col_vec')
  raw_cols = unpack_stream(col_vec, ARRAY_SIZE, name='raw_col')
  row_inputs = auto(raw_rows, name='row_skew')
  col_inputs = auto(raw_cols, name='col_skew')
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
  from `software_feed` and drives `HardwareControl(mode, load_weights, valid)`,
  feed enables (`drive`, `input_valid`, `col_valid`), decoded `is_ws`, and
  `fetch_job`.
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
  # combinational counter-reset loop and doubles as the `mode` and weight-load
  # capture strobe.
  prev_mode = fby(SystolicMode.WS, lambda: mode, name='prev_mode')
  step_start = fby(True, lambda: step_reset, name='step_start')
  with reset(step_start):
    step = counter(0, name='step')
  step_last = step == ARRAY_SIZE - 1
  prev_is_ws = is_(prev_mode, SystolicMode.WS)
  drain_limit = ifthenelse(
      prev_is_ws,
      DRAIN_CYCLES - 1,
      OS_DRAIN_CYCLES - 1,
  )
  drain_done = step == drain_limit
  # At `step_last`, `fetched_mode` already holds the prefetched next job while
  # `prev_mode` still holds the currently running job's mode. Computing
  # `can_pipe` on `base` keeps every automaton state body free of `when`s.
  can_pipe = is_(fetched_mode, prev_mode) & ifthenelse(
      prev_is_ws, same_rhs, True
  )

  with automaton(init=_SwPhase.IDLE, name='sw_ctrl') as ctrl:
    with state(_SwPhase.IDLE, unless(is_start, launch_phase)):
      pass

    with state(_SwPhase.WS_LOAD):
      until(step_last, _SwPhase.FEED)

    with state(_SwPhase.FEED):
      until(step_last & ~can_pipe, _SwPhase.DRAIN)

    with state(_SwPhase.DRAIN):
      until(drain_done, launch_phase)

  phase = ctrl.state
  ws_load = phase == _SwPhase.WS_LOAD
  ws_load.name = 'ws_load'
  input_valid = phase == _SwPhase.FEED
  input_valid.name = 'input_valid'
  drive = ws_load | input_valid
  drive.name = 'drive'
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
      drive & step_start,
      fetched_mode,
      prev_mode,
      name='mode',
  )
  is_ws = is_(mode, SystolicMode.WS, name='is_ws')
  col_valid = ifthenelse(is_ws, ws_load, input_valid, name='col_valid')
  hw_load = ws_load & step_start
  hw_load.name = 'load_weights'
  hw_valid = ifthenelse(
      is_ws,
      input_valid,
      input_valid & step_last,
      name='hw_valid',
  )
  return SoftwareControlOutputs(
      control=HardwareControl(
          mode=mode, load_weights=hw_load, valid=hw_valid
      ),
      is_ws=is_ws,
      drive=drive,
      input_valid=input_valid,
      col_valid=col_valid,
      fetch_job=fetch_job,
  )


@psyre_node('software_drain')
def software_drain(
    col_outputs: Sequence[Stream],
    output_valid: Stream,
) -> DrainOutputs:
  """Deskews South outputs via `auto()` and packs output matrices."""
  raw_row = pack_stream(
      auto(tuple(col_outputs), name='deskew_out'), name='pack_row'
  )
  cur_row = when(output_valid, raw_row, name='deskew_valid')
  sub_rst = when(output_valid, Stream(False), name='drain_sub_rst')
  with reset(sub_rst):
    row_idx = counter(mod_val=ARRAY_SIZE, name='out_row_idx')
    rows = [cur_row]
    for k in range(ARRAY_SIZE - 2, -1, -1):
      rows.append(fby(_ZERO_ROW, rows[-1], name=f'row_buf_{k}'))

  packed_mat = pack_stream(tuple(reversed(rows)), name='pack_matrix')
  is_last_row = row_idx == ARRAY_SIZE - 1
  valid_clk = delay(DRAIN_CYCLES)

  def to_base(s: Stream, default: Stream, name: str = '') -> Stream:
    return merge(
        valid_clk, merge(output_valid, s, default), default, name=name
    )

  matrix_ready = to_base(is_last_row, Stream(False), name='matrix_ready')
  actual_matrix = when(
      matrix_ready,
      to_base(packed_mat, Stream(_ZERO_MAT), name='packed_base'),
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
        lambda: ctrl.drive,
        lambda: ctrl.input_valid,
        lambda: ctrl.col_valid,
    )
    # Pure scalar software controller.
    ctrl = software_controller(feed.fetched_mode, feed.same_rhs)
    # Hardware PE array.
    hw = systolic_array(
        feed.row_inputs,
        feed.col_inputs,
        is_ws=ctrl.is_ws,
        load_weights=ctrl.control.load_weights,
        valid_inputs=ctrl.control.valid,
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
