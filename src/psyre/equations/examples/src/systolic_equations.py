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
"""4x4 systolic array in Psyre via `psyre_equations` (experimental).

Note: Everything under `psyre/equations/` is experimental; APIs and internals
may change without notice. Replicates `examples/src/systolic.py` without
explicit `lambda:` thunks in `systolic_pe`, reusing the decoupled hardware
wrapper and clock-synchronized software layer from `examples/src/systolic.py`.
Stage-1 `@psyre_node` signatures (`check_clocks(g).format_node_signatures()`)
match `examples/src/systolic.py` verbatim across all 6 top-level scopes and all
16 `systolic_array/pe_r_c [systolic_pe]` cells.
"""

from collections.abc import Sequence

# pylint: disable=g-import-not-at-top,g-importing-member,g-multiple-import
from psyre.common import (
    fby,
    ifthenelse,
    psyre_node,
)
from psyre.equations import psyre_equations
from psyre.stream import Stream

try:
  from examples.src import systolic as _systolic
  from examples.src.systolic import (
      ARRAY_SIZE,
      DRAIN_CYCLES,
      DrainOutputs,
      HardwareControl,
      JobSourceOutputs,
      MatmulJob,
      Matrix,
      MatrixTuple,
      PEOutputs,
      SoftwareControlOutputs,
      SoftwareFeedOutputs,
      StreamRow,
      SystemOutputs,
      SystolicMode,
      SystolicOutputs,
      delay_padded,
      deskew,
      host_job_source,
      host_verify,
      reference_matmul,
      skew,
      software_controller,
      software_drain,
      software_feed,
      workload_horizon,
  )
except ModuleNotFoundError as _err:
  if _err.name and (
      _err.name == 'examples' or _err.name.startswith('examples.')
  ):
    raise ImportError(
        'psyre.equations.examples requires the repository `examples` package '
        'on sys.path (e.g. an editable install or source checkout).'
    ) from _err
  raise

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import

__all__ = (
    'ARRAY_SIZE',
    'DRAIN_CYCLES',
    'DrainOutputs',
    'HardwareControl',
    'JobSourceOutputs',
    'MatmulJob',
    'Matrix',
    'MatrixTuple',
    'PEOutputs',
    'SoftwareControlOutputs',
    'SoftwareFeedOutputs',
    'StreamRow',
    'SystemOutputs',
    'SystolicMode',
    'SystolicOutputs',
    'delay_padded',
    'deskew',
    'host_job_source',
    'host_verify',
    'reference_matmul',
    'skew',
    'software_controller',
    'software_drain',
    'software_feed',
    'systolic_array',
    'systolic_pe',
    'systolic_system',
    'workload_horizon',
)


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
  with psyre_equations() as eq:

    class _:
      """PE local phase counter and MAC datapath equations."""

      is_ws = mode_s == SystolicMode.WS
      wave_in = ww_s & wn_s
      ws_active = ifthenelse(load_s, False, wave_in)

      # pylint: disable-next=undefined-variable,used-before-assignment
      phase_reg = fby(0, next_phase)  # pyrefly: ignore[unknown-name]
      wave_out = phase_reg != 0
      os_start_next = ifthenelse(wave_in, ARRAY_SIZE - 1, 0)
      os_next = ifthenelse(wave_out, phase_reg - 1, os_start_next)
      ws_next = 0 if is_right_col else ifthenelse(ws_active, 1, 0)
      next_phase = ifthenelse(is_ws, ws_next, os_next)

      pe_valid = ifthenelse(is_ws, ws_active, phase_reg == 1)

      # pylint: disable-next=undefined-variable,used-before-assignment
      acc_reg = fby(0.0, acc_curr)  # pyrefly: ignore[unknown-name]
      row_reg = fby(0.0, row_in)
      prod = row_in * ifthenelse(is_ws, acc_reg, col_in)
      os_base = ifthenelse(wave_out, acc_reg, 0.0)
      base = ifthenelse(is_ws, 0.0 if is_top_row else col_in, os_base)
      mac_out = base + prod
      acc_curr = ifthenelse(
          is_ws,
          ifthenelse(load_s, col_in, acc_reg),
          mac_out,
          name='mode_acc_mux',
      )
      col_reg = fby(
          0.0,
          ifthenelse(is_ws, ifthenelse(load_s, col_in, mac_out), col_in),
      )

      ps_out = (
          mac_out
          if ps_in is None
          else ifthenelse(pe_valid, mac_out, ps_in, name='ps_mux')
      )
      out_valid = (
          pe_valid
          if valid_in is None
          else ifthenelse(is_ws, pe_valid, pe_valid | valid_in)
      )

      __output__ = PEOutputs(
          row_out=row_reg,
          col_out=col_reg,
          ps_out=ps_out,
          acc=acc_curr,
          phase=phase_reg,
          valid=out_valid,
          wave_out=wave_out,
      )

  return eq.output


def systolic_array(
    row_inputs: Sequence[Stream],
    col_inputs: Sequence[Stream],
    *,
    mode: Stream | None = None,
    load_weights: Stream | None = None,
    valid_inputs: Sequence[Stream] | Stream | None = None,
    reset_stream: Stream | None = None,
) -> SystolicOutputs:
  """Builds the 4x4 hardware systolic array using `psyre_equations` PEs."""
  return _systolic.systolic_array(
      row_inputs,
      col_inputs,
      mode=mode,
      load_weights=load_weights,
      valid_inputs=valid_inputs,
      reset_stream=reset_stream,
      pe_fn=systolic_pe,
  )


def systolic_system(
    jobs: Sequence[MatmulJob],
    *,
    reset_stream: Stream | None = None,
) -> SystemOutputs:
  """Builds the clock-synchronized SW + HW system with `psyre_equations` PEs."""
  return _systolic.systolic_system(
      jobs,
      reset_stream=reset_stream,
      pe_fn=systolic_pe,
  )
