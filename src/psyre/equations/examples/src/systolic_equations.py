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
    is_,
    pack_stream,
    psyre_node,
    shift_reg,
    unpack_stream,
)
from psyre.equations import psyre_equations
from psyre.stream import Stream

try:
  from examples.src import systolic as _systolic
  from examples.src.systolic import (
      ARRAY_SIZE,
      DRAIN_CYCLES,
      DrainOutputs,
      DrainPayload,
      EAST_PIPE_SPEC,
      HardwareControl,
      JobSourceOutputs,
      MatmulJob,
      Matrix,
      MatrixTuple,
      OS_DRAIN_CYCLES,
      PEOutputs,
      PEPipeline,
      PE_PIPE_SPEC,
      SoftwareControlOutputs,
      SoftwareFeedOutputs,
      StreamRow,
      SystemOutputs,
      SystolicMode,
      SystolicOutputs,
      host_job_source,
      host_verify,
      reference_matmul,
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
    'DrainPayload',
    'EAST_PIPE_SPEC',
    'HardwareControl',
    'JobSourceOutputs',
    'MatmulJob',
    'Matrix',
    'MatrixTuple',
    'OS_DRAIN_CYCLES',
    'PEOutputs',
    'PEPipeline',
    'PE_PIPE_SPEC',
    'SoftwareControlOutputs',
    'SoftwareFeedOutputs',
    'StreamRow',
    'SystemOutputs',
    'SystolicMode',
    'SystolicOutputs',
    'host_job_source',
    'host_verify',
    'reference_matmul',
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
  with psyre_equations() as eq:

    class _:
      """PE local MAC datapath and coalesced registered inter-PE links."""

      os_clear = (
          fby(True, is_ws_s | wave_s, name='os_clear_reg')
          if os_clear_in is None
          else os_clear_in
      )

      # pylint: disable-next=undefined-variable,used-before-assignment
      acc_reg = fby(0.0, acc_curr)  # pyrefly: ignore[unknown-name]
      prod = row_in * ifthenelse(is_ws_s, acc_reg, col_in)
      os_base = ifthenelse(os_clear, 0.0, acc_reg)
      base = ifthenelse(is_ws_s, col_in, os_base)
      mac_out = base + prod
      acc_curr = ifthenelse(
          is_ws_s,
          ifthenelse(load_s, col_in, acc_reg),
          mac_out,
          name='mode_acc_mux',
      )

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
        u = unpack_stream(pipe, EAST_PIPE_SPEC, name='pipe_unpack')
        __output__ = PEOutputs(
            row_out=u[0],
            col_out=u[1],
            ps_out=ps_out,
            acc=acc_curr,
            valid=valid_out,
            mode_out=u[2],
            load_east=u[4],
            load_south=u[4],
            wave_out=u[3],
            os_clear_out=u[5],
        )
      else:
        col_next = ifthenelse(is_ws_s, mac_out, col_in, name='col_mux')
        valid_drain = ifthenelse(
            is_ws_s, False, valid_os, name='os_valid_gate'
        )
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
        __output__ = PEOutputs(
            row_out=u.row,
            col_out=u.col,
            ps_out=u.drain.ps,
            acc=acc_curr,
            valid=u.drain.valid,
            mode_out=u.is_ws,
            load_east=u.load_east,
            load_south=u.drain.load,
            wave_out=u.wave,
            os_clear_out=u.os_clear,
        )

  return eq.output


def systolic_array(
    row_inputs: Sequence[Stream],
    col_inputs: Sequence[Stream],
    *,
    mode: Stream | None = None,
    is_ws: Stream | None = None,
    load_weights: Stream | None = None,
    valid_inputs: Sequence[Stream] | Stream | None = None,
    reset_stream: Stream | None = None,
) -> SystolicOutputs:
  """Builds the hardware systolic array using `psyre_equations` PEs."""
  return _systolic.systolic_array(
      row_inputs,
      col_inputs,
      mode=mode,
      is_ws=is_ws,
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
