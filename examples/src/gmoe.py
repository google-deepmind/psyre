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
"""Sparsely-gated Mixture of Experts (GMoE) with looped RNN and RTRL AD.

Implements sparse top-2 routing (Shazeer et al., ICLR '17, arXiv:1701.06538) on
dynamic subclocks (Potop-Butucaru, Cohen, Plotkin & Pompougnac, 2023,
arXiv:2311.16977) with hierarchical training/inference mode automata (Colaço,
Pagano & Pouzet, EMSOFT '05):
1. The fixed-gate Mixture of Experts demo from arXiv:2311.16977 (Fig. 12 &
   §4.4).
2. A chained GMoE whose 3 dynamically dispatched experts each run a single
   self-referential `fby` RNN cell followed by a ReLU perceptron across all
   `DIMENSION` ticks of a pass. Parameters, RTRL states, and gradients travel as
   packed `NamedTuple` payloads on single `Stream`s, keeping the Stage-1 graph
   compact with zero `post` lookahead and running identically
   under `Semantics.SYNC` and `Semantics.KAHN` (up to `Absent` elision):
   - Forward inference has a **1-pass** (`DIMENSION`-tick) latency: pass `p`
     accumulates gate logits; pass `p + 1` latches those logits, dispatches the
     top-2 experts on delayed input `x_1`, and emits the prediction at tick
     `DIMENSION - 1` (pass 0 is a silent warm-up pass with all experts
     `Absent`).
   - Gradient computation and parameter updates add **1 more pass** (**2-pass**
     total latency): pass `p + 1` accumulates exact forward-mode RTRL
     sensitivities alongside the expert forward pass; pass `p + 2` latches the
     pass-end adjoints, forms exact parameter gradients against `x_2` and
     `h_2`, and applies the SGD step.
3. A hierarchical mode automaton (`Mode.INFERENCE` <-> `Mode.TRAINING`) sharing
   a single chained GMoE core across both modes.

Stage-1 `@psyre_node` clock signatures (via
`check_clocks(g).format_node_signatures()`):

```text
# 1. Fixed-gate demo (`mixture_of_experts_demo`):
@psyre_node gating_network [fixed_gating_network](x: ?a) -> (
  g1: ?b, g2: ?c, g3: ?d,
)
@psyre_node expert1 [demo_expert1](x_sub: clock(c1)) -> (o1: clock(c1))
@psyre_node expert2 [demo_expert2](x_sub: clock(c2)) -> (o2: clock(c2))
@psyre_node expert3 [demo_expert3](x_sub: clock(c3)) -> (o3: clock(c3))

# 2. Hierarchical mode-switching (`hierarchical_model(..., switch_mode=...)`):
@psyre_node gmoe_core [_shared_gmoe_step](
  top.run: base, top.x: base, top.y: base, cur_params: base,
) -> (loss: base, updated: base)
@psyre_node gmoe_core/pass_gating_network(
  x: base, params: base, rst: clock(top/run), valid_fwd: clock(top/run),
) [reset: gmoe_core/when#...: clock(top/run)] -> (gates: clock(top/run))
@psyre_node gmoe_core/expert{k}/rnn_perceptron_rtrl(
  x: clock(top/run) >> clock(c{k}), params: clock(top/run) >> clock(c{k}),
) [reset: gmoe_core/when#...: clock(top/run),
   gmoe_core/rst_e{k}: clock(top/run) >> clock(c{k})]
  -> (out: clock(top/run) >> clock(c{k}))
@psyre_node gmoe_core/grad_pass_gating_network(
  x_delayed: clock(top/run), gates: clock(top/run),
  dg: clock(top/run), rst: clock(top/run),
) [reset: gmoe_core/when#...: clock(top/run)] -> (out: clock(top/run))
```
"""

from collections.abc import Callable, Sequence
import dataclasses
import enum
from typing import Any, NamedTuple

# pylint: disable=g-importing-member,g-multiple-import
from psyre.automaton import (
    automaton,
    state,
    until,
)
from psyre.common import (
    counter,
    current,
    fby,
    ifthenelse,
    is_namedtuple,
    merge,
    morph,
    pack_stream,
    prefix_sum,
    psyre_node,
    push_prefix,
    reset,
    switch,
    when,
)
from psyre.match import (
    case,
    last,
    match,
)
from psyre.math import (
    axpy,
    grad_top2_softmax,
    random_stream,
    sumprod,
    tanh,
    top2_softmax,
)
from psyre.static_stream import (
    StaticWord,
    word_concat,
    repeat,
)
from psyre.stream import Stream
from psyre.trace import present_values

# pylint: enable=g-importing-member,g-multiple-import

DIMENSION = 5
NUM_EXPERTS = 3
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_MAX_STEPS = 3


class Mode(enum.Enum):
  """High-level mutually exclusive operating modes of the model machine."""

  INFERENCE = enum.auto()
  TRAINING = enum.auto()


class InferenceState(enum.Enum):
  """States of the nested inference-mode state machine."""

  INIT = enum.auto()
  EVAL = enum.auto()


class TrainingState(enum.Enum):
  """States of the nested training-mode state machine."""

  INIT_RANDOM = enum.auto()
  INIT_LOAD = enum.auto()
  GRAD_DESCENT = enum.auto()


@dataclasses.dataclass(frozen=True)
class HyperParams:
  """Training hyperparameters for the chained GMoE-RNN model."""

  lr: float = DEFAULT_LEARNING_RATE
  max_steps: int = DEFAULT_MAX_STEPS
  holdout_index: int = 0

  def __post_init__(self) -> None:
    if self.max_steps < 1:
      raise ValueError(f'max_steps must be >= 1, got {self.max_steps}.')


def triple[T](fn: Callable[[int], T]) -> tuple[T, T, T]:
  """Evaluates `fn(k)` for expert indices `0, 1, 2` as a typed 3-tuple."""
  return (fn(0), fn(1), fn(2))


def map_fields(tree: Any, fn: Callable[..., Any], *others: Any) -> Any:
  """Applies `fn` field-wise across a NamedTuple `tree` and parallel trees."""
  return type(tree)(*(fn(*col) for col in zip(tree, *others)))


def tree_map(fn: Callable[..., Any], *trees: Any) -> Any:
  """Recursively maps `fn` across leaves of parallel `NamedTuple`/tuple trees."""
  first = trees[0]
  if isinstance(first, tuple):
    items = tuple(tree_map(fn, *col) for col in zip(*trees))
    return type(first)(*items) if is_namedtuple(first) else items
  return fn(*trees)


def sample_stream(cond: Stream, stream: Stream, *, name: str = '') -> Stream:
  """Downsamples `stream` onto `cond`, skipping 1-periodic static constants."""
  if stream.is_one_periodic:
    return stream
  return when(cond, stream, name=name) if name else when(cond, stream)


def delay_pass(
    source: Any, init: Any = 0.0, *, dimension: int = DIMENSION
) -> Stream:
  """Delays defined values of `source` by one pass at automaton scope."""
  return last(source, init=init, n=dimension)


class RnnParams[T](NamedTuple):
  """Parameters `(wxh, whh, bh)` of the 1-layer recurrent neural network."""

  wxh: T
  whh: T
  bh: T

  @classmethod
  def build[U](cls, fn: Callable[[], U]) -> 'RnnParams[U]':
    """Constructs `RnnParams` by evaluating `fn()` for each field."""
    return cls(wxh=fn(), whh=fn(), bh=fn())

  def map[U](
      self, fn: Callable[..., U], *others: 'RnnParams[Any]'
  ) -> 'RnnParams[U]':
    """Applies `fn` field-wise across `self` and any parallel `RnnParams`."""
    return map_fields(self, fn, *others)


class PerceptronParams[T](NamedTuple):
  """Parameters `(wxh, bh)` of the perceptron readout layer."""

  wxh: T
  bh: T

  @classmethod
  def build[U](cls, fn: Callable[[], U]) -> 'PerceptronParams[U]':
    """Constructs `PerceptronParams` by evaluating `fn()` per field."""
    return cls(wxh=fn(), bh=fn())

  def map[U](
      self, fn: Callable[..., U], *others: 'PerceptronParams[Any]'
  ) -> 'PerceptronParams[U]':
    """Applies `fn` field-wise across `self` and parallel `PerceptronParams`."""
    return map_fields(self, fn, *others)


class ModelParams[RnnT, PerT](NamedTuple):
  """Composite parameters bundling the RNN and perceptron readout layers."""

  rnn: RnnParams[RnnT]
  per: PerceptronParams[PerT]


ParamValues = ModelParams[float, list[float]]
ParamFrame = ModelParams[float, float]

_PARAM_LABELS = ModelParams(
    rnn=RnnParams(wxh='rnn.wxh', whh='rnn.whh', bh='rnn.bh'),
    per=PerceptronParams(wxh='per.wxh', bh='per.bh'),
)


class GateParams[T](NamedTuple):
  """Parameters `(w, b)` for a 3-expert linear sparse gating network."""

  w: tuple[T, T, T]
  b: tuple[T, T, T]


class GmoeParams[GateT, ExpT](NamedTuple):
  """Composite parameters bundling gate parameters and 3 expert parameter sets."""

  gate: GateParams[GateT]
  experts: tuple[ExpT, ExpT, ExpT]


ChainedGmoeParamValues = GmoeParams[Any, ParamValues]
ChainedGmoeParamFrame = GmoeParams[float, ParamFrame]

_ZERO_RNN = RnnParams(0.0, 0.0, 0.0)
_ZERO_PARAM_FRAME: ParamFrame = ModelParams(
    rnn=_ZERO_RNN, per=PerceptronParams(0.0, 0.0)
)
_ZERO_CHAINED_PARAMS: ChainedGmoeParamFrame = GmoeParams(
    gate=GateParams(w=(0.0, 0.0, 0.0), b=(0.0, 0.0, 0.0)),
    experts=(_ZERO_PARAM_FRAME, _ZERO_PARAM_FRAME, _ZERO_PARAM_FRAME),
)
_ZERO_TRIPLE = (0.0, 0.0, 0.0)
_ZERO_EXPERT_ADJ = (0.0, 0.0, _ZERO_RNN)


def zero_chained_params() -> ChainedGmoeParamFrame:
  """Returns an all-zero per-tick `ChainedGmoeParamFrame` constant."""
  return _ZERO_CHAINED_PARAMS


class LabeledStream(NamedTuple):
  """Single dataset example represented as input and target Streams."""

  x: Stream
  y: Stream


class RnnPerceptronRtrl(NamedTuple):
  """Per-tick forward state and RTRL sensitivities of one RNN + perceptron."""

  y_pred: float
  z: float
  h: float
  dz_drnn: RnnParams[float]
  sh: RnnParams[float] = _ZERO_RNN


_ZERO_RTRL = RnnPerceptronRtrl(0.0, 0.0, 0.0, _ZERO_RNN, _ZERO_RNN)


def zero_rtrl_state() -> RnnPerceptronRtrl:
  """Returns an all-zero `RnnPerceptronRtrl` initial state constant."""
  return _ZERO_RTRL


class GmoeForwardOutput(NamedTuple):
  """Output streams of a sparsely-gated MoE forward pass."""

  o: Stream
  gates: Stream
  conds: tuple[Stream, Stream, Stream]
  expert_outputs: tuple[Stream, Stream, Stream]


class GmoeGradOutput(NamedTuple):
  """Output streams of a sparsely-gated MoE forward + RTRL AD pass."""

  o: Stream
  loss: Stream
  grads: Stream
  gates: Stream
  conds: tuple[Stream, Stream, Stream]
  expert_outputs: tuple[Stream, Stream, Stream]


class GmoeTrainingOutput(NamedTuple):
  """Output streams of a sparsely-gated MoE training circuit."""

  params: Stream
  loss: Stream
  gates: Stream
  conds: tuple[Stream, Stream, Stream]
  expert_outputs: tuple[Stream, Stream, Stream]


class TrainingOutput(NamedTuple):
  """Output streams of `training_machine`."""

  params: Stream
  train_loss: Stream


class HierarchicalOutput(NamedTuple):
  """Output streams of `hierarchical_model`."""

  mode: Stream
  params: Stream | None
  train_loss: Stream | None
  eval_loss: Stream | None


def pass_final(dimension: int = DIMENSION) -> Stream:
  """Emits `True` on the final coordinate (`dimension - 1`) of a pass."""
  return Stream.once(dimension - 1)


def pass_reset_word(dimension: int = DIMENSION) -> StaticWord:
  """Returns the periodic `dimension`-cycle pass-start reset pattern."""
  return StaticWord(True) + repeat(False, dimension - 1)


def pass_end_word(dimension: int = DIMENSION) -> StaticWord:
  """Returns the periodic `dimension`-cycle pass-end pulse pattern."""
  return repeat(False, dimension - 1) + True


def pass_coords(
    dimension: int,
    in_pass: Stream | None = None,
    pass_reset: Stream | None = None,
    pass_end: Stream | None = None,
) -> tuple[Stream, Stream]:
  """Returns `(rst, pass_end)` pulse streams for a `dimension`-tick pass."""
  _validate_dimension(dimension)
  if pass_reset is not None and pass_end is not None:
    return pass_reset, pass_end
  pos = counter() % dimension if in_pass is None else in_pass
  rst = (pos == 0) if pass_reset is None else pass_reset
  end = (pos == (dimension - 1)) if pass_end is None else pass_end
  return rst, end


def hold_from_prev_pass(
    val: Stream, rst: Stream, *, default: Any = 0.0
) -> Stream:
  """Latches `val` from tick `D - 1` of the previous pass across the next."""
  return current(rst, fby(default, val), default=default)


def _field(stream: Stream, idx: int, name: str) -> Stream:
  """Named tuple/NamedTuple element projection on a packed `Stream`."""
  return stream.__getitem__(idx, name=name)


def dispatch_conds(
    gates: Stream | tuple[Stream, Stream, Stream],
) -> tuple[Stream, Stream, Stream]:
  """Computes named boolean dispatch clocks `c_k = (g_k != 0.0)`."""

  def make_cond(k: int) -> Stream:
    g_k = (
        _field(gates, k, f'g{k + 1}')
        if isinstance(gates, Stream)
        else gates[k]
    )
    c_k = g_k != 0.0
    c_k.name = f'c{k + 1}'
    return c_k

  return triple(make_cond)


def combine_experts(
    gates: Stream | tuple[Stream, Stream, Stream],
    conds: tuple[Stream, Stream, Stream],
    expert_outputs: tuple[Stream, Stream, Stream],
) -> tuple[Stream, tuple[Stream, Stream, Stream]]:
  """Merges subclock expert outputs back to base clock and forms gated sum."""
  merged_os = triple(
      lambda k: merge(conds[k], expert_outputs[k], 0.0, name=f'm{k + 1}')
  )
  o = sumprod(gates, merged_os)
  o.name = 'o'
  return o, merged_os


def relu(v: Any) -> Stream:
  """Pointwise rectified linear unit over a Stream, LazyThunk, or scalar."""
  return Stream.max(v, 0.0)


def loss(y_pred: Any, y_true: Any) -> Stream:
  """Computes pointwise squared error between `y_pred` and `y_true`."""
  return (y_pred - y_true) ** 2


def _masked_grad_loss(
    y_pred: Any, y_true: Any, active: Stream
) -> tuple[Stream, Stream]:
  err = y_pred - y_true
  return err * err, ifthenelse(active, 2.0 * err, 0.0)


# ---------------------------------------------------------------------------
# Parameter validation, extraction, and dataset stream helpers
# ---------------------------------------------------------------------------


def to_param_float(raw_value: Any, field_name: str) -> float:
  """Converts a non-bool numeric parameter value to float."""
  if isinstance(raw_value, bool):
    raise TypeError(
        f'Parameter {field_name!r} must be numeric, not bool ({raw_value!r}).'
    )
  return float(raw_value)


def _validate_dimension(dimension: int) -> None:
  """Validates a pass dimension is a positive integer."""
  if isinstance(dimension, bool) or not isinstance(dimension, int):
    raise TypeError(
        f'dimension must be an int >= 1, got {type(dimension).__name__}.'
    )
  if dimension < 1:
    raise ValueError(f'dimension must be >= 1, got {dimension}.')


def _normalize_param_values(
    raw_value: Any,
    field_name: str,
    *,
    label: str,
    expected: str,
) -> list[float]:
  """Validates a raw parameter entry and returns normalized float value(s)."""
  if isinstance(raw_value, bool):
    raise TypeError(f'{label} {field_name!r} must be numeric, not bool.')
  if isinstance(raw_value, (int, float)):
    return [float(raw_value)]
  if isinstance(raw_value, (str, bytes, bytearray)):
    raise TypeError(
        f'{label} {field_name!r} must be {expected}, not '
        f'{type(raw_value).__name__}.'
    )
  return [to_param_float(item, field_name) for item in raw_value]


def normalize_param_scalar(raw_value: Any, field_name: str) -> float:
  """Normalizes a shared scalar parameter entry (float or length-1 sequence)."""
  values = _normalize_param_values(
      raw_value, field_name, label='Shared parameter', expected='numeric'
  )
  if len(values) != 1:
    raise ValueError(
        f'Shared parameter {field_name!r} has length {len(values)}, expected '
        'a scalar or length-1 sequence.'
    )
  return values[0]


def normalize_param_vector(
    raw_value: Any,
    field_name: str,
    *,
    dimension: int = DIMENSION,
) -> list[float]:
  """Normalizes a scalar or sequence parameter entry to a pass-length vector."""
  _validate_dimension(dimension)
  values = _normalize_param_values(
      raw_value,
      field_name,
      label='Parameter',
      expected='numeric or a sequence of numbers',
  )
  if len(values) == 1:
    return values * dimension
  if len(values) != dimension:
    raise ValueError(
        f'Parameter {field_name!r} has length {len(values)}, expected 1 or '
        f'{dimension}.'
    )
  return values


def normalize_params(
    params: ModelParams[Any, Any],
    *,
    dimension: int = DIMENSION,
) -> ParamValues:
  """Validates and normalizes expert `ModelParams` into `ParamValues`."""
  _validate_dimension(dimension)
  return ModelParams(
      rnn=params.rnn.map(normalize_param_scalar, _PARAM_LABELS.rnn),
      per=params.per.map(
          lambda val, lbl: normalize_param_vector(
              val, lbl, dimension=dimension
          ),
          _PARAM_LABELS.per,
      ),
  )


def normalize_chained_params(
    params: GmoeParams[Any, ModelParams[Any, Any]],
    *,
    dimension: int = DIMENSION,
) -> ChainedGmoeParamValues:
  """Validates and normalizes chained GMoE-RNN parameters."""
  _validate_dimension(dimension)
  return GmoeParams(
      gate=GateParams(
          w=triple(
              lambda k: normalize_param_vector(
                  params.gate.w[k], f'gate.w[{k}]', dimension=dimension
              )
          ),
          b=triple(
              lambda k: normalize_param_scalar(
                  params.gate.b[k], f'gate.b[{k}]'
              )
          ),
      ),
      experts=triple(
          lambda k: normalize_params(params.experts[k], dimension=dimension)
      ),
  )


def _trailing_frames(
    trace: Sequence[Any], label: str, dimension: int
) -> list[Any]:
  """Returns the trailing `dimension` present payload frames from `trace`."""
  _validate_dimension(dimension)
  present = list(present_values(trace))
  if len(present) < dimension:
    raise ValueError(
        f'Trace {label!r} has {len(present)} present values, expected at least '
        f'{dimension}.'
    )
  return present[-dimension:]


def _const_window_scalar(values: Sequence[float], label: str) -> float:
  """Validates that a pass window of shared scalars is constant."""
  floats = [float(v) for v in values]
  if any(v != floats[0] for v in floats):
    raise ValueError(
        f'Shared parameter {label!r} is not constant across pass: {floats!r}.'
    )
  return floats[-1]


def extract_params(
    trace: Sequence[Any],
    *,
    dimension: int = DIMENSION,
    prefix: str = '',
) -> ParamValues:
  """Extracts the trailing full pass of `ParamFrame`s from a packed trace."""
  window = _trailing_frames(trace, prefix or 'params', dimension)
  return ModelParams(
      rnn=RnnParams(
          wxh=_const_window_scalar(
              [f.rnn.wxh for f in window], f'{prefix}rnn.wxh'
          ),
          whh=_const_window_scalar(
              [f.rnn.whh for f in window], f'{prefix}rnn.whh'
          ),
          bh=_const_window_scalar(
              [f.rnn.bh for f in window], f'{prefix}rnn.bh'
          ),
      ),
      per=PerceptronParams(
          wxh=[float(f.per.wxh) for f in window],
          bh=[float(f.per.bh) for f in window],
      ),
  )


def extract_chained_params(
    trace: Sequence[Any],
    *,
    dimension: int = DIMENSION,
) -> ChainedGmoeParamValues:
  """Extracts the trailing full pass of `ChainedGmoeParamFrame`s."""
  window = _trailing_frames(trace, 'chained_params', dimension)
  return GmoeParams(
      gate=GateParams(
          w=triple(lambda k: [float(f.gate.w[k]) for f in window]),
          b=triple(
              lambda k: _const_window_scalar(
                  [f.gate.b[k] for f in window], f'gate.b[{k}]'
              )
          ),
      ),
      experts=triple(
          lambda k: extract_params(
              [f.experts[k] for f in window],
              dimension=dimension,
              prefix=f'experts[{k}].',
          )
      ),
  )


def _param_frame_at(norm: ParamValues, coord: int) -> ParamFrame:
  return ModelParams(
      rnn=norm.rnn,
      per=PerceptronParams(wxh=norm.per.wxh[coord], bh=norm.per.bh[coord]),
  )


def periodic_param_stream(
    params: ModelParams[Any, Any],
    *,
    dimension: int = DIMENSION,
) -> Stream:
  """Converts expert `ModelParams` into a single packed periodic `Stream`."""
  norm = normalize_params(params, dimension=dimension)
  frames = [_param_frame_at(norm, i) for i in range(dimension)]
  return Stream.periodic([], frames)


def periodic_chained_param_stream(
    params: GmoeParams[Any, ModelParams[Any, Any]],
    *,
    dimension: int = DIMENSION,
) -> Stream:
  """Converts chained GMoE parameters into a single packed periodic `Stream`."""
  norm = normalize_chained_params(params, dimension=dimension)
  frames = [
      GmoeParams(
          gate=GateParams(
              w=triple(lambda k, i=i: norm.gate.w[k][i]),
              b=norm.gate.b,
          ),
          experts=triple(lambda k, i=i: _param_frame_at(norm.experts[k], i)),
      )
      for i in range(dimension)
  ]
  return Stream.periodic([], frames)


def random_chained_param_stream() -> Stream:
  """Generates a packed random parameter `Stream` with pass-constant scalars."""
  shared = current(
      Stream.once(0),
      pack_stream((
          triple(lambda _: random_stream()),
          *(RnnParams.build(random_stream) for _ in range(NUM_EXPERTS)),
      )),
      default=None,
  )
  return pack_stream(
      GmoeParams(
          gate=GateParams(
              w=triple(lambda _: random_stream()),
              b=_field(shared, 0, 'gate_b'),
          ),
          experts=triple(
              lambda k: ModelParams(
                  rnn=_field(shared, k + 1, f'expert{k + 1}_rnn'),
                  per=PerceptronParams.build(random_stream),
              )
          ),
      )
  )


def vector_stream(in_pass: Stream, values: Sequence[float]) -> Stream:
  """Selects `values[in_pass]` at each local coordinate of a pass."""
  return switch(
      in_pass,
      {coord: float(val) for coord, val in enumerate(values)},
      default=0.0,
  )


def _parse_pass_values(
    raw_values: Sequence[Any],
    label: str,
    *,
    dimension: int = DIMENSION,
) -> list[float]:
  """Validates a pass-length sequence of floats and returns it as a list."""
  if isinstance(raw_values, (str, bytes, bytearray)):
    raise TypeError(
        f'{label} must be a numeric sequence, not {type(raw_values).__name__}.'
    )
  values = [to_param_float(item, label) for item in raw_values]
  if len(values) != dimension:
    raise ValueError(f'{label} has length {len(values)}, expected {dimension}.')
  return values


def _parse_pass_stream(
    raw_values: Sequence[Any],
    in_pass: Stream | None,
    label: str,
    *,
    dimension: int = DIMENSION,
) -> Stream:
  """Validates a pass-length sequence and converts it to a Psyre Stream."""
  values = _parse_pass_values(raw_values, label, dimension=dimension)
  if in_pass is None:
    return Stream.periodic([], values)
  return vector_stream(in_pass, values)


def dataset_words(
    samples: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    *,
    dimension: int = DIMENSION,
) -> tuple[StaticWord, StaticWord]:
  """Encodes `(x_seq, y_target)` examples as concatenated `StaticWord`s."""
  x_parts: list[StaticWord] = []
  y_parts: list[StaticWord] = []
  for idx, (x_seq, raw_y) in enumerate(samples):
    x_parts.append(
        StaticWord(
            _parse_pass_values(
                x_seq, f'Dataset item {idx}', dimension=dimension
            )
        )
    )
    if isinstance(raw_y, Sequence) and not isinstance(
        raw_y, (str, bytes, bytearray)
    ):
      y_parts.append(
          StaticWord(
              _parse_pass_values(
                  raw_y, f'Dataset target {idx}', dimension=dimension
              )
          )
      )
    else:
      y_parts.append(
          repeat(to_param_float(raw_y, f'Dataset target {idx}'), dimension)
      )
  return word_concat(*x_parts), word_concat(*y_parts)


def dataset_streams(
    samples: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    *,
    in_pass: Stream | None = None,
    dimension: int = DIMENSION,
) -> list[LabeledStream]:
  """Converts in-memory `(x_seq, y_target)` examples into `LabeledStream`s."""
  streams: list[LabeledStream] = []
  for idx, (x_seq, raw_y) in enumerate(samples):
    x_stream = _parse_pass_stream(
        x_seq, in_pass, f'Dataset item {idx}', dimension=dimension
    )
    if isinstance(raw_y, Sequence) and not isinstance(
        raw_y, (str, bytes, bytearray)
    ):
      y_stream = _parse_pass_stream(
          raw_y, in_pass, f'Dataset target {idx}', dimension=dimension
      )
    else:
      y_stream = Stream(to_param_float(raw_y, f'Dataset target {idx}'))
    streams.append(LabeledStream(x=x_stream, y=y_stream))
  return streams


def leave_one_out_samples[T](
    samples: Sequence[T],
    holdout_index: int,
) -> list[T]:
  """Excludes `holdout_index` from `samples` under the leave-one-out policy."""
  if len(samples) < 2:
    raise ValueError(
        'Leave-one-out training requires at least 2 dataset streams.'
    )
  if not 0 <= holdout_index < len(samples):
    raise ValueError(
        f'holdout_index {holdout_index} out of range for '
        f'{len(samples)} dataset streams.'
    )
  return [sample for idx, sample in enumerate(samples) if idx != holdout_index]


# ---------------------------------------------------------------------------
# 1. Fixed-gate Mixture of Experts demo (arXiv:2311.16977 Fig. 12 & §4.4)
# ---------------------------------------------------------------------------


@psyre_node('gating_network')
def fixed_gating_network(x: Stream) -> tuple[Stream, Stream, Stream]:
  """Fixed 8-cycle sparse gating schedule from arXiv:2311.16977 Fig. 12."""
  _ = x
  return (
      Stream([0.6, 0.0, 0.5, 0.0, 1.0, 0.0, 0.4, 0.0], name='g1'),
      Stream([0.4, 0.7, 0.0, 0.0, 0.0, 0.8, 0.6, 0.0], name='g2'),
      Stream([0.0, 0.3, 0.5, 1.0, 0.0, 0.2, 0.0, 1.0], name='g3'),
  )


@psyre_node('expert1')
def demo_expert1(x_sub: Stream) -> Stream:
  """Fixed affine expert 1 (`2x + 1`) on subclock `clock(c1)`."""
  return 2.0 * x_sub + 1.0


@psyre_node('expert2')
def demo_expert2(x_sub: Stream) -> Stream:
  """Fixed affine expert 2 (`-x + 5`) on subclock `clock(c2)`."""
  return -1.0 * x_sub + 5.0


@psyre_node('expert3')
def demo_expert3(x_sub: Stream) -> Stream:
  """Fixed quadratic expert 3 (`0.5 x^2`) on subclock `clock(c3)`."""
  return 0.5 * x_sub * x_sub


def mixture_of_experts_demo() -> dict[str, Stream]:
  """Sparsely-gated Mixture of Experts with 3 experts (arXiv:2311.16977)."""
  x = Stream([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 4.0], name='x')
  gates = fixed_gating_network(x)
  conds = dispatch_conds(gates)
  x_c1 = when(conds[0], x, name='x_c1')
  expert_fns = (demo_expert1, demo_expert2, demo_expert3)

  def run_demo(k: int) -> Stream:
    x_k = x_c1 if k == 0 else when(conds[k], x, name=f'x_c{k + 1}')
    o_k = expert_fns[k](x_k)
    o_k.name = f'o{k + 1}'
    return o_k

  o_subs = triple(run_demo)
  o, _ = combine_experts(gates, conds, o_subs)

  # Time-modular stateful expert (§4.4): state advances only when `c1` is True.
  with match(conds[0]) as rec_e1:
    with case(True):
      rec_e1.out = prefix_sum(x_c1, start=0.0, name='e1_state')
    with case(False):
      rec_e1.out = 0.0

  return {
      'x': x,
      'g1': gates[0],
      'g2': gates[1],
      'g3': gates[2],
      'o1': o_subs[0],
      'o2': o_subs[1],
      'o3': o_subs[2],
      'o': o,
      'e1_recurrent': rec_e1.out,
  }


# ---------------------------------------------------------------------------
# 2. Single-`fby` looped RNN + ReLU perceptron expert with forward-mode RTRL
# ---------------------------------------------------------------------------


def rnn_cell_step(x: Stream, h_prev: Stream, params: Stream) -> Stream:
  """Pure 1-layer scalar `tanh` RNN cell step over a `ParamFrame` stream."""
  return tanh(sumprod(_field(params, 0, 'rnn_params'), (x, h_prev, 1.0)))


@psyre_node('rnn_layer')
def rnn_layer(x: Stream, params: Stream) -> Stream:
  """Computes a 1-layer RNN via a single self-referential `fby`."""
  h_prev = fby(0.0, lambda: h, name='rnn_fby')
  h = rnn_cell_step(x, h_prev, params)
  return h


@psyre_node('per_layer')
def per_layer(x: Stream, params: Stream) -> Stream:
  """Computes a dot-product perceptron layer with ReLU activation."""
  per = _field(params, 1, 'per_params')
  per_wxh = _field(per, 0, 'per_wxh')
  per_bh = _field(per, 1, 'per_bh')
  return relu(prefix_sum(x * per_wxh, start=per_bh))


def forward(
    x: Stream,
    params: Stream,
    *,
    rnn_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> Stream:
  """Computes the 2-layer looped RNN + perceptron forward prediction stream."""
  run_rnn = rnn_layer if rnn_fn is None else rnn_fn
  y_pred = per_layer(run_rnn(x, params), params)
  y_pred.name = 'y_pred'
  return y_pred


def rtrl_cell_step(x: Stream, params: Stream, prev: Stream) -> Stream:
  """One tick of looped RNN + ReLU perceptron forward and RTRL tangents."""
  rnn = _field(params, 0, 'rnn_params')
  per = _field(params, 1, 'per_params')
  per_wxh = _field(per, 0, 'per_wxh')
  per_bh = _field(per, 1, 'per_bh')
  h_prev = _field(prev, 2, 'h_prev')
  h = tanh(sumprod(rnn, (x, h_prev, 1.0)))
  dtanh = 1.0 - h * h
  sh = axpy(
      dtanh,
      axpy(
          _field(rnn, 1, 'rnn_whh'),
          _field(prev, 4, 'sh_prev'),
          RnnParams(x, h_prev, 1.0),
      ),
  )
  z = prefix_sum(h * per_wxh, start=per_bh)
  dz_drnn = axpy(per_wxh, sh, _field(prev, 3, 'dz_drnn_prev'))
  return pack_stream(
      RnnPerceptronRtrl(y_pred=relu(z), z=z, h=h, dz_drnn=dz_drnn, sh=sh)
  )


@psyre_node('rnn_perceptron_rtrl')
def rnn_perceptron_rtrl(x: Stream, params: Stream) -> Stream:
  """Computes packed `RnnPerceptronRtrl` forward state and sensitivities."""
  prev = fby(_ZERO_RTRL, lambda: rtrl_state, name='rtrl_fby')
  rtrl_state = rtrl_cell_step(x, params, prev)
  return rtrl_state


def _expert_adjoint(rtrl: Stream, y_pred: Stream, do_k: Stream) -> Stream:
  # `y_pred == relu(z)`, so `y_pred > 0.0` matches `z > 0.0` (including NaN/±0).
  dp = ifthenelse(y_pred > 0.0, do_k, 0.0)
  return pack_stream((
      _field(rtrl, 2, 'rtrl_h'),
      dp,
      axpy(dp, _field(rtrl, 3, 'rtrl_dz_drnn')),
  ))


def _make_expert_grad(
    held_adj: Stream,
    delayed_adj: Stream,
    rst: Stream,
    *,
    prefix: str = '',
) -> ModelParams[Stream, Stream]:
  dp_held = _field(held_adj, 1, f'{prefix}dp_held')
  return ModelParams(
      rnn=_field(held_adj, 2, f'{prefix}drnn_held'),
      per=PerceptronParams(
          wxh=dp_held * _field(delayed_adj, 0, f'{prefix}h_delayed'),
          bh=ifthenelse(rst, dp_held, 0.0),
      ),
  )


def grad_rnn_perceptron(
    x: Stream,
    y_true: Stream | float,
    params: Stream,
    *,
    dimension: int = DIMENSION,
    in_pass: Stream | None = None,
    pass_reset: Stream | None = None,
    pass_end: Stream | None = None,
    rtrl_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> tuple[Stream, Stream, Stream]:
  """Forward pass + 1-pass-delayed packed gradients of one expert."""
  run_rtrl = rnn_perceptron_rtrl if rtrl_fn is None else rtrl_fn
  rst, end = pass_coords(dimension, in_pass, pass_reset, pass_end)
  with reset(rst):
    rtrl = run_rtrl(x, params)
  y_pred = _field(rtrl, 0, 'y_pred')
  loss_val, dy = _masked_grad_loss(y_pred, y_true, end)
  adj = _expert_adjoint(rtrl, y_pred, dy)
  adj_delayed = fby(_ZERO_EXPERT_ADJ, adj, n=dimension)
  adj_held = hold_from_prev_pass(adj, rst, default=_ZERO_EXPERT_ADJ)
  return y_pred, loss_val, pack_stream(
      _make_expert_grad(adj_held, adj_delayed, rst)
  )


# ---------------------------------------------------------------------------
# 3. Chained GMoE-RNN (zero `post`, 1-pass forward / 2-pass AD)
# ---------------------------------------------------------------------------


@psyre_node('pass_gating_network')
def pass_gating_network(
    x: Stream,
    params: Stream,
    *,
    rst: Stream,
    valid_fwd: Stream,
) -> Stream:
  """Pass-constant `top2_softmax` gating delayed by one pass."""
  gate = _field(params, 0, 'gate_params')
  with reset(rst):
    acc = axpy(
        x,
        _field(gate, 0, 'gate_w'),
        fby(_field(gate, 1, 'gate_b'), lambda: acc),
    )
  scores = hold_from_prev_pass(acc, rst, default=_ZERO_TRIPLE)
  raw_gates = top2_softmax(scores)
  return ifthenelse(valid_fwd, raw_gates, _ZERO_TRIPLE, name='gates')


@psyre_node('grad_pass_gating_network')
def grad_pass_gating_network(
    x_delayed: Stream,
    gates: Stream,
    dg: Stream,
    *,
    rst: Stream,
) -> Stream:
  """1-pass-delayed parameter gradients of `pass_gating_network`."""
  ds = grad_top2_softmax(gates, dg)
  ds_held = hold_from_prev_pass(ds, rst, default=_ZERO_TRIPLE)
  return pack_stream(GateParams(w=axpy(x_delayed, ds_held), b=ds_held))


def _dispatch_chained(
    x: Stream,
    params: Stream,
    *,
    dimension: int,
    in_pass: Stream | None,
    pass_reset: Stream | None,
    pass_end: Stream | None,
    run_expert: Callable[[int, Stream, Stream], Any],
) -> tuple[
    Stream,
    Stream,
    Stream,
    Stream,
    Stream,
    tuple[Stream, Stream, Stream],
    tuple[Any, Any, Any],
]:
  """Shared pass-gating (1-pass delay) and subclock expert dispatch."""
  rst, end = pass_coords(dimension, in_pass, pass_reset, pass_end)
  valid_fwd = Stream.periodic(repeat(False, dimension), [True])
  gates = pass_gating_network(x, params, rst=rst, valid_fwd=valid_fwd)
  x_1 = fby(0.0, x, n=dimension)
  conds = dispatch_conds(gates)

  experts_p = _field(params, 1, 'experts_params')

  def invoke(k: int) -> Any:
    c_k = conds[k]
    x_k = sample_stream(c_k, x_1, name=f'x_e{k + 1}')
    rst_k = sample_stream(c_k, rst, name=f'rst_e{k + 1}')
    # Always downsample `params` so 1-periodic/1-D params stay on `clock(c_k)`.
    p_k = when(c_k, _field(experts_p, k, f'expert{k + 1}_params'))
    with push_prefix(f'expert{k + 1}'):
      with reset(rst_k):
        return run_expert(k, x_k, p_k)

  return rst, end, valid_fwd, x_1, gates, conds, triple(invoke)


def chained_gmoe_forward(
    x: Stream,
    params: Stream,
    *,
    dimension: int = DIMENSION,
    in_pass: Stream | None = None,
    pass_reset: Stream | None = None,
    pass_end: Stream | None = None,
    rnn_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> GmoeForwardOutput:
  """1-pass-delayed forward pass of GMoE with 3 looped RNN experts."""

  def run_fwd(k: int, x_k: Stream, p_k: Stream) -> Stream:
    o_k = forward(x_k, p_k, rnn_fn=rnn_fn)
    o_k.name = f'o{k + 1}'
    return o_k

  _, _, _, _, gates, conds, o_subs = _dispatch_chained(
      x,
      params,
      dimension=dimension,
      in_pass=in_pass,
      pass_reset=pass_reset,
      pass_end=pass_end,
      run_expert=run_fwd,
  )
  o, _ = combine_experts(gates, conds, o_subs)
  return GmoeForwardOutput(o=o, gates=gates, conds=conds, expert_outputs=o_subs)


def grad_chained_gmoe(
    x: Stream,
    y_true: Stream | float,
    params: Stream,
    *,
    dimension: int = DIMENSION,
    in_pass: Stream | None = None,
    pass_reset: Stream | None = None,
    pass_end: Stream | None = None,
    rtrl_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> GmoeGradOutput:
  """Forward (1-pass delay) + RTRL parameter gradients (2-pass delay)."""
  run_rtrl = rnn_perceptron_rtrl if rtrl_fn is None else rtrl_fn

  def run_ad(k: int, x_k: Stream, p_k: Stream) -> tuple[Stream, Stream]:
    rtrl_k = run_rtrl(x_k, p_k)
    o_k = _field(rtrl_k, 0, f'o{k + 1}')
    o_k.name = f'o{k + 1}'
    return rtrl_k, o_k

  rst, end, valid_fwd, x_1, gates, conds, dispatched = _dispatch_chained(
      x,
      params,
      dimension=dimension,
      in_pass=in_pass,
      pass_reset=pass_reset,
      pass_end=pass_end,
      run_expert=run_ad,
  )
  rtrl_subs = triple(lambda k: dispatched[k][0])
  o_subs = triple(lambda k: dispatched[k][1])
  o, merged_os = combine_experts(gates, conds, o_subs)

  # Stage 1 (pass p + 1): compute scalar loss and pass-end adjoints.
  y_true_1 = fby(0.0, y_true, n=dimension)
  loss_val, do = _masked_grad_loss(o, y_true_1, valid_fwd & end)
  loss_val.name = 'loss'
  dg = axpy(do, merged_os)

  # Stage 2 (pass p + 2): latch pass-end scalar adjoints and align x_2 / h_2.
  x_2 = fby(0.0, x_1, n=dimension)
  dgate = grad_pass_gating_network(x_2, gates, dg, rst=rst)

  def merged_expert_adj(k: int) -> Stream:
    c_k = conds[k]
    g_k = _field(gates, k, f'g{k + 1}')
    adj_k = _expert_adjoint(
        rtrl_subs[k], o_subs[k], when(c_k, do * g_k, name=f'do{k + 1}')
    )
    return merge(c_k, adj_k, _ZERO_EXPERT_ADJ)

  zero_adjs = (_ZERO_EXPERT_ADJ,) * NUM_EXPERTS
  all_adjs = pack_stream(triple(merged_expert_adj))
  adjs_delayed = fby(zero_adjs, all_adjs, n=dimension)
  adjs_held = hold_from_prev_pass(all_adjs, rst, default=zero_adjs)
  grads = pack_stream(
      GmoeParams(
          gate=dgate,
          experts=triple(
              lambda k: _make_expert_grad(
                  _field(adjs_held, k, f'e{k + 1}_adj_held'),
                  _field(adjs_delayed, k, f'e{k + 1}_adj_delayed'),
                  rst,
                  prefix=f'e{k + 1}_',
              )
          ),
      )
  )
  return GmoeGradOutput(
      o=o,
      loss=loss_val,
      grads=grads,
      gates=gates,
      conds=conds,
      expert_outputs=o_subs,
  )


def apply_chained_gmoe_grads(
    params: Stream,
    grads: Stream,
    lr: float,
) -> Stream:
  """Applies one gradient descent step to a packed parameter frame."""
  return axpy(-lr, grads, params)


def _emit_schedule(dimension: int, num_passes: int) -> Stream:
  """Emits `True` at pass-end for `num_passes` passes after 1 warm-up pass."""
  return Stream.periodic(
      repeat(False, dimension) + repeat(pass_end_word(dimension), num_passes),
      [False],
  )


def _init_train_params(
    init_state: TrainingState,
    params: GmoeParams[Any, ModelParams[Any, Any]] | None,
    dimension: int,
) -> Stream:
  if init_state == TrainingState.INIT_RANDOM:
    return random_chained_param_stream()
  assert params is not None
  return periodic_chained_param_stream(params, dimension=dimension)


def eval_chained_gmoe(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]],
    *,
    dimension: int = DIMENSION,
    rnn_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> Stream:
  """Evaluates squared loss across `dataset` (requires `(N + 1) * D` ticks)."""
  if not dataset:
    raise ValueError('dataset must be non-empty.')
  x_word, y_word = dataset_words(dataset, dimension=dimension)
  sample_y = Stream.periodic(y_word, [0.0])
  fwd = chained_gmoe_forward(
      Stream.periodic(x_word, [0.0]),
      periodic_chained_param_stream(params, dimension=dimension),
      dimension=dimension,
      pass_reset=Stream.periodic([], pass_reset_word(dimension)),
      pass_end=Stream.periodic([], pass_end_word(dimension)),
      rnn_fn=rnn_fn,
  )
  return when(
      _emit_schedule(dimension, len(dataset)),
      loss(fwd.o, fby(0.0, sample_y, n=dimension)),
      name='eval_loss',
  )


def train_chained_gmoe(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    initial_params: GmoeParams[Any, ModelParams[Any, Any]],
    *,
    lr: float = DEFAULT_LEARNING_RATE,
    dimension: int = DIMENSION,
    rtrl_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> GmoeTrainingOutput:
  """Multi-pass training loop with 2-pass delayed parameter updates."""
  if not dataset:
    raise ValueError('dataset must be non-empty.')
  x_word, y_word = dataset_words(dataset, dimension=dimension)
  init_stream = periodic_chained_param_stream(
      initial_params, dimension=dimension
  )
  prev = morph(
      init_stream,
      fby(_ZERO_CHAINED_PARAMS, lambda: next_params, n=dimension),
      n=dimension,
  )
  pass_reset = Stream.periodic([], pass_reset_word(dimension))
  pass_end = Stream.periodic([], pass_end_word(dimension))
  valid_fwd = Stream.periodic(repeat(False, dimension), [True])
  grad_out = grad_chained_gmoe(
      Stream.periodic([], x_word),
      Stream.periodic([], y_word),
      prev,
      dimension=dimension,
      pass_reset=pass_reset,
      pass_end=pass_end,
      rtrl_fn=rtrl_fn,
  )
  next_params = apply_chained_gmoe_grads(prev, grad_out.grads, lr)
  return GmoeTrainingOutput(
      params=next_params,
      loss=when(valid_fwd & pass_end, grad_out.loss, name='train_loss'),
      gates=grad_out.gates,
      conds=grad_out.conds,
      expert_outputs=grad_out.expert_outputs,
  )


# ---------------------------------------------------------------------------
# 4. Hierarchical training/inference mode automata (Colaço et al., EMSOFT '05)
# ---------------------------------------------------------------------------


def _inference_streams(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    dimension: int = DIMENSION,
    rnn_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> tuple[Stream, Stream]:
  """Returns `(loss, emit_loss)` streams from the nested inference automaton."""
  if params is None:
    raise ValueError('params is required for inference_machine.')
  if not dataset:
    raise ValueError('dataset must be non-empty.')
  x_word, y_word = dataset_words(dataset, dimension=dimension)

  with automaton(name='infer') as infer:
    infer.loss = 0.0
    infer.emit_loss = False
    with state(InferenceState.INIT):
      until(pass_final(dimension), InferenceState.EVAL)
    with state(InferenceState.EVAL):
      sample_x = Stream.periodic(x_word, [0.0])
      sample_y = Stream.periodic(y_word, [0.0])
      fwd = chained_gmoe_forward(
          sample_x,
          periodic_chained_param_stream(params, dimension=dimension),
          dimension=dimension,
          pass_reset=Stream.periodic([], pass_reset_word(dimension)),
          pass_end=Stream.periodic([], pass_end_word(dimension)),
          rnn_fn=rnn_fn,
      )
      infer.loss = loss(fwd.o, fby(0.0, sample_y, n=dimension))
      infer.emit_loss = _emit_schedule(dimension, len(dataset))

  return infer.loss, infer.emit_loss


def inference_machine(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    dimension: int = DIMENSION,
    rnn_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> Stream:
  """Nested automaton state machine for inference mode (`INIT` -> `EVAL`)."""
  eval_loss, emit_loss = _inference_streams(
      dataset, params, dimension=dimension, rnn_fn=rnn_fn
  )
  return when(emit_loss, eval_loss, name='eval_loss')


def _validate_train_args(
    init_state: TrainingState,
    params: GmoeParams[Any, ModelParams[Any, Any]] | None,
) -> None:
  if init_state == TrainingState.GRAD_DESCENT:
    raise ValueError(
        'init_state must be TrainingState.INIT_RANDOM or '
        'TrainingState.INIT_LOAD.'
    )
  if init_state == TrainingState.INIT_LOAD and params is None:
    raise ValueError('params is required for TrainingState.INIT_LOAD.')


def _training_streams(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    init_state: TrainingState = TrainingState.INIT_RANDOM,
    hyperparams: HyperParams = HyperParams(),
    dimension: int = DIMENSION,
    rtrl_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> tuple[Stream, Stream, Stream]:
  """Returns `(params, loss, emit_loss)` streams from the training automaton."""
  _validate_train_args(init_state, params)
  train_dataset = leave_one_out_samples(dataset, hyperparams.holdout_index)
  x_word, y_word = dataset_words(train_dataset, dimension=dimension)

  with automaton(init=init_state.name, name='train') as train:
    train.loss = 0.0
    train.emit_loss = False
    prev = delay_pass(
        lambda: train.params,
        init=_ZERO_CHAINED_PARAMS,
        dimension=dimension,
    )
    with state(init_state.name):
      until(pass_final(dimension), TrainingState.GRAD_DESCENT.name)
      train.params = _init_train_params(init_state, params, dimension)
    with state(TrainingState.GRAD_DESCENT.name):
      active_step = Stream.periodic(
          repeat(True, (hyperparams.max_steps + 2) * dimension), [False]
      )
      grad_out = grad_chained_gmoe(
          Stream.periodic([], x_word),
          Stream.periodic([], y_word),
          prev,
          dimension=dimension,
          pass_reset=Stream.periodic([], pass_reset_word(dimension)),
          pass_end=Stream.periodic([], pass_end_word(dimension)),
          rtrl_fn=rtrl_fn,
      )
      train.loss = grad_out.loss
      updated = apply_chained_gmoe_grads(prev, grad_out.grads, hyperparams.lr)
      train.emit_loss = _emit_schedule(dimension, hyperparams.max_steps)
      train.params = ifthenelse(active_step, updated, prev)

  return train.params, train.loss, train.emit_loss


def training_machine(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    init_state: TrainingState = TrainingState.INIT_RANDOM,
    hyperparams: HyperParams = HyperParams(),
    dimension: int = DIMENSION,
    training_streams_fn: Callable[..., tuple[Stream, Stream, Stream]]
    | None = None,
) -> TrainingOutput:
  """Nested automaton state machine for training mode (init + SGD)."""
  build_train = (
      _training_streams if training_streams_fn is None else training_streams_fn
  )
  train_params, loss_bwd, emit_loss = build_train(
      dataset,
      params,
      init_state=init_state,
      hyperparams=hyperparams,
      dimension=dimension,
  )
  return TrainingOutput(
      params=train_params,
      train_loss=when(emit_loss, loss_bwd, name='train_loss'),
  )


def _hierarchical_control(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None,
    *,
    initial_mode: Mode,
    switch_mode: Stream,
    train_init_state: TrainingState,
    hyperparams: HyperParams,
    dimension: int,
) -> Any:
  """Top-level `Mode` automaton driving a single shared GMoE core."""
  eval_x, eval_y = dataset_words(dataset, dimension=dimension)
  train_x, train_y = dataset_words(
      leave_one_out_samples(dataset, hyperparams.holdout_index),
      dimension=dimension,
  )

  with automaton(init=initial_mode, name='top') as top:
    top.update = False
    with state(Mode.TRAINING):
      until(switch_mode, Mode.INFERENCE)
      with automaton(init=train_init_state.name, name='train') as train:
        train.run = train.update = train.emit_loss = False
        train.x = train.y = 0.0
        train.init_params = Stream(_ZERO_CHAINED_PARAMS)
        with state(train_init_state.name):
          until(pass_final(dimension), TrainingState.GRAD_DESCENT.name)
          train.init_params = _init_train_params(
              train_init_state, params, dimension
          )
        with state(TrainingState.GRAD_DESCENT.name):
          train.run = True
          train.update = Stream.periodic(
              repeat(True, (hyperparams.max_steps + 2) * dimension), [False]
          )
          train.x = Stream.periodic([], train_x)
          train.y = Stream.periodic([], train_y)
          train.emit_loss = _emit_schedule(dimension, hyperparams.max_steps)
      top.run, top.update = train.run, train.update
      top.x, top.y, top.emit_loss = train.x, train.y, train.emit_loss
      top.init_params = train.init_params

    with state(Mode.INFERENCE):
      until(switch_mode, Mode.TRAINING)
      eval_init = (
          Stream(_ZERO_CHAINED_PARAMS)
          if params is None
          else periodic_chained_param_stream(params, dimension=dimension)
      )
      with automaton(name='infer') as infer:
        infer.run = infer.emit_loss = False
        infer.x = infer.y = 0.0
        with state(InferenceState.INIT):
          until(pass_final(dimension), InferenceState.EVAL)
        with state(InferenceState.EVAL):
          infer.run = True
          infer.x = Stream.periodic(eval_x, [0.0])
          infer.y = Stream.periodic(eval_y, [0.0])
          infer.emit_loss = _emit_schedule(dimension, len(dataset))
      top.run = infer.run
      top.x, top.y, top.emit_loss = infer.x, infer.y, infer.emit_loss
      top.init_params = eval_init

  return top


@psyre_node('gmoe_core')
def _shared_gmoe_step(
    top: Any,
    cur_params: Stream,
    *,
    lr: float,
    dimension: int,
    rtrl_fn: Callable[[Stream, Stream], Stream] | None = None,
) -> tuple[Stream, Stream]:
  """Runs one shared GMoE core gated by `top.run`."""
  enter_run = top.run & ~fby(False, top.run)
  with match(top.run) as step:
    step.loss = 0.0
    step.updated = Stream(_ZERO_CHAINED_PARAMS)
    with case(True):
      with reset(enter_run):
        grad_out = grad_chained_gmoe(
            top.x,
            top.y,
            cur_params,
            dimension=dimension,
            pass_reset=Stream.periodic([], pass_reset_word(dimension)),
            pass_end=Stream.periodic([], pass_end_word(dimension)),
            rtrl_fn=rtrl_fn,
        )
        step.loss = grad_out.loss
        step.updated = apply_chained_gmoe_grads(cur_params, grad_out.grads, lr)
    with case(False):
      pass
  return step.loss, step.updated


def hierarchical_model(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    initial_mode: Mode = Mode.TRAINING,
    switch_mode: Stream | None = None,
    train_init_state: TrainingState = TrainingState.INIT_RANDOM,
    hyperparams: HyperParams = HyperParams(),
    dimension: int = DIMENSION,
    rnn_fn: Callable[[Stream, Stream], Stream] | None = None,
    rtrl_fn: Callable[[Stream, Stream], Stream] | None = None,
    training_streams_fn: Callable[..., tuple[Stream, Stream, Stream]]
    | None = None,
) -> HierarchicalOutput:
  """High-level automaton machine orchestrating training and inference modes."""
  build_train = (
      _training_streams if training_streams_fn is None else training_streams_fn
  )
  if switch_mode is None:
    if initial_mode == Mode.TRAINING:
      train_out = training_machine(
          dataset=dataset,
          params=params,
          init_state=train_init_state,
          hyperparams=hyperparams,
          dimension=dimension,
          training_streams_fn=build_train,
      )
      return HierarchicalOutput(
          mode=Stream(Mode.TRAINING),
          params=train_out.params,
          train_loss=train_out.train_loss,
          eval_loss=None,
      )
    if params is None:
      raise ValueError('params is required when Mode.INFERENCE can be active.')
    return HierarchicalOutput(
        mode=Stream(Mode.INFERENCE),
        params=None,
        train_loss=None,
        eval_loss=inference_machine(
            dataset=dataset,
            params=params,
            dimension=dimension,
            rnn_fn=rnn_fn,
        ),
    )

  if not dataset:
    raise ValueError('dataset must be non-empty.')
  if initial_mode == Mode.INFERENCE and params is None:
    raise ValueError('params is required when Mode.INFERENCE can be active.')
  _validate_dimension(dimension)
  _validate_train_args(train_init_state, params)

  pass_end = Stream.periodic([], pass_end_word(dimension))
  switch_req = fby(False, lambda: switch_req & ~pass_end) | switch_mode
  gated_switch = switch_req & pass_end
  prev_params = fby(
      _ZERO_CHAINED_PARAMS,
      lambda: next_params,
      n=dimension,
      name='prev_params',
  )
  has_trained = fby(False, lambda: has_trained | (is_training & pass_end))
  top = _hierarchical_control(
      dataset,
      params,
      initial_mode=initial_mode,
      switch_mode=gated_switch,
      train_init_state=train_init_state,
      hyperparams=hyperparams,
      dimension=dimension,
  )
  is_training = top.state == Mode.TRAINING
  cur_params = ifthenelse(has_trained, prev_params, top.init_params)
  step_loss, step_updated = _shared_gmoe_step(
      top, cur_params, lr=hyperparams.lr, dimension=dimension, rtrl_fn=rtrl_fn
  )
  next_params = ifthenelse(top.update, step_updated, cur_params)
  return HierarchicalOutput(
      mode=top.state,
      params=when(is_training, next_params, name='params'),
      train_loss=when(
          is_training & top.emit_loss, step_loss, name='train_loss'
      ),
      eval_loss=when(
          ~is_training & top.emit_loss, step_loss, name='eval_loss'
      ),
  )
