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
"""Sparsely-gated MoE with looped RNN via `psyre_equations` (experimental).

Note: Everything under `psyre/equations/` is experimental; APIs and internals
may change without notice. Replicates `examples/src/gmoe.py` without explicit
`lambda:` thunks in the self-referential RNN/RTRL recurrences (`rnn_layer`,
`rnn_perceptron_rtrl`) and multi-pass training loops (`train_chained_gmoe`,
`_training_streams`), while reusing shared helpers from `examples/src/gmoe.py`
(note that `pass_gating_network` and `hierarchical_model(...,
switch_mode=...)` delegate to `_gmoe` implementations that still use internal
`lambda:` thunks). Stage-1 `@psyre_node` clock signatures
(`check_clocks(g).format_node_signatures()`) match `examples/src/gmoe.py`
across every port clock (with `rnn_perceptron_rtrl` naming its output stream
`rtrl_state`).
"""

from collections.abc import Sequence
from typing import Any

# pylint: disable=g-import-not-at-top,g-importing-member,g-multiple-import
from psyre.automaton import (
    automaton,
    state,
    until,
)
from psyre.common import (
    fby,
    ifthenelse,
    morph,
    psyre_node,
    when,
)
from psyre.equations import psyre_equations
from psyre.static_stream import repeat
from psyre.stream import Stream

try:
  from examples.src import gmoe as _gmoe
  from examples.src.gmoe import (
      ChainedGmoeParamFrame,
      ChainedGmoeParamValues,
      DEFAULT_LEARNING_RATE,
      DEFAULT_MAX_STEPS,
      DIMENSION,
      GateParams,
      GmoeForwardOutput,
      GmoeGradOutput,
      GmoeParams,
      GmoeTrainingOutput,
      HierarchicalOutput,
      HyperParams,
      InferenceState,
      LabeledStream,
      Mode,
      ModelParams,
      NUM_EXPERTS,
      ParamFrame,
      ParamValues,
      PerceptronParams,
      RnnParams,
      RnnPerceptronRtrl,
      TrainingOutput,
      TrainingState,
      apply_chained_gmoe_grads,
      combine_experts,
      dataset_streams,
      dataset_words,
      delay_pass,
      demo_expert1,
      demo_expert2,
      demo_expert3,
      dispatch_conds,
      extract_chained_params,
      extract_params,
      fixed_gating_network,
      grad_pass_gating_network,
      hold_from_prev_pass,
      leave_one_out_samples,
      loss,
      map_fields,
      mixture_of_experts_demo,
      normalize_chained_params,
      normalize_param_scalar,
      normalize_param_vector,
      normalize_params,
      pass_coords,
      pass_end_word,
      pass_final,
      pass_gating_network,
      pass_reset_word,
      per_layer,
      periodic_chained_param_stream,
      periodic_param_stream,
      random_chained_param_stream,
      relu,
      rnn_cell_step,
      rtrl_cell_step,
      sample_stream,
      to_param_float,
      tree_map,
      triple,
      vector_stream,
      zero_chained_params,
      zero_rtrl_state,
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
    'ChainedGmoeParamFrame',
    'ChainedGmoeParamValues',
    'DEFAULT_LEARNING_RATE',
    'DEFAULT_MAX_STEPS',
    'DIMENSION',
    'GateParams',
    'GmoeForwardOutput',
    'GmoeGradOutput',
    'GmoeParams',
    'GmoeTrainingOutput',
    'HierarchicalOutput',
    'HyperParams',
    'InferenceState',
    'LabeledStream',
    'Mode',
    'ModelParams',
    'NUM_EXPERTS',
    'ParamFrame',
    'ParamValues',
    'PerceptronParams',
    'RnnParams',
    'RnnPerceptronRtrl',
    'TrainingOutput',
    'TrainingState',
    'apply_chained_gmoe_grads',
    'chained_gmoe_forward',
    'combine_experts',
    'dataset_streams',
    'dataset_words',
    'delay_pass',
    'demo_expert1',
    'demo_expert2',
    'demo_expert3',
    'dispatch_conds',
    'eval_chained_gmoe',
    'extract_chained_params',
    'extract_params',
    'fixed_gating_network',
    'forward',
    'grad_chained_gmoe',
    'grad_pass_gating_network',
    'grad_rnn_perceptron',
    'hierarchical_model',
    'hold_from_prev_pass',
    'inference_machine',
    'leave_one_out_samples',
    'loss',
    'map_fields',
    'mixture_of_experts_demo',
    'normalize_chained_params',
    'normalize_param_scalar',
    'normalize_param_vector',
    'normalize_params',
    'pass_coords',
    'pass_end_word',
    'pass_final',
    'pass_gating_network',
    'pass_reset_word',
    'per_layer',
    'periodic_chained_param_stream',
    'periodic_param_stream',
    'random_chained_param_stream',
    'relu',
    'rnn_cell_step',
    'rnn_layer',
    'rnn_perceptron_rtrl',
    'rtrl_cell_step',
    'sample_stream',
    'to_param_float',
    'train_chained_gmoe',
    'training_machine',
    'tree_map',
    'triple',
    'vector_stream',
    'zero_chained_params',
    'zero_rtrl_state',
)


@psyre_node('rnn_layer')
def rnn_layer(x: Stream, params: Stream) -> Stream:
  """Computes a 1-layer RNN via a single self-referential `fby`."""
  with psyre_equations() as eq:

    class _:
      """Looped RNN recurrence without explicit lambda thunks."""

      # pylint: disable-next=undefined-variable,used-before-assignment
      h_prev = fby(0.0, h, name='rnn_fby')  # pyrefly: ignore[unknown-name]
      h = rnn_cell_step(x, h_prev, params)
      __output__ = h

  return eq.output


def forward(x: Stream, params: Stream) -> Stream:
  """Computes the 2-layer looped RNN + perceptron forward prediction stream."""
  return _gmoe.forward(x, params, rnn_fn=rnn_layer)


@psyre_node('rnn_perceptron_rtrl')
def rnn_perceptron_rtrl(x: Stream, params: Stream) -> Stream:
  """Computes packed `RnnPerceptronRtrl` forward state and sensitivities."""
  with psyre_equations() as eq:

    class _:
      """Looped RNN + perceptron forward and RTRL recurrence."""

      # pylint: disable-next=undefined-variable,used-before-assignment
      prev = fby(zero_rtrl_state(), rtrl_state, name='rtrl_fby')  # pyrefly: ignore[unknown-name]
      rtrl_state = rtrl_cell_step(x, params, prev)
      __output__ = rtrl_state

  return eq.output


def grad_rnn_perceptron(
    x: Stream,
    y_true: Stream | float,
    params: Stream,
    *,
    dimension: int = DIMENSION,
    in_pass: Stream | None = None,
    pass_reset: Stream | None = None,
    pass_end: Stream | None = None,
) -> tuple[Stream, Stream, Stream]:
  """Forward pass + 1-pass-delayed packed gradients of one expert."""
  return _gmoe.grad_rnn_perceptron(
      x,
      y_true,
      params,
      dimension=dimension,
      in_pass=in_pass,
      pass_reset=pass_reset,
      pass_end=pass_end,
      rtrl_fn=rnn_perceptron_rtrl,
  )


def chained_gmoe_forward(
    x: Stream,
    params: Stream,
    *,
    dimension: int = DIMENSION,
    in_pass: Stream | None = None,
    pass_reset: Stream | None = None,
    pass_end: Stream | None = None,
) -> GmoeForwardOutput:
  """1-pass-delayed forward pass of GMoE with 3 looped RNN experts."""
  return _gmoe.chained_gmoe_forward(
      x,
      params,
      dimension=dimension,
      in_pass=in_pass,
      pass_reset=pass_reset,
      pass_end=pass_end,
      rnn_fn=rnn_layer,
  )


def grad_chained_gmoe(
    x: Stream,
    y_true: Stream | float,
    params: Stream,
    *,
    dimension: int = DIMENSION,
    in_pass: Stream | None = None,
    pass_reset: Stream | None = None,
    pass_end: Stream | None = None,
) -> GmoeGradOutput:
  """Forward (1-pass delay) + RTRL parameter gradients (2-pass delay)."""
  return _gmoe.grad_chained_gmoe(
      x,
      y_true,
      params,
      dimension=dimension,
      in_pass=in_pass,
      pass_reset=pass_reset,
      pass_end=pass_end,
      rtrl_fn=rnn_perceptron_rtrl,
  )


def eval_chained_gmoe(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]],
    *,
    dimension: int = DIMENSION,
) -> Stream:
  """Evaluates squared loss across `dataset` (requires `(N + 1) * D` ticks)."""
  return _gmoe.eval_chained_gmoe(
      dataset,
      params,
      dimension=dimension,
      rnn_fn=rnn_layer,
  )


def train_chained_gmoe(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    initial_params: GmoeParams[Any, ModelParams[Any, Any]],
    *,
    lr: float = DEFAULT_LEARNING_RATE,
    dimension: int = DIMENSION,
) -> GmoeTrainingOutput:
  """Multi-pass training loop with 2-pass delayed parameter updates."""
  if not dataset:
    raise ValueError('dataset must be non-empty.')
  x_word, y_word = dataset_words(dataset, dimension=dimension)
  init_stream = periodic_chained_param_stream(
      initial_params, dimension=dimension
  )

  with psyre_equations() as eq:

    class _:
      """Chained GMoE-RNN multi-pass training loop equations."""

      prev = morph(
          init_stream,
          fby(
              zero_chained_params(),
              # pylint: disable-next=undefined-variable,used-before-assignment
              next_params,  # pyrefly: ignore[unknown-name]
              n=dimension,
          ),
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
      )
      next_params = apply_chained_gmoe_grads(prev, grad_out.grads, lr)
      __output__ = GmoeTrainingOutput(
          params=next_params,
          loss=when(valid_fwd & pass_end, grad_out.loss, name='train_loss'),
          gates=grad_out.gates,
          conds=grad_out.conds,
          expert_outputs=grad_out.expert_outputs,
      )

  return eq.output


def inference_machine(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    dimension: int = DIMENSION,
) -> Stream:
  """Nested automaton state machine for inference mode (`INIT` -> `EVAL`)."""
  return _gmoe.inference_machine(
      dataset,
      params,
      dimension=dimension,
      rnn_fn=rnn_layer,
  )


def _training_streams(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    init_state: TrainingState = TrainingState.INIT_RANDOM,
    hyperparams: HyperParams = HyperParams(),
    dimension: int = DIMENSION,
) -> tuple[Stream, Stream, Stream]:
  """Returns `(params, loss, emit_loss)` streams from the training automaton."""
  _gmoe._validate_train_args(init_state, params)  # pylint: disable=protected-access
  train_dataset = leave_one_out_samples(dataset, hyperparams.holdout_index)
  x_word, y_word = dataset_words(train_dataset, dimension=dimension)

  with psyre_equations() as eq:

    class _:
      """Nested training automaton equations."""

      with automaton(init=init_state.name, name='train') as train:
        prev = delay_pass(
            train.params,
            init=zero_chained_params(),
            dimension=dimension,
        )
        with state(init_state.name):
          until(pass_final(dimension), TrainingState.GRAD_DESCENT.name)
          if init_state == TrainingState.INIT_RANDOM:
            train.params = random_chained_param_stream()
          else:
            assert params is not None
            train.params = periodic_chained_param_stream(
                params, dimension=dimension
            )
          train.loss = 0.0
          train.emit_loss = False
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
          )
          train.loss = grad_out.loss
          updated = apply_chained_gmoe_grads(
              prev, grad_out.grads, hyperparams.lr
          )
          train.emit_loss = Stream.periodic(
              repeat(False, dimension)
              + repeat(pass_end_word(dimension), hyperparams.max_steps),
              [False],
          )
          train.params = ifthenelse(active_step, updated, prev)
      __output__ = (train.params, train.loss, train.emit_loss)

  return eq.output


def training_machine(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    init_state: TrainingState = TrainingState.INIT_RANDOM,
    hyperparams: HyperParams = HyperParams(),
    dimension: int = DIMENSION,
) -> TrainingOutput:
  """Nested automaton state machine for training mode (init + SGD)."""
  return _gmoe.training_machine(
      dataset,
      params,
      init_state=init_state,
      hyperparams=hyperparams,
      dimension=dimension,
      training_streams_fn=_training_streams,
  )


def hierarchical_model(
    dataset: Sequence[tuple[Sequence[float], float | Sequence[float]]],
    params: GmoeParams[Any, ModelParams[Any, Any]] | None = None,
    *,
    initial_mode: Mode = Mode.TRAINING,
    switch_mode: Stream | None = None,
    train_init_state: TrainingState = TrainingState.INIT_RANDOM,
    hyperparams: HyperParams = HyperParams(),
    dimension: int = DIMENSION,
) -> HierarchicalOutput:
  """High-level automaton machine orchestrating training and inference modes."""
  return _gmoe.hierarchical_model(
      dataset,
      params,
      initial_mode=initial_mode,
      switch_mode=switch_mode,
      train_init_state=train_init_state,
      hyperparams=hyperparams,
      dimension=dimension,
      rnn_fn=rnn_layer,
      rtrl_fn=rnn_perceptron_rtrl,
      training_streams_fn=_training_streams,
  )
