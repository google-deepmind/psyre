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
"""Backpropagation through time with a recurrence through `post`.

A 1-layer scalar RNN, `h[t] = tanh(wxh * x[t] + whh * h[t - 1] + bh)`, trained
by gradient descent on sequences of `dimension` ticks, one sequence per pass,
with backpropagation through time (BPTT) written as recurrences through `post`
(Potop-Butucaru, Cohen, Plotkin & Pompougnac, 2023, arXiv:2311.16977):

- **One forward cell** (`grad_rnn_layer`): the state is on a cycle through
  `fby`, `h_prev = fby(0.0, h)`, restarted from `0.0` by a reset at the first
  tick of each pass.
- **One reverse cell** (`grad_rnn_layer`): the gradient is on a cycle through
  `post`, `dz = (dy + post(whh * dz)) * (1 - h * h)`, where `post(v)` is `v` at
  the next tick. At the last tick of a pass, `merge` takes `0.0` without reading
  `post`: the recurrence starts there and runs back to the first tick of the
  pass.
- **The recursive `backfill`**, `o = merge(end, when(end, i), whennot(end,
  post(o)))`: carries the value of `i` at the last tick of a pass back to every
  tick of the pass. `pass_sum` uses it to hold the sum of a gradient over a
  pass at every tick of that pass.
- **Two parameter-update variants side by side**:
  - `train`: uses the recursive `backfill` (`pass_sum`) to hold the summed
    gradients and updated parameters across every tick of a pass and delays
    them by one pass with `fby_pytree(..., n=dimension)` (`O(dimension)`
    parameter state) — a `Domain.SCOTT` showcase where partial passes refine
    monotonically across `Scheduler.open()` / `resume()`.
  - `train_auto`: computes summed gradients and SGD updates once per pass on
    `every(dimension, phase=dimension - 1)` and bridges them onto the next pass
    start (`every(dimension) >> f(t)*`) via `auto()`, letting `check_clocks()`
    infer a single cycle-breaking 1-slot buffer per parameter (`O(1)` state
    independent of `dimension`, no `backfill`).

Run the programs of this file with
`Scheduler.run(..., timing=Timing.SYNC, domain=Domain.SCOTT)`; under
`Domain.KAHN` the causality check rejects a cycle through `post`. Only `merge`,
`when` and `whennot` cut such a cycle; `ifthenelse` reads both of its branches,
and `post` reads across a reset.
"""

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    auto,
    current,
    fby,
    ifthenelse,
    merge,
    post,
    prefix_sum,
    psyre_node,
    reset,
    when,
    whennot,
)
from psyre.common_primitives import fby_pytree
from psyre.math import tanh
from psyre.periodic_clock import delay, every
from psyre.stream import Stream

# pylint: enable=g-importing-member,g-multiple-import

DIMENSION = 5
DEFAULT_LEARNING_RATE = 0.1


class RnnParams[T](NamedTuple):
  """Parameters `(wxh, whh, bh)` of the 1-layer recurrent neural network."""

  wxh: T
  whh: T
  bh: T

  def map[U](
      self, fn: Callable[..., U], *others: 'RnnParams[Any]'
  ) -> 'RnnParams[U]':
    """Applies `fn` field-wise across `self` and any parallel `RnnParams`."""
    return RnnParams(*(fn(*col) for col in zip(self, *others)))


class TrainingOutput(NamedTuple):
  """Output streams of `train` and `train_auto`.

  In `train` (`backfill` variant), `h`, `grads`, `params`, and `updated` are on
  the base clock and `loss` is on `every(dimension, phase=dimension - 1)`. In
  `train_auto` (`auto()` variant), `h` and `params` are on the base clock while
  `loss`, `grads`, and `updated` are on `every(dimension, phase=dimension - 1)`.
  """

  h: Stream
  loss: Stream
  grads: RnnParams[Stream]
  params: RnnParams[Stream]
  updated: RnnParams[Stream]


def pass_start(dimension: int = DIMENSION) -> Stream:
  """Emits `True` on the first tick of every `dimension`-tick pass."""
  return Stream(every(dimension))


def pass_end(dimension: int = DIMENSION) -> Stream:
  """Emits `True` on the last tick of every `dimension`-tick pass."""
  return Stream(every(dimension, phase=dimension - 1))


@psyre_node('backfill')
def backfill(stream: Stream, end: Stream) -> Stream:
  """Holds at each tick the value of `stream` at the next `end` tick.

  At an `end` tick, `out` is `stream`; at any other tick it is `out` at the
  next tick, through `post`. `merge` reads only the input it selects, so `out`
  at an `end` tick needs no later tick.

  Args:
    stream: Values to carry back.
    end: `True` at the ticks whose value of `stream` is carried back.

  Returns:
    The stream `out`, which needs `Domain.SCOTT`.
  """
  out = merge(end, when(end, stream), whennot(end, post(lambda: out)))
  return out


def pass_sum(g: Stream, *, start: Stream, end: Stream) -> Stream:
  """Holds at every tick of a pass the sum of `g` over that pass."""
  with reset(start):
    running = prefix_sum(g)
  return backfill(running, end)


def rnn_cell(x: Any, h_prev: Any, params: RnnParams[Any]) -> Stream:
  """One tick of the cell: `tanh(wxh * x + whh * h_prev + bh)`."""
  return tanh(params.wxh * x + params.whh * h_prev + params.bh)


@psyre_node('grad_rnn_layer')
def grad_rnn_layer(
    x: Stream,
    params: RnnParams[Any],
    dy: Any,
    *,
    start: Stream,
    end: Stream,
) -> tuple[Stream, Stream, RnnParams[Stream]]:
  """Computes the forward and reverse pass of the layer, one cell each.

  Args:
    x: Input of the layer.
    params: Parameters of the cell, constant over a pass.
    dy: Gradient of the loss with respect to `h` at each tick (a stream, a
      constant, or a thunk such as `lambda: dy` when `dy` depends on `h`).
    start: `True` at the first tick of each pass.
    end: `True` at the last tick of each pass.

  Returns:
    `(h, dz, grads)`: the state `h`, the gradient `dz` of the loss with
    respect to the input of `tanh`, and the gradients of the parameters at
    each tick (their sum over a pass is the gradient of the pass).
  """
  # Forward: `h` at tick t - 1 enters the cell at tick t, through `fby`. The
  # reset restarts `fby` from `0.0` at the first tick of each pass.
  with reset(start):
    h_prev = fby(0.0, lambda: h, name='h_prev')
  h = rnn_cell(x, h_prev, params)
  # Backward: `h` at tick t enters the cell at tick t + 1 with weight `whh`,
  # so its gradient receives `whh * dz` from tick t + 1, through `post`. At the
  # last tick of a pass, `merge` takes `0.0` and does not read `post`.
  dh_next = merge(end, 0.0, whennot(end, post(lambda: dz * params.whh)))
  dz = (dy + dh_next) * (1.0 - h * h)
  return h, dz, RnnParams(wxh=dz * x, whh=dz * h_prev, bh=dz)


def pass_dimension(samples: Sequence[tuple[Sequence[float], float]]) -> int:
  """Returns the common length of the input sequences of `samples`."""
  if not samples:
    raise ValueError('samples must be non-empty.')
  lengths = {len(x_seq) for x_seq, _ in samples}
  if len(lengths) != 1 or 0 in lengths:
    raise ValueError(
        f'Input sequences must share one length >= 1, got {sorted(lengths)}.'
    )
  return lengths.pop()


def _sample_streams(
    samples: Sequence[tuple[Sequence[float], float]],
) -> tuple[int, Stream, Stream, Stream, Stream]:
  """Builds `(dimension, start, end, x, y)` streams for `samples`."""
  dimension = pass_dimension(samples)
  start, end = pass_start(dimension), pass_end(dimension)
  x_values, y_values = [], []
  for x_seq, target in samples:
    x_values.extend(x_seq)
    y_values.extend([float(target)] * dimension)
  x = Stream.periodic([], x_values, name='x')
  y = Stream.periodic([], y_values, name='y')
  return dimension, start, end, x, y


def train(
    samples: Sequence[tuple[Sequence[float], float]],
    init: RnnParams[float],
    *,
    lr: float = DEFAULT_LEARNING_RATE,
) -> TrainingOutput:
  """Trains the layer by gradient descent using `backfill` (`Domain.SCOTT`).

  Pass `p` reads sample `p % len(samples)`: its input sequence `x_seq`, one
  value per tick, and its target `y`. The loss of a pass is `(h - y)**2` at its
  last tick. A run of `k * dimension` ticks performs `k` updates.

  Args:
    samples: `(x_seq, y)` examples; every `x_seq` has `dimension` values.
    init: Parameters of the first pass.
    lr: Learning rate.

  Returns:
    A `TrainingOutput`: the state `h`; the loss, present at the last tick of
    each pass; and, at every tick of a pass, the gradients summed over the
    pass, the parameters of the pass, and the parameters after its update.
  """
  dimension, start, end, x, y = _sample_streams(samples)
  # The parameters of a pass are the updated parameters of the previous pass.
  params = fby_pytree(init, lambda: updated, n=dimension, name='params')
  h, _, grads = grad_rnn_layer(x, params, lambda: dy, start=start, end=end)
  # The gradient of the loss with respect to `h`: `2 * (h - y)` at the last
  # tick of a pass, `0.0` at the other ticks.
  err = h - y
  dy = ifthenelse(end, 2.0 * err, 0.0)
  # The gradients of a pass, at every tick of it, once its last tick is known.
  pass_grads = grads.map(lambda g: pass_sum(g, start=start, end=end))
  updated = params.map(lambda p, g: p - lr * g, pass_grads)
  return TrainingOutput(
      h=h,
      loss=when(end, err * err, name='loss'),
      grads=pass_grads,
      params=params,
      updated=updated,
  )


def train_auto(
    samples: Sequence[tuple[Sequence[float], float]],
    init: RnnParams[float],
    *,
    lr: float = DEFAULT_LEARNING_RATE,
) -> TrainingOutput:
  """Trains the layer by gradient descent using `auto()` (`O(1)` state).

  Accumulates gradients to pass-end and bridges `updated` onto the next pass
  start via `auto()`, inferring a 1-slot cycle-breaking buffer per parameter
  without `backfill`.

  Args:
    samples: `(x_seq, y)` examples; every `x_seq` has `dimension` values.
    init: Parameters of the first pass.
    lr: Learning rate.

  Returns:
    A `TrainingOutput`: `h` and `params` on `base`, and `loss`, `grads`, and
    `updated` on `every(dimension, phase=dimension - 1)`.
  """
  dimension, start, end, x, y = _sample_streams(samples)
  next_start = every(dimension) >> delay(1)
  next_start_s = Stream(next_start)
  prev_updated = auto(
      RnnParams(lambda: updated.wxh, lambda: updated.whh, lambda: updated.bh),
      to=next_start,
      name='params_auto',
  )
  params = init.map(
      lambda p0, p_prev: current(next_start_s, p_prev, default=p0),
      prev_updated,
  )
  h, _, grads = grad_rnn_layer(x, params, lambda: dy, start=start, end=end)
  err = h - y
  dy = ifthenelse(end, 2.0 * err, 0.0)
  with reset(start):
    running = grads.map(prefix_sum)
  pass_grads = running.map(lambda g: when(end, g))
  updated = params.map(lambda p, g: when(end, p) - lr * g, pass_grads)
  return TrainingOutput(
      h=h,
      loss=when(end, err * err, name='loss'),
      grads=pass_grads,
      params=params,
      updated=updated,
  )
