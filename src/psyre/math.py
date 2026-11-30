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
"""Scalar pointwise mathematical stream primitives lifted via `@psyre_comb`.

These wrap Python stdlib math operations for scalar/tuple numeric streams; for
dense NumPy or JAX array streams, use `np.exp`/`np.tanh` (auto-lifted via
NEP-13) or `psyre.jax` operations instead.
"""

from collections.abc import Sequence
import math
import random
from typing import Any

from psyre.common import (  # pylint: disable=g-importing-member,g-multiple-import
    mark_builtin_scalar_op,
    psyre_comb,
)


@psyre_comb(pure=True)
def exp(v):
  """Pointwise exponential stream function."""
  return math.exp(v)


@psyre_comb
def random_stream():
  """Returns a random float in [0.0, 1.0) at each stream step."""
  return random.random()


@psyre_comb(pure=True)
def tanh(v):
  """Pointwise hyperbolic tangent stream function."""
  return math.tanh(v)


@psyre_comb(pure=True)
def top2_softmax(scores: Sequence[float]) -> tuple[float, ...]:
  """Pointwise sparse top-2 softmax over `>= 2` scalar logits.

  Retains the two largest logits (breaking ties in favor of earlier indices)
  and zeroes all remaining entries.

  Args:
    scores: Sequence of at least 2 scalar logits (or a `Stream` / tuple of
      `Stream`s carrying them).

  Returns:
    Tuple of normalized sparse gate weights summing to `1.0`.
  """
  n = len(scores)
  if n < 2:
    raise ValueError(f'top2_softmax requires at least 2 scores, got {n}.')
  top_two = set(sorted(range(n), key=lambda i: (-scores[i], i))[:2])
  s_max = max(scores[i] for i in top_two)
  exps = tuple(
      math.exp(scores[i] - s_max) if i in top_two else 0.0 for i in range(n)
  )
  denom = sum(exps)
  return tuple(e / denom for e in exps)


@psyre_comb(pure=True)
def grad_top2_softmax(
    gates: Sequence[float], dg: Sequence[float]
) -> tuple[float, ...]:
  """Pointwise VJP of `top2_softmax` (`ds_k = g_k * (dg_k - dot(g, dg))`).

  Args:
    gates: Forward sparse top-2 softmax output weights.
    dg: Upstream cotangent vector matching `gates` in length.

  Returns:
    Tuple of logit cotangents matching `gates` in length.
  """
  if len(gates) != len(dg):
    raise ValueError(
        f'grad_top2_softmax length mismatch: {len(gates)} vs {len(dg)}.'
    )
  dot = math.sumprod(gates, dg)
  return tuple(g * (d - dot) for g, d in zip(gates, dg, strict=True))


@psyre_comb(pure=True)
def sumprod(p: Sequence[float], q: Sequence[float]) -> float:
  """Pointwise sum of products `math.sumprod(p, q)` over two sequences."""
  return math.sumprod(p, q)


_NO_Y = object()


def _axpy_tree(alpha: Any, x: Any, y: Any) -> Any:
  """Recursively evaluates `y + alpha * x` (or `alpha * x` if `y is _NO_Y`)."""
  if isinstance(x, tuple):
    cls = type(x)
    if y is _NO_Y:
      gen = (_axpy_tree(alpha, xi, _NO_Y) for xi in x)
    else:
      if type(y) is not cls:  # pylint: disable=unidiomatic-typecheck
        raise TypeError(
            f'axpy container mismatch: {cls.__name__} vs {type(y).__name__}.'
        )
      gen = (_axpy_tree(alpha, xi, yi) for xi, yi in zip(x, y, strict=True))
    if cls is not tuple and hasattr(cls, '_fields'):
      return cls(*gen)
    return tuple(gen)
  if y is _NO_Y:
    return alpha * x
  if isinstance(y, tuple):
    raise TypeError(
        f'axpy container mismatch: {type(x).__name__} vs {type(y).__name__}.'
    )
  return y + alpha * x


@psyre_comb(pure=True)
def axpy(alpha: Any, x: Any, y: Any = None) -> Any:
  """Pointwise `y + alpha * x` (or `alpha * x` when `y is None`).

  Recursively maps across matching nested `tuple` and `NamedTuple` payloads,
  preserving container types.
  """
  return _axpy_tree(alpha, x, _NO_Y if y is None else y)


mark_builtin_scalar_op(exp)
mark_builtin_scalar_op(random_stream)
mark_builtin_scalar_op(tanh)
