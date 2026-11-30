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
"""Semantics-independent pure combinational Psyre stream primitives.

Re-exported by both `psyre.sync_primitives` and `psyre.kahn_primitives` so
stateless `@psyre_comb(pure=True)` and PyTree packing primitives are defined
once and shared identically across `Semantics.SYNC` and `Semantics.KAHN`.
"""

from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    emit_comb_node,
    make_comb_step_func,
    mark_builtin_scalar_op,
    psyre_comb,
)
from psyre.payload import (
    DynamicSlot,
    PyTreeSpec,
    compile_pytree_spec,
    validate_positive_int,
)
from psyre.stream import resolve_stream, wrap_const_literals

# pylint: enable=g-importing-member,g-multiple-import

__all__ = (
    'ifthenelse',
    'is_',
    'is_not',
    'pack_stream',
    'to_bool',
    'to_float',
    'to_int',
    'unpack_stream',
)


@psyre_comb(pure=True, prepare=wrap_const_literals, static_literals=False)
def ifthenelse(c, t, f):
  """Length-preserving strictly scalar multiplexer (`t if c else f`).

  Evaluates `c` as a Python scalar truth value. For elementwise selection over
  NumPy or JAX boolean arrays, use `np.where`, `jnp.where`, or `jax.lax.select`
  instead.
  """
  return t if c else f


@psyre_comb(pure=True, prepare=wrap_const_literals, static_literals=False)
def is_(a, b):
  """Pointwise object-identity test (`a is b`)."""
  return a is b


@psyre_comb(pure=True, prepare=wrap_const_literals, static_literals=False)
def is_not(a, b):
  """Pointwise negated object-identity test (`a is not b`)."""
  return a is not b


@psyre_comb(pure=True, prepare=wrap_const_literals, static_literals=False)
def to_float(x):
  """Pointwise scalar conversion to Python `float` (`float(x)`)."""
  return float(x)


@psyre_comb(pure=True, prepare=wrap_const_literals, static_literals=False)
def to_int(x):
  """Pointwise scalar conversion to Python `int` (`int(x)`)."""
  return int(x)


@psyre_comb(pure=True, prepare=wrap_const_literals, static_literals=False)
def to_bool(x):
  """Pointwise scalar conversion to Python `bool` (`bool(x)`)."""
  return bool(x)


mark_builtin_scalar_op(is_)
mark_builtin_scalar_op(is_not)
mark_builtin_scalar_op(to_float)
mark_builtin_scalar_op(to_int)
mark_builtin_scalar_op(to_bool)


@psyre_comb(pure=True, static_literals=True)
def pack_stream(tree):
  """Packs a tuple or PyTree of `Stream`s into a single `Stream`."""
  return tree


def _flatten_pytree(val: Any, *, tree_spec: PyTreeSpec) -> Any:
  leaves = tree_spec.flatten_up_to(val)
  return leaves[0] if len(leaves) == 1 else tuple(leaves)


_UNPACK_STEP_FUNC = make_comb_step_func(
    _flatten_pytree, name='unpack_stream', pure=True
)


def unpack_stream(stream: Any, spec: Any, *, name: str = '') -> Any:
  """Unpacks a `Stream` carrying a tuple or PyTree into projected `Stream`s."""
  if isinstance(spec, int):
    validate_positive_int(spec, 'unpack_stream spec')
    target = resolve_stream(stream)
    return tuple(
        target.__getitem__(i, name=f'{name}[{i}]') if name else target[i]
        for i in range(spec)
    )
  tree_spec = (
      spec if isinstance(spec, PyTreeSpec) else compile_pytree_spec(spec)
  )
  target = resolve_stream(stream)
  if tree_spec.num_leaves == 0:
    return tree_spec.unflatten(())
  if isinstance(tree_spec.template, DynamicSlot):
    return target
  emitted = emit_comb_node(
      _UNPACK_STEP_FUNC,
      (target,),
      {'tree_spec': tree_spec},
      name=name or 'unpack_stream',
      nout=tree_spec.num_leaves,
  )
  leaves = (emitted,) if tree_spec.num_leaves == 1 else emitted
  return tree_spec.unflatten(leaves)
