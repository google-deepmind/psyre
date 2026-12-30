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
"""Optional JAX stream-lifting module (`psyre.jax`).

Install JAX support (including `psyre.jax.lax`) via ``pip install
"psyre[jax]"``. Exposes lifted `jax.lax` (`lax`), `jax.numpy` (`jnp` / `numpy`),
`jax.nn` (`nn`), `jax.random` (`random`), `jax.scipy` (`scipy`), explicit
backend conversion adapters (`to_jax`, `to_numpy`), PyTree bridging
(`register_jax_pytree`), lifting-time transformations (`lift_transform`, `vmap`,
`grad`, `value_and_grad`, `pack_stream`, `unpack_stream`, `stack_streams`,
`unstack_stream`, `batch_streams`, `rewrite_dtype`), and lazy `jax.jit` /
convex island fusion (`jit`, `jit_graph`, `fuse_jit_islands`).

Core `psyre` remains pure stdlib with no JAX or NumPy dependency.
"""

from __future__ import annotations

# pylint: disable=g-import-not-at-top,g-statement-before-imports
# pylint: disable=g-importing-member,g-multiple-import
try:
  import jax as _jax
  import numpy as _np
except ImportError as err:  # pragma: no cover
  raise ImportError(
      'psyre.jax requires JAX. Install it with: pip install "psyre[jax]"'
  ) from err

from psyre.jax import hijax
from psyre.jax import lax
from psyre.jax.hijax import (
    HiTypeAdapter,
    block_until_ready,
    get_hitype_adapter,
    is_hiprim,
    is_hitype,
    is_hival,
    register_hitype_adapter,
    to_host,
    unregister_hitype_adapter,
)
from psyre.jax.jit import (
    JitIslandInfo,
    fuse_jit_islands,
    jit,
    jit_graph,
)
from psyre.jax.ops import (
    get_primitive,
    is_jax_step_func,
    lift,
    make_hijax_namespace,
    nn,
    numpy,
    random,
    register_jax_pytree,
    scipy,
    to_jax,
    to_numpy,
)
from psyre.jax.transforms import (
    BatchError,
    batch_streams,
    field,
    grad,
    lift_transform,
    pack_stream,
    rewrite_dtype,
    rewrite_types,
    stack_streams,
    unpack_stream,
    unpack_struct,
    unstack_stream,
    value_and_grad,
    vmap,
)
from psyre.lifting import LiftedNamespace

# pylint: enable=g-import-not-at-top,g-statement-before-imports
# pylint: enable=g-importing-member,g-multiple-import

del _jax, _np

# Alias matching canonical `import jax.numpy as jnp` convention.
jnp = numpy

__all__ = (
    'BatchError',
    'HiTypeAdapter',
    'JitIslandInfo',
    'LiftedNamespace',
    'batch_streams',
    'block_until_ready',
    'field',
    'fuse_jit_islands',
    'get_hitype_adapter',
    'get_primitive',
    'grad',
    'hijax',
    'is_hiprim',
    'is_hitype',
    'is_hival',
    'is_jax_step_func',
    'jit',
    'jit_graph',
    'jnp',
    'lax',
    'lift',
    'lift_transform',
    'make_hijax_namespace',
    'nn',
    'numpy',
    'pack_stream',
    'random',
    'register_hitype_adapter',
    'register_jax_pytree',
    'rewrite_dtype',
    'rewrite_types',
    'scipy',
    'stack_streams',
    'to_host',
    'to_jax',
    'to_numpy',
    'unpack_stream',
    'unpack_struct',
    'unregister_hitype_adapter',
    'unstack_stream',
    'value_and_grad',
    'vmap',
)
