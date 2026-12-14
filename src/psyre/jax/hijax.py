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
"""Generic HiJAX interoperability for optional `psyre.jax`.

Soft-imports `jax.experimental.hijax` without touching private `jax._src`
internals so older JAX releases continue working unchanged while newer JAX
releases with HiJAX (`HiType` / `HiPrim`) work first-class across Psyre
streams, `psyre.jax.lift`, `stack_streams`, `unstack_stream`, `batch_streams`,
`vmap`, `grad`, and `fuse_jit_islands` / `jit_graph`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import types
from typing import Any

# pylint: disable=g-import-not-at-top
try:
  import jax
  import jax.numpy as jnp
  import numpy as np
except ImportError as err:  # pragma: no cover
  raise ImportError(
      'psyre.jax requires JAX. Install it with: pip install "psyre[jax]"'
  ) from err

try:
  from jax.experimental import hijax as _jax_hijax
except ImportError:  # pragma: no cover
  _jax_hijax = None

# pylint: disable=g-importing-member,g-multiple-import
from psyre.payload import (
    BUILTIN_SCALAR_TYPES,
    is_block_handle_obj,
    is_callable_target,
    is_lazy_thunk_obj,
    is_sentinel_obj,
    is_stream_obj,
    register_array_like_predicate,
)
# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import

_JAX_TYPEOF: Callable[[Any], Any] | None = getattr(jax, 'typeof', None)
HI_TYPE: type[Any] | None = getattr(_jax_hijax, 'HiType', None)
HI_PRIM_TYPE: type[Any] | None = getattr(_jax_hijax, 'HiPrim', None)
HAS_HIJAX: bool = (
    _jax_hijax is not None
    and _JAX_TYPEOF is not None
    and HI_TYPE is not None
    and HI_PRIM_TYPE is not None
)

_NON_HIVAL_FAST_TYPES = (
    tuple,
    list,
    dict,
    set,
    frozenset,
    slice,
    type,
    types.ModuleType,
    types.FunctionType,
    np.ndarray,
    np.generic,
    jax.Array,
)


def is_hitype(obj: Any) -> bool:
  """Returns True when `obj` is an abstract `hijax.HiType` instance."""
  return bool(HI_TYPE is not None and isinstance(obj, HI_TYPE))


def is_hiprim(obj: Any) -> bool:
  """Returns True when `obj` is a `hijax.HiPrim` instance."""
  return bool(HI_PRIM_TYPE is not None and isinstance(obj, HI_PRIM_TYPE))


def typeof_hival(val: Any) -> Any | None:
  """Returns `jax.typeof(val)` if `val` is a high-level HiJAX value/tracer."""
  if not HAS_HIJAX or _JAX_TYPEOF is None:
    return None
  cls = type(val)
  if (
      cls in BUILTIN_SCALAR_TYPES
      or isinstance(val, _NON_HIVAL_FAST_TYPES)
      or is_stream_obj(val)
      or is_sentinel_obj(val)
      or is_lazy_thunk_obj(val)
      or is_block_handle_obj(val)
      or is_hitype(val)
      or is_hiprim(val)
  ):
    return None
  try:
    aval = _JAX_TYPEOF(val)
  except Exception:  # pylint: disable=broad-exception-caught
    return None
  if getattr(aval, 'is_high', False) and is_hitype(aval):
    return aval
  return None


def is_hival(val: Any) -> bool:
  """Returns True when `val` is a concrete value or tracer of a `HiType`."""
  return typeof_hival(val) is not None


@dataclasses.dataclass(frozen=True)
class HiTypeAdapter:
  """Optional hooks customizing Psyre stream operations for a `HiType` family.

  Attributes:
    stack: `(vals: Sequence[Any], axis: int) -> Any` stacking lane values.
    unstack: `(val: Any, size: int, axis: int) -> tuple[Any, ...]` unstacking.
    slice_axis: `(val: Any, size: int, axis: int, idx: int) -> Any` extracting
      one lane along `axis` (avoids materializing unused lanes inside `jit`).
    get_field: `(val: Any, name: str) -> Any` extracting a named field.
    to_host: `(val: Any) -> Any` converting device buffers to host NumPy values.
  """

  stack: Callable[[Sequence[Any], int], Any] | None = None
  unstack: Callable[[Any, int, int], tuple[Any, ...]] | None = None
  slice_axis: Callable[[Any, int, int, int], Any] | None = None
  get_field: Callable[[Any, str], Any] | None = None
  to_host: Callable[[Any], Any] | None = None


_adapter_registry: dict[type[Any], HiTypeAdapter] = {}


def register_hitype_adapter(
    hitype_cls: type[Any],
    *,
    stack: Callable[[Sequence[Any], int], Any] | None = None,
    unstack: Callable[[Any, int, int], tuple[Any, ...]] | None = None,
    slice_axis: Callable[[Any, int, int, int], Any] | None = None,
    get_field: Callable[[Any, str], Any] | None = None,  # pylint: disable=redefined-outer-name
    to_host: Callable[[Any], Any] | None = None,  # pylint: disable=redefined-outer-name
) -> type[Any]:
  """Registers optional Psyre stream hooks for `hitype_cls` (MRO-inherited)."""
  if not isinstance(hitype_cls, type):
    raise TypeError(
        'register_hitype_adapter expects a class, got '
        f'{type(hitype_cls).__name__}.'
    )
  for label, fn in (
      ('stack', stack),
      ('unstack', unstack),
      ('slice_axis', slice_axis),
      ('get_field', get_field),
      ('to_host', to_host),
  ):
    if fn is not None and not is_callable_target(fn):
      raise TypeError(f'{label} hook must be callable or None.')
  _adapter_registry[hitype_cls] = HiTypeAdapter(
      stack=stack,
      unstack=unstack,
      slice_axis=slice_axis,
      get_field=get_field,
      to_host=to_host,
  )
  return hitype_cls


def unregister_hitype_adapter(hitype_cls: type[Any]) -> None:
  """Removes any registered `HiTypeAdapter` for `hitype_cls`."""
  _adapter_registry.pop(hitype_cls, None)


def get_hitype_adapter(aval_or_cls: Any) -> HiTypeAdapter | None:
  """Looks up the nearest registered `HiTypeAdapter` along `MRO`."""
  if not _adapter_registry:
    return None
  cls = aval_or_cls if isinstance(aval_or_cls, type) else type(aval_or_cls)
  for base in cls.__mro__:
    adapter = _adapter_registry.get(base)
    if adapter is not None:
      return adapter
  return None


def _resolve_rank_change(
    aval: Any, size: int, axis: int, *, increase: bool
) -> tuple[Any, Any]:
  """Resolves `(new_aval, spec)` via `inc_rank`/`dec_rank`."""
  method_name = 'inc_rank' if increase else 'dec_rank'
  rank_fn = getattr(aval, method_name, None)
  if rank_fn is None:
    raise TypeError(
        f'HiType {type(aval).__name__} does not implement {method_name}(); '
        'register a stack/unstack hook via register_hitype_adapter().'
    )
  spec_candidates: list[Any] = []
  if axis == 0 and hasattr(aval, 'leading_axis_spec'):
    try:
      lead_spec = aval.leading_axis_spec()
    except NotImplementedError:
      lead_spec = None
    if lead_spec is not None:
      spec_candidates.append(lead_spec)
  if axis not in spec_candidates:
    spec_candidates.append(axis)
  last_err: Exception | None = None
  for spec in spec_candidates:
    try:
      return rank_fn(size, spec), spec
    except (
        TypeError,
        ValueError,
        NotImplementedError,
        AssertionError,
        AttributeError,
    ) as err:
      last_err = err
  raise TypeError(
      f'HiType {aval!r} could not apply {method_name}(size={size}, '
      f'axis={axis}); register a custom adapter via '
      'psyre.jax.register_hitype_adapter().'
  ) from last_err


if HAS_HIJAX:

  class _GenericStackHiPrim(_jax_hijax.HiPrim):  # type: ignore[misc]
    """Tracing-safe generic `stack` over lowered `HiType` buffers."""

    def __init__(self, in_avals: tuple[Any, ...], out_aval: Any, axis: int):
      self.in_avals = in_avals
      self.out_aval = out_aval
      self.params = {'axis': axis}
      super().__init__()

    def expand(self, *hi_vals: Any) -> Any:
      axis = self.params['axis']
      lo_lists = [
          aval.lower_val(v) for aval, v in zip(self.in_avals, hi_vals)
      ]
      num_lo = len(lo_lists[0])
      stacked_lo = []
      for k in range(num_lo):
        items = [lo[k] for lo in lo_lists]
        if is_hival(items[0]):
          stacked_lo.append(stack_hivals(items, axis=axis))
        else:
          stacked_lo.append(jnp.stack(items, axis=axis))
      return self.out_aval.raise_val(*stacked_lo)

  class _GenericSliceAxisHiPrim(_jax_hijax.HiPrim):  # type: ignore[misc]
    """Tracing-safe generic lane extraction along `axis` for `HiType`."""

    def __init__(
        self,
        in_aval: Any,
        out_aval: Any,
        *,
        size: int,
        axis: int,
        idx: int,
    ):
      self.in_avals = (in_aval,)
      self.out_aval = out_aval
      self.params = {'size': size, 'axis': axis, 'idx': idx}
      super().__init__()

    def expand(self, hi_val: Any) -> Any:
      axis = self.params['axis']
      size = self.params['size']
      idx = self.params['idx']
      lo_vals = self.in_avals[0].lower_val(hi_val)
      sliced_lo: list[Any] = []
      for arr in lo_vals:
        if is_hival(arr):
          sliced_lo.append(slice_hival_axis(arr, size=size, axis=axis, idx=idx))
          continue
        moved = jnp.moveaxis(arr, axis, 0)
        if moved.shape[0] != size:
          raise ValueError(
              f'unstack_stream expected axis {axis} size {size}, got '
              f'lowered buffer shape {arr.shape}.'
          )
        sliced_lo.append(moved[idx])
      return self.out_aval.raise_val(*sliced_lo)

else:  # pragma: no cover
  _GenericStackHiPrim = None  # pylint: disable=invalid-name
  _GenericSliceAxisHiPrim = None  # pylint: disable=invalid-name


def _normalize_logical_axis(
    aval: Any, axis: int, *, rank_delta: int = 0
) -> int:
  """Normalizes negative `axis` against `aval.shape` when available."""
  if axis >= 0:
    return axis
  shape = getattr(aval, 'shape', None)
  if isinstance(shape, tuple):
    rank = len(shape) + rank_delta
    if -rank <= axis < rank:
      return axis + rank
    raise ValueError(
        f'axis {axis} is out of bounds for HiType {aval!r} (rank {rank}).'
    )
  return axis


def _check_lo_rank_compat(
    in_aval: Any, out_aval: Any, size: int, axis: int, *, increase: bool
) -> None:
  """Verifies generic per-buffer stack/slice matches `out_aval.lo_ty()`."""
  rank_method = 'inc_rank' if increase else 'dec_rank'
  hook_label = 'stack' if increase else 'unstack/slice_axis'
  verb = 'stack' if increase else 'slice'
  action = 'stacking' if increase else 'unstacking'
  in_lo_tys = in_aval.lo_ty()
  out_lo_tys = out_aval.lo_ty()
  if len(in_lo_tys) != len(out_lo_tys):
    raise TypeError(
        f'HiType {type(in_aval).__name__} changed lowered buffer count on '
        f'{rank_method}(); register a custom {hook_label} hook via '
        'register_hitype_adapter().'
    )
  for in_ty, out_ty in zip(in_lo_tys, out_lo_tys):
    in_shape = getattr(in_ty, 'shape', None)
    out_shape = getattr(out_ty, 'shape', None)
    if not isinstance(in_shape, tuple) or not isinstance(out_shape, tuple):
      continue
    eff_axis = (
        axis + len(in_shape) + (1 if increase else 0) if axis < 0 else axis
    )
    in_bounds = (
        0 <= eff_axis <= len(in_shape)
        if increase
        else 0 <= eff_axis < len(in_shape)
    )
    if not in_bounds:
      raise TypeError(
          f'Cannot {verb} lowered buffer shape {in_shape} along axis {axis}; '
          f'register a custom {hook_label} hook via register_hitype_adapter().'
      )
    if not increase and in_shape[eff_axis] != size:
      raise ValueError(
          f'unstack_stream expected axis {axis} size {size}, got '
          f'lowered buffer shape {in_shape}.'
      )
    expected = (
        in_shape[:eff_axis] + (size,) + in_shape[eff_axis:]
        if increase
        else in_shape[:eff_axis] + in_shape[eff_axis + 1 :]
    )
    if expected != out_shape:
      raise TypeError(
          f'Default HiType {action} produces buffer shape {expected} instead '
          f'of {out_shape}; register a custom {hook_label} hook via '
          'register_hitype_adapter().'
      )


def _adapter_unstack(
    adapter: HiTypeAdapter, val: Any, size: int, axis: int
) -> tuple[Any, ...]:
  assert adapter.unstack is not None
  lanes = tuple(adapter.unstack(val, size, axis))
  if len(lanes) != size:
    raise ValueError(
        f'HiType adapter unstack returned {len(lanes)} lanes, expected {size}.'
    )
  return lanes


def stack_hivals(vals: Sequence[Any], axis: int = 0) -> Any:
  """Stacks a non-empty sequence of `HiType` values/tracers along `axis`."""
  if not vals:
    raise ValueError('stack_hivals requires at least one value.')
  avals = tuple(typeof_hival(v) for v in vals)
  if any(a is None for a in avals):
    raise TypeError(
        'Cannot mix HiType values with plain arrays in stack_streams(); '
        'convert all lanes to the same HiType or plain jax.Array first.'
    )
  first_aval = avals[0]
  if any(a != first_aval for a in avals[1:]):
    raise TypeError(
        'stack_streams() requires all HiType lanes to have matching abstract '
        f'types; got {avals!r}.'
    )
  adapter = get_hitype_adapter(first_aval)
  if adapter is not None and adapter.stack is not None:
    return adapter.stack(vals, axis)
  norm_axis = _normalize_logical_axis(first_aval, axis, rank_delta=1)
  out_aval, _ = _resolve_rank_change(
      first_aval, len(vals), norm_axis, increase=True
  )
  _check_lo_rank_compat(
      first_aval, out_aval, len(vals), norm_axis, increase=True
  )
  assert _GenericStackHiPrim is not None
  return _GenericStackHiPrim(avals, out_aval, norm_axis)(*vals)


def slice_hival_axis(val: Any, size: int, axis: int, idx: int) -> Any:
  """Extracts lane `idx` of `size` along `axis` from a `HiType` value/tracer."""
  if size < 1:
    raise ValueError(f'slice_hival_axis size must be >= 1, got {size!r}.')
  if not -size <= idx < size:
    raise IndexError(
        f'slice_hival_axis idx {idx} out of range for size {size}.'
    )
  if idx < 0:
    idx += size
  aval = typeof_hival(val)
  if aval is None:
    raise TypeError(f'Expected a HiType value, got {type(val).__name__}.')
  adapter = get_hitype_adapter(aval)
  if adapter is not None:
    if adapter.slice_axis is not None:
      return adapter.slice_axis(val, size, axis, idx)
    if adapter.unstack is not None:
      return _adapter_unstack(adapter, val, size, axis)[idx]
  norm_axis = _normalize_logical_axis(aval, axis, rank_delta=0)
  out_aval, _ = _resolve_rank_change(aval, size, norm_axis, increase=False)
  _check_lo_rank_compat(aval, out_aval, size, norm_axis, increase=False)
  assert _GenericSliceAxisHiPrim is not None
  return _GenericSliceAxisHiPrim(
      aval, out_aval, size=size, axis=norm_axis, idx=idx
  )(val)


def unstack_hival(val: Any, size: int, axis: int = 0) -> tuple[Any, ...]:
  """Unstacks a `HiType` value/tracer into `size` lanes along `axis`."""
  if size < 1:
    raise ValueError(f'unstack_hival size must be >= 1, got {size!r}.')
  aval = typeof_hival(val)
  if aval is None:
    raise TypeError(f'Expected a HiType value, got {type(val).__name__}.')
  adapter = get_hitype_adapter(aval)
  if adapter is not None and adapter.unstack is not None:
    return _adapter_unstack(adapter, val, size, axis)
  return tuple(slice_hival_axis(val, size, axis, i) for i in range(size))


def get_field(val: Any, attr: str) -> Any:
  """Reads field/property `attr` from a `HiType` (or container) value/tracer."""
  aval = typeof_hival(val)
  if aval is not None:
    adapter = get_hitype_adapter(aval)
    if adapter is not None and adapter.get_field is not None:
      return adapter.get_field(val, attr)
  return getattr(val, attr)


def to_host(val: Any) -> Any:
  """Materializes a `HiType` or plain JAX value to host NumPy array(s).

  Works around `jax.device_get` silently skipping component buffers inside
  atomic `HiType` PyTree leaves: uses any registered `HiTypeAdapter.to_host`,
  then `__array__`, and finally falls back to lowering via `aval.lower_val()`
  and converting each lowered buffer with `np.asarray`.

  Args:
    val: A `HiType` value or plain JAX/NumPy array.

  Returns:
    A host NumPy array (or tuple of host NumPy arrays for multi-buffer
    `HiType`s without a custom `to_host` adapter or `__array__`).
  """
  aval = typeof_hival(val)
  if aval is None:
    return np.asarray(val)
  adapter = get_hitype_adapter(aval)
  if adapter is not None and adapter.to_host is not None:
    return adapter.to_host(val)
  if hasattr(type(val), '__array__'):
    return np.asarray(val)
  lo_vals = aval.lower_val(val)
  host_lo = tuple(to_host(lo) for lo in lo_vals)
  return host_lo[0] if len(host_lo) == 1 else host_lo


def block_until_ready(tree: Any) -> Any:
  """Synchronizes all JAX arrays, including component buffers of `HiType`s."""

  def _sync_leaf(leaf: Any) -> Any:
    aval = typeof_hival(leaf)
    if aval is not None:
      if hasattr(leaf, 'block_until_ready'):
        leaf.block_until_ready()
      else:
        for lo in aval.lower_val(leaf):
          block_until_ready(lo)
      return leaf
    if isinstance(leaf, jax.Array):
      return jax.block_until_ready(leaf)
    return leaf

  return jax.tree_util.tree_map(_sync_leaf, tree)


if HAS_HIJAX:
  register_array_like_predicate(is_hival)
