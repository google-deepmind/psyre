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
"""First-order payload, array/scalar inspection, PyTree, and call-plan helpers.

Dependency-free leaf module used across core `psyre` and optional backends
(`psyre.numpy`, `psyre.jax`) without importing `numpy` or `jax` (array checks
inspect only `.shape` and `.dtype` metadata so device buffers never sync to
host).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import dataclasses
import enum
import functools
import inspect
import itertools
import math
import types
from typing import Any

STREAM_MARKER_ATTR = '_psyre_is_stream'
SENTINEL_MARKER_ATTR = '_psyre_is_sentinel'
LAZY_THUNK_MARKER_ATTR = '_psyre_is_lazy_thunk'
BLOCK_HANDLE_MARKER_ATTR = '_psyre_is_block_handle'
CALL_PLAN_KWARG = '_psyre_call_plan'

BUILTIN_SCALAR_TYPES = frozenset({
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    bytearray,
})

_ENUM_STANDARD_CMP = (
    ('__eq__', (object.__eq__, int.__eq__, str.__eq__, enum.Enum.__eq__)),
    ('__ne__', (object.__ne__, int.__ne__, str.__ne__, enum.Enum.__ne__)),
    ('__lt__', (object.__lt__, int.__lt__, str.__lt__)),
    ('__le__', (object.__le__, int.__le__, str.__le__)),
    ('__gt__', (object.__gt__, int.__gt__, str.__gt__)),
    ('__ge__', (object.__ge__, int.__ge__, str.__ge__)),
)

NUMPY_UFUNC_METHODS = frozenset(
    {'__call__', 'reduce', 'accumulate', 'reduceat', 'outer'}
)
MUTATING_NUMPY_FUNCS = frozenset(
    {'copyto', 'fill_diagonal', 'place', 'put', 'put_along_axis', 'putmask'}
)
_IMPURE_NUMPY_FUNC_NAMES = frozenset({
    'empty',
    'empty_like',
    'fromfile',
    'genfromtxt',
    'load',
    'loadtxt',
    'memmap',
    'save',
    'savetxt',
    'savez',
    'savez_compressed',
    'tofile',
})
_NON_SYNC_FUNC_FLAGS = (
    inspect.CO_VARARGS
    | inspect.CO_VARKEYWORDS
    | inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ITERABLE_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
)
_QR_PAIR_MODES = frozenset({'reduced', 'complete', 'raw', 'full', 'f'})

PyTreeFlattenFn = Callable[[Any], tuple[Sequence[Any], Any]]
PyTreeUnflattenFn = Callable[[Any, Sequence[Any]], Any]
NoutSpec = int | Callable[[tuple[Any, ...], Mapping[str, Any]], int]

_pytree_registry: dict[
    type[Any], tuple[PyTreeFlattenFn, PyTreeUnflattenFn]
] = {}
_array_like_predicates: list[Callable[[Any], bool]] = []


def register_array_like_predicate(pred: Callable[[Any], bool]) -> None:
  """Registers a predicate recognizing custom array-like objects."""
  if not is_callable_target(pred):
    raise TypeError('pred must be callable.')
  if pred not in _array_like_predicates:
    _array_like_predicates.append(pred)


def unregister_array_like_predicate(pred: Callable[[Any], bool]) -> None:
  """Unregisters a previously registered custom array-like predicate."""
  try:
    _array_like_predicates.remove(pred)
  except ValueError:
    pass


def is_registered_array_like(value: Any) -> bool:
  """Returns True when any registered array-like predicate accepts `value`."""
  if not _array_like_predicates:
    return False
  for pred in _array_like_predicates:
    try:
      if pred(value):
        return True
    except Exception:  # pylint: disable=broad-exception-caught
      continue
  return False


def get_pytree_node(
    cls: type[Any],
) -> tuple[PyTreeFlattenFn, PyTreeUnflattenFn] | None:
  """Returns registered `(flatten, unflatten)` hooks for `cls`, or `None`."""
  return _pytree_registry.get(cls)


def is_stream_obj(value: Any) -> bool:
  """Returns True when `value` is a Psyre `Stream` (avoids circular import)."""
  return bool(getattr(type(value), STREAM_MARKER_ATTR, False))


def is_sentinel_obj(value: Any) -> bool:
  """Returns True when `value` is an internal sentinel (`Absent`/`Bottom`)."""
  return bool(getattr(type(value), SENTINEL_MARKER_ATTR, False))


def is_lazy_thunk_obj(value: Any) -> bool:
  """Returns True if `value` is a `LazyThunk` proxy (no circular import)."""
  return bool(getattr(type(value), LAZY_THUNK_MARKER_ATTR, False))


def is_block_handle_obj(value: Any) -> bool:
  """Returns True if `value` is a `BlockHandle` namespace."""
  return bool(getattr(type(value), BLOCK_HANDLE_MARKER_ATTR, False))


def is_callable_target(value: Any) -> bool:
  """Returns True when `value` is callable and not a deferred `LazyThunk`."""
  return callable(value) and not is_lazy_thunk_obj(value)


def zero_sign_key(value: Any) -> Any:
  """Returns a hashable signed-zero discriminator for float/complex scalars."""
  if isinstance(value, float):
    return math.copysign(1.0, value) if value == 0.0 else 0.0
  if isinstance(value, complex):
    return (
        math.copysign(1.0, value.real) if value.real == 0.0 else 0.0,
        math.copysign(1.0, value.imag) if value.imag == 0.0 else 0.0,
    )
  if is_numpy_scalar(value):
    py_val = value.item()
    if isinstance(py_val, (float, complex)):
      return zero_sign_key(py_val)
  return 0.0


def exact_value_key(value: Any) -> Any | None:
  """Returns a hashable exact key separating types and signed zeros, or None."""
  if (
      is_nan_scalar(value)
      or is_array_object(value)
      or is_stream_obj(value)
      or is_lazy_thunk_obj(value)
  ):
    return None
  cls = type(value)
  if isinstance(value, (slice, tuple, frozenset)):
    seq = (
        (value.start, value.stop, value.step)
        if isinstance(value, slice)
        else value
    )
    parts = tuple(exact_value_key(item) for item in seq)
    if any(p is None for p in parts):
      return None
    if isinstance(value, (slice, tuple)):
      return (cls, parts)
    try:
      return (cls, frozenset(parts))
    except (TypeError, ValueError, RuntimeError):
      return None
  key = (cls, value, zero_sign_key(value))
  try:
    hash(key)
  except (TypeError, ValueError, RuntimeError):
    return None
  return key


def ufunc_nout(ufunc: Any, method: str) -> int:
  """Returns the output tuple arity for a NumPy ufunc method dispatch."""
  return getattr(ufunc, 'nout', 1) if method in ('__call__', 'outer') else 1


def is_numpy_bool(value: Any) -> bool:
  """Returns True for NumPy scalar booleans (`np.bool_`) without importing."""
  cls = type(value)
  return cls.__module__ == 'numpy' and cls.__name__ in {'bool_', 'bool'}


def is_numpy_bool_array_scalar(value: Any) -> bool:
  """Returns True for 0-D boolean `np.ndarray` without importing `numpy`."""
  return (
      type(value).__module__ == 'numpy'
      and is_array_object(value)
      and not getattr(value, 'shape', (1,))
      and getattr(getattr(value, 'dtype', None), 'kind', None) == 'b'
  )


def is_numpy_scalar(value: Any) -> bool:
  """Returns True for NumPy scalar values (`np.generic`) without importing."""
  cls = type(value)
  return (
      cls not in BUILTIN_SCALAR_TYPES
      and cls.__module__ == 'numpy'
      and cls.__name__ != 'ndarray'
      and hasattr(cls, 'item')
      and getattr(value, 'ndim', None) == 0
  )


def is_array_object(value: Any) -> bool:
  """Returns True for dense array/tracer objects via `.shape` and `.dtype`."""
  cls = type(value)
  if (
      cls in BUILTIN_SCALAR_TYPES
      or getattr(cls, STREAM_MARKER_ATTR, False)
      or getattr(cls, SENTINEL_MARKER_ATTR, False)
      or getattr(cls, LAZY_THUNK_MARKER_ATTR, False)
      or is_numpy_scalar(value)
      or isinstance(value, (enum.Enum, tuple, list, set, frozenset, Mapping))
  ):
    return False
  if is_registered_array_like(value):
    return True
  if (
      getattr(cls, 'shape', None) is None
      and getattr(cls, 'dtype', None) is None
      and 'shape' not in getattr(value, '__dict__', ())
  ):
    return False
  try:
    shape, dtype = getattr(value, 'shape', None), getattr(value, 'dtype', None)
  except (AttributeError, TypeError, ValueError, RuntimeError):
    return False
  return isinstance(shape, tuple) and dtype is not None


def is_nan_scalar(value: Any) -> bool:
  """Returns True for NaN `float`, `complex`, or NumPy scalar values."""
  if is_numpy_scalar(value):
    value = value.item()
  if isinstance(value, float):
    return math.isnan(value)
  if isinstance(value, complex):
    return math.isnan(value.real) or math.isnan(value.imag)
  return False


def is_int_axis(value: Any) -> bool:
  """Returns True when `value` is an `int` axis (rejecting `bool`)."""
  return isinstance(value, int) and not isinstance(value, bool)


def is_int_ge(value: Any, minimum: int) -> bool:
  """Returns True when `value` is a non-bool `int` with `value >= minimum`."""
  return is_int_axis(value) and value >= minimum


def validate_non_negative_int(k: int, op_name: str = 'value') -> int:
  """Validates that `k` is a non-negative integer (rejecting booleans)."""
  if not is_int_ge(k, 0):
    raise ValueError(f'{op_name} must be a non-negative integer, got {k!r}.')
  return k


def validate_positive_int(n: int, label: str = 'value') -> int:
  """Validates that `n` is an integer >= 1 (rejecting booleans)."""
  if not is_int_ge(n, 1):
    raise ValueError(f'{label} must be an integer >= 1, got {n!r}.')
  return n


def decompose_registered_pytree(
    value: Any,
) -> tuple[type[Any], tuple[Any, ...], Any, PyTreeUnflattenFn] | None:
  """Flattens `value` if its exact type is registered in `_pytree_registry`."""
  cls = type(value)
  reg = _pytree_registry.get(cls)
  if reg is None:
    return None
  flatten_fn, unflatten_fn = reg
  children, aux = flatten_fn(value)
  return cls, tuple(children), aux, unflatten_fn


def _is_traversable_container(value: Any) -> bool:
  return (
      isinstance(value, (tuple, list, set, frozenset, Mapping, slice))
      or type(value) in _pytree_registry
  )


def _iter_container_items(value: Any) -> Iterable[Any]:
  if isinstance(value, Mapping):
    return itertools.chain(value.keys(), value.values())
  if isinstance(value, slice):
    return (value.start, value.stop, value.step)
  reg = _pytree_registry.get(type(value))
  if reg is not None:
    children, _ = reg[0](value)
    return children
  return value


def contains_stream_or_thunk(
    value: Any,
    seen: set[int] | None = None,
    *,
    include_zero_arg_fn: bool = False,
) -> bool:
  """Returns True when `value` is or encloses a `Stream` or thunk leaf."""
  if is_lazy_thunk_obj(value) or is_stream_obj(value):
    return True
  if include_zero_arg_fn and is_zero_arg_function(value):
    return True
  if is_block_handle_obj(value) or not _is_traversable_container(value):
    return False
  active = set() if seen is None else seen
  obj_id = id(value)
  if obj_id in active:
    return False
  active.add(obj_id)
  try:
    return any(
        contains_stream_or_thunk(
            item, active, include_zero_arg_fn=include_zero_arg_fn
        )
        for item in _iter_container_items(value)
    )
  finally:
    active.discard(obj_id)


def _is_non_scalar_array(value: Any) -> bool:
  if not is_array_object(value):
    return False
  if type(value).__module__ != 'numpy':
    return True
  return bool(getattr(value, 'shape', ()))


def safe_scalar_eq(av: Any, bv: Any) -> bool:
  """Evaluates `av == bv` safely without `Stream`/array/exception pitfalls."""
  if (
      _is_non_scalar_array(av)
      or _is_non_scalar_array(bv)
      or contains_stream_or_thunk(av)
      or contains_stream_or_thunk(bv)
  ):
    return False
  try:
    eq = av == bv
  except (TypeError, ValueError, RuntimeError):
    return False
  if isinstance(eq, bool) or is_numpy_bool(eq):
    return bool(eq)
  return False


def is_builtin_scalar_value(value: Any) -> bool:
  """Returns True if `value` is a built-in scalar returning `bool` on cmp."""
  cls = type(value)
  if cls in BUILTIN_SCALAR_TYPES:
    return True
  return isinstance(value, enum.Enum) and all(
      getattr(cls, op) in allowed for op, allowed in _ENUM_STANDARD_CMP
  )


def reject_out_kwarg(
    fn_name: str, kwargs: Mapping[str, Any], *, kind: str = 'function'
) -> None:
  """Rejects a non-`None` in-place `out=` destination keyword argument."""
  out = kwargs.get('out')
  has_out = (
      any(item is not None for item in out)
      if isinstance(out, tuple)
      else out is not None
  )
  if has_out:
    raise TypeError(
        f"In-place 'out=' argument is not supported on Psyre Streams "
        f'({kind} {fn_name!r}).'
    )


def strip_null_out(kwargs: Mapping[str, Any]) -> dict[str, Any]:
  """Returns a copy of `kwargs` with any validated null `out` key removed."""
  return (
      {k: v for k, v in kwargs.items() if k != 'out'}
      if 'out' in kwargs
      else dict(kwargs)
  )


def reject_numpy_inplace_ufunc(
    ufunc: Any, method: str, kwargs: Mapping[str, Any]
) -> None:
  """Rejects mutating NumPy ufunc calls (`at` or non-`None` `out=`)."""
  uname = getattr(ufunc, '__name__', repr(ufunc))
  if method == 'at':
    raise TypeError(
        f'In-place ufunc method {uname}.at is not supported on Psyre '
        'Streams; streams carry immutable values.'
    )
  reject_out_kwarg(uname, kwargs, kind='ufunc')


def reject_numpy_mutating_func(
    func: Any, kwargs: Mapping[str, Any]
) -> None:
  """Rejects in-place / mutating NumPy array function calls."""
  fname = getattr(func, '__name__', repr(func))
  if fname in MUTATING_NUMPY_FUNCS:
    raise TypeError(
        f'In-place NumPy function {fname!r} is not supported on Psyre '
        'Streams; streams carry immutable values.'
    )
  reject_out_kwarg(fname, kwargs, kind='function')


def is_from_package(obj: Any, package: str) -> bool:
  """Returns True when `obj.__module__` is `package` or a submodule of it."""
  mod = getattr(obj, '__module__', '') or ''
  return mod == package or mod.startswith(f'{package}.')


def is_pure_numpy_func(func: Any) -> bool:
  """Returns True if `func` is a deterministic, non-I/O NumPy function."""
  mod = getattr(func, '__module__', '') or ''
  return (
      not mod.startswith('numpy.random')
      and getattr(func, '__name__', '') not in _IMPURE_NUMPY_FUNC_NAMES
      and is_from_package(func, 'numpy')
  )


def is_namedtuple(value: Any) -> bool:
  """Returns True when `value` is a `NamedTuple` instance."""
  return isinstance(value, tuple) and hasattr(type(value), '_fields')


def is_namedtuple_type(cls: Any) -> bool:
  """Returns True when `cls` is a `NamedTuple` class."""
  return isinstance(cls, type) and issubclass(cls, tuple) and hasattr(
      cls, '_fields'
  )


def iter_streams(
    value: Any, seen: set[int] | None = None
) -> Iterator[Any]:
  """Yields `Stream` leaves inside nested containers, skipping `BlockHandle`."""
  if is_stream_obj(value):
    yield value
    return
  if is_block_handle_obj(value) or not isinstance(
      value, (tuple, list, Mapping)
  ):
    return
  active = set() if seen is None else seen
  obj_id = id(value)
  if obj_id in active:
    return
  active.add(obj_id)
  try:
    if isinstance(value, Mapping):
      try:
        items: Iterable[Any] = value.values()
      except Exception:  # pylint: disable=broad-exception-caught
        return
    else:
      items = value
    for item in items:
      yield from iter_streams(item, active)
  finally:
    active.discard(obj_id)


def contains_stream(value: Any) -> bool:
  """Returns True when `value` is or encloses at least one `Stream` leaf."""
  return next(iter_streams(value), None) is not None


def is_zero_arg_function(val: Any) -> bool:
  """Returns True when `val` is a strictly zero-argument Python function."""
  if not isinstance(val, types.FunctionType):
    return False
  code = val.__code__
  return (
      code.co_argcount == 0
      and code.co_kwonlyargcount == 0
      and not (code.co_flags & _NON_SYNC_FUNC_FLAGS)
  )


def reject_callable(
    value: Any,
    *,
    label: str = 'Stream value',
    reject_streams: bool = False,
) -> None:
  """Raises `TypeError` if `value` encloses a callable (or nested `Stream`)."""
  if is_sentinel_obj(value) or type(value) in BUILTIN_SCALAR_TYPES:
    return
  active: set[int] | None = None
  has_stream = False

  def _check(v: Any) -> None:
    nonlocal active, has_stream
    cls = type(v)
    if is_sentinel_obj(v) or cls in BUILTIN_SCALAR_TYPES:
      return
    if is_lazy_thunk_obj(v):
      raise TypeError(
          'Cannot wrap an unresolved LazyThunk in Stream(...); pass it '
          'directly to Psyre combinators or resolve it first.'
      )
    if reject_streams and is_stream_obj(v):
      has_stream = True
      return
    if callable(v):
      raise TypeError(
          f'{label} cannot contain a callable ({cls.__name__}); Psyre streams '
          'are first-order.'
      )
    if not _is_traversable_container(v):
      return
    if active is None:
      active = set()
    obj_id = id(v)
    if obj_id in active:
      return
    active.add(obj_id)
    try:
      for item in _iter_container_items(v):
        _check(item)
    finally:
      active.discard(obj_id)

  _check(value)
  if has_stream:
    raise TypeError(
        f'{label} cannot contain a Stream instance; Psyre streams are '
        'first-order.'
    )


def register_pytree_node(
    node_type: type[Any],
    flatten_fn: PyTreeFlattenFn,
    unflatten_fn: PyTreeUnflattenFn,
) -> None:
  """Registers a custom container type for `@psyre_comb` PyTree flattening."""
  if not isinstance(node_type, type):
    raise TypeError(
        f'node_type must be a class/type, got {type(node_type).__name__}.'
    )
  if not is_callable_target(flatten_fn) or not is_callable_target(unflatten_fn):
    raise TypeError('flatten_fn and unflatten_fn must be callable.')
  _pytree_registry[node_type] = (flatten_fn, unflatten_fn)


def unregister_pytree_node(node_type: type[Any]) -> None:
  """Removes a previously registered custom PyTree node type, if present."""
  _pytree_registry.pop(node_type, None)


class PlanNode:
  """Base class for frozen template nodes inside a `CombCallPlan`."""

  __slots__ = ()

  def materialize(self, values: Sequence[Any]) -> Any:
    """Reconstructs the runtime Python value using pulled tick `values`."""
    raise NotImplementedError


@dataclasses.dataclass(frozen=True, slots=True)
class DynamicSlot(PlanNode):
  """Placeholder inside a `CombCallPlan` referencing `node.inputs[index]`."""

  index: int

  def materialize(self, values: Sequence[Any]) -> Any:
    return values[self.index]


def _materialize_item(item: Any, values: Sequence[Any]) -> Any:
  return item.materialize(values) if isinstance(item, PlanNode) else item


def _rebuild_tuple(aux: Any, xs: Sequence[Any]) -> tuple[Any, ...]:
  del aux
  return tuple(xs)


def _rebuild_list(aux: Any, xs: Sequence[Any]) -> list[Any]:
  del aux
  return list(xs)


def _rebuild_namedtuple(cls: type[Any], xs: Sequence[Any]) -> Any:
  return cls(*xs)


def _rebuild_dict(keys: tuple[Any, ...], xs: Sequence[Any]) -> dict[Any, Any]:
  return dict(zip(keys, xs))


def _rebuild_ordered_dict(
    keys: tuple[Any, ...], xs: Sequence[Any]
) -> collections.OrderedDict[Any, Any]:
  return collections.OrderedDict(zip(keys, xs))


def _rebuild_mapping_proxy(
    keys: tuple[Any, ...], xs: Sequence[Any]
) -> types.MappingProxyType[Any, Any]:
  return types.MappingProxyType(dict(zip(keys, xs)))


def _rebuild_slice(aux: Any, xs: Sequence[Any]) -> slice:
  del aux
  return slice(xs[0], xs[1], xs[2])


_MAPPING_REBUILDERS = {
    types.MappingProxyType: _rebuild_mapping_proxy,
    collections.OrderedDict: _rebuild_ordered_dict,
}


@dataclasses.dataclass(frozen=True, slots=True)
class ContainerTemplate(PlanNode):
  """Frozen template reconstructing any container, slice, or custom PyTree."""

  rebuild: PyTreeUnflattenFn
  aux: Any
  children: tuple[Any, ...]

  def materialize(self, values: Sequence[Any]) -> Any:
    return self.rebuild(
        self.aux, tuple(_materialize_item(c, values) for c in self.children)
    )


@dataclasses.dataclass(frozen=True, slots=True)
class CombCallPlan:
  """Frozen call template rebuilding `(args, kwargs)` from flat stream inputs."""

  args_template: tuple[Any, ...]
  kwargs_template: tuple[tuple[str, Any], ...]

  def materialize(
      self, values: Sequence[Any]
  ) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Materializes runtime `(args, kwargs)` from per-tick stream `values`."""
    return (
        tuple(_materialize_item(item, values) for item in self.args_template),
        {k: _materialize_item(v, values) for k, v in self.kwargs_template}
        if self.kwargs_template
        else {},
    )


def materialize_comb_call(
    kwargs: Mapping[str, Any], values: Sequence[Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Rebuilds `(call_args, call_kwargs)` from `node.kwargs` and tick values."""
  plan = kwargs.get(CALL_PLAN_KWARG)
  if plan is not None:
    return plan.materialize(values)
  return tuple(values), dict(kwargs)


def is_dynamic_leaf(val: Any) -> bool:
  """Returns True when `val` is a `Stream` or Stage-1 deferred thunk."""
  return (
      is_stream_obj(val)
      or is_lazy_thunk_obj(val)
      or is_zero_arg_function(val)
  )


_MAPPING_REBUILDER_SET = frozenset(
    (_rebuild_dict, *_MAPPING_REBUILDERS.values())
)


def _decompose_container(
    val: Any,
) -> tuple[PyTreeUnflattenFn, Any, tuple[Any, ...]] | None:
  """Splits one PyTree container into `(rebuild, aux, children)`, or `None`."""
  cls = type(val)
  if cls in BUILTIN_SCALAR_TYPES:
    return None
  if isinstance(val, slice):
    return _rebuild_slice, None, (val.start, val.stop, val.step)
  reg = _pytree_registry.get(cls)
  if reg is not None:
    children, aux = reg[0](val)
    return reg[1], aux, tuple(children)
  if isinstance(val, tuple):
    if is_namedtuple(val):
      return _rebuild_namedtuple, cls, val
    return _rebuild_tuple, None, val
  if isinstance(val, list):
    return _rebuild_list, None, tuple(val)
  if isinstance(val, Mapping):
    return (
        _MAPPING_REBUILDERS.get(cls, _rebuild_dict),
        tuple(val.keys()),
        tuple(val.values()),
    )
  return None


def _build_template(
    val: Any, dyn_inputs: list[Any], active: set[int] | None = None
) -> Any:
  """Single-pass bottom-up replacement of dynamic leaves with `DynamicSlot`."""
  if is_dynamic_leaf(val):
    idx = len(dyn_inputs)
    dyn_inputs.append(val)
    return DynamicSlot(idx)
  cls = type(val)
  if cls in BUILTIN_SCALAR_TYPES:
    return val
  seen = set() if active is None else active
  obj_id = id(val)
  if obj_id in seen:
    if contains_stream_or_thunk(val, include_zero_arg_fn=True):
      raise ValueError(
          'Cyclic container containing dynamic Stream/thunk arguments is not '
          f'supported ({cls.__name__}).'
      )
    return val
  parts = _decompose_container(val)
  if parts is None:
    return val
  rebuild, aux, raw_children = parts
  seen.add(obj_id)
  try:
    start_len = len(dyn_inputs)
    tmpl_children = tuple(
        _build_template(c, dyn_inputs, seen) for c in raw_children
    )
    if len(dyn_inputs) == start_len:
      return val
    return ContainerTemplate(rebuild, aux, tmpl_children)
  finally:
    seen.discard(obj_id)


def _flatten_spec_value(
    tmpl: Any, value: Any, out: list[Any], *, exact: bool = False
) -> None:
  """Flattens `value` into `out`, validating structure against `tmpl`."""
  if isinstance(tmpl, DynamicSlot):
    if (
        exact
        and not is_dynamic_leaf(value)
        and _decompose_container(value) is not None
    ):
      raise ValueError(
          f'Expected PyTree leaf, got container {type(value).__name__}.'
      )
    out.append(value)
    return
  if tmpl.rebuild in _MAPPING_REBUILDER_SET:
    if (
        not isinstance(value, Mapping)
        or len(value) != len(tmpl.aux)
        or not all(k in value for k in tmpl.aux)
    ):
      raise ValueError(
          f'unpack_stream expected mapping with keys {tmpl.aux!r}, '
          f'got {type(value).__name__}.'
      )
    children: tuple[Any, ...] = tuple(value[k] for k in tmpl.aux)
  else:
    parts = _decompose_container(value)
    if (
        parts is None
        or parts[0] != tmpl.rebuild
        or parts[1] != tmpl.aux
        or len(parts[2]) != len(tmpl.children)
    ):
      raise ValueError(
          f'unpack_stream structure mismatch for {type(value).__name__}.'
      )
    children = parts[2]
  for child_tmpl, child_val in zip(tmpl.children, children, strict=True):
    _flatten_spec_value(child_tmpl, child_val, out, exact=exact)


def _build_spec_template(spec: Any, count: list[int], seen: set[int]) -> Any:
  """Compiles an example PyTree `spec` into `ContainerTemplate`/`DynamicSlot`."""
  if not is_dynamic_leaf(spec):
    obj_id = id(spec)
    if obj_id in seen:
      raise ValueError(
          'Cyclic container in PyTree spec is not supported '
          f'({type(spec).__name__}).'
      )
    parts = _decompose_container(spec)
    if parts is not None:
      rebuild, aux, raw_children = parts
      seen.add(obj_id)
      try:
        children = tuple(
            _build_spec_template(c, count, seen) for c in raw_children
        )
        return ContainerTemplate(rebuild, aux, children)
      finally:
        seen.discard(obj_id)
  slot = DynamicSlot(count[0])
  count[0] += 1
  return slot


@dataclasses.dataclass(frozen=True, slots=True)
class PyTreeSpec:
  """Compiled zero-dependency PyTree layout for `unpack_stream`."""

  template: Any
  num_leaves: int

  def unflatten(self, leaves: Sequence[Any]) -> Any:
    """Rebuilds the container tree from `num_leaves` leaf values."""
    if len(leaves) != self.num_leaves:
      raise ValueError(
          f'Expected {self.num_leaves} leaves, got {len(leaves)}.'
      )
    return _materialize_item(self.template, leaves)

  def flatten_up_to(self, value: Any, *, exact: bool = False) -> list[Any]:
    """Extracts leaf values from `value`, validating against this layout."""
    out: list[Any] = []
    _flatten_spec_value(self.template, value, out, exact=exact)
    return out


def compile_pytree_spec(spec: Any) -> PyTreeSpec:
  """Compiles an example PyTree `spec` into a reusable `PyTreeSpec`."""
  count = [0]
  return PyTreeSpec(_build_spec_template(spec, count, set()), count[0])


def partition_comb_args(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    static_argnums: frozenset[int] = frozenset(),
    static_argnames: frozenset[str] = frozenset(),
    static_literals: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Partitions `(args, kwargs)` into flat stream `inputs` and `node.kwargs`."""
  if CALL_PLAN_KWARG in kwargs:
    raise ValueError(
        f'Keyword argument {CALL_PLAN_KWARG!r} is reserved for internal '
        'Psyre call plans.'
    )
  dyn_inputs: list[Any] = []
  args_template: list[Any] = []
  needs_plan = False
  for i, arg in enumerate(args):
    if i in static_argnums:
      args_template.append(arg)
      needs_plan = True
      continue
    start_len = len(dyn_inputs)
    tmpl = _build_template(arg, dyn_inputs)
    if isinstance(tmpl, DynamicSlot):
      args_template.append(tmpl)
    elif len(dyn_inputs) > start_len or static_literals:
      args_template.append(tmpl)
      needs_plan = True
    else:
      args_template.append(DynamicSlot(len(dyn_inputs)))
      dyn_inputs.append(arg)

  kw_pairs: list[tuple[str, Any]] = []
  for k, val in kwargs.items():
    if k in static_argnames:
      kw_pairs.append((k, val))
      continue
    start_len = len(dyn_inputs)
    tmpl = _build_template(val, dyn_inputs)
    needs_plan = needs_plan or len(dyn_inputs) > start_len
    kw_pairs.append((k, tmpl))

  if not needs_plan:
    return tuple(dyn_inputs), dict(kwargs)
  return tuple(dyn_inputs), {
      CALL_PLAN_KWARG: CombCallPlan(tuple(args_template), tuple(kw_pairs))
  }


def normalize_static_argnums(
    static_argnums: int | Iterable[int],
) -> frozenset[int]:
  """Normalizes `static_argnums` to a validated `frozenset[int]`."""
  if is_int_axis(static_argnums):
    return frozenset(
        {validate_non_negative_int(static_argnums, 'static_argnums')}  # type: ignore[arg-type]
    )
  if isinstance(
      static_argnums, (bool, str, bytes, bytearray)
  ) or not isinstance(static_argnums, Iterable):
    raise TypeError(
        'static_argnums must be a non-negative int or iterable of ints, got '
        f'{type(static_argnums).__name__}.'
    )
  return frozenset(
      validate_non_negative_int(idx, 'static_argnums entry')
      for idx in static_argnums
  )


def normalize_static_argnames(
    static_argnames: str | Iterable[str],
) -> frozenset[str]:
  """Normalizes `static_argnames` to a validated `frozenset[str]`."""
  if isinstance(static_argnames, str):
    return frozenset({static_argnames})
  if not isinstance(static_argnames, Iterable):
    raise TypeError(
        'static_argnames must be a str or iterable of strs, got '
        f'{type(static_argnames).__name__}.'
    )
  names: list[str] = []
  for name in static_argnames:
    if not isinstance(name, str):
      raise TypeError(
          'static_argnames entries must be str, got '
          f'{type(name).__name__}.'
      )
    names.append(name)
  return frozenset(names)


# Shared pure-stdlib lifting helpers used by `psyre.numpy` and `psyre.jax`.


def _numpy_qr_nout(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int:
  mode = args[1] if len(args) > 1 else kwargs.get('mode', 'reduced')
  return 2 if isinstance(mode, str) and mode in _QR_PAIR_MODES else 1


def _numpy_svd_nout(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int:
  raw = args[2] if len(args) > 2 else kwargs.get('compute_uv', True)
  return 1 if is_dynamic_leaf(raw) or not bool(raw) else 3


ARRAY_ELEMWISE_NOUT: types.MappingProxyType[str, NoutSpec] = (
    types.MappingProxyType({'divmod': 2, 'frexp': 2, 'modf': 2})
)
ARRAY_LINALG_NOUT: types.MappingProxyType[str, NoutSpec] = (
    types.MappingProxyType({
        'eig': 2,
        'eigh': 2,
        'lstsq': 4,
        'qr': _numpy_qr_nout,
        'slogdet': 2,
        'svd': _numpy_svd_nout,
    })
)


def resolve_nout(
    spec: NoutSpec | None,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> int:
  """Evaluates a static `int` or argument-aware output-arity `NoutSpec`."""
  if spec is None:
    return 1
  return spec if isinstance(spec, int) else spec(args, kwargs)


def validate_axis(axis: Any, label: str = 'axis') -> int:
  """Validates that `axis` is a plain `int` (not `bool`)."""
  if not is_int_axis(axis):
    raise TypeError(f'{label} must be an int, got {type(axis).__name__}.')
  return axis


def validate_optional_axis(axis: Any, label: str = 'axis') -> int | None:
  """Validates that `axis` is an `int` (not `bool`) or `None`."""
  if axis is not None and not is_int_axis(axis):
    raise TypeError(
        f'{label} entries must be int or None, got {type(axis).__name__}.'
    )
  return axis


def normalize_arg_axes(
    axes_spec: Any,
    num_args: int,
    label: str = 'in_axes',
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[Any, ...]:
  """Normalizes an `in_axes` spec to one entry per positional argument."""
  if axes_spec is None or is_int_axis(axes_spec):
    return (axes_spec,) * num_args
  if isinstance(axes_spec, (tuple, list)):
    if len(axes_spec) != num_args:
      raise error_cls(
          f'{label} length {len(axes_spec)} does not match {num_args} '
          'positional arguments.'
      )
    return tuple(axes_spec)
  raise TypeError(
      f'{label} must be int, None, or a tuple/list matching positional args, '
      f'got {type(axes_spec).__name__}.'
  )


def _split_lane_containers(
    items: Sequence[Any],
) -> (
    tuple[
        list[tuple[Any, ...]],
        tuple[Any, ...],
        Callable[[Sequence[Any]], Any],
    ]
    | None
):
  """Decomposes matching container lanes, or returns `None` for leaf values."""
  first = items[0]
  cls = type(first)
  reg = _pytree_registry.get(cls)
  if reg is not None:
    flatten_fn, unflatten_fn = reg
    if any(type(it) is not cls for it in items):  # pylint: disable=unidiomatic-typecheck
      raise ValueError(
          'Batched lane outputs have mismatched PyTree node types: expected '
          f'{cls.__name__}.'
      )
    flat = [flatten_fn(it) for it in items]
    aux, arity = flat[0][1], len(flat[0][0])
    if any(a != aux or len(ch) != arity for ch, a in flat):
      raise ValueError(
          'Batched lane outputs have mismatched PyTree structure for '
          f'{cls.__name__}.'
      )
    return (
        [tuple(ch) for ch, _ in flat],
        tuple(range(arity)),
        lambda xs: unflatten_fn(aux, tuple(xs)),
    )
  if isinstance(first, tuple):
    named = is_namedtuple(first)
    if named and any(type(it) is not cls for it in items):  # pylint: disable=unidiomatic-typecheck
      raise ValueError(
          'Batched lane outputs have mismatched NamedTuple types: expected '
          f'{cls.__name__}.'
      )
    if not named and any(
        not isinstance(it, tuple) or is_namedtuple(it) or len(it) != len(first)
        for it in items
    ):
      raise ValueError(
          'Batched lane outputs have mismatched tuple lengths or types.'
      )
    return (
        list(items),
        tuple(range(len(first))),
        (lambda xs: cls(*xs)) if named else tuple,
    )
  if isinstance(first, list):
    if any(not isinstance(it, list) or len(it) != len(first) for it in items):
      raise ValueError(
          'Batched lane outputs have mismatched list lengths or types.'
      )
    return [tuple(it) for it in items], tuple(range(len(first))), list
  if isinstance(first, Mapping):
    keys = tuple(first.keys())
    key_set = set(keys)
    if any(not isinstance(it, Mapping) or set(it) != key_set for it in items):
      raise ValueError(
          'Batched lane outputs have mismatched mapping keys or types.'
      )
    return (
        [tuple(it[k] for k in keys) for it in items],
        keys,
        lambda xs: dict(zip(keys, xs)),
    )
  return None


def stack_output_trees(
    items: Sequence[Any],
    leaf_stack_fn: Callable[[list[Any], str], Any],
    *,
    name: str = '',
) -> Any:
  """Stacks matching container trees across a non-empty sequence of lanes."""
  if items[0] is None:
    if any(it is not None for it in items):
      raise ValueError(
          'Batched lane outputs have mismatched structure (None vs non-None).'
      )
    return None
  decomposed = _split_lane_containers(items)
  if decomposed is not None:
    lane_children, labels, rebuild = decomposed
    return rebuild([
        stack_output_trees(
            [ch[i] for ch in lane_children],
            leaf_stack_fn,
            name=f'{name}_{lbl}',
        )
        for i, lbl in enumerate(labels)
    ])
  if any(it is None for it in items):
    raise ValueError(
        'Batched lane outputs have mismatched structure (None vs non-None).'
    )
  if any(_split_lane_containers((it,)) is not None for it in items[1:]):
    raise ValueError(
        'Batched lane outputs have mismatched container and leaf types.'
    )
  return leaf_stack_fn(list(items), name)


class LiftedNamespace:
  """Lazy attribute proxy lifting a Python module onto Psyre `Stream`s."""

  def __init__(
      self,
      module: types.ModuleType,
      label: str = '',
      *,
      wrap_attr: Callable[[str, Any], Any],
      submodules: Mapping[str, Any] | None = None,
      rejected: frozenset[str] = frozenset(),
      reject_message: str = (
          'Unsupported operation {label}.{name} on pure Psyre streams.'
      ),
  ):
    self._module = module
    self._label = label or module.__name__
    self._wrap_attr = wrap_attr
    self._submodules = dict(submodules or {})
    self._rejected = rejected
    self._reject_message = reject_message
    self._cache: dict[str, Any] = {}

  def __getattr__(self, name: str) -> Any:
    if name.startswith('__') and name.endswith('__'):
      raise AttributeError(name)
    if name in self._cache:
      return self._cache[name]
    if name in self._submodules:
      self._cache[name] = self._submodules[name]
      return self._cache[name]
    try:
      attr = getattr(self._module, name)
    except AttributeError as err:
      raise AttributeError(
          f'module {self._label!r} has no attribute {name!r}'
      ) from err
    if name in self._rejected:
      msg = self._reject_message.format(label=self._label, name=name)

      def _reject(*_a: Any, **_kw: Any) -> Any:
        raise TypeError(msg)

      _reject.__name__ = name
      wrapped: Any = _reject
    elif isinstance(attr, types.ModuleType):
      wrapped = LiftedNamespace(
          attr,
          f'{self._label}.{name}',
          wrap_attr=self._wrap_attr,
          rejected=self._rejected,
          reject_message=self._reject_message,
      )
    else:
      wrapped = self._wrap_attr(name, attr)
    self._cache[name] = wrapped
    return wrapped

  def __dir__(self) -> list[str]:
    return sorted(set(dir(self._module)) | set(self._submodules))

  def __repr__(self) -> str:
    return f'<LiftedNamespace {self._label!r}>'


def make_stack_streams(
    stack_fn: Callable[..., Any],
    make_step_fn: Callable[..., Any],
    emit_fn: Callable[..., Any],
    *,
    doc: str = '',
) -> Callable[..., Any]:
  """Builds a backend-parameterized `stack_streams(*streams, axis=0)`."""

  @functools.lru_cache(maxsize=64)
  def _cached_step(axis: int) -> Callable[..., Any]:
    def _do_stack(*vals: Any) -> Any:
      return stack_fn(vals, axis=axis)

    _do_stack.__name__ = 'stack_streams'
    return make_step_fn(_do_stack, name='stack_streams')

  def stack_streams(*streams: Any, axis: int = 0, name: str = '') -> Any:
    if not streams:
      raise ValueError('stack_streams() requires at least one stream.')
    validate_axis(axis, 'axis')
    dyn_inputs, node_kwargs = partition_comb_args(
        streams, {}, static_literals=True
    )
    return emit_fn(
        _cached_step(axis),
        dyn_inputs,
        node_kwargs,
        name=name or 'stack_streams',
    )

  if doc:
    stack_streams.__doc__ = doc
  return stack_streams


def make_unstack_stream(
    asarray_fn: Callable[[Any], Any],
    moveaxis_fn: Callable[[Any, int, int], Any],
    make_step_fn: Callable[..., Any],
    emit_fn: Callable[..., Any],
    *,
    is_custom_fn: Callable[[Any], bool] | None = None,
    custom_slice_fn: Callable[[Any, int, int, int], Any] | None = None,
    doc: str = '',
) -> Callable[..., tuple[Any, ...]]:
  """Builds a backend-parameterized `unstack_stream(stream, size, axis=0)`."""

  @functools.lru_cache(maxsize=256)
  def _cached_slice_step(axis: int, size: int, idx: int) -> Callable[..., Any]:
    def _slice_axis(arr: Any) -> Any:
      if (
          is_custom_fn is not None
          and custom_slice_fn is not None
          and is_custom_fn(arr)
      ):
        return custom_slice_fn(arr, size, axis, idx)
      arr_v = asarray_fn(arr)
      moved = moveaxis_fn(arr_v, axis, 0)
      if moved.shape[0] != size:
        raise ValueError(
            f'unstack_stream expected axis {axis} size {size}, got '
            f'shape {arr_v.shape}.'
        )
      return moved[idx]

    _slice_axis.__name__ = 'unstack_stream'
    return make_step_fn(_slice_axis, name='unstack_stream')

  def unstack_stream(
      stream: Any, size: int, *, axis: int = 0, name: str = ''
  ) -> tuple[Any, ...]:
    validate_positive_int(size, 'unstack_stream size')
    validate_axis(axis, 'axis')
    base = name or 'unstack'
    dyn_inputs, node_kwargs = partition_comb_args(
        (stream,), {}, static_literals=True
    )
    return tuple(
        emit_fn(
            _cached_slice_step(axis, size, i),
            dyn_inputs,
            node_kwargs,
            name=f'{base}_{i}',
        )
        for i in range(size)
    )

  if doc:
    unstack_stream.__doc__ = doc
  return unstack_stream


def make_batch_streams(
    unstack_fn: Callable[..., tuple[Any, ...]],
    stack_fn: Callable[..., Any],
    require_builder_fn: Callable[[], Any],
    push_prefix_fn: Callable[[str], Any],
    *,
    error_cls: type[Exception] = ValueError,
    doc: str = '',
) -> Callable[..., Any]:
  """Builds a backend-parameterized structural Stage-1 `batch_streams`."""

  def batch_streams(
      fn: Callable[..., Any],
      *streams: Any,
      size: int,
      in_axes: Any = 0,
      out_axis: int | None = 0,
      name: str = '',
  ) -> Any:
    if not is_callable_target(fn):
      raise TypeError(
          f'batch_streams expects a callable, got {type(fn).__name__}.'
      )
    validate_positive_int(size, 'batch_streams size')
    validate_optional_axis(out_axis, 'out_axis')
    require_builder_fn()
    axes = normalize_arg_axes(
        in_axes, len(streams), 'batch_streams in_axes', error_cls=error_cls
    )
    base = name or getattr(fn, '__name__', 'batch')
    per_arg_lanes: list[tuple[Any, ...]] = []
    for pos, (arg, ax) in enumerate(zip(streams, axes)):
      if ax is None:
        per_arg_lanes.append((arg,) * size)
      else:
        validate_axis(ax, 'batch_streams in_axes entry')
        per_arg_lanes.append(
            unstack_fn(arg, size, axis=ax, name=f'{base}_in{pos}')
        )
    lane_outputs: list[Any] = []
    for lane in range(size):
      with push_prefix_fn(f'{base}[{lane}]'):
        lane_outputs.append(fn(*(lanes[lane] for lanes in per_arg_lanes)))

    def _stack_leaf(vals: list[Any], leaf_name: str) -> Any:
      if out_axis is None or not any(is_dynamic_leaf(v) for v in vals):
        return tuple(vals)
      return stack_fn(*vals, axis=out_axis, name=leaf_name)

    return stack_output_trees(lane_outputs, _stack_leaf, name=f'{base}_out')

  if doc:
    batch_streams.__doc__ = doc
  return batch_streams
