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
import inspect
import itertools
import math
import types
from typing import Any

STREAM_MARKER_ATTR = '_psyre_is_stream'
SENTINEL_MARKER_ATTR = '_psyre_is_sentinel'
THUNK_MARKER_ATTR = '_psyre_is_thunk'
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
_CONCRETE_CONTAINERS = frozenset({tuple, list, dict, set, frozenset, slice})

PyTreeFlattenFn = Callable[[Any], tuple[Sequence[Any], Any]]
PyTreeUnflattenFn = Callable[[Any, Sequence[Any]], Any]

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


def is_thunk_obj(value: Any) -> bool:
  """Returns True if `value` is a `Thunk` proxy (no circular import)."""
  return bool(getattr(type(value), THUNK_MARKER_ATTR, False))


def is_block_handle_obj(value: Any) -> bool:
  """Returns True if `value` is a `BlockHandle` namespace."""
  return bool(getattr(type(value), BLOCK_HANDLE_MARKER_ATTR, False))


def is_callable_target(value: Any) -> bool:
  """Returns True when `value` is callable and not a deferred `Thunk`."""
  return callable(value) and not is_thunk_obj(value)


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
      or is_thunk_obj(value)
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
  if cls in BUILTIN_SCALAR_TYPES or cls.__name__ == 'ndarray':
    return False
  if cls.__module__ != 'numpy' and not any(
      b.__module__ == 'numpy' and b.__name__ == 'generic' for b in cls.__mro__
  ):
    return False
  return hasattr(cls, 'item') and getattr(value, 'ndim', None) == 0


def is_array_object(value: Any) -> bool:
  """Returns True for dense array/tracer objects via `.shape` and `.dtype`."""
  cls = type(value)
  if (
      cls in BUILTIN_SCALAR_TYPES
      or getattr(cls, STREAM_MARKER_ATTR, False)
      or getattr(cls, SENTINEL_MARKER_ATTR, False)
      or getattr(cls, THUNK_MARKER_ATTR, False)
      or is_numpy_scalar(value)
      or isinstance(value, (enum.Enum, tuple, list, set, frozenset, Mapping))
  ):
    return False
  try:
    has_meta = (
        getattr(cls, 'shape', None) is not None
        or getattr(cls, 'dtype', None) is not None
        or 'shape' in getattr(value, '__dict__', ())
    )
  except (AttributeError, TypeError, ValueError, RuntimeError):
    has_meta = True
  if has_meta:
    try:
      shape = getattr(value, 'shape', None)
      dtype = getattr(value, 'dtype', None)
    except (AttributeError, TypeError, ValueError, RuntimeError):
      return is_registered_array_like(value)
    if isinstance(shape, tuple) and dtype is not None:
      return True
  return is_registered_array_like(value)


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
  return type(value) is int or (  # pylint: disable=unidiomatic-typecheck
      isinstance(value, int) and not isinstance(value, bool)
  )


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
  if is_thunk_obj(value) or is_stream_obj(value):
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


def is_mutable_container(value: Any) -> bool:
  """Returns True for mutable containers or objects supporting `__setitem__`."""
  return isinstance(
      value, (list, set, Mapping, bytearray, collections.deque)
  ) or hasattr(type(value), '__setitem__')


def _is_non_scalar_array(value: Any) -> bool:
  if not is_array_object(value):
    return False
  if type(value).__module__ != 'numpy':
    return True
  if getattr(getattr(value, 'dtype', None), 'kind', None) == 'O':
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
  if isinstance(out, tuple):
    has_out = not out or any(item is not None for item in out)
  else:
    has_out = out is not None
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
      (mod == 'numpy' or mod.startswith('numpy.'))
      and not mod.startswith('numpy.random')
      and getattr(func, '__name__', '') not in _IMPURE_NUMPY_FUNC_NAMES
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
  """Yields `Stream` leaves inside nested containers and registered PyTrees."""
  if is_stream_obj(value):
    yield value
    return
  if is_block_handle_obj(value):
    return
  cls = type(value)
  reg = _pytree_registry.get(cls)
  if reg is None and not isinstance(value, (tuple, list, Mapping, slice)):
    return
  active = set() if seen is None else seen
  obj_id = id(value)
  if obj_id in active:
    return
  active.add(obj_id)
  try:
    if reg is not None:
      items: Iterable[Any] = reg[0](value)[0]
    elif isinstance(value, slice):
      items = (value.start, value.stop, value.step)
    elif isinstance(value, Mapping):
      try:
        items = value.values()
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


def _reject_walk(
    value: Any,
    active: set[int] | None,
    label: str,
    reject_streams: bool,
    *,
    is_root: bool,
) -> bool:
  """DFS checking `value` for callables, thunks, sentinels, and Streams."""
  cls = type(value)
  if cls in BUILTIN_SCALAR_TYPES:
    return False
  if is_sentinel_obj(value):
    if is_root:
      return False
    raise TypeError(
        f'{label} cannot contain {value!r}; Absent and Bottom are not '
        'stream values.'
    )
  if is_thunk_obj(value):
    raise TypeError(
        'Cannot wrap an unresolved Thunk in Stream(...); pass it '
        'directly to Psyre combinators or resolve it first.'
    )
  if reject_streams and is_stream_obj(value):
    if is_root:
      raise TypeError(
          f'{label} cannot contain a Stream instance; Psyre streams are '
          'first-order.'
      )
    return True
  if reject_streams and is_block_handle_obj(value):
    raise TypeError(
        f'{label} cannot contain a BlockHandle ({cls.__name__}); Psyre '
        'streams are first-order.'
    )
  if callable(value):
    raise TypeError(
        f'{label} cannot contain a callable ({cls.__name__}); Psyre streams '
        'are first-order.'
    )
  if not (
      (
          cls in _CONCRETE_CONTAINERS
          or cls in _pytree_registry
          or isinstance(value, (tuple, list, set, frozenset, Mapping, slice))
      )
      and not is_block_handle_obj(value)
  ):
    return False
  obj_id = id(value)
  if active is None:
    active = set()
  elif obj_id in active:
    return False
  active.add(obj_id)
  has_stream = False
  try:
    for item in _iter_container_items(value):
      if type(item) in BUILTIN_SCALAR_TYPES:
        continue
      if _reject_walk(item, active, label, reject_streams, is_root=False):
        has_stream = True
  finally:
    active.discard(obj_id)
  return has_stream


def reject_callable(
    value: Any,
    *,
    label: str = 'Stream value',
    reject_streams: bool = False,
) -> None:
  """Raises `TypeError` if `value` encloses a callable, sentinel, or `Stream`."""
  if type(value) in BUILTIN_SCALAR_TYPES or is_sentinel_obj(value):
    return
  if _reject_walk(value, None, label, reject_streams, is_root=True):
    raise TypeError(
        f'{label} cannot contain a Stream instance; Psyre streams are '
        'first-order.'
    )


def map_pytree(
    leaf_fn: Callable[[Any], Any],
    value: Any,
    *,
    is_leaf: Callable[[Any], bool] | None = None,
    include_list: bool = True,
    cycle_msg: str = 'Cyclic container detected.',
    seen: set[int] | None = None,
) -> Any:
  """Maps `leaf_fn` over registered PyTrees, tuples, dicts, and lists."""
  containers = (tuple, list, Mapping) if include_list else (tuple, Mapping)
  active = seen

  def _walk(val: Any) -> Any:
    nonlocal active
    if is_leaf is not None and is_leaf(val):
      return leaf_fn(val)
    reg = decompose_registered_pytree(val)
    if reg is None and not isinstance(val, containers):
      return leaf_fn(val)
    obj_id = id(val)
    if active is None:
      active = set()
    elif obj_id in active:
      raise ValueError(cycle_msg)
    active.add(obj_id)
    try:
      if reg is not None:
        _, children, aux, unflatten_fn = reg
        return unflatten_fn(aux, tuple(_walk(c) for c in children))
      if isinstance(val, tuple):
        mapped = (_walk(item) for item in val)
        return type(val)(*mapped) if is_namedtuple(val) else tuple(mapped)
      if include_list and isinstance(val, list):
        return [_walk(item) for item in val]
      return {k: _walk(v) for k, v in val.items()}
    finally:
      active.discard(obj_id)

  return _walk(value)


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
  if type(item) is DynamicSlot:  # pylint: disable=unidiomatic-typecheck
    return values[item.index]
  if isinstance(item, PlanNode):
    return item.materialize(values)
  return item


def iter_plan_slots(tmpl: Any) -> Iterator[int]:
  """Yields every `DynamicSlot.index` inside a `PlanNode` template tree."""
  if isinstance(tmpl, DynamicSlot):
    yield tmpl.index
  elif isinstance(tmpl, ContainerTemplate):
    for child in tmpl.children:
      yield from iter_plan_slots(child)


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
        self.aux, tuple([_materialize_item(c, values) for c in self.children])
    )


@dataclasses.dataclass(frozen=True, slots=True)
class CombCallPlan:
  """Frozen call template rebuilding `(args, kwargs)` from flat stream inputs."""

  args_template: tuple[Any, ...]
  kwargs_template: tuple[tuple[str, Any], ...]

  def materialize_args(self, values: Sequence[Any]) -> tuple[Any, ...]:
    """Materializes runtime positional `args` from per-tick stream `values`."""
    args: list[Any] = []
    append = args.append
    for item in self.args_template:
      if type(item) is DynamicSlot:  # pylint: disable=unidiomatic-typecheck
        append(values[item.index])
      elif isinstance(item, PlanNode):
        append(item.materialize(values))
      else:
        append(item)
    return tuple(args)

  def materialize(
      self, values: Sequence[Any]
  ) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Materializes runtime `(args, kwargs)` from per-tick stream `values`."""
    args = self.materialize_args(values)
    if not self.kwargs_template:
      return args, {}
    return args, {
        k: _materialize_item(v, values) for k, v in self.kwargs_template
    }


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
      or is_thunk_obj(val)
      or is_zero_arg_function(val)
  )


_MAPPING_REBUILDER_SET = frozenset(
    (_rebuild_dict, *_MAPPING_REBUILDERS.values())
)


def aux_equal(a: Any, b: Any) -> bool:
  """Returns True when two PyTree auxiliary values match structurally."""
  if a is b:
    return True
  if type(a) is not type(b):
    return False
  if is_nan_scalar(a):
    return is_nan_scalar(b)
  if isinstance(a, tuple):
    return len(a) == len(b) and all(aux_equal(x, y) for x, y in zip(a, b))
  if is_array_object(a):
    return False
  return safe_scalar_eq(a, b)


def decompose_container(
    val: Any,
    *,
    include_slice: bool = True,
) -> tuple[PyTreeUnflattenFn, Any, tuple[Any, ...]] | None:
  """Splits one PyTree container into `(rebuild, aux, children)`, or `None`."""
  cls = type(val)
  if cls in BUILTIN_SCALAR_TYPES or is_block_handle_obj(val):
    return None
  if include_slice and isinstance(val, slice):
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
  if isinstance(val, (set, frozenset)):
    if contains_stream_or_thunk(val, include_zero_arg_fn=True):
      raise TypeError(
          f'Dynamic Stream or thunk inside {cls.__name__} is not supported; '
          'use a tuple, list, dict, or registered PyTree instead.'
      )
    return val
  obj_id = id(val)
  if active is not None and obj_id in active:
    if contains_stream_or_thunk(val, include_zero_arg_fn=True):
      raise ValueError(
          'Cyclic container containing dynamic Stream/thunk arguments is not '
          f'supported ({cls.__name__}).'
      )
    return val
  parts = decompose_container(val)
  if parts is None:
    return val
  rebuild, aux, raw_children = parts
  seen = set() if active is None else active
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
    tmpl: Any,
    value: Any,
    out: list[Any],
    *,
    exact: bool = False,
    include_slice: bool = True,
) -> None:
  """Flattens `value` into `out`, validating structure against `tmpl`."""
  if isinstance(tmpl, DynamicSlot):
    if (
        exact
        and not is_dynamic_leaf(value)
        and decompose_container(value, include_slice=include_slice) is not None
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
          f'Expected mapping with keys {tmpl.aux!r}, '
          f'got {type(value).__name__}.'
      )
    children: tuple[Any, ...] = tuple(value[k] for k in tmpl.aux)
  else:
    parts = decompose_container(value, include_slice=include_slice)
    if (
        parts is None
        or parts[0] != tmpl.rebuild
        or not aux_equal(parts[1], tmpl.aux)
        or len(parts[2]) != len(tmpl.children)
    ):
      raise ValueError(
          f'PyTree structure mismatch for {type(value).__name__}.'
      )
    children = parts[2]
  for child_tmpl, child_val in zip(tmpl.children, children, strict=True):
    _flatten_spec_value(
        child_tmpl, child_val, out, exact=exact, include_slice=include_slice
    )


def _build_spec_template(
    spec: Any,
    counter: Iterator[int],
    seen: set[int],
    *,
    include_slice: bool = True,
) -> Any:
  """Compiles an example PyTree `spec` into `ContainerTemplate`/`DynamicSlot`."""
  if not is_dynamic_leaf(spec):
    obj_id = id(spec)
    if obj_id in seen:
      raise ValueError(
          'Cyclic container in PyTree spec is not supported '
          f'({type(spec).__name__}).'
      )
    parts = decompose_container(spec, include_slice=include_slice)
    if parts is not None:
      rebuild, aux, raw_children = parts
      seen.add(obj_id)
      try:
        children = tuple(
            _build_spec_template(c, counter, seen, include_slice=include_slice)
            for c in raw_children
        )
        return ContainerTemplate(rebuild, aux, children)
      finally:
        seen.discard(obj_id)
  return DynamicSlot(next(counter))


@dataclasses.dataclass(frozen=True, slots=True)
class PyTreeSpec:
  """Compiled zero-dependency PyTree layout for `unpack_stream`."""

  template: Any
  num_leaves: int
  include_slice: bool = True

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
    _flatten_spec_value(
        self.template,
        value,
        out,
        exact=exact,
        include_slice=self.include_slice,
    )
    return out


def compile_pytree_spec(
    spec: Any, *, include_slice: bool = True
) -> PyTreeSpec:
  """Compiles an example PyTree `spec` into a reusable `PyTreeSpec`."""
  counter = itertools.count()
  tmpl = _build_spec_template(
      spec, counter, set(), include_slice=include_slice
  )
  return PyTreeSpec(tmpl, next(counter), include_slice=include_slice)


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
