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
"""Pure-stdlib array-backend lifting and structural batching helpers.

Shared by optional backends (`psyre.numpy`, `psyre.jax`) without importing
`numpy` or `jax`: provides `LiftedNamespace`, multi-output arity specs, axis
normalization, `PyTreeSpec`-backed output stacking, and `make_batch_ops` for
`stack_streams` / `unstack_stream` / `batch_streams`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import functools
import types
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    callable_name,
    emit_comb_node,
    make_comb_step_func,
    push_prefix,
    require_builder,
)
from psyre.payload import (
    DynamicSlot,
    compile_pytree_spec,
    is_array_object,
    is_callable_target,
    is_dynamic_leaf,
    is_int_axis,
    normalize_static_argnames,
    normalize_static_argnums,
    partition_comb_args,
    validate_positive_int,
)

# pylint: enable=g-importing-member,g-multiple-import

NoutSpec = int | Callable[[tuple[Any, ...], Mapping[str, Any]], int]

_QR_PAIR_MODES = frozenset({'reduced', 'complete', 'raw', 'full', 'f'})


def _numpy_qr_nout(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int:
  mode = args[1] if len(args) > 1 else kwargs.get('mode', 'reduced')
  return 2 if isinstance(mode, str) and mode in _QR_PAIR_MODES else 1


def _numpy_svd_nout(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int:
  raw = args[2] if len(args) > 2 else kwargs.get('compute_uv', True)
  if is_dynamic_leaf(raw) or is_array_object(raw):
    return 1
  try:
    return 3 if bool(raw) else 1
  except (TypeError, ValueError):
    return 1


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


def collect_attr_ids(
    sources: Iterable[tuple[Any, Iterable[str]]],
) -> frozenset[int]:
  """Collects `id()` values of present attributes across `(module, names)`."""
  ids: list[int] = []
  for mod, names in sources:
    if mod is None:
      continue
    for attr_name in names:
      val = getattr(mod, attr_name, None)
      if val is not None:
        ids.append(id(val))
  return frozenset(ids)


def merge_wrapper_static_args(
    fn: Any,
    static_argnums: int | Iterable[int] = (),
    static_argnames: str | Iterable[str] = (),
    *,
    inherit: bool = True,
) -> tuple[frozenset[int], frozenset[str]]:
  """Normalizes static argnums/argnames and optionally merges inherited ones."""
  argnums = normalize_static_argnums(static_argnums)
  argnames = normalize_static_argnames(static_argnames)
  if inherit:
    argnums = argnums | getattr(fn, '_psyre_static_argnums', frozenset())
    argnames = argnames | getattr(fn, '_psyre_static_argnames', frozenset())
  return argnums, argnames


def read_wrapper_nout_spec(fn: Any) -> NoutSpec | None:
  """Returns the attached static `nout` int or resolver on `fn`, if any."""
  nout = getattr(fn, '_psyre_nout', None)
  if nout is not None:
    return nout
  return getattr(fn, '_psyre_nout_resolver', None)


def attach_wrapper_meta(
    wrapper: Any,
    *,
    inst_func: Callable[..., Any],
    step_func: Callable[..., Any] | None = None,
    pure: bool = True,
    static_argnums: frozenset[int] = frozenset(),
    static_argnames: frozenset[str] = frozenset(),
    nout_spec: NoutSpec | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
) -> Any:
  """Attaches canonical Psyre lifting metadata onto a wrapper callable."""
  if step_func is not None:
    setattr(wrapper, '_psyre_step_func', step_func)
  setattr(wrapper, '_psyre_inst_func', inst_func)
  setattr(wrapper, '_psyre_pure', bool(pure))
  if static_argnums:
    setattr(wrapper, '_psyre_static_argnums', static_argnums)
  if static_argnames:
    setattr(wrapper, '_psyre_static_argnames', static_argnames)
  if is_int_axis(nout_spec):
    setattr(wrapper, '_psyre_nout', nout_spec)
  elif nout_spec is not None:
    setattr(wrapper, '_psyre_nout_resolver', nout_spec)
  if extra_attrs:
    for attr_name, val in extra_attrs.items():
      if val is not None:
        setattr(wrapper, attr_name, val)
  return wrapper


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


def stack_output_trees(
    items: Sequence[Any],
    leaf_stack_fn: Callable[[list[Any], str], Any],
    *,
    name: str = '',
) -> Any:
  """Stacks matching PyTree container outputs across a non-empty lane list."""
  spec = compile_pytree_spec(items[0], include_slice=False)
  per_lane: list[list[Any]] = []
  for it in items:
    try:
      per_lane.append(spec.flatten_up_to(it, exact=True))
    except ValueError as err:
      raise ValueError(
          f'Batched lane outputs have mismatched structure: {err}'
      ) from err
  single_leaf = isinstance(spec.template, DynamicSlot)
  stacked: list[Any] = []
  for idx, col in enumerate(zip(*per_lane)):
    if any(v is None for v in col):
      if not all(v is None for v in col):
        raise ValueError(
            'Batched lane outputs have mismatched structure (None vs non-None).'
        )
      stacked.append(None)
    else:
      leaf_name = name if single_leaf else f'{name}_{idx}'
      stacked.append(leaf_stack_fn(list(col), leaf_name))
  return spec.unflatten(stacked)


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


def make_batch_ops(
    stack_fn: Callable[..., Any],
    asarray_fn: Callable[[Any], Any],
    moveaxis_fn: Callable[[Any, int, int], Any],
    *,
    make_step_fn: Callable[..., Any] = make_comb_step_func,
    is_custom_fn: Callable[[Any], bool] | None = None,
    custom_slice_fn: Callable[[Any, int, int, int], Any] | None = None,
    error_cls: type[Exception] = ValueError,
    stack_doc: str = '',
    unstack_doc: str = '',
    batch_doc: str = '',
) -> tuple[
    Callable[..., Any], Callable[..., tuple[Any, ...]], Callable[..., Any]
]:
  """Builds `(stack_streams, unstack_stream, batch_streams)` for a backend."""

  @functools.cache
  def _cached_stack_step(axis: int) -> Callable[..., Any]:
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
    return emit_comb_node(
        _cached_stack_step(axis),
        dyn_inputs,
        node_kwargs,
        name=name or 'stack_streams',
    )

  @functools.cache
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
        emit_comb_node(
            _cached_slice_step(axis, size, i),
            dyn_inputs,
            node_kwargs,
            name=f'{base}_{i}',
        )
        for i in range(size)
    )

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
    require_builder()
    axes = normalize_arg_axes(
        in_axes, len(streams), 'batch_streams in_axes', error_cls=error_cls
    )
    for ax in axes:
      validate_optional_axis(ax, 'batch_streams in_axes')
    base = name or callable_name(fn) or 'batch'
    per_arg_lanes = [
        (arg,) * size
        if ax is None
        else unstack_stream(arg, size, axis=ax, name=f'{base}_in{pos}')
        for pos, (arg, ax) in enumerate(zip(streams, axes))
    ]
    lane_outputs: list[Any] = []
    for lane in range(size):
      with push_prefix(f'{base}[{lane}]'):
        lane_outputs.append(fn(*(lanes[lane] for lanes in per_arg_lanes)))

    def _stack_leaf(vals: list[Any], leaf_name: str) -> Any:
      if out_axis is None or not any(is_dynamic_leaf(v) for v in vals):
        return tuple(vals)
      return stack_streams(*vals, axis=out_axis, name=leaf_name)

    return stack_output_trees(lane_outputs, _stack_leaf, name=f'{base}_out')

  if stack_doc:
    stack_streams.__doc__ = stack_doc
  if unstack_doc:
    unstack_stream.__doc__ = unstack_doc
  if batch_doc:
    batch_streams.__doc__ = batch_doc
  return stack_streams, unstack_stream, batch_streams
