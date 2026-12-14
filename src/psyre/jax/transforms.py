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
"""Pointwise JAX function transformations and graph dtype rewriting.

Pure instantaneous JAX transformations (`vmap`, `grad`, `value_and_grad`, or
any user-supplied transform via `lift_transform`) are lifted pointwise onto
dynamic and static Psyre `Stream`s without Stage-1 `Jaxpr` tracing or rewriting
of stateful/clocked Psyre primitives. Each transformed call emits a single
JAX-tagged combinational node whose output stays a single `Stream` carrying its
PyTree payload (except for explicit/default top-level tuple `nout`). Use
`pack_stream` / `unpack_stream` to convert between PyTrees of `Stream`s and
`Stream`s of PyTrees, and `batch_streams` for stateful/clocked subgraphs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import functools
from typing import Any

# pylint: disable=g-import-not-at-top
try:
  import jax
  import jax.numpy as jnp
except ImportError as err:  # pragma: no cover
  raise ImportError(
      'psyre.jax requires JAX. Install it with: pip install "psyre[jax]"'
  ) from err

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    callable_name,
    emit_comb_node,
    force_thunk,
    is_thunk,
    make_comb_step_func,
    push_prefix,
    require_builder,
    unwrap_inst_func,
    validate_positive_int,
)
from psyre.graph import Graph, Node, map_output_leaves
from psyre.jax.hijax import (
    get_field as _get_hifield,
    is_hival,
    slice_hival_axis,
    stack_hivals,
)
from psyre.jax.ops import (
    NON_TRACED_STREAM_OPS,
    emit_jax_comb_node,
    get_primitive,
    is_jax_step_func,
    isolate_stage1,
    lift_with_nout_spec,
    make_jax_step_func,
    make_proj_step_func,
    read_wrapper_nout_spec,
    unwrap_jax_fn,
)
from psyre.payload import (
    is_array_object,
    is_callable_target,
    is_dynamic_leaf,
    is_int_axis,
    is_numpy_scalar,
    make_batch_streams,
    make_stack_streams,
    make_unstack_stream,
    materialize_comb_call,
    partition_comb_args,
)

# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import

_PREFERRED_DTYPE_OPS = frozenset({
    'dot_general',
    'conv_general_dilated',
    'matmul',
})
_PREFERRED_DTYPE_PRIMS = frozenset({'dot_general', 'conv_general_dilated'})


class BatchError(ValueError):
  """Raised when `psyre.jax.batch_streams` receives invalid batch axes."""


def _jax_stack(vals: Sequence[Any], axis: int = 0) -> Any:
  if any(is_hival(v) for v in vals):
    return stack_hivals(vals, axis=axis)
  return jnp.stack(vals, axis=axis)


stack_streams = make_stack_streams(
    _jax_stack,
    make_jax_step_func,
    emit_comb_node,
    doc=(
        'Stacks one or more `jax.Array` or `HiType` `Stream`s along `axis` '
        '(via `jnp.stack` or registered/generic HiJAX stacking).'
    ),
)


unstack_stream = make_unstack_stream(
    jnp.asarray,
    jnp.moveaxis,
    make_jax_step_func,
    emit_comb_node,
    is_custom_fn=is_hival,
    custom_slice_fn=slice_hival_axis,
    doc=(
        'Unstacks a `jax.Array` or `HiType` `Stream` into a `size`-tuple '
        'of lane `Stream`s along `axis`.'
    ),
)


batch_streams = make_batch_streams(
    unstack_stream,
    stack_streams,
    require_builder,
    push_prefix,
    error_cls=BatchError,
    doc=(
        'Structural Stage-1 lane expansion instantiating `size` independent '
        'copies of `fn` on unstacked `jax.Array` or `HiType` `Stream` lanes. '
        'Supports arbitrary heterogeneous per-lane clocks, automata, and '
        'state machines.'
    ),
)


@functools.lru_cache(maxsize=256)
def _make_field_step(attr: str) -> Callable[..., Any]:
  def _read_field(val: Any) -> Any:
    return _get_hifield(val, attr)

  label = f'field({attr})'
  _read_field.__name__ = label
  return make_jax_step_func(_read_field, name=label, pure=True)


def field(stream: Any, attr: str, *, name: str = '') -> Any:
  """Reads attribute/property `attr` from a `Stream` carrying a `HiType`/struct.

  Emits a pure JAX-tagged combinational projection that fuses cleanly inside
  `fuse_jit_islands` / `jit_graph`, and executes eagerly on non-stream values.

  Args:
    stream: Input `Stream` (or eager value) carrying a `HiType` or struct.
    attr: Non-empty attribute/field name to read.
    name: Optional node/stream name override.

  Returns:
    A `Stream` (or eager value) carrying the extracted attribute.
  """
  if not isinstance(attr, str) or not attr:
    raise ValueError(f'field attr must be a non-empty str, got {attr!r}.')
  if not is_dynamic_leaf(stream):
    return _get_hifield(stream, attr)
  return emit_jax_comb_node(
      _make_field_step(attr),
      (stream,),
      {},
      name=name or f'field_{attr}',
  )


def unpack_struct(
    stream: Any, fields: Sequence[str], *, name: str = ''
) -> tuple[Any, ...]:
  """Projects named `fields` of a `Stream` carrying a `HiType`/struct.

  Each projected field is a pure JAX-tagged `Stream` eligible for CSE and
  `fuse_jit_islands`.

  Args:
    stream: Input `Stream` (or eager value) carrying a `HiType` or struct.
    fields: Non-empty sequence of attribute/field names to project.
    name: Optional prefix for emitted field stream names.

  Returns:
    A tuple of projected `Stream`s (or eager values) matching `fields`.
  """
  if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
    raise TypeError(
        'unpack_struct fields must be a sequence of field names, got '
        f'{type(fields).__name__}.'
    )
  field_names = tuple(fields)
  if not field_names or any(
      not isinstance(f, str) or not f for f in field_names
  ):
    raise ValueError(
        f'unpack_struct fields must be non-empty strings, got {fields!r}.'
    )
  if not is_dynamic_leaf(stream):
    return tuple(_get_hifield(stream, f) for f in field_names)
  target = _memoize_thunk(stream)
  prefix = f'{name}.' if name else ''
  return tuple(field(target, f, name=f'{prefix}{f}') for f in field_names)


@functools.lru_cache(maxsize=128)
def _make_unflatten_step(treedef: Any) -> Callable[..., Any]:
  def _unflatten(*leaves: Any) -> Any:
    return treedef.unflatten(leaves)

  _unflatten.__name__ = 'pack_stream'
  return make_jax_step_func(_unflatten, name='pack_stream', pure=True)


def pack_stream(tree: Any, *, name: str = '') -> Any:
  """Packs a PyTree of `Stream`s into a single JAX-tagged `Stream`."""
  leaves, treedef = jax.tree_util.tree_flatten(tree, is_leaf=is_dynamic_leaf)
  if not any(is_dynamic_leaf(leaf) for leaf in leaves):
    return tree
  dyn_inputs, node_kwargs = partition_comb_args(
      tuple(leaves), {}, static_literals=True
  )
  return emit_jax_comb_node(
      _make_unflatten_step(treedef),
      dyn_inputs,
      node_kwargs,
      name=name or 'pack_stream',
  )


def _memoize_thunk(stream: Any) -> Any:
  """Memoizes a Stage-1 thunk while preserving literal-stream metadata."""
  if not is_thunk(stream):
    return stream
  sentinel = object()
  cached: list[Any] = [sentinel]

  def _once() -> Any:
    if cached[0] is sentinel:
      cached[0] = force_thunk(stream)
    return cached[0]

  if getattr(stream, '_psyre_allow_literal_stream', False):
    setattr(_once, '_psyre_allow_literal_stream', True)
  return _once


@functools.lru_cache(maxsize=128)
def _make_flatten_step(treedef: Any) -> Callable[..., Any]:
  def _flatten(val: Any) -> Any:
    leaves = treedef.flatten_up_to(val)
    return leaves[0] if len(leaves) == 1 else tuple(leaves)

  _flatten.__name__ = 'unpack_stream'
  return make_jax_step_func(_flatten, name='unpack_stream', pure=True)


def unpack_stream(stream: Any, spec: Any, *, name: str = '') -> Any:
  """Unpacks a `Stream` carrying a tuple or PyTree into projected `Stream`s.

  Emits JAX-tagged projections so `fuse_jit_islands` fuses across them cleanly.

  Args:
    stream: Input `Stream` (or eager tuple/PyTree outside Stage 1).
    spec: Positive `int` tuple arity, `jax.tree_util.PyTreeDef`, or example
      PyTree whose structure (treating `Stream`/thunks as leaves) defines the
      projected output layout.
    name: Optional Stage-1 node name prefix.

  Returns:
    Tuple or PyTree of projected `Stream`s (or eager value when `stream` is not
    dynamic).
  """
  label = name or 'unpack_stream'
  if is_int_axis(spec):
    validate_positive_int(spec, 'unpack_stream spec')
    if not is_dynamic_leaf(stream):
      res = tuple(stream)
      if len(res) != spec:
        raise ValueError(
            f'unpack_stream expected {spec} elements, got {len(res)}.'
        )
      return res
    target = _memoize_thunk(stream)
    return tuple(
        emit_comb_node(
            make_proj_step_func(i, jax_tagged=True),
            (target,),
            {},
            name=f'{label}[{i}]',
        )
        for i in range(spec)
    )
  treedef = (
      spec
      if isinstance(spec, jax.tree_util.PyTreeDef)
      else jax.tree_util.tree_structure(spec, is_leaf=is_dynamic_leaf)
  )
  if not is_dynamic_leaf(stream):
    return treedef.unflatten(treedef.flatten_up_to(stream))
  n_leaves = treedef.num_leaves
  if n_leaves == 0:
    return treedef.unflatten(())
  emitted = emit_jax_comb_node(
      _make_flatten_step(treedef), (stream,), {}, name=label, nout=n_leaves
  )
  return treedef.unflatten((emitted,) if n_leaves == 1 else emitted)


def lift_transform(
    jax_transform: Callable[..., Callable[..., Any]],
    fn: Callable[..., Any],
    *t_args: Any,
    name: str = '',
    label: str = '',
    nout: int | None = None,
    require_pure: bool = True,
    inherit_nout: bool = True,
    **t_kwargs: Any,
) -> Callable[..., Any]:
  """Lifts a pure JAX function transformation pointwise onto Psyre `Stream`s.

  Applies `jax_transform` once to `unwrap_inst_func(fn)` (isolated from any
  enclosing Stage-1 `GraphBuilder`) and lifts the resulting callable via
  `psyre.jax.ops.lift_with_nout_spec`. Works uniformly on plain values (eager
  fast path), static `Stream`s, and dynamic `Stream`s, and composes across
  `jit`, `vmap`, `grad`, `value_and_grad`, `jacfwd`, `jacrev`, `hessian`, etc.

  Args:
    jax_transform: Higher-order JAX transformation (e.g. `jax.vmap`, `jax.grad`,
      `jax.jacrev`, `jax.remat`).
    fn: Instantaneous JAX callable or lifted `@psyre_comb` wrapper.
    *t_args: Positional arguments forwarded to `jax_transform`.
    name: Optional Stage-1 node name override.
    label: Optional transform name used in diagnostics and default node names.
    nout: Optional positive top-level output tuple arity.
    require_pure: Reject impure wrappers when `True` (default).
    inherit_nout: Inherit `fn`'s attached `nout` spec when `nout is None`.
    **t_kwargs: Keyword arguments forwarded to `jax_transform`.

  Returns:
    A lifted JAX-tagged callable operating pointwise on `Stream`s.
  """
  tname = label or callable_name(jax_transform, 'transform')
  if nout is not None:
    validate_positive_int(nout, f'psyre.jax.{tname} nout')
  raw_fn, is_pure = unwrap_jax_fn(fn, label=tname, require_pure=require_pure)
  transformed = jax_transform(isolate_stage1(raw_fn), *t_args, **t_kwargs)
  node_label = name or f'{tname}({callable_name(raw_fn, "fn")})'
  nout_spec = (
      nout
      if nout is not None
      else (read_wrapper_nout_spec(fn) if inherit_nout else None)
  )
  return lift_with_nout_spec(
      transformed,
      pure=is_pure,
      nout_spec=nout_spec,
      static_argnums=getattr(fn, '_psyre_static_argnums', ()),
      static_argnames=getattr(fn, '_psyre_static_argnames', ()),
      name=node_label,
  )


def _jax_vmap_unmapped_kwargs(
    fn: Callable[..., Any], **vm_kwargs: Any
) -> Callable[..., Any]:
  """Wraps `jax.vmap` so keyword arguments pass through unmapped."""
  vm_pos = jax.vmap(fn, **vm_kwargs)
  in_axes = vm_kwargs.get('in_axes', 0)

  def _call_with_kw(kw: Mapping[str, Any], *args: Any) -> Any:
    return fn(*args, **kw)

  kw_cache: dict[int, Callable[..., Any]] = {}

  @functools.wraps(fn)
  def _run(*args: Any, **kwargs: Any) -> Any:
    if not kwargs:
      return vm_pos(*args)
    arity = len(args)
    vm_kw = kw_cache.get(arity)
    if vm_kw is None:
      if isinstance(in_axes, (tuple, list)):
        full_axes = (None, *in_axes)
      else:
        full_axes = (None,) + (in_axes,) * arity
      vm_kw = jax.vmap(_call_with_kw, **{**vm_kwargs, 'in_axes': full_axes})
      kw_cache[arity] = vm_kw
    return vm_kw(kwargs, *args)

  return _run


def vmap(
    fn: Callable[..., Any],
    in_axes: Any = 0,
    out_axes: Any = 0,
    *,
    axis_name: Any = None,
    axis_size: int | None = None,
    spmd_axis_name: Any = None,
    nout: int | None = None,
    name: str = '',
) -> Callable[..., Any]:
  """Lifts `jax.vmap` pointwise onto dynamic and static Psyre `Stream`s.

  Vectorizes instantaneous JAX callables pointwise (preserving `pure=False` on
  already-lifted impure wrappers; use `batch_streams` for stateful, cyclic, or
  clocked Psyre subgraphs).

  Args:
    fn: Instantaneous JAX callable or lifted `@psyre_comb` wrapper.
    in_axes: Mapped input axis specification forwarded to `jax.vmap`.
    out_axes: Mapped output axis specification forwarded to `jax.vmap`.
    axis_name: Optional collective axis name forwarded to `jax.vmap`.
    axis_size: Optional explicit positive batch size.
    spmd_axis_name: Optional SPMD axis name forwarded to `jax.vmap`.
    nout: Optional positive top-level output tuple arity override.
    name: Optional Stage-1 node name override.

  Returns:
    Vectorized JAX-tagged callable operating pointwise on `Stream`s.
  """
  if axis_size is not None:
    validate_positive_int(axis_size, 'vmap axis_size')
  extra = {
      k: v
      for k, v in (
          ('axis_name', axis_name),
          ('axis_size', axis_size),
          ('spmd_axis_name', spmd_axis_name),
      )
      if v is not None
  }
  return lift_transform(
      _jax_vmap_unmapped_kwargs,
      fn,
      in_axes=in_axes,
      out_axes=out_axes,
      label='vmap',
      nout=nout,
      require_pure=False,
      name=name or f'vmap({callable_name(unwrap_inst_func(fn), "fn")})',
      **extra,
  )


def _reject_bool_argnums(argnums: int | Sequence[int]) -> None:
  if isinstance(argnums, bool) or (
      isinstance(argnums, Sequence)
      and not isinstance(argnums, (str, bytes))
      and any(isinstance(i, bool) for i in argnums)
  ):
    raise TypeError('argnums must be an int or sequence of ints, not bool.')


def grad(
    fun: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    *,
    nout: int | None = None,
    name: str = '',
) -> Callable[..., Any]:
  """Lifts `jax.grad` pointwise onto pure instantaneous JAX callables.

  Returns a single `Stream` carrying the gradient PyTree (or `(grads, aux)`
  when `has_aux=True`). Use `unpack_stream` to split a structured gradient
  stream into per-leaf `Stream`s.

  Args:
    fun: Pure instantaneous JAX callable returning a scalar (or `(scalar, aux)`
      when `has_aux=True`).
    argnums: Positional argument index or sequence of indices to differentiate.
    has_aux: Whether `fun` returns `(value, aux)`.
    holomorphic: Forwarded to `jax.grad`.
    allow_int: Forwarded to `jax.grad`.
    nout: Optional positive top-level output tuple arity override.
    name: Optional Stage-1 node name override.

  Returns:
    Lifted gradient callable operating pointwise on `Stream`s.
  """
  _reject_bool_argnums(argnums)
  return lift_transform(
      jax.grad,
      fun,
      argnums=argnums,
      has_aux=has_aux,
      holomorphic=holomorphic,
      allow_int=allow_int,
      nout=nout if nout is not None else (2 if has_aux else None),
      inherit_nout=False,
      name=name,
  )


def value_and_grad(
    fun: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    *,
    nout: int | None = None,
    name: str = '',
) -> Callable[..., Any]:
  """Lifts `jax.value_and_grad` pointwise onto pure instantaneous JAX callables.

  Returns `(value, grads)` (where `value` carries `(loss, aux)` when
  `has_aux=True`, and `grads` carries the gradient PyTree on one `Stream`). Use
  `unpack_stream` to project nested tuples/PyTrees into separate `Stream`s.

  Args:
    fun: Pure instantaneous JAX callable returning a scalar (or `(scalar, aux)`
      when `has_aux=True`).
    argnums: Positional argument index or sequence of indices to differentiate.
    has_aux: Whether `fun` returns `(value, aux)`.
    holomorphic: Forwarded to `jax.value_and_grad`.
    allow_int: Forwarded to `jax.value_and_grad`.
    nout: Optional positive top-level output tuple arity override.
    name: Optional Stage-1 node name override.

  Returns:
    Lifted value-and-gradient callable operating pointwise on `Stream`s.
  """
  _reject_bool_argnums(argnums)
  return lift_transform(
      jax.value_and_grad,
      fun,
      argnums=argnums,
      has_aux=has_aux,
      holomorphic=holomorphic,
      allow_int=allow_int,
      nout=nout if nout is not None else 2,
      inherit_nout=False,
      name=name,
  )


def _matches_dtype(val: Any, source_dtype: Any) -> bool:
  if is_hival(val):
    return False
  if not is_array_object(val) and not is_numpy_scalar(val):
    return source_dtype is None and isinstance(val, float)
  try:
    dt = jnp.result_type(val)
  except TypeError:
    return False
  return (
      dt == jnp.dtype(source_dtype)
      if source_dtype is not None
      else jnp.issubdtype(dt, jnp.floating)
  )


def _rewrite_graph_nodes(
    graph: Graph,
    leaf_fn: Callable[[Any], Any],
    *,
    ops: Iterable[str] | None = None,
    primitives: Iterable[Any] | None = None,
    preferred_element_type: Any = None,
    include_stream_ops: bool = False,
    fallback_name: str = 'rewrite_op',
) -> Graph:
  """Clones `graph`, rewriting matching node input leaves with `leaf_fn`."""
  graph.require_finalized()
  pref_dt = (
      None
      if preferred_element_type is None
      else jnp.dtype(preferred_element_type)
  )
  op_filter = None if ops is None else frozenset(ops)
  prim_items = () if primitives is None else tuple(primitives)
  prim_names = frozenset(p for p in prim_items if isinstance(p, str))
  prim_objs = frozenset(p for p in prim_items if not isinstance(p, str))

  def _should_rewrite(node: Node) -> bool:
    if (
        node.is_stateful
        or getattr(node.step_func, '_psyre_inst_func', None) is None
    ):
      return False
    backend_match = is_jax_step_func(node) or (
        include_stream_ops and node.is_stream_op()
    )
    if op_filter is None and primitives is None:
      return backend_match
    if op_filter is not None and node.op in op_filter and backend_match:
      return True
    prim = get_primitive(node)
    return (
        primitives is not None
        and prim is not None
        and (prim in prim_objs or getattr(prim, 'name', '') in prim_names)
    )

  def _wrap_step(node: Node) -> Callable[..., Any]:
    raw_fn = getattr(node.step_func, '_psyre_inst_func')
    node_kwargs = node.kwargs
    prim = get_primitive(node)
    prim_name = getattr(prim, 'name', '')
    use_pref = pref_dt is not None and (
        node.op in _PREFERRED_DTYPE_OPS or prim_name in _PREFERRED_DTYPE_PRIMS
    )
    pref_positions = {'dot_general': 4, 'conv_general_dilated': 10}
    pref_pos = pref_positions.get(prim_name, pref_positions.get(node.op))
    keep_non_jax = (
        not is_jax_step_func(node)
        and node.is_stream_op()
        and node.op in NON_TRACED_STREAM_OPS
    )

    def _rewritten_inst(*vals: Any) -> Any:
      c_args, c_kw = materialize_comb_call(node_kwargs, vals)
      c_args = tuple(jax.tree_util.tree_map(leaf_fn, a) for a in c_args)
      if c_kw:
        c_kw = {
            k: (
                v
                if k in ('preferred_element_type', 'dtype')
                else jax.tree_util.tree_map(leaf_fn, v)
            )
            for k, v in c_kw.items()
        }
      has_pos_slot = pref_pos is not None and len(c_args) > pref_pos
      pos_pinned = has_pos_slot and c_args[pref_pos] is not None
      if (
          use_pref
          and c_kw.get('preferred_element_type') is None
          and not pos_pinned
      ):
        if has_pos_slot:
          c_args = c_args[:pref_pos] + (pref_dt,) + c_args[pref_pos + 1 :]
        else:
          c_kw = {**c_kw, 'preferred_element_type': pref_dt}
      return raw_fn(*c_args, **c_kw) if c_kw else raw_fn(*c_args)

    _rewritten_inst.__name__ = callable_name(raw_fn, fallback_name)
    if keep_non_jax:
      return make_comb_step_func(_rewritten_inst, name=node.op)
    return make_jax_step_func(_rewritten_inst, name=node.op, primitive=prim)

  new_graph, stream_map = graph.clone_streams()
  for node in graph.nodes:
    if _should_rewrite(node):
      new_graph.copy_node_into(
          node, stream_map, step_func=_wrap_step(node), kwargs={}
      )
    else:
      new_graph.copy_node_into(node, stream_map)
  if graph.output is not None:
    new_graph.set_output(
        map_output_leaves(lambda s: stream_map.get(s.id, s), graph.output)
    )
  new_graph.mark_finalized()
  return new_graph


def rewrite_dtype(
    graph: Graph,
    *,
    target_dtype: Any,
    source_dtype: Any = None,
    ops: Iterable[str] | None = None,
    primitives: Iterable[Any] | None = None,
    preferred_element_type: Any = None,
    include_stream_ops: bool = False,
) -> Graph:
  """Returns a cloned `Graph` casting inputs of matching JAX/lax nodes."""
  target_dt = jnp.dtype(target_dtype)
  src_dt = None if source_dtype is None else jnp.dtype(source_dtype)
  return _rewrite_graph_nodes(
      graph,
      lambda leaf: (
          jnp.asarray(leaf, dtype=target_dt)
          if _matches_dtype(leaf, src_dt)
          else leaf
      ),
      ops=ops,
      primitives=primitives,
      preferred_element_type=preferred_element_type,
      include_stream_ops=include_stream_ops,
      fallback_name='cast_op',
  )


def rewrite_types(
    graph: Graph,
    converter: Callable[[Any], Any],
    *,
    ops: Iterable[str] | None = None,
    primitives: Iterable[Any] | None = None,
    include_stream_ops: bool = False,
) -> Graph:
  """Returns a cloned `Graph` applying `converter` to leaves of matching nodes.

  Generalizes `rewrite_dtype` to custom `HiType` conversions (e.g. quantizing
  floating leaves into a block-floating-point or fixed-point `HiType`).

  Args:
    graph: Finalized source `Graph` to clone and rewrite.
    converter: Callable applied to each PyTree leaf of matching node inputs
      (skipping `dtype` and `preferred_element_type` kwargs).
    ops: Optional filter of node op names to rewrite.
    primitives: Optional filter of primitive objects or names to rewrite.
    include_stream_ops: Whether to also rewrite non-JAX stream operator nodes.

  Returns:
    A new finalized `Graph` with `converter` applied to matching nodes.
  """
  if not is_callable_target(converter):
    raise TypeError(
        f'rewrite_types converter must be callable, got {type(converter)}.'
    )
  return _rewrite_graph_nodes(
      graph,
      converter,
      ops=ops,
      primitives=primitives,
      include_stream_ops=include_stream_ops,
      fallback_name='convert_op',
  )
