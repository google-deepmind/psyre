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
"""Block-floating-point and packed-record HiJAX examples for `psyre.jax`.

Defines two custom `jax.experimental.hijax` types without touching private
`jax._src` internals:

- `BlockFloat`: block-scaled `int8` mantissas paired with a shared `float32`
  scale per block, supporting `vmap` (`BlockFloatSpec`), straight-through
  estimator (STE) reverse-mode differentiation (`psyre.jax.value_and_grad`),
  and custom `HiPrim`s (`quantize`, `dequantize`, `block_dot`, `block_ema`).
- `PackedPacket`: composite record carrying `(data, tag, valid)` fields with
  `aval_property` accessors for `psyre.jax.field`, `unpack_struct`,
  `stack_streams`, `unstack_stream`, and `batch_streams`.

Demonstrates three reactive Psyre circuits:
1. `build_block_fp_filter`: multi-clock `match`/`case` + `fby` + `reset`
   block-FP filter with `make_hijax_namespace` and `fuse_jit_islands` /
   `jit_graph`.
2. `build_ste_online_adapt`: online STE weight adaptation across ticks using
   `psyre.jax.value_and_grad` through `BlockFloat` quantization with `reset`.
3. `build_batched_packet_router`: structural multi-lane `batch_streams` over
   `PackedPacket` streams paired with `psyre.jax.vmap` over `BlockFloat`.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import types
from typing import Any

# pylint: disable=g-import-not-at-top
try:
  import jax
  from jax.experimental import hijax as jhijax
  import jax.numpy as jnp
except ImportError as err:  # pragma: no cover
  raise ImportError(
      'psyre.jax.examples.hijax_block_fp requires JAX with '
      'jax.experimental.hijax. Install it with: pip install "psyre[jax]"'
  ) from err

# pylint: disable=g-importing-member,g-multiple-import
from psyre import jax as srjax
from psyre.builder import build_graph
from psyre.common import Timing, fby, psyre_node, reset
from psyre.graph import Graph
from psyre.match import case, match
from psyre.stream import Stream
# pylint: enable=g-import-not-at-top,g-importing-member,g-multiple-import


# ---------------------------------------------------------------------------
# 1. BlockFloat HiType (int8 mantissa + shared float32 scale per block)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BlockFloat:
  """Block-scaled floating-point tensor (`mantissa: int8`, `scale: float32`)."""

  mantissa: jax.Array
  scale: jax.Array


@dataclasses.dataclass(frozen=True)
class BlockFloatSpec(jhijax.MappingSpec):
  """`vmap` axis spec for batch dimensions of `BlockFloat`."""

  axis: int


@dataclasses.dataclass(frozen=True)
class BlockFloatTy(jhijax.HiType):
  """Abstract `HiType` for `BlockFloat` with shape `(*batch, block_size)`."""

  shape: tuple[int, ...]

  def __post_init__(self) -> None:
    if not self.shape:
      raise ValueError('BlockFloat requires at least one block axis.')

  def lo_ty(self) -> list[Any]:
    return [
        jhijax.ShapedArray(self.shape, jnp.int8),
        jhijax.ShapedArray(self.shape[:-1], jnp.float32),
    ]

  def lower_val(self, hi_val: BlockFloat) -> list[jax.Array]:
    return [hi_val.mantissa, hi_val.scale]

  def raise_val(self, mantissa: jax.Array, scale: jax.Array) -> BlockFloat:
    return BlockFloat(mantissa, scale)

  def to_tangent_aval(self) -> Any:
    return jhijax.ShapedArray(self.shape, jnp.float32)

  def dec_rank(self, size: int, spec: Any) -> BlockFloatTy:
    ax = spec.axis if isinstance(spec, BlockFloatSpec) else int(spec)
    if ax < 0:
      ax += len(self.shape)
    if not 0 <= ax < len(self.shape) - 1:
      raise ValueError('Cannot unmap the inner block axis of BlockFloat.')
    if self.shape[ax] != size:
      raise ValueError(f'Axis {ax} size {self.shape[ax]} != {size}.')
    return BlockFloatTy(self.shape[:ax] + self.shape[ax + 1 :])

  def inc_rank(self, size: int, spec: Any) -> BlockFloatTy:
    ax = spec.axis if isinstance(spec, BlockFloatSpec) else int(spec)
    if ax < 0:
      ax += len(self.shape) + 1
    if not 0 <= ax <= len(self.shape) - 1:
      raise ValueError('Cannot insert batch axis after inner block axis.')
    return BlockFloatTy(self.shape[:ax] + (size,) + self.shape[ax:])

  def leading_axis_spec(self) -> BlockFloatSpec:
    return BlockFloatSpec(0)

  mantissa = jhijax.aval_property(
      lambda self: _GetBlockFloatFieldPrim(self, 'mantissa')(self)
  )
  scale = jhijax.aval_property(
      lambda self: _GetBlockFloatFieldPrim(self, 'scale')(self)
  )


jhijax.register_hitype(BlockFloat, lambda bf: BlockFloatTy(bf.mantissa.shape))


class _GetBlockFloatFieldPrim(jhijax.HiPrim):
  """Extracts `mantissa` or `scale` from a `BlockFloat` value or tracer."""

  def __init__(self, x: Any, attr: str):
    ty = jax.typeof(x)
    self.in_avals = (ty,)
    self.out_aval = (
        jhijax.ShapedArray(ty.shape, jnp.int8)
        if attr == 'mantissa'
        else jhijax.ShapedArray(ty.shape[:-1], jnp.float32)
    )
    self.params = {'attr': attr}
    super().__init__()

  def expand(self, bf: BlockFloat) -> jax.Array:
    return bf.mantissa if self.params['attr'] == 'mantissa' else bf.scale


class _QuantizePrim(jhijax.HiPrim):
  """Quantizes `float32[*batch, D]` to `BlockFloat` with STE backward pass."""

  def __init__(self, x: Any):
    x_ty = jax.typeof(x)
    self.in_avals = (x_ty,)
    self.out_aval = BlockFloatTy(x_ty.shape)
    self.params = {}
    super().__init__()

  def expand(self, x: jax.Array) -> BlockFloat:
    x_f32 = x.astype(jnp.float32)
    max_abs = jnp.max(jnp.abs(x_f32), axis=-1)
    scale = jnp.where(max_abs > 0, max_abs / 127.0, 1.0).astype(jnp.float32)
    mantissa = jnp.clip(
        jnp.round(x_f32 / scale[..., None]), -127.0, 127.0
    ).astype(jnp.int8)
    return BlockFloat(mantissa, scale)

  def vjp_fwd(self, nzs_in: Any, x: Any) -> tuple[Any, tuple[()]]:
    del nzs_in
    return self(x), ()

  def vjp_bwd_retval(self, res: Any, g: Any) -> tuple[Any, ...]:
    del res
    return (g,)

  def batch(self, axis_data: Any, args: Any, dims: Any) -> tuple[Any, Any]:
    del axis_data
    (x,), (d,) = args, dims
    if d is None:
      return quantize(x), None
    x = jnp.moveaxis(x, d, 0)
    return quantize(x), BlockFloatSpec(0)


class _DequantizePrim(jhijax.HiPrim):
  """Dequantizes `BlockFloat` back to `float32` with STE backward pass."""

  def __init__(self, bf: Any):
    bf_ty = jax.typeof(bf)
    self.in_avals = (bf_ty,)
    self.out_aval = jhijax.ShapedArray(bf_ty.shape, jnp.float32)
    self.params = {}
    super().__init__()

  def expand(self, bf: BlockFloat) -> jax.Array:
    return bf.mantissa.astype(jnp.float32) * bf.scale[..., None]

  def vjp_fwd(self, nzs_in: Any, bf: Any) -> tuple[Any, tuple[()]]:
    del nzs_in
    return self(bf), ()

  def vjp_bwd_retval(self, res: Any, g: Any) -> tuple[Any, ...]:
    del res
    return (g,)

  def batch(self, axis_data: Any, args: Any, dims: Any) -> tuple[Any, Any]:
    del axis_data
    (bf,), (d,) = args, dims
    if d is None:
      return dequantize(bf), None
    ax = d.axis if isinstance(d, BlockFloatSpec) else int(d)
    return dequantize(bf), ax


class _BlockDotPrim(jhijax.HiPrim):
  """Inner product over the inner block axis of two `BlockFloat` values."""

  def __init__(self, a: Any, b: Any):
    a_ty = jax.typeof(a)
    b_ty = jax.typeof(b)
    if a_ty != b_ty:
      raise TypeError(
          f'block_dot expects matching BlockFloat types, got {a_ty} and {b_ty}.'
      )
    self.in_avals = (a_ty, b_ty)
    self.out_aval = jhijax.ShapedArray(a_ty.shape[:-1], jnp.float32)
    self.params = {}
    super().__init__()

  def expand(self, a: BlockFloat, b: BlockFloat) -> jax.Array:
    int_dot = jnp.sum(
        a.mantissa.astype(jnp.int32) * b.mantissa.astype(jnp.int32), axis=-1
    )
    return int_dot.astype(jnp.float32) * (a.scale * b.scale)

  def batch(self, axis_data: Any, args: Any, dims: Any) -> tuple[Any, Any]:
    del axis_data
    (a, b), (da, db) = args, dims

    def _dim_axis(d: Any) -> int | None:
      if d is None:
        return None
      return d.axis if isinstance(d, BlockFloatSpec) else int(d)

    def _align(bf: BlockFloat, ax: int | None) -> tuple[jax.Array, jax.Array]:
      if ax is None:
        return bf.mantissa[None, ...], bf.scale[None, ...]
      norm = ax + bf.mantissa.ndim if ax < 0 else ax
      return jnp.moveaxis(bf.mantissa, norm, 0), jnp.moveaxis(bf.scale, norm, 0)

    ax_a, ax_b = _dim_axis(da), _dim_axis(db)
    if ax_a is None and ax_b is None:
      return block_dot(a, b), None
    m_a, s_a = _align(a, ax_a)
    m_b, s_b = _align(b, ax_b)
    int_dot = jnp.sum(
        m_a.astype(jnp.int32) * m_b.astype(jnp.int32), axis=-1
    )
    return int_dot.astype(jnp.float32) * (s_a * s_b), 0


def quantize(x: jax.Array) -> BlockFloat:
  """Quantizes a `float32` array along its last axis into `BlockFloat`."""
  return _QuantizePrim(x)(x)


def dequantize(bf: BlockFloat) -> jax.Array:
  """Dequantizes a `BlockFloat` tensor back to `float32`."""
  return _DequantizePrim(bf)(bf)


def block_dot(a: BlockFloat, b: BlockFloat) -> jax.Array:
  """Computes the block-scaled inner product of two `BlockFloat` tensors."""
  return _BlockDotPrim(a, b)(a, b)


def block_ema(
    prev: BlockFloat, cur: BlockFloat, alpha: float = 0.5
) -> BlockFloat:
  """Re-quantized exponential moving average over two `BlockFloat` tensors."""
  blended = (1.0 - alpha) * dequantize(prev) + alpha * dequantize(cur)
  return quantize(blended)


# ---------------------------------------------------------------------------
# 2. PackedPacket HiType (composite record with named field accessors)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PackedPacket:
  """Composite packet carrying `(data: int8[*batch, D], tag: uint8[*batch], valid: bool[*batch])`."""

  data: jax.Array
  tag: jax.Array
  valid: jax.Array


@dataclasses.dataclass(frozen=True)
class PackedPacketTy(jhijax.HiType):
  """Abstract `HiType` for `PackedPacket` with batch shape `shape`."""

  shape: tuple[int, ...]
  width: int

  def lo_ty(self) -> list[Any]:
    return [
        jhijax.ShapedArray((*self.shape, self.width), jnp.int8),
        jhijax.ShapedArray(self.shape, jnp.uint8),
        jhijax.ShapedArray(self.shape, jnp.bool_),
    ]

  def lower_val(self, hi_val: PackedPacket) -> list[jax.Array]:
    return [hi_val.data, hi_val.tag, hi_val.valid]

  def raise_val(
      self, data: jax.Array, tag: jax.Array, valid: jax.Array
  ) -> PackedPacket:
    return PackedPacket(data, tag, valid)

  def dec_rank(self, size: int, spec: Any) -> PackedPacketTy:
    ax = int(spec)
    if ax < 0:
      ax += len(self.shape)
    if not 0 <= ax < len(self.shape) or self.shape[ax] != size:
      raise ValueError(f'Cannot unmap axis {ax} size {size} from {self.shape}.')
    return PackedPacketTy(self.shape[:ax] + self.shape[ax + 1 :], self.width)

  def inc_rank(self, size: int, spec: Any) -> PackedPacketTy:
    ax = int(spec)
    if ax < 0:
      ax += len(self.shape) + 1
    if not 0 <= ax <= len(self.shape):
      raise ValueError(f'Cannot insert axis {ax} into {self.shape}.')
    return PackedPacketTy(
        self.shape[:ax] + (size,) + self.shape[ax:], self.width
    )

  def leading_axis_spec(self) -> int:
    return 0

  data = jhijax.aval_property(
      lambda self: _GetPacketFieldPrim(self, 'data')(self)
  )
  tag = jhijax.aval_property(
      lambda self: _GetPacketFieldPrim(self, 'tag')(self)
  )
  valid = jhijax.aval_property(
      lambda self: _GetPacketFieldPrim(self, 'valid')(self)
  )


jhijax.register_hitype(
    PackedPacket,
    lambda pkt: PackedPacketTy(pkt.tag.shape, pkt.data.shape[-1]),
)


class _GetPacketFieldPrim(jhijax.HiPrim):
  """Extracts `data`, `tag`, or `valid` from a `PackedPacket`."""

  def __init__(self, pkt: Any, attr: str):
    ty = jax.typeof(pkt)
    self.in_avals = (ty,)
    if attr == 'data':
      self.out_aval = jhijax.ShapedArray((*ty.shape, ty.width), jnp.int8)
    elif attr == 'tag':
      self.out_aval = jhijax.ShapedArray(ty.shape, jnp.uint8)
    else:
      self.out_aval = jhijax.ShapedArray(ty.shape, jnp.bool_)
    self.params = {'attr': attr}
    super().__init__()

  def expand(self, pkt: PackedPacket) -> jax.Array:
    return getattr(pkt, self.params['attr'])


class _MakePacketPrim(jhijax.HiPrim):
  """Tracing-safe constructor for `PackedPacket` values."""

  def __init__(self, data: Any, tag: Any, valid: Any):
    d_ty, t_ty, v_ty = jax.typeof(data), jax.typeof(tag), jax.typeof(valid)
    self.in_avals = (d_ty, t_ty, v_ty)
    self.out_aval = PackedPacketTy(t_ty.shape, d_ty.shape[-1])
    self.params = {}
    super().__init__()

  def expand(
      self, data: jax.Array, tag: jax.Array, valid: jax.Array
  ) -> PackedPacket:
    return PackedPacket(data=data, tag=tag, valid=valid)


def make_packet(
    data: jax.Array, tag: jax.Array, valid: jax.Array
) -> PackedPacket:
  """Constructs a `PackedPacket` with canonical field dtypes."""
  d = jnp.asarray(data, dtype=jnp.int8)
  t = jnp.asarray(tag, dtype=jnp.uint8)
  v = jnp.asarray(valid, dtype=jnp.bool_)
  return _MakePacketPrim(d, t, v)(d, t, v)


def mask_packet(pkt: PackedPacket, gain: int = 1) -> PackedPacket:
  """Zeros inactive packet lanes and scales active `int8` payload by `gain`."""
  scaled = jnp.clip(
      pkt.data.astype(jnp.int32) * gain, -127, 127
  ).astype(jnp.int8)
  gated = jnp.where(pkt.valid[..., None], scaled, jnp.int8(0))
  return _MakePacketPrim(gated, pkt.tag, pkt.valid)(gated, pkt.tag, pkt.valid)


# External HiJAX module lifted onto Psyre Streams via `make_hijax_namespace`.
_HIJAX_OPS_MODULE = types.SimpleNamespace(
    __name__='block_fp',
    BlockFloat=BlockFloat,
    BlockFloatSpec=BlockFloatSpec,
    PackedPacket=PackedPacket,
    quantize=quantize,
    dequantize=dequantize,
    block_dot=block_dot,
    block_ema=block_ema,
    make_packet=make_packet,
    mask_packet=mask_packet,
)
bfp = srjax.make_hijax_namespace(_HIJAX_OPS_MODULE, label='block_fp')


# ---------------------------------------------------------------------------
# 3. Reactive Psyre example circuits
# ---------------------------------------------------------------------------


def build_block_fp_filter(
    samples: Sequence[jax.Array],
    weights: Sequence[jax.Array],
    active: Sequence[bool],
    rst: Sequence[bool],
    *,
    timing: Timing = Timing.SYNC,
) -> Graph:
  """Builds a multi-clock block-FP EMA filter + dot scorer with `match`/`reset`.

  Args:
    samples: Input `float32[D]` sample sequence.
    weights: Reference `float32[D]` weight vector sequence.
    active: Boolean enable stream gating active-branch evaluation.
    rst: Boolean reset stream re-initializing the block-FP EMA register.
    timing: Psyre graph timing (`SYNC` or `ASYNC`).

  Returns:
    Finalized Psyre `Graph` with outputs `{'score', 'scale', 'filtered'}`.
  """
  dim = int(samples[0].shape[-1])
  zero_bf = quantize(jnp.zeros((dim,), dtype=jnp.float32))

  @psyre_node('block_fp_filter')
  def _filter(
      x_s: Stream, w_s: Stream, en_s: Stream, rst_s: Stream
  ) -> dict[str, Stream]:
    with match(en_s) as m:
      with case(True):
        with reset(rst_s):
          qx = bfp.quantize(x_s)
          ema = fby(zero_bf, lambda: bfp.block_ema(ema, qx, alpha=0.5))
        qw = bfp.quantize(w_s)
        _, sc = srjax.unpack_struct(ema, ('mantissa', 'scale'), name='ema')
        m.score = bfp.block_dot(ema, qw)
        m.scale = sc
        m.filtered = bfp.dequantize(ema)
      with case(False):
        m.score = jnp.array(0.0, dtype=jnp.float32)
        m.scale = jnp.array(0.0, dtype=jnp.float32)
        m.filtered = jnp.zeros((dim,), dtype=jnp.float32)
    return {'score': m.score, 'scale': m.scale, 'filtered': m.filtered}

  def _prog() -> dict[str, Stream]:
    return _filter(
        Stream.on_base(list(samples)),
        Stream.on_base(list(weights)),
        Stream.on_base(list(active)),
        Stream.on_base(list(rst)),
    )

  return build_graph(_prog, timing=timing, optimize=True)


def build_ste_online_adapt(
    targets: Sequence[jax.Array],
    rst: Sequence[bool],
    *,
    lr: float = 0.25,
    timing: Timing = Timing.SYNC,
) -> Graph:
  """Builds a resettable online STE block-FP adaptation loop.

  Args:
    targets: Sequence of target `float32[D]` vectors.
    rst: Boolean reset stream restoring weights to zero.
    lr: Gradient descent step size.
    timing: Psyre graph timing (`SYNC` or `ASYNC`).

  Returns:
    Finalized Psyre `Graph` returning `(loss, dequantized_weights)`.
  """
  dim = int(targets[0].shape[-1])

  def _ste_loss(w: jax.Array, target: jax.Array) -> jax.Array:
    qw = quantize(w)
    return jnp.sum((dequantize(qw) - target) ** 2)

  loss_and_grad = srjax.value_and_grad(_ste_loss)

  @psyre_node('ste_online_adapt')
  def _adapt(target_s: Stream, rst_s: Stream) -> tuple[Stream, Stream]:
    with reset(rst_s):
      w = fby(jnp.zeros((dim,), dtype=jnp.float32), lambda: w - lr * grad_w)
      loss, grad_w = loss_and_grad(w, target_s)
    return loss, bfp.dequantize(bfp.quantize(w))

  return build_graph(
      lambda: _adapt(Stream(list(targets)), Stream.on_base(list(rst))),
      timing=timing,
      optimize=True,
  )


def build_batched_packet_router(
    lane0: Sequence[PackedPacket],
    lane1: Sequence[PackedPacket],
    batch_inputs: Sequence[jax.Array],
    *,
    timing: Timing = Timing.SYNC,
) -> Graph:
  """Combines structural `batch_streams` on `PackedPacket` with `vmap` on `BlockFloat`.

  Args:
    lane0: First `PackedPacket` lane sequence.
    lane1: Second `PackedPacket` lane sequence.
    batch_inputs: Sequence of `float32[2, D]` arrays scored via `vmap`.
    timing: Psyre graph timing (`SYNC` or `ASYNC`).

  Returns:
    Finalized Psyre `Graph` returning `{'lane0_data', 'lane1_data', 'lane0_tag',
    'scores', 'dequantized'}`.
  """
  width = int(lane0[0].data.shape[-1])
  init_pkt = make_packet(
      jnp.zeros((width,), dtype=jnp.int8), jnp.uint8(0), jnp.bool_(False)
  )
  vm_deq = srjax.vmap(
      dequantize, in_axes=BlockFloatSpec(0), out_axes=0, axis_size=2
  )
  vm_dot = srjax.vmap(
      block_dot,
      in_axes=(BlockFloatSpec(0), BlockFloatSpec(0)),
      out_axes=0,
      axis_size=2,
  )

  @psyre_node('batched_packet_router')
  def _router(
      s0: Stream, s1: Stream, x_batch: Stream
  ) -> dict[str, Stream]:
    stacked = srjax.stack_streams(s0, s1, axis=0, name='pkt_pair')
    routed = srjax.batch_streams(
        lambda lane: fby(init_pkt, lambda: bfp.mask_packet(lane, gain=2)),
        stacked,
        size=2,
        in_axes=0,
        out_axis=0,
        name='lane_pipe',
    )
    out0, out1 = srjax.unstack_stream(routed, size=2, axis=0, name='out_lane')
    q_batch = bfp.quantize(x_batch)
    scores = vm_dot(q_batch, q_batch)
    return {
        'lane0_data': srjax.field(out0, 'data', name='l0_data'),
        'lane1_data': srjax.field(out1, 'data', name='l1_data'),
        'lane0_tag': srjax.field(out0, 'tag', name='l0_tag'),
        'scores': scores,
        'dequantized': vm_deq(q_batch),
    }

  return build_graph(
      lambda: _router(
          Stream(list(lane0)),
          Stream(list(lane1)),
          Stream(list(batch_inputs)),
      ),
      timing=timing,
      optimize=True,
  )
