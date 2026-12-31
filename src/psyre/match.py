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
"""Psyre match context manager and shared block/arm output infrastructure.

Provides clocked pattern matching (`match`/`case`/`default`), shared inter-arm
memory (`last`), and the block/arm records (`BlockContext`, `BlockHandle`,
`MatchArm`, `ArmRecord`, `active_block`) shared with `psyre.automaton`
following Lucid Synchrone v3 and Heptagon/BZR (Colaço, Pagano & Pouzet,
*EMSOFT* 2005). Stage-1 arm confinement and lowering live in
`psyre.arm_lowering`.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import contextvars
import dataclasses
import enum
import types
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    ArmScope,
    CapturedEnv,
    MergeSelector,
    TagKey,
    Thunk,
    UNSET,
    WhenSelector,
    active_builder,
    arm_stack,
    fby,
    is_namedtuple,
    is_thunk,
    matches_tag,
    merge,
    prepare_iterated_n,
    push_arm,
    reject_sentinel,
    tag_key,
    when,
)
from psyre.payload import (
    aux_equal,
    contains_stream_or_thunk,
    decompose_container,
    get_pytree_node,
    is_nan_scalar,
    is_numpy_bool,
    reject_callable,
)
from psyre.stream import Stream, resolve_stream

# pylint: enable=g-importing-member,g-multiple-import

__all__ = (
    'case',
    'default',
    'last',
    'match',
)


@dataclasses.dataclass(frozen=True, slots=True)
class MatchArm:
  """Descriptor for a single arm of a match() or automaton() block."""

  values: tuple[Any, ...] = ()
  is_wildcard: bool = False


@dataclasses.dataclass(slots=True)
class ArmRecord:
  """Collected transitions, arm scope, and named outputs for a single arm."""

  arm: MatchArm
  arm_scope: ArmScope
  strong_transitions: list[Any] = dataclasses.field(default_factory=list)
  weak_transitions: list[Any] = dataclasses.field(default_factory=list)
  outputs: dict[str, Any] = dataclasses.field(default_factory=dict)
  output_envs: dict[str, CapturedEnv] = dataclasses.field(default_factory=dict)
  arm_env: CapturedEnv | None = None
  reset_thunk: Any = None
  reset_stream: Any = None


@dataclasses.dataclass(slots=True)
class BlockContext:
  """Active Stage-1 construction state for a match() or automaton() block."""

  kind: str
  enclosing_env: CapturedEnv
  active_selector: Any = None
  init: Any = UNSET
  s_stream: Any = None
  r_stream: Any = None
  ns_stream: Any = None
  nr_stream: Any = None
  claimed_tags: list[Any] = dataclasses.field(default_factory=list)
  has_wildcard: bool = False
  arm_records: list[ArmRecord] = dataclasses.field(default_factory=list)
  active_arm: ArmRecord | None = None
  unconsumed_unless: list[Any] = dataclasses.field(default_factory=list)
  default_outputs: dict[str, Any] = dataclasses.field(default_factory=dict)
  default_output_envs: dict[str, CapturedEnv] = dataclasses.field(
      default_factory=dict
  )
  merged_outputs: dict[str, Any] = dataclasses.field(default_factory=dict)
  finalized: bool = False


active_block: contextvars.ContextVar[BlockContext | None] = (
    contextvars.ContextVar('psyre_active_block', default=None)
)

_BLOCK_HANDLE_RESERVED_ATTRS = frozenset({'keys', 'items', 'values', 'get'})


class BlockHandle(Mapping[str, Any]):
  """Namespace binding per-arm outputs and exposing merged output Streams."""

  _psyre_is_block_handle: bool = True
  _ctx: BlockContext

  def __init__(self, ctx: BlockContext):
    super().__setattr__('_ctx', ctx)

  def __getattr__(self, name: str) -> Any:
    ctx = self._ctx
    if ctx.finalized:
      if ctx.kind == 'automaton' and name == 'state':
        return ctx.s_stream
      if name in ctx.merged_outputs:
        return ctx.merged_outputs[name]
      raise AttributeError(f'{ctx.kind}() handle has no output {name!r}.')
    if ctx.kind == 'automaton' and name == 'state':
      raise AttributeError(
          "Automaton 'state' stream is not finalized until the automaton() "
          'block exits; wrap forward references in lambda: ...'
      )
    raise AttributeError(
        f'Output {name!r} is not finalized until the {ctx.kind}() block exits; '
        'wrap forward references in lambda: ...'
    )

  def __setattr__(self, name: str, value: Any) -> None:
    ctx = self._ctx
    if name.startswith('_') or name in _BLOCK_HANDLE_RESERVED_ATTRS:
      raise AttributeError(
          f'Attribute {name!r} is reserved on {ctx.kind}() handles.'
      )
    if ctx.kind == 'automaton' and name == 'state':
      raise AttributeError(
          "Attribute 'state' is reserved on automaton() handles (read-only "
          'active state stream).'
      )
    if ctx.finalized:
      raise AttributeError(
          f'Cannot assign output {name!r} after {ctx.kind}() block has exited.'
      )
    arm_fn = 'case()' if ctx.kind == 'match' else 'state()'
    if active_block.get() is not ctx:
      raise RuntimeError(
          f'Cannot assign output {name!r} on enclosing {ctx.kind}() handle '
          'from another block.'
      )
    if ctx.active_arm is None:
      if not ctx.arm_records:
        ctx.default_outputs[name] = value
        ctx.default_output_envs[name] = CapturedEnv.capture()
        return
      raise RuntimeError(
          f'Output {name!r} must be assigned inside a {arm_fn} block of '
          f'{ctx.kind}() (or before the first {arm_fn} as a block default).'
      )
    ctx.active_arm.outputs[name] = value
    ctx.active_arm.output_envs[name] = CapturedEnv.capture()

  def _finalized_outputs(self) -> dict[str, Any]:
    ctx = self._ctx
    if not ctx.finalized:
      raise RuntimeError(
          f'{ctx.kind}() handle cannot be returned before its block exits.'
      )
    return ctx.merged_outputs

  def __getitem__(self, name: str) -> Any:
    return self._finalized_outputs()[name]

  def __iter__(self) -> Iterator[str]:
    return iter(self._finalized_outputs())

  def __len__(self) -> int:
    return len(self._finalized_outputs())


def block_active_arm_outputs(handle: BlockHandle) -> Mapping[str, Any] | None:
  """Returns a read-only view of the currently open arm's outputs, or None."""
  arm = handle._ctx.active_arm  # pylint: disable=protected-access
  return None if arm is None else types.MappingProxyType(arm.outputs)


def block_merged_outputs(handle: BlockHandle) -> Mapping[str, Any]:
  """Returns a read-only view of `handle`'s merged outputs without raising."""
  return types.MappingProxyType(handle._ctx.merged_outputs)  # pylint: disable=protected-access


@contextlib.contextmanager
def activate_block_context(ctx: BlockContext) -> Iterator[BlockHandle]:
  """Activates `ctx` on `active_block` and yields its `BlockHandle`."""
  handle = BlockHandle(ctx)
  block_token = active_block.set(ctx)
  try:
    yield handle
  finally:
    active_block.reset(block_token)


def require_open_arm_context(expected_kind: str, caller: str) -> BlockContext:
  """Returns the enclosing BlockContext for case(), default(), or state()."""
  ctx = active_block.get()
  article = 'an' if expected_kind == 'automaton' else 'a'
  if ctx is None or ctx.kind != expected_kind:
    hint = (
        'use state() inside automaton()'
        if expected_kind == 'match'
        else 'use case() or default() inside match()'
    )
    raise RuntimeError(
        f'{caller} can only be used directly inside {article} '
        f'{expected_kind}() block ({hint}).'
    )
  if ctx.active_arm is not None:
    raise RuntimeError(
        f'Nested {caller} requires an inner {expected_kind}() block.'
    )
  return ctx


def validate_discrete_tag(tag: Any, caller: str) -> None:
  """Validates that tag is a discrete, hashable, non-NaN pattern tag."""
  if isinstance(tag, Stream) or is_thunk(tag):
    raise TypeError(
        f'{caller} pattern tag must be a discrete constant value, got {tag!r}.'
    )
  reject_sentinel(tag, label=f'{caller} pattern tag')
  reject_callable(tag, label=f'{caller} pattern tag')
  if is_nan_scalar(tag):
    raise ValueError(
        f'{caller} pattern tag cannot be NaN (never matches via ==).'
    )
  try:
    hash(tag)
  except TypeError as err:
    raise TypeError(f'{caller} pattern tag {tag!r} must be hashable.') from err


def last(
    source: Any,
    init: Any = None,
    n: int = 1,
    *,
    handle: BlockHandle | None = None,
    name: str = 'last',
) -> Stream:
  """Returns a Stream yielding the n-th previous defined value of `source`.

  Args:
    source: Stream or Stage-1 thunk defining the signal fed into `fby`.
    init: Initial value or Stream used on start and block reset.
    n: Positive delay step count (`>= 1`).
    handle: Optional `BlockHandle` of an enclosing `match()` or `automaton()`
      whose clock and reset scope should host the `fby` state. Defaults to the
      innermost active block.
    name: Optional Stage-1 node name.

  Returns:
    Delayed `Stream` carrying the `n`-th previous value of `source`.

  Raises:
    TypeError: If `handle` is not `None` or a `BlockHandle`.
    RuntimeError: If called outside `match()`/`automaton()` or if `handle`
      refers to an already finalized block.
  """
  prepare_iterated_n(n, 'last')
  if handle is not None:
    if not isinstance(handle, BlockHandle):
      raise TypeError(
          'last(handle=...) expects a BlockHandle, got '
          f'{type(handle).__name__}.'
      )
    ctx = handle._ctx  # pylint: disable=protected-access
    if ctx.finalized:
      raise RuntimeError('last(handle=...) target block is already finalized.')
  else:
    ctx = active_block.get()
    if ctx is None:
      raise RuntimeError(
          'last() can only be used inside match() or automaton().'
      )
  last_env = ctx.enclosing_env
  caller_arms = arm_stack.get()
  with last_env.restore():
    mem_stream = fby(init, source, n=n, name=name)
  if caller_arms != last_env.arms and (
      curr_builder := active_builder.get()
  ) is not None:
    curr_builder.scoped_lasts.append((mem_stream, caller_arms))
  return mem_stream


def validate_exhaustiveness(
    arms: Sequence[MatchArm],
    *,
    construct: str,
) -> None:
  """Validates finite Enum/bool domain coverage when no wildcard arm exists."""
  if any(arm.is_wildcard for arm in arms):
    return
  claimed: list[Any] = []
  for arm in arms:
    claimed.extend(arm.values)
  if not claimed:
    return
  domain: Sequence[Any] = ()
  if (
      all(isinstance(t, enum.Enum) for t in claimed)
      and len({type(t) for t in claimed}) == 1
  ):
    domain = list(type(claimed[0]))
  elif all(isinstance(t, bool) or is_numpy_bool(t) for t in claimed):
    domain = (True, False)
  missing = [d for d in domain if not any(matches_tag(d, c) for c in claimed)]
  if missing:
    raise ValueError(
        f'Non-exhaustive {construct}(): missing cases {missing!r}.'
    )


def make_arm_selector(
    arm: MatchArm,
    excluded_for_wildcard: tuple[Any, ...] = (),
) -> WhenSelector:
  """Creates the WhenSelector predicate matching a single arm."""
  raw_tags = excluded_for_wildcard if arm.is_wildcard else arm.values
  return WhenSelector(
      is_boolean=False,
      values=frozenset(tag_key(t) for t in raw_tags),
      negated=arm.is_wildcard,
  )


def bind_thunk_env(
    val: Any,
    env: CapturedEnv,
) -> Thunk:
  """Wraps a Stage-1 thunk so forcing it restores `env` and returns a Stream."""
  return Thunk(lambda: resolve_stream(val), env=env, allow_literal=False)


def merge_arm_outputs(
    selector_stream: Any,
    arms: Sequence[MatchArm],
    arm_values: Sequence[Any],
    name: str,
    arm_scopes: Sequence[ArmScope],
    arm_envs: Sequence[CapturedEnv],
) -> Stream:
  """Merges one output stream per arm back onto the enclosing clock."""
  arm_streams: list[Any] = []
  arm_map: dict[TagKey, int] = {}
  default_idx: int | None = None
  encl_arms = arm_stack.get()
  for idx, (arm, out_val, env) in enumerate(
      zip(arms, arm_values, arm_envs, strict=True)
  ):
    if is_thunk(out_val):
      arm_streams.append(bind_thunk_env(out_val, env))
    else:
      with env.restore():
        arm_streams.append(Stream(out_val))
    if arm.is_wildcard:
      default_idx = idx
    else:
      for tag in arm.values:
        arm_map[tag_key(tag)] = idx
  lookup = MergeSelector(
      is_boolean=False, arms=arm_map, default_index=default_idx
  )
  out_stream = merge(selector_stream, *arm_streams, lookup=lookup, name=name)
  if (curr_builder := active_builder.get()) is not None:
    merge_node = curr_builder.graph.producer(out_stream)
    if merge_node is not None:
      merge_node.merge_arms = tuple(
          encl_arms + (scope,) for scope in arm_scopes
      )
  return out_stream


def _is_mergeable_tree(val: Any) -> bool:
  """Returns True when `val` is a tuple, NamedTuple, or registered PyTree."""
  return isinstance(val, tuple) or get_pytree_node(type(val)) is not None


def _merge_arm_values(
    out_name: str,
    selector_stream: Any,
    arms: Sequence[MatchArm],
    arm_values: Sequence[Any],
    *,
    construct: str,
    arm_scopes: Sequence[ArmScope],
    arm_envs: Sequence[CapturedEnv],
) -> Any:
  """Validates and recursively merges an output attribute across all arms."""
  first = arm_values[0]
  if _is_mergeable_tree(first):
    cls: Any = type(first)
    first_parts = decompose_container(first, include_slice=False)
    assert first_parts is not None
    rebuild, aux, first_children = first_parts
    decomposed = [
        decompose_container(val, include_slice=False)
        if type(val) is cls  # pylint: disable=unidiomatic-typecheck
        else None
        for val in arm_values
    ]
    if any(
        d is None
        or d[0] != rebuild
        or not aux_equal(d[1], aux)
        or len(d[2]) != len(first_children)
        for d in decomposed
    ):
      if is_namedtuple(first):
        kind = 'NamedTuple'
      elif isinstance(first, tuple):
        kind = 'tuple'
      else:
        kind = f'{cls.__name__} PyTree'
      raise ValueError(
          f'All {construct}() arms must assign matching {kind} structures '
          f'to {out_name!r}.'
      )
    suffixes = (
        first._fields  # pylint: disable=protected-access
        if is_namedtuple(first)
        else (str(i) for i in range(len(first_children)))
    )
    merged = tuple(
        _merge_arm_values(
            f'{out_name}_{sfx}',
            selector_stream,
            arms,
            col,
            construct=construct,
            arm_scopes=arm_scopes,
            arm_envs=arm_envs,
        )
        for sfx, col in zip(
            suffixes, zip(*(d[2] for d in decomposed if d is not None))
        )
    )
    return rebuild(aux, merged)
  if any(_is_mergeable_tree(val) for val in arm_values):
    raise ValueError(
        f'Inconsistent {construct}() arms for {out_name!r}: mixing scalar '
        'Stream and structured values.'
    )
  for val in arm_values:
    if isinstance(val, (list, set, frozenset, Mapping)) and (
        contains_stream_or_thunk(val, include_zero_arg_fn=True)
    ):
      raise TypeError(
          f'Unsupported {construct}() output container {type(val).__name__} '
          f'for {out_name!r} containing Stream or thunk leaves; use a tuple '
          'or NamedTuple instead.'
      )
  return merge_arm_outputs(
      selector_stream,
      arms,
      arm_values,
      name=out_name,
      arm_scopes=arm_scopes,
      arm_envs=arm_envs,
  )


def finalize_named_outputs(
    ctx: BlockContext,
    selector_stream: Any,
    arms: Sequence[MatchArm],
) -> None:
  """Validates consistent output names across arms and merges each output."""
  defaults = ctx.default_outputs
  expected_keys = list(defaults.keys())
  expected_set = set(expected_keys)
  for key in ctx.arm_records[0].outputs:
    if key not in expected_set:
      expected_keys.append(key)
      expected_set.add(key)
  for rec in ctx.arm_records[1:]:
    actual_set = set(defaults.keys()) | set(rec.outputs.keys())
    if actual_set != expected_set:
      missing = [key for key in expected_keys if key not in actual_set]
      extra = [key for key in rec.outputs if key not in expected_set]

      def _arm_desc(arm: MatchArm) -> str:
        return (
            'default()'
            if arm.is_wildcard
            else ', '.join(repr(val) for val in arm.values)
        )

      raise ValueError(
          f'Inconsistent {ctx.kind}() outputs across arms: arm '
          f'{_arm_desc(rec.arm)} missing {missing!r}, unexpected {extra!r} '
          f'(expected {expected_keys!r} from arm '
          f'{_arm_desc(ctx.arm_records[0].arm)}).'
      )
  arm_scopes = [rec.arm_scope for rec in ctx.arm_records]
  for out_name in expected_keys:
    arm_vals = [
        rec.outputs[out_name]
        if out_name in rec.outputs
        else defaults[out_name]
        for rec in ctx.arm_records
    ]
    arm_envs = [
        rec.output_envs[out_name]
        if out_name in rec.outputs
        else (rec.arm_env or ctx.default_output_envs[out_name])
        for rec in ctx.arm_records
    ]
    ctx.merged_outputs[out_name] = _merge_arm_values(
        out_name,
        selector_stream,
        arms,
        arm_vals,
        construct=ctx.kind,
        arm_scopes=arm_scopes,
        arm_envs=arm_envs,
    )
  ctx.finalized = True


def _deferred_selector(
    selector: Any, env: CapturedEnv
) -> Callable[[], Stream]:
  """Lazily resolves `selector` once in `env` across all `match` consumers."""
  # Memoizing ensures a raw list selector inside `with reset(r):` emits one
  # resettable `static_stream` node shared by all `case()` guards and `merge`s.
  handle: Stream | None = None

  def get_handle() -> Stream:
    nonlocal handle
    if handle is None:
      with env.restore():
        handle = resolve_stream(selector)
    return handle

  return get_handle


@contextlib.contextmanager
def match(selector: Any) -> Iterator[BlockHandle]:
  """Context manager for plain combinational stream pattern matching."""
  enclosing_env = CapturedEnv.capture()
  ctx = BlockContext(
      kind='match',
      enclosing_env=enclosing_env,
      active_selector=_deferred_selector(selector, enclosing_env),
  )
  with activate_block_context(ctx) as handle:
    yield handle

  if not ctx.arm_records:
    raise ValueError('match() requires at least one case().')
  arms = [rec.arm for rec in ctx.arm_records]
  validate_exhaustiveness(arms, construct='match')
  finalize_named_outputs(ctx, ctx.active_selector, arms)


@contextlib.contextmanager
def case(*tags: Any) -> Iterator[Stream]:
  """Context manager declaring a combinational arm inside `with match(...)`."""
  ctx = require_open_arm_context('match', 'case()')
  if ctx.has_wildcard:
    raise ValueError('Unreachable case() after wildcard arm in match().')

  if not tags:
    arm = MatchArm(values=(), is_wildcard=True)
    excluded = tuple(ctx.claimed_tags)
    unclaimed: list[Any] = []
  else:
    unclaimed = []
    for tag in tags:
      validate_discrete_tag(tag, 'case()')
      if any(matches_tag(tag, c) for c in (*ctx.claimed_tags, *unclaimed)):
        raise ValueError(f'Duplicate case tag {tag!r} in match().')
      unclaimed.append(tag)
    arm = MatchArm(values=tuple(unclaimed), is_wildcard=False)
    excluded = ()

  arm_sel = make_arm_selector(arm, excluded)
  arm_scope = ArmScope(cond=ctx.active_selector, selector=arm_sel)
  sampled = when(
      ctx.active_selector,
      ctx.active_selector,
      selector=arm_sel,
      name='case',
  )
  arm_record = ArmRecord(arm=arm, arm_scope=arm_scope)
  ctx.active_arm = arm_record
  try:
    with push_arm(arm_scope):
      arm_record.arm_env = CapturedEnv.capture()
      yield sampled
  finally:
    ctx.active_arm = None
  if arm.is_wildcard:
    ctx.has_wildcard = True
  else:
    ctx.claimed_tags.extend(unclaimed)
  ctx.arm_records.append(arm_record)


@contextlib.contextmanager
def default() -> Iterator[Stream]:
  """Context manager declaring the trailing wildcard arm of `with match(...)`."""
  require_open_arm_context('match', 'default()')
  with case() as sampled:
    yield sampled
