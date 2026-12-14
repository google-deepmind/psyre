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
"""Common Psyre definitions, decorators, primitives, and scope stacks.

Defines the two independent axes of execution: the timing (`Timing.SYNC`
following Lustre — Halbwachs et al., *Proc. IEEE* 1991 — with `Absent` on
inactive ticks, or `Timing.ASYNC` following Kahn Process Networks — Kahn,
*IFIP* 1974 — without it) and the domain (`Domain.KAHN`, the values of a
stream computed in index order, or `Domain.SCOTT`, each value on its own).
Also defines the two non-value sentinels (`Absent` for synchronous clock
absence and `Bottom` for undefined/uninitialized slots or horizon-truncated
traces), combinational/sequential node wrappers, and shared Stage-1 scope
stacks (`reset`, `prefix`, `match`/`automaton` arms).
"""

from __future__ import annotations

import abc
from collections.abc import (
    AsyncGenerator,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
import contextlib
import contextvars
import dataclasses
import enum
import functools
import inspect
import logging
import operator
import sys
import types
from typing import Any, Protocol

# pylint: disable=g-importing-member,g-multiple-import
from psyre.payload import (
    CALL_PLAN_KWARG,
    PlanNode,
    compile_pytree_spec,
    is_array_object,
    is_callable_target,
    is_int_ge,
    is_lazy_thunk_obj,
    is_numpy_bool,
    is_numpy_bool_array_scalar,
    is_stream_obj,
    is_zero_arg_function,
    normalize_static_argnames,
    normalize_static_argnums,
    partition_comb_args,
    reject_callable,
    safe_scalar_eq,
    validate_positive_int,
)
# Re-exported for internal/downstream modules (`graph`, `match`, `visualize`,
# `static_stream`, `scheduler`, examples).
from psyre.payload import (  # pylint: disable=unused-import
    is_namedtuple,
    validate_non_negative_int,
)

# pylint: enable=g-importing-member,g-multiple-import


class _Sentinel:
  """Singleton sentinel for non-value stream entries (`Absent`, `Bottom`).

  Both sentinels return `False` from `__eq__` (which also leaves them
  unhashable via `__hash__ = None`), forcing callers to use identity checks
  (`x is Absent` / `x is Bottom`) rather than `==` so sentinels can never
  accidentally match arbitrary payload values or act as mapping keys. Note that
  Python's `list.__eq__` compares element identity before calling `__eq__`, so
  `[Absent] == [Absent]` remains `True` in unit-test assertions.
  """

  _psyre_is_sentinel: bool = True
  __slots__ = ('_name',)

  def __init__(self, name: str):
    self._name = name

  def __bool__(self) -> bool:
    return False

  def __eq__(self, _) -> bool:
    # Always False (even for self): enforce `is Absent` / `is Bottom`.
    return False

  def __copy__(self) -> '_Sentinel':
    return self

  def __deepcopy__(self, memo: dict[int, Any]) -> '_Sentinel':
    del memo
    return self

  def __reduce__(self) -> str:
    return self._name

  def __repr__(self) -> str:
    return self._name


Absent = _Sentinel('Absent')  # pylint: disable=invalid-name
Bottom = _Sentinel('Bottom')  # pylint: disable=invalid-name


def reject_sentinel(value: Any, *, label: str = 'Stream value') -> None:
  """Raises TypeError if `value` is the `Absent` or `Bottom` sentinel.

  Psyre stores references to stream values without defensively copying them or
  enforcing runtime immutability; the behavior of mutating values carried on
  streams in place is unspecified.

  Args:
    value: Candidate payload value to check.
    label: Subject label prefix used in `TypeError` messages.

  Raises:
    TypeError: If `value` is `Absent` or `Bottom`.
  """
  if value is Absent:
    raise TypeError(f'{label} cannot contain Absent.')
  if value is Bottom:
    raise TypeError(f'{label} cannot contain Bottom.')


def _reject_step_sentinel(
    value: Any, kind: str, inst_func: Callable[..., Any]
) -> None:
  label = f'{kind} {callable_name(inst_func, "<callable>")}'
  if value is Bottom:
    raise TypeError(f'{label}: Bottom cannot be pushed onto a Stream.')
  reject_sentinel(value, label=label)


logger = logging.getLogger('psyre')
logger.setLevel(logging.WARNING)
logger.propagate = False

# Clear existing handlers to prevent duplicate or conflicting logs
for _handler in logger.handlers[:]:
  logger.removeHandler(_handler)

# Configure a logging StreamHandler directed explicitly to standard output
_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.setFormatter(
    logging.Formatter('%(levelname)s:%(name)s:%(message)s')
)
logger.addHandler(_stdout_handler)

UNSET = object()
UNREADY = object()
_DEBUG = logging.DEBUG


class Timing(enum.Enum):
  """Whether streams carry `Absent` (selects the node primitives).

  * `SYNC`: synchronous (Lustre-style) streams; slot k is tick k on every
    stream, and holds `Absent` where the stream's clock is inactive.
  * `ASYNC`: asynchronous (Kahn Process Network-style) streams without
    `Absent`; a stream holds its present values only.
  """

  SYNC = enum.auto()
  ASYNC = enum.auto()


class Domain(enum.Enum):
  """In which order the values of a stream are computed.

  * `KAHN`: in index order (Kahn, *IFIP* 1974): value k+1 of a stream is
    computed after value k.
  * `SCOTT`: slot by slot, in any order: value k may wait for value k+1.
    Implemented under `Timing.SYNC` only (`psyre.scott`).
  """

  KAHN = enum.auto()
  SCOTT = enum.auto()


def require_implemented_domain(timing: Timing | None, domain: Domain) -> None:
  """Raises NotImplementedError unless `domain` can run under `timing`.

  Called when a `GraphBuilder` or a `Scheduler` is created. `Domain.KAHN` is
  implemented under either timing, `Domain.SCOTT` under `Timing.SYNC` only.

  Args:
    timing: Timing of the graph (`None` stands for the default `Timing.SYNC`).
    domain: Domain of the graph.

  Raises:
    NotImplementedError: If `domain` is `Domain.SCOTT` and `timing` is
      `Timing.ASYNC`.
  """
  if domain is Domain.SCOTT and timing is Timing.ASYNC:
    raise NotImplementedError(
        'Domain.SCOTT is not implemented under Timing.ASYNC.'
    )


def require_timing_and_domain(
    caller: str,
    timing: Any,
    domain: Any,
    *,
    timing_may_be_none: bool = False,
    forwards_kwargs: bool = False,
) -> None:
  """Raises TypeError unless `timing` is a `Timing` and `domain` a `Domain`.

  Called on entry by `Graph`, `GraphBuilder`, `build_graph`, `Scheduler` and
  `Scheduler.run`.

  Args:
    caller: Name of the entry point, for the message.
    timing: The `timing` argument.
    domain: The `domain` argument.
    timing_may_be_none: Whether `None` (an unspecified timing) is accepted.
    forwards_kwargs: Whether `caller` passes its other keyword arguments on to
      the program; the message then says that `timing=` and `domain=` are not
      passed on.

  Raises:
    TypeError: If `timing` or `domain` is not a member of its enum.
  """
  if not isinstance(timing, Timing) and not (
      timing_may_be_none and timing is None
  ):
    arg, value, enum_cls = 'timing', timing, Timing
  elif not isinstance(domain, Domain):
    arg, value, enum_cls = 'domain', domain, Domain
  else:
    return
  members = ' or '.join(str(member) for member in enum_cls)
  or_none = ' or None' if enum_cls is Timing and timing_may_be_none else ''
  note = (
      f' timing= and domain= are arguments of {caller}() itself: they are '
      'not passed on to the program.'
      if forwards_kwargs
      else ''
  )
  raise TypeError(
      f'{caller}({arg}=...) must be a {enum_cls.__name__} value ({members})'
      f'{or_none}, got {type(value).__name__}.{note}'
  )


BOOL_PRODUCER_OPS = frozenset({
    '__eq__',
    '__ne__',
    '__lt__',
    '__le__',
    '__gt__',
    '__ge__',
})

BOOL_BINARY_OPS = frozenset({
    '__and__',
    '__rand__',
    '__or__',
    '__ror__',
    '__xor__',
    '__rxor__',
})

TagKey = tuple[bool, Any]
BOOL_DOMAIN: frozenset[TagKey] = frozenset({(True, True), (True, False)})


def _normalize_bool_tag(value: Any) -> Any:
  """Unwraps NumPy `bool_` scalars and 0-D bool `np.ndarray`s to `bool`."""
  if is_numpy_bool(value):
    return bool(value)
  if is_numpy_bool_array_scalar(value):
    return bool(value.item())
  return value


def tag_key(tag: Any) -> TagKey:
  """Returns a type-disambiguated key separating bools from ints."""
  norm = _normalize_bool_tag(tag)
  return (isinstance(norm, bool), norm)


def matches_tag(selector_value: Any, target_tag: Any) -> bool:
  """Checks whether selector_value matches target_tag without bool/int mixup."""
  target_tag = _normalize_bool_tag(target_tag)
  selector_value = _normalize_bool_tag(selector_value)
  if isinstance(target_tag, bool) or target_tag is None:
    return selector_value is target_tag
  if isinstance(selector_value, bool) or selector_value is None:
    return False
  return safe_scalar_eq(selector_value, target_tag)


_CLOSE_FOR: Mapping[str, str] = {'(': ')', '[': ']', '{': '}'}


def _unclosed_delimiters(text: str) -> str:
  """Returns matching closers for unclosed `()`, `[]`, `{}` or quotes."""
  stack: list[str] = []
  quote = ''
  escaped = False
  for ch in text:
    if quote:
      if escaped:
        escaped = False
      elif ch == '\\':
        escaped = True
      elif ch == quote:
        quote = ''
    elif ch in ("'", '"'):
      quote = ch
    elif (closer := _CLOSE_FOR.get(ch)) is not None:
      stack.append(closer)
    elif stack and ch == stack[-1]:
      stack.pop()
  if quote:
    stack.append(quote)
  return ''.join(reversed(stack))


def format_tag(value: Any, max_len: int | None = None) -> str:
  """Formats a scalar, Enum, or array descriptor concisely for diagnostics."""
  if isinstance(value, enum.Enum):
    text = f'{type(value).__name__}.{value.name}'
  elif is_array_object(value):
    shape = getattr(value, 'shape', None)
    dtype = getattr(value, 'dtype', None)
    if isinstance(shape, tuple) and dtype is not None:
      dims = ','.join(str(d) for d in shape)
      text = f'{dtype}[{dims}]'
    elif isinstance(shape, tuple):
      dims = ','.join(str(d) for d in shape)
      text = f'{type(value).__name__}[{dims}]'
    else:
      text = type(value).__name__
  else:
    text = repr(value)
  if max_len is not None and len(text) > max_len:
    prefix = text[: max_len - 1]
    return f'{prefix}…{_unclosed_delimiters(prefix)}'
  return text


def tag_sort_key(item: TagKey) -> tuple[str, str]:
  """Provides a deterministic sort key across heterogeneous discrete tags."""
  is_bool, val = item
  return ('0' if is_bool else '1', format_tag(val))


class _StreamPort(Protocol):
  """Structural protocol for Stage-2 `StreamPort` cursors used by primitives."""

  def try_pull_ready(self) -> Any:
    ...

  def push(self, value: Any) -> None:
    ...

  def skip_absent(self) -> None:
    ...


class LazyThunk(abc.ABC):
  """Abstract base class for non-lambda deferred Stage-1 expression proxies."""

  _psyre_is_lazy_thunk: bool = True
  __slots__ = ()

  @abc.abstractmethod
  def __psyre_force__(self) -> Any:
    """Evaluates and returns the concrete Stage-1 value of this thunk."""


def is_thunk(val: Any) -> bool:
  """Returns True when val is a zero-argument Python function or LazyThunk."""
  return isinstance(val, LazyThunk) or is_zero_arg_function(val)


def force_thunk(val: Any) -> Any:
  """Forces a zero-arg function thunk or LazyThunk to a non-callable value.

  Args:
    val: Deferred `LazyThunk` proxy or zero-argument Python function.

  Returns:
    The non-callable, non-`LazyThunk` value produced by forcing `val`.

  Raises:
    TypeError: If `val` is not a thunk, or if forcing it yields a callable or
      another `LazyThunk`.
  """
  if isinstance(val, LazyThunk):
    result = val.__psyre_force__()
  elif is_zero_arg_function(val):
    result = val()
  else:
    raise TypeError(
        'Expected a LazyThunk or zero-argument function, got '
        f'{type(val).__name__}.'
    )
  if is_thunk(result):
    raise TypeError(
        'Nested Stage-1 thunks are not allowed; thunk must evaluate to a '
        f'non-callable value, got {type(result).__name__}.'
    )
  if callable(result):
    raise TypeError(
        'Thunk must evaluate to a non-callable value, got '
        f'{type(result).__name__}.'
    )
  return result


def callable_name(fn: Callable[..., Any], default: str = '') -> str:
  """Returns fn.__name__ when available, or default otherwise."""
  return getattr(fn, '__name__', default)


def prepare_iterated_n(n: int, op_name: str = 'iterated op') -> int:
  """Validates that iteration count `n` is an integer >= 1."""
  return validate_positive_int(n, f'{op_name} n')


@dataclasses.dataclass(frozen=True)
class WhenSelector:
  """Callable tag predicate with inspectable match tags for `when`."""

  is_boolean: bool = True
  values: frozenset[TagKey] = frozenset()
  negated: bool = False

  def __call__(self, tag: Any) -> bool:
    """Returns True when tag passes this when filter."""
    if self.is_boolean:
      return (not bool(tag)) if self.negated else bool(tag)
    matched = tag_key(tag) in self.values
    return (not matched) if self.negated else matched


def normalize_when_selector(
    selector: WhenSelector | None,
    *,
    is_bool: bool,
    op: str = 'when',
) -> tuple[bool, frozenset[TagKey], bool]:
  """Returns canonical (is_boolean, values, negated) for a when/whennot."""
  if op == 'whennot':
    return (True, frozenset({(True, False)}), False)
  if selector is None:
    return (True, frozenset({(True, True)}), False)
  if selector.is_boolean:
    return (True, frozenset({(True, not selector.negated)}), False)
  if is_bool:
    relevant = selector.values & BOOL_DOMAIN
    effective = (BOOL_DOMAIN - relevant) if selector.negated else relevant
    if effective:
      return (True, effective, False)
    return (False, frozenset(), False)
  return (False, selector.values, selector.negated)


def selector_from_norm(
    norm_sel: tuple[bool, frozenset[TagKey], bool],
    fallback: WhenSelector | None = None,
) -> WhenSelector | None:
  """Converts a normalized `when` selector tuple into a canonical `WhenSelector`."""
  is_bool, vals, neg = norm_sel
  if is_bool and not neg:
    if vals == frozenset({(True, True)}):
      return None
    if vals == frozenset({(True, False)}):
      return WhenSelector(is_boolean=True, negated=True)
  if fallback is not None:
    return fallback
  return WhenSelector(is_boolean=False, values=vals, negated=neg)


def is_tautological_selector(
    norm_sel: tuple[bool, frozenset[TagKey], bool],
) -> bool:
  """Returns True when a canonicalized selector matches every possible tag."""
  is_bool, vals, neg = norm_sel
  return (vals == BOOL_DOMAIN and not neg) if is_bool else (not vals and neg)


def when_selector_matches_const(
    selector: WhenSelector | None,
    value: Any,
    *,
    op: str = 'when',
) -> bool | None:
  """Returns whether `when`/`whennot` selects constant `value`, or `None`.

  Returns `None` if `value` cannot safely be evaluated for truthiness or
  hashed for tag lookup (e.g. ambiguous array `__bool__` or unhashable payload).

  Args:
    selector: Optional `WhenSelector` predicate (`None` for plain boolean).
    value: Constant scalar/tag value from a 1-periodic static `Stream`.
    op: Operator name (`'when'` or `'whennot'`).

  Returns:
    `True` or `False` if statically decidable, otherwise `None`.
  """
  if is_array_object(value):
    return None
  try:
    if op == 'whennot':
      return not bool(value)
    if selector is None:
      return bool(value)
    return bool(selector(value))
  except (TypeError, ValueError):
    return None


def prepare_when(
    c: Any,
    i: Any,
    *,
    values: Any = UNSET,
    negated: bool = False,
    selector: WhenSelector | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates when arguments and returns ((c, i), kwargs)."""
  if selector is not None:
    if values is not UNSET or negated:
      raise ValueError(
          'when accepts either selector or values/negated, not both.'
      )
    if not isinstance(selector, WhenSelector):
      raise TypeError(
          'when selector must be a WhenSelector, got '
          f'{type(selector).__name__}.'
      )
    if selector.is_boolean and not selector.negated:
      return (c, i), {}
    return (c, i), {'selector': selector}
  if values is UNSET:
    if negated:
      return (c, i), {
          'selector': WhenSelector(is_boolean=True, negated=True)
      }
    return (c, i), {}
  if isinstance(values, (str, bytes, bytearray)) or not isinstance(
      values, Iterable
  ):
    raw_tags = (values,)
  else:
    raw_tags = tuple(values)
  for tag in raw_tags:
    reject_sentinel(tag, label='when selector value')
    reject_callable(tag, label='when selector value')
  tag_keys = frozenset(tag_key(v) for v in raw_tags)
  return (c, i), {
      'selector': WhenSelector(
          is_boolean=False, values=tag_keys, negated=bool(negated)
      )
  }


_EMPTY_TAG_MAP: Mapping[TagKey, int] = types.MappingProxyType({})


@dataclasses.dataclass(frozen=True)
class MergeSelector:
  """Callable branch-index selector with inspectable arm tags."""

  is_boolean: bool
  arms: Mapping[TagKey, int] = _EMPTY_TAG_MAP
  default_index: int | None = None
  op_name: str = dataclasses.field(default='merge', compare=False)

  def __post_init__(self) -> None:
    if not isinstance(self.arms, types.MappingProxyType):
      frozen = types.MappingProxyType(dict(self.arms))
      object.__setattr__(self, 'arms', frozen)

  def __hash__(self) -> int:
    return hash(
        (self.is_boolean, frozenset(self.arms.items()), self.default_index)
    )

  def __call__(self, tag: Any) -> int:
    """Returns the zero-based arm stream index selected by tag."""
    if self.is_boolean:
      return 0 if tag else 1
    idx = self.arms.get(tag_key(tag), self.default_index)
    if idx is None:
      raise KeyError(
          f'Unhandled {self.op_name} selector value: {format_tag(tag)}'
      )
    return idx

  def arm_selector(self, arm_index: int) -> WhenSelector:
    """Returns the WhenSelector matching tags routed to `arm_index`."""
    if self.is_boolean:
      return WhenSelector(is_boolean=True, negated=(arm_index != 0))
    is_default = arm_index == self.default_index
    tags = frozenset(
        k
        for k, idx in self.arms.items()
        if (idx != arm_index if is_default else idx == arm_index)
    )
    return WhenSelector(is_boolean=False, values=tags, negated=is_default)


def _prepare_mux(
    op_name: str,
    selector: Any,
    *branches: Any,
    default: Any = UNSET,
    lookup: MergeSelector | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates merge/switch args and returns ((selector, *arms), kwargs)."""
  if lookup is not None:
    if default is not UNSET:
      raise ValueError(
          f'{op_name} accepts either lookup or default, not both.'
      )
    if not isinstance(lookup, MergeSelector):
      raise TypeError(
          f'{op_name} lookup must be a MergeSelector, got '
          f'{type(lookup).__name__}.'
      )
    if not branches:
      raise ValueError(
          f'{op_name} with lookup requires at least one branch stream.'
      )
    if lookup.is_boolean:
      if len(branches) != 2:
        raise ValueError(
            f'Boolean {op_name} lookup expects 2 branch streams, got '
            f'{len(branches)}.'
        )
    else:
      n_branches = len(branches)
      indices = list(lookup.arms.values())
      if lookup.default_index is not None:
        indices.append(lookup.default_index)
      if any(idx < 0 or idx >= n_branches for idx in indices):
        raise ValueError(
            f'{op_name} lookup arm index out of range for {n_branches} '
            'branch streams.'
        )
    return (selector, *branches), {'lookup': lookup}
  if len(branches) == 2:
    if default is not UNSET:
      raise ValueError(
          f'Boolean {op_name}(c_stream, t_stream, f_stream) does not accept '
          'default=.'
      )
    return (selector, *branches), {
        'lookup': MergeSelector(is_boolean=True, op_name=op_name)
    }
  if len(branches) != 1 or not isinstance(branches[0], Mapping):
    raise TypeError(
        f'{op_name} expects either (c_stream, t_stream, f_stream) or '
        '(s_stream, branches_mapping, *, default=...)'
    )
  unique: dict[int, tuple[int, Any]] = {}

  def add_arm(arm: Any) -> int:
    return unique.setdefault(id(arm), (len(unique), arm))[0]

  arms: dict[TagKey, int] = {}
  for key, arm in branches[0].items():
    reject_sentinel(key, label=f'{op_name} branch tag')
    reject_callable(key, label=f'{op_name} branch tag')
    arms[tag_key(key)] = add_arm(arm)
  default_idx = None if default is UNSET else add_arm(default)
  arm_streams = tuple(arm for _, arm in unique.values())
  if not arm_streams:
    raise ValueError(f'{op_name} requires at least one branch stream.')
  resolved_lookup = MergeSelector(
      is_boolean=False, arms=arms, default_index=default_idx, op_name=op_name
  )
  return (selector, *arm_streams), {'lookup': resolved_lookup}


prepare_merge = functools.partial(_prepare_mux, 'merge')
prepare_switch = functools.partial(_prepare_mux, 'switch')


def prepare_fby(
    init: Any, x: Any, n: int = 1
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates `fby` arguments and returns positional stream ports."""
  return (init, x), {'n': prepare_iterated_n(n, 'fby')}


def prepare_pre(
    x: Any, n: int = 1
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates `pre` arguments and returns positional stream ports."""
  return (x,), {'n': prepare_iterated_n(n, 'pre')}


def prepare_morph(
    i: Any, j: Any, n: int = 1
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates `morph` arguments and returns positional stream ports."""
  return (i, j), {'n': prepare_iterated_n(n, 'morph')}


def prepare_post(
    i: Any, n: int = 1
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates `post` arguments and returns positional stream ports."""
  return (i,), {'n': prepare_iterated_n(n, 'post')}


_VALID_BUFFER_ORDERINGS = frozenset({'auto', 'legacy', 'moore', 'mealy'})


def prepare_buffer(
    i_stream: Any,
    i_p_stream: Any = UNSET,
    o_p_stream: Any = UNSET,
    size: Any = UNSET,
    *,
    to: Any = UNSET,
    delay: Any = UNSET,
    max_size: int | None = None,
    ordering: str = 'auto',
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates concrete 3-arg or explicit clock-adapting `buffer` arguments.

  Supports two modes:
    * Concrete 3-arg: `buffer(i_stream, i_p_stream, o_p_stream, size=1, *,
      ordering='auto')` (with `'auto'` normalizing to `'legacy'`).
    * Explicit clock-adapting: `buffer(i_stream, *, to=..., delay=...,
      max_size=None, ordering='auto')` emitting an abstract `buffer` node whose
      exact capacity and Moore/Mealy mode are inferred by `check_clocks`.

  Args:
    i_stream: Input data stream.
    i_p_stream: Optional concrete write/enqueue predicate stream.
    o_p_stream: Optional concrete read/dequeue predicate stream.
    size: Fixed ring-buffer capacity for concrete 3-arg buffers (`>= 1`).
    to: Target `ClockExpr`, `PeriodicWord`, or Stage-1 thunk for abstract
      clock-adapting buffers.
    delay: Non-negative base-cycle shift (`delay(d) >> clk(i_stream)`) for
      abstract clock-adapting buffers.
    max_size: Optional upper bound (`>= 0`) on inferred abstract buffer size.
    ordering: `'auto'`, `'legacy'`, `'moore'`, or `'mealy'`.

  Returns:
    `(input_streams, kwargs)` for `GraphBuilder.add_loop_node`.
  """
  if not isinstance(ordering, str) or ordering not in _VALID_BUFFER_ORDERINGS:
    raise ValueError(
        'buffer ordering must be one of "auto", "legacy", "moore", or '
        f'"mealy", got {ordering!r}.'
    )
  has_ip = i_p_stream is not UNSET
  has_op = o_p_stream is not UNSET
  if has_ip or has_op:
    if not (has_ip and has_op):
      raise TypeError(
          'Concrete buffer() requires both i_p_stream and o_p_stream.'
      )
    if to is not UNSET or delay is not UNSET or max_size is not None:
      raise ValueError(
          'Concrete 3-arg buffer() cannot specify to=, delay=, or max_size=.'
      )
    resolved_size = 1 if size is UNSET else size
    if not is_int_ge(resolved_size, 1):
      raise ValueError(f'buffer size must be >= 1, got {resolved_size!r}.')
    eff_ordering = 'legacy' if ordering == 'auto' else ordering
    kwargs: dict[str, Any] = {'size': resolved_size}
    if eff_ordering != 'legacy':
      kwargs['ordering'] = eff_ordering
    return (i_stream, i_p_stream, o_p_stream), kwargs

  if size is not UNSET:
    raise ValueError(
        'Abstract clock-adapting buffer() does not accept size=; use '
        'max_size= to bound the inferred capacity.'
    )
  if ordering == 'legacy':
    raise ValueError(
        'Abstract clock-adapting buffer() does not accept ordering="legacy"; '
        'use "auto", "moore", or "mealy".'
    )
  if to is not UNSET and delay is not UNSET:
    raise ValueError(
        'Abstract clock-adapting buffer() accepts either to= or delay=, not '
        'both.'
    )
  if delay is not UNSET:
    validate_non_negative_int(delay, 'buffer delay')
  if max_size is not None:
    validate_non_negative_int(max_size, 'buffer max_size')
  if to is not UNSET and not (
      is_thunk(to)
      or (
          not isinstance(to, type)
          and (
              getattr(to, '_psyre_is_clock_expr', False)
              or hasattr(to, 'to_static_sequence')
              or hasattr(to, '_to_clock_expr')
          )
      )
  ):
    raise TypeError(
        'buffer to= must be a ClockExpr, PeriodicWord, Clock, or Stage-1 '
        f'thunk, got {type(to).__name__}.'
    )
  kwargs = {'abstract': True}
  if to is not UNSET:
    kwargs['to'] = to
  if delay is not UNSET:
    kwargs['delay'] = delay
  if max_size is not None:
    kwargs['max_size'] = max_size
  if ordering != 'auto':
    kwargs['ordering'] = ordering
  return (i_stream,), kwargs


def prepare_shift_reg(
    i_stream: Any, stages: int = 1
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates `shift_reg(i_stream, stages=1)` arguments."""
  validate_non_negative_int(stages, 'shift_reg stages')
  return (i_stream,), {'stages': stages}


def prepare_whennot(
    c: Any, i: Any
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Validates `whennot` arguments and returns positional stream ports."""
  return (c, i), {}


def prepare_current(
    b: Any, i: Any, default: Any = None
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Normalizes current arguments into ((b, i, default), {})."""
  return (b, i, default), {}


def prepare_counter(
    start: Any = 0,
    max_val: Any = None,
    tick: Any = True,
    mod_val: Any = UNSET,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Normalizes counter arguments, omitting unset/None bounds."""
  has_max = max_val is not None and max_val is not UNSET
  has_mod = mod_val is not UNSET and mod_val is not None
  if has_mod and has_max:
    raise ValueError('counter cannot specify both max_val and mod_val.')
  if has_mod:
    if isinstance(mod_val, bool):
      raise ValueError(f'counter mod_val must be positive, got {mod_val!r}.')
    if (
        isinstance(start, (int, float))
        and not isinstance(start, bool)
        and start < 0
    ):
      raise ValueError(
          f'counter start must be non-negative when mod_val is set, '
          f'got {start!r}.'
      )
    if (
        isinstance(mod_val, (int, float))
        and not isinstance(mod_val, bool)
        and mod_val <= 0
    ):
      raise ValueError(f'counter mod_val must be positive, got {mod_val!r}.')
    return (start, tick, None, mod_val), {}
  if has_max:
    return (start, tick, max_val), {}
  return (start, tick), {}


def prepare_prefix_sum(
    data: Any, start: Any = UNSET
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Normalizes prefix_sum arguments, omitting `start` when unset."""
  if start is UNSET:
    return (data,), {}
  return (data, start), {}


def unwrap_inst_func(fn: Callable[..., Any]) -> Callable[..., Any]:
  """Returns the underlying Python function for a `@psyre_comb` wrapper."""
  if is_lazy_thunk_obj(fn):
    return fn
  prim_name = getattr(fn, '_psyre_primitive_name', None)
  if prim_name is not None:
    builder = active_builder.get()
    timing = (
        builder.timing
        if builder is not None and builder.timing is not None
        else Timing.SYNC
    )
    domain = Domain.KAHN if builder is None else builder.domain
    prim = _registered_primitive(timing, domain, prim_name)
    if prim is not None:
      inst = getattr(prim, '_psyre_inst_func', None)
      if inst is not None:
        return inst
  return getattr(fn, '_psyre_inst_func', fn)


def prepare_scan(
    data: Any, op: Callable[..., Any] = operator.add
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Normalizes scan arguments into ((data,), {'bin_op': raw_op})."""
  raw_op = unwrap_inst_func(op)
  if isinstance(raw_op, LazyThunk) or not callable(raw_op):
    raise TypeError(
        f'scan op must be callable, got {type(op).__name__}.'
    )
  return (data,), {'bin_op': raw_op}


class RingBuffer:
  """Strict fixed-capacity ring buffer for the `buffer` primitive.

  Circular-slice invariant: live buffered items (`slot is not Bottom`) always
  occupy the contiguous modular range `[push_idx, pull_idx) mod size`, where
  `pull_idx` is the write (enqueue) cursor and `push_idx` is the read (dequeue)
  cursor. Storing `Bottom` in empty/drained slots separates an empty slot from a
  valid buffered `None` payload *and* distinguishes empty
  (`slots[push_idx] is Bottom`) from full (`slots[pull_idx] is not Bottom`) when
  `pull_idx == push_idx` without a separate occupancy counter.

  Under `ordering='legacy'` (the default for concrete 3-arg `buffer`), both
  `sync_primitives.buffer` and `async_primitives.buffer` write (`enqueue`) from
  `i_stream` *before* reading (`dequeue`) to `o_stream` on each active tick, so
  simultaneous write and read passes through on a non-full buffer and raises
  `BufferError` on a full buffer. Under `ordering='moore'`, `dequeue` precedes
  `enqueue` (strictly delayed; simultaneous read/write on a full buffer
  succeeds, while simultaneous read/write on an empty buffer underflows). Under
  `ordering='mealy'`, simultaneous read/write bypasses directly when empty and
  otherwise dequeues before enqueuing (full-buffer simultaneous read/write
  succeeds). `enqueue()` rejects `Absent`/`Bottom` and raises `BufferError` on
  overflow; `dequeue()` resets the popped slot to `Bottom` and raises
  `BufferError` on underflow so `Bottom` never escapes the buffer.
  `pull`/`push` are compatibility aliases matching the stream-port perspective
  (pull from `i_stream` into the buffer; push from the buffer to `o_stream`).
  """

  def __init__(self, size: int = 1):
    if not is_int_ge(size, 1):
      raise ValueError(f'RingBuffer size must be >= 1, got {size!r}.')
    self.size: int = size
    self.slots: list[Any] = [Bottom] * size
    self.pull_idx: int = 0
    self.push_idx: int = 0

  @property
  def is_empty(self) -> bool:
    """Returns True when the ring buffer holds zero elements."""
    return self.slots[self.push_idx] is Bottom

  def enqueue(self, val: Any) -> None:
    """Writes `val` at `pull_idx` and advances `pull_idx`."""
    reject_sentinel(val, label='RingBuffer value')
    if self.slots[self.pull_idx] is not Bottom:
      raise BufferError(
          f'RingBuffer overflow: enqueue into occupied slot {self.pull_idx} '
          f'(size={self.size}).'
      )
    self.slots[self.pull_idx] = val
    self.pull_idx = (self.pull_idx + 1) % self.size

  def dequeue(self) -> Any:
    """Reads `push_idx`, resets it to `Bottom`, and advances `push_idx`."""
    val = self.slots[self.push_idx]
    if val is Bottom:
      raise BufferError(
          f'RingBuffer underflow: dequeue from empty slot {self.push_idx} '
          'before matching enqueue.'
      )
    self.slots[self.push_idx] = Bottom
    self.push_idx = (self.push_idx + 1) % self.size
    return val

  pull = enqueue
  push = dequeue


active_builder: contextvars.ContextVar[Any] = contextvars.ContextVar(
    'psyre_active_builder', default=None
)
active_scheduler: contextvars.ContextVar[Any] = contextvars.ContextVar(
    'psyre_active_scheduler', default=None
)


def _require_scheduler(caller: str = 'pull()') -> Any:
  """Returns the active Stage-2 Scheduler or raises RuntimeError."""
  sched = active_scheduler.get()
  if sched is None:
    raise RuntimeError(f'{caller} requires an active Scheduler run.')
  return sched


async def pull(stream: _StreamPort) -> Any:
  """Pulls the next value from a stream via the active Scheduler."""
  val = stream.try_pull_ready()
  if val is not UNREADY:
    return val
  return await _require_scheduler('pull()').pull(stream)


async def pull_all(*args: _StreamPort) -> tuple[Any, ...]:
  """Pulls one value from each input stream via the active Scheduler."""
  if not args:
    return ()
  sched = None
  out: list[Any] = []
  for port in args:
    val = port.try_pull_ready()
    if val is UNREADY:
      if sched is None:
        sched = _require_scheduler('pull_all()')
      val = await sched.pull(port)
    out.append(val)
  return tuple(out)


async def nth_active_tick(port: _StreamPort, n: int) -> int:
  """Returns the `n`-th tick after `port`'s cursor at which its node is active.

  For the step function of a node with memory run per tick under
  `Domain.SCOTT`: an async generator marked `@psyre_loop(any_order=True)`.
  `port` is its output port. The answer comes from the node's clock: on the base
  clock it is the cursor plus `n`; on a subclock it is read from the conditions
  of the steps of the clock. A tick at or past the horizon is never known, on
  the base clock too, so the call then waits until the run ends.

  Args:
    port: Output port of the calling step function.
    n: Number of active ticks to count after the cursor.

  Returns:
    The `n`-th tick after the cursor of `port` at which the node is active.

  Raises:
    RuntimeError: Outside a Scheduler run, in a run that is not under
      `Domain.SCOTT`, or if `port` is not the output port of such a step
      function.
    ValueError: In a `Domain.SCOTT` run, if `n` is not an integer >= 1.
  """
  return await _require_scheduler('nth_active_tick()').nth_active_tick(
      port, n
  )


def next_start_flag(
    pending: bool, reset_values: Iterable[Any]
) -> tuple[bool | object, bool]:
  """Derives the `start` flag of one tick of a stateful operator.

  Shared by both execution engines, which read the reset values of the tick
  themselves. All non-1-periodic resets are already lowered onto the node's
  clock by `lower_resets()`, so a reset is `Absent` exactly on the node's
  inactive ticks. On such a tick the flag is `Absent` and any pending start is
  kept (preserving the tick-0 start, or an unlowered constant `True` sibling
  reset) until the next active tick.

  Args:
    pending: True when a start is pending: before the first active tick, and
      after a true reset seen on an inactive tick.
    reset_values: Values of the operator's reset ports at this tick.

  Returns:
    `(flag, pending)`: the flag handed to the operator (`True` to restart,
    `False` to continue, `Absent` when inactive) and the pending start for the
    next tick.
  """
  has_absent = False
  for r in reset_values:
    if r is Absent:
      has_absent = True
    elif r:
      pending = True
  if has_absent:
    return Absent, pending
  return pending, False


reset_stack: contextvars.ContextVar[tuple[Any, ...]] = contextvars.ContextVar(
    'psyre_reset_stack', default=()
)
prefix_stack: contextvars.ContextVar[tuple[tuple[str, int], ...]] = (
    contextvars.ContextVar('psyre_prefix_stack', default=())
)
node_scope_stack: contextvars.ContextVar[tuple[tuple[int, int], ...]] = (
    contextvars.ContextVar('psyre_node_scope_stack', default=())
)


@dataclasses.dataclass(eq=False)
class ArmScope:
  """Stage-1 arm condition, tag selector, and reset/prefix/scope stacks."""

  cond: Any = None
  selector: WhenSelector | None = None
  reset_depth: int = dataclasses.field(
      default_factory=lambda: len(reset_stack.get())
  )
  prefixes: tuple[tuple[str, int], ...] = dataclasses.field(
      default_factory=prefix_stack.get
  )
  node_scopes: tuple[tuple[int, int], ...] = dataclasses.field(
      default_factory=node_scope_stack.get
  )


arm_stack: contextvars.ContextVar[tuple[ArmScope, ...]] = (
    contextvars.ContextVar('psyre_arm_stack', default=())
)


def remap_arm_scopes(
    scopes: tuple[ArmScope, ...],
    resolve_cond: Callable[[Any], Any],
    cache: dict[int, ArmScope],
    *,
    reset_depth_offset: int = 0,
) -> tuple[ArmScope, ...]:
  """Remaps `ArmScope` tokens while preserving per-scope object identity."""
  if not scopes:
    return ()
  out: list[ArmScope] = []
  for sc in scopes:
    mapped = cache.get(id(sc))
    if mapped is None:
      mapped = dataclasses.replace(
          sc,
          cond=resolve_cond(sc.cond),
          reset_depth=sc.reset_depth + reset_depth_offset,
      )
      cache[id(sc)] = mapped
    out.append(mapped)
  return tuple(out)


@dataclasses.dataclass(frozen=True)
class CapturedEnv:
  """Captured Stage-1 arm, prefix, reset, and `@psyre_node` scope stacks."""

  arms: tuple[ArmScope, ...] = ()
  prefixes: tuple[tuple[str, int], ...] = ()
  resets: tuple[Any, ...] = ()
  node_scopes: tuple[tuple[int, int], ...] = ()

  @classmethod
  def capture(cls) -> 'CapturedEnv':
    """Captures the active Stage-1 arm, prefix, reset, and scope stacks."""
    return cls(
        arms=arm_stack.get(),
        prefixes=prefix_stack.get(),
        resets=reset_stack.get(),
        node_scopes=node_scope_stack.get(),
    )

  @contextlib.contextmanager
  def restore(self) -> Generator[None, None, None]:
    """Temporarily restores the captured Stage-1 context stacks."""
    arm_token = arm_stack.set(self.arms)
    pfx_token = prefix_stack.set(self.prefixes)
    rst_token = reset_stack.set(self.resets)
    scp_token = node_scope_stack.set(self.node_scopes)
    try:
      yield
    finally:
      node_scope_stack.reset(scp_token)
      reset_stack.reset(rst_token)
      prefix_stack.reset(pfx_token)
      arm_stack.reset(arm_token)


@contextlib.contextmanager
def _push_stack(
    var: contextvars.ContextVar[tuple[Any, ...]], item: Any
) -> Generator[None, None, None]:
  """Temporarily pushes `item` onto a tuple-valued `ContextVar` stack."""
  token = var.set(var.get() + (item,))
  try:
    yield
  finally:
    var.reset(token)


def push_reset(r_stream: Any) -> contextlib.AbstractContextManager[None]:
  """Context manager resetting enclosed stateful nodes on `r_stream`."""
  return _push_stack(reset_stack, r_stream)


def push_prefix(prefix: str) -> contextlib.AbstractContextManager[None]:
  """Pushes a hierarchical node name prefix segment onto the active stack."""
  return _push_stack(prefix_stack, (prefix, len(reset_stack.get())))


def push_node_scope(scope_id: int) -> contextlib.AbstractContextManager[None]:
  """Pushes an active `@psyre_node` scope ID onto the Stage-1 scope stack."""
  return _push_stack(node_scope_stack, (scope_id, len(reset_stack.get())))


def push_arm(arm: ArmScope) -> contextlib.AbstractContextManager[None]:
  """Pushes an ArmScope onto the active Stage-1 arm stack."""
  return _push_stack(arm_stack, arm)


@dataclasses.dataclass(frozen=True)
class MatchArm:
  """Descriptor for a single arm of a match() or automaton() block."""

  values: tuple[Any, ...] = ()
  is_wildcard: bool = False


@dataclasses.dataclass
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


@dataclasses.dataclass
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


reset = push_reset

PrepareFn = Callable[..., tuple[tuple[Any, ...], dict[str, Any]]]
# Primitive namespaces by timing, and by (timing, domain) for the primitives
# whose step function differs in one domain. `_registered_primitive` looks a
# name up under (timing, domain) first, then under timing.
primitives_registry: dict[Timing | tuple[Timing, Domain], dict[str, Any]] = {}


def is_pure_step_func(step_func: Callable[..., Any]) -> bool:
  """Returns True if `step_func` is a pure combinational step function."""
  return bool(getattr(step_func, '_psyre_pure', False))


def is_side_effect_step_func(step_func: Callable[..., Any]) -> bool:
  """Returns True if `step_func` mutates state (e.g. `Stream.__setitem__`)."""
  return bool(getattr(step_func, '_psyre_side_effect', False))


def resolve_wrapper_purity(
    fn: Any,
    pure: bool | None,
    *,
    default: bool,
    force_inherit: bool = False,
) -> bool:
  """Resolves CSE purity: explicit `pure`, wrapped metadata, or `default`."""
  if pure is not None:
    return bool(pure)
  if (
      force_inherit
      or hasattr(fn, '_psyre_pure')
      or hasattr(fn, '_psyre_step_func')
  ):
    step = getattr(fn, '_psyre_step_func', None)
    return is_pure_step_func(step if step is not None else fn)
  return default


def is_builtin_scalar_step_func(step_func: Callable[..., Any]) -> bool:
  """Returns True if `step_func` is guaranteed to return a scalar."""
  return bool(getattr(step_func, '_psyre_returns_scalar', False))


def get_step_func(wrapper: Any) -> Callable[..., Any] | None:
  """Returns the Stage-2 step function registered on a node wrapper, or None."""
  return getattr(wrapper, '_psyre_step_func', None)


def get_primitive_step_func(
    timing: Timing, op: str, domain: Domain = Domain.KAHN
) -> Callable[..., Any]:
  """Returns the Stage-2 step function for builtin primitive `op`."""
  wrapper = _registered_primitive(timing, domain, op)
  if wrapper is None:
    raise KeyError(f'Unknown primitive {op!r} for ({timing}, {domain}).')
  step = get_step_func(wrapper)
  return wrapper if step is None else step


def mark_builtin_scalar_op(wrapper: Any) -> None:
  """Marks a `@psyre_comb` wrapper's `step_func` as scalar-returning."""
  step_func = get_step_func(wrapper)
  if step_func is not None:
    setattr(step_func, '_psyre_returns_scalar', True)


def is_stateful_step_func(step_func: Callable[..., Any]) -> bool:
  """Returns True if `step_func` produces a stateful async generator."""
  return bool(
      getattr(step_func, '_psyre_stateful', False)
      or inspect.isasyncgenfunction(step_func)
  )


def is_any_order_step_func(step_func: Callable[..., Any]) -> bool:
  """Returns True if `step_func` was marked `@psyre_loop(any_order=True)`."""
  return bool(getattr(step_func, '_psyre_any_order', False))


def is_step_of(owner: Any, op: str, step_func: Callable[..., Any]) -> bool:
  """Returns True if `step_func` matches the `@psyre_loop` wrapper `owner.<op>`."""
  return step_func is get_step_func(getattr(owner, op, None))


def is_builtin_primitive_step(
    op: str, step_func: Callable[..., Any]
) -> bool:
  """Returns True if `step_func` matches a registered builtin primitive `op`."""
  return any(
      step_func is get_step_func(mod.get(op))
      for mod in primitives_registry.values()
  )


def _exported_primitives(module: Any) -> dict[str, Any]:
  """Returns the primitives of `module`: those of its `__all__`, if any."""
  exported = getattr(module, '__all__', None)
  if exported is not None:
    return {k: getattr(module, k) for k in exported if hasattr(module, k)}
  return vars(module)


def register_primitives(timing: Timing, module: Any) -> None:
  """Registers a primitives module for the given timing."""
  primitives_registry[timing] = _exported_primitives(module)


def register_domain_primitives(
    timing: Timing, domain: Domain, module: Any
) -> None:
  """Registers a primitives module for `timing` in `domain` only.

  A primitive that `module` exports (the names of its `__all__` when it has
  one, as for `register_primitives`) replaces, in `domain`, the one registered
  for `timing`; every other primitive is taken from the module registered for
  `timing`.

  Args:
    timing: Timing of the primitives.
    domain: The one domain in which they apply.
    module: Module defining them.
  """
  primitives_registry[timing, domain] = _exported_primitives(module)


def _registered_primitive(timing: Timing, domain: Domain, name: str) -> Any:
  """Returns the primitive registered as `name`, or None.

  Looks `name` up under `(timing, domain)` first, then under `timing`.
  """
  prim = primitives_registry.get((timing, domain), {}).get(name)
  if prim is None:
    prim = primitives_registry.get(timing, {}).get(name)
  return prim


def is_building() -> bool:
  """Returns True while a Stage-1 Graph build is active."""
  return active_builder.get() is not None


def require_sync_semantics(construct: str = '') -> None:
  """Raises RuntimeError unless the active GraphBuilder/Scheduler uses SYNC."""
  builder = active_builder.get()
  if builder is not None:
    timing = builder.timing
  else:
    sched = active_scheduler.get()
    timing = Timing.SYNC if sched is None else sched.timing
  if timing is not Timing.SYNC:
    subject = construct or 'Operation'
    raise RuntimeError(f'{subject} is only supported under Timing.SYNC.')


async def _comb(
    inst_func: Callable[..., Any],
    o_stream: _StreamPort,
    *args: _StreamPort,
    **kwargs: Any,
) -> None:
  """Executes a combinational (stateless) step from a pure function."""
  if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
    logger.debug(
        'comb %s, arity=%d, kwargs=%s',
        callable_name(inst_func),
        len(args),
        tuple(kwargs),
    )
  plan = kwargs.get(CALL_PLAN_KWARG) if kwargs else None
  n = len(args)
  # Inline arities 0, 1, and 2 avoid per-tick `pull_all` coroutine/list/tuple
  # and `any(...)` allocations on hot operators (including `CombCallPlan` nodes
  # such as `stream[k]`, `relu`, `axpy`, and `pack_stream`). Under
  # `Timing.SYNC`, every port is pulled before checking `Absent` so port
  # cursors and EOF barriers stay aligned.
  i_vals: tuple[Any, ...] = ()
  if n == 0:
    if plan is None:
      o_val = inst_func(**kwargs) if kwargs else inst_func()
  elif n == 1:
    v0 = args[0].try_pull_ready()
    if v0 is UNREADY:
      v0 = await _require_scheduler('_comb()').pull(args[0])
    if v0 is Absent:
      o_stream.push(Absent)
      return
    if plan is None:
      o_val = inst_func(v0, **kwargs) if kwargs else inst_func(v0)
    else:
      i_vals = (v0,)
  elif n == 2:
    p0, p1 = args
    v0 = p0.try_pull_ready()
    if v0 is UNREADY:
      v0 = await _require_scheduler('_comb()').pull(p0)
    v1 = p1.try_pull_ready()
    if v1 is UNREADY:
      v1 = await _require_scheduler('_comb()').pull(p1)
    if v0 is Absent or v1 is Absent:
      o_stream.push(Absent)
      return
    if plan is None:
      o_val = inst_func(v0, v1, **kwargs) if kwargs else inst_func(v0, v1)
    else:
      i_vals = (v0, v1)
  else:
    i_vals = await pull_all(*args)
    if any(val is Absent for val in i_vals):
      o_stream.push(Absent)
      return
  if plan is not None or n > 2:
    call_args, call_kwargs = (
        plan.materialize(i_vals) if plan is not None else (i_vals, kwargs)
    )
    o_val = (
        inst_func(*call_args, **call_kwargs)
        if call_kwargs
        else inst_func(*call_args)
    )
  if o_val is Absent or o_val is Bottom:
    _reject_step_sentinel(o_val, '@psyre_comb', inst_func)
  o_stream.push(o_val)


async def _sequ_call(
    inst_func: Callable[..., Any],
    o_stream: _StreamPort,
    *args: _StreamPort,
    **kwargs: Any,
) -> AsyncGenerator[None, Any]:
  """Executes an impure instantaneous callable as a stateful node."""
  plan = kwargs.get(CALL_PLAN_KWARG) if kwargs else None
  while True:
    start = yield
    if start is Absent:
      for stream in args:
        stream.skip_absent()
      o_stream.push(Absent)
      continue
    i_vals = await pull_all(*args) if args else ()
    if any(val is Absent for val in i_vals):
      o_stream.push(Absent)
      continue
    call_args, call_kwargs = (
        plan.materialize(i_vals) if plan is not None else (i_vals, kwargs)
    )
    o_val = (
        inst_func(*call_args, **call_kwargs)
        if call_kwargs
        else inst_func(*call_args)
    )
    if o_val is Absent or o_val is Bottom:
      _reject_step_sentinel(o_val, '@psyre_sequ', inst_func)
    o_stream.push(o_val)


async def _sequ(
    inst_func: Callable[..., Any],
    o_stream: _StreamPort,
    *args: _StreamPort,
    **kwargs: Any,
) -> AsyncGenerator[None, Any]:
  """Executes a sequential (stateful) generator function across ticks."""
  # On start/reset ticks instantiate `inst_func(*call_args, **call_kwargs)` and
  # prime with `gen.send(None)` (equivalent to `next(gen)`); later ticks send
  # `call_args[0]` for 1 positional arg or `call_args` otherwise. Inactive
  # `SYNC` ticks deliver `start is Absent`, skipping inputs and pausing `gen`.
  plan = kwargs.get(CALL_PLAN_KWARG) if kwargs else None
  gen = None
  try:
    while True:
      start = yield
      if logger.level <= _DEBUG and logger.isEnabledFor(_DEBUG):
        logger.debug(
            'sequ %s, arity=%d, kwargs=%s',
            callable_name(inst_func),
            len(args),
            tuple(kwargs),
        )
      if start is Absent:
        for stream in args:
          stream.skip_absent()
        o_stream.push(Absent)
        continue
      i_vals = await pull_all(*args) if args else ()
      call_args, call_kwargs = (
          plan.materialize(i_vals) if plan is not None else (i_vals, kwargs)
      )
      if start or gen is None:
        if gen is not None:
          gen.close()
          gen = None
        cand = inst_func(*call_args, **call_kwargs)
        if not (hasattr(cand, 'send') and hasattr(cand, 'close')):
          raise TypeError(
              f'@psyre_sequ {callable_name(inst_func, "<callable>")} must '
              f'return a generator, got {type(cand).__name__}.'
          )
        gen = cand
        send_val = None
      else:
        send_val = call_args[0] if len(call_args) == 1 else call_args
      try:
        o_val = gen.send(send_val)
      except StopIteration as err:
        raise RuntimeError(
            f'@psyre_sequ {callable_name(inst_func, "<callable>")} '
            'generator stopped unexpectedly.'
        ) from err
      if o_val is Absent or o_val is Bottom:
        _reject_step_sentinel(o_val, '@psyre_sequ', inst_func)
      o_stream.push(o_val)
  finally:
    if gen is not None:
      gen.close()


def require_builder() -> Any:
  """Returns the active Stage-1 GraphBuilder or raises RuntimeError."""
  builder = active_builder.get()
  if builder is None:
    raise RuntimeError('Psyre nodes can only be instantiated during Stage 1.')
  return builder


def _require_callable_target(target: Any, decorator_name: str) -> None:
  """Rejects non-callable targets and deferred `LazyThunk`s."""
  if not is_callable_target(target):
    raise TypeError(
        f'{decorator_name} expects a callable target, got '
        f'{type(target).__name__}.'
    )


_WRAPPER_ASSIGNMENTS = ('__module__', '__name__', '__qualname__', '__doc__')


def _copy_wrapper_meta(
    wrapper: Callable[..., Any], fn: Callable[..., Any]
) -> Callable[..., Any]:
  """Copies standard identity/doc attributes from `fn` without `__dict__`."""
  return functools.update_wrapper(
      wrapper, fn, assigned=_WRAPPER_ASSIGNMENTS, updated=()
  )


def psyre_loop(
    step_func: Callable[..., Any] | None = None,
    *,
    prepare: PrepareFn | None = None,
    stateful: bool = False,
    any_order: bool = False,
) -> Any:
  """Low-level decorator registering a coroutine or async-generator primitive.

  Supports both bare `@psyre_loop` and parameterized
  `@psyre_loop(prepare=..., stateful=...)` forms. Coroutine functions are
  invoked once per tick `(o_stream, *in_streams, **kwargs)`; async generators
  (or factories returning one with `stateful=True`) receive the start/reset
  signal via `start = yield` on every tick and participate in `reset(...)` and
  `lower_resets()`.

  Args:
    step_func: Stage-2 coroutine function or async-generator factory.
    prepare: Optional Stage-1 normalizer returning `(input_args, node_kwargs)`.
    stateful: Explicit stateful flag required for factories that return an
      async generator without being `async def` generator functions themselves.
    any_order: Declares that each tick of the step function can be computed
      on its own, in any order: the step function keeps nothing between
      ticks, neither in variables nor in the cursors of its ports. Under
      `Domain.SCOTT`, each tick k is then a new computation with ports starting
      at k. An async generator is created for tick k and stepped once: its one
      `yield` receives `True` if the node is active at k and `Absent` if not,
      and it is closed when it ends or yields again. It may ask
      `nth_active_tick(o_port, n)` for the `n`-th tick after k at which its node
      is active, which is read from the node's clock (a tick at or past the
      horizon is never known). Under `Domain.KAHN` the mark is ignored.

  Returns:
    A Stage-1 node constructor (or decorator when `step_func is None`).
  """

  def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
    _require_callable_target(fn, 'psyre_loop')
    if stateful:
      setattr(fn, '_psyre_stateful', True)
    if any_order:
      setattr(fn, '_psyre_any_order', True)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
      return require_builder().add_loop_node(
          fn, *args, _prepare=prepare, **kwargs
      )

    setattr(wrapper, '_psyre_step_func', fn)
    return _copy_wrapper_meta(wrapper, fn)

  return decorate if step_func is None else decorate(step_func)


def make_comb_step_func(
    inst_func: Callable[..., Any],
    *,
    name: str = '',
) -> Callable[..., Any]:
  """Builds a pure combinational `step_func` closure wrapping `inst_func`."""
  # Keep closure freevar named `inst_func` for downstream tooling inspection.
  def step_func(
      o_stream: _StreamPort, *args: _StreamPort, **kwargs: Any
  ) -> Any:
    return _comb(inst_func, o_stream, *args, **kwargs)

  step_func.__name__ = name or callable_name(inst_func)
  setattr(step_func, '_psyre_pure', True)
  setattr(step_func, '_psyre_inst_func', inst_func)
  return step_func


def make_sequ_step_func(
    inst_func: Callable[..., Any],
    *,
    name: str = '',
) -> Callable[..., Any]:
  """Builds a stateful `step_func` closure wrapping an impure callable."""
  def step_func(
      o_stream: _StreamPort, *args: _StreamPort, **kwargs: Any
  ) -> Any:
    return _sequ_call(inst_func, o_stream, *args, **kwargs)

  step_func.__name__ = name or callable_name(inst_func)
  setattr(step_func, '_psyre_stateful', True)
  setattr(step_func, '_psyre_inst_func', inst_func)
  return step_func


_COMB_STEP_CODE = make_comb_step_func(bool).__code__
_SEQU_CALL_STEP_CODE = make_sequ_step_func(bool).__code__


def is_sequ_call_step_func(step_func: Callable[..., Any]) -> bool:
  """Returns True if `step_func` wraps an impure callable via `make_sequ_step_func`."""
  return getattr(step_func, '__code__', None) is _SEQU_CALL_STEP_CODE


def _same_inst_callable(fa: Any, fb: Any) -> bool:
  """Returns True when two underlying combinational callables are identical."""
  if fa is fb:
    return True
  if type(fa) is not type(fb):
    return False
  if isinstance(fa, types.MethodType):
    return fa.__func__ is fb.__func__ and fa.__self__ is fb.__self__
  if isinstance(fa, types.BuiltinMethodType):
    # Checking `__self__ is __self__` first guarantees CPython compares bound C
    # methods (e.g. `np.add.reduce`) without invoking user `__eq__`.
    return (
        fa.__self__ is fb.__self__
        and fa.__name__ == fb.__name__
        and fa == fb
    )
  return False


def same_step_func(a: Callable[..., Any], b: Callable[..., Any]) -> bool:
  """Returns True when two Stage-2 `step_func`s execute the same operator."""
  if a is b:
    return True
  if (
      getattr(a, '__code__', None) is not _COMB_STEP_CODE
      or getattr(b, '__code__', None) is not _COMB_STEP_CODE
  ):
    return False
  fa = getattr(a, '_psyre_inst_func', None)
  fb = getattr(b, '_psyre_inst_func', None)
  if fa is None or fb is None or not _same_inst_callable(fa, fb):
    return False
  # Preserve backend/metadata tags (e.g. `_psyre_pure`, `_psyre_returns_scalar`,
  # `_psyre_jax_backend`, `_psyre_jax_primitive`) strictly during CSE.
  da = getattr(a, '__dict__', {})
  db = getattr(b, '__dict__', {})
  if da.keys() != db.keys():
    return False
  return all(k == '_psyre_inst_func' or da[k] is db[k] for k in da)


def emit_comb_node(
    step_func: Callable[..., Any],
    dyn_inputs: tuple[Any, ...],
    node_kwargs: Mapping[str, Any],
    *,
    name: str,
    nout: int = 1,
) -> Any:
  """Registers a combinational node on the active `GraphBuilder` and unpacks."""
  builder = require_builder()
  raw_out = builder.add_loop_node(
      step_func,
      _prepare=lambda *_, **__: (dyn_inputs, dict(node_kwargs)),
      name=name,
  )
  if nout > 1:
    return tuple(raw_out[i] for i in range(nout))
  return raw_out


def _make_partitioned_decorator(
    target: Callable[..., Any] | None,
    *,
    decorator_name: str,
    prepare: PrepareFn | None,
    stateful: bool,
    nout: int | None,
    static_argnums: int | Iterable[int],
    static_argnames: str | Iterable[str],
    static_literals: bool,
) -> Any:
  """Shared factory for pure `@psyre_comb` and stateful `@psyre_sequ`."""
  if nout is not None:
    validate_positive_int(nout, f'{decorator_name} nout')
  argnums = normalize_static_argnums(static_argnums)
  argnames = normalize_static_argnames(static_argnames)

  def partitioned_prepare(
      *args: Any, **kwargs: Any
  ) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if prepare is not None:
      args, kwargs = prepare(*args, **kwargs)
    dyn_inputs, node_kwargs = partition_comb_args(
        args,
        kwargs,
        static_argnums=argnums,
        static_argnames=argnames,
        static_literals=static_literals,
    )
    if stateful and (plan := node_kwargs.get(CALL_PLAN_KWARG)) is not None:
      for key, tmpl in plan.kwargs_template:
        if isinstance(tmpl, PlanNode):
          raise TypeError(
              f'@{decorator_name} does not support dynamic Stream/thunk '
              f'values in keyword argument {key!r} (generator.send() only '
              'accepts positional values); pass dynamic streams positionally '
              'or normalize them with prepare=.'
          )
    return dyn_inputs, node_kwargs

  def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
    _require_callable_target(fn, decorator_name)
    if stateful:

      def step_func(
          o_stream: _StreamPort, *args: _StreamPort, **kwargs: Any
      ) -> Any:
        return _sequ(fn, o_stream, *args, **kwargs)

      step_func.__name__ = callable_name(fn)
      setattr(step_func, '_psyre_stateful', True)
      setattr(step_func, '_psyre_inst_func', fn)
    else:
      step_func = make_comb_step_func(fn)

    base = psyre_loop(step_func, prepare=partitioned_prepare)
    if nout is None:
      wrapper = base
    else:

      def wrapper(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        if 'o_stream' in kwargs and kwargs['o_stream'] is not None:
          raise ValueError(
              f'o_stream= is not supported on multi-output '
              f'@{decorator_name}(nout=...).'
          )
        raw_out = base(*args, **kwargs)
        return tuple(raw_out[i] for i in range(nout))

      setattr(wrapper, '_psyre_step_func', step_func)

    _copy_wrapper_meta(wrapper, fn)
    setattr(wrapper, '_psyre_inst_func', fn)
    if not stateful:
      setattr(wrapper, '_psyre_pure', True)
      if argnums:
        setattr(wrapper, '_psyre_static_argnums', argnums)
      if argnames:
        setattr(wrapper, '_psyre_static_argnames', argnames)
      if nout is not None:
        setattr(wrapper, '_psyre_nout', nout)
    return wrapper

  return decorate if target is None else decorate(target)


def psyre_comb(
    func: Callable[..., Any] | None = None,
    *,
    prepare: PrepareFn | None = None,
    nout: int | None = None,
    static_argnums: int | Iterable[int] = (),
    static_argnames: str | Iterable[str] = (),
    static_literals: bool = True,
) -> Any:
  """`@psyre_comb` decorator defining a pure stateless combinational node.

  Supports both bare `@psyre_comb` and parameterized
  `@psyre_comb(nout=..., static_argnums=..., ...)` usage. All `@psyre_comb`
  nodes are referentially transparent and eligible for clock-preserving CSE in
  `optimize_graph` (use `@psyre_sequ` for stateful or impure operations).
  Dynamic `Stream` and Stage-1 thunk leaves passed via keyword arguments or
  nested inside PyTrees (`tuple`, `NamedTuple`, `list`, `dict`/`Mapping`,
  `slice`, and types registered via `register_pytree_node`) are automatically
  extracted into the node's `inputs` and reconstructed at each Stage-2 tick.

  Args:
    func: Pure instantaneous callable to wrap (omitted when called with keyword
      options as a decorator factory).
    prepare: Optional Stage-1 argument normalizer `(args, kwargs) -> (args,
      kwargs)` run before dynamic-vs.-static partitioning.
    nout: Optional positive integer output arity. When set, calling the wrapped
      function unpacks its tuple-valued output stream into an `nout`-tuple of
      projected `Stream`s via pointwise indexing (`raw[0], ..., raw[nout - 1]`).
    static_argnums: Positional argument index or iterable of non-negative
      indices kept verbatim as static per-tick arguments (never converted to
      `Stream`s or rejected for being callable).
    static_argnames: Keyword argument name or iterable of names kept verbatim
      as static per-tick arguments.
    static_literals: When True (default), positional arguments containing no
      `Stream` or Stage-1 thunk stay verbatim inside the static call template
      instead of being promoted to constant/periodic `Stream`s via
      `resolve_stream`.

  Returns:
    A wrapped callable (or decorator) that emits a Stage-1 `Node` and returns a
    `Stream` (or an `nout`-tuple of `Stream`s when `nout` is specified).
  """
  return _make_partitioned_decorator(
      func,
      decorator_name='psyre_comb',
      prepare=prepare,
      stateful=False,
      nout=nout,
      static_argnums=static_argnums,
      static_argnames=static_argnames,
      static_literals=static_literals,
  )


def psyre_sequ(
    inst_func: Callable[..., Any] | None = None,
    *,
    prepare: PrepareFn | None = None,
    nout: int | None = None,
    static_argnums: int | Iterable[int] = (),
    static_argnames: str | Iterable[str] = (),
    static_literals: bool = True,
) -> Any:
  """`@psyre_sequ` decorator defining a stateful node from a generator function.

  Supports both bare `@psyre_sequ` and parameterized
  `@psyre_sequ(nout=..., static_argnums=..., ...)` usage. Dynamic `Stream` and
  Stage-1 thunk leaves nested inside positional PyTree arguments (`tuple`,
  `NamedTuple`, `list`, `dict`/`Mapping`, `slice`, and types registered via
  `register_pytree_node`) are extracted into the node's `inputs` and
  reconstructed on each tick (passed to `fn(*args, **kwargs)` on start/reset
  and delivered via `gen.send(arg)` or `gen.send(args)` on later ticks).

  Because Python's `generator.send()` carries a single positional value rather
  than keyword arguments, dynamic `Stream`/thunk leaves inside keyword arguments
  are rejected with `TypeError` unless converted to positional slots via
  `prepare=` or kept verbatim via `static_argnames=`.

  Args:
    inst_func: Generator callable to wrap (omitted when called with keyword
      options as a decorator factory).
    prepare: Optional Stage-1 argument normalizer `(args, kwargs) -> (args,
      kwargs)` run before dynamic-vs.-static partitioning.
    nout: Optional positive integer output arity unpacking tuple-valued outputs
      into an `nout`-tuple of `Stream`s via pointwise indexing.
    static_argnums: Positional argument index or iterable of non-negative
      indices kept verbatim as static per-tick arguments.
    static_argnames: Keyword argument name or iterable of names kept verbatim
      as static per-tick arguments (passed when instantiating the generator).
    static_literals: When True (default), positional arguments containing no
      `Stream` or Stage-1 thunk stay verbatim inside the static call template
      instead of being promoted to constant/periodic `Stream`s via
      `resolve_stream`.

  Returns:
    A wrapped callable (or decorator) emitting a stateful Stage-1 `Node` and
    returning a `Stream` (or an `nout`-tuple of `Stream`s when `nout` is set).
  """
  return _make_partitioned_decorator(
      inst_func,
      decorator_name='psyre_sequ',
      prepare=prepare,
      stateful=True,
      nout=nout,
      static_argnums=static_argnums,
      static_argnames=static_argnames,
      static_literals=static_literals,
  )


def psyre_node(
    name: str | Callable[..., Any] = '',
) -> Any:
  """`@psyre_node` / `@psyre_node('scope')` hierarchical naming decorator.

  Supports both bare `@psyre_node` (defaulting the hierarchy prefix to
  `fn.__name__`) and parameterized `@psyre_node('prefix')`. Callers may override
  the scope label per call via `name='...'`. Note that `@psyre_node` only groups
  node names for traces and visualization; it does not introduce state or a
  clock boundary (unlike a Lustre `node`).

  Args:
    name: Non-empty prefix `str`, or the decorated callable when used bare.

  Returns:
    Decorated callable (bare form) or decorator (parameterized form).

  Raises:
    TypeError: If `name` is neither a callable nor a non-empty `str`.
  """
  if is_callable_target(name):
    default_scope = callable_name(name)
    if not default_scope:
      raise TypeError('psyre_node requires a named callable or non-empty str.')
    return psyre_node(default_scope)(name)
  if not isinstance(name, str) or not name:
    raise TypeError('psyre_node(name) requires a non-empty str argument.')

  def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
    try:
      fn_sig: inspect.Signature | None = inspect.signature(fn)
    except (TypeError, ValueError):
      fn_sig = None
    fn_name = callable_name(fn, name)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
      builder = require_builder()
      scope_name = kwargs.pop('name', name)
      if not isinstance(scope_name, str) or not scope_name:
        raise TypeError('psyre_node name must be a non-empty str.')
      bound_inputs: list[tuple[str, Any]] = []
      if fn_sig is not None:
        try:
          bound = fn_sig.bind(*args, **kwargs)
        except TypeError:
          bound = None
        if bound is not None:
          for param_name, val in bound.arguments.items():
            param = fn_sig.parameters[param_name]
            if param.kind == inspect.Parameter.VAR_KEYWORD and isinstance(
                val, Mapping
            ):
              for kw_k, kw_v in val.items():
                bound_inputs.append((str(kw_k), kw_v))
            else:
              bound_inputs.append((param_name, val))
      if not bound_inputs and (args or kwargs):
        for idx, arg in enumerate(args):
          bound_inputs.append((f'arg{idx}', arg))
        for kw_k, kw_v in kwargs.items():
          bound_inputs.append((str(kw_k), kw_v))
      scope_id = builder.begin_node_scope(
          func_name=fn_name,
          name=scope_name,
          bound_inputs=tuple(bound_inputs),
      )
      try:
        with push_prefix(scope_name), push_node_scope(scope_id):
          result = fn(*args, **kwargs)
      except BaseException:
        builder.abort_node_scope(scope_id)
        raise
      builder.end_node_scope(scope_id, result)
      return result

    return wrapper

  return decorator


_NAME_PARAM = inspect.Parameter(
    'name', inspect.Parameter.KEYWORD_ONLY, default='', annotation=str
)


def _sig_from(fn: Callable[..., Any]) -> inspect.Signature:
  """Builds a Stage-1 dispatcher signature from `fn` plus keyword `name=''`."""
  sig = inspect.signature(fn)
  params = list(sig.parameters.values())
  if 'name' not in sig.parameters:
    params.append(_NAME_PARAM)
  return sig.replace(parameters=params, return_annotation=Any)


def _mux_template(
    selector: Any,
    *branches: Any,
    default: Any = UNSET,
    lookup: MergeSelector | None = None,
    name: str = '',
) -> Any:
  del selector, branches, default, lookup, name


def _sig_params(*names: str) -> inspect.Signature:
  params = [
      inspect.Parameter(
          p, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Any
      )
      for p in names
  ]
  params.append(_NAME_PARAM)
  return inspect.Signature(params, return_annotation=Any)


def make_primitive(
    name: str,
    *,
    doc: str = '',
    signature: inspect.Signature | None = None,
) -> Callable[..., Any]:
  """Creates a Stage-1 primitive dispatcher for `name`."""

  def dispatch(*args, **kwargs) -> Any:
    builder = require_builder()
    timing = builder.timing or Timing.SYNC
    prim = _registered_primitive(timing, builder.domain, name)
    if prim is None:
      raise RuntimeError(
          f'{name} is not supported under Timing.{timing.name}.'
      )
    return prim(*args, **kwargs)

  dispatch.__name__ = name
  setattr(dispatch, '_psyre_primitive_name', name)
  if doc:
    dispatch.__doc__ = doc
  if signature is not None:
    setattr(dispatch, '__signature__', signature)
  return dispatch


buffer = make_primitive(
    'buffer',
    doc=(
        'Bounded lossless FIFO or abstract clock-adapting buffer. Concrete '
        'form `buffer(i_stream, i_p_stream, o_p_stream, size=1, '
        "ordering='legacy')` enqueues when `i_p_stream` is truthy and dequeues "
        'when `o_p_stream` is truthy (`legacy` enqueues first; `moore` '
        'dequeues first; `mealy` bypasses when empty and dequeues first '
        'otherwise). Abstract form `buffer(i_stream, to=..., delay=..., '
        "max_size=..., ordering='auto')` infers a minimal causal clock adapter "
        'in `check_clocks()`.'
    ),
    signature=_sig_from(prepare_buffer),
)
counter = make_primitive(
    'counter',
    doc=(
        'Resettable integer counter `counter(start=0, max_val=None, tick=True, '
        'mod_val=UNSET)` incrementing on ticks where `tick` is truthy; wraps '
        'modulo `mod_val` when set (mutually exclusive with `max_val`, '
        'requiring `start >= 0`).'
    ),
    signature=_sig_from(prepare_counter),
)
current = make_primitive(
    'current',
    doc=(
        'Sample-and-hold latch `current(b, i, default=None)` projecting a '
        "subclocked or equal-clock stream `i` onto `b`'s clock."
    ),
    signature=_sig_from(prepare_current),
)
fby = make_primitive(
    'fby',
    doc=(
        'Followed-by delay `fby(init, x, n=1)`: emits `init` for `n` active '
        'ticks after start/reset, then `x` delayed by `n` ticks.'
    ),
    signature=_sig_from(prepare_fby),
)
ifthenelse = make_primitive(
    'ifthenelse',
    doc=(
        'Pointwise strictly scalar multiplexer `ifthenelse(c, t, f)` '
        'evaluating `t if c else f` (use `np.where`/`jnp.where` for arrays).'
    ),
    signature=_sig_params('c', 't', 'f'),
)
is_ = make_primitive(
    'is_',
    doc='Pointwise object-identity test `is_(a, b)` evaluating `a is b`.',
    signature=_sig_params('a', 'b'),
)
is_not = make_primitive(
    'is_not',
    doc=(
        'Pointwise negated object-identity test `is_not(a, b)` evaluating '
        '`a is not b`.'
    ),
    signature=_sig_params('a', 'b'),
)
merge = make_primitive(
    'merge',
    doc=(
        'Combines complementary subclocked streams `merge(c, t, f)` or '
        '`merge(sel, {tag: arm, ...}, default=...)` without dropping tokens.'
    ),
    signature=inspect.signature(_mux_template),
)
morph = make_primitive(
    'morph',
    doc=(
        'Initialization operator `morph(i, j, n=1)` (Lustre `->`): emits the '
        'first `n` active ticks of `i` after start/reset, then `j`.'
    ),
    signature=_sig_from(prepare_morph),
)
pack_stream = make_primitive(
    'pack_stream',
    doc=(
        'Packs a tuple or PyTree of `Stream`s `pack_stream(tree)` into a '
        'single `Stream` carrying that container at each tick.'
    ),
    signature=_sig_params('tree'),
)
post = make_primitive(
    'post',
    doc=(
        'Lookahead operator `post(i, n=1)`: drops `n` active ticks and emits '
        'future values `i[t + n]` (Potop-Butucaru et al., arXiv:2311.16977).'
    ),
    signature=_sig_from(prepare_post),
)
pre = make_primitive(
    'pre',
    doc=(
        'Unit delay `pre(x, n=1)` initialized to `None` for the first `n` '
        'active ticks after start/reset.'
    ),
    signature=_sig_from(prepare_pre),
)
prefix_sum = make_primitive(
    'prefix_sum',
    doc=(
        'Resettable cumulative sum `prefix_sum(data, start=...)` accumulating '
        'elements of `data`, initialized from the first tick when `start` is '
        'omitted.'
    ),
    signature=_sig_from(prepare_prefix_sum),
)
scan = make_primitive(
    'scan',
    doc=(
        'Cumulative binary fold `scan(data, op=operator.add)` initialized '
        'with the first element of `data`.'
    ),
    signature=_sig_from(prepare_scan),
)
shift_reg = make_primitive(
    'shift_reg',
    doc=(
        'Cycle-breaking `stages`-cycle shift register `shift_reg(i_stream, '
        'stages=1)`: shifts raw `(value | Absent)` slots by `stages` active '
        'ticks of its execution clock under `Timing.SYNC` (flushing to '
        '`Absent` on reset) and tracks presence identically under '
        '`Timing.ASYNC`.'
    ),
    signature=_sig_from(prepare_shift_reg),
)
switch = make_primitive(
    'switch',
    doc=(
        'Same-clock selector `switch(c, t, f)` or '
        '`switch(sel, {tag: arm, ...}, default=...)` pulling all arms.'
    ),
    signature=inspect.signature(_mux_template),
)
to_bool = make_primitive(
    'to_bool',
    doc='Pointwise scalar conversion `to_bool(x)` evaluating `bool(x)`.',
    signature=_sig_params('x'),
)
to_float = make_primitive(
    'to_float',
    doc='Pointwise scalar conversion `to_float(x)` evaluating `float(x)`.',
    signature=_sig_params('x'),
)
to_int = make_primitive(
    'to_int',
    doc='Pointwise scalar conversion `to_int(x)` evaluating `int(x)`.',
    signature=_sig_params('x'),
)
unpack_stream = make_primitive(
    'unpack_stream',
    doc=(
        'Unpacks a `Stream` carrying a tuple or PyTree `unpack_stream(stream, '
        'spec)` into projected `Stream`s matching `spec`.'
    ),
    signature=_sig_params('stream', 'spec'),
)
when = make_primitive(
    'when',
    doc=(
        'Downsamples `when(c, i, *, values=..., negated=False)` keeping '
        'active ticks where `c` is truthy (or matches `values`).'
    ),
    signature=_sig_from(prepare_when),
)
whennot = make_primitive(
    'whennot',
    doc='Downsamples `whennot(c, i)` keeping active ticks where `c` is falsy.',
    signature=_sig_from(prepare_whennot),
)


def step_lookup(ws: WhenSelector) -> MergeSelector:
  """Two-arm `MergeSelector` mapping active tags to index 0, inactive to 1."""
  tag_idx = 1 if ws.negated else 0
  return MergeSelector(
      is_boolean=False,
      arms={key: tag_idx for key in ws.values},
      default_index=1 - tag_idx,
  )


def emit_mux_step(
    sel: Any, ws: WhenSelector, on_active: Any, on_inactive: Any
) -> Any:
  """Merges an active subclock arm with an inactive fallback matching `ws`."""
  if ws.is_boolean:
    if ws.negated:
      return merge(sel, on_inactive, on_active)
    return merge(sel, on_active, on_inactive)
  return merge(sel, on_active, on_inactive, lookup=step_lookup(ws))


def emit_when(
    sel: Any,
    val: Any,
    selector: WhenSelector | None = None,
    *,
    name: str = '',
) -> Any:
  """Emits a `when` or `whennot` node matching `selector` (boolean or tagged)."""
  kwargs = {'name': name} if name else {}
  if selector is None:
    return when(sel, val, **kwargs)
  if selector.is_boolean:
    if selector.negated:
      return whennot(sel, val, **kwargs)
    return when(sel, val, **kwargs)
  return when(sel, val, selector=selector, **kwargs)


def _flatten_matching_pytree(
    spec: Any, value: Any, mismatch_prefix: str
) -> list[Any]:
  """Flattens `value` to `spec`, matching `Mapping` keys order-independently."""
  try:
    return spec.flatten_up_to(value, exact=True)
  except ValueError as err:
    raise ValueError(
        f'{mismatch_prefix}: {spec!r} vs {compile_pytree_spec(value)!r}.'
    ) from err


def _literal_thunk(fn: Callable[[], Any]) -> Callable[[], Any]:
  """Marks a zero-arg thunk so `resolve_stream` accepts literal values."""
  setattr(fn, '_psyre_allow_literal_stream', True)
  return fn


def _as_literal_stream_arg(value: Any, *, allow_thunk: bool = True) -> Any:
  """Routes non-Stream values through `resolve_stream` via a literal thunk."""
  if is_stream_obj(value) or (allow_thunk and is_thunk(value)):
    return value
  return _literal_thunk(lambda: value)


def _shared_stream_arg(builder: Any, value: Any) -> Any:
  """Resolves `value` once so multi-leaf PyTree ops share one `Stream`."""
  if is_stream_obj(value):
    return value
  if not is_thunk(value):
    return builder.resolve_stream(value)
  cache: list[Any] = []

  def _cached() -> Any:
    if not cache:
      cache.append(builder.resolve_stream(value))
    return cache[0]

  return _cached


def fby_pytree(
    init: Any,
    next_val: Any,
    *,
    enable: Any = None,
    n: int = 1,
    name: str = 'fby',
) -> Any:
  """Applies `fby` leaf-wise across a PyTree (container or registered type)."""
  builder = require_builder()
  n = prepare_iterated_n(n, 'fby')
  if enable is not None and n != 1:
    raise ValueError(
        f'fby_pytree does not support combining enable with n={n} '
        '(expected n=1).'
    )
  spec = compile_pytree_spec(init)
  init_leaves = spec.flatten_up_to(init)
  is_deferred = is_thunk(next_val)
  cache: list[list[Any] | None] = [None]

  def _resolve_next() -> list[Any]:
    if cache[0] is None:
      raw = force_thunk(next_val) if is_deferred else next_val
      cache[0] = _flatten_matching_pytree(
          spec, raw, 'fby_pytree init and next_val structures do not match'
      )
    return cache[0]

  if not init_leaves:
    if is_deferred:
      raise ValueError(
          'fby_pytree does not support deferred next_val on empty PyTrees.'
      )
    _resolve_next()
    return spec.unflatten([])

  get_leaf = (
      (lambda i: _resolve_next()[i])
      if is_deferred
      else _resolve_next().__getitem__
  )
  cur_leaves: list[Any] = []
  multi = spec.num_leaves > 1
  en_arg = None if enable is None else _shared_stream_arg(builder, enable)

  def _next_arg(index: int) -> Any:
    if en_arg is None:
      return (
          _literal_thunk(lambda: get_leaf(index))
          if is_deferred
          else get_leaf(index)
      )
    return lambda: ifthenelse(
        en_arg,
        _as_literal_stream_arg(get_leaf(index), allow_thunk=not is_deferred),
        cur_leaves[index],
    )

  for idx, init_leaf in enumerate(init_leaves):
    leaf_name = f'{name}_{idx}' if name and multi else name
    cur_leaves.append(fby(init_leaf, _next_arg(idx), n=n, name=leaf_name))
  return spec.unflatten(cur_leaves)


def mux_pytree(
    cond: Any,
    on_true: Any,
    on_false: Any,
    *,
    name: str = 'ifthenelse',
) -> Any:
  """Applies `ifthenelse(cond, ...)` leaf-wise across matching PyTrees."""
  builder = require_builder()
  t_spec = compile_pytree_spec(on_true)
  t_leaves = t_spec.flatten_up_to(on_true)
  f_leaves = _flatten_matching_pytree(
      t_spec, on_false, 'mux_pytree branch structures do not match'
  )
  multi = t_spec.num_leaves > 1
  cond_arg = _shared_stream_arg(builder, cond) if t_leaves else cond
  return t_spec.unflatten([
      ifthenelse(
          cond_arg,
          tl,
          fl,
          name=f'{name}_{idx}' if name and multi else name,
      )
      for idx, (tl, fl) in enumerate(zip(t_leaves, f_leaves, strict=True))
  ])


def tree_reduce(
    items: Sequence[Any], op: Callable[[Any, Any], Any]
) -> Any:
  """Balanced binary tree reduction over a non-empty sequence of streams."""
  if isinstance(items, (str, bytes, bytearray, Mapping)):
    raise TypeError(
        'tree_reduce expects a sequence of streams, got '
        f'{type(items).__name__}.'
    )
  cur = list(items)
  if not cur:
    raise ValueError('tree_reduce requires a non-empty sequence.')
  while len(cur) > 1:
    nxt = [op(cur[i], cur[i + 1]) for i in range(0, len(cur) - 1, 2)]
    if len(cur) % 2:
      nxt.append(cur[-1])
    cur = nxt
  return cur[0]
