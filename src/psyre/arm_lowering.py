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
"""Stage-1 arm confinement validation and subclock lowering pass.

Invoked directly by `GraphBuilder.finalize()` to verify that arm-local streams
do not escape their enclosing `case()` / `state()` scopes and to compile
lexical arm scopes into complementary `when` / `whennot` subclock nodes
following Lucid Synchrone v3 and Heptagon/BZR (Colaço, Pagano & Pouzet,
*EMSOFT* 2005).
"""

from collections.abc import Sequence
import dataclasses
from typing import Any

# pylint: disable=g-importing-member,g-multiple-import
from psyre.common import (
    ArmScope,
    CapturedEnv,
    TagKey,
    WhenSelector,
    emit_when as emit_when_node,
    selector_from_norm,
)
from psyre.graph import Node
from psyre.stream import Stream, resolve_stream, same_stream_or_const

# pylint: enable=g-importing-member,g-multiple-import

_StepKey = tuple[int, bool, frozenset[TagKey], bool]


def _require_arm_scope(
    port_stack: tuple[ArmScope, ...],
    req_arms: tuple[ArmScope, ...],
    label: str,
    consumer: Node,
) -> None:
  """Raises RuntimeError if port_stack does not start with req_arms."""
  if port_stack[: len(req_arms)] != req_arms:
    raise RuntimeError(
        f'{label} cannot escape its case()/state() scope '
        f'(consumed by {consumer}).'
    )


def check_arm_confinement(builder: Any) -> None:
  """Validates that arm-local streams do not escape their arm scope."""
  graph = builder.graph
  confined: list[tuple[Stream, tuple[ArmScope, ...], str]] = [
      (stream, req_arms, 'Arm-local last()')
      for stream, req_arms in builder.scoped_lasts
  ]
  confined.extend(
      (node.output, node.arms, 'Arm-local stream')
      for node in graph.nodes
      if node.arms
  )
  if not confined:
    return
  output_ids = {s.id for s in graph.output_streams()}
  for stream, req_arms, label in confined:
    if stream.id in output_ids:
      raise RuntimeError(
          f'{label} cannot escape its case()/state() scope '
          'via return or program output.'
      )
    for consumer in graph.consumers(stream):
      merge_stacks = consumer.merge_arms
      c_arms = consumer.arms
      for port_idx, in_s in enumerate(consumer.inputs):
        if in_s is not stream:
          continue
        has_merge = (
            merge_stacks is not None and 0 < port_idx <= len(merge_stacks)
        )
        _require_arm_scope(
            merge_stacks[port_idx - 1] if has_merge else c_arms,
            req_arms,
            label,
            consumer,
        )
      for r_idx, r_s in enumerate(consumer.resets):
        if r_s is stream:
          _require_arm_scope(
              consumer.arms_at_reset(r_idx), req_arms, label, consumer
          )


def _streams_differ(a: Sequence[Stream], b: Sequence[Stream]) -> bool:
  """Returns True if two stream sequences differ in length or stream identity."""
  return len(a) != len(b) or any(x is not y for x, y in zip(a, b))


def _delayed_port(node: Node) -> int | None:
  """Returns the delayed input port index for `fby`/`pre`/`shift`, or None."""
  if node.is_primitive('fby'):
    return 1
  if node.is_primitive('pre') or (
      node.is_primitive('shift') and int(node.kwargs.get('stages', 1)) >= 1
  ):
    return 0
  return None


def _narrow_hierarchy(
    arm_items: tuple[Any, ...],
    consumer_items: tuple[Any, ...],
    prod_items: tuple[Any, ...],
) -> tuple[Any, ...]:
  """Picks the narrowest enclosing hierarchy shared by consumer & arm/prod."""
  narrowed = tuple(x for x in arm_items if x in consumer_items) or arm_items
  if (
      len(prod_items) > len(narrowed)
      and consumer_items[: len(prod_items)] == prod_items
  ):
    return prod_items
  return narrowed


def lower_arms(builder: Any) -> None:
  """Lowers enclosing-clock arm inputs and resets to `when` subclock nodes."""
  graph = builder.graph
  # Three passes over the finalized (thunk-resolved) Stage-1 graph:
  #   1. Instantaneous DFS over initial nodes, sampling slower-clock inputs via
  #      `when`/`whennot` (`when_cache`) and anchoring each subclocked stateful
  #      node with `base_false` when no reset carries its full arm depth.
  #   2. Delayed back-edges of `fby` (`inputs[1]`), `pre`, and positive-stage
  #      `shift` (`inputs[0]`), deferred until Pass 1 records `stream_steps`
  #      for every node.
  #   3. Nested `ArmScope` condition alignment so `node.arms` stays synced with
  #      inner `merge` selector streams after `optimize_graph` folds.
  if not any(
      node.arms or node.merge_arms for node in graph.nodes
  ) and not any(len(d.arms) > 1 for d in graph.clock_predicates):
    return

  def resolve_scope_cond(scope: ArmScope) -> Stream:
    scope.cond = graph.resolve_stream(resolve_stream(scope.cond))
    return scope.cond

  def _steps_prefix(
      a: tuple[_StepKey, ...], b: tuple[_StepKey, ...]
  ) -> bool:
    return len(a) <= len(b) and b[: len(a)] == a

  def selector_step(
      sel_s: Stream,
      selector: WhenSelector | None,
      *,
      op: str = 'when',
      base_steps: tuple[_StepKey, ...] = (),
  ) -> _StepKey | None:
    def can_unwrap_when(prod: Node) -> bool:
      payload = prod.inputs[1]
      prod_steps = stream_steps.get(prod.output.id)
      return (
          prod_steps is not None
          and _steps_prefix(prod_steps, base_steps)
          and (
              not graph.is_polymorphic_static(payload)
              or payload.is_one_periodic
          )
      )

    def can_unwrap_node(prod: Node) -> bool:
      prod_steps = stream_steps.get(prod.output.id)
      return prod_steps is not None and _steps_prefix(prod_steps, base_steps)

    def can_unwrap_poly(sel: Stream, prod: Node) -> bool:
      return (
          stream_steps.get(prod.output.id) == base_steps
          or not graph.is_polymorphic_static(sel)
          or sel.is_one_periodic
      )

    resolved = graph.resolve_clock_selector_step(
        sel_s,
        selector,
        op=op,
        can_unwrap_when=can_unwrap_when,
        can_unwrap_node=can_unwrap_node,
        can_unwrap_poly=can_unwrap_poly,
    )
    if resolved is None:
      return None
    canon_s, norm, _ = resolved
    return (canon_s.id, *norm)

  def collect_arm_steps(
      scopes: Sequence[ArmScope],
  ) -> tuple[tuple[_StepKey, ...], list[tuple[int, ArmScope]]]:
    acc: list[_StepKey] = []
    active: list[tuple[int, ArmScope]] = []
    for idx, scope in enumerate(scopes):
      step = selector_step(
          resolve_scope_cond(scope), scope.selector, base_steps=tuple(acc)
      )
      if step is not None:
        acc.append(step)
        active.append((idx, scope))
    return tuple(acc), active

  def scopes_to_steps(scopes: Sequence[ArmScope]) -> tuple[_StepKey, ...]:
    return collect_arm_steps(scopes)[0]

  def max_reset_steps(
      base: tuple[_StepKey, ...], resets: Sequence[Stream]
  ) -> tuple[_StepKey, ...]:
    rst_steps = [
        r_steps
        for r in resets
        if not graph.is_polymorphic_static(r)
        and len(r_steps := stream_steps.get(r.id, ())) > len(base)
        and r_steps[: len(base)] == base
    ]
    return max(rst_steps, key=len) if rst_steps else base

  def compute_node_steps(
      node: Node,
      inputs: Sequence[Stream],
      resets: Sequence[Stream],
  ) -> tuple[_StepKey, ...]:
    # Zero-input stateless nodes carry no input to emit `Absent`, so they run
    # on `BASE_CLOCK` and are sampled downstream.
    arm_steps = (
        scopes_to_steps(node.arms) if (node.is_stateful or inputs) else ()
    )
    if node.is_primitive('buffer') and len(inputs) >= 3:
      ip_s, op_s = inputs[1], inputs[2]
      driver = (
          op_s
          if not graph.is_polymorphic_static(op_s)
          else (ip_s if not graph.is_polymorphic_static(ip_s) else None)
      )
      if driver is not None:
        op_steps = stream_steps.get(driver.id, ())
        if len(arm_steps) > len(op_steps) and _steps_prefix(
            op_steps, arm_steps
        ):
          op_steps = arm_steps
      else:
        op_steps = max_reset_steps(arm_steps, resets) if resets else arm_steps
      extra_step = selector_step(op_s, None, base_steps=op_steps)
      return op_steps if extra_step is None else op_steps + (extra_step,)
    base_steps = arm_steps
    has_concrete_input = False
    for h in node.rate_inputs():
      if not graph.is_polymorphic_static(h):
        has_concrete_input = True
        h_steps = stream_steps.get(h.id, ())
        if len(h_steps) > len(base_steps):
          base_steps = h_steps
    if not has_concrete_input and node.is_stateful and resets:
      base_steps = max_reset_steps(base_steps, resets)
    extra_step: _StepKey | None = None
    if node.is_primitive('when', 'whennot') and inputs:
      extra_step = selector_step(
          inputs[0],
          node.kwargs.get('selector'),
          op=node.op,
          base_steps=base_steps,
      )
    return base_steps if extra_step is None else base_steps + (extra_step,)

  initial_nodes = list(graph.nodes)
  stream_steps: dict[int, tuple[_StepKey, ...]] = {}
  # Pass 0: propagate `stream_steps` across all `rate_inputs()` (including
  # delayed `fby`/`pre` edges) to a fixed point so forward-thunk subclocked
  # state nodes created before their producers get exact steps before Pass 1.
  for _ in range(len(initial_nodes) + 2):
    steps_changed = False
    for node in initial_nodes:
      nxt = compute_node_steps(node, node.inputs, node.resets)
      if stream_steps.get(node.output.id) != nxt:
        stream_steps[node.output.id] = nxt
        steps_changed = True
    if not steps_changed:
      break

  when_cache: dict[
      tuple[int, tuple[_StepKey, ...]],
      list[tuple[Any, Stream, tuple[str, ...], tuple[int, ...], Stream]],
  ] = {}
  base_false: Stream | None = None
  visited: set[int] = set()

  def visit_stream(s: Stream) -> None:
    prod = graph.producer(s)
    if prod is not None and prod.id not in visited:
      visit(prod)

  def emit_when(
      arm: ArmScope,
      norm_sel: tuple[bool, frozenset[TagKey], bool],
      val_stream: Stream,
      arm_prefix: tuple[ArmScope, ...],
      raw_pfxs: tuple[tuple[str, int], ...],
      raw_scopes: tuple[tuple[int, int], ...] = (),
  ) -> Stream:
    raw_cond = resolve_scope_cond(arm)
    visit_stream(raw_cond)
    cond_s = (
        lower_stream(raw_cond, arm_prefix, raw_pfxs, raw_scopes)
        if arm_prefix
        else raw_cond
    )
    pfx_names = tuple(p for p, _ in raw_pfxs)
    scope_ids = tuple(sid for sid, _ in raw_scopes)
    bucket = when_cache.setdefault((cond_s.id, scopes_to_steps(arm_prefix)), [])
    for c_sel, c_val, c_pfxs, c_scopes, c_out in bucket:
      if (
          c_sel == norm_sel
          and c_pfxs == pfx_names
          and c_scopes == scope_ids
          and same_stream_or_const(c_val, val_stream)
      ):
        return c_out
    sel_obj = selector_from_norm(norm_sel, fallback=arm.selector)
    with CapturedEnv(
        arms=arm_prefix, prefixes=raw_pfxs, node_scopes=raw_scopes
    ).restore():
      prev_len = len(graph.nodes)
      out_stream = emit_when_node(cond_s, val_stream, sel_obj)
      builder.resolve_pending_nodes(prev_len, resolve_stream)
      stream_steps[out_stream.id] = scopes_to_steps((*arm_prefix, arm))
      bucket.append((norm_sel, val_stream, pfx_names, scope_ids, out_stream))
      return out_stream

  def lower_stream(
      stream: Stream,
      target_arms: tuple[ArmScope, ...],
      raw_pfxs: tuple[tuple[str, int], ...],
      raw_scopes: tuple[tuple[int, int], ...] = (),
  ) -> Stream:
    if graph.is_polymorphic_static(stream):
      return stream
    visit_stream(stream)
    steps = stream_steps.get(stream.id, ())
    target_steps, active_arms = collect_arm_steps(target_arms)
    d = len(steps)
    if d < len(target_steps) and target_steps[:d] == steps:
      prod = graph.producer(stream)
      prod_pfxs = prod.prefixes if prod is not None else ()
      prod_scopes = prod.node_scopes if prod is not None else ()
      for idx, arm in active_arms[d:]:
        # Keep the synthetic `when` node placed inside the narrowest enclosing
        # visualization hierarchy shared by the consumer (`raw_pfxs`) and either
        # the arm or producer (`prod_pfxs`).
        arm_pfxs = _narrow_hierarchy(arm.prefixes, raw_pfxs, prod_pfxs)
        arm_scopes = _narrow_hierarchy(
            arm.node_scopes, raw_scopes, prod_scopes
        )
        raw_cond = resolve_scope_cond(arm)
        norm_arm = graph.normalize_when_selector(raw_cond, arm.selector)
        stream = emit_when(
            arm, norm_arm, stream, target_arms[:idx], arm_pfxs, arm_scopes
        )
    return stream

  def visit(node: Node) -> None:
    nonlocal base_false
    if node.id in visited:
      return
    visited.add(node.id)

    node_arms = node.arms
    merge_stacks = node.merge_arms
    raw_pfxs = node.prefixes
    raw_scopes = node.node_scopes
    for s in node.instantaneous_input_streams():
      visit_stream(s)

    orig_inputs = node.inputs
    new_inputs = list(orig_inputs)
    if merge_stacks is not None and node.is_primitive('merge'):
      if new_inputs:
        new_inputs[0] = lower_stream(
            new_inputs[0], node_arms, raw_pfxs, raw_scopes
        )
      for arm_idx, arm_stack_entry in enumerate(merge_stacks):
        port = arm_idx + 1
        if port < len(new_inputs):
          new_inputs[port] = lower_stream(
              new_inputs[port], arm_stack_entry, raw_pfxs, raw_scopes
          )
    elif node_arms:
      d_port = _delayed_port(node)
      inst_len = len(new_inputs) if d_port is None else d_port
      for i in range(min(inst_len, len(new_inputs))):
        new_inputs[i] = lower_stream(
            new_inputs[i], node_arms, raw_pfxs, raw_scopes
        )

    new_resets: list[Stream] = []
    if node.is_stateful and (node.resets or node_arms):
      has_full_depth = False
      for r_idx, r_s in enumerate(node.resets):
        r_env = node.env_at_reset(r_idx)
        new_resets.append(
            lower_stream(r_s, r_env.arms, r_env.prefixes, r_env.node_scopes)
        )
        has_full_depth = has_full_depth or (
            not graph.is_polymorphic_static(r_s)
            and len(r_env.arms) == len(node_arms)
        )
      if node_arms and not has_full_depth and scopes_to_steps(node_arms):
        # Anchor activation-clock cadence on stateful subclocked nodes so
        # `Scheduler` delivers `Absent` (SYNC) / finite EOF (ASYNC) even when
        # all user resets live on outer clocks or are polymorphic static.
        if base_false is None:
          base_false = Stream(False)
          graph.pin_base_clock(base_false)
        new_resets.append(
            lower_stream(base_false, node_arms, raw_pfxs, raw_scopes)
        )

    if _streams_differ(new_inputs, orig_inputs) or _streams_differ(
        new_resets, node.resets
    ):
      graph.rewire_node(
          node, inputs=tuple(new_inputs), resets=tuple(new_resets)
      )

    stream_steps[node.output.id] = compute_node_steps(
        node, orig_inputs, new_resets
    )

  # Pass 1: lower instantaneous inputs/resets in topological-like DFS order.
  for node in initial_nodes:
    visit(node)

  # Pass 2: lower delayed inputs of `fby`, `pre`, and `shift(stages >= 1)`.
  for node in initial_nodes:
    if not node.arms:
      continue
    delayed_port = _delayed_port(node)
    if delayed_port is None or delayed_port >= len(node.inputs):
      continue
    delayed_s = node.inputs[delayed_port]
    delayed_new = lower_stream(
        delayed_s, node.arms, node.prefixes, node.node_scopes
    )
    if delayed_new is not delayed_s:
      new_inputs = list(node.inputs)
      new_inputs[delayed_port] = delayed_new
      graph.rewire_node(node, inputs=tuple(new_inputs), resets=node.resets)

  # Pass 3: lower nested dynamic `ArmScope` selectors onto their enclosing arm
  # prefix clocks so later optimizations (such as folding
  # `when(Stream(True), seq)` to polymorphic `seq`) keep `node.arms` aligned
  # with the corresponding inner `merge` selector stream.
  scope_cache: dict[ArmScope, ArmScope] = {}

  def _lower_arm_stack(
      orig_arms: tuple[ArmScope, ...],
  ) -> tuple[ArmScope, ...]:
    """Lowers nested `ArmScope` selectors onto their enclosing arm prefixes."""
    if len(orig_arms) <= 1:
      return orig_arms
    new_arms: list[ArmScope] = [orig_arms[0]]
    arms_changed = False
    for idx in range(1, len(orig_arms)):
      scope = orig_arms[idx]
      cached = scope_cache.get(scope)
      if cached is None:
        raw_cond = resolve_scope_cond(scope)
        cond_s = lower_stream(
            raw_cond, orig_arms[:idx], scope.prefixes, scope.node_scopes
        )
        cached = (
            scope
            if cond_s is raw_cond
            else dataclasses.replace(scope, cond=cond_s)
        )
        scope_cache[scope] = cached
      if cached is not scope:
        arms_changed = True
      new_arms.append(cached)
    return tuple(new_arms) if arms_changed else orig_arms

  node_idx = 0

  def _drain_nodes() -> None:
    """Lowers nested arm stacks on any newly visited or appended nodes."""
    nonlocal node_idx
    while node_idx < len(graph.nodes):
      node = graph.nodes[node_idx]
      node_idx += 1
      lowered_arms = _lower_arm_stack(node.arms)
      if lowered_arms is not node.arms:
        node.arms = lowered_arms

  _drain_nodes()
  if graph.clock_predicates:
    new_preds: list[Any] = []
    preds_changed = False
    for directive in graph.clock_predicates:
      lowered_arms = _lower_arm_stack(directive.arms)
      if lowered_arms is not directive.arms:
        new_preds.append(dataclasses.replace(directive, arms=lowered_arms))
        preds_changed = True
      else:
        new_preds.append(directive)
    if preds_changed:
      graph.replace_clock_predicates(new_preds)
    _drain_nodes()

  # All arm merges have been lowered to explicit `when`/`whennot` nodes; clear
  # temporary `merge_arms` stacks so finalized nodes drop stale references.
  for node in graph.nodes:
    node.merge_arms = None


def finalize_arms(builder: Any) -> None:
  """Validates arm confinement and lowers arm inputs/resets to `when`."""
  check_arm_confinement(builder)
  lower_arms(builder)
