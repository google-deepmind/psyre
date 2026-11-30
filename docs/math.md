# `psyre.math`

Minimal built-in scalar mathematical and random stream primitives built on
Python's standard library.

## Overview & Role

`psyre.math` provides lightweight zero-dependency `@psyre_comb` stream
operators built directly on Python's `math` and `random` modules, all
re-exported from top-level `psyre`. Moving `random_stream` out of the
stateful/synchronous primitive registries into `psyre.math` keeps primitive
registries focused on reactive control/temporal operators while preserving clean
purity separation for CSE.

## Design & Key Invariants

- **Purity separation**: `axpy`, `exp`, `sumprod`, `tanh`, `top2_softmax`, and
  `grad_top2_softmax` are decorated with `@psyre_comb(pure=True)` so
  [`optimize_graph`](optimization.md) can fold and CSE identical invocations.
  `random_stream` is intentionally left impure (`@psyre_comb`, `pure=False`) so
  CSE never merges independent random streams.
- **Scalar-return tagging**: Strictly scalar-returning wrappers (`exp`,
  `random_stream`, `tanh`) are marked with `mark_builtin_scalar_op`
  (`_psyre_returns_scalar = True`), allowing [`Graph.is_bool_stream`](graph.md)
  to prove that downstream comparisons on their outputs return Python `bool`s.
  `sumprod` (whose `math.sumprod` fallback can return arrays or custom numeric
  objects), `axpy`, `top2_softmax`, and `grad_top2_softmax` omit this tag.
- **Scalar scope**: These functions operate on Python scalar streams. For dense
  NumPy or JAX array streams, use NEP-13/NEP-18 dispatch,
  [`psyre.numpy`](numpy.md), or [`psyre.jax`](jax.md).

## Public API Reference

All functions below are re-exported from top-level `psyre`.

### `exp`

```python
@psyre_comb(pure=True)
def exp(v)
```

Pointwise exponential stream operator computing `math.exp(v)` on each active
tick. Eligible for pure combinational CSE.

### `tanh`

```python
@psyre_comb(pure=True)
def tanh(v)
```

Pointwise hyperbolic tangent stream operator computing `math.tanh(v)` on each
active tick. Eligible for pure combinational CSE.

### `random_stream`

```python
@psyre_comb
def random_stream()
```

Zero-input impure stream generator emitting `random.random()` in `[0.0, 1.0)` on
each active tick. Also exposed via `Stream.random()`. Never CSE-eliminated.

### `top2_softmax`

```python
@psyre_comb(pure=True)
def top2_softmax(scores: Sequence[float]) -> tuple[float, ...]
```

Pointwise sparse top-2 softmax over `>= 2` scalar logits (accepting either a
single tuple-payload `Stream` or a tuple of scalar `Stream`s via
`CombCallPlan`). Keeps the two largest entries (breaking ties in favor of
earlier indices) and zeroes all others. Raises `ValueError` if `len(scores) < 2`.

### `grad_top2_softmax`

```python
@psyre_comb(pure=True)
def grad_top2_softmax(
    gates: Sequence[float], dg: Sequence[float]
) -> tuple[float, ...]
```

Pointwise reverse-mode VJP of `top2_softmax`: `ds_k = g_k * (dg_k - dot(g, dg))`.
Raises `ValueError` when `len(gates) != len(dg)`.

### `sumprod`

```python
@psyre_comb(pure=True)
def sumprod(p: Sequence[float], q: Sequence[float]) -> float
```

Pointwise sum of products `math.sumprod(p, q)` over two equal-length numeric
sequences (or tuples of scalar `Stream`s via `CombCallPlan`). Raises
`ValueError` on length mismatch.

### `axpy`

```python
@psyre_comb(pure=True)
def axpy(alpha: Any, x: Any, y: Any = None) -> Any
```

Pointwise BLAS-style `y + alpha * x` (or `alpha * x` when `y is None`),
recursively mapped across matching nested `tuple` and `NamedTuple` payloads
while preserving container types. Raises `TypeError` on container mismatch and
`ValueError` on tuple length mismatch.

## See Also

- [`psyre.stream`](stream.md) — `Stream.random()` and built-in arithmetic operators
- [`psyre.numpy`](numpy.md) and [`psyre.jax`](jax.md) — Array-valued math operations
