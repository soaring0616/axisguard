"""How far a numerical result is from what it should be.

Unlike the rest of the package, these functions read tensor values, which costs
arithmetic and, on a GPU, a wait. Large matrix products are estimated with a few
random vectors z: the mean of |E z|^2 is |E|^2 in the Frobenius norm, so |E|
comes out within roughly 20% using 16 of them, without ever forming E.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .tensor import is_tensor

PROBES = 16


@dataclass(frozen=True)
class Measure:
    """One error. Without a ``limit`` it is only recorded.

    ``floor`` is the size rounding alone explains; growth below it is noise.
    """

    key: str
    value: float
    limit: float | None
    floor: float


def namespace(x: Any) -> Any:
    """The library ``x`` came from. It is already imported, since ``x`` exists."""
    if not is_tensor(x):
        raise TypeError(f"expected a tensor, got {type(x).__name__}")
    root = type(x).__module__.partition(".")[0]
    if root in ("jax", "jaxlib"):
        if isinstance(x, sys.modules["jax"].core.Tracer):
            raise TypeError("numeric checks need real values; call them outside jit, grad and vmap")
        return sys.modules["jax.numpy"]
    if root in ("numpy", "torch"):
        return sys.modules[root]
    raise TypeError(f"numeric checks support NumPy, PyTorch and JAX, not {type(x).__name__}")


def _prepare(*tensors: Any) -> tuple[Any, list[Any], float]:
    """Bring tensors to one dtype of at least 32 bits; also the coarsest input epsilon."""
    xp = namespace(tensors[0])
    tensors = tuple(x.detach() if hasattr(x, "detach") else x for x in tensors)
    dtype = xp.float32
    eps = 0.0
    for x in tensors:
        if namespace(x) is not xp:
            raise TypeError("all tensors of one check must come from the same library")
        dtype = xp.promote_types(dtype, x.dtype)
        try:
            eps = max(eps, float(xp.finfo(x.dtype).eps))
        except (TypeError, ValueError):  # integers are exact
            pass
    eps = eps or float(xp.finfo(dtype).eps)
    return xp, [x.to(dtype) if hasattr(x, "to") else x.astype(dtype) for x in tensors], eps


def rounding(eps: float, size: int) -> float:
    """A relative error that rounding may cause in a backward-stable algorithm."""
    return 20 * eps * math.sqrt(max(size, 10))


def _finite(xp: Any, named: dict[str, Any]) -> list[Measure]:
    bad = [name for name, x in named.items() if not bool(xp.isfinite(x).all())]
    return [Measure(f"finite {name}", math.nan, 0.0, 0.0) for name in bad]


def _scale(xp: Any, x: Any) -> Any:
    """Each matrix's largest magnitude, used to keep squares inside the float range."""
    largest = xp.amax(xp.abs(x).reshape((*x.shape[:-2], -1)), -1)
    return xp.where(largest > 0, largest, xp.ones_like(largest))[..., None, None]


def _norms(xp: Any, x: Any) -> Any:
    return xp.sqrt((xp.abs(x) ** 2).sum((-2, -1)))


def _worst(xp: Any, error: Any, size: Any) -> float:
    """The largest relative error over a batch of matrices, given both norms."""
    if not math.prod(error.shape):
        return 0.0
    return float((error / xp.where(size > 0, size, xp.ones_like(size))).max())


def _adjoint(x: Any) -> Any:
    return x.conj().swapaxes(-1, -2)


def _probe(xp: Any, like: Any, n: int, probes: int) -> tuple[Any, float]:
    """An n-row test matrix and the factor that turns |E z| into |E|.

    The generators are local, so the caller's random state is left alone.
    """
    exact = probes < 1 or n <= probes
    if xp.__name__ == "torch":
        if exact:
            return xp.eye(n, dtype=like.dtype, device=like.device), 1.0
        source = xp.Generator().manual_seed(0)
        signs = xp.randint(0, 2, (n, probes), generator=source)
        return (signs * 2 - 1).to(like.dtype).to(like.device), probes**-0.5
    if exact:
        return xp.eye(n, dtype=like.dtype), 1.0
    if xp.__name__ == "numpy":
        signs = xp.random.default_rng(0).integers(0, 2, (n, probes))
    else:
        jax = sys.modules["jax"]
        signs = jax.random.randint(jax.random.PRNGKey(0), (n, probes), 0, 2)
    return (signs * 2 - 1).astype(like.dtype), probes**-0.5


def _orthogonality(xp: Any, q: Any, probes: int) -> float:
    """|Q*Q - I| / sqrt(k) for a matrix with k orthonormal columns."""
    k = q.shape[-1]
    if not k:
        return 0.0
    z, factor = _probe(xp, q, k, probes)
    error = _norms(xp, _adjoint(q) @ (q @ z) - z) * factor
    return _worst(xp, error, xp.ones_like(error)) / math.sqrt(k)


def svd(
    a: Any, u: Any, s: Any, vh: Any, max_error: float | None, tol: float | None, probes: int
) -> list[Measure]:
    xp, (a, u, s, vh), eps = _prepare(a, u, s, vh)
    bad = _finite(xp, {"A": a, "U": u, "S": s, "Vh": vh})
    if bad:
        return bad
    if not math.prod(a.shape):
        return []
    m, n = a.shape[-2:]
    k = s.shape[-1]
    u, v = u[..., :, :k], _adjoint(vh[..., :k, :])
    floor = rounding(eps, max(m, n))
    limit = floor if tol is None else tol
    scale = _scale(xp, a)
    a, s = a / scale, s[..., :, None] / scale
    size = _norms(xp, a)

    # A v = s u and A* u = s v hold for every singular triplet, however few are
    # kept. So they show rounding trouble even where truncation is intended.
    z, factor = _probe(xp, a, k, probes)
    right = _norms(xp, a @ (v @ z) - u @ (s * z)) * factor
    left = _norms(xp, _adjoint(a) @ (u @ z) - v @ (s * z)) * factor
    z, factor = _probe(xp, a, n, probes)
    error = _norms(xp, a @ z - u @ (s * (_adjoint(v) @ z))) * factor
    if max_error is None and k == min(m, n):
        max_error = limit
    return [
        Measure("orthogonality U", _orthogonality(xp, u, probes), limit, floor),
        Measure("orthogonality V", _orthogonality(xp, v, probes), limit, floor),
        Measure("residual", max(_worst(xp, right, size), _worst(xp, left, size)), limit, floor),
        Measure("error", _worst(xp, error, size), max_error, floor),
    ]


def qr(a: Any, q: Any, r: Any, tol: float | None, probes: int) -> list[Measure]:
    xp, (a, q, r), eps = _prepare(a, q, r)
    bad = _finite(xp, {"A": a, "Q": q, "R": r})
    if bad:
        return bad
    if not math.prod(a.shape):
        return []
    floor = rounding(eps, max(a.shape[-2:]))
    limit = floor if tol is None else tol
    scale = _scale(xp, a)
    a, r = a / scale, r / scale
    z, factor = _probe(xp, a, a.shape[-1], probes)
    error = _norms(xp, a @ z - q @ (r @ z)) * factor
    return [
        Measure("orthogonality Q", _orthogonality(xp, q, probes), limit, floor),
        Measure("error", _worst(xp, error, _norms(xp, a)), limit, floor),
    ]


def close(actual: Any, expected: Any, max_error: float | None) -> list[Measure]:
    if is_tensor(actual) and is_tensor(expected) and tuple(actual.shape) != tuple(expected.shape):
        raise ValueError(f"shapes differ: {tuple(actual.shape)} and {tuple(expected.shape)}")
    xp, (actual, expected), eps = _prepare(actual, expected)
    bad = _finite(xp, {"actual": actual, "expected": expected})
    if bad:
        return bad
    if not math.prod(expected.shape):
        return []
    actual, expected = actual.reshape(1, -1), expected.reshape(1, -1)
    scale = _scale(xp, expected)
    actual, expected = actual / scale, expected / scale
    error = _worst(xp, _norms(xp, actual - expected), _norms(xp, expected))
    return [Measure("error", error, max_error, rounding(eps, 1))]


def cp(a: Any, weights: Any, factors: Sequence[Any], max_error: float | None) -> list[Measure]:
    if weights is None:
        xp, (a, *mats), _ = _prepare(a, *factors)
    else:
        xp, (a, weights, *mats), _ = _prepare(a, weights, *factors)
        mats[0] = mats[0] * weights
    if len(mats) < 2:
        raise ValueError("a CP decomposition needs at least two factors")
    out = mats[0]
    for mat in mats[1:-1]:
        out = xp.einsum("...r,br->...br", out, mat)
    return close(xp.einsum("...r,br->...b", out, mats[-1]), a, max_error)


def tucker(a: Any, core: Any, factors: Sequence[Any], max_error: float | None) -> list[Measure]:
    xp, (a, core, *mats), _ = _prepare(a, core, *factors)
    if len(mats) != len(core.shape):
        raise ValueError(f"core has {len(core.shape)} axes but there are {len(mats)} factors")
    letters = "abcdefghijklmnopqrstuvwxy"[: len(mats)]
    for axis, mat in zip(letters, mats, strict=True):
        core = xp.einsum(f"{letters},z{axis}->{letters.replace(axis, 'z')}", core, mat)
    return close(core, a, max_error)


def prob(p: Any, axis: int, log: bool, tol: float | None) -> list[Measure]:
    xp, (p,), eps = _prepare(p)
    if log:
        p = xp.exp(p)
    bad = _finite(xp, {"p": p})
    if bad:
        return bad
    floor = rounding(eps, min(p.shape[axis], 1000))  # sums lose little more than this
    limit = floor if tol is None else tol
    if not math.prod(p.shape):
        return []
    return [
        Measure("sum", float(xp.abs(p.sum(axis) - 1).max()), limit, floor),
        Measure("negative", max(0.0, -float(p.min())), limit, floor),
    ]


def cov(c: Any, tol: float | None) -> list[Measure]:
    xp, (c,), eps = _prepare(c)
    bad = _finite(xp, {"C": c})
    if bad:
        return bad
    if not math.prod(c.shape):
        return []
    floor = rounding(eps, c.shape[-1])
    limit = floor if tol is None else tol
    c = c / _scale(xp, c)
    values = xp.linalg.eigvalsh((c + _adjoint(c)) / 2)
    lowest = _worst(xp, -values[..., 0], xp.amax(xp.abs(values), -1))
    return [
        Measure("asymmetry", _worst(xp, _norms(xp, c - _adjoint(c)), _norms(xp, c)), limit, floor),
        Measure("negative", max(0.0, lowest), limit, floor),
    ]
