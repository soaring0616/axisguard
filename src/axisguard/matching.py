"""Matching one tensor signature against one spec."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations
from typing import Any

from .report import CONFLICT, MISMATCH, Finding
from .spec import Axis, Bindings, Size, Spec, evaluate
from .tensor import (
    Signature,
    device_matches,
    device_name,
    dtype_matches,
    dtype_name,
)

Pending = tuple[str, Spec, int, Axis, int, tuple[int, ...]]
"""An expression axis whose names may be bound by a later argument."""


def expand(spec: Spec, shape: tuple[int, ...]) -> list[tuple[Axis, int, Size]] | None:
    """Pair each token with its position and size; None when the rank is wrong."""
    var = spec.variadic
    axes = spec.axes
    if var is None:
        if len(axes) != len(shape):
            return None
        return [(a, i, shape[i]) for i, a in enumerate(axes)]
    extra = len(shape) - (len(axes) - 1)
    if extra < 0:
        return None
    out: list[tuple[Axis, int, Size]] = [(a, i, shape[i]) for i, a in enumerate(axes[:var])]
    out.append((axes[var], var, shape[var : var + extra]))
    for i, axis in enumerate(axes[var + 1 :], var + extra):
        out.append((axis, i, shape[i]))
    return out


def match(
    site: str, spec: Spec, sig: Signature, bindings: Bindings, pending: list[Pending]
) -> list[Finding]:
    """Check ``sig``, binding new names in ``bindings`` as it goes."""
    shape, raw_dtype, raw_device = sig
    findings: list[Finding] = []
    if spec.dtype is not None:
        name = dtype_name(raw_dtype)
        if not dtype_matches(name, spec.dtype):
            want = " or ".join(spec.dtype)
            findings.append(
                Finding(MISMATCH, site, "dtype", want, name, f"expected dtype {want}, got {name}")
            )
    if spec.device is not None:
        device = device_name(raw_device)
        if device is not None and not device_matches(device, spec.device):
            findings.append(
                Finding(
                    MISMATCH, site, "device", spec.device, device,
                    f"expected device {spec.device}, got {device}",
                )
            )  # fmt: skip

    pairs = expand(spec, shape)
    if pairs is None:
        rank = len(spec.axes) if spec.variadic is None else f"at least {len(spec.axes) - 1}"
        findings.append(
            Finding(
                MISMATCH, site, "rank", rank, len(shape),
                f"expected rank {rank} for '{spec}', got rank {len(shape)} with shape {shape}",
            )
        )  # fmt: skip
        return findings

    before = dict(bindings)
    bad_axes: list[Finding] = []
    for axis, i, size in pairs:
        if axis.kind == "fixed":
            if size != axis.size:
                bad_axes.append(
                    Finding(
                        MISMATCH, site, f"axis{i}", axis.size, size,
                        f"expected axis {i} of '{spec}' to be {axis.size}, got {size}; shape {shape}",
                    )
                )  # fmt: skip
        elif axis.kind == "expr":
            assert isinstance(size, int)
            pending.append((site, spec, i, axis, size, shape))
        elif axis.kind != "any" and axis.text:
            bound = bindings.setdefault(axis.text, (size, site))
            if bound[0] != size:
                bad_axes.append(
                    Finding(
                        CONFLICT, site, axis.text, bound[0], size,
                        f"axis '{axis.text}' is {size} here but {bound[0]} at {bound[1]}; "
                        f"shape {shape}",
                    )
                )  # fmt: skip
    if bad_axes:
        bad_axes[0].hint = _transpose_hint(spec, shape, before)
    return findings + bad_axes


def settle(pending: list[Pending], bindings: Bindings) -> tuple[list[Finding], list[str]]:
    """Check deferred expressions. Also returns the names that stayed unbound."""
    findings: list[Finding] = []
    unbound: list[str] = []
    sizes = {name: bound[0] for name, bound in bindings.items()}
    for site, spec, i, axis, size, shape in pending:
        missing = sorted(axis.names - sizes.keys())
        if missing:
            unbound.extend(missing)
            continue
        want = evaluate(axis.text, sizes)
        if want != size:
            findings.append(
                Finding(
                    MISMATCH, site, axis.text, want, size,
                    f"expected axis {i} of '{spec}' to be {axis.text} = {want}, got {size}; "
                    f"shape {shape}",
                )
            )  # fmt: skip
    return findings, unbound


def _transpose_hint(spec: Spec, shape: tuple[int, ...], bindings: Bindings) -> str | None:
    if spec.variadic is not None or not 2 <= len(shape) <= 5:
        return None
    for order in permutations(range(len(shape))):
        sizes = {name: bound[0] for name, bound in bindings.items()}
        for axis, i in zip(spec.axes, order):
            if axis.kind == "fixed" and shape[i] != axis.size:
                break
            if axis.kind == "name" and sizes.setdefault(axis.text, shape[i]) != shape[i]:
                break
        else:
            return f"axes in order {order} would fit '{spec}'; they may be transposed"
    return None


def observed_values(
    site: str,
    spec: Spec | None,
    sig: Signature,
    bindings: Bindings,
    varying: Sequence[int] = (),
) -> dict[str, tuple[Any, bool]]:
    """The fields to compare with the baseline, as field -> (value, may it vary).

    A named axis belongs to the site that bound it. Other sites in the same call
    are known to agree, so tracking it there too would only repeat the drift.
    Without a spec, ``varying`` lists the positions of axes that may vary.
    """
    shape, raw_dtype, raw_device = sig
    out: dict[str, tuple[Any, bool]] = {}
    if spec is None:
        out["rank"] = (len(shape), False)
        for i, size in enumerate(shape):
            out[f"axis{i}"] = (int(size), i in varying or i - len(shape) in varying)
    else:
        for axis, _, size in expand(spec, shape) or ():
            if axis.kind == "name" and bindings[axis.text][1] == site:
                out[axis.text] = (size, axis.dynamic)
    out["dtype"] = (dtype_name(raw_dtype), False)
    device = device_name(raw_device)
    if device is not None:
        out["device"] = (device, False)
    return out
