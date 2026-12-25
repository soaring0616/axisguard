"""The shape mini-language.

"b t 768"      two named axes and one fixed size
"~b t d"       ``b`` is expected to vary between calls, so it never drifts;
                   in ``@guard`` this covers ``b`` in the whole function
"_ d"          ``_`` accepts any size
"... d"        any number of leading axes
"*batch d"     the same, but the leading sizes are bound to ``batch``
"b h*w d//2"   arithmetic on named axes (no spaces inside an expression)
"?b t"         a leading ``?`` lets the value be ``None``
""             a scalar (rank 0)
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Union

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_RESERVED = {"rank", "dtype", "device", "site"}  # baseline fields of the same name

Size = Union[int, tuple[int, ...]]


class SpecError(ValueError):
    """The spec itself is wrong, as opposed to the tensor it describes."""


@dataclass(frozen=True)
class Axis:
    """One token. ``kind`` is fixed, name, any, expr or variadic."""

    kind: str
    text: str
    size: int = 0
    dynamic: bool = False
    names: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Spec:
    text: str
    axes: tuple[Axis, ...]
    dtype: tuple[str, ...] | None = None
    device: str | None = None
    optional: bool = False

    @property
    def variadic(self) -> int | None:
        """Index of the variadic token, if there is one."""
        for i, axis in enumerate(self.axes):
            if axis.kind == "variadic":
                return i
        return None

    @property
    def binds(self) -> frozenset[str]:
        """Names this spec gives a size to."""
        return frozenset(a.text for a in self.axes if a.kind in ("name", "variadic") and a.text)

    @property
    def needs(self) -> frozenset[str]:
        """Names used in expressions."""
        out: frozenset[str] = frozenset()
        for axis in self.axes:
            if axis.kind == "expr":
                out |= axis.names
        return out

    def __str__(self) -> str:
        return self.text


def spec(
    text: str,
    *,
    dtype: None | str | tuple[str, ...] = None,
    device: str | None = None,
) -> Spec:
    """Build a :class:`Spec`.

    ``dtype`` is an exact name ("float32"), a family ("float", "int", "uint",
    "bool", "complex"), or a tuple of either. ``device`` is "cuda" for any
    CUDA device or "cuda:1" for one of them.
    """
    if isinstance(dtype, str):
        dtype = (dtype,)
    return _parse(text, dtype, device)


@lru_cache(maxsize=1024)
def _parse(text: str, dtype: tuple[str, ...] | None, device: str | None) -> Spec:
    if not isinstance(text, str):
        raise SpecError(f"spec must be a string, got {type(text).__name__}")
    body = text.strip()
    optional = body.startswith("?")
    axes = tuple(_token(tok, text) for tok in body[1 if optional else 0 :].split())
    if sum(a.kind == "variadic" for a in axes) > 1:
        raise SpecError(f"{text!r}: only one '...' or '*name' is allowed")
    return Spec(text, axes, dtype, device, optional)


def _token(tok: str, text: str) -> Axis:
    if tok.lstrip("~*") in _RESERVED:
        raise SpecError(f"{text!r}: {tok.lstrip('~*')!r} is reserved and cannot name an axis")
    if tok == "...":
        return Axis("variadic", "", dynamic=True)
    if tok == "_":
        return Axis("any", "_", dynamic=True)
    if re.fullmatch(r"[0-9]+", tok):
        return Axis("fixed", tok, size=int(tok))
    if _NAME.match(tok):
        return Axis("name", tok)
    if tok[0] == "~" and _NAME.match(tok[1:]):
        return Axis("name", tok[1:], dynamic=True)
    if tok[0] == "*" and _NAME.match(tok[1:]):
        return Axis("variadic", tok[1:], dynamic=True)
    return Axis("expr", tok, dynamic=True, names=_expr_names(tok, text))


def _expr_names(tok: str, text: str) -> frozenset[str]:
    try:
        tree = ast.parse(tok, mode="eval")
    except SyntaxError:
        raise SpecError(f"{text!r}: cannot parse axis {tok!r}") from None
    names = set()
    allowed = (
        ast.Expression, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Load,
    )  # fmt: skip
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            pass
        elif not isinstance(node, allowed):
            raise SpecError(f"{text!r}: axis {tok!r} may only use names, integers and + - * // %")
    return frozenset(names)


def evaluate(expr: str, sizes: Mapping[str, Size]) -> int:
    """Evaluate an expression that ``_expr_names`` has already accepted."""

    def go(node: ast.AST) -> int:
        if isinstance(node, ast.Constant):
            return int(node.value)  # type: ignore[arg-type]
        if isinstance(node, ast.Name):
            value = sizes[node.id]
            if isinstance(value, tuple):
                raise SpecError(f"{expr!r}: '*{node.id}' is several axes, not a number")
            return value
        assert isinstance(node, ast.BinOp)
        left, right = go(node.left), go(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise SpecError(f"{expr!r}: division by zero")
        return left // right if isinstance(node.op, ast.FloorDiv) else left % right

    return go(_tree(expr))


@lru_cache(maxsize=1024)
def _tree(expr: str) -> ast.AST:
    return ast.parse(expr, mode="eval").body


Bindings = dict[str, tuple[Size, str]]
"""Axis name -> (size, where it was bound)."""
