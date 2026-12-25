"""Duck-typed access to tensors, so that no array library is imported here."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

Signature = tuple[Any, Any, Any]
"""(shape, dtype, device), raw and hashable: this is the cache key on the hot path."""

_FAMILIES = {
    "float": re.compile(r"b?float\d"),
    "int": re.compile(r"int\d"),
    "uint": re.compile(r"uint\d"),
    "complex": re.compile(r"complex\d"),
}


def is_tensor(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype")


def signature(x: Any) -> Signature:
    device = getattr(x, "device", None)
    if callable(device):  # a method in some libraries
        device = None
    if device is None and type(x).__module__ == "numpy":  # NumPy 1 arrays have no device
        device = "cpu"
    return tuple(x.shape), x.dtype, device


def dtype_name(dtype: Any) -> str:
    """'torch.float32' and numpy's dtype('float32') both become 'float32'."""
    return str(dtype).rsplit(".", 1)[-1]


def device_name(device: Any) -> str | None:
    """None means unknown, as for a JAX tracer inside ``jit``."""
    if device is None:
        return None
    several = getattr(device, "device_set", None)  # a sharded JAX array
    return ",".join(sorted(map(str, several))) if several else str(device)


def dtype_matches(name: str, wanted: tuple[str, ...]) -> bool:
    for want in wanted:
        family = _FAMILIES.get(want)
        if name == want or (family is not None and family.match(name)):
            return True
    return False


def device_matches(name: str, want: str) -> bool:
    return all(part == want or part.startswith(want + ":") for part in name.split(","))


def leaves(x: Any, path: str = "", depth: int = 4) -> Iterator[tuple[str, Any]]:
    """Every tensor inside nested tuples, lists and dicts, with its path."""
    if is_tensor(x):
        yield path, x
    elif depth and isinstance(x, Mapping):
        for key, value in x.items():
            yield from leaves(value, f"{path}[{key!r}]", depth - 1)
    elif depth and isinstance(x, (tuple, list)):
        for i, value in enumerate(x):
            yield from leaves(value, f"{path}[{i}]", depth - 1)
