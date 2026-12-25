"""What the guard found, and the exceptions and warnings that carry it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

DRIFT = "drift"
MISMATCH = "mismatch"
CONFLICT = "conflict"
NUMERIC = "numeric"


@dataclass
class Finding:
    """One problem at one site. ``count`` grows when the same problem repeats."""

    kind: str
    site: str
    field: str
    expected: Any
    observed: Any
    message: str
    hint: str | None = None
    count: int = 1

    @property
    def key(self) -> tuple[str, str, str]:
        return self.site, self.kind, self.field

    def __str__(self) -> str:
        text = f"[{self.kind}] {self.site}: {self.message}"
        if self.hint:
            text += f" (hint: {self.hint})"
        if self.count > 1:
            text += f" [x{self.count}]"
        return text


class AxisError(ValueError):
    """Raised when the action for a finding is "raise"."""

    def __init__(self, findings: Sequence[Finding]) -> None:
        self.findings = list(findings)
        super().__init__("\n".join(str(f) for f in self.findings))

    def __reduce__(self) -> Any:
        return type(self), (self.findings,)


class AxisWarning(UserWarning):
    """Issued when the action for a finding is "warn"."""


@dataclass
class Report:
    findings: list[Finding]
    sites: int
    calls: int

    @property
    def ok(self) -> bool:
        return not self.findings

    def of(self, kind: str) -> list[Finding]:
        return [f for f in self.findings if f.kind == kind]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sites": self.sites,
            "calls": self.calls,
            "findings": [asdict(f) for f in self.findings],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def __str__(self) -> str:
        head = f"axisguard: {len(self.findings)} finding(s), {self.sites} site(s), {self.calls} observation(s)"
        return "\n".join([head, *(f"  {f}" for f in self.findings)])
