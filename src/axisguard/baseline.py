"""Per-site memory of what tensors looked like, and drift against it."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .report import DRIFT, Finding

VERSION = 1
MAX_SEEN = 16

Shape = tuple[int, ...]


@dataclass
class Field:
    """One property of a site: its rank, dtype, device, or the size of an axis."""

    expect: Any
    stable: bool = True
    seen: list[Any] = field(default_factory=list)

    def see(self, value: Any) -> None:
        if value not in self.seen and len(self.seen) < MAX_SEEN:
            self.seen.append(value)


@dataclass
class Site:
    calls: int = 0
    learning: int = 1
    shape: Shape | None = None
    fields: dict[str, Field] = field(default_factory=dict)

    def observe(
        self, name: str, shape: Shape, values: Mapping[str, tuple[Any, bool]]
    ) -> list[Finding]:
        """Record one observation; ``values`` maps a field to (value, may it vary).

        While learning, a field that changes is marked as varying. Afterwards a
        change in a field that had stayed constant is drift. The baseline does
        not move when that happens, so a later return to normal is not drift.
        """
        learning = self.learning > 0
        if learning:
            self.learning -= 1
            if self.shape is None:
                self.shape = shape
        findings: list[Finding] = []
        rank_changed = False
        for key, (value, dynamic) in values.items():
            known = self.fields.get(key)
            if known is None:
                if rank_changed:
                    continue
                known = self.fields[key] = Field(value)
            if dynamic:
                known.stable = False
            differs = value != known.expect
            if differs and learning:
                known.stable = False
            if differs and key == "rank":
                rank_changed = True
            elif rank_changed and key.startswith("axis"):
                continue  # axis positions mean nothing across ranks
            known.see(value)
            if differs and known.stable:
                findings.append(
                    Finding(
                        DRIFT, name, key, known.expect, value,
                        f"{key} was {known.expect}, now {value}; shape {shape}",
                        permutation_hint(self.shape, shape) if key not in ("dtype", "device") else None,
                    )
                )  # fmt: skip
        return findings


def permutation_hint(before: Shape | None, now: Shape) -> str | None:
    if before is None or before == now or sorted(before) != sorted(now):
        return None
    return f"{now} is a reordering of the baseline {before}; axes may be transposed"


def dump(sites: Mapping[str, Site]) -> dict[str, Any]:
    return {
        "version": VERSION,
        "sites": {
            name: {
                "calls": site.calls,
                "shape": None if site.shape is None else list(site.shape),
                "fields": {
                    key: {"expect": f.expect, "stable": f.stable, "seen": f.seen}
                    for key, f in site.fields.items()
                },
            }
            for name, site in sorted(sites.items())
        },
    }


def parse(data: Any) -> dict[str, Site]:
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise ValueError(f"not an axisguard baseline (expected version {VERSION})")
    try:
        return {
            name: Site(
                calls=raw["calls"],
                learning=0,
                shape=None if raw["shape"] is None else tuple(raw["shape"]),
                fields={
                    key: Field(f["expect"], f["stable"], list(f["seen"]))
                    for key, f in raw["fields"].items()
                },
            )
            for name, raw in data["sites"].items()
        }
    except (KeyError, TypeError, AttributeError) as err:
        raise ValueError(f"malformed axisguard baseline: {err!r}") from err


def read(path: str) -> dict[str, Site]:
    with open(path, encoding="utf-8") as fh:
        return parse(json.load(fh))


def diff(old: Mapping[str, Site], new: Mapping[str, Site]) -> list[Finding]:
    """Drift of ``new`` against ``old``, including sites that came or went."""
    findings: list[Finding] = []
    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            findings.append(Finding(DRIFT, name, "site", "present", "missing", "site is gone"))
            continue
        if name not in old:
            findings.append(Finding(DRIFT, name, "site", "missing", "present", "site is new"))
            continue
        before, after = old[name], new[name]
        ranks = after.fields.get("rank")
        same_rank = (
            ranks is None
            or "rank" not in before.fields
            or (ranks.seen == before.fields["rank"].seen)
        )
        for key, was in before.fields.items():
            now = after.fields.get(key)
            if now is None or not was.stable or (key.startswith("axis") and not same_rank):
                continue
            if len(was.seen) >= MAX_SEEN:
                continue  # the list is cut off, so a value missing from it proves nothing
            changed = [v for v in now.seen if v not in was.seen]
            if changed:
                shown = changed[0] if len(changed) == 1 else changed
                findings.append(
                    Finding(
                        DRIFT, name, key, was.expect, shown,
                        f"{key} was {was.expect}, now {shown}",
                        permutation_hint(before.shape, after.shape) if after.shape else None,
                    )
                )  # fmt: skip
    return findings
