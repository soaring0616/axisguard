"""Snapshot testing for tensor boundaries.

A test that takes the ``axis_guard`` fixture records every tensor the default
guard sees. ``pytest --axisguard-update`` saves that; later runs fail when a
shape or dtype differs from what was saved.
"""

from __future__ import annotations

import json
import re
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest

from . import baseline
from .guard import Guard

VERSION = 1
_guard_key = pytest.StashKey[Guard]()
_store_key = pytest.StashKey["Store"]()
# check() without a name is known by its line, which moves with every edit.
_LINE_SITE = re.compile(r"\.py:\d+\Z")


class Store:
    """The snapshot file: test id -> the sites that test saw."""

    def __init__(self, path: Path, update: bool) -> None:
        self.path = path
        self.update = update
        self.fresh: dict[str, Any] = {}
        self._saved: dict[str, Any] | None = None

    @property
    def saved(self) -> dict[str, Any]:
        if self._saved is None:
            self._saved = self._read()
        return self._saved

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError as err:
            raise ValueError(f"{self.path} is not valid JSON: {err}") from err
        if not isinstance(data, dict) or data.get("version") != VERSION or "tests" not in data:
            raise ValueError(f"{self.path} is not an axisguard snapshot file")
        return dict(data["tests"])

    def write(self) -> None:
        tests = {**self.saved, **self.fresh}
        text = json.dumps({"version": VERSION, "tests": tests}, indent=2, sort_keys=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(text + "\n", encoding="utf-8")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("axisguard").addoption(
        "--axisguard-update",
        action="store_true",
        help="save what axis_guard tests see as their new snapshots",
    )
    parser.addini(
        "axisguard_snapshots",
        "snapshot file for the axis_guard fixture, relative to the root directory",
        default="axisguard_snapshots.json",
    )


def pytest_configure(config: pytest.Config) -> None:
    path = config.rootpath / config.getini("axisguard_snapshots")
    config.stash[_store_key] = Store(path, config.getoption("axisguard_update"))


@pytest.fixture
def axis_guard(request: pytest.FixtureRequest) -> Iterator[Guard]:
    """The default guard, emptied for this test and compared with its snapshot."""
    from . import default

    with default._fresh():
        request.node.stash[_guard_key] = default
        yield default


@pytest.hookimpl(hookwrapper=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> Generator[None, Any, None]:
    outcome = yield
    guard = pyfuncitem.stash.get(_guard_key, None)
    if guard is None or outcome.excinfo is not None:
        return
    try:
        problem = _compare(pyfuncitem.config.stash[_store_key], pyfuncitem.nodeid, guard)
    except ValueError as err:  # an unreadable snapshot file
        problem = str(err)
    if problem:
        outcome.force_exception(pytest.fail.Exception(problem, pytrace=False))


def _compare(store: Store, test: str, guard: Guard) -> str | None:
    """Save or check one test's snapshot. Returns what is wrong, if anything."""
    sites = _snapshot(guard)
    if not sites:
        return (
            "axis_guard saw no tensors. Use its observe(), watch() or check(name=...), or call "
            "code decorated with axisguard.guard."
        )
    if store.update:
        store.fresh[test] = sites
        return None
    if test not in store.saved:
        return f"no axisguard snapshot in {store.path.name}; run pytest --axisguard-update"
    drifts = baseline.diff(_sites(store.saved[test]), _sites(sites))
    if not drifts:
        return None
    lines = "\n".join(f"  {finding}" for finding in drifts)
    return (
        f"tensors differ from {store.path.name}:\n{lines}\n"
        "If this is intended, run pytest --axisguard-update"
    )


def _snapshot(guard: Guard) -> dict[str, Any]:
    with guard._lock:
        sites: dict[str, Any] = baseline.dump(guard._sites)["sites"]
    for site in sites.values():
        site["fields"].pop("device", None)  # snapshots must hold on machines without a GPU
    return {name: site for name, site in sites.items() if not _LINE_SITE.search(name)}


def _sites(raw: Any) -> dict[str, baseline.Site]:
    return baseline.parse({"version": baseline.VERSION, "sites": raw})


# Under pytest-xdist the workers run the tests and the controller writes the file.


def pytest_sessionfinish(session: pytest.Session) -> None:
    store = session.config.stash[_store_key]
    if not store.fresh:
        return
    worker = getattr(session.config, "workeroutput", None)
    if worker is not None:
        worker["axisguard"] = json.dumps(store.fresh)
    else:
        store.write()


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any) -> None:
    sent = getattr(node, "workeroutput", {}).get("axisguard")
    if sent:
        node.config.stash[_store_key].fresh.update(json.loads(sent))
