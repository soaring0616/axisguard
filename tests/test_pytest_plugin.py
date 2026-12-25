import json

import pytest

import axisguard

SNAPSHOTS = "axisguard_snapshots.json"

TEST = """
import numpy as np
import axisguard as ag

@ag.guard(x="~b d", returns="b h")
def layer(x, h):
    ag.check(x, "b d")
    return np.zeros((len(x), h), "{dtype}")

def test_layer(axis_guard):
    layer(np.zeros((2, 4), "float32"), {h})

def test_other(axis_guard):
    axis_guard.observe(np.zeros(3), "x")
"""


@pytest.fixture
def run(pytester, monkeypatch):
    """Run pytest on a generated test file in a separate process."""
    # A file rewritten within a second at the same length would run its old bytecode.
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    args = ["-p", "no:cacheprovider"]
    if not pytester._request.config.pluginmanager.has_plugin("axisguard"):
        args += ["-p", "axisguard.pytest_plugin"]

    def go(*extra, body=TEST, h=8, dtype="float32"):
        pytester.makepyfile(body.replace("{h}", str(h)).replace("{dtype}", dtype))
        return pytester.runpytest_subprocess(*args, *extra)

    return go


def test_update_then_compare(run, pytester):
    result = run()
    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(["*no axisguard snapshot*--axisguard-update"])
    assert not (pytester.path / SNAPSHOTS).exists()

    run("--axisguard-update").assert_outcomes(passed=2)
    run().assert_outcomes(passed=2)

    result = run(h=9)
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*layer:return: h was 8, now 9"])
    run(dtype="float64").assert_outcomes(passed=1, failed=1)


def test_snapshots_leave_out_devices_and_line_numbers(run, pytester):
    run("--axisguard-update")
    tests = json.loads((pytester.path / SNAPSHOTS).read_text())["tests"]
    sites = {name: site for test in tests.values() for name, site in test.items()}
    assert sorted(name.rsplit(".", 1)[-1] for name in sites) == ["layer:return", "layer:x", "x"]
    assert all("device" not in site["fields"] for site in sites.values())


def test_partial_update_keeps_other_tests(run, pytester):
    run("--axisguard-update")
    run("--axisguard-update", "-k", "test_layer", h=9).assert_outcomes(passed=1, deselected=1)
    assert len(json.loads((pytester.path / SNAPSHOTS).read_text())["tests"]) == 2
    run(h=9).assert_outcomes(passed=2)


def test_failing_test_is_not_saved(run, pytester):
    body = TEST + "    assert False\n"
    run("--axisguard-update", body=body).assert_outcomes(passed=1, failed=1)
    assert len(json.loads((pytester.path / SNAPSHOTS).read_text())["tests"]) == 1


def test_seeing_nothing_fails(run):
    result = run("--axisguard-update", body="def test_x(axis_guard): pass")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*saw no tensors*"])


def test_tests_without_the_fixture_are_untouched(run, pytester):
    (pytester.path / SNAPSHOTS).write_text("broken")
    run(body="def test_x(): pass").assert_outcomes(passed=1)
    result = run()
    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(["*is not valid JSON*"])


def test_custom_path(run, pytester):
    pytester.makeini("[pytest]\naxisguard_snapshots = snaps/axes.json")
    run("--axisguard-update").assert_outcomes(passed=2)
    assert (pytester.path / "snaps/axes.json").exists()


def test_xdist(run, pytester):
    pytest.importorskip("xdist")
    run("--axisguard-update", "-n2").assert_outcomes(passed=2)
    assert len(json.loads((pytester.path / SNAPSHOTS).read_text())["tests"]) == 2
    run("-n2", h=9).assert_outcomes(passed=1, failed=1)


def test_default_guard_is_restored():
    guard = axisguard.default
    state = {k: v for k, v in vars(guard).items() if k != "_lock"}
    guard.configure(every=7)
    try:
        with guard._fresh():
            assert guard.every == 1
            guard.observe(FakeTensor(), "s")
        assert guard.every == 7
        assert guard._sites is state["_sites"] and "s" not in guard._sites
    finally:
        guard.configure(every=state["every"])


class FakeTensor:
    shape = (1,)
    dtype = "float32"
