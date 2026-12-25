import json

import numpy as np
import pytest

from axisguard import Guard
from axisguard.cli import main


def saved(path, *shapes, dtype="float32", site="s", warmup=1):
    g = Guard(on_drift="record", warmup=warmup)
    for shape in shapes:
        g.observe(np.zeros(shape, dtype), site)
    g.save(path)
    return str(path)


def test_load_catches_drift_on_the_first_call(tmp_path):
    path = saved(tmp_path / "a.json", (2, 3))
    g = Guard(on_drift="record", warmup=50)
    g.load(path)
    g.observe(np.zeros((2, 4), "float32"), "s")
    assert [f.field for f in g.report().findings] == ["axis1"]


def test_cli_diff(tmp_path, capsys):
    a = saved(tmp_path / "a.json", (2, 3))
    b = saved(tmp_path / "b.json", (2, 4), dtype="float64")
    assert main(["diff", a, a]) == 0
    capsys.readouterr()
    assert main(["diff", a, b, "--json"]) == 1
    assert {f["field"] for f in json.loads(capsys.readouterr().out)} == {"axis1", "dtype"}


def test_cli_diff_rank_and_sites(tmp_path, capsys):
    a = saved(tmp_path / "a.json", (2, 3))
    b = saved(tmp_path / "b.json", (6,))
    c = saved(tmp_path / "c.json", (2, 3), site="other")
    assert main(["diff", a, b]) == 1
    assert "rank was 2, now 1" in capsys.readouterr().out
    assert main(["diff", a, c]) == 1
    out = capsys.readouterr().out
    assert "site is gone" in out and "site is new" in out


def test_diff_ignores_axes_that_varied(tmp_path):
    a = saved(tmp_path / "a.json", (1, 8), (2, 8), warmup=2)
    b = saved(tmp_path / "b.json", (5, 8))
    assert main(["diff", a, b]) == 0


def test_diff_with_itself_is_clean_even_after_drift(tmp_path):
    a = saved(tmp_path / "a.json", (2, 8), (3, 8), (6,))
    assert main(["diff", a, a]) == 0


def test_cli_show_and_errors(tmp_path, capsys):
    a = saved(tmp_path / "a.json", (1, 8), (2, 8), warmup=2)
    assert main(["show", a]) == 0
    assert "varies: 1, 2" in capsys.readouterr().out
    bad = tmp_path / "bad.json"
    for text in ("{}", "nope", '{"version": 1, "sites": {"s": {}}}'):
        bad.write_text(text)
        assert main(["show", str(bad)]) == 2
    assert main(["show", str(tmp_path / "missing")]) == 2


def test_bad_baseline_leaves_the_current_one(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    g = Guard()
    g.observe(np.zeros(2), "s")
    with pytest.raises(ValueError):
        g.load(bad)
    assert g.report().sites == 1
