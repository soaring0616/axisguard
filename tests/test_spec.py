import pytest

from axisguard import SpecError, spec
from axisguard.spec import evaluate


def test_tokens():
    parsed = spec("?~b t _ 768 h*w")
    assert parsed.optional
    assert [a.kind for a in parsed.axes] == ["name", "name", "any", "fixed", "expr"]
    assert parsed.axes[0].dynamic and not parsed.axes[1].dynamic
    assert parsed.needs == {"h", "w"}
    assert parsed.binds == {"b", "t"}


def test_empty_spec_is_a_scalar():
    assert spec("").axes == ()


@pytest.mark.parametrize(
    "bad", ["... *b", "b (", "f(x)", "a.b", "-1", "1.5", "2**9", "*", "dtype", "~rank"]
)
def test_bad_specs(bad):
    with pytest.raises(SpecError):
        spec(bad)


@pytest.mark.parametrize(
    "expr,want", [("h*w", 12), ("h+w-1", 6), ("w//2", 2), ("w%3", 1), ("2*(h+1)", 8)]
)
def test_evaluate(expr, want):
    assert evaluate(expr, {"h": 3, "w": 4}) == want


def test_evaluate_errors():
    with pytest.raises(SpecError):
        evaluate("a//b", {"a": 1, "b": 0})
    with pytest.raises(SpecError):
        evaluate("a*2", {"a": (1, 2)})
