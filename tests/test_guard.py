import asyncio
import pickle
import threading
import warnings
from typing import Annotated

import numpy as np
import pytest

import axisguard
from axisguard import AxisError, AxisWarning, Guard, SpecError, spec


def z(*shape, dtype="float32"):
    return np.zeros(shape, dtype=dtype)


@pytest.fixture
def g():
    return Guard(on_drift="record")


def kinds(guard):
    return [f.kind for f in guard.report().findings]


# -- mismatch and conflict -------------------------------------------------


def test_valid_call_passes_value_through(g):
    @g.guard(x="b t 4", returns="b t")
    def f(x):
        return x.sum(-1)

    assert f(z(2, 3, 4)).shape == (2, 3)
    assert f(x=z(2, 3, 4)).shape == (2, 3)
    assert g.report().ok


@pytest.mark.parametrize("shape,field", [((2, 3, 5), "axis2"), ((2, 3), "rank")])
def test_mismatch(g, shape, field):
    f = g.guard(x="b t 4")(lambda x: x)
    for _ in range(2):  # a failure must never be cached as clean
        with pytest.raises(AxisError) as err:
            f(z(*shape))
        assert (err.value.findings[0].kind, err.value.findings[0].field) == ("mismatch", field)


def test_conflict_between_arguments(g):
    f = g.guard(q="b t d", k="b s d")(lambda q, k: None)
    f(z(2, 3, 8), z(2, 5, 8))
    with pytest.raises(AxisError, match="axis 'd' is 9 here but 8 at .*:q"):
        f(z(2, 3, 8), z(2, 5, 9))
    assert kinds(g) == ["conflict"]


def test_conflict_with_return_after_cached_success(g):
    outs = [z(2, 8), z(2, 8), z(3, 8)]
    f = g.guard(x="b d", returns="b d")(lambda x: outs.pop(0))
    f(z(2, 8))
    f(z(2, 8))
    with pytest.raises(AxisError, match="axis 'b' is 3"):
        f(z(2, 8))


def test_repeated_name_in_one_spec(g):
    f = g.guard(x="n n")(lambda x: None)
    f(z(3, 3))
    with pytest.raises(AxisError):
        f(z(3, 4))


def test_variadic(g):
    f = g.guard(x="*batch d", y="*batch", z="... d")(lambda x, y, z: None)
    f(z(2, 3, 8), z(2, 3), z(8))
    with pytest.raises(AxisError, match="batch"):
        f(z(2, 3, 8), z(2, 4), z(8))


def test_expression_may_use_a_later_argument(g):
    f = g.guard(flat="b h*w", img="b h w")(lambda flat, img: None)
    f(z(2, 12), z(2, 3, 4))
    with pytest.raises(AxisError, match=r"h\*w = 12, got 13"):
        f(z(2, 13), z(2, 3, 4))


def test_transpose_hint(g):
    f = g.guard(x="b t 768")(lambda x: None)
    with pytest.raises(AxisError, match=r"axes in order \(0, 2, 1\) would fit"):
        f(z(2, 768, 5))


def test_dtype_and_device(g):
    g.check(z(2), spec("n", dtype="float"))
    g.check(z(2), spec("n", dtype=("int", "float32")))
    with pytest.raises(AxisError, match="expected dtype float, got int64"):
        g.check(z(2, dtype="int64"), spec("n", dtype="float"))
    with pytest.raises(AxisError, match="expected device cuda"):
        g.check(z(2), spec("n", device="cuda"))


def test_optional_none_and_non_tensor(g):
    f = g.guard(x="b d", mask="?b")(lambda x, mask=None: None)
    f(z(2, 3))
    f(z(2, 3), None)
    f(z(2, 3), mask=z(2))
    with pytest.raises(AxisError):
        f(z(2, 3), z(4))
    with pytest.raises(AxisError, match="expected a tensor, got NoneType"):
        f(None)


def test_nested_structures(g):
    f = g.guard(batch={"ids": "b t"}, returns=("b t d", None))(lambda batch, out: out)
    f({"ids": z(2, 3), "extra": 1}, (z(2, 3, 4), "anything"))
    with pytest.raises(AxisError, match="no key 'ids'"):
        f({}, None)
    with pytest.raises(AxisError, match=r"return\[0\]"):
        f({"ids": z(2, 3)}, (z(2, 9, 4), None))
    with pytest.raises(AxisError, match="sequence of 2, got tuple of 1"):
        f({"ids": z(2, 3)}, (z(2, 3, 4),))


def test_annotations(g):
    @g.guard
    def f(
        x: Annotated[np.ndarray, "b d"], m: Annotated[np.ndarray, "b"] | None = None
    ) -> Annotated[np.ndarray, "b"]:
        return x[:, 0]

    f(z(2, 3))
    f(z(2, 3), None)
    with pytest.raises(AxisError):
        f(z(2, 3), z(3))


def test_bad_decorations(g):
    with pytest.raises(SpecError, match="nothing to guard"):
        g.guard(lambda x: x)
    with pytest.raises(SpecError, match="no parameter 'y'"):
        g.guard(y="b")(lambda x: x)
    with pytest.raises(SpecError, match="no spec binds the axes h"):
        g.guard(x="b h*2")(lambda x: x)
    with pytest.raises(SpecError, match="variadic parameter"):
        g.guard(xs="b")(lambda *xs: xs)

    def gen(x):
        yield x

    with pytest.raises(TypeError):
        g.guard(x="b")(gen)


# -- inline checks and scopes ----------------------------------------------


def test_check_shares_names_with_the_function(g):
    @g.guard(x="b d", returns="b h")
    def f(x, hidden, out):
        g.check(hidden, "b h", name="hidden")
        return out

    f(z(2, 3), z(2, 7), z(2, 7))
    f(z(2, 3), z(2, 7), z(2, 7))
    with pytest.raises(AxisError):
        f(z(2, 3), z(9, 7), z(2, 7))
    with pytest.raises(AxisError, match="axis 'h' is 8 here but 7 at hidden"):
        f(z(2, 3), z(2, 7), z(2, 8))


def test_scope(g):
    g.check(z(2), "b")
    g.check(z(3), "b")  # separate checks share nothing
    with g.scope(d=4):
        g.check(z(2, 4), "b d")
        with pytest.raises(AxisError):
            g.check(z(3), "b")
        with pytest.raises(AxisError):
            g.check(z(5), "d")
    with pytest.raises(SpecError, match="unbound"):
        g.check(z(4), "d*2")


def test_check_default_name_is_the_caller(g):
    with pytest.raises(AxisError, match=r"test_guard\.py:\d+"):
        g.check(z(2), "3")


def test_async(g):
    @g.guard(x="b", returns="b")
    async def f(x, out):
        await asyncio.sleep(0)
        g.check(x, "b", name="inner")
        return out

    async def main():
        await asyncio.gather(f(z(2), z(2)), f(z(3), z(3)))
        with pytest.raises(AxisError):
            await f(z(2), z(3))

    asyncio.run(main())


# -- drift -----------------------------------------------------------------


def test_observe_drift_once_per_field_with_count(g):
    x = z(2, 3)
    assert g.observe(x, "s") is x
    for _ in range(3):
        g.observe(z(2, 4), "s")
    g.observe(x, "s")
    (finding,) = g.report().findings
    assert (finding.field, finding.expected, finding.observed) == ("axis1", 3, 4)
    assert finding.count == 3
    assert g.report().calls == 5


def test_drift_in_dtype_and_rank(g):
    g.observe(z(2, 3), "s")
    g.observe(z(2, 3, dtype="float64"), "s")
    g.observe(z(6), "s")
    assert [f.field for f in g.report().findings] == ["dtype", "rank"]


def test_drift_permutation_hint(g):
    g.observe(z(2, 3), "s")
    g.observe(z(3, 2), "s")
    assert "transposed" in g.report().findings[0].hint


def test_named_axes_drift_and_tilde_does_not(g):
    f = g.guard(x="~b d")(lambda x: None)
    f(z(2, 8))
    f(z(3, 8))
    assert g.report().ok
    f(z(2, 9))
    assert [f.field for f in g.report().findings] == ["d"]


def test_an_axis_drifts_once_per_call_and_tilde_covers_the_function(g):
    @g.guard(q="~b t d", k="b s d", returns="b t d")
    def f(q, k):
        g.check(q, "b t d", name="inner")
        return q

    f(z(2, 5, 8), z(2, 7, 8))
    f(z(4, 6, 8), z(4, 7, 8))
    (finding,) = g.report().findings
    assert finding.site.endswith(":q") and finding.field == "t"


def test_warmup_learns_varying_axes():
    g = Guard(on_drift="raise", warmup=3)
    for n in (1, 2, 3, 9):
        g.observe(z(n, 8), "s")
    for _ in range(2):  # the baseline does not move, so this raises each time
        with pytest.raises(AxisError):
            g.observe(z(1, 7), "s")


def test_invalid_tensors_do_not_enter_the_baseline(g):
    f = g.guard(x="b 4")(lambda x: None)
    with pytest.raises(AxisError):
        f(z(7, 5))
    f(z(2, 4))
    f(z(2, 4))
    assert kinds(g) == ["mismatch"]


# -- actions and configuration ---------------------------------------------


def test_warn_once_and_points_at_the_caller():
    g = Guard(on_mismatch="warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            g.check(z(2), "3", name="s")
    (one,) = caught
    assert one.category is AxisWarning and one.filename == __file__
    assert g.report().findings[0].count == 3


def test_log_and_callable_actions(caplog):
    got = []
    g = Guard(on_mismatch=got.append, on_drift="log")
    g.check(z(2), "3", name="s")
    g.check(z(2), "3", name="s")
    assert len(got) == 2
    g.observe(z(2), "o")
    g.observe(z(3), "o")
    g.observe(z(3), "o")
    assert len(caplog.records) == 1


def test_every_samples_calls():
    g = Guard(every=3)
    f = g.guard(x="4")(lambda x: None)
    f(z(4))
    f(z(5))
    f(z(5))
    with pytest.raises(AxisError):
        f(z(5))


def test_disabled_and_reset(g):
    with g.disabled():
        g.check(z(2), "3")
    with pytest.raises(AxisError):
        g.check(z(2), "3")
    g.reset()
    assert g.report().ok and g.report().sites == 0


def test_bad_configuration():
    for bad in ({"on_drift": "explode"}, {"warmup": 0}, {"every": 0}):
        with pytest.raises(ValueError):
            Guard(**bad)


def test_report_and_error_round_trip(g):
    with pytest.raises(AxisError) as err:
        g.check(z(2), "3", name="s")
    assert pickle.loads(pickle.dumps(err.value)).findings == err.value.findings
    assert '"mismatch"' in g.report().to_json()
    assert "1 finding(s)" in str(g.report())


def test_threads(g):
    f = g.guard(x="b d", returns="b d")(lambda x: x)
    errors = []

    def work(n):
        try:
            for i in range(300):
                f(z(n, i % 7 + 1))
                g.observe(z(n, i % 5), f"site{i % 11}")
        except Exception as err:
            errors.append(err)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(1, 7)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_environment(monkeypatch):

    monkeypatch.setenv("AXISGUARD", "off")
    assert not axisguard._from_env().enabled
    monkeypatch.setenv("AXISGUARD", "log")
    monkeypatch.setenv("AXISGUARD_DRIFT", "raise")
    guard = axisguard._from_env()
    assert (guard.on_mismatch, guard.on_drift) == ("log", "raise")


def test_sampling_covers_inline_checks_as_a_whole():
    g = Guard(on_drift="record", every=2)
    checked = []

    @g.guard(x="n d")
    def inner(x):
        g.check(x, "n d", name=f"inner{len(x)}")
        g.check(z(2 * len(x)), "n*2", name="double")  # needs n from the signature
        checked.append(len(x))

    @g.guard(x="n d")
    def outer(x):
        inner(z(7, 3))
        inner(z(8, 3))  # not sampled; must not see outer's n

    for _ in range(4):
        outer(z(2, 3))
    assert len(checked) == 8
    assert g.report().ok
    assert g._sites["inner7"].calls == 4 and "inner8" not in g._sites


def test_sampling_in_async_functions_and_scopes():
    g = Guard(every=2)

    @g.guard(x="n")
    async def f(x):
        g.check(z(5), "n", name="i")  # wrong whenever it is checked

    with pytest.raises(AxisError):
        asyncio.run(f(z(3)))
    asyncio.run(f(z(3)))

    failures = 0
    for _ in range(4):
        with g.scope(n=3):
            try:
                g.check(z(5), "n", name="s")
            except AxisError:
                failures += 1
    assert failures == 2


def test_sizes(g):
    assert axisguard.sizes(z(2, 3, 4), "~b t 4") == {"b": 2, "t": 3}
    assert axisguard.sizes(z(2, 3, 4), "*batch d") == {"batch": (2, 3), "d": 4}
    with g.scope(b=9), axisguard.disabled():  # settings and scopes do not matter
        assert axisguard.sizes(z(2, 4), "b b*2") == {"b": 2}
    with pytest.raises(AxisError, match="rank"):
        axisguard.sizes(z(2), "b t")
    with pytest.raises(SpecError, match="unbound"):
        axisguard.sizes(z(2), "b*2")
    with pytest.raises(TypeError):
        axisguard.sizes([1], "b")
