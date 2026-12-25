import math
import warnings

import numpy as np
import pytest

from axisguard import AxisError, AxisWarning, Guard

RNG = np.random.default_rng(0)


def _numpy():
    return np.asarray, np.linalg


def _torch():
    torch = pytest.importorskip("torch")
    return torch.tensor, torch.linalg


def _jax():
    jax = pytest.importorskip("jax")
    return jax.numpy.asarray, jax.numpy.linalg


@pytest.fixture(params=[_numpy, _torch, _jax], ids=["numpy", "torch", "jax"])
def lib(request):
    return request.param()


@pytest.fixture
def g():
    return Guard(on_numeric="raise", on_drift="record")


def normal(*shape):
    return RNG.standard_normal(shape).astype("float32")


def fields(err):
    return {f.field for f in err.value.findings}


@pytest.mark.parametrize("shape", [(30, 20), (20, 300), (4, 30, 20)])
def test_svd(g, lib, shape):
    array, linalg = lib
    a = array(normal(*shape))
    u, s, vh = linalg.svd(a, full_matrices=False)
    assert g.check_svd(a, u, s, vh)["error"] < 1e-5
    full = linalg.svd(a, full_matrices=True)
    g.check_svd(a, *full)


def test_truncated_svd(g, lib):
    array, linalg = lib
    a = array(normal(60, 40))
    u, s, vh = linalg.svd(a, full_matrices=False)
    k = 10
    kept = (u[:, :k], s[:k], vh[:k])
    want = math.sqrt(float((s[k:] ** 2).sum() / (s**2).sum()))
    # Dropping singular values is not an error by itself.
    assert g.check_svd(a, *kept, probes=0)["error"] == pytest.approx(want, rel=1e-4)
    assert g.check_svd(a, *kept)["error"] == pytest.approx(want, rel=0.2)
    with pytest.raises(AxisError) as err:
        g.check_svd(a, *kept, max_error=want / 2)
    assert fields(err) == {"error"}
    with pytest.raises(AxisError) as err:  # wrong values, whatever the rank
        g.check_svd(a, u[:, :k], s[:k] * 0.9, vh[:k])
    assert fields(err) == {"residual"}
    with pytest.raises(AxisError) as err:
        g.check_svd(a, u[:, :k] * 1.01, s[:k], vh[:k])
    assert "orthogonality U" in fields(err)


def test_complex_svd(g, lib):
    array, linalg = lib
    a = array(normal(20, 12) + 1j * normal(20, 12))
    g.check_svd(a, *linalg.svd(a, full_matrices=False))


def test_scale_does_not_matter(g, lib):
    array, linalg = lib
    for scale in (1e-25, 1e25):  # squares would leave the float32 range
        a = array(normal(20, 10) * np.float32(scale))
        assert 0 < g.check_svd(a, *linalg.svd(a, full_matrices=False))["error"] < 1e-5
    zero = array(np.zeros((3, 2), "float32"))
    g.check_svd(zero, *linalg.svd(zero, full_matrices=False))


def test_qr_catches_lost_orthogonality(g):
    a = np.vander(np.linspace(0, 1, 50, dtype="float32"), 12)
    g.check_qr(a, *np.linalg.qr(a))
    q, r = np.zeros_like(a), np.zeros((12, 12), "float32")
    for j in range(12):  # classical Gram-Schmidt: unstable, yet q @ r is still a
        r[:j, j] = q[:, :j].T @ a[:, j]
        v = a[:, j] - q[:, :j] @ r[:j, j]
        r[j, j] = np.linalg.norm(v)
        q[:, j] = v / r[j, j]
    with pytest.raises(AxisError) as err:
        g.check_qr(a, q, r)
    assert fields(err) == {"orthogonality Q"}


def test_cp_and_tucker(g, lib):
    array, _ = lib
    x, y, z, w = normal(5, 3), normal(6, 3), normal(7, 3), normal(3)
    a = np.einsum("r,ar,br,cr->abc", w, x, y, z)
    factors = [array(f) for f in (x, y, z)]
    assert g.check_cp(array(a), array(w), factors, max_error=1e-5)["error"] < 1e-5
    a = np.einsum("ar,br,cr->abc", x, y, z)
    g.check_cp(array(a), None, factors, max_error=1e-5)
    with pytest.raises(AxisError):
        g.check_cp(array(a * 1.1), None, factors, max_error=0.05)

    core = normal(3, 3, 3)
    a = np.einsum("xyz,ax,by,cz->abc", core, x, y, z)
    g.check_tucker(array(a), array(core), factors, max_error=1e-5)
    with pytest.raises(ValueError, match="3 axes but there are 2"):
        g.check_tucker(array(a), array(core), factors[:2])


def test_prob(g, lib):
    array, _ = lib
    p = np.exp(normal(8, 100))
    p /= p.sum(-1, keepdims=True)
    g.check_prob(array(p))
    g.check_prob(array(np.log(p)), log=True)
    g.check_prob(array(p.T), axis=0)
    g.check_prob(array(np.array([-np.inf, 0.0], "float32")), log=True)
    with pytest.raises(AxisError) as err:
        g.check_prob(array(p * 1.001))
    assert fields(err) == {"sum"}
    with pytest.raises(AxisError) as err:
        g.check_prob(array(np.array([1.5, -0.5], "float32")))
    assert fields(err) == {"negative"}


def test_cov(g, lib):
    array, _ = lib
    x = normal(10, 30)  # rank deficient, so some eigenvalues are only zero by rounding
    c = x.T @ x
    g.check_cov(array(c))
    with pytest.raises(AxisError) as err:
        g.check_cov(array(c - np.eye(30, dtype="float32")))
    assert fields(err) == {"negative"}
    c[0, 1] += 1
    with pytest.raises(AxisError) as err:
        g.check_cov(array(c))
    assert "asymmetry" in fields(err)


def test_nan(g, lib):
    array, _ = lib
    for bad in (np.nan, np.inf):
        with pytest.raises(AxisError, match="p has NaN or Inf"):
            g.check_prob(array(np.array([bad, 0.5], "float32")))


def test_half_precision():
    torch = pytest.importorskip("torch")
    if torch.__version__.startswith("2.0"):
        pytest.skip("no half softmax on the CPU")
    g = Guard(on_numeric="raise")
    for dtype in (torch.float16, torch.bfloat16):
        g.check_prob(torch.randn(4, 1000, dtype=dtype).softmax(-1))


def test_torch_gradients_and_random_state_are_untouched():
    torch = pytest.importorskip("torch")
    a = torch.randn(40, 30, requires_grad=True)
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    before = torch.get_rng_state()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Guard().check_svd(a, u, s, vh)
    assert torch.equal(before, torch.get_rng_state())


def test_jax_tracers_are_refused():
    jax = pytest.importorskip("jax")
    g = Guard()
    with pytest.raises(TypeError, match="outside jit"):
        jax.jit(lambda x: (g.check_prob(x), x)[1])(jax.numpy.ones(1))


def test_error_drift_and_baseline(g, tmp_path):
    a = normal(20, 20)
    for noise in (1e-3, 2e-3, 1e-7):
        g.check_close(a * (1 + noise), a, name="s")
    assert g.report().ok
    g.save(tmp_path / "a.json")
    g.check_close(a * 1.05, a, name="s")
    (finding,) = g.report().findings
    assert (finding.kind, finding.field) == ("drift", "error")

    later = Guard(on_drift="raise")
    later.load(tmp_path / "a.json")
    later.check_close(a * 1.002, a, name="s")
    with pytest.raises(AxisError, match="was at most"):
        later.check_close(a * 1.05, a, name="s")


def test_growth_below_rounding_is_not_drift(g):
    a = np.ones(100, "float32")
    g.check_close(a, a, name="s")
    g.check_close(a * np.float32(1 + 1e-6), a, name="s")
    assert g.report().ok


def test_compare(g):
    w = normal(4, 4)
    result = g.compare(lambda x: {"y": x @ w}, lambda x: {"y": x @ w * 1.1}, normal(3, 4))
    assert result["error['y']"] == pytest.approx(0.1, rel=1e-3)
    with pytest.raises(AxisError):
        g.compare(lambda x: x, lambda x: x * 2, w, max_error=0.5)
    with pytest.raises(ValueError, match="structure"):
        g.compare(lambda x: x, lambda x: (x,), w)


def test_actions_sampling_and_off():
    g = Guard()
    p = np.array([0.5, 0.6])
    with pytest.warns(AxisWarning, match="sum is 0.1, over the limit") as caught:
        assert g.check_prob(p)["sum"] == pytest.approx(0.1)
    assert caught[0].filename == __file__
    seen = [bool(g.check_prob(np.array([1.0]), name="s", every=3)) for _ in range(6)]
    assert seen == [True, False, False, True, False, False]
    with g.disabled():
        assert g.check_prob(p) == {}


def test_wrong_inputs(g):
    with pytest.raises(TypeError, match="expected a tensor"):
        g.check_prob([0.5, 0.5])
    with pytest.raises(ValueError, match="shapes differ"):
        g.check_close(np.ones(2), np.ones(3))


def test_small_matrices_in_a_batch_are_not_hidden_by_large_ones(g, lib):
    array, linalg = lib
    a = array(np.stack([normal(6, 4) * np.float32(1e-15), normal(6, 4) * np.float32(1e15)]))
    u, s, vh = linalg.svd(a, full_matrices=False)
    g.check_svd(a, u, s, vh)
    q, r = linalg.qr(a)
    g.check_qr(a, q, r)
    wrong = array(np.array([[0.5], [1.0]], "float32"))  # spoils only the small one
    with pytest.raises(AxisError):
        g.check_svd(a, u, s * wrong, vh)
    with pytest.raises(AxisError):
        g.check_qr(a, q, r * wrong[..., None])
    with pytest.raises(AxisError):
        g.check_cov(array(np.stack([np.diag([1e-15, -1e-15]), np.eye(2) * 1e15]).astype("f4")))


def test_empty(g, lib):
    array, _ = lib
    empty = array(np.zeros((0, 0), "float32"))
    assert g.check_cov(empty) == g.check_close(empty, empty) == g.check_prob(empty) == {}
