import os

import pytest

# Two CPU devices, for the sharding test. Must be set before JAX starts.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
jax = pytest.importorskip("jax")

from axisguard import AxisError, Guard, spec

jnp = jax.numpy


@pytest.fixture
def g():
    return Guard(on_drift="record")


def test_eager(g):
    f = g.guard(x=spec("~b 4", dtype="float", device="cpu"), returns="b")(lambda x: x.sum(-1))
    f(jnp.ones((2, 4)))
    with pytest.raises(AxisError, match="got int32"):
        f(jnp.ones((2, 4), "int32"))
    with pytest.raises(AxisError, match="expected device cuda"):
        g.check(jnp.ones(2), spec("n", device="cuda"))


def test_bfloat16_and_prng_keys(g):
    g.check(jnp.ones(2, "bfloat16"), spec("n", dtype="float"))
    g.check(jax.random.key(0), "")


def test_jit_checks_while_tracing(g):
    f = jax.jit(g.guard(x="b 4", returns="b 4")(lambda x: x * 2))
    assert f(jnp.ones((2, 4))).shape == (2, 4)
    calls = g.report().calls
    f(jnp.ones((2, 4)))  # compiled already, so Python does not run
    assert g.report().calls == calls
    with pytest.raises(AxisError):
        f(jnp.ones((2, 5)))


def test_eager_then_jit_is_not_device_drift(g):
    f = g.guard(x=spec("b d", device="cpu"))(lambda x: x * 2)
    x = jnp.ones((2, 4))
    f(x)
    jax.jit(f)(x)
    f(x)
    assert g.report().ok


def test_grad_and_vmap(g):
    loss = g.guard(x="4", returns="")(lambda x: (x**2).sum())
    assert jax.grad(loss)(jnp.ones(4)).shape == (4,)
    assert jax.vmap(loss)(jnp.ones((3, 4))).shape == (3,)  # sees one example, without the batch
    assert g.report().ok


def test_sharded_array(g):
    if len(jax.devices()) < 2:
        pytest.skip("needs two devices")
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(jax.devices()[:2], ("x",)), jax.sharding.PartitionSpec("x")
    )
    x = jax.device_put(jnp.ones((4, 2)), sharding)
    g.check(x, spec("b d", device="cpu"))
    with pytest.raises(AxisError, match="got cpu:0,cpu:1"):
        g.check(x, spec("b d", device="cpu:0"))
