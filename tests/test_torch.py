import pytest

torch = pytest.importorskip("torch")

from axisguard import AxisError, Guard, spec


def model():
    return torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))


def test_watch_and_remove():
    g = Guard(on_drift="record")
    net = model()
    with g.watch(net, "net") as watch:
        assert len(watch) == 4
        net(torch.zeros(3, 4))
        assert g.report().ok
        net(torch.zeros(5, 4))
    sites = {f.site for f in g.report().findings}
    assert {"net:in[0]", "net:out", "net.0:in[0]", "net.2:out"} <= sites
    before = g.report().calls
    net(torch.zeros(5, 4))
    assert g.report().calls == before


def test_watch_include():
    g = Guard()
    assert len(g.watch(model(), include=["0", "2"])) == 2
    with pytest.raises(ValueError):
        g.watch(model(), include="nope*")


def test_watch_sees_keyword_and_nested_values():
    class Net(torch.nn.Module):
        def forward(self, x, *, mask):
            return {"y": (x, mask)}

    g = Guard()
    net = Net()
    g.watch(net)
    net(torch.zeros(2), mask=torch.zeros(3))
    assert set(g._sites) == {
        "model:in[0]", "model:in['mask']", "model:out['y'][0]", "model:out['y'][1]",
    }  # fmt: skip


def test_dtype_device_and_method():
    g = Guard()

    class Net(torch.nn.Module):
        @g.guard(x=spec("~b 4", dtype="float", device="cpu"), returns="b 4")
        def forward(self, x):
            return x * 2

    net = Net()
    net(torch.zeros(2, 4))
    with pytest.raises(AxisError, match="got int64"):
        net(torch.zeros(2, 4, dtype=torch.int64))
    with pytest.raises(AxisError, match="got meta"):
        net(torch.zeros(2, 4, device="meta"))


def test_guard_under_torch_compile():
    g = Guard()
    f = g.guard(x="~b 4", returns="b 4")(lambda x: x * 2)
    compiled = torch.compile(f, backend="eager")
    assert torch.equal(compiled(torch.ones(2, 4)), torch.full((2, 4), 2.0))
    with pytest.raises(AxisError):
        compiled(torch.ones(2, 5))
