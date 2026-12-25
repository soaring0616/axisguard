import json

import pytest

from axisguard import AxisError, Guard

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, TensorDataset


def data(n=10, width=4):
    return TensorDataset(torch.zeros(n, width), torch.zeros(n, 1))


def test_batches_wraps_a_dataloader():
    g = Guard(on_drift="record")
    loader = g.batches(DataLoader(data(), batch_size=4))
    assert len(loader) == 3 and len(loader.dataset) == 10
    for _ in range(2):  # can be read again; the short last batch is not drift
        assert [x.shape[0] for x, _ in loader] == [4, 4, 2]
    assert g.report().ok and set(g._sites) == {"batch[0]", "batch[1]"}
    list(g.batches(DataLoader(data(width=5), batch_size=4)))
    assert [f.field for f in g.report().findings] == ["axis1"]


@pytest.fixture
def fit(tmp_path):
    lightning = pytest.importorskip("lightning.pytorch")
    from axisguard.integrations.lightning import AxisGuardCallback

    class Net(lightning.LightningModule):
        def __init__(self, width=4, fail=False):
            super().__init__()
            self.layer = torch.nn.Linear(width, 1)
            self.fail = fail

        def training_step(self, batch, _):
            if self.fail:
                raise RuntimeError("boom")
            x, y = batch
            return ((self.layer(x) - y) ** 2).mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), 0.1)

    def go(width=4, fail=False, **options):
        net = Net(width, fail)
        trainer = lightning.Trainer(
            max_epochs=1, accelerator="cpu", logger=False, enable_checkpointing=False,
            enable_progress_bar=False, enable_model_summary=False, default_root_dir=tmp_path,
            callbacks=[AxisGuardCallback(**options)],
        )  # fmt: skip
        try:
            trainer.fit(net, DataLoader(data(width=width), batch_size=4))
        finally:
            assert not net.layer._forward_hooks
        return net

    return go


def test_lightning(fit, tmp_path):
    g = Guard(on_drift="record")
    path = tmp_path / "axes.json"
    fit(guard=g, save_to=path)
    assert g.report().ok
    assert {"batch[0]", "model.layer:in[0]", "model.layer:out"} <= set(g._sites)
    assert "model.layer:out" in json.loads(path.read_text())["sites"]

    with pytest.raises(AxisError, match="was 4, now 5"):
        fit(width=5, guard=Guard(on_drift="raise"), baseline=path)


def test_lightning_removes_hooks_after_an_exception(fit):
    with pytest.raises(RuntimeError, match="boom"):
        fit(fail=True, guard=Guard())


def test_transformers(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from axisguard.integrations.transformers import AxisGuardCallback

    config = transformers.BertConfig(
        vocab_size=20, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=8, max_position_embeddings=16,
    )  # fmt: skip
    model = transformers.BertForSequenceClassification(config)
    rows = [{"input_ids": torch.ones(6, dtype=torch.long), "labels": 1} for _ in range(5)]
    g = Guard(on_drift="record")
    path = tmp_path / "axes.json"
    trainer = transformers.Trainer(
        model=model,
        args=transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"), num_train_epochs=1, per_device_train_batch_size=2,
            report_to=[], save_strategy="no", use_cpu=True, disable_tqdm=True,
        ),
        train_dataset=rows,
        callbacks=[AxisGuardCallback(guard=g, save_to=path)],
    )  # fmt: skip
    trainer.train()
    assert g.report().ok, g.report()
    assert "model:in['input_ids']" in g._sites and path.exists()
    assert not any(m._forward_hooks for m in model.modules())
