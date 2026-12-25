"""``Trainer(callbacks=[AxisGuardCallback()])`` for Lightning."""

from __future__ import annotations

from typing import Any

try:
    from lightning.pytorch import Callback
except ImportError:
    from pytorch_lightning import Callback

from ._session import Session


class AxisGuardCallback(Callback):
    """Watch every submodule, and each training batch, during ``fit``.

    ``include`` limits the submodules by glob pattern. ``varying`` lists axes
    that may vary, by default the batch axis. ``baseline`` is a saved baseline
    to compare with, and ``save_to`` is where to save this run's. ``guard``
    replaces the default guard.
    """

    def __init__(self, **options: Any) -> None:
        super().__init__()
        self._session = Session(**options)

    def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
        self._session.start(pl_module)

    def on_train_batch_start(
        self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int
    ) -> None:
        guard = self._session.guard
        if guard.enabled and guard._due("batch"):
            guard._observe_all(batch, "batch", self._session.varying)

    def on_fit_end(self, trainer: Any, pl_module: Any) -> None:
        self._session.finish(trainer.is_global_zero)

    def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
        self._session.stop()
