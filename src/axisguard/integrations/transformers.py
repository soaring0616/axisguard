"""``Trainer(callbacks=[AxisGuardCallback()])`` for Hugging Face Transformers."""

from __future__ import annotations

from typing import Any

from transformers import TrainerCallback

from ._session import Session


class AxisGuardCallback(TrainerCallback):
    """Watch every submodule during ``train``.

    The options are those of the Lightning callback: ``include``, ``varying``,
    ``baseline``, ``save_to`` and ``guard``. If each batch is padded to its own
    length, pass ``varying=(0, 1)``. Transformers has no hook for a failed run,
    so after an exception the hooks stay until ``stop()`` or the next run.
    """

    def __init__(self, **options: Any) -> None:
        self._session = Session(**options)

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._session.start(kwargs["model"])

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._session.finish(state.is_world_process_zero)

    def stop(self) -> None:
        """Remove the hooks."""
        self._session.stop()
