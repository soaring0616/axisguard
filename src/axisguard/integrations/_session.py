"""What the callbacks share: watch a model from the start of training to its end."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from ..guard import Guard, Watch


class Session:
    def __init__(
        self,
        include: None | str | Sequence[str] = None,
        varying: Sequence[int] = (0,),
        baseline: None | str | os.PathLike[str] = None,
        save_to: None | str | os.PathLike[str] = None,
        guard: Guard | None = None,
    ) -> None:
        self.include = include
        self.varying = varying
        self.baseline = baseline
        self.save_to = save_to
        self._guard = guard
        self._watch: Watch | None = None

    @property
    def guard(self) -> Guard:
        if self._guard is not None:
            return self._guard
        from .. import default  # looked up late, so that a callback can be pickled

        return default

    def start(self, model: Any) -> None:
        self.stop()
        if self.baseline is not None:
            self.guard.load(self.baseline)
        self._watch = self.guard.watch(model, "model", self.include, self.varying)

    def stop(self) -> None:
        if self._watch is not None:
            self._watch.remove()
            self._watch = None

    def finish(self, main_process: bool) -> None:
        self.stop()
        if self.save_to is not None and main_process:
            self.guard.save(self.save_to)
