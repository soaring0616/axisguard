"""Axisguard: a runtime tensor boundary guard.

The functions here act on one shared :class:`Guard`. Make your own instance to
keep configuration and findings separate.

``AXISGUARD`` sets the action for mismatches before import: off, raise, warn,
log or record. ``AXISGUARD_DRIFT`` does the same for drift, apart from off.
"""

import os as _os

from .guard import Guard, Watch
from .report import CONFLICT, DRIFT, MISMATCH, AxisError, AxisWarning, Finding, Report
from .spec import Spec, SpecError, spec

__version__ = "0.1.0"


def _from_env() -> Guard:
    mode = _os.environ.get("AXISGUARD", "").lower() or "raise"
    drift = _os.environ.get("AXISGUARD_DRIFT", "").lower() or "warn"
    if mode == "off":
        return Guard(enabled=False, on_drift=drift)
    return Guard(on_mismatch=mode, on_drift=drift)


default = _from_env()

guard = default.guard
check = default.check
observe = default.observe
watch = default.watch
scope = default.scope
configure = default.configure
disabled = default.disabled
report = default.report
reset = default.reset
save = default.save
load = default.load

__all__ = [
    "CONFLICT", "DRIFT", "MISMATCH", "AxisError", "AxisWarning", "Finding", "Guard", "Report",
    "Spec", "SpecError", "Watch", "check", "configure", "default", "disabled", "guard", "load",
    "observe", "report", "reset", "save", "scope", "spec", "watch",
]  # fmt: skip
