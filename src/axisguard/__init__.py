"""Axisguard: a runtime tensor boundary guard.

The functions here act on one shared :class:`Guard`. Make your own instance to
keep configuration and findings separate.

``AXISGUARD`` sets the action for mismatches before import: off, raise, warn,
log or record. ``AXISGUARD_DRIFT`` and ``AXISGUARD_NUMERIC`` do the same for drift
and numerical errors, apart from off.
"""

import os as _os

from .guard import Guard, Watch, sizes
from .report import CONFLICT, DRIFT, MISMATCH, NUMERIC, AxisError, AxisWarning, Finding, Report
from .spec import Spec, SpecError, spec

__version__ = "0.1.0"


def _from_env() -> Guard:
    mode = _os.environ.get("AXISGUARD", "").lower() or "raise"
    drift = _os.environ.get("AXISGUARD_DRIFT", "").lower() or "warn"
    numeric = _os.environ.get("AXISGUARD_NUMERIC", "").lower() or "warn"
    if mode == "off":
        return Guard(enabled=False, on_drift=drift, on_numeric=numeric)
    return Guard(on_mismatch=mode, on_drift=drift, on_numeric=numeric)


default = _from_env()

guard = default.guard
check = default.check
observe = default.observe
check_svd = default.check_svd
check_qr = default.check_qr
check_cp = default.check_cp
check_tucker = default.check_tucker
check_close = default.check_close
check_prob = default.check_prob
check_cov = default.check_cov
compare = default.compare
watch = default.watch
batches = default.batches
scope = default.scope
configure = default.configure
disabled = default.disabled
report = default.report
reset = default.reset
save = default.save
load = default.load

__all__ = [
    "CONFLICT", "DRIFT", "MISMATCH", "NUMERIC", "AxisError", "AxisWarning", "Finding", "Guard", "Report",
    "Spec", "SpecError", "Watch", "batches", "check", "check_close", "check_cov", "check_cp", "check_prob", "check_qr", "check_svd", "check_tucker", "compare", "configure", "default", "disabled", "guard", "load",
    "observe", "report", "reset", "save", "scope", "sizes", "spec", "watch",
]  # fmt: skip
