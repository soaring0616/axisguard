"""The guard: decorator, inline checks, observation and module watching."""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import logging
import os
import sys
import threading
import typing
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from fnmatch import fnmatchcase
from typing import (
    Any,
    Generic,
    TypeVar,
)

from . import baseline, numerics
from .matching import Pending, match, observed_values, settle
from .report import DRIFT, MISMATCH, NUMERIC, AxisError, AxisWarning, Finding, Report
from .spec import Bindings, Size, Spec, SpecError
from .spec import spec as make_spec
from .tensor import Signature, is_tensor, leaves, signature

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")
Action = str | Callable[[Finding], None]

ACTIONS = ("raise", "warn", "log", "record")
CACHE_LIMIT = 8192

log = logging.getLogger("axisguard")
_scope: ContextVar[Bindings | None] = ContextVar("axisguard_scope", default=None)
_MISSING = object()
# The scope of a call that was not sampled: inline checks inside it are skipped too.
_SKIPPED: Bindings = {}
_PACKAGE = os.path.dirname(os.path.abspath(__file__))


class Guard:
    """Holds the configuration, the baseline and the findings.

    ``on_mismatch`` covers mismatches and conflicts, ``on_drift`` covers drift and
    ``on_numeric`` covers numerical errors over their limit.
    Each is "raise", "warn", "log", "record" or a function taking a Finding.
    "warn" and "log" speak once per distinct problem; the others act each time.

    ``warmup`` is how many observations a site learns from before it can drift.
    ``every`` checks only one call in N at each decorated function or site. Inline
    checks inside a decorated function or ``scope()`` are sampled together with it.
    """

    def __init__(
        self,
        *,
        on_mismatch: Action = "raise",
        on_drift: Action = "warn",
        on_numeric: Action = "warn",
        warmup: int = 1,
        every: int = 1,
        enabled: bool = True,
    ) -> None:
        self.on_mismatch: Action = "raise"
        self.on_drift: Action = "warn"
        self.on_numeric: Action = "warn"
        self.warmup = 1
        self.every = 1
        self.enabled = enabled
        self._lock = threading.RLock()
        self._sites: dict[str, baseline.Site] = {}
        self._findings: dict[tuple[str, str, str], Finding] = {}
        self._ticks: dict[str, int] = {}
        # Signatures already known to be clean. Everything here is safe to skip.
        self._clean: dict[Any, Any] = {}
        self.configure(
            on_mismatch=on_mismatch,
            on_drift=on_drift,
            on_numeric=on_numeric,
            warmup=warmup,
            every=every,
        )

    # -- configuration -----------------------------------------------------

    def configure(
        self,
        *,
        on_mismatch: Action | None = None,
        on_drift: Action | None = None,
        on_numeric: Action | None = None,
        warmup: int | None = None,
        every: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        """Change settings; anything left out keeps its value."""
        for action in (on_mismatch, on_drift, on_numeric):
            if action is not None and not callable(action) and action not in ACTIONS:
                raise ValueError(f"action must be one of {ACTIONS} or a function, got {action!r}")
        for name, number in (("warmup", warmup), ("every", every)):
            if number is not None and number < 1:
                raise ValueError(f"{name} must be at least 1, got {number}")
        if on_mismatch is not None:
            self.on_mismatch = on_mismatch
        if on_drift is not None:
            self.on_drift = on_drift
        if on_numeric is not None:
            self.on_numeric = on_numeric
        if warmup is not None:
            self.warmup = warmup
        if every is not None:
            self.every = every
        if enabled is not None:
            self.enabled = enabled

    @contextmanager
    def disabled(self) -> Iterator[None]:
        """Turn the guard off, for every thread, inside a ``with`` block."""
        before, self.enabled = self.enabled, False
        try:
            yield
        finally:
            self.enabled = before

    @contextmanager
    def _fresh(self) -> Iterator[None]:
        """Run with empty state and strict defaults, then put everything back."""
        blank = vars(Guard(on_drift="record", on_numeric="raise"))
        del blank["_lock"]
        with self._lock:
            before = {name: getattr(self, name) for name in blank}
            vars(self).update(blank)
        try:
            yield
        finally:
            with self._lock:
                vars(self).update(before)

    @contextmanager
    def scope(self, **sizes: int) -> Iterator[None]:
        """Share axis names between the inline checks inside a ``with`` block."""
        outer = _scope.get()
        if outer is _SKIPPED or not self._due(f"scope {_caller()}" if self.every > 1 else ""):
            bindings = _SKIPPED
        else:
            bindings = dict(outer or {})
            bindings.update({name: (size, "scope()") for name, size in sizes.items()})
        token = _scope.set(bindings)
        try:
            yield
        finally:
            _scope.reset(token)

    # -- results -----------------------------------------------------------

    def report(self) -> Report:
        with self._lock:
            calls = sum(site.calls for site in self._sites.values())
            return Report(list(self._findings.values()), len(self._sites), calls)

    def reset(self) -> None:
        """Forget the baseline and the findings."""
        with self._lock:
            self._sites.clear()
            self._findings.clear()
            self._ticks.clear()
            self._clean.clear()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the baseline as JSON."""
        with self._lock:
            text = json.dumps(baseline.dump(self._sites), indent=2)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")

    def load(self, path: str | os.PathLike[str]) -> None:
        """Replace the baseline with a saved one. Its sites do no more learning."""
        sites = baseline.read(os.fspath(path))
        with self._lock:
            self._sites.clear()
            self._sites.update(sites)
            self._clean.clear()

    # -- entry points ------------------------------------------------------

    def observe(self, tensor: T, name: str, varying: Sequence[int] = ()) -> T:
        """Watch a tensor for drift, with no declared spec. Returns the tensor.

        ``varying`` lists axes, by position, that are expected to vary.
        """
        if self.enabled and self._due(name):
            if not is_tensor(tensor):
                raise TypeError(f"observe() needs a tensor, got {type(tensor).__name__}")
            self._observe(name, signature(tensor), varying)
        return tensor

    def check(self, tensor: T, spec: str | Spec, name: str | None = None) -> T:
        """Check a tensor inline. Returns the tensor.

        Inside a guarded function or ``scope()``, axis names are shared with it.
        """
        shared = _scope.get()
        if not self.enabled or shared is _SKIPPED:
            return tensor
        if name is None:
            name = _caller()
        if shared is None and not self._due(name):  # otherwise the scope was sampled as a whole
            return tensor
        parsed = _as_spec(spec)
        bindings: Bindings = dict(shared or {})
        pending: list[Pending] = []
        findings, seen = self._match(name, parsed, tensor, bindings, pending)
        late, unbound = settle(pending, bindings)
        if unbound:
            raise SpecError(f"{name}: '{parsed}' uses unbound axes: {', '.join(unbound)}")
        findings += late
        if not findings:
            if shared is not None:
                shared.update(bindings)
            findings = self._learn(seen, bindings)
        self._emit(findings)
        return tensor

    def guard(self, fn: F | None = None, /, **specs: Any) -> Any:
        """Check a function's tensors on every call.

        ``@guard(x="b t d", returns="b t h")`` names parameters directly. A bare
        ``@guard`` reads ``Annotated[Tensor, "b t d"]`` hints; the two can be
        mixed, and the explicit spec wins. A spec may be a tuple, list or dict
        that mirrors a nested value.
        """
        if fn is not None:
            return self._wrap(fn, specs)
        return lambda f: self._wrap(f, specs)

    def watch(
        self,
        module: Any,
        name: str = "model",
        include: None | str | Sequence[str] = None,
        varying: Sequence[int] = (),
    ) -> Watch:
        """Observe the inputs and outputs of every submodule of a torch module.

        ``include`` limits this to submodule names matching a glob pattern; the
        root module's name is "". ``varying=(0,)`` accepts any batch size. Use the result as a context manager or call
        its ``remove()``.
        """
        patterns = [include] if isinstance(include, str) else include
        handles = []
        for path, sub in module.named_modules():
            if patterns is not None and not any(fnmatchcase(path, p) for p in patterns):
                continue
            hook = self._hook(f"{name}.{path}" if path else name, varying)
            handles.append(sub.register_forward_hook(hook, with_kwargs=True))
        if not handles:
            raise ValueError(f"no submodule matches {include!r}")
        return Watch(handles)

    def batches(
        self, loader: Iterable[T], name: str = "batch", varying: Sequence[int] = (0,)
    ) -> Batches[T]:
        """Wrap a DataLoader, or any iterable of batches, to observe what it yields.

        The first axis may vary by default, since the last batch is often short.
        """
        return Batches(self, loader, name, varying)

    # -- numerical checks --------------------------------------------------
    #
    # Each returns the errors it measured, or {} when the guard is off or this
    # call was not sampled. ``tol`` limits rounding error and defaults to what
    # the dtype and size explain. ``max_error`` limits a relative approximation
    # error and has no default: without it the error is recorded and watched for
    # drift. ``every`` overrides the guard's own sampling.

    def check_svd(
        self,
        a: Any,
        u: Any,
        s: Any,
        vh: Any,
        *,
        max_error: float | None = None,
        tol: float | None = None,
        name: str | None = None,
        every: int | None = None,
        probes: int = numerics.PROBES,
    ) -> dict[str, float]:
        """Check ``a = u @ diag(s) @ vh``, full or truncated.

        Orthogonality and the residual of the kept singular triplets are held to
        ``tol`` even when truncated. An approximate algorithm, such as a
        randomized SVD, needs a larger ``tol``. ``probes=0`` computes the errors
        exactly instead of estimating them.
        """
        return self._numeric(name, every, lambda: numerics.svd(a, u, s, vh, max_error, tol, probes))

    def check_qr(
        self,
        a: Any,
        q: Any,
        r: Any,
        *,
        tol: float | None = None,
        name: str | None = None,
        every: int | None = None,
        probes: int = numerics.PROBES,
    ) -> dict[str, float]:
        """Check that ``a = q @ r`` and that ``q`` has orthonormal columns."""
        return self._numeric(name, every, lambda: numerics.qr(a, q, r, tol, probes))

    def check_cp(
        self,
        a: Any,
        weights: Any,
        factors: Sequence[Any],
        *,
        max_error: float | None = None,
        name: str | None = None,
        every: int | None = None,
    ) -> dict[str, float]:
        """Check a CP decomposition: one (size, rank) factor per axis; weights may be None."""
        return self._numeric(name, every, lambda: numerics.cp(a, weights, factors, max_error))

    def check_tucker(
        self,
        a: Any,
        core: Any,
        factors: Sequence[Any],
        *,
        max_error: float | None = None,
        name: str | None = None,
        every: int | None = None,
    ) -> dict[str, float]:
        """Check a Tucker decomposition: a core and one (size, rank) factor per axis."""
        return self._numeric(name, every, lambda: numerics.tucker(a, core, factors, max_error))

    def check_close(
        self,
        actual: Any,
        expected: Any,
        *,
        max_error: float | None = None,
        name: str | None = None,
        every: int | None = None,
    ) -> dict[str, float]:
        """Measure ``|actual - expected| / |expected|``, for any other reconstruction."""
        return self._numeric(name, every, lambda: numerics.close(actual, expected, max_error))

    def check_prob(
        self,
        p: Any,
        axis: int = -1,
        *,
        log: bool = False,
        tol: float | None = None,
        name: str | None = None,
        every: int | None = None,
    ) -> dict[str, float]:
        """Check that ``p`` (or ``exp(p)`` with ``log``) sums to 1 and is not negative."""
        return self._numeric(name, every, lambda: numerics.prob(p, axis, log, tol))

    def check_cov(
        self,
        c: Any,
        *,
        tol: float | None = None,
        name: str | None = None,
        every: int | None = None,
    ) -> dict[str, float]:
        """Check that ``c`` is symmetric and positive semidefinite. Costs an eigvalsh."""
        return self._numeric(name, every, lambda: numerics.cov(c, tol))

    def compare(
        self,
        reference: Callable[..., Any],
        candidate: Callable[..., Any],
        *args: Any,
        max_error: float | None = None,
        name: str | None = None,
        every: int | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Run two versions of a model on the same input and compare their outputs.

        This is how to learn what a weight error means in practice. ``args`` and
        ``kwargs`` go to both; every tensor in the outputs is compared.
        """

        def measure() -> list[numerics.Measure]:
            want = dict(leaves(reference(*args, **kwargs)))
            got = dict(leaves(candidate(*args, **kwargs)))
            if want.keys() != got.keys() or not want:
                raise ValueError(f"outputs differ in structure: {list(want)} and {list(got)}")
            return [
                replace(m, key=m.key + path)
                for path in want
                for m in numerics.close(got[path], want[path], max_error)
            ]

        return self._numeric(name, every, measure)

    def _numeric(
        self, name: str | None, every: int | None, measure: Callable[[], list[numerics.Measure]]
    ) -> dict[str, float]:
        if not self.enabled:
            return {}
        site_name = name or _caller()
        if not self._due(site_name, every):
            return {}
        measures = measure()
        findings: list[Finding] = []
        with self._lock:
            site = self._sites.setdefault(site_name, baseline.Site(learning=self.warmup))
            site.calls += 1
            for m in measures:
                if m.value != m.value:  # NaN
                    text = f"{m.key.removeprefix('finite ')} has NaN or Inf"
                    findings.append(Finding(NUMERIC, site_name, m.key, "finite", "nan", text))
                elif m.limit is not None and m.value > m.limit:
                    text = f"{m.key} is {m.value:.2g}, over the limit of {m.limit:.2g}"
                    findings.append(Finding(NUMERIC, site_name, m.key, m.limit, m.value, text))
                else:
                    drift = site.observe_error(site_name, m.key, m.value, m.floor, self.warmup)
                    if drift is not None:
                        findings.append(drift)
        self._emit(findings)
        return {m.key: m.value for m in measures}

    # -- internals ---------------------------------------------------------

    def _hook(self, site: str, varying: Sequence[int]) -> Callable[..., None]:
        def hook(_module: Any, args: Any, kwargs: Any, output: Any) -> None:
            if not self.enabled or not self._due(site):
                return
            for root, value in (("in", args), ("in", kwargs), ("out", output)):
                self._observe_all(value, f"{site}:{root}", varying)

        return hook

    def _due(self, site: str, every: int | None = None) -> bool:
        every = self.every if every is None else every
        if every < 1:
            raise ValueError(f"every must be at least 1, got {every}")
        if every == 1:
            return True
        with self._lock:
            tick = self._ticks.get(site, 0)
            self._ticks[site] = tick + 1
        return tick % every == 0

    def _observe_all(self, value: Any, site: str, varying: Sequence[int]) -> None:
        for path, tensor in leaves(value):
            self._observe(site + path, signature(tensor), varying)

    def _observe(self, site: str, sig: Signature, varying: Sequence[int] = ()) -> None:
        key = (site, sig)
        known = self._clean.get(key)
        if known is not None:
            known.calls += 1
            return
        self._emit(self._learn([(site, None, sig)], {}, varying))

    def _match(
        self, site: str, spec: Spec, value: Any, bindings: Bindings, pending: list[Pending]
    ) -> tuple[list[Finding], list[tuple[str, Spec | None, Signature]]]:
        if value is None and spec.optional:
            return [], []
        if not is_tensor(value):
            got = type(value).__name__
            return [
                Finding(MISMATCH, site, "type", "tensor", got, f"expected a tensor, got {got}")
            ], []
        sig = signature(value)
        return match(site, spec, sig, bindings, pending), [(site, spec, sig)]

    def _learn(
        self,
        seen: Sequence[tuple[str, Spec | None, Signature]],
        bindings: Bindings,
        varying: Sequence[int] = (),
    ) -> list[Finding]:
        """Compare valid tensors with the baseline, and update it."""
        findings: list[Finding] = []
        with self._lock:
            for name, spec, sig in seen:
                site = self._sites.get(name)
                if site is None:
                    site = self._sites[name] = baseline.Site(learning=self.warmup)
                site.calls += 1
                values = observed_values(name, spec, sig, bindings, varying)
                drift = site.observe(name, sig[0], values)
                findings += drift
                if spec is None and not drift and site.learning == 0:
                    self._remember((name, sig), site)
        return findings

    def _remember(self, key: Any, value: Any) -> None:
        with self._lock:
            if len(self._clean) >= CACHE_LIMIT:
                self._clean.clear()
            self._clean[key] = value

    def _settled(self, seen: Sequence[tuple[str, Spec | None, Signature]]) -> bool:
        return all(self._sites[name].learning == 0 for name, _, _ in seen)

    def _emit(self, findings: Sequence[Finding]) -> None:
        if not findings:
            return
        fresh = []
        with self._lock:
            for finding in findings:
                old = self._findings.get(finding.key)
                if old is None:
                    # Stored apart, so a raised error keeps its own count.
                    self._findings[finding.key] = Finding(**vars(finding))
                    fresh.append(finding)
                else:
                    old.count += 1
                    old.expected, old.observed = finding.expected, finding.observed
                    old.message, old.hint = finding.message, finding.hint
        fatal = []
        actions = {DRIFT: self.on_drift, NUMERIC: self.on_numeric}
        for finding in findings:
            action = actions.get(finding.kind, self.on_mismatch)
            if callable(action):
                action(finding)
            elif action == "raise":
                fatal.append(finding)
            elif finding in fresh:
                if action == "warn":
                    warnings.warn(str(finding), AxisWarning, stacklevel=_stacklevel())
                elif action == "log":
                    log.warning("%s", finding)
        if fatal:
            raise AxisError(fatal)

    def _wrap(self, fn: F, specs: dict[str, Any]) -> F:
        if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
            raise TypeError("generators are not supported; use check() inside the body")
        merged = {**_annotated_specs(fn, strict=not specs), **specs}
        returns = merged.pop("returns", None)
        if returns is not None:
            returns = _as_tree(returns)
        params = list(inspect.signature(fn).parameters.values())
        by_name = {p.name: (i, p) for i, p in enumerate(params)}
        label = f"{fn.__module__}.{fn.__qualname__}"
        slots: list[tuple[str, int, Any, str]] = []
        for param, tree in merged.items():
            if param not in by_name:
                raise SpecError(f"{label} has no parameter {param!r}")
            index, info = by_name[param]
            if info.kind in (info.VAR_POSITIONAL, info.VAR_KEYWORD):
                raise SpecError(f"{label}: cannot guard variadic parameter {param!r}")
            if info.kind is info.KEYWORD_ONLY:
                index = sys.maxsize
            slots.append((param, index, _as_tree(tree), f"{label}:{param}"))
        if not slots and returns is None:
            raise SpecError(f"{label}: nothing to guard; give specs or Annotated hints")
        _require_bound(label, [s[2] for s in slots] + [returns])
        # "~b" on one argument covers "b" everywhere in the function.
        trees = [s[2] for s in slots] + [returns]
        varying = {a.text for tree in trees for sp in _specs_in(tree) for a in sp.axes if a.dynamic}
        slots = [(p, i, _relax(tree, varying), site) for p, i, tree, site in slots]
        returns = _relax(returns, varying)
        call = _Call(self, label, slots, returns)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if not self.enabled:
                    return await fn(*args, **kwargs)
                if not self._due(label):
                    token = _scope.set(_SKIPPED)
                    try:
                        return await fn(*args, **kwargs)
                    finally:
                        _scope.reset(token)
                key, bindings = call.enter(args, kwargs)
                token = _scope.set(bindings)
                try:
                    out = await fn(*args, **kwargs)
                finally:
                    _scope.reset(token)
                call.leave(key, bindings, out)
                return out

            return typing.cast(F, async_wrapper)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not self.enabled:
                return fn(*args, **kwargs)
            if not self._due(label):
                token = _scope.set(_SKIPPED)
                try:
                    return fn(*args, **kwargs)
                finally:
                    _scope.reset(token)
            key, bindings = call.enter(args, kwargs)
            token = _scope.set(bindings)
            try:
                out = fn(*args, **kwargs)
            finally:
                _scope.reset(token)
            call.leave(key, bindings, out)
            return out

        return typing.cast(F, wrapper)


class _Call:
    """The checks around one decorated function."""

    def __init__(
        self, owner: Guard, label: str, slots: list[tuple[str, int, Any, str]], returns: Any
    ) -> None:
        self.owner = owner
        self.slots = slots
        self.returns = returns
        self.returns_site = f"{label}:return"

    def enter(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Bindings]:
        given = []
        for name, index, tree, site in self.slots:
            value = args[index] if index < len(args) else kwargs.get(name, _MISSING)
            if value is not _MISSING:  # a parameter left at its default is not checked
                given.append((site, tree, value))
        return self._run(None, given, {})

    def leave(self, key: Any, bindings: Bindings, out: Any) -> None:
        if self.returns is not None:
            sizes = tuple(sorted((name, bound[0]) for name, bound in bindings.items()))
            self._run((key, sizes), [(self.returns_site, self.returns, out)], bindings)

    def _run(
        self, prefix: Any, given: list[tuple[str, Any, Any]], bindings: Bindings
    ) -> tuple[Any, Bindings]:
        owner = self.owner
        key = (self, prefix, tuple(_key(site, tree, value) for site, tree, value in given))
        known = owner._clean.get(key)
        if known is not None:
            sites, bound = known
            for site_record in sites:
                site_record.calls += 1
            return key, dict(bound)

        findings: list[Finding] = []
        seen: list[tuple[str, Spec | None, Signature]] = []
        pending: list[Pending] = []
        for site, tree, value in given:
            for leaf_site, spec, leaf in _pair(site, tree, value, findings):
                found, saw = owner._match(leaf_site, spec, leaf, bindings, pending)
                findings += found
                seen += saw
        # Names left unbound here belong to an argument that was not passed.
        findings += settle(pending, bindings)[0]
        if not findings:
            findings = owner._learn(seen, bindings)
            if not findings and owner._settled(seen):
                sites = [owner._sites[name] for name, _, _ in seen]
                owner._remember(key, (sites, dict(bindings)))
        owner._emit(findings)
        return key, bindings


def sizes(tensor: Any, spec: str | Spec) -> dict[str, Size]:
    """The sizes of the named axes: ``sizes(x, "b t d")["t"]``.

    A tensor that does not fit raises :class:`AxisError`. This depends on neither
    the guard's settings nor its scope, so the program can rely on the result.
    """
    parsed = _as_spec(spec)
    if not is_tensor(tensor):
        raise TypeError(f"sizes() needs a tensor, got {type(tensor).__name__}")
    bindings: Bindings = {}
    pending: list[Pending] = []
    findings = match("sizes()", parsed, signature(tensor), bindings, pending)
    late, unbound = settle(pending, bindings)
    if findings or late:
        raise AxisError(findings + late)
    if unbound:
        raise SpecError(f"'{parsed}' uses unbound axes: {', '.join(unbound)}")
    return {name: bound[0] for name, bound in bindings.items()}


class Watch:
    """The hooks installed by :meth:`Guard.watch`."""

    def __init__(self, handles: list[Any]) -> None:
        self._handles = handles

    def __len__(self) -> int:
        return len(self._handles)

    def remove(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    def __enter__(self) -> Watch:  # noqa: PYI034
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


class Batches(Generic[T]):
    """An iterable of batches that is observed while it is read.

    Everything else, such as ``len()`` and ``dataset``, comes from the loader.
    """

    def __init__(
        self, owner: Guard, loader: Iterable[T], name: str, varying: Sequence[int]
    ) -> None:
        self._owner = owner
        self._loader = loader
        self._name = name
        self._varying = varying

    def __iter__(self) -> Iterator[T]:
        owner = self._owner
        for batch in self._loader:
            if owner.enabled and owner._due(self._name):
                owner._observe_all(batch, self._name, self._varying)
            yield batch

    def __len__(self) -> int:
        return len(self._loader)  # type: ignore[arg-type]

    def __getattr__(self, attribute: str) -> Any:
        if attribute.startswith("__") or attribute == "_loader":  # copying and pickling
            raise AttributeError(attribute)
        return getattr(self._loader, attribute)


def _as_spec(value: str | Spec) -> Spec:
    return value if isinstance(value, Spec) else make_spec(value)


def _as_tree(value: Any) -> Any:
    """Parse every spec in a nested structure. None means "do not check"."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: _as_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_as_tree(item) for item in value)
    return _as_spec(value)


def _relax(tree: Any, varying: set[str]) -> Any:
    """Mark the named axes in ``varying`` as dynamic throughout a spec tree."""
    if isinstance(tree, Spec):
        axes = tuple(replace(a, dynamic=a.dynamic or a.text in varying) for a in tree.axes)
        return replace(tree, axes=axes)
    if isinstance(tree, dict):
        return {key: _relax(item, varying) for key, item in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_relax(item, varying) for item in tree)
    return tree


def _specs_in(tree: Any) -> Iterator[Spec]:
    if isinstance(tree, Spec):
        yield tree
    elif isinstance(tree, dict):
        for item in tree.values():
            yield from _specs_in(item)
    elif isinstance(tree, tuple):
        for item in tree:
            yield from _specs_in(item)


def _require_bound(label: str, trees: Sequence[Any]) -> None:
    specs = [spec for tree in trees for spec in _specs_in(tree)]
    bound = {name for spec in specs for name in spec.binds}
    missing = sorted({name for spec in specs for name in spec.needs} - bound)
    if missing:
        raise SpecError(f"{label}: no spec binds the axes {', '.join(missing)}")


def _key(site: str, tree: Any, value: Any) -> Any:
    """A hashable summary of the parts of ``value`` that ``tree`` looks at."""
    if isinstance(tree, Spec):
        return (site, signature(value)) if is_tensor(value) else (site, type(value))
    if isinstance(tree, dict) and isinstance(value, Mapping):
        return tuple(_key(site, sub, value.get(k, _MISSING)) for k, sub in tree.items())
    if isinstance(tree, tuple) and isinstance(value, (tuple, list)):
        return (len(value), *(_key(site, sub, v) for sub, v in zip(tree, value)))
    return (site, type(value))


def _pair(
    site: str, tree: Any, value: Any, findings: list[Finding]
) -> Iterator[tuple[str, Spec, Any]]:
    """Walk a spec tree and a value together, noting structural mismatches."""
    if tree is None:
        return
    if isinstance(tree, Spec):
        yield site, tree, value
        return
    if isinstance(tree, dict):
        if not isinstance(value, Mapping):
            got = type(value).__name__
            findings.append(
                Finding(MISMATCH, site, "type", "mapping", got, f"expected a mapping, got {got}")
            )
            return
        for key, sub in tree.items():
            if key in value:
                yield from _pair(f"{site}[{key!r}]", sub, value[key], findings)
            else:
                findings.append(
                    Finding(MISMATCH, site, repr(key), "present", "missing", f"no key {key!r}")
                )
        return
    if not isinstance(value, (tuple, list)) or len(value) != len(tree):
        got = type(value).__name__
        if isinstance(value, (tuple, list)):
            got += f" of {len(value)}"
        want = f"sequence of {len(tree)}"
        findings.append(Finding(MISMATCH, site, "type", want, got, f"expected a {want}, got {got}"))
        return
    for i, (sub, item) in enumerate(zip(tree, value)):
        yield from _pair(f"{site}[{i}]", sub, item, findings)


def _annotated_specs(fn: Callable[..., Any], strict: bool) -> dict[str, Any]:
    try:
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception as err:
        if strict:
            raise SpecError(f"cannot read the type hints of {fn.__qualname__}: {err}") from err
        return {}
    out: dict[str, Any] = {}
    for name, hint in hints.items():
        found = _spec_from_hint(hint)
        if found is not None:
            out["returns" if name == "return" else name] = found
    return out


def _spec_from_hint(hint: Any) -> Spec | None:
    metadata = getattr(hint, "__metadata__", None)
    if metadata is not None:
        for item in metadata:
            if isinstance(item, (str, Spec)):
                return _as_spec(item)
        return None
    options = typing.get_args(hint)
    if type(None) in options:  # Optional[Annotated[...]]
        for option in options:
            found = _spec_from_hint(option)
            if found is not None:
                return Spec(found.text, found.axes, found.dtype, found.device, True)
    return None


def _caller() -> str:
    """file:line of the nearest frame outside this package."""
    frame = sys._getframe(1)
    while frame.f_back is not None and (
        _is_own(frame.f_code.co_filename) or frame.f_code.co_filename == contextlib.__file__
    ):
        frame = frame.f_back
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"


def _is_own(filename: str) -> bool:
    return os.path.abspath(filename).startswith(_PACKAGE + os.sep)


def _stacklevel() -> int:
    """The level, seen from ``_emit``, of the first frame outside this package."""
    level = 1
    frame = sys._getframe(1)
    while frame.f_back is not None and _is_own(frame.f_code.co_filename):
        frame = frame.f_back
        level += 1
    return level
