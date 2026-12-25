# Axisguard

A runtime tensor boundary guard with low-overhead dependencies. It observes real tensors where static shape checking runs out and reports:

- **Drift**: a tensor stopped looking like it did before. An axis, rank, dtype or device that had been constant changed between calls, or between two runs.
- **Mismatch**: a tensor breaks its declared spec: wrong rank, size, dtype, device or structure.
- **Conflict**: one named axis has two different sizes within a single call.
- **Numeric**: a decomposition or a probability distribution is further off than it should be. Only where you ask for it.

The core imports only the standard library. Anything with `.shape` and `.dtype` works; it is tested with NumPy, PyTorch (2.0 or later for `watch`) and JAX. Python 3.10 or later.

```sh
pip install axisguard
```

## Guard a function

```python
import axisguard as ag


@ag.guard(q="~b t d", k="b s d", mask="?b s", returns="b t d")
def attention(q, k, mask=None):
    scores = ag.check(q @ k.mT, "b t s")  # shares b, t, s with the signature
    ...
```

```
AxisError: [conflict] model.attention:k: axis 'd' is 7 here but 16 at model.attention:q;
shape (2, 16, 7) (hint: axes in order (0, 2, 1) would fit 'b s d'; they may be transposed)
```

A bare `@ag.guard` reads hints such as `x: Annotated[Tensor, "b t d"]`. For nested values, nest the specs: `batch={"ids": "b t"}`, `returns=("b t d", None)`. `None` means "not checked". Async functions work; generators do not.

To read sizes by name, use `ag.sizes(x, "b t d")["t"]`. It works whether or not the guard is on.

| Token | Meaning |
|---|---|
| `768` | exactly this size |
| `t` | named axis: equal everywhere in the call, and watched for drift |
| `~b` | named axis that is expected to vary between calls, so it never drifts |
| `_` | any size |
| `...` / `*batch` | any number of axes, anonymous or named |
| `h*w`, `d//2` | arithmetic on named axes, without spaces |
| `?` at the start | the value may be `None` |

For dtype and device, use `ag.spec("b t", dtype="float", device="cuda")`. A dtype is an exact name (`"float32"`) or a family (`"float"`, `"int"`, `"uint"`, `"complex"`).

## Watch without a spec

```python
ag.observe(x, "encoder.out")  # one tensor

with ag.watch(model, include="layers.*"):  # inputs and outputs of torch submodules
    model(batch)

print(ag.report())

for batch in ag.batches(loader):  # what a DataLoader yields
    ...
```

`varying=(0,)` on `observe` and `watch` accepts any batch size; `batches` does so by default.

The first observation of a site is its baseline. With `ag.configure(warmup=20)` it learns from 20, and whatever varies during those is treated as normal.

## Check numerical error

Shapes can all be right while the numbers have gone wrong.

```python
ag.check_svd(a, u, s, vh, max_error=0.01)  # full or truncated
ag.check_qr(a, q, r)
ag.check_cp(a, weights, factors, max_error=0.05)
ag.check_tucker(a, core, factors, max_error=0.05)
ag.check_close(rebuilt, a, max_error=0.05)  # any other reconstruction
ag.check_prob(p, axis=-1)  # sums to 1, none negative; log=True for log p
ag.check_cov(c)  # symmetric, positive semidefinite

ag.compare(model, small_model, x, max_error=0.05)  # run both, compare the outputs
```

There are two kinds of error. **Rounding error** has a default limit, `tol`, taken from the dtype and size. **Approximation error**, such as from truncation, is intended, so it only has a limit if you give `max_error`; without one it is recorded. `check_svd` tells them apart: a truncated SVD with correct singular vectors passes, one with lost orthogonality does not. Randomized SVDs need a larger `tol`.

How much approximation error is acceptable depends on the model, not on the number. In `examples/low_rank.py` one compressed weight, 25% off, changes the output by 3% on some inputs and 100% on others. Use `compare` on real inputs to choose `max_error`.

Every check returns its errors as a dict. They are also saved in the baseline, and growing to 10 times the baseline is drift. NumPy, PyTorch and JAX are supported; in JAX, call these outside `jit`.

These checks read values, so they cost arithmetic and make a GPU wait. Products of large matrices are estimated from 16 random vectors, typically within 20%; `probes=0` is exact. `every=100` checks one call in 100.

## Training frameworks

```python
from axisguard.integrations.lightning import AxisGuardCallback  # or
from axisguard.integrations.transformers import AxisGuardCallback

Trainer(..., callbacks=[AxisGuardCallback(include="layers.*", save_to="train.json")])
```

It watches the model while training and ignores changes in batch size. `baseline="train.json"` compares with an earlier run. With Transformers, pass `varying=(0, 1)` if each batch is padded to its own length.

## Compare runs

```python
ag.save("train.json")  # after training
ag.load("train.json")  # when serving: the first odd tensor is already drift
```

```sh
axisguard show train.json
axisguard diff train.json serve.json   # exits 1 on drift, 2 on a bad file
```

`check()` calls without a `name` are identified by file and line, so give a name to those you want to compare.

## Snapshot tests

Installing Axisguard adds an `axis_guard` fixture to pytest. It is the default guard, emptied for that test, so it also sees any code decorated with `@ag.guard`.

```python
def test_encoder(axis_guard):
    with axis_guard.watch(encoder, "encoder"):
        encoder(torch.zeros(2, 16, 512))
```

```sh
pytest --axisguard-update   # save shapes and dtypes to axisguard_snapshots.json; commit it
pytest                      # fails when they change
```

```
tensors differ from axisguard_snapshots.json:
  [drift] encoder:out: axis2 was 512, now 256
If this is intended, run pytest --axisguard-update
```

Devices are left out, so a snapshot made on a GPU holds on a CPU runner. Unnamed `check()` calls are left out too. Updating works with `pytest-xdist` and only touches the tests that ran. Set `axisguard_snapshots` in the pytest configuration to move the file.

## JAX

Under `jit`, checks run while tracing and cost nothing afterwards. Tracers have no device, so device specs are skipped there. Under `vmap`, a function sees one example without the batch axis.

## Configure

```python
ag.configure(on_mismatch="raise", on_drift="warn", warmup=1, every=1)  # the defaults
```

- Actions are `raise`, `warn`, `log`, `record` (only in `ag.report()`) or a function taking a `Finding`. `warn` and `log` speak once per distinct problem; `count` in the report has the total. `on_mismatch` also covers conflicts, and `on_numeric` (default `warn`) covers numerical errors.
- `every=100` checks one call in 100. Inline checks inside a guarded function are sampled together with it.
- `ag.disabled()` is a context manager that turns everything off.
- `AXISGUARD=off|raise|warn|log|record` and `AXISGUARD_DRIFT` / `AXISGUARD_NUMERIC=raise|warn|log|record` set the starting values from the environment.
- `ag.Guard(...)` makes an independent guard with the same methods.

## Overhead

Signatures already found clean are cached, so a repeated shape costs a lookup. Apart from the numerical checks, values are never read, so nothing waits on the GPU. On an Apple M5 with Python 3.12, `benchmarks/overhead.py` gives:

| | Added per call |
|---|---|
| `guard`, two arguments and a return | 2.0 us |
| `observe` | 0.24 us |
| `check` | 3.3 us |
| `guard` with `every=100` | 0.25 us |
| `guard`, disabled | 0.04 us |

## Compared with other packages

If all you need is to declare shapes and check them, established packages do that well: [jaxtyping](https://github.com/patrick-kidger/jaxtyping) in type annotations, [tensorguard](https://github.com/Michedev/tensorguard) with inline templates. Axisguard also checks declared shapes, but its focus is on what a declaration misses: tensors that change between calls, runs or machines, and results that have the right shape and the wrong numbers.

## Limits

- Values are only checked by the numerical checks you call.
- Observation counts are approximate when several threads share a site.
- An unknown device is not checked.
- A parameter left at its default is not checked.

## Develop

```sh
pip install -e '.[dev]' && pytest && mypy && ruff check .
```

Tests for PyTorch, JAX, Lightning and Transformers are skipped when those are not installed.

## License

MIT
