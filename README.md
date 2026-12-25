# Axisguard

A runtime tensor boundary guard with low-overhead dependencies. It observes real tensors where static shape checking runs out and reports:

- **Drift**: a tensor stopped looking like it did before. An axis, rank, dtype or device that had been constant changed between calls, or between two runs.
- **Mismatch**: a tensor breaks its declared spec: wrong rank, size, dtype, device or structure.
- **Conflict**: one named axis has two different sizes within a single call.

The core imports only the standard library. Anything with `.shape` and `.dtype` works; it is tested with NumPy, PyTorch (2.0 or later for `watch`) and JAX. Python 3.10 or later.

```sh
pip install -e .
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
```

The first observation of a site is its baseline. With `ag.configure(warmup=20)` it learns from 20, and whatever varies during those is treated as normal.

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

- Actions are `raise`, `warn`, `log`, `record` (only in `ag.report()`) or a function taking a `Finding`. `warn` and `log` speak once per distinct problem; `count` in the report has the total. `on_mismatch` also covers conflicts.
- `every=100` checks one call in 100.
- `ag.disabled()` is a context manager that turns everything off.
- `AXISGUARD=off|raise|warn|log|record` and `AXISGUARD_DRIFT=raise|warn|log|record` set the starting values from the environment.
- `ag.Guard(...)` makes an independent guard with the same methods.

## Overhead

Signatures already found clean are cached, so a repeated shape costs a lookup. Values are never read, so nothing waits on the GPU. On an Apple M5 with Python 3.12, `benchmarks/overhead.py` gives:

| | Added per call |
|---|---|
| `guard`, two arguments and a return | 2.0 us |
| `observe` | 0.24 us |
| `check` | 3.3 us |
| `guard` with `every=100` | 0.18 us |
| `guard`, disabled | 0.04 us |

## Limits

- Only shapes, dtypes and devices are checked, never values.
- Observation counts are approximate when several threads share a site.
- An unknown device is not checked.
- A parameter left at its default is not checked.

## Develop

```sh
pip install -e '.[dev]' && pytest && mypy && ruff check .
```

The PyTorch and JAX tests are skipped when those are not installed.

## License

MIT
