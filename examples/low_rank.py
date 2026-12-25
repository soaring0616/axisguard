"""The same weight error can be harmless or ruinous.

One layer is compressed with a rank-8 SVD. Every shape stays right and the weight
error is a single number, yet its effect depends on the inputs the layer meets.
Run with: python examples/low_rank.py  (needs numpy)
"""

import numpy as np

import axisguard as ag

rng = np.random.default_rng(0)
SIZE, RANK = 64, 8

u, _ = np.linalg.qr(rng.standard_normal((SIZE, SIZE)))
v, _ = np.linalg.qr(rng.standard_normal((SIZE, SIZE)))
spectrum = np.where(np.arange(SIZE) < RANK, 1.0, 0.1)
weight = u @ np.diag(spectrum) @ v.T


def compress(w, name):
    a, s, b = np.linalg.svd(w, full_matrices=False)
    a, s, b = a[:, :RANK], s[:RANK], b[:RANK]
    errors = ag.check_svd(w, a, s, b, name=name)
    print(f"{name}: rounding {errors['residual']:.1e}, weight error {errors['error']:.0%}")
    return (a * s) @ b


small = compress(weight, "compress")

# Inputs mostly along the directions that were kept, then mostly along the others.
kept = rng.standard_normal((500, SIZE)) * np.where(np.arange(SIZE) < RANK, 1, 0.1) @ v.T
lost = rng.standard_normal((500, SIZE)) * np.where(np.arange(SIZE) < RANK, 0.01, 1) @ v.T

for name, x in (("inputs like training", kept), ("shifted inputs", lost)):
    error = ag.compare(lambda x: x @ weight.T, lambda x: x @ small.T, x, max_error=0.1, name=name)[
        "error"
    ]
    print(f"{name}: output error {error:.0%}")

print(ag.report())
