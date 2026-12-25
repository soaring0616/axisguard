"""Run with: python examples/attention.py  (needs numpy)"""

import numpy as np

import axisguard as ag


@ag.guard(q="~b t d", k="b s d", v="b s d", mask="?b s", returns="b t d")
def attention(q, k, v, mask=None):
    scores = ag.check(q @ k.swapaxes(-1, -2), "b t s", name="scores")
    if mask is not None:
        scores = np.where(mask[:, None, :], scores, -1e9)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    return (weights / weights.sum(-1, keepdims=True)) @ v


def tensor(*shape):
    return np.random.default_rng(0).random(shape, dtype="float32")


if __name__ == "__main__":
    attention(tensor(2, 5, 16), tensor(2, 7, 16), tensor(2, 7, 16))

    # Another batch size is fine (~b). A new sequence length is drift: a warning.
    attention(tensor(4, 6, 16), tensor(4, 7, 16), tensor(4, 7, 16))

    # A transposed key is an error, raised before the matmul can fail obscurely.
    try:
        attention(tensor(2, 5, 16), tensor(2, 16, 7), tensor(2, 7, 16))
    except ag.AxisError as err:
        print(err, end="\n\n")

    print(ag.report())
