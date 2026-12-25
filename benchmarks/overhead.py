"""Time added per call. Run with: python benchmarks/overhead.py  (needs numpy)"""

import timeit

import numpy as np

from axisguard import Guard

N = 100_000
x, y = np.zeros((2, 5, 16), "float32"), np.zeros((2, 7, 16), "float32")


def plain(a, b):
    return a


def cost(fn):
    return min(timeit.repeat(fn, number=N, repeat=5)) / N * 1e6


if __name__ == "__main__":
    g = Guard()
    guarded = g.guard(a="b t d", b="b s d", returns="b t d")(plain)
    base = cost(lambda: plain(x, y))
    print(f"guard, 2 args + return   {cost(lambda: guarded(x, y)) - base:6.2f} us")
    print(f"observe                  {cost(lambda: g.observe(x, 's')):6.2f} us")
    print(f"check                    {cost(lambda: g.check(x, 'b t d', name='c')):6.2f} us")
    g.configure(every=100)
    print(f"guard, every=100         {cost(lambda: guarded(x, y)) - base:6.2f} us")
    g.configure(enabled=False)
    print(f"guard, disabled          {cost(lambda: guarded(x, y)) - base:6.2f} us")
