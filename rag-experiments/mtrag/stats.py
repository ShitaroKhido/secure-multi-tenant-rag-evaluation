"""Small, dependency-free statistics helpers."""
from __future__ import annotations

import math
import random


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Works for 0 and n successes."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def bootstrap_ci(xs: list[float], q: float, iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile-bootstrap interval for the q-th percentile of xs."""
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    r = random.Random(seed)
    est = sorted(percentile([r.choice(xs) for _ in xs], q) for _ in range(iters))
    return (est[int(0.025 * iters)], est[int(0.975 * iters) - 1])
