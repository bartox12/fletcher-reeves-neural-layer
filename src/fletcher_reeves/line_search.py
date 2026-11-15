import numpy as np

GOLDEN = (np.sqrt(5) - 1) / 2   # 0.618...


def line_search(f, x, d):
    """Return the step size t >= 0 that minimizes f(x + t * d)."""

    def phi(t):
        return f(x + t * d)

    a, b = find_interval(phi)
    return golden_section_search(phi, a, b)


def find_interval(phi, step=1e-4):
    """Keep doubling t while phi goes down. Return an interval [a, b] containing the minimum."""
    left, mid = 0.0, step
    if phi(mid) >= phi(left):
        return left, mid

    right = 2 * mid
    while phi(right) < phi(mid):
        left, mid, right = mid, right, 2 * right
    return left, right


def golden_section_search(phi, a, b, tol=1e-12):
    """Shrink [a, b] around the minimum of phi, keeping 61.8% of it each round."""
    while b - a > tol:
        t1 = b - GOLDEN * (b - a)   # 38.2% of the way across
        t2 = a + GOLDEN * (b - a)   # 61.8% of the way across
        if phi(t1) < phi(t2):
            b = t2                  # minimum is in [a, t2]
        else:
            a = t1                  # minimum is in [t1, b]
    return (a + b) / 2
