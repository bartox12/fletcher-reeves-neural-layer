import numpy as np


def numerical_gradient(f, p, h=1e-6):
    """Estimate the gradient of f at p by nudging each entry of p by +h and -h."""
    g = np.zeros_like(p)
    for i in range(len(p)):
        nudge = np.zeros_like(p)
        nudge[i] = h
        g[i] = (f(p + nudge) - f(p - nudge)) / (2 * h)
    return g
