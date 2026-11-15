import numpy as np

from fletcher_reeves.line_search import line_search


def fletcher_reeves(f, grad, x0, tol=1e-6, max_iter=5000):
    """Minimize f starting from x0. Returns the final point and the history of every iteration."""
    x = np.array(x0, dtype=float)
    g = grad(x)
    d = -g                                    # first step: straight downhill
    history = [{"loss": f(x), "grad_norm": np.linalg.norm(g), "step": 0.0}]

    for k in range(1, max_iter + 1):
        if np.linalg.norm(g) < tol:           # gradient ~ 0: we are at the minimum
            break

        t = line_search(f, x, d)              # how far to go along d
        x = x + t * d
        g_new = grad(x)

        beta = (g_new @ g_new) / (g @ g)      # Fletcher-Reeves formula
        d = -g_new + beta * d

        # restart with plain downhill every len(x) steps, or if d no longer points downhill
        if k % len(x) == 0 or g_new @ d >= 0:
            d = -g_new

        g = g_new
        history.append({"loss": f(x), "grad_norm": np.linalg.norm(g), "step": t})

    return x, history
