import numpy as np

L2 = 0.5     # strength of the L2 penalty
L1 = 2.0     # strength of the smooth L1 penalty
EPS = 1e-4   # keeps sqrt(w^2 + EPS) smooth at w = 0


def split(p):
    """p holds all 8 parameters: [w1, w2, w3, w4, b1, b2, b3, b4]."""
    return p[:4], p[4:]


class Loss:
    """f = sum_k r_k^4  +  L2 * sum_j (w_j^2 + b_j^2)  +  L1 * sum_j sqrt(w_j^2 + EPS)

    where r_k = prediction_k - y_k is the error on sample k.
    """

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def predict(self, p):
        """Prediction for every sample: sum_j (w_j * x_kj + b_j)."""
        w, b = split(p)
        return self.X @ w + b.sum()

    def value(self, p):
        w, b = split(p)
        r = self.predict(p) - self.y
        return np.sum(r**4) + L2 * np.sum(w**2 + b**2) + L1 * np.sum(np.sqrt(w**2 + EPS))

    def gradient(self, p):
        w, b = split(p)
        r = self.predict(p) - self.y
        c = 4 * r**3                                   # derivative of r^4

        grad_w = self.X.T @ c + 2 * L2 * w + L1 * w / np.sqrt(w**2 + EPS)
        grad_b = c.sum() + 2 * L2 * b
        return np.concatenate([grad_w, grad_b])
