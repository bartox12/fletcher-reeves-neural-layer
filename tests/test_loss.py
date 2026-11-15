import numpy as np

from fletcher_reeves.data import load_samples
from fletcher_reeves.gradient_check import numerical_gradient
from fletcher_reeves.loss import Loss

X, y = load_samples()
loss = Loss(X, y)


def test_gradient_matches_numerical_estimate():
    for seed in range(5):
        p = np.random.default_rng(seed).normal(size=8)
        np.testing.assert_allclose(
            loss.gradient(p), numerical_gradient(loss.value, p), rtol=1e-6, atol=1e-6
        )
