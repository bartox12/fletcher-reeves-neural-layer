import numpy as np
from scipy.optimize import minimize

from fletcher_reeves.data import load_samples
from fletcher_reeves.loss import Loss
from fletcher_reeves.optimizer import fletcher_reeves

X, y = load_samples()
loss = Loss(X, y)


def test_matches_scipy():
    x0 = np.zeros(8)
    x, history = fletcher_reeves(loss.value, loss.gradient, x0)
    reference = minimize(loss.value, x0, jac=loss.gradient, method="BFGS", options={"gtol": 1e-10})

    assert history[-1]["grad_norm"] < 1e-6
    np.testing.assert_allclose(x, reference.x, atol=1e-6)
