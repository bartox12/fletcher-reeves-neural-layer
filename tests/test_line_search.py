import numpy as np

from fletcher_reeves.line_search import line_search


def test_finds_minimum_of_parabola():
    # f(x) = (x - 3)^2, starting at 0 and looking in the +1 direction: best step is 3.
    f = lambda x: (x[0] - 3) ** 2
    t = line_search(f, np.array([0.0]), np.array([1.0]))
    assert abs(t - 3) < 1e-8
