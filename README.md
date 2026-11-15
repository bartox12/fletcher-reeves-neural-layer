# Fletcher-Reeves Neural Layer

Training a single linear layer with the **Fletcher-Reeves conjugate gradient method**, using **golden section search** to pick each step size. Written from scratch in NumPy, with no optimizer libraries.

![Convergence and predictions](assets/results.png)

## The problem

A layer with 4 weights $w_j$ and 4 biases $b_j$ maps four inputs to one output. Its 8 parameters are fit to 30 samples by minimizing a quartic loss with smooth elastic-net regularization:

$$
f(\mathbf w,\mathbf b)=\sum_{k=1}^{30}\Big(\sum_{j=1}^{4}(w_j x_{k,j}+b_j)-y_k\Big)^4
+0.5\sum_{j=1}^{4}(w_j^2+b_j^2)
+2.0\sum_{j=1}^{4}\sqrt{w_j^2+10^{-4}}
$$

- **Quartic fit error:** penalizes large errors much more heavily than squared error.
- **L2 term:** keeps parameters small.
- **Smooth L1 term:** a differentiable stand-in for $|w_j|$ that pushes weights toward zero.

## Project structure

```
├── data/
│   └── samples.csv            30 training samples (x1..x4, y)
├── notebooks/
│   └── main.ipynb             runs everything: training, checks, plots
├── src/fletcher_reeves/
│   ├── data.py                load_samples()
│   ├── loss.py                Loss: value and gradient
│   ├── line_search.py         golden section search for the step size
│   ├── optimizer.py           fletcher_reeves()
│   └── gradient_check.py      numerical_gradient(), for checking the gradient
├── tests/
└── assets/
    └── results.png
```

## Quickstart

```bash
uv sync          # create .venv and install the package
uv run pytest    # run the tests
```

Then open `notebooks/main.ipynb` in VS Code with the `.venv` kernel and run all cells, or:

```bash
uv run --with jupyterlab jupyter lab notebooks/main.ipynb
```

Without uv: `pip install -r requirements.txt`.

### Using it from Python

```python
import numpy as np
from fletcher_reeves.data import load_samples
from fletcher_reeves.loss import Loss
from fletcher_reeves.optimizer import fletcher_reeves

X, y = load_samples()
loss = Loss(X, y)
x, history = fletcher_reeves(loss.value, loss.gradient, x0=np.zeros(8))
```

`fletcher_reeves(f, grad, x0)` works with any differentiable function: pass the function, its gradient and a starting point.

## How it works

Each iteration:

1. **Line search.** Minimize $\varphi(t) = f(p + t\,d)$ over the step size $t$. First double $t$ until $\varphi$ starts rising (bracketing). Then shrink that interval with golden section search, which keeps 61.8% of it each round.
2. **Move.** $p \leftarrow p + t\,d$
3. **New direction.** $d \leftarrow -\nabla f(p) + \beta\,d$, with $\beta = \|\nabla f_{\text{new}}\|^2 / \|\nabla f_{\text{old}}\|^2$ (Fletcher-Reeves). This avoids the zig-zagging of plain steepest descent.
4. **Restart.** Reset $d$ to $-\nabla f$ every $n$ iterations ($n$ = number of variables), or whenever $d$ stops pointing downhill.

The loop stops when $\|\nabla f\| < 10^{-6}$.

## Results

Starting from all parameters = 0:

| j | $w_j$ | $b_j$ |
|---|---|---|
| 1 | 0.135607 | 0.453744 |
| 2 | −0.294541 | 0.453744 |
| 3 | 0.898481 | 0.453744 |
| 4 | 0.857903 | 0.453744 |

The minimum loss is **f\* ≈ 9.366864**.

- **SciPy agrees:** BFGS lands on the same point.
- **One minimum:** random starting points all reach the same answer, as expected for a convex loss.
- **Equal biases:** the biases enter the fit term only through their sum, so the regularization splits it evenly between them.
- **Most of the work is early:** the gradient drops below 10⁻⁵ within about 20–40 iterations. The final polishing to 10⁻⁶ takes longer, because by then the loss is flat to machine precision.
