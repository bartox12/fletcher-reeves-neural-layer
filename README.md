# Fletcher-Reeves Neural Layer

Can a conjugate gradient method written from scratch in NumPy (Fletcher-Reeves directions, golden section line
search) train a small regularized linear layer to the same optimum as SciPy's BFGS?

![Gradient norm per iteration, and predictions vs targets](assets/results.png)

## What's inside

| Part | What it does |
|---|---|
| [`optimizer.py`](src/fletcher_reeves/optimizer.py) | `fletcher_reeves(f, grad, x0)`: the conjugate gradient loop with restarts; works for any differentiable function |
| [`line_search.py`](src/fletcher_reeves/line_search.py) | step size: bracket the minimum by doubling, then shrink it with golden section search |
| [`loss.py`](src/fletcher_reeves/loss.py) | the loss (quartic error, L2 and smooth L1 penalties) and its hand-derived gradient |
| [`gradient_check.py`](src/fletcher_reeves/gradient_check.py) | central-difference gradient, used to check the formula |
| [`notebooks/main.ipynb`](notebooks/main.ipynb) | runs everything: training, gradient check, random starts, comparison with SciPy, plots |
| [`tests/`](tests) | line search on a parabola, gradient vs numerical estimate, optimizer vs SciPy |

## Headline results

All numbers come from the notebook.

- **Same optimum as SciPy.** Starting from all parameters at 0, the loss falls from 4106.92 to 9.366864. SciPy's
  BFGS reaches the same loss to 12 decimal places, and the largest difference between the two parameter vectors
  is 3.6×10⁻⁷.
- **Same answer from anywhere.** Five random starting points all end at loss 9.3668641441. The loss is convex,
  so its minimum is unique.
- **The gradient formula is right.** At a random point all 8 components match a central-difference estimate to
  5 decimals.
- **Fast start, slow finish.** From zero the loss is within 0.06 of the minimum after 9 iterations, but reaching
  the stopping rule ‖∇f‖ < 10⁻⁶ takes 253 iterations (83 to 389 from the random starts). Near the minimum the
  loss is flat to machine precision, so the line search works on rounding noise: the left panel shows the
  gradient stalling just above the tolerance.
- **Fitted parameters:**

| j | w_j | b_j |
|---|---:|---:|
| 1 | 0.135607 | 0.453744 |
| 2 | −0.294541 | 0.453744 |
| 3 | 0.898481 | 0.453744 |
| 4 | 0.857903 | 0.453744 |

  The biases are equal because they enter the fit only through their sum, and the L2 penalty splits that sum
  evenly.

## Method

**The problem.** A layer with 4 weights $w_j$ and 4 biases $b_j$ predicts $\hat y_k = \sum_j (w_j x_{k,j} + b_j)$
for 30 samples with four inputs each. The 8 parameters minimize

$$
f(\mathbf w,\mathbf b)=\sum_{k=1}^{30}\big(\hat y_k-y_k\big)^4
+0.5\sum_{j=1}^{4}(w_j^2+b_j^2)
+2.0\sum_{j=1}^{4}\sqrt{w_j^2+10^{-4}}
$$

The 4th power punishes large errors much more than a squared error; the L2 term keeps all parameters small; the
last term is a smooth version of $|w_j|$ that pushes weights toward zero while keeping the gradient defined at 0.

**The algorithm.** Each iteration:

1. **Line search.** Minimize $\varphi(t) = f(p + t\,d)$ over the step size $t$: double $t$ until $\varphi$ starts
   rising, then shrink that interval with golden section search, which keeps 61.8% of it each round.
2. **Move.** $p \leftarrow p + t\,d$.
3. **New direction.** $d \leftarrow -\nabla f(p) + \beta\,d$ with
   $\beta = \|\nabla f_{\text{new}}\|^2 / \|\nabla f_{\text{old}}\|^2$ (Fletcher-Reeves). Remembering the previous
   direction avoids the zig-zag of plain steepest descent.
4. **Restart.** Reset $d$ to $-\nabla f$ every 8 iterations (the number of parameters), or whenever $d$ stops
   pointing downhill.

The loop stops when $\|\nabla f\| < 10^{-6}$.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bartox12/fletcher-reeves-neural-layer.git
cd fletcher-reeves-neural-layer
uv sync          # create .venv and install the package
uv run pytest    # run the tests
uv run --with jupyterlab jupyter lab notebooks/main.ipynb
```

Without uv: `pip install -r requirements.txt`. The optimizer also works on its own:

```python
import numpy as np
from fletcher_reeves.data import load_samples
from fletcher_reeves.loss import Loss
from fletcher_reeves.optimizer import fletcher_reeves

X, y = load_samples()
loss = Loss(X, y)
x, history = fletcher_reeves(loss.value, loss.gradient, x0=np.zeros(8))
```

## Repository layout

```
├── data/samples.csv           30 training samples (x1..x4, y)
├── notebooks/main.ipynb       training, checks, plots
├── src/fletcher_reeves/
│   ├── data.py                load_samples()
│   ├── loss.py                Loss: value and gradient
│   ├── line_search.py         bracketing + golden section search
│   ├── optimizer.py           fletcher_reeves()
│   └── gradient_check.py      numerical_gradient()
├── tests/                     pytest unit tests
└── assets/results.png         figure used in this README
```

## Limitations

- **A small, convex problem.** The biases enter only through their sum, so this is a linear regression with
  5 effective parameters on 30 samples. It says nothing about training real neural networks (non-convex,
  many parameters, mini-batches), where conjugate gradient is rarely used.
- **The stopping rule sits at the precision floor.** For this loss, a gradient of 10⁻⁶ is about as small as the
  line search can still act on, so most iterations make no visible progress, and their exact number depends on
  rounding and can differ between computers. A relative tolerance, or stopping when the loss stops changing,
  would end the run much earlier.
- **No cost comparison.** The notebook checks that the answer matches BFGS but does not count function and
  gradient evaluations; a golden section search down to a step tolerance of 10⁻¹² is expensive per iteration.
