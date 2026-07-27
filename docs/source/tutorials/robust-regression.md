---
file_format: mystnb
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Robust regression

The M-estimate repeatedly applies trimmed-mean residual weights. On
contaminated data it can reduce coefficient error relative to ordinary least
squares.

```{code-cell} ipython3
import numpy as np

from regressioninc import LeastSquares, MEstimate

rng = np.random.default_rng(19)
predictors = rng.normal(size=(100, 2)) + 1j * rng.normal(size=(100, 2))
expected = np.array([1.75 + 0.5j, -2.5 + 1.25j])
noise = rng.normal(scale=0.02, size=100) + 1j * rng.normal(scale=0.02, size=100)
observations = predictors @ expected + noise
observations[:5] += 35 - 30j
ordinary = LeastSquares().fit(predictors, observations)
robust = MEstimate(max_iterations=2, warm_start=True).fit(
    predictors, observations
)
first_result = robust.result_
robust.fit(predictors, observations)
ordinary_error = np.linalg.norm(ordinary.coef_ - expected)
robust_error = np.linalg.norm(robust.coef_ - expected)
assert robust_error < ordinary_error
ordinary_error, robust_error, robust.n_iter_, robust.converged_
```

The second call continues from the first call's coefficients. `first_result`
remains an immutable snapshot of that earlier solution even though `robust`
now contains the later fit.
