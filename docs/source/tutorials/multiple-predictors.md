---
file_format: mystnb
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Multiple predictors

Each predictor occupies one column. Coefficients remain complex even when
several signals contribute to one observation vector.

```{code-cell} ipython3
import numpy as np

from regressioninc import LeastSquares, add_intercept

rng = np.random.default_rng(42)
predictors = rng.normal(size=(60, 3)) + 1j * rng.normal(size=(60, 3))
design = add_intercept(predictors)
expected = np.array([0.5 + 2j, -3 - 1j, 1.5 - 0.25j, 20 + 20j])
observations = design @ expected
estimator = LeastSquares().fit(design, observations)
np.testing.assert_allclose(estimator.coef_, expected)
estimator.rank_, estimator.residual_sum_squares_
```
