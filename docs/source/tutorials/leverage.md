---
file_format: mystnb
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Leverage points

Large predictor values have high leverage. With internally consistent
observations they still identify the same exact coefficients.

```{code-cell} ipython3
import numpy as np

from regressioninc import LeastSquares

rng = np.random.default_rng(31)
predictors = rng.normal(size=(40, 2)) + 1j * rng.normal(size=(40, 2))
predictors[:3] *= 50
expected = np.array([0.75 + 1j, -1.5 + 0.25j])
observations = predictors @ expected
estimator = LeastSquares().fit(predictors, observations)
np.testing.assert_allclose(estimator.coef_, expected)
estimator.coef_
```
