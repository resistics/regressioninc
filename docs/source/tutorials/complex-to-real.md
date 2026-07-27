---
file_format: mystnb
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Convert a complex problem to real form

A complex problem can be represented by interleaving the real and imaginary
equations. The corresponding real coefficients can then be recombined.

```{code-cell} ipython3
import numpy as np

from regressioninc import (
    LeastSquares,
    complex_problem_to_real,
    real_coefficients_to_complex,
)

predictors = np.array(
    [[1 + 2j, 3 - 1j], [2 - 4j, -1 + 3j], [5 + 1j, 2 + 2j]]
)
expected = np.array([2 - 1j, -3 + 4j])
observations = predictors @ expected
real_predictors, real_observations = complex_problem_to_real(
    predictors, observations
)
estimator = LeastSquares().fit(real_predictors, real_observations)
coefficients = real_coefficients_to_complex(estimator.coef_)
np.testing.assert_allclose(coefficients, expected)
coefficients
```
