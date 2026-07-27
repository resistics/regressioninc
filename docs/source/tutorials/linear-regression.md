---
file_format: mystnb
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Complex linear regression

A complex linear model uses the same matrix relationship as a real model. An
intercept is represented by an explicit column of ones.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

from regressioninc import LeastSquares, add_intercept

values = np.linspace(-3, 3, 25)
predictors = (values + 1j * values[::-1]).reshape(-1, 1)
design = add_intercept(predictors)
expected = np.array([2 - 0.5j, 4 + 3j])
observations = design @ expected
estimator = LeastSquares().fit(design, observations)
np.testing.assert_allclose(estimator.coef_, expected)
estimator.coef_
```

```{code-cell} ipython3
fig, axis = plt.subplots()
axis.scatter(observations.real, observations.imag, label="observations")
axis.scatter(
    estimator.predict(design).real,
    estimator.predict(design).imag,
    marker="x",
    label="prediction",
)
axis.set(xlabel="real", ylabel="imaginary")
axis.legend()
fig
```
