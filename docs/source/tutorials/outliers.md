---
file_format: mystnb
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Observation outliers

Gross observation errors can strongly affect an ordinary least-squares fit.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

from regressioninc import LeastSquares

rng = np.random.default_rng(12)
predictors = rng.normal(size=(80, 2)) + 1j * rng.normal(size=(80, 2))
expected = np.array([1 + 0.5j, -2 + 1j])
observations = predictors @ expected
contaminated = observations.copy()
contaminated[:5] += 30 - 20j
clean_estimator = LeastSquares().fit(predictors, observations)
outlier_estimator = LeastSquares().fit(predictors, contaminated)
np.linalg.norm(outlier_estimator.coef_ - expected)
```

```{code-cell} ipython3
fig, axis = plt.subplots()
axis.scatter(contaminated.real, contaminated.imag, s=12)
axis.set(xlabel="real", ylabel="imaginary", title="Contaminated observations")
fig
```
