---
file_format: mystnb
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Random noise

Ordinary least squares estimates coefficients in the presence of Gaussian
measurement noise.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

from regressioninc import LeastSquares

rng = np.random.default_rng(7)
predictors = rng.normal(size=(100, 2)) + 1j * rng.normal(size=(100, 2))
expected = np.array([0.5 + 2j, -3 - 1j])
clean = predictors @ expected
noise = rng.normal(scale=0.4, size=100) + 1j * rng.normal(scale=0.4, size=100)
observations = clean + noise
estimator = LeastSquares().fit(predictors, observations)
estimator.coef_
```

```{code-cell} ipython3
fig, axis = plt.subplots()
axis.scatter(clean.real, observations.real - clean.real, s=10)
axis.set(xlabel="clean real observation", ylabel="real residual")
fig
```
