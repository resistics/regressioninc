# Getting started

Install RegressionInC from a built distribution or an editable checkout, then
fit a complex-valued problem with the package-level API:

```{doctest}
>>> import numpy as np
>>> from regressioninc import LeastSquares, add_intercept
>>> predictors = np.array([[1 + 1j], [2 - 1j], [3 + 2j]])
>>> predictors = add_intercept(predictors)
>>> observations = predictors @ np.array([2 - 1j, 4 + 3j])
>>> estimator = LeastSquares().fit(predictors, observations)
>>> np.round(estimator.coef_, 8)
array([2.-1.j, 4.+3.j])
>>> np.allclose(estimator.predict(predictors), observations)
True
```

`LeastSquares` does not add an intercept automatically. Add the explicit column
only when the model requires one.

After fitting, `result_` contains an immutable
{py:class}`regressioninc.result.RegressionResult` snapshot. Its array fields
are owned, read-only copies, so retaining the result is safe even if the
estimator is fitted again.
