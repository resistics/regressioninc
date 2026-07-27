# RegressionInC

RegressionInC provides linear-regression estimators for real- and
complex-valued NumPy arrays. Ordinary least squares, weighted least squares,
and warm-startable trimmed-mean M-estimation share one fitted-state and
immutable-result contract.

The package deliberately leaves intercept handling explicit and supports one
observation vector at a time. This keeps the numerical boundary small and
usable from standalone Python, notebooks, and domain-specific packages.

```{toctree}
:maxdepth: 2
:caption: Documentation

getting-started
tutorials/index
api
references
contributing
releasing
```

## Indices

- {ref}`genindex`
- {ref}`modindex`
