"""Tests for estimator-style real- and complex-valued linear regression."""

import numpy as np
import pytest

import regressioninc.linear as linear_module
from regressioninc import (
    LeastSquares,
    MEstimate,
    WeightedLeastSquares,
    add_intercept,
    complex_problem_to_real,
    real_coefficients_to_complex,
)


def contaminated_problem() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic data whose outliers benefit from robust fitting."""
    rng = np.random.default_rng(19)
    predictors = rng.normal(size=(80, 2))
    coefficients = np.array([1.75, -2.5])
    observations = predictors @ coefficients + rng.normal(scale=0.02, size=80)
    observations[:4] += np.array([35.0, -30.0, 40.0, -45.0])
    return predictors, observations, coefficients


@pytest.mark.parametrize("complex_valued", [False, True])
def test_least_squares_recovers_exact_coefficients(complex_valued: bool) -> None:
    """Recover real and complex coefficients without mutating inputs."""
    rng = np.random.default_rng(42)
    predictors = rng.normal(size=(24, 3))
    coefficients = np.array([2.5, -1.25, 4.0])
    if complex_valued:
        predictors = predictors + 1j * rng.normal(size=predictors.shape)
        coefficients = coefficients + 1j * np.array([0.5, 3.0, -2.0])
    observations = predictors @ coefficients
    predictors_before = predictors.copy()
    observations_before = observations.copy()
    estimator = LeastSquares()

    returned = estimator.fit(predictors, observations)

    assert returned is estimator
    np.testing.assert_allclose(estimator.coef_, coefficients)
    np.testing.assert_allclose(estimator.predict(predictors), observations)
    assert estimator.residual_sum_squares_ == pytest.approx(0.0, abs=1e-24)
    assert estimator.rank_ == 3
    assert estimator.n_features_in_ == 3
    assert estimator.result_.coefficients is estimator.coef_
    assert estimator.singular_values_ is estimator.result_.singular_values
    np.testing.assert_array_equal(predictors, predictors_before)
    np.testing.assert_array_equal(observations, observations_before)


def test_least_squares_accepts_rank_deficient_and_underdetermined_inputs() -> None:
    """Return NumPy's minimum-norm solution instead of rejecting low rank."""
    predictors = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    observations = np.array([1.0, 2.0])
    expected, _, expected_rank, expected_singular = np.linalg.lstsq(
        predictors, observations, rcond=None
    )

    estimator = LeastSquares().fit(predictors, observations)

    np.testing.assert_allclose(estimator.coef_, expected)
    np.testing.assert_allclose(estimator.singular_values_, expected_singular)
    assert estimator.rank_ == expected_rank == 1


def test_failed_refit_preserves_previous_fitted_state() -> None:
    """Replace state only after a new input pair has validated and solved."""
    estimator = LeastSquares().fit(np.array([[1.0], [2.0]]), np.array([2.0, 4.0]))
    previous_result = estimator.result_

    with pytest.raises(ValueError, match="same number"):
        estimator.fit(np.ones((2, 1)), np.ones(3))

    assert estimator.result_ is previous_result


@pytest.mark.parametrize("complex_valued", [False, True])
def test_weighted_least_squares_matches_explicit_transformation(
    complex_valued: bool,
) -> None:
    """Match a reference square-root weighting for real and complex inputs."""
    rng = np.random.default_rng(7)
    predictors = rng.normal(size=(30, 2))
    coefficients = np.array([1.5, -3.25])
    noise = rng.normal(scale=0.3, size=30)
    if complex_valued:
        predictors = predictors + 1j * rng.normal(size=predictors.shape)
        coefficients = coefficients + 1j * np.array([2.0, -0.75])
        noise = noise + 1j * rng.normal(scale=0.3, size=30)
    observations = predictors @ coefficients + noise
    weights = np.linspace(0.1, 2.0, observations.size)
    scale = np.sqrt(weights)
    expected, _, expected_rank, expected_singular = np.linalg.lstsq(
        predictors * scale[:, None],
        observations * scale,
        rcond=None,
    )
    estimator = WeightedLeastSquares()

    returned = estimator.fit(
        predictors,
        observations,
        sample_weight=weights,
    )

    assert returned is estimator
    np.testing.assert_allclose(estimator.coef_, expected)
    np.testing.assert_allclose(estimator.singular_values_, expected_singular)
    assert estimator.rank_ == expected_rank
    residuals = observations - predictors @ expected
    assert estimator.residual_sum_squares_ == pytest.approx(
        float(np.vdot(residuals, residuals).real)
    )


def test_add_intercept_preserves_dtype_and_inputs() -> None:
    """Append a final column of ones without modifying predictors."""
    predictors = np.array([[2 + 3j, 4 - 1j], [5 + 2j, 7 + 8j]])
    before = predictors.copy()

    with_intercept = add_intercept(predictors)

    np.testing.assert_array_equal(with_intercept[:, :-1], predictors)
    np.testing.assert_array_equal(with_intercept[:, -1], np.ones(2))
    assert with_intercept.dtype == predictors.dtype
    np.testing.assert_array_equal(predictors, before)


def test_complex_problem_round_trip() -> None:
    """Solve an equivalent real problem and restore complex coefficients."""
    predictors = np.array([[1 + 2j, 3 - 1j], [2 - 4j, -1 + 3j], [5 + 1j, 2 + 2j]])
    coefficients = np.array([2 - 1j, -3 + 4j])
    observations = predictors @ coefficients

    real_predictors, real_observations = complex_problem_to_real(
        predictors, observations
    )
    estimator = LeastSquares().fit(real_predictors, real_observations)

    np.testing.assert_allclose(
        real_coefficients_to_complex(estimator.coef_),
        coefficients,
    )


@pytest.mark.parametrize("complex_valued", [False, True])
def test_m_estimate_reduces_outlier_coefficient_error(
    complex_valued: bool,
) -> None:
    """Improve on ordinary least squares for deterministic contaminated data."""
    rng = np.random.default_rng(19)
    predictors = rng.normal(size=(80, 2))
    coefficients = np.array([1.75, -2.5])
    noise = rng.normal(scale=0.02, size=80)
    outlier = np.array([35.0, -30.0, 40.0, -45.0])
    if complex_valued:
        predictors = predictors + 1j * rng.normal(size=predictors.shape)
        coefficients = coefficients + 1j * np.array([0.5, 1.25])
        noise = noise + 1j * rng.normal(scale=0.02, size=80)
        outlier = outlier + 1j * np.array([-25.0, 35.0, 30.0, -40.0])
    observations = predictors @ coefficients + noise
    observations[:4] += outlier

    ordinary = LeastSquares().fit(predictors, observations)
    robust = MEstimate().fit(predictors, observations)

    ordinary_error = np.linalg.norm(ordinary.coef_ - coefficients)
    robust_error = np.linalg.norm(robust.coef_ - coefficients)
    assert robust_error < ordinary_error
    assert robust.n_iter_ > 1
    assert robust.converged_
    assert not robust.weights_.flags.writeable


def test_m_estimate_returns_exact_fit_without_reweighting() -> None:
    """Stop cleanly when the first fit has negligible residuals."""
    predictors = np.arange(1.0, 9.0).reshape(4, 2)
    observations = predictors @ np.array([2.0, -1.0])

    estimator = MEstimate().fit(predictors, observations)

    np.testing.assert_allclose(estimator.coef_, [2.0, -1.0])
    np.testing.assert_array_equal(estimator.weights_, np.ones(4))
    assert estimator.n_iter_ == 1
    assert estimator.converged_


def test_m_estimate_stops_when_mad_scale_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return the current fit when residual scale cannot define new weights."""
    monkeypatch.setattr(linear_module, "mad", lambda values: 0.0)
    predictors = np.arange(1.0, 9.0).reshape(4, 2)
    observations = np.array([1.0, 4.0, 2.0, 9.0])

    estimator = MEstimate().fit(predictors, observations)

    np.testing.assert_allclose(
        estimator.coef_,
        LeastSquares().fit(predictors, observations).coef_,
    )
    assert estimator.converged_


def test_m_estimate_reports_exhausted_iteration_budget() -> None:
    """Return the first fit and report non-convergence at the iteration limit."""
    predictors, observations, _ = contaminated_problem()

    estimator = MEstimate(max_iterations=1).fit(predictors, observations)

    np.testing.assert_allclose(
        estimator.coef_,
        LeastSquares().fit(predictors, observations).coef_,
    )
    assert estimator.n_iter_ == 1
    assert not estimator.converged_


def test_m_estimate_warm_start_continues_from_existing_solution() -> None:
    """Use prior coefficients to initialize a later fit call."""
    predictors, observations, _ = contaminated_problem()
    estimator = MEstimate(max_iterations=1, warm_start=True)
    estimator.fit(predictors, observations)
    first_coefficients = estimator.coef_.copy()

    estimator.fit(predictors, observations)
    continued_coefficients = estimator.coef_.copy()
    converged = MEstimate().fit(predictors, observations)

    assert not np.allclose(continued_coefficients, first_coefficients)
    assert np.linalg.norm(continued_coefficients - converged.coef_) < np.linalg.norm(
        first_coefficients - converged.coef_
    )


def test_m_estimate_cold_refit_restarts_from_unit_weights() -> None:
    """Ignore prior coefficients when warm starting is disabled."""
    predictors, observations, _ = contaminated_problem()
    estimator = MEstimate(max_iterations=1)
    estimator.fit(predictors, observations)
    first_coefficients = estimator.coef_.copy()

    estimator.fit(predictors, observations)

    np.testing.assert_allclose(estimator.coef_, first_coefficients)


def test_m_estimate_warm_start_accepts_a_previous_exact_fit() -> None:
    """Refit compatible exact data when prior residuals need no weighting."""
    predictors = np.arange(1.0, 9.0).reshape(4, 2)
    observations = predictors @ np.array([2.0, -1.0])
    estimator = MEstimate(warm_start=True).fit(predictors, observations)

    estimator.fit(predictors, observations)

    assert estimator.n_iter_ == 1
    assert estimator.converged_


def test_m_estimate_warm_start_handles_zero_prior_residual_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back to unit weights when prior residual scale is uninformative."""
    predictors, observations, _ = contaminated_problem()
    estimator = MEstimate(max_iterations=1, warm_start=True).fit(
        predictors, observations
    )
    monkeypatch.setattr(linear_module, "mad", lambda values: 0.0)

    estimator.fit(predictors, observations)

    np.testing.assert_array_equal(estimator.weights_, np.ones(observations.size))
    assert estimator.converged_


@pytest.mark.parametrize(
    "predictors,observations,message",
    [
        (np.ones((4, 3)), np.ones(4), "same number of features"),
        (
            np.ones((4, 2), dtype=complex),
            np.ones(4, dtype=complex),
            "real or complex domain",
        ),
    ],
)
def test_m_estimate_rejects_incompatible_warm_start_state(
    predictors: np.ndarray, observations: np.ndarray, message: str
) -> None:
    """Reject prior coefficients that cannot initialize the new problem."""
    estimator = MEstimate(max_iterations=1, warm_start=True).fit(
        np.ones((4, 2)), np.arange(4.0)
    )

    with pytest.raises(ValueError, match=message):
        estimator.fit(predictors, observations)


@pytest.mark.parametrize(
    "attribute,value,error,message",
    [
        ("max_iterations", True, TypeError, "integer"),
        ("max_iterations", 1.5, TypeError, "integer"),
        ("max_iterations", 0, ValueError, "at least one"),
        ("tolerance", True, TypeError, "real number"),
        ("tolerance", "small", TypeError, "real number"),
        ("tolerance", 0, ValueError, "finite and positive"),
        ("tolerance", np.inf, ValueError, "finite and positive"),
        ("warm_start", 1, TypeError, "boolean"),
    ],
)
def test_m_estimate_validates_mutable_parameters(
    attribute: str, value: object, error: type[Exception], message: str
) -> None:
    """Validate constructor parameters when fitting, including later edits."""
    estimator = MEstimate()
    setattr(estimator, attribute, value)
    with pytest.raises(error, match=message):
        estimator.fit(np.ones((2, 1)), np.ones(2))


@pytest.mark.parametrize(
    "arguments,error,message",
    [
        (([[1.0]], np.array([1.0])), TypeError, "NumPy"),
        (
            (np.array([["x"]]), np.array([1.0])),
            TypeError,
            "numeric dtype",
        ),
        (
            (np.array([True]), np.array([1.0])),
            TypeError,
            "numeric dtype",
        ),
        (
            (np.array([1.0]), np.array([1.0])),
            ValueError,
            "2-dimensional",
        ),
        (
            (np.ones((1, 1)), np.ones((1, 1))),
            ValueError,
            "1-dimensional",
        ),
        (
            (np.empty((0, 1)), np.empty(0)),
            ValueError,
            "empty",
        ),
        (
            (np.ones((2, 1)), np.ones(3)),
            ValueError,
            "same number",
        ),
        (
            (np.array([[np.inf]]), np.ones(1)),
            ValueError,
            "finite",
        ),
    ],
)
def test_estimators_validate_regression_inputs(
    arguments: tuple[object, object],
    error: type[Exception],
    message: str,
) -> None:
    """Reject malformed predictor and observation arrays."""
    with pytest.raises(error, match=message):
        LeastSquares().fit(*arguments)


@pytest.mark.parametrize(
    "sample_weight,error,message",
    [
        ([1.0, 1.0], TypeError, "NumPy"),
        (np.ones((2, 1)), ValueError, "1-dimensional"),
        (np.array([1 + 0j, 1 + 0j]), TypeError, "real-valued"),
        (np.ones(3), ValueError, "one value"),
        (np.array([1.0, -1.0]), ValueError, "non-negative"),
        (np.zeros(2), ValueError, "positive"),
        (np.array([1.0, np.nan]), ValueError, "finite"),
    ],
)
def test_weighted_least_squares_validates_weights(
    sample_weight: object, error: type[Exception], message: str
) -> None:
    """Reject invalid sample weights."""
    with pytest.raises(error, match=message):
        WeightedLeastSquares().fit(
            np.ones((2, 1)),
            np.ones(2),
            sample_weight=sample_weight,
        )


@pytest.mark.parametrize(
    "coefficients,error,message",
    [
        ([1.0, 2.0], TypeError, "NumPy"),
        (np.ones((1, 2)), ValueError, "1-dimensional"),
        (np.array([1 + 2j, 3 + 4j]), TypeError, "real-valued"),
        (np.array([1.0, 2.0, 3.0]), ValueError, "pairs"),
    ],
)
def test_real_coefficients_to_complex_validates_input(
    coefficients: object, error: type[Exception], message: str
) -> None:
    """Reject invalid interleaved coefficient arrays."""
    with pytest.raises(error, match=message):
        real_coefficients_to_complex(coefficients)
