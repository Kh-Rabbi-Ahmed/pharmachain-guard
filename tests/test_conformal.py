import numpy as np

from pharmachain_guard.conformal import q_hi


def test_quantile_is_conservative_and_finite_sample_corrected():
    rng = np.random.default_rng(0)
    residuals = np.abs(rng.normal(size=500))
    q = q_hi(residuals, 0.1)
    assert np.mean(residuals <= q) >= 0.9


def test_split_conformal_coverage_under_exchangeability():
    rng = np.random.default_rng(1)
    covered = []
    for _ in range(200):
        calibration = np.abs(rng.normal(size=200))
        test = np.abs(rng.normal(size=200))
        covered.append(np.mean(test <= q_hi(calibration, 0.1)))
    assert np.mean(covered) >= 0.895


def test_small_sample_gives_infinite_or_maximal_quantile():
    residuals = np.array([1.0, 2.0, 3.0])
    assert q_hi(residuals, 0.05) == 3.0
