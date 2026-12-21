import numpy as np
import pandas as pd
import pytest

from orbitml.ml.cac import estimate_prior_em, gate, shift_prior
from orbitml.ml.features import event_features, transform
from orbitml.ml.metrics import challenge_score
from orbitml.risk.covariance import CovarianceModel, RegimeErrorModel, fit_regime


def test_covariance_is_symmetric_psd_with_rtn_sigmas():
    model = CovarianceModel()
    r, v = np.array([7000.0, 0, 0]), np.array([0, 7.5, 0])
    cov = model.eci_covariance(r, v, "LEO", age_days=2.0)
    assert np.allclose(cov, cov.T)
    assert (np.linalg.eigvalsh(cov) > 0).all()
    sig = model.rtn_sigmas("LEO", 2.0)
    # With r along x and v along y, RTN is aligned with x, y, z.
    assert np.allclose(np.sqrt(np.diag(cov)), sig)
    assert sig[1] > sig[0]  # along-track dominates


def test_fit_regime_recovers_linear_growth():
    rng = np.random.default_rng(0)
    truth = RegimeErrorModel((0.1, 0.5, 0.2), (0.05, 1.0, 0.05))
    age = rng.uniform(0.1, 5.0, 5000)
    errs = rng.normal(size=(5000, 3)) * truth.sigmas(age)
    fitted = fit_regime(age, errs)
    assert fitted is not None
    assert np.allclose(fitted.rate_km_per_day, truth.rate_km_per_day, atol=0.08)
    assert np.allclose(fitted.sigma0_km, truth.sigma0_km, atol=0.15)


def test_fit_regime_needs_samples():
    assert fit_regime(np.ones(10), np.ones((10, 3))) is None


def test_challenge_score_hand_computed():
    y = np.array([-5.0, -4.0, -20.0, -30.0])
    p = np.array([-5.5, -7.0, -5.0, -30.0])
    s = challenge_score(y, p)
    # TP=1 (first), FN=1 (second), FP=1 (third) -> F2 = 5/(5+4+1)
    assert s["f2"] == pytest.approx(0.5)
    # MSE over true high-risk: (−5 − −5.5)^2 and (−4 − −6.001)^2
    assert s["mse_hr"] == pytest.approx((0.25 + 2.001**2) / 2)
    assert s["score"] == pytest.approx(s["mse_hr"] / 0.5)


def test_gate_respects_decision_boundary():
    r = np.array([-5.0, -8.0, -5.0, -8.0])
    p = np.array([0.9, 0.9, 0.1, 0.1])
    out = gate(r, p, 0.5)
    assert out.tolist() == pytest.approx([-5.0, -6.0, -6.001, -8.0])


def test_em_recovers_shifted_prior():
    """Calibrated posteriors from a known model; resample to a new prior; EM must find it."""
    rng = np.random.default_rng(1)
    n, prior_train, prior_test = 200_000, 0.01, 0.08
    y = rng.random(n) < prior_train
    x = rng.normal(np.where(y, 2.0, 0.0), 1.0)
    lr = np.exp(2.0 * x - 2.0)  # likelihood ratio N(2,1)/N(0,1)
    post = prior_train * lr / (prior_train * lr + 1 - prior_train)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    n_pos = len(pos)
    test_idx = np.r_[pos, rng.choice(neg, int(n_pos / prior_test * (1 - prior_test)), replace=False)]
    est = estimate_prior_em(post[test_idx], prior_train)
    assert est == pytest.approx(prior_test, abs=0.01)
    assert shift_prior(np.array([0.5]), 0.5, 0.5)[0] == pytest.approx(0.5)


def test_event_features_use_latest_cdm():
    cdms = pd.DataFrame({
        "event_id": [1, 1, 1],
        "time_to_tca": [5.0, 3.0, 2.0],
        "risk": [-10.0, -8.0, -7.0],
        "miss_distance": [1000.0, 500.0, 200.0],
        "relative_speed": [10000.0] * 3,
        "relative_position_r": [0.0] * 3,
        "relative_position_t": [0.0] * 3,
        "relative_position_n": [0.0] * 3,
    })
    X = event_features(transform(cdms), ["risk", "miss_distance", "relative_speed"])
    row = X.loc[1]
    assert row["last_risk"] == -7.0
    assert row["n_cdms"] == 3
    assert row["slope_risk"] > 0           # risk rising over time
    assert row["slope_miss_distance"] < 0  # log miss distance shrinking
    assert row["last_miss_distance"] == pytest.approx(np.log10(200.0))
