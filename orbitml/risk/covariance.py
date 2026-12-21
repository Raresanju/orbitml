"""Position uncertainty for GP/TLE element sets.

GP element sets carry no covariance, but collision probability needs one. This module uses
a parametric model: 1-sigma errors in the object's radial / along-track / cross-track (RTN)
frame that grow linearly with the time between the element-set epoch and the evaluation time:

    sigma_k(dt) = sigma0_k + rate_k * |dt|        (k in R, T, N; dt in days)

The default numbers are order-of-magnitude values consistent with published TLE accuracy
assessments (e.g. Flohrer, Krag & Klinkrad, 2008): along-track error dominates and grows
fastest. They are an explicit, documented assumption, not ground truth. ``calibrate`` fits
the same model to this system's own element-set history (propagate an old element set to a
newer epoch, compare against the newer one), which replaces the defaults once enough
snapshots have been collected.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from orbitml.propagation import rtn_basis


@dataclass(frozen=True)
class RegimeErrorModel:
    sigma0_km: tuple[float, float, float]  # R, T, N at epoch
    rate_km_per_day: tuple[float, float, float]

    def sigmas(self, age_days: np.ndarray | float) -> np.ndarray:
        age = np.abs(np.asarray(age_days, dtype=float))[..., None]
        return np.asarray(self.sigma0_km) + np.asarray(self.rate_km_per_day) * age


@dataclass(frozen=True)
class CovarianceModel:
    regimes: dict[str, RegimeErrorModel] = field(default_factory=lambda: {
        "LEO": RegimeErrorModel((0.10, 0.60, 0.15), (0.04, 0.80, 0.04)),
        "HEO": RegimeErrorModel((0.50, 2.00, 0.50), (0.10, 1.50, 0.10)),
        "MEO": RegimeErrorModel((0.50, 2.00, 0.50), (0.05, 0.50, 0.05)),
        "GEO": RegimeErrorModel((0.50, 2.00, 0.50), (0.05, 0.50, 0.05)),
    })
    source: str = "default (literature order-of-magnitude)"

    def rtn_sigmas(self, regime: str, age_days: float) -> np.ndarray:
        model = self.regimes.get(regime, self.regimes["LEO"])
        return model.sigmas(age_days)

    def eci_covariance(self, r: np.ndarray, v: np.ndarray, regime: str, age_days: float) -> np.ndarray:
        """3x3 position covariance (km^2) in the inertial frame of ``r``/``v``."""
        sig = self.rtn_sigmas(regime, age_days)
        basis = rtn_basis(r, v)  # rows R, T, N
        return basis.T @ np.diag(sig**2) @ basis

    def to_json(self, path: Path) -> None:
        payload = {"source": self.source,
                   "regimes": {k: asdict(v) for k, v in self.regimes.items()}}
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def from_json(cls, path: Path) -> CovarianceModel:
        payload = json.loads(path.read_text())
        regimes = {k: RegimeErrorModel(tuple(v["sigma0_km"]), tuple(v["rate_km_per_day"]))
                   for k, v in payload["regimes"].items()}
        return cls(regimes=regimes, source=payload.get("source", str(path)))


def load_covariance_model(models_dir: Path) -> CovarianceModel:
    path = models_dir / "covariance_model.json"
    return CovarianceModel.from_json(path) if path.exists() else CovarianceModel()


def fit_regime(age_days: np.ndarray, errors_rtn_km: np.ndarray,
               min_samples: int = 50) -> RegimeErrorModel | None:
    """Fit sigma(dt) = s0 + rate*dt per axis from residuals of older element sets.

    The residuals are binned by propagation age; within each bin the RMS error estimates
    sigma, and a non-negative least-squares line through the bin RMS values gives s0, rate.
    """
    age = np.abs(np.asarray(age_days, dtype=float))
    err = np.asarray(errors_rtn_km, dtype=float)
    finite = np.isfinite(err).all(axis=1) & np.isfinite(age)
    age, err = age[finite], err[finite]
    if len(age) < min_samples:
        return None
    edges = np.unique(np.quantile(age, np.linspace(0, 1, 9)))
    centres, rms = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (age >= lo) & (age <= hi)
        if sel.sum() < 10:
            continue
        # Robust RMS: 1.4826 * MAD guards against manoeuvres and cross-tagged element sets.
        mad = np.median(np.abs(err[sel] - np.median(err[sel], axis=0)), axis=0)
        centres.append(age[sel].mean())
        rms.append(1.4826 * mad)
    if len(centres) < 2:
        return None
    from scipy.optimize import nnls

    design = np.column_stack([np.ones(len(centres)), centres])
    rms_arr = np.asarray(rms)
    s0, rate = [], []
    for axis in range(3):
        coef, _ = nnls(design, rms_arr[:, axis])
        s0.append(float(max(coef[0], 1e-3)))
        rate.append(float(coef[1]))
    return RegimeErrorModel(tuple(s0), tuple(rate))
