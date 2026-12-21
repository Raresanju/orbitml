"""Calibrate the TLE error model from this system's own element-set history.

For every object with more than one stored element set, the older set is propagated to the
epoch of the newer one and compared with it in the newer set's RTN frame. The newer set at
its own epoch is the best available estimate of truth, so the difference is (approximately)
the prediction error of the older set after ``dt`` days. Errors are pooled per orbit regime
and fitted with ``orbitml.risk.covariance.fit_regime``.

This needs history: run ``orbitml ingest`` at least daily for a few days first.
"""

from __future__ import annotations

from datetime import UTC

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from orbitml.catalog.catalog import satrec_from_omm
from orbitml.config import Settings
from orbitml.db import ElementSet, SpaceObject
from orbitml.propagation import propagate_one, rtn_basis
from orbitml.risk.covariance import CovarianceModel, fit_regime

MAX_GAP_DAYS = 7.0
MIN_GAP_DAYS = 0.05


def _omm(es: ElementSet) -> dict:
    return {
        "OBJECT_NAME": es.name, "OBJECT_ID": es.intl_designator or "",
        "EPOCH": es.epoch.astimezone(UTC).replace(tzinfo=None).isoformat(timespec="microseconds"),
        "MEAN_MOTION": es.mean_motion, "ECCENTRICITY": es.eccentricity,
        "INCLINATION": es.inclination_deg, "RA_OF_ASC_NODE": es.raan_deg,
        "ARG_OF_PERICENTER": es.arg_perigee_deg, "MEAN_ANOMALY": es.mean_anomaly_deg,
        "EPHEMERIS_TYPE": 0, "CLASSIFICATION_TYPE": "U", "NORAD_CAT_ID": es.norad_id,
        "ELEMENT_SET_NO": es.element_set_no, "REV_AT_EPOCH": es.rev_at_epoch, "BSTAR": es.bstar,
        "MEAN_MOTION_DOT": es.mean_motion_dot, "MEAN_MOTION_DDOT": es.mean_motion_ddot,
    }


def residual_pairs(session: Session) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    regimes = dict(session.execute(select(SpaceObject.norad_id, SpaceObject.regime)).all())
    rows = session.scalars(select(ElementSet).order_by(ElementSet.norad_id, ElementSet.epoch)).all()
    out: dict[str, tuple[list, list]] = {}
    for older, newer in zip(rows[:-1], rows[1:], strict=True):
        if older.norad_id != newer.norad_id:
            continue
        gap = (newer.epoch - older.epoch).total_seconds() / 86400.0
        if not MIN_GAP_DAYS <= gap <= MAX_GAP_DAYS:
            continue
        try:
            r_old, _ = propagate_one(satrec_from_omm(_omm(older)), newer.epoch)
            r_new, v_new = propagate_one(satrec_from_omm(_omm(newer)), newer.epoch)
        except ValueError:
            continue
        err = rtn_basis(r_new, v_new) @ (r_old - r_new)
        ages, errs = out.setdefault(regimes.get(older.norad_id, "LEO"), ([], []))
        ages.append(gap)
        errs.append(err)
    return {k: (np.array(a), np.array(e)) for k, (a, e) in out.items()}


def calibrate_from_history(session: Session, settings: Settings, min_samples: int = 200) -> str:
    samples = residual_pairs(session)
    default = CovarianceModel()
    regimes = dict(default.regimes)
    lines = []
    for name, (ages, errs) in sorted(samples.items()):
        fitted = fit_regime(ages, errs, min_samples=min_samples)
        if fitted is None:
            lines.append(f"{name}: {len(ages)} samples - not enough, keeping default")
            continue
        regimes[name] = fitted
        lines.append(f"{name}: {len(ages)} samples -> sigma0={np.round(fitted.sigma0_km, 3)} km, "
                     f"rate={np.round(fitted.rate_km_per_day, 3)} km/day")
    if not samples:
        return "No element-set history yet: run `orbitml ingest` daily for a few days first."
    n_total = sum(len(a) for a, _ in samples.values())
    model = CovarianceModel(regimes=regimes, source=f"calibrated on {n_total} element-set pairs")
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    model.to_json(settings.models_dir / "covariance_model.json")
    return "\n".join(lines)
