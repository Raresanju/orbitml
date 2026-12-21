"""Turn raw screening encounters into assessed conjunctions (geometry + collision probability)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from orbitml.catalog.catalog import Catalog
from orbitml.propagation import rtn_basis
from orbitml.risk.covariance import CovarianceModel
from orbitml.risk.pc import assess, encounter_geometry, risk_tier
from orbitml.screening import Encounter

_TYPE_PRIORITY = {"PAY": 0, "R/B": 1, "UNK": 2, "DEB": 3}


@dataclass
class AssessedConjunction:
    primary_norad: int
    secondary_norad: int
    primary_name: str
    secondary_name: str
    primary_type: str
    secondary_type: str
    tca: pd.Timestamp
    miss_km: float
    rel_speed_kms: float
    miss_r_km: float          # miss vector in the primary's radial/along-track/cross-track frame
    miss_t_km: float
    miss_n_km: float
    approach_angle_deg: float  # angle between the two velocity vectors
    primary_age_days: float    # element-set age at TCA
    secondary_age_days: float
    hbr_m: float
    pc: float
    pc_max: float
    mahalanobis: float
    dilution: bool
    sigma_major_km: float
    sigma_minor_km: float
    ellipse_angle_rad: float
    risk_tier: str
    primary_state: list[float]   # TEME position (km) and velocity (km/s) at TCA
    secondary_state: list[float]

    def as_dict(self) -> dict:
        return asdict(self)


def _order(catalog: Catalog, enc: Encounter) -> tuple[int, int, bool]:
    """Pick the primary (protected asset): payload over rocket body over debris, then lower NORAD."""
    f = catalog.frame
    key_i = (_TYPE_PRIORITY.get(f.at[enc.i, "object_type"], 2), f.at[enc.i, "norad_id"])
    key_j = (_TYPE_PRIORITY.get(f.at[enc.j, "object_type"], 2), f.at[enc.j, "norad_id"])
    return (enc.i, enc.j, False) if key_i <= key_j else (enc.j, enc.i, True)


def assess_encounters(catalog: Catalog, encounters: list[Encounter],
                      cov_model: CovarianceModel) -> list[AssessedConjunction]:
    f = catalog.frame
    out = []
    for enc in encounters:
        p, s, swapped = _order(catalog, enc)
        rp, vp, rs, vs = ((enc.r_j, enc.v_j, enc.r_i, enc.v_i) if swapped
                          else (enc.r_i, enc.v_i, enc.r_j, enc.v_j))
        tca = pd.Timestamp(enc.tca)
        age_p = (tca - f.at[p, "epoch"]).total_seconds() / 86400.0
        age_s = (tca - f.at[s, "epoch"]).total_seconds() / 86400.0
        cov_p = cov_model.eci_covariance(rp, vp, f.at[p, "regime"], age_p)
        cov_s = cov_model.eci_covariance(rs, vs, f.at[s, "regime"], age_s)
        try:
            geom = encounter_geometry(rp, vp, rs, vs, cov_p, cov_s)
        except ValueError:
            continue
        hbr_m = float(f.at[p, "hbr_m"] + f.at[s, "hbr_m"])
        res = assess(geom, hbr_m / 1000.0)
        miss_rtn = rtn_basis(rp, vp) @ (rs - rp)
        cos_angle = np.dot(vp, vs) / (np.linalg.norm(vp) * np.linalg.norm(vs))
        out.append(AssessedConjunction(
            primary_norad=int(f.at[p, "norad_id"]),
            secondary_norad=int(f.at[s, "norad_id"]),
            primary_name=str(f.at[p, "name"]),
            secondary_name=str(f.at[s, "name"]),
            primary_type=str(f.at[p, "object_type"]),
            secondary_type=str(f.at[s, "object_type"]),
            tca=tca,
            miss_km=enc.miss_km,
            rel_speed_kms=enc.rel_speed_kms,
            miss_r_km=float(miss_rtn[0]),
            miss_t_km=float(miss_rtn[1]),
            miss_n_km=float(miss_rtn[2]),
            approach_angle_deg=float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))),
            primary_age_days=float(age_p),
            secondary_age_days=float(age_s),
            hbr_m=hbr_m,
            pc=res.pc,
            pc_max=res.pc_max,
            mahalanobis=res.mahalanobis,
            dilution=res.dilution,
            sigma_major_km=res.sigma_major_km,
            sigma_minor_km=res.sigma_minor_km,
            ellipse_angle_rad=res.ellipse_angle_rad,
            risk_tier=risk_tier(res.pc),
            primary_state=[*map(float, rp), *map(float, vp)],
            secondary_state=[*map(float, rs), *map(float, vs)],
        ))
    return out
