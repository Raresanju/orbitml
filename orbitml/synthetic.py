"""Synthetic objects: hypothetical constellations and breakup fragments as SGP4 satellites.

Both kinds have to live in the same catalog as the real objects so that the ordinary
screening and collision-probability code can treat them identically. Constellations are
defined by mean elements. Fragments start from a position/velocity state, and SGP4 works on
*mean* elements, not osculating ones (the difference is the J2 short-period motion, ~10 km
in LEO). ``satrec_from_state`` therefore iterates the input state until SGP4 reproduces the
requested position and velocity at epoch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sgp4.api import WGS72, Satrec

from orbitml.catalog.catalog import Catalog, orbit_shape, regime
from orbitml.constants import EARTH_RADIUS_KM, MU_EARTH
from orbitml.propagation import propagate_one

SGP4_EPOCH_JD = 2433281.5  # 1949-12-31 00:00 UT, origin of sgp4init's epoch argument
SYNTHETIC_NORAD_BASE = 800_000
TWO_PI = 2.0 * np.pi


def _sgp4_epoch(when: datetime) -> float:
    unix_days = when.astimezone(UTC).timestamp() / 86400.0
    return unix_days + 2440587.5 - SGP4_EPOCH_JD


def satrec_from_elements(satnum: int, epoch: datetime, mean_motion_rev_day: float, ecc: float,
                         inc_deg: float, raan_deg: float, argp_deg: float, mean_anomaly_deg: float,
                         bstar: float = 0.0) -> Satrec:
    sat = Satrec()
    # satnum is only a label inside sgp4; large synthetic ids are folded to fit its 5 digits.
    sat.sgp4init(WGS72, "i", satnum % 100_000, _sgp4_epoch(epoch), bstar, 0.0, 0.0,
                 max(ecc, 1e-7), np.radians(argp_deg) % TWO_PI, np.radians(inc_deg),
                 np.radians(mean_anomaly_deg) % TWO_PI,
                 mean_motion_rev_day * TWO_PI / 1440.0, np.radians(raan_deg) % TWO_PI)
    return sat


def state_to_elements(r: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Classical (two-body osculating) elements of a TEME state; angles in degrees."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    node = np.cross([0.0, 0.0, 1.0], h)
    nn = np.linalg.norm(node)
    e_vec = ((vn**2 - MU_EARTH / rn) * r - np.dot(r, v) * v) / MU_EARTH
    ecc = float(np.linalg.norm(e_vec))
    energy = vn**2 / 2 - MU_EARTH / rn
    a = -MU_EARTH / (2 * energy)
    inc = np.arccos(np.clip(h[2] / hn, -1, 1))
    raan = np.arctan2(node[1], node[0]) if nn > 1e-9 else 0.0
    # Argument of latitude is well defined even for circular orbits; split it with e_vec.
    n_hat = node / nn if nn > 1e-9 else np.array([1.0, 0.0, 0.0])
    m_hat = np.cross(h / hn, n_hat)
    u = np.arctan2(np.dot(r, m_hat), np.dot(r, n_hat))
    if ecc > 1e-9:
        argp = np.arctan2(np.dot(e_vec, m_hat), np.dot(e_vec, n_hat))
    else:
        argp = 0.0
    nu = u - argp
    ecc_c = min(ecc, 0.999999)
    big_e = 2 * np.arctan2(np.sqrt(1 - ecc_c) * np.sin(nu / 2), np.sqrt(1 + ecc_c) * np.cos(nu / 2))
    mean_anom = big_e - ecc_c * np.sin(big_e)
    n_rev_day = np.sqrt(MU_EARTH / abs(a) ** 3) * 86400.0 / TWO_PI if a > 0 else np.nan
    return {"a_km": float(a), "ecc": ecc, "inc_deg": float(np.degrees(inc)),
            "raan_deg": float(np.degrees(raan) % 360), "argp_deg": float(np.degrees(argp) % 360),
            "mean_anomaly_deg": float(np.degrees(mean_anom) % 360), "mean_motion": float(n_rev_day)}


def satrec_from_state(satnum: int, epoch: datetime, r: np.ndarray, v: np.ndarray,
                      bstar: float = 0.0, iterations: int = 8,
                      tol_km: float = 1e-3) -> tuple[Satrec, float] | None:
    """Mean-element SGP4 model whose state at ``epoch`` matches (r, v).

    Fixed-point iteration on the input state: start from the target, look at where SGP4
    puts it, shift the input by the residual. Converges in a few steps because SGP4 is a small
    perturbation of two-body motion. Returns the model and its final position error (km),
    or None for orbits SGP4 cannot represent (hyperbolic, or perigee inside the Earth).
    """
    r_t, v_t = np.asarray(r, float), np.asarray(v, float)
    r_in, v_in = r_t.copy(), v_t.copy()
    err_km = np.inf
    sat = None
    for _ in range(iterations):
        el = state_to_elements(r_in, v_in)
        if not np.isfinite(el["mean_motion"]) or el["ecc"] >= 0.99:
            return None
        if el["a_km"] * (1 - el["ecc"]) < EARTH_RADIUS_KM + 80:
            return None
        sat = satrec_from_elements(satnum, epoch, el["mean_motion"], el["ecc"], el["inc_deg"],
                                   el["raan_deg"], el["argp_deg"], el["mean_anomaly_deg"], bstar)
        try:
            r_s, v_s = propagate_one(sat, epoch)
        except ValueError:
            return None
        err_km = float(np.linalg.norm(r_s - r_t))
        if err_km < tol_km:
            break
        r_in = r_in + (r_t - r_s)
        v_in = v_in + (v_t - v_s)
    return sat, err_km


@dataclass(frozen=True)
class SyntheticObject:
    norad_id: int
    name: str
    object_type: str
    satrec: Satrec
    epoch: datetime
    hbr_m: float
    group: str


def build_synthetic_catalog(objects: Sequence[SyntheticObject]) -> Catalog:
    """A Catalog with the same columns as one built from CelesTrak data."""
    rows = []
    for o in objects:
        s = o.satrec
        rows.append({
            "norad_id": o.norad_id, "name": o.name, "intl_designator": o.group,
            "epoch": pd.Timestamp(o.epoch), "mean_motion": s.no_kozai * 1440.0 / TWO_PI,
            "eccentricity": s.ecco, "inclination_deg": np.degrees(s.inclo),
            "raan_deg": np.degrees(s.nodeo), "arg_perigee_deg": np.degrees(s.argpo),
            "mean_anomaly_deg": np.degrees(s.mo), "bstar": s.bstar, "mean_motion_dot": 0.0,
            "mean_motion_ddot": 0.0, "element_set_no": 0, "rev_at_epoch": 0,
            "object_type": o.object_type, "owner": "SYNTHETIC", "rcs_m2": np.nan,
            "launch_date": None, "hbr_m": o.hbr_m, "group": o.group,
        })
    frame = pd.DataFrame(rows)
    shape = orbit_shape(frame["mean_motion"].to_numpy(), frame["eccentricity"].to_numpy())
    for key, values in shape.items():
        frame[key] = values
    frame["regime"] = regime(frame["perigee_km"].to_numpy(), frame["apogee_km"].to_numpy(),
                             frame["period_min"].to_numpy())
    return Catalog(frame, [o.satrec for o in objects])


def merge_catalogs(base: Catalog, extra: Catalog) -> tuple[Catalog, np.ndarray]:
    """Concatenate two catalogs; returns the merged catalog and the indices of ``extra`` in it."""
    left = base.frame.copy()
    if "group" not in left:
        left["group"] = "catalog"
    frame = pd.concat([left, extra.frame], ignore_index=True)
    idx = np.arange(len(base), len(base) + len(extra))
    return Catalog(frame, list(base.satrecs) + list(extra.satrecs)), idx
