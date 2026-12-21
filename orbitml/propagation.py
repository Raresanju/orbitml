"""Vectorised SGP4 propagation and frame utilities.

All states are in the TEME frame that SGP4 produces. Conjunction geometry (miss vectors,
relative velocity, RTN components) is frame-independent to well below the accuracy of the
element sets, so screening never needs to rotate into another frame. Earth-fixed
coordinates are only produced for display.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

from orbitml.constants import EARTH_RADIUS_KM

# Position used for objects whose propagation failed (decayed, invalid elements): far away
# from everything, and distinct per object so spatial trees never treat them as neighbours.
_PARKED_KM = 1.0e7


def to_jd(times: Sequence[datetime]) -> tuple[np.ndarray, np.ndarray]:
    jd = np.empty(len(times))
    fr = np.empty(len(times))
    for i, t in enumerate(times):
        t = t.astimezone(UTC) if t.tzinfo else t
        jd[i], fr[i] = jday(t.year, t.month, t.day, t.hour, t.minute,
                            t.second + t.microsecond * 1e-6)
    return jd, fr


def time_grid(start: datetime, horizon_s: float, step_s: float) -> np.ndarray:
    """Offsets in seconds from ``start``, inclusive of both ends."""
    n = int(np.floor(horizon_s / step_s)) + 1
    return np.arange(n) * float(step_s)


def jd_from_offsets(start: datetime, offsets_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    jd0, fr0 = to_jd([start])
    fr = fr0[0] + np.asarray(offsets_s, dtype=float) / 86400.0
    whole = np.floor(fr)
    return jd0[0] + whole, fr - whole


def propagate(
    satrecs: Sequence[Satrec], start: datetime, offsets_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate every object to every offset.

    Returns ``(r, v, ok)`` with shapes ``(n_obj, n_t, 3)``, ``(n_obj, n_t, 3)`` and
    ``(n_obj, n_t)``. Failed states are parked far away and flagged ``ok=False``.
    """
    jd, fr = jd_from_offsets(start, offsets_s)
    err, r, v = SatrecArray(list(satrecs)).sgp4(jd, fr)
    ok = (err == 0) & np.isfinite(r).all(axis=-1)
    if not ok.all():
        bad = ~ok
        obj_idx = np.nonzero(bad)[0]
        r[bad] = 0.0
        r[bad, 0] = _PARKED_KM * (1.0 + obj_idx)
        v[bad] = 0.0
    return r, v, ok


def propagate_one(sat: Satrec, when: datetime) -> tuple[np.ndarray, np.ndarray]:
    (jd,), (fr,) = to_jd([when])
    err, r, v = sat.sgp4(jd, fr)
    if err:
        raise ValueError(f"SGP4 error {err} for {sat.satnum} at {when.isoformat()}")
    return np.array(r), np.array(v)


def state_at(sat: Satrec, start: datetime, offset_s: float) -> tuple[np.ndarray, np.ndarray]:
    return propagate_one(sat, start + timedelta(seconds=float(offset_s)))


def rtn_basis(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rows are the radial, transverse (along-track) and normal unit vectors. Works on (...,3)."""
    r_hat = r / np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v)
    n_hat = h / np.linalg.norm(h, axis=-1, keepdims=True)
    t_hat = np.cross(n_hat, r_hat)
    return np.stack([r_hat, t_hat, n_hat], axis=-2)


def gmst_rad(jd: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """Greenwich mean sidereal time (IAU-82), adequate for TEME -> Earth-fixed display."""
    tut1 = ((jd - 2451545.0) + fr) / 36525.0
    seconds = (67310.54841 + (876600.0 * 3600 + 8640184.812866) * tut1
               + 0.093104 * tut1**2 - 6.2e-6 * tut1**3)
    return np.mod(np.deg2rad(seconds / 240.0), 2 * np.pi)


def teme_to_geodetic(r_teme: np.ndarray, jd: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """Approximate (spherical Earth) latitude, longitude in degrees and altitude in km."""
    theta = gmst_rad(jd, fr)
    c, s = np.cos(theta), np.sin(theta)
    x = c * r_teme[..., 0] + s * r_teme[..., 1]
    y = -s * r_teme[..., 0] + c * r_teme[..., 1]
    z = r_teme[..., 2]
    rho = np.sqrt(x**2 + y**2 + z**2)
    lat = np.degrees(np.arcsin(z / rho))
    lon = np.degrees(np.arctan2(y, x))
    return np.stack([lat, lon, rho - EARTH_RADIUS_KM], axis=-1)
