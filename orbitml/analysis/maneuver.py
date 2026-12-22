"""Collision-avoidance manoeuvre planning for one conjunction.

Questions answered
------------------
* What is the smallest burn that brings this event's Pc below the target, and how does it
  depend on how early you burn? (The trade curve: along-track burns get cheaper the
  earlier they are made, because a change in orbital period accumulates along-track drift.)
* Which direction is best: along-track for long lead times, radial for burns made less
  than about a quarter of an orbit before TCA.
* Does the manoeuvre create new conjunctions with other objects? The manoeuvred
  trajectory is screened again against the catalog, before and after.

Relative motion after a small impulse is linear: the Clohessy-Wiltshire (Hill) equations
give the displacement at TCA for a unit burn in each direction, so the post-manoeuvre miss
vector in the encounter plane is m0 + dv * w(lead, direction) and Pc is cheap to evaluate
for thousands of candidate burns. CW is accurate for near-circular orbits and small dv
(tested against exact two-body propagation in tests/test_analysis.py). The manoeuvred
trajectory used for re-screening is SGP4 plus the CW deviation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from scipy.optimize import minimize_scalar

from orbitml.catalog.catalog import Catalog
from orbitml.propagation import propagate, propagate_one, rtn_basis
from orbitml.risk.covariance import CovarianceModel
from orbitml.risk.pc import assess, encounter_geometry, pc_circle

DIRECTIONS = {"along-track +": (1, 1.0), "along-track -": (1, -1.0),
              "radial +": (0, 1.0), "radial -": (0, -1.0),
              "cross-track +": (2, 1.0), "cross-track -": (2, -1.0)}
G0 = 9.80665


def cw_response(n: float, t: np.ndarray | float, dv_rtn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clohessy-Wiltshire position/velocity deviation (RTN, rotating) ``t`` s after an impulse."""
    t = np.asarray(t, float)[..., None]
    s, c = np.sin(n * t), np.cos(n * t)
    vr, vt, vn = dv_rtn[..., 0:1], dv_rtn[..., 1:2], dv_rtn[..., 2:3]
    x = vr * s / n + 2 * vt * (1 - c) / n
    y = 2 * vr * (c - 1) / n + vt * (4 * s / n - 3 * t)
    z = vn * s / n
    xd = vr * c + 2 * vt * s
    yd = -2 * vr * s + vt * (4 * c - 3)
    zd = vn * c
    return np.concatenate([x, y, z], -1), np.concatenate([xd, yd, zd], -1)


def deviation_inertial(n: float, lead_s, dv_rtn, r_ref, v_ref) -> tuple[np.ndarray, np.ndarray]:
    """CW deviation mapped to the inertial frame of the reference state at that time."""
    pos, vel = cw_response(n, lead_s, np.asarray(dv_rtn, float))
    basis = rtn_basis(r_ref, v_ref)                      # (..., 3, 3), rows R, T, N
    omega_cross = np.stack([-n * pos[..., 1], n * pos[..., 0], np.zeros_like(pos[..., 0])], -1)
    d_r = np.einsum("...ji,...j->...i", basis, pos)
    d_v = np.einsum("...ji,...j->...i", basis, vel + omega_cross)
    return d_r, d_v


@dataclass(frozen=True)
class ManeuverRequest:
    target_pc: float = 1e-6
    max_lead_hours: float = 48.0
    max_dv_ms: float = 1.0
    satellite_mass_kg: float = 500.0
    isp_s: float = 1500.0           # electric propulsion; ~220 s for hydrazine
    verify_hours_after_tca: float = 12.0


def _solve_dv(m0: np.ndarray, w: np.ndarray, cov2: np.ndarray, hbr_km: float, target: float,
              dv_max_kms: float) -> float | None:
    """Smallest dv >= 0 (km/s) with Pc(m0 + dv w) <= target, or None within dv_max."""
    def pc(dv: float) -> float:
        return pc_circle(m0 + dv * w, cov2, hbr_km)

    if pc(0.0) <= target:
        return 0.0
    grid = np.geomspace(1e-7, dv_max_kms, 48)
    prev = 0.0
    for dv in grid:
        if pc(dv) <= target:
            lo, hi = prev, dv
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if pc(mid) <= target else (mid, hi)
            return hi
        prev = dv
    return None


def plan(catalog: Catalog, primary_norad: int, secondary_norad: int, tca: datetime,
         data_time: datetime, cov_model: CovarianceModel, req: ManeuverRequest) -> dict:
    t0 = time.perf_counter()
    ip, is_ = catalog.index_of(primary_norad), catalog.index_of(secondary_norad)
    f = catalog.frame
    rp, vp = propagate_one(catalog.satrecs[ip], tca)
    rs, vs = propagate_one(catalog.satrecs[is_], tca)
    age = lambda i: (tca - f.at[i, "epoch"].to_pydatetime()).total_seconds() / 86400.0  # noqa: E731
    cov_p = cov_model.eci_covariance(rp, vp, f.at[ip, "regime"], age(ip))
    cov_s = cov_model.eci_covariance(rs, vs, f.at[is_, "regime"], age(is_))
    hbr_km = float(f.at[ip, "hbr_m"] + f.at[is_, "hbr_m"]) / 1000.0
    geom = encounter_geometry(rp, vp, rs, vs, cov_p, cov_s)
    before = assess(geom, hbr_km)
    if f.at[ip, "eccentricity"] > 0.1:
        raise ValueError("Manoeuvre planning uses linear (CW) relative motion: near-circular orbits only")

    n = 2 * np.pi / (float(f.at[ip, "period_min"]) * 60.0)
    available_h = (tca - data_time).total_seconds() / 3600.0
    max_lead_h = min(req.max_lead_hours, available_h)
    if max_lead_h < 0.1:
        raise ValueError("TCA is too close to the data time to plan a burn")
    period_h = float(f.at[ip, "period_min"]) / 60.0
    leads_h = np.arange(0.1, max_lead_h + 1e-9, period_h / 12.0)

    # The burn moves the primary; in the encounter plane the miss moves the opposite way.
    plane = geom.plane_basis
    m0 = geom.miss_2d_km
    curves = {}
    for name, (axis, sign) in DIRECTIONS.items():
        unit = np.zeros(3)
        unit[axis] = sign
        d_r, _ = deviation_inertial(n, leads_h * 3600.0, np.tile(unit, (len(leads_h), 1)),
                                    np.tile(rp, (len(leads_h), 1)), np.tile(vp, (len(leads_h), 1)))
        w = -(d_r @ plane.T)  # (n_leads, 2): miss change per km/s of dv
        dv = [_solve_dv(m0, w_k, geom.cov_2d_km2, hbr_km, req.target_pc, req.max_dv_ms / 1000.0)
              for w_k in w]
        curves[name] = [None if d is None else d * 1e6 for d in dv]  # mm/s

    options = []
    for name, dvs in curves.items():
        for lead, dv_mm in zip(leads_h, dvs, strict=True):
            if dv_mm is not None:
                options.append((dv_mm, -lead, name, lead))
    if not options:
        best = None
    else:
        dv_mm, _, name, lead = min(options)
        late = [o for o in options if o[3] <= period_h]
        best = _option(name, lead, dv_mm, req)
        best["late"] = _option(*min(late)[2:4], min(late)[0], req) if late else None

    result = {
        "primary_norad": primary_norad, "secondary_norad": secondary_norad,
        "primary_name": str(f.at[ip, "name"]), "secondary_name": str(f.at[is_, "name"]),
        "tca": tca.isoformat(), "data_time": data_time.isoformat(),
        "request": req.__dict__,
        "before": {"pc": before.pc, "miss_km": float(np.linalg.norm(rs - rp)),
                   "miss_2d_km": m0.tolist(), "sigma_major_km": before.sigma_major_km},
        "period_hours": period_h,
        "lead_hours": leads_h.round(4).tolist(),
        "curves_mm_s": curves,
        "recommended": best,
        "seconds": time.perf_counter() - t0,
    }
    if best is not None:
        result["verification"] = verify(catalog, ip, is_, tca, best, n, cov_model,
                                        req.verify_hours_after_tca)
    return result


def _option(direction: str, lead_h: float, dv_mm_s: float, req: ManeuverRequest) -> dict:
    dv_ms = dv_mm_s / 1000.0
    prop = req.satellite_mass_kg * (1 - np.exp(-dv_ms / (req.isp_s * G0)))
    return {"direction": direction, "lead_hours": float(lead_h), "dv_mm_s": float(dv_mm_s),
            "propellant_g": float(prop * 1000.0)}


# --------------------------------------------------------------------------- verification

def _trajectory(catalog: Catalog, ip: int, burn: datetime, offsets: np.ndarray,
                dv_rtn: np.ndarray, n: float):
    """Primary position/velocity ``offsets`` s after the burn time: SGP4 plus CW deviation."""
    r, v, _ = propagate([catalog.satrecs[ip]], burn, offsets)
    r, v = r[0], v[0]
    after = offsets >= 0
    if after.any() and np.any(dv_rtn):
        d_r, d_v = deviation_inertial(n, offsets[after],
                                      np.tile(dv_rtn, (after.sum(), 1)), r[after], v[after])
        r = r.copy()
        v = v.copy()
        r[after] += d_r
        v[after] += d_v
    return r, v


def _close_approaches(catalog, ip, burn, offsets, dv_rtn, n, cand, sec_r, sec_v,
                      threshold_km=5.0):
    """Closest approaches (< threshold) between the (manoeuvred) primary and candidates.

    Same logic as the catalog screening: linear closest approach between 30 s samples with a
    curvature margin, then a bounded 1-D minimisation of the true distance."""
    r, v = _trajectory(catalog, ip, burn, offsets, dv_rtn, n)
    step = offsets[1] - offsets[0]
    dr = sec_r - r[None]
    dv = sec_v - v[None]
    dv2 = np.einsum("ijk,ijk->ij", dv, dv)
    tau = np.clip(-np.einsum("ijk,ijk->ij", dr, dv) / np.maximum(dv2, 1e-12), -step, step)
    d_lin = np.linalg.norm(dr + tau[..., None] * dv, axis=-1)
    hits = np.argwhere(d_lin < threshold_km + 4.0)
    found = {}
    for c, k in hits:
        t_seed = offsets[k] + tau[c, k]
        sat_s = catalog.satrecs[cand[c]]

        def dist(t, sat_s=sat_s):
            rp_, _ = _trajectory(catalog, ip, burn, np.array([t]), dv_rtn, n)
            rs_, _, _ = propagate([sat_s], burn, np.array([t]))
            return float(np.linalg.norm(rs_[0, 0] - rp_[0]))

        opt = minimize_scalar(dist, bounds=(t_seed - step, t_seed + step), method="bounded",
                              options={"xatol": 1e-3})
        if opt.fun < threshold_km:
            key = (int(cand[c]), round(opt.x / 600))
            if key not in found or found[key][1] > opt.fun:
                found[key] = (float(opt.x), float(opt.fun))
    return [(c, t, d) for (c, _), (t, d) in found.items()]


def verify(catalog: Catalog, ip: int, is_: int, tca: datetime, option: dict, n: float,
           cov_model: CovarianceModel, hours_after: float) -> dict:
    """Screen the primary before and after the burn against every object that can reach it."""
    f = catalog.frame
    burn = tca - timedelta(hours=option["lead_hours"])
    end_s = option["lead_hours"] * 3600.0 + hours_after * 3600.0
    offsets = np.arange(0.0, end_s + 30.0, 30.0)
    axis, sign = DIRECTIONS[option["direction"]]
    dv_rtn = np.zeros(3)
    dv_rtn[axis] = sign * option["dv_mm_s"] * 1e-6

    # Apogee/perigee filter: only objects whose altitude band overlaps the primary's.
    margin = 30.0 + abs(dv_rtn).sum() * 3 * end_s
    lo = f.at[ip, "perigee_km"] - margin
    hi = f.at[ip, "apogee_km"] + margin
    cand = np.flatnonzero((f["apogee_km"].to_numpy() >= lo) & (f["perigee_km"].to_numpy() <= hi))
    cand = cand[cand != ip]
    sec_r, sec_v, ok = propagate([catalog.satrecs[c] for c in cand], burn, offsets)
    sec_r[~ok] = 1e9

    def assess_all(found, manoeuvred: bool):
        rows = []
        for c, t, d in found:
            when = burn + timedelta(seconds=t)
            rp_, vp_ = _state_on(catalog, ip, burn, t, dv_rtn if manoeuvred else np.zeros(3), n)
            rs_, vs_ = propagate_one(catalog.satrecs[c], when)
            age = lambda i, w=when: (w - f.at[i, "epoch"].to_pydatetime()).total_seconds() / 86400  # noqa: E731
            try:
                g = encounter_geometry(rp_, vp_, rs_, vs_,
                                       cov_model.eci_covariance(rp_, vp_, f.at[ip, "regime"], age(ip)),
                                       cov_model.eci_covariance(rs_, vs_, f.at[c, "regime"], age(c)))
            except ValueError:
                continue
            res = assess(g, float(f.at[ip, "hbr_m"] + f.at[c, "hbr_m"]) / 1000.0)
            rows.append({"norad_id": int(f.at[c, "norad_id"]), "name": str(f.at[c, "name"]),
                         "object_type": str(f.at[c, "object_type"]), "tca": when.isoformat(),
                         "miss_km": d, "pc": res.pc})
        return rows

    base_found = _close_approaches(catalog, ip, burn, offsets, np.zeros(3), n, cand, sec_r, sec_v)
    man_found = _close_approaches(catalog, ip, burn, offsets, dv_rtn, n, cand, sec_r, sec_v)
    before = assess_all(base_found, manoeuvred=False)
    after = assess_all(man_found, manoeuvred=True)

    def match(row, rows):
        return [b for b in rows if b["norad_id"] == row["norad_id"]
                and abs(datetime.fromisoformat(b["tca"]) - datetime.fromisoformat(row["tca"]))
                < timedelta(minutes=10)]

    target = int(f.at[is_, "norad_id"])
    new = [a for a in after if not match(a, before) or a["pc"] > 10 * max(m["pc"] for m in match(a, before))]
    tgt_before = [b for b in before if b["norad_id"] == target]
    tgt_after = [a for a in after if a["norad_id"] == target]
    return {
        "burn_time": burn.isoformat(),
        "window_hours": end_s / 3600.0,
        "objects_checked": int(len(cand)),
        "target_before": max(tgt_before, key=lambda x: x["pc"]) if tgt_before else None,
        "target_after": max(tgt_after, key=lambda x: x["pc"]) if tgt_after else None,
        "encounters_before": len(before),
        "encounters_after": len(after),
        "new_or_worse": sorted(new, key=lambda x: -x["pc"])[:20],
        "max_new_pc": max((a["pc"] for a in new), default=0.0),
    }


def _state_on(catalog, ip, burn, t, dv_rtn, n):
    r, v = _trajectory(catalog, ip, burn, np.array([t]), dv_rtn, n)
    return r[0], v[0]
