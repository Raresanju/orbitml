"""What if a conjunction actually collides? Fragment generation and cloud screening.

Questions answered
------------------
* Is the collision catastrophic (both objects destroyed) and how many trackable fragments
  (>= 10 cm) does it create?
* Where do the fragments go? Fragments get different energies and spread into a band of
  altitudes far above and below the collision; the Gabbard diagram shows it.
* Which existing satellites are endangered by the cloud in the following hours, and how
  much does one collision add to the expected number of collisions for everyone else?
  That last number is the Kessler mechanism made concrete.

Fragments follow the NASA Standard Breakup Model (Johnson, Krisko, Liou & Anz-Meador,
"NASA's new breakup model of EVOLVE 4.0", Adv. Space Res. 28(9), 2001), the model used by
NASA's LEGEND and ESA's MASTER environment models:

* catastrophic if the specific energy of the projectile exceeds 40 J/g of target mass;
* number of fragments larger than L_c: N = 0.1 M^0.75 L_c^-1.71, with M the total mass for
  catastrophic collisions, else projectile mass times impact speed (km/s) squared;
* area-to-mass ratio from the model's size-dependent bimodal log-normal distribution;
* ejection speed log-normal with mean 0.9 log10(A/m) + 2.9 (m/s), isotropic direction.

The model does not conserve mass exactly; it is the empirical fit to ground tests and
observed breakups that the environment models use, and it reproduces observed fragment
counts to within a factor of about two (e.g. ~1,200 predicted vs ~2,000 catalogued for
Iridium 33 / Cosmos 2251).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np

from orbitml.analysis.common import altitude_km, histogram, summarise
from orbitml.assessment import assess_encounters
from orbitml.catalog.catalog import Catalog
from orbitml.propagation import propagate_one
from orbitml.risk.covariance import CovarianceModel
from orbitml.screening import ScreeningConfig, screen
from orbitml.synthetic import (
    SYNTHETIC_NORAD_BASE,
    SyntheticObject,
    build_synthetic_catalog,
    merge_catalogs,
    satrec_from_state,
)

CATASTROPHIC_J_PER_G = 40.0
DEFAULT_MASS_KG = {"PAY": 500.0, "R/B": 1500.0, "DEB": 10.0, "UNK": 100.0}
SGP4_RHO0 = 0.15696615   # kg / m^2 / Earth radius: B* = rho0 * Cd * (A/m) / 2
DRAG_COEFF = 2.2
ALT_EDGES = np.arange(200.0, 2025.0, 25.0)


@dataclass
class Fragments:
    lc_m: np.ndarray        # characteristic length
    am: np.ndarray          # area-to-mass ratio, m^2/kg
    area_m2: np.ndarray
    mass_kg: np.ndarray
    dv_kms: np.ndarray      # (n, 3) ejection velocity
    parent: np.ndarray      # 0 or 1
    catastrophic: bool
    specific_energy_j_g: float
    reference_mass_kg: float
    n_predicted: float      # model count >= lc_min before any cap


def _piecewise(x: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Constant y0 below x0, constant y1 above x1, linear in between."""
    return np.where(x <= x0, y0, np.where(x >= x1, y1, y0 + (y1 - y0) * (x - x0) / (x1 - x0)))


def area_to_mass(lc: np.ndarray, rng: np.random.Generator, spacecraft: bool = True) -> np.ndarray:
    """Sample A/m (m^2/kg) from the NASA SBM distribution for each characteristic length."""
    lam = np.log10(lc)
    # Large fragments (> 11 cm): bimodal log-normal (spacecraft parameters).
    if spacecraft:
        alpha = np.where(lam <= -1.95, 0.0, np.where(lam >= 0.55, 1.0, 0.3 + 0.4 * (lam + 1.2)))
        mu1 = _piecewise(lam, -1.1, -0.6, 0.0, -0.95)
        sig1 = _piecewise(lam, -1.3, 0.1, -0.3, 0.3)
        mu2 = _piecewise(lam, -0.7, -1.2, -0.1, -2.0)
        sig2 = _piecewise(lam, -0.5, 0.5, -0.3, 0.3)
    else:  # rocket body
        alpha = _piecewise(lam, -1.4, 1.0, 0.0, 0.5)
        mu1 = _piecewise(lam, -0.5, -0.45, 0.0, -0.9)
        sig1 = np.full_like(lam, 0.55)
        mu2 = np.full_like(lam, -0.9)
        sig2 = _piecewise(lam, -1.0, 0.28, 0.1, 0.1)
    first = rng.random(len(lc)) < alpha
    large = np.where(first, rng.normal(mu1, sig1), rng.normal(mu2, sig2))
    # Small fragments (< 8 cm): single log-normal; blend linearly in 8 - 11 cm.
    mu_s = _piecewise(lam, -1.75, -0.3, -1.25, -1.0)
    sig_s = np.where(lam <= -3.5, 0.2, 0.2 + 0.1333 * (lam + 3.5))
    small = rng.normal(mu_s, sig_s)
    w_large = np.clip((lc - 0.08) / 0.03, 0.0, 1.0)
    use_large = rng.random(len(lc)) < w_large
    return 10.0 ** np.where(use_large, large, small)


def average_area(lc: np.ndarray) -> np.ndarray:
    return np.where(lc < 0.00167, 0.540424 * lc**2, 0.556945 * lc**2.0047077)


def collision_fragments(m1: float, m2: float, impact_speed_kms: float, lc_min: float,
                        rng: np.random.Generator, max_fragments: int = 5000,
                        lc_max: float = 2.0, rocket_body: tuple[bool, bool] = (False, False),
                        ) -> Fragments:
    m_t, m_p = max(m1, m2), min(m1, m2)
    v_ms = impact_speed_kms * 1000.0
    e_star = 0.5 * m_p * v_ms**2 / (m_t * 1000.0)  # J per gram of target
    catastrophic = e_star >= CATASTROPHIC_J_PER_G
    m_ref = (m_t + m_p) if catastrophic else m_p * impact_speed_kms**2
    n_pred = 0.1 * m_ref**0.75 * lc_min**-1.71
    n = int(min(round(n_pred), max_fragments))

    # Sizes: inverse-CDF sample of the truncated power law N(>L) ~ L^-1.71.
    u = rng.random(n)
    a, b = lc_min**-1.71, lc_max**-1.71
    lc = (a - u * (a - b)) ** (-1 / 1.71)

    # Parent: proportional to mass for catastrophic collisions, otherwise the target cratering.
    if catastrophic:
        parent = (rng.random(n) < m2 / (m1 + m2)).astype(int)
    else:
        parent = np.full(n, 0 if m1 >= m2 else 1)
    am = np.empty(n)
    for k in (0, 1):
        sel = parent == k
        am[sel] = area_to_mass(lc[sel], rng, spacecraft=not rocket_body[k])
    area = average_area(lc)
    mass = area / am

    chi = np.log10(am)
    speed_ms = 10.0 ** rng.normal(0.9 * chi + 2.9, 0.4)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return Fragments(lc, am, area, mass, direction * speed_ms[:, None] / 1000.0, parent,
                     bool(catastrophic), float(e_star), float(m_ref), float(n_pred))


@dataclass(frozen=True)
class BreakupSpec:
    norad_a: int
    norad_b: int
    when: datetime
    mass_a_kg: float | None = None
    mass_b_kg: float | None = None
    lc_min_m: float = 0.10       # trackable size
    max_fragments: int = 5000
    seed: int = 7


@dataclass
class Cloud:
    """The fragments of one collision, fitted to SGP4 element sets at the collision time."""

    spec: BreakupSpec
    parent_index: tuple[int, int]
    types: tuple[str, str]
    masses: tuple[float, float]
    states: list[tuple[np.ndarray, np.ndarray]]
    impact_speed_kms: float
    fragments: Fragments
    objects: list[SyntheticObject]
    kept_lc: list[float]
    fit_err_km: list[float]
    dropped: dict[str, int]


def fragment_cloud(catalog: Catalog, spec: BreakupSpec) -> Cloud:
    """Generate the fragment cloud of ``spec``; deterministic for a given seed."""
    rng = np.random.default_rng(spec.seed)
    ia, ib = catalog.index_of(spec.norad_a), catalog.index_of(spec.norad_b)
    f = catalog.frame
    types = (str(f.at[ia, "object_type"]), str(f.at[ib, "object_type"]))
    masses = (spec.mass_a_kg or DEFAULT_MASS_KG.get(types[0], 100.0),
              spec.mass_b_kg or DEFAULT_MASS_KG.get(types[1], 100.0))
    states = [propagate_one(catalog.satrecs[i], spec.when) for i in (ia, ib)]
    impact = float(np.linalg.norm(states[0][1] - states[1][1]))
    frag = collision_fragments(masses[0], masses[1], impact, spec.lc_min_m, rng,
                               spec.max_fragments,
                               rocket_body=(types[0] == "R/B", types[1] == "R/B"))

    objects, dropped = [], {"reentry_or_unbound": 0}
    fit_err, kept_lc = [], []
    for k in range(len(frag.lc_m)):
        r, v = states[frag.parent[k]]
        bstar = float(np.clip(0.5 * DRAG_COEFF * SGP4_RHO0 * frag.am[k], 1e-6, 0.5))
        norad = SYNTHETIC_NORAD_BASE + 100_000 + k
        fitted = satrec_from_state(norad, spec.when, r, v + frag.dv_kms[k], bstar=bstar)
        if fitted is None:
            dropped["reentry_or_unbound"] += 1
            continue
        sat, err = fitted
        fit_err.append(err)
        kept_lc.append(frag.lc_m[k])
        objects.append(SyntheticObject(norad, f"FRAG-{k:04d}", "DEB", sat, spec.when,
                                       float(np.clip(frag.lc_m[k] / 2, 0.05, 5.0)), "fragment"))
    return Cloud(spec, (ia, ib), types, masses, states, impact, frag, objects, kept_lc, fit_err,
                 dropped)


def run_breakup(catalog: Catalog, spec: BreakupSpec, cfg: ScreeningConfig,
                cov_model: CovarianceModel, baseline_per_day: dict | None = None,
                progress: Callable[[float], None] | None = None) -> dict:
    t0 = time.perf_counter()
    c = fragment_cloud(catalog, spec)
    (ia, ib), types, masses, states = c.parent_index, c.types, c.masses, c.states
    impact, frag, objects, dropped = c.impact_speed_kms, c.fragments, c.objects, c.dropped
    fit_err, kept_lc = c.fit_err_km, c.kept_lc
    f = catalog.frame
    if progress:
        progress(0.05)

    base = catalog.subset(~np.isin(np.arange(len(catalog)), [ia, ib]))
    cloud = build_synthetic_catalog(objects)
    merged, idx = merge_catalogs(base, cloud)

    def sub(p: float) -> None:
        if progress:
            progress(0.05 + 0.9 * p)

    res = screen(merged, spec.when, cfg, progress=sub, focus=idx, cross_only=True)
    assessed = assess_encounters(merged, res.encounters, cov_model)
    days = cfg.horizon_hours / 24.0

    victims: dict[int, dict] = {}
    for a in assessed:
        frag_is_primary = a.primary_norad >= SYNTHETIC_NORAD_BASE
        norad, name, kind = ((a.secondary_norad, a.secondary_name, a.secondary_type)
                             if frag_is_primary else
                             (a.primary_norad, a.primary_name, a.primary_type))
        e = victims.setdefault(norad, {"norad_id": norad, "name": name, "object_type": kind,
                                       "encounters": 0, "expected_collisions": 0.0, "max_pc": 0.0,
                                       "closest_km": np.inf})
        e["encounters"] += 1
        e["expected_collisions"] += a.pc
        e["max_pc"] = max(e["max_pc"], a.pc)
        e["closest_km"] = min(e["closest_km"], a.miss_km)
    ranked = sorted(victims.values(), key=lambda e: -e["expected_collisions"])
    summary = summarise(assessed, days)
    payloads = [v for v in victims.values() if v["object_type"] == "PAY"]

    cf = cloud.frame
    span = np.zeros(len(ALT_EDGES) - 1, int)  # fragments whose orbit crosses each band
    for lo, hi in zip(cf["perigee_km"], cf["apogee_km"], strict=True):
        span += (ALT_EDGES[1:] > lo) & (ALT_EDGES[:-1] < hi)
    gabbard_idx = np.argsort(-np.asarray(kept_lc))[:2500]  # largest fragments first

    out = {
        "spec": asdict(spec) | {"when": spec.when.isoformat()},
        "parents": [
            {"norad_id": int(f.at[i, "norad_id"]), "name": str(f.at[i, "name"]),
             "object_type": types[n], "mass_kg": masses[n],
             "altitude_km": float(np.linalg.norm(states[n][0]) - 6378.137),
             "perigee_km": float(f.at[i, "perigee_km"]), "apogee_km": float(f.at[i, "apogee_km"]),
             "period_min": float(f.at[i, "period_min"])}
            for n, i in enumerate((ia, ib))],
        "impact_speed_kms": impact,
        "catastrophic": frag.catastrophic,
        "specific_energy_j_g": frag.specific_energy_j_g,
        "reference_mass_kg": frag.reference_mass_kg,
        "fragments_predicted": frag.n_predicted,
        "fragments_generated": int(len(frag.lc_m)),
        "fragments_in_orbit": len(objects),
        "fragments_dropped": dropped,
        "fit_error_m_p95": float(np.percentile(fit_err, 95) * 1000) if fit_err else None,
        "distributions": {
            "log10_lc_m": histogram(np.log10(frag.lc_m), np.linspace(-1, np.log10(2.0), 16)),
            "log10_am": histogram(np.log10(frag.am), np.linspace(-3, 1, 21)),
            "log10_dv_ms": histogram(np.log10(np.linalg.norm(frag.dv_kms, axis=1) * 1000),
                                     np.linspace(0, 3.5, 22)),
        },
        "altitude_span": {"edges": [float(e) for e in ALT_EDGES], "counts": span.tolist()},
        "gabbard": {
            "period_min": cf["period_min"].iloc[gabbard_idx].round(3).tolist(),
            "perigee_km": cf["perigee_km"].iloc[gabbard_idx].round(1).tolist(),
            "apogee_km": cf["apogee_km"].iloc[gabbard_idx].round(1).tolist(),
        } if len(cf) else {"period_min": [], "perigee_km": [], "apogee_km": []},
        "screening_window_hours": cfg.horizon_hours,
        "cloud_risk": summary,
        "objects_endangered": len(victims),
        "payloads_endangered": len(payloads),
        "payloads_pc_ge_1e-5": sum(1 for v in payloads if v["max_pc"] >= 1e-5),
        "top_endangered": [v | {"closest_km": float(v["closest_km"])} for v in ranked[:25]],
        "encounter_altitude_hist": histogram([altitude_km(a.primary_state) for a in assessed],
                                             ALT_EDGES),
        "seconds": time.perf_counter() - t0,
    }
    if baseline_per_day:
        base_rate = baseline_per_day.get("expected_collisions") or 0.0
        out["baseline_per_day"] = baseline_per_day
        out["increase_in_expected_collisions"] = (
            summary["per_day"]["expected_collisions"] / base_rate if base_rate else None)
    return out
