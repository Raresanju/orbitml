"""What-if congestion scenarios: add a hypothetical mega-constellation and re-screen.

Questions answered
------------------
* How many extra close approaches, high-risk events and expected collisions per day does a
  constellation of N satellites add on top of today's catalog?
* How many avoidance manoeuvres per day would its operator face?
* Which existing objects (payloads, debris) bear the new risk, and at what altitudes?
* How does risk scale with N? Encounters with the existing catalog should grow ~N, and
  encounters inside the constellation ~N^2: the sweep measures the exponents directly.

The constellation is a Walker-delta pattern T/P/F (T satellites in P equally spaced planes,
phasing F), the standard design for large LEO constellations. Its satellites are screened
against the full catalog and against each other with exactly the same pipeline as real
objects; only pairs that involve at least one new satellite are searched, and the baseline
comes from the latest stored catalog-only run.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

import numpy as np

from orbitml.analysis.common import altitude_km, histogram, summarise
from orbitml.assessment import assess_encounters
from orbitml.catalog.catalog import Catalog
from orbitml.constants import EARTH_RADIUS_KM, MU_EARTH
from orbitml.risk.covariance import CovarianceModel
from orbitml.screening import ScreeningConfig, screen
from orbitml.synthetic import (
    SYNTHETIC_NORAD_BASE,
    SyntheticObject,
    build_synthetic_catalog,
    merge_catalogs,
    satrec_from_elements,
)

ALT_EDGES = np.arange(200.0, 2025.0, 25.0)


@dataclass(frozen=True)
class ShellSpec:
    n_sats: int = 20_000
    altitude_km: float = 550.0
    inclination_deg: float = 53.0
    planes: int = 100
    phasing: int = 1
    altitude_spread_km: float = 0.0  # planes spread evenly over +/- half of this
    hbr_m: float = 5.0
    name: str = "shell"

    @property
    def sats_per_plane(self) -> int:
        return max(1, self.n_sats // self.planes)


def walker_shell(spec: ShellSpec, epoch: datetime, first_norad: int,
                 tracking_age_days: float = 0.0) -> list[SyntheticObject]:
    """Walker-delta i:T/P/F shell, circular, satellites defined at ``epoch``.

    ``tracking_age_days`` back-dates the epoch used for the covariance model, so the new
    satellites are assumed to be tracked as well as a typical catalog object, no better.
    """
    tracked_at = epoch - timedelta(days=tracking_age_days)
    s_per = spec.sats_per_plane
    total = s_per * spec.planes
    offsets = (np.linspace(-0.5, 0.5, spec.planes) * spec.altitude_spread_km
               if spec.planes > 1 else np.zeros(1))
    out = []
    for p in range(spec.planes):
        a = EARTH_RADIUS_KM + spec.altitude_km + offsets[p]
        n_rev_day = np.sqrt(MU_EARTH / a**3) * 86400.0 / (2 * np.pi)
        raan = 360.0 * p / spec.planes
        for s in range(s_per):
            m = 360.0 * s / s_per + 360.0 * spec.phasing * p / total
            norad = first_norad + len(out)
            sat = satrec_from_elements(norad, epoch, n_rev_day, 1e-4, spec.inclination_deg,
                                       raan, 0.0, m)
            out.append(SyntheticObject(norad, f"{spec.name.upper()}-{p:03d}-{s:03d}", "PAY", sat,
                                       tracked_at, spec.hbr_m, spec.name))
    return out


def run_scenario(catalog: Catalog, shells: Sequence[ShellSpec], start: datetime,
                 cfg: ScreeningConfig, cov_model: CovarianceModel,
                 progress: Callable[[float], None] | None = None) -> dict:
    t0 = time.perf_counter()
    leo = catalog.frame["regime"] == "LEO"
    age = float(np.median((start - catalog.frame.loc[leo, "epoch"]).dt.total_seconds()) / 86400.0)
    objects: list[SyntheticObject] = []
    for spec in shells:
        objects += walker_shell(spec, start, SYNTHETIC_NORAD_BASE + len(objects), max(age, 0.0))
    merged, idx = merge_catalogs(catalog, build_synthetic_catalog(objects))
    res = screen(merged, start, cfg, progress=progress, focus=idx)
    assessed = assess_encounters(merged, res.encounters, cov_model)
    days = cfg.horizon_hours / 24.0

    def synthetic(norad: int) -> bool:
        return norad >= SYNTHETIC_NORAD_BASE

    internal = [a for a in assessed if synthetic(a.primary_norad) and synthetic(a.secondary_norad)]
    external = [a for a in assessed if synthetic(a.primary_norad) != synthetic(a.secondary_norad)]

    by_type: dict[str, dict] = {}
    for kind in ("PAY", "DEB", "R/B", "UNK"):
        hits = [a for a in external if (a.secondary_type if synthetic(a.primary_norad)
                                        else a.primary_type) == kind]
        if hits:
            by_type[kind] = summarise(hits, days)

    # Existing objects that pick up the most risk from the new constellation.
    exposure: dict[int, dict] = {}
    for a in external:
        norad, name, kind = ((a.secondary_norad, a.secondary_name, a.secondary_type)
                             if synthetic(a.primary_norad)
                             else (a.primary_norad, a.primary_name, a.primary_type))
        e = exposure.setdefault(norad, {"norad_id": norad, "name": name, "object_type": kind,
                                        "encounters": 0, "expected_collisions": 0.0,
                                        "max_pc": 0.0})
        e["encounters"] += 1
        e["expected_collisions"] += a.pc
        e["max_pc"] = max(e["max_pc"], a.pc)
    exposed = sorted(exposure.values(), key=lambda e: -e["expected_collisions"])

    return {
        "shells": [asdict(s) | {"sats_per_plane": s.sats_per_plane,
                                "n_actual": s.sats_per_plane * s.planes} for s in shells],
        "n_new": len(objects),
        "n_catalog": len(catalog),
        "tracking_age_days": age,
        "window_start": start.isoformat(),
        "config": asdict(cfg),
        "new_vs_catalog": summarise(external, days),
        "within_constellation": summarise(internal, days),
        "total_added": summarise(external + internal, days),
        "by_catalog_type": by_type,
        "objects_exposed": len(exposure),
        "top_exposed": exposed[:25],
        "altitude_hist": {
            "new_vs_catalog": histogram([altitude_km(a.primary_state) for a in external], ALT_EDGES),
            "within_constellation": histogram([altitude_km(a.primary_state) for a in internal],
                                              ALT_EDGES),
        },
        "screening": {"coarse_pairs": res.stats.coarse_pairs,
                      "co_orbital_skipped": res.stats.co_orbital_skipped,
                      "seconds": time.perf_counter() - t0},
    }


def sweep_sizes(n_values: Sequence[int], altitude_km: float, inclination_deg: float,
                ) -> list[ShellSpec]:
    """Shells of growing size with the same aspect ratio (planes ~ sqrt(N / 2))."""
    specs = []
    for n in n_values:
        planes = max(1, round(np.sqrt(n / 2)))
        specs.append(ShellSpec(n_sats=int(n), altitude_km=altitude_km,
                               inclination_deg=inclination_deg, planes=planes,
                               name=f"sweep{n}"))
    return specs


def fit_power_law(n: Sequence[float], y: Sequence[float]) -> dict | None:
    """Least-squares fit y = c * N^k in log space, ignoring zero counts."""
    n, y = np.asarray(n, float), np.asarray(y, float)
    ok = (n > 0) & (y > 0)
    if ok.sum() < 2:
        return None
    k, log_c = np.polyfit(np.log(n[ok]), np.log(y[ok]), 1)
    return {"exponent": float(k), "coefficient": float(np.exp(log_c))}


def run_sweep(catalog: Catalog, n_values: Sequence[int], altitude: float, inclination: float,
              start: datetime, cfg: ScreeningConfig, cov_model: CovarianceModel,
              progress: Callable[[float], None] | None = None) -> dict:
    points = []
    specs = sweep_sizes(n_values, altitude, inclination)
    for k, spec in enumerate(specs):
        def sub(p: float, k=k) -> None:
            if progress:
                progress((k + p) / len(specs))
        r = run_scenario(catalog, [spec], start, cfg, cov_model, progress=sub)
        points.append({"n": r["n_new"],
                       "new_vs_catalog": r["new_vs_catalog"]["per_day"],
                       "within_constellation": r["within_constellation"]["per_day"],
                       "seconds": r["screening"]["seconds"]})
    ns = [p["n"] for p in points]
    fits = {}
    for group in ("new_vs_catalog", "within_constellation"):
        for metric in ("encounters_5km", "expected_collisions"):
            fits[f"{group}.{metric}"] = fit_power_law(ns, [p[group][metric] for p in points])
    return {"altitude_km": altitude, "inclination_deg": inclination,
            "window_start": start.isoformat(), "config": asdict(cfg), "points": points,
            "fits": fits}
