"""All-vs-all conjunction screening.

The search is exhaustive for the chosen threshold, not a sampling of snapshots:

1. **Coarse sweep.** The whole catalog is propagated on a time grid of step ``dt``. If two
   objects come within ``D`` km of each other at some instant t*, then at the grid point
   t_k nearest to t* (|t_k - t*| <= dt/2) their separation is at most
   ``D + v_rel_max * dt / 2``. A KD-tree radius query with that bound therefore cannot miss
   any encounter closer than D, as long as relative speed stays below ``v_rel_max``
   (16 km/s covers head-on LEO encounters).
2. **Linear prefilter.** For each candidate pair the straight-line closest approach around
   t_k is computed. Relative motion is extremely close to linear over a minute (the relative
   acceleration of two nearby objects is the tiny gravity-gradient term), and a margin
   for that curvature is added, so pairs that cannot get within D are dropped cheaply.
3. **TCA refinement.** Surviving seeds are refined with full SGP4: Newton iteration on
   the range-rate function g(t) = dr . dv, which is zero at closest approach.

Pairs moving at almost the same velocity (docked vehicles, satellites still in their deploy
train, formation flyers) are counted but not reported: the short-encounter model behind
collision probability does not apply to them, and operators treat them separately.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from scipy.spatial import cKDTree

from orbitml.catalog.catalog import Catalog
from orbitml.constants import EARTH_RADIUS_KM, MU_EARTH
from orbitml.propagation import jd_from_offsets, propagate, time_grid

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScreeningConfig:
    horizon_hours: float = 24.0
    step_s: float = 60.0
    threshold_km: float = 5.0
    max_rel_speed_kms: float = 16.0
    co_orbital_speed_kms: float = 0.05
    chunk_steps: int = 60


@dataclass(frozen=True)
class Encounter:
    i: int                      # catalog index of the first object
    j: int                      # catalog index of the second object
    tca: datetime
    miss_km: float
    rel_speed_kms: float
    r_i: np.ndarray
    v_i: np.ndarray
    r_j: np.ndarray
    v_j: np.ndarray


@dataclass
class ScreeningStats:
    n_objects: int = 0
    n_steps: int = 0
    search_radius_km: float = 0.0
    coarse_pairs: int = 0
    linear_candidates: int = 0
    refined_seeds: int = 0
    co_orbital_skipped: int = 0
    encounters: int = 0
    timings_s: dict[str, float] = field(default_factory=dict)


@dataclass
class ScreeningResult:
    start: datetime
    config: ScreeningConfig
    encounters: list[Encounter]
    stats: ScreeningStats


def curvature_margin_km(search_radius_km: float, step_s: float) -> float:
    """Upper bound on the error of linear relative motion over one grid step.

    Relative acceleration of two objects separated by s is bounded by the gravity gradient,
    at most 3 mu / r^3 * s (radial direction), largest at the lowest orbits.
    """
    r_min = EARTH_RADIUS_KM + 120.0
    a_rel = 3.0 * MU_EARTH / r_min**3 * search_radius_km
    return 0.5 * a_rel * step_s**2


def _pairs_within(pos: np.ndarray, radius: float, focus: np.ndarray | None,
                  others: np.ndarray | None = None):
    """Index pairs (i < j) closer than ``radius``.

    With ``focus``, only pairs touching the focus set; with ``others`` as well, only pairs
    between focus and others (a fresh fragment cloud is not screened against itself).
    """
    if focus is None:
        pairs = cKDTree(pos).query_pairs(radius, output_type="ndarray")
        return pairs[:, 0], pairs[:, 1]
    target = np.arange(len(pos)) if others is None else others
    hits = cKDTree(pos[focus]).sparse_distance_matrix(cKDTree(pos[target]), radius,
                                                      output_type="ndarray")
    a, b = focus[hits["i"]], target[hits["j"]].astype(np.int64)
    i, j = np.minimum(a, b), np.maximum(a, b)
    keep = i != j
    i, j = i[keep], j[keep]
    if len(i):  # a focus-focus pair is reported from both ends
        key = np.unique(i * len(pos) + j)
        i, j = key // len(pos), key % len(pos)
    return i, j


def _coarse_candidates(r, v, ok, offsets, cfg, radius, margin, stats, focus=None, others=None):
    """Yield (i, j, t_seed_s) arrays for one chunk of grid steps."""
    seeds_i, seeds_j, seeds_t = [], [], []
    for k in range(r.shape[1]):
        pos = r[:, k]
        i, j = _pairs_within(pos, radius, focus, others)
        if len(i) == 0:
            continue
        valid = ok[i, k] & ok[j, k]
        i, j = i[valid], j[valid]
        stats.coarse_pairs += len(i)

        dr = pos[j] - pos[i]
        dv = v[j, k] - v[i, k]
        dv2 = np.einsum("ij,ij->i", dv, dv)
        co_orbital = dv2 < cfg.co_orbital_speed_kms**2
        stats.co_orbital_skipped += int(co_orbital.sum())

        with np.errstate(divide="ignore", invalid="ignore"):
            tau = -np.einsum("ij,ij->i", dr, dv) / dv2
        tau = np.clip(np.nan_to_num(tau), -cfg.step_s, cfg.step_s)
        d_lin = np.linalg.norm(dr + tau[:, None] * dv, axis=1)
        keep = (~co_orbital) & (d_lin <= cfg.threshold_km + margin)
        if keep.any():
            seeds_i.append(i[keep])
            seeds_j.append(j[keep])
            seeds_t.append(offsets[k] + tau[keep])
    if not seeds_i:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    return np.concatenate(seeds_i), np.concatenate(seeds_j), np.concatenate(seeds_t)


def _merge_seeds(i, j, t, tol_s):
    """Collapse seeds of the same pair that lie within ``tol_s`` of each other."""
    if len(i) == 0:
        return i, j, t
    order = np.lexsort((t, j, i))
    i, j, t = i[order], j[order], t[order]
    new_group = np.ones(len(i), bool)
    new_group[1:] = (i[1:] != i[:-1]) | (j[1:] != j[:-1]) | (np.diff(t) > tol_s)
    starts = np.flatnonzero(new_group)
    # Use the median seed time of each group as the starting point for Newton.
    t_med = np.array([np.median(g) for g in np.split(t, starts[1:])])
    return i[starts], j[starts], t_med


def _state(sat, start, offset_s):
    jd, fr = jd_from_offsets(start, np.array([offset_s]))
    err, r, v = sat.sgp4(jd[0], fr[0])
    if err:
        return None, None
    return np.array(r), np.array(v)


def refine_tca(sat_i, sat_j, start: datetime, t0_s: float, window_s: float,
               tol_s: float = 1e-3, max_iter: int = 20):
    """Newton iteration on g(t) = dr . dv. Returns (t_s, r_i, v_i, r_j, v_j) or None."""
    t = t0_s
    lo, hi = t0_s - window_s, t0_s + window_s
    for _ in range(max_iter):
        ri, vi = _state(sat_i, start, t)
        rj, vj = _state(sat_j, start, t)
        if ri is None or rj is None:
            return None
        dr, dv = rj - ri, vj - vi
        dv2 = float(dv @ dv)
        if dv2 < 1e-12:
            return None
        step = -float(dr @ dv) / dv2
        t_new = min(max(t + step, lo), hi)
        if abs(t_new - t) < tol_s:
            t = t_new
            break
        t = t_new
    ri, vi = _state(sat_i, start, t)
    rj, vj = _state(sat_j, start, t)
    if ri is None or rj is None:
        return None
    return t, ri, vi, rj, vj


def screen(catalog: Catalog, start: datetime, cfg: ScreeningConfig = ScreeningConfig(),
           progress: Callable[[float], None] | None = None,
           focus: np.ndarray | None = None, cross_only: bool = False) -> ScreeningResult:
    """Screen the catalog. ``focus`` (catalog indices) limits the search to pairs that involve
    at least one of those objects: new satellites or fragments against everything else.
    ``cross_only`` also drops pairs inside the focus set."""
    others = None
    if focus is not None:
        focus = np.unique(np.asarray(focus, dtype=np.int64))
        if cross_only:
            others = np.setdiff1d(np.arange(len(catalog)), focus)
    stats = ScreeningStats(n_objects=len(catalog))
    offsets = time_grid(start, cfg.horizon_hours * 3600.0, cfg.step_s)
    stats.n_steps = len(offsets)
    radius = cfg.threshold_km + cfg.max_rel_speed_kms * cfg.step_s / 2.0
    margin = curvature_margin_km(radius, cfg.step_s)
    stats.search_radius_km = radius

    t0 = time.perf_counter()
    prop_s = 0.0
    all_i, all_j, all_t = [], [], []
    for c0 in range(0, len(offsets), cfg.chunk_steps):
        chunk = offsets[c0:c0 + cfg.chunk_steps]
        tp = time.perf_counter()
        r, v, ok = propagate(catalog.satrecs, start, chunk)
        prop_s += time.perf_counter() - tp
        si, sj, st = _coarse_candidates(r, v, ok, chunk, cfg, radius, margin, stats, focus,
                                        others)
        all_i.append(si)
        all_j.append(sj)
        all_t.append(st)
        if progress:
            progress(min(1.0, (c0 + len(chunk)) / len(offsets)) * 0.8)
    stats.timings_s["propagation"] = prop_s
    stats.timings_s["coarse_sweep"] = time.perf_counter() - t0 - prop_s

    i = np.concatenate(all_i)
    j = np.concatenate(all_j)
    t = np.concatenate(all_t)
    stats.linear_candidates = len(i)
    i, j, t = _merge_seeds(i, j, t, tol_s=cfg.step_s)
    stats.refined_seeds = len(i)

    t1 = time.perf_counter()
    horizon_s = offsets[-1]
    found: dict[tuple[int, int, int], Encounter] = {}
    for n, (a, b, ts) in enumerate(zip(i, j, t, strict=True)):
        res = refine_tca(catalog.satrecs[a], catalog.satrecs[b], start, ts, window_s=cfg.step_s)
        if res is None:
            continue
        tca_s, ri, vi, rj, vj = res
        if tca_s < 0 or tca_s > horizon_s:
            continue
        miss = float(np.linalg.norm(rj - ri))
        if miss > cfg.threshold_km:
            continue
        key = (int(a), int(b), round(tca_s))
        enc = Encounter(int(a), int(b), start + timedelta(seconds=float(tca_s)), miss,
                        float(np.linalg.norm(vj - vi)), ri, vi, rj, vj)
        if key not in found or found[key].miss_km > miss:
            found[key] = enc
        if progress and n % 200 == 0:
            progress(0.8 + 0.2 * n / max(len(i), 1))
    stats.timings_s["refinement"] = time.perf_counter() - t1

    encounters = sorted(found.values(), key=lambda e: e.tca)
    stats.encounters = len(encounters)
    log.info("Screening: %d objects, %d steps, %d coarse pairs, %d seeds, %d encounters",
             stats.n_objects, stats.n_steps, stats.coarse_pairs, stats.refined_seeds,
             stats.encounters)
    return ScreeningResult(start, cfg, encounters, stats)
