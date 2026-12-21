"""The screening must find every encounter a brute-force dense search finds, and nothing else."""

import numpy as np
import pytest
from scipy.signal import argrelmin

from orbitml.propagation import jd_from_offsets, propagate
from orbitml.screening import ScreeningConfig, curvature_margin_km, screen

THRESHOLD_KM = 5.0


@pytest.fixture(scope="module")
def result(catalog, start, sample):
    return screen(catalog, start, ScreeningConfig(horizon_hours=sample["horizon_hours"],
                                                  threshold_km=THRESHOLD_KM))


@pytest.fixture(scope="module")
def brute_force(catalog, start, sample):
    """Every pair's true local minima of separation, found independently of the screener.

    Sampling alone is not enough: at 7.7 km/s even a 2 s grid can sample a 2.6 km encounter
    at 6 km and miss it (the legacy prototype sampled every 30 minutes). So each grid minimum
    that could hide a sub-threshold encounter is re-sampled every 2 ms around it.
    """
    step = 2.0
    offsets = np.arange(0, sample["horizon_hours"] * 3600 + 1, step)
    r, _, _ = propagate(catalog.satrecs, start, offsets)
    n = len(catalog)
    found = []
    for a in range(n):
        d = np.linalg.norm(r[a + 1:] - r[a], axis=-1)  # (n-a-1, T)
        for k, row in enumerate(d):
            for t in argrelmin(row)[0]:
                if row[t] > THRESHOLD_KM + 16.0 * step:
                    continue
                b = a + 1 + k
                fine = np.arange(offsets[t] - step, offsets[t] + step, 0.002)
                rf, _, _ = propagate([catalog.satrecs[a], catalog.satrecs[b]], start, fine)
                df = np.linalg.norm(rf[1] - rf[0], axis=-1)
                m = int(np.argmin(df))
                if df[m] < THRESHOLD_KM:
                    found.append((a, b, fine[m], float(df[m])))
    return found


def test_fixture_has_encounters(result):
    assert result.stats.encounters >= 10


def test_every_brute_force_encounter_is_found(result, brute_force, start):
    found = {(min(e.i, e.j), max(e.i, e.j)): [] for e in result.encounters}
    for e in result.encounters:
        found[(min(e.i, e.j), max(e.i, e.j))].append(((e.tca - start).total_seconds(), e.miss_km))
    for a, b, t, d in brute_force:
        if d > THRESHOLD_KM - 0.1:  # grid sampling can put a near-threshold minimum either side
            continue
        hits = [m for tt, m in found.get((a, b), []) if abs(tt - t) < 0.01]
        assert hits, f"missed encounter {a}-{b} at {t:.0f}s ({d:.3f} km)"
        assert min(hits) == pytest.approx(d, abs=1e-3)  # Newton TCA beats a 2 ms scan


def test_no_spurious_encounters(result, brute_force, start):
    for e in result.encounters:
        t = (e.tca - start).total_seconds()
        pair = (min(e.i, e.j), max(e.i, e.j))
        near = [d for a, b, tt, d in brute_force if (a, b) == pair and abs(tt - t) < 0.01]
        assert near, f"encounter {pair} at {t:.0f}s not seen by brute force"
        assert e.miss_km <= THRESHOLD_KM


def test_tca_is_a_stationary_point_of_range(result, catalog, start):
    for e in result.encounters:
        dr, dv = e.r_j - e.r_i, e.v_j - e.v_i
        # Range rate at TCA: |dr . dv| / |dr| should be ~0 (km/s).
        assert abs(dr @ dv) / max(np.linalg.norm(dr), 1e-9) < 1e-3


def test_result_does_not_depend_on_grid_step(catalog, start, sample, result):
    coarse = screen(catalog, start, ScreeningConfig(horizon_hours=sample["horizon_hours"],
                                                    step_s=120.0, threshold_km=THRESHOLD_KM))
    key = lambda e: (min(e.i, e.j), max(e.i, e.j), round((e.tca - start).total_seconds()))  # noqa: E731
    assert {key(e) for e in coarse.encounters} == {key(e) for e in result.encounters}


def test_curvature_margin_is_conservative_but_bounded():
    # 485 km search radius, 60 s steps: a few km of slack on a 5 km threshold.
    m = curvature_margin_km(485.0, 60.0)
    assert 1.0 < m < 5.0


def test_jd_offsets_roll_over_day_boundary(start):
    jd, fr = jd_from_offsets(start, np.array([0.0, 86400.0 * 1.5]))
    assert ((jd[1] + fr[1]) - (jd[0] + fr[0])) == pytest.approx(1.5, abs=1e-9)
    assert (fr >= 0).all() and (fr < 1).all()
