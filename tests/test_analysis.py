"""What-if analyses: focus screening, synthetic objects, breakup model, manoeuvre planning."""

from datetime import timedelta

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from orbitml.analysis.breakup import area_to_mass, collision_fragments
from orbitml.analysis.constellation import ShellSpec, fit_power_law, walker_shell
from orbitml.analysis.maneuver import ManeuverRequest, _solve_dv, cw_response, plan
from orbitml.assessment import assess_encounters
from orbitml.constants import EARTH_RADIUS_KM, MU_EARTH
from orbitml.propagation import propagate, propagate_one
from orbitml.risk.covariance import CovarianceModel
from orbitml.risk.pc import pc_circle
from orbitml.screening import ScreeningConfig, screen
from orbitml.synthetic import build_synthetic_catalog, satrec_from_state, state_to_elements

# --------------------------------------------------------------------------- screening modes


@pytest.fixture(scope="module")
def full(catalog, start, sample):
    return screen(catalog, start, ScreeningConfig(horizon_hours=sample["horizon_hours"]))


def _pairs(result):
    return {(e.i, e.j, round(e.tca.timestamp())) for e in result.encounters}


def test_focus_screening_matches_full_screening_restricted_to_focus(catalog, start, sample, full):
    focus = np.array([0, 3, 7, 11, 20])
    got = screen(catalog, start, ScreeningConfig(horizon_hours=sample["horizon_hours"]),
                 focus=focus)
    expected = {p for p in _pairs(full) if p[0] in focus or p[1] in focus}
    assert _pairs(got) == expected


def test_cross_only_drops_pairs_inside_the_focus_set(catalog, start, sample, full):
    involved = sorted({e.i for e in full.encounters} | {e.j for e in full.encounters})
    focus = np.array(involved[: len(involved) // 2])
    got = screen(catalog, start, ScreeningConfig(horizon_hours=sample["horizon_hours"]),
                 focus=focus, cross_only=True)
    expected = {p for p in _pairs(full) if (p[0] in focus) != (p[1] in focus)}
    assert _pairs(got) == expected


# --------------------------------------------------------------------------- synthetic objects


def test_state_fit_reproduces_state_and_orbit(catalog, start):
    for k in (0, 5, 17):
        r, v = propagate_one(catalog.satrecs[k], start)
        sat, err_km = satrec_from_state(1, start, r, v, bstar=catalog.satrecs[k].bstar)
        assert err_km < 1e-3
        later = start + timedelta(hours=6)
        drift = np.linalg.norm(propagate_one(sat, later)[0] - propagate_one(catalog.satrecs[k], later)[0])
        assert drift < 0.5  # mean-element fit keeps the trajectory, not just the epoch state


def test_elements_round_trip_two_body():
    r = np.array([7000.0, 0.0, 0.0])
    v = np.array([0.0, 6.5, 3.0])
    el = state_to_elements(r, v)
    assert el["a_km"] == pytest.approx(1 / (2 / 7000 - (6.5**2 + 9) / MU_EARTH), rel=1e-12)
    assert el["inc_deg"] == pytest.approx(np.degrees(np.arctan2(3.0, 6.5)), abs=1e-9)


def test_walker_shell_geometry(start):
    spec = ShellSpec(n_sats=120, altitude_km=550, inclination_deg=53, planes=12, phasing=1)
    objs = walker_shell(spec, start, 800_000)
    assert len(objs) == 120
    cat = build_synthetic_catalog(objs)
    assert np.allclose(cat.frame["inclination_deg"], 53.0)
    raan = np.sort(np.unique(cat.frame["raan_deg"].round(6)))
    assert np.allclose(np.diff(raan), 30.0)
    r, _, ok = propagate(cat.satrecs, start, np.array([0.0, 3000.0]))
    alt = np.linalg.norm(r, axis=-1) - EARTH_RADIUS_KM
    assert ok.all() and np.all(np.abs(alt - 550) < 15)  # mean vs osculating altitude


def test_power_law_fit_recovers_exponent():
    n = np.array([1e3, 2e3, 4e3, 8e3])
    fit = fit_power_law(n, 3e-4 * n**2)
    assert fit["exponent"] == pytest.approx(2.0, abs=1e-9)


# --------------------------------------------------------------------------- breakup model


def test_iridium_cosmos_fragment_count():
    """NASA SBM: N(>=10 cm) = 0.1 * (560 + 900)^0.75 * 0.1^-1.71, about 1,200."""
    frag = collision_fragments(560.0, 900.0, 11.7, 0.10, np.random.default_rng(0))
    assert frag.catastrophic
    assert frag.n_predicted == pytest.approx(0.1 * 1460**0.75 * 0.1**-1.71)
    assert len(frag.lc_m) == round(frag.n_predicted)
    assert frag.lc_m.min() >= 0.10


def test_small_impact_is_not_catastrophic():
    frag = collision_fragments(0.01, 1000.0, 10.0, 0.10, np.random.default_rng(0))
    assert not frag.catastrophic
    assert frag.reference_mass_kg == pytest.approx(0.01 * 10.0**2)


def test_area_to_mass_and_ejection_speed_are_physical():
    rng = np.random.default_rng(1)
    lc = np.full(20000, 0.2)
    am = area_to_mass(lc, rng)
    assert 0.02 < np.median(am) < 0.5          # typical catalogued debris A/m
    frag = collision_fragments(500.0, 500.0, 10.0, 0.10, rng)
    speed = np.linalg.norm(frag.dv_kms, axis=1) * 1000
    assert 30 < np.median(speed) < 400          # tens to hundreds of m/s
    direction = frag.dv_kms / np.linalg.norm(frag.dv_kms, axis=1, keepdims=True)
    assert np.abs(direction.mean(axis=0)).max() < 0.1  # isotropic


# --------------------------------------------------------------------------- manoeuvres


def test_clohessy_wiltshire_matches_two_body_integration():
    r0 = np.array([6928.0, 0.0, 0.0])
    v_circ = np.sqrt(MU_EARTH / 6928.0)
    v0 = np.array([0.0, v_circ, 0.0])
    n = v_circ / 6928.0
    dv = 1e-4  # 10 cm/s along-track

    def rhs(_, y):
        r = y[:3]
        return np.concatenate([y[3:], -MU_EARTH * r / np.linalg.norm(r) ** 3])

    t = 3 * 3600.0
    base = solve_ivp(rhs, (0, t), np.concatenate([r0, v0]), rtol=1e-12, atol=1e-12).y[:, -1]
    burn = solve_ivp(rhs, (0, t), np.concatenate([r0, v0 + [0, dv, 0]]),
                     rtol=1e-12, atol=1e-12).y[:, -1]
    rb, vb = base[:3], base[3:]
    r_hat = rb / np.linalg.norm(rb)
    n_hat = np.cross(rb, vb) / np.linalg.norm(np.cross(rb, vb))
    t_hat = np.cross(n_hat, r_hat)
    exact = np.array([r_hat, t_hat, n_hat]) @ (burn[:3] - rb)
    cw, _ = cw_response(n, t, np.array([0.0, dv, 0.0]))
    assert np.linalg.norm(cw - exact) / np.linalg.norm(exact) < 0.02


def test_solve_dv_hits_the_target():
    cov = np.eye(2) * 0.01
    target = 1e-6
    dv = _solve_dv(np.zeros(2), np.array([1000.0, 0.0]), cov, 0.01, target, 1e-2)
    assert pc_circle(np.array([1000.0 * dv, 0.0]), cov, 0.01) <= target
    assert pc_circle(np.array([1000.0 * dv * 0.99, 0.0]), cov, 0.01) > target


def test_plan_reduces_pc_of_the_worst_fixture_event(catalog, start, full):
    cov = CovarianceModel()
    assessed = assess_encounters(catalog, full.encounters, cov)
    worst = max(assessed, key=lambda a: a.pc)
    tca = worst.tca.to_pydatetime()
    target = max(worst.pc / 100, 1e-12)
    out = plan(catalog, worst.primary_norad, worst.secondary_norad, tca, start, cov,
               ManeuverRequest(target_pc=target, max_lead_hours=2.0, verify_hours_after_tca=1.0))
    rec = out["recommended"]
    assert rec is not None and rec["dv_mm_s"] > 0
    after = out["verification"]["target_after"]
    assert after is None or after["pc"] <= 2 * target
