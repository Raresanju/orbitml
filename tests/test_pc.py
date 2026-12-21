import numpy as np
import pytest
from scipy import integrate

from orbitml.risk.pc import assess, encounter_geometry, pc_circle, risk_tier


def test_isotropic_centred_matches_closed_form():
    sigma, hbr = 0.2, 0.02
    expected = 1 - np.exp(-(hbr**2) / (2 * sigma**2))
    assert pc_circle(np.zeros(2), np.eye(2) * sigma**2, hbr) == pytest.approx(expected, rel=1e-10)


def test_offset_correlated_matches_brute_force():
    miss = np.array([0.3, 0.1])
    cov = np.array([[0.04, 0.015], [0.015, 0.01]])
    hbr = 0.05
    inv, det = np.linalg.inv(cov), np.linalg.det(cov)

    def density(z, x):
        d = np.array([x, z]) - miss
        return np.exp(-0.5 * d @ inv @ d) / (2 * np.pi * np.sqrt(det))

    ref, _ = integrate.dblquad(density, -hbr, hbr, lambda x: -np.sqrt(hbr**2 - x**2),
                               lambda x: np.sqrt(hbr**2 - x**2), epsabs=1e-14)
    assert pc_circle(miss, cov, hbr) == pytest.approx(ref, rel=1e-8)


def test_small_hbr_limit():
    sigma, hbr, d = 0.5, 0.001, 0.7
    approx = hbr**2 / (2 * sigma**2) * np.exp(-(d**2) / (2 * sigma**2))
    assert pc_circle(np.array([d, 0.0]), np.eye(2) * sigma**2, hbr) == pytest.approx(approx, rel=1e-4)


def test_far_miss_is_zero_not_negative():
    assert pc_circle(np.array([50.0, 0.0]), np.eye(2) * 0.01, 0.01) == 0.0


def test_encounter_plane_is_perpendicular_to_relative_velocity():
    r1, v1 = np.array([7000.0, 0, 0]), np.array([0, 7.5, 0])
    r2, v2 = np.array([7000.4, 0.0, 0.0]), np.array([0, -3.0, 6.5])  # r_rel perpendicular to v_rel
    g = encounter_geometry(r1, v1, r2, v2, np.eye(3) * 0.01, np.eye(3) * 0.01)
    v_rel = v2 - v1
    assert np.allclose(g.plane_basis @ v_rel, 0.0, atol=1e-12)
    assert g.miss_km == pytest.approx(0.4)
    # Isotropic 3-D covariance stays isotropic in any plane.
    assert np.allclose(g.cov_2d_km2, np.eye(2) * 0.02)


def test_pc_max_bounds_pc_and_dilution_flag():
    cov3 = np.diag([0.01, 4.0, 0.04])
    r1, v1 = np.array([7000.0, 0, 0]), np.array([0, 7.5, 0])
    r2, v2 = np.array([7000.2, 0, 0]), np.array([0, 0.0, 7.5])
    g = encounter_geometry(r1, v1, r2, v2, cov3, cov3)
    res = assess(g, 0.01)
    assert 0 <= res.pc <= res.pc_max <= 1
    huge = encounter_geometry(r1, v1, r2, v2, cov3 * 1e4, cov3 * 1e4)
    assert assess(huge, 0.01).dilution


@pytest.mark.parametrize(("pc", "tier"), [(1e-3, "red"), (1e-4, "red"), (5e-6, "amber"), (1e-9, "green")])
def test_risk_tiers(pc, tier):
    assert risk_tier(pc) == tier
