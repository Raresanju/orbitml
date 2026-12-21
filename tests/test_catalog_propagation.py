from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from orbitml.catalog.catalog import build_catalog, estimate_hbr_m, orbit_shape
from orbitml.propagation import jd_from_offsets, propagate, rtn_basis, teme_to_geodetic


def test_catalog_orbits_are_physical(catalog):
    f = catalog.frame
    assert len(catalog) == len(f) == 43
    assert (f["perigee_km"] > 100).all()
    assert (f["apogee_km"] >= f["perigee_km"]).all()
    iss = f[f["norad_id"] == 25544].iloc[0]
    assert 380 < iss["perigee_km"] < 450
    assert iss["regime"] == "LEO"


def test_latest_epoch_wins_on_duplicates(sample):
    rec = next(r for r in sample["omm"] if r["NORAD_CAT_ID"] == 25544)
    older = {**rec, "EPOCH": "2020-01-01T00:00:00.000000", "MEAN_MOTION": 15.0}
    cat = build_catalog([older, rec])
    assert len(cat) == 1
    assert cat.frame["mean_motion"].iloc[0] == pytest.approx(rec["MEAN_MOTION"])


def test_epoch_without_fraction_is_accepted(sample):
    rec = {**sample["omm"][0], "EPOCH": "2026-12-20T12:00:00"}
    assert len(build_catalog([rec])) == 1


def test_orbit_shape_circular_leo():
    shape = orbit_shape(np.array([15.5]), np.array([0.0]))
    assert shape["perigee_km"][0] == pytest.approx(shape["apogee_km"][0])
    assert 350 < shape["perigee_km"][0] < 450
    assert shape["period_min"][0] == pytest.approx(1440 / 15.5)


def test_hbr_from_rcs_and_type_defaults():
    hbr = estimate_hbr_m(pd.Series(["PAY", "DEB", "PAY"]), pd.Series([np.pi * 4, None, None]))
    assert hbr.tolist() == pytest.approx([2.0, 0.5, 2.0])


def test_propagation_shapes_and_speed(catalog, start):
    offsets = np.arange(0, 600, 60.0)
    r, v, ok = propagate(catalog.satrecs, start, offsets)
    assert r.shape == v.shape == (len(catalog), len(offsets), 3)
    assert ok.all()
    radius = np.linalg.norm(r, axis=-1)
    speed = np.linalg.norm(v, axis=-1)
    leo = (catalog.frame["regime"] == "LEO").to_numpy()
    assert (radius[leo] > 6400).all() and (radius[leo] < 8500).all()
    assert (speed[leo] > 6.8).all() and (speed[leo] < 8.0).all()


def test_rtn_basis_is_orthonormal(catalog, start):
    r, v, _ = propagate(catalog.satrecs[:5], start, np.array([0.0]))
    basis = rtn_basis(r[:, 0], v[:, 0])
    for b in basis:
        assert np.allclose(b @ b.T, np.eye(3), atol=1e-12)


def test_geodetic_altitude_matches_radius(catalog, start):
    i = catalog.index_of(25544)
    offsets = np.array([0.0, 1800.0])
    r, _, _ = propagate([catalog.satrecs[i]], start, offsets)
    jd, fr = jd_from_offsets(start, offsets)
    geo = teme_to_geodetic(r[0], jd, fr)
    assert (np.abs(geo[:, 0]) <= 52).all()  # ISS inclination bounds latitude
    assert (geo[:, 2] > 350).all() and (geo[:, 2] < 450).all()


def test_failed_states_are_parked_far_away(catalog, start):
    # Far in the future a decaying LEO object errors out; it must not land near anything.
    r, _, ok = propagate(catalog.satrecs, start + timedelta(days=3650), np.array([0.0]))
    assert (np.linalg.norm(r[~ok[:, 0], 0], axis=-1) > 1e6).all()
