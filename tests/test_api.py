"""End to end: store the fixture catalog, run a screening job, query it over HTTP."""

import pytest
from fastapi.testclient import TestClient

from orbitml.db import session_factory
from orbitml.pipeline import create_run, execute_run, store_catalog
from orbitml.screening import ScreeningConfig


@pytest.fixture(scope="module")
def client(tmp_path_factory, catalog, start, sample):
    data_dir = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("ORBITML_DATA_DIR", str(data_dir))
    from orbitml.config import get_settings

    settings = get_settings()
    factory = session_factory(settings.resolved_database_url)
    with factory() as session:
        snap = store_catalog(session, catalog, "fixture")
        run_id = create_run(session, ScreeningConfig(horizon_hours=sample["horizon_hours"]),
                            window_start=start)
    execute_run(run_id, factory, settings, catalog=catalog, snapshot_id=snap)

    from orbitml.api.app import app

    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health_and_stats(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["objects"] == 43 and h["latest_run_id"] == 1
    s = client.get("/api/stats").json()
    assert s["latest_run"]["status"] == "succeeded"
    assert s["latest_run"]["n_encounters"] >= 10
    assert sum(s["objects_by_type"].values()) == 43


def test_conjunction_list_sorted_by_pc(client):
    body = client.get("/api/conjunctions", params={"limit": 100}).json()
    pcs = [c["pc"] for c in body["items"]]
    assert body["total"] == len(pcs) > 0
    assert pcs == sorted(pcs, reverse=True)
    for c in body["items"]:
        assert c["miss_km"] <= 5.0
        assert c["risk_tier"] in {"red", "amber", "green"}


def test_conjunction_filters(client):
    top = client.get("/api/conjunctions", params={"limit": 1}).json()["items"][0]
    by_obj = client.get("/api/conjunctions", params={"norad_id": top["primary_norad"]}).json()
    assert all(top["primary_norad"] in (c["primary_norad"], c["secondary_norad"])
               for c in by_obj["items"])
    by_tca = client.get("/api/conjunctions", params={"sort": "tca"}).json()["items"]
    assert [c["tca"] for c in by_tca] == sorted(c["tca"] for c in by_tca)
    assert client.get("/api/conjunctions", params={"sort": "drop table"}).status_code == 422


def test_conjunction_detail_has_trajectories(client):
    cid = client.get("/api/conjunctions", params={"limit": 1}).json()["items"][0]["id"]
    d = client.get(f"/api/conjunctions/{cid}").json()
    assert d["primary"]["norad_id"] == d["primary_norad"]
    assert len(d["history"]) == 1
    traj = d["trajectories"]
    assert len(traj["primary"]) == len(traj["secondary"]) == len(traj["offsets_s"]) == 121
    assert client.get("/api/conjunctions/999999").status_code == 404


def test_objects_track_and_positions(client):
    assert client.get("/api/objects", params={"q": "ISS"}).json()
    obj = client.get("/api/objects/25544").json()
    assert obj["regime"] == "LEO"
    track = client.get("/api/objects/25544/track", params={"minutes": 92, "points": 50}).json()
    assert len(track["geodetic"]) == 50
    pos = client.get("/api/positions").json()
    assert len(pos["xyz_km"]) == 3 * len(pos["norad_ids"]) == 3 * 43


def test_run_validation(client):
    assert client.post("/api/runs", json={"horizon_hours": 500}).status_code == 422


def _wait(client, analysis_id, timeout_s=120):
    import time

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        body = client.get(f"/api/analyses/{analysis_id}").json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.2)
    raise AssertionError("analysis did not finish")


def test_analyses_maneuver_breakup_and_density(client):
    top = client.get("/api/conjunctions", params={"limit": 1}).json()["items"][0]
    m = client.post("/api/analyses/maneuver", json={"conjunction_id": top["id"],
                                                    "target_pc": 1e-9, "max_lead_hours": 2})
    assert m.status_code == 202
    body = _wait(client, m.json()["id"])
    assert body["status"] == "succeeded", body["error"]
    assert body["result"]["lead_hours"] and "along-track +" in body["result"]["curves_mm_s"]

    b = client.post("/api/analyses/breakup", json={"conjunction_id": top["id"], "horizon_hours": 1,
                                                   "lc_min_m": 0.5})
    body = _wait(client, b.json()["id"])
    assert body["status"] == "succeeded", body["error"]
    assert body["result"]["fragments_in_orbit"] > 0
    assert body["summary"]["fragments"] == body["result"]["fragments_in_orbit"]

    # The live view rebuilds the same cloud from the stored seed.
    live = client.get(f"/api/live/analyses/{body['id']}").json()
    assert live["kind"] == "breakup" and live["count"] == body["result"]["fragments_in_orbit"]
    assert len(live["elements"]["MEAN_MOTION"]) == live["count"] == len(live["lc_m"])
    assert client.get(f"/api/live/analyses/{m.json()['id']}").status_code == 400

    d = _wait(client, client.post("/api/analyses/density").json()["id"])
    assert d["status"] == "succeeded" and d["result"]["peak_band_km"]
    latest = client.get("/api/analyses/latest/maneuver", params={"conjunction_id": top["id"]})
    assert latest.status_code == 200
    assert client.get("/api/analyses", params={"kind": "breakup"}).json()[0]["kind"] == "breakup"
    assert client.post("/api/analyses/maneuver", json={"conjunction_id": 999999}).status_code == 404
    assert client.post("/api/analyses/breakup", json={}).status_code == 422


def test_live_catalog_elements_reproduce_backend_sgp4(client):
    """Elements sent to the browser must give the backend's own positions."""
    from datetime import datetime

    from sgp4 import omm
    from sgp4.api import Satrec, jday

    body = client.get("/api/live/catalog").json()
    assert body["count"] == len(body["norad_id"]) == len(body["elements"]["EPOCH"])
    k = 0
    fields = {key: str(col[k]) for key, col in body["elements"].items()}
    fields |= {"OBJECT_NAME": body["name"][k], "OBJECT_ID": "X", "NORAD_CAT_ID": "1",
               "ELEMENT_SET_NO": "999", "REV_AT_EPOCH": "0", "EPHEMERIS_TYPE": "0",
               "CLASSIFICATION_TYPE": "U", "MEAN_MOTION_DOT": "0", "MEAN_MOTION_DDOT": "0"}
    sat = Satrec()
    omm.initialize(sat, fields)
    pos = client.get("/api/positions").json()
    i = pos["norad_ids"].index(body["norad_id"][k])
    t = datetime.fromisoformat(pos["time"])
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
    err, r, _ = sat.sgp4(jd, fr)
    assert err == 0
    assert max(abs(a - b) for a, b in zip(r, pos["xyz_km"][3 * i:3 * i + 3], strict=True)) < 0.2
    assert client.get("/api/live/analyses/999999").status_code == 404
