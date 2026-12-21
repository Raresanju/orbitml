"""Service layer: catalog ingestion and screening runs, persisted to the database."""

from __future__ import annotations

import logging
import time
import traceback
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from orbitml.assessment import assess_encounters
from orbitml.catalog.catalog import Catalog, build_catalog
from orbitml.catalog.celestrak import fetch_gp_group, fetch_satcat
from orbitml.config import Settings
from orbitml.db import (
    CatalogSnapshot,
    Conjunction,
    ConjunctionEvent,
    ElementSet,
    ScreeningRun,
    SpaceObject,
    utcnow,
)
from orbitml.risk.covariance import load_covariance_model
from orbitml.screening import ScreeningConfig, screen

log = logging.getLogger(__name__)

EVENT_MATCH_TOLERANCE_S = 600.0
# Most of the thousands of encounters inside 5 km have Pc that is zero to machine precision.
# Keep the ones worth looking at; totals are still recorded in the run statistics.
PERSIST_MIN_PC = 1e-10
PERSIST_MAX_MISS_KM = 1.0


def _upsert_ignore(session: Session, table, rows: list[dict]) -> int:
    if not rows:
        return 0
    dialect = session.get_bind().dialect.name
    insert = pg_insert if dialect == "postgresql" else sqlite_insert
    inserted = 0
    for start in range(0, len(rows), 2000):
        stmt = insert(table).values(rows[start:start + 2000]).on_conflict_do_nothing()
        inserted += session.execute(stmt).rowcount or 0
    return inserted


# ---------------------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------------------

def ingest_catalog(session: Session, settings: Settings, force: bool = False) -> tuple[Catalog, int]:
    """Download (or reuse the cached) catalog, store it, and return it with its snapshot id."""
    records: list[dict] = []
    for group in settings.celestrak_groups:
        records.extend(fetch_gp_group(group, settings, force=force))
    catalog = build_catalog(records, fetch_satcat(settings, force=force))
    return catalog, store_catalog(session, catalog, ",".join(settings.celestrak_groups))


def store_catalog(session: Session, catalog: Catalog, groups: str) -> int:
    """Record a snapshot: replace current object metadata and add any new element sets."""
    f = catalog.frame
    snapshot = CatalogSnapshot(groups=groups, n_objects=len(f))
    session.add(snapshot)
    session.flush()

    now = utcnow().replace(tzinfo=None)
    objects, elsets = [], []
    for row in f.itertuples(index=False):
        epoch = row.epoch.to_pydatetime().astimezone(UTC).replace(tzinfo=None)
        objects.append(dict(
            norad_id=int(row.norad_id), name=row.name, intl_designator=row.intl_designator,
            object_type=row.object_type, owner=None if pd.isna(row.owner) else str(row.owner),
            rcs_m2=None if pd.isna(row.rcs_m2) else float(row.rcs_m2), hbr_m=float(row.hbr_m),
            regime=row.regime, perigee_km=float(row.perigee_km), apogee_km=float(row.apogee_km),
            inclination_deg=float(row.inclination_deg), period_min=float(row.period_min),
            latest_epoch=epoch, updated_at=now,
        ))
        elsets.append(dict(
            norad_id=int(row.norad_id), epoch=epoch, snapshot_id=snapshot.id, name=row.name,
            intl_designator=row.intl_designator, mean_motion=row.mean_motion,
            eccentricity=row.eccentricity, inclination_deg=row.inclination_deg,
            raan_deg=row.raan_deg, arg_perigee_deg=row.arg_perigee_deg,
            mean_anomaly_deg=row.mean_anomaly_deg, bstar=row.bstar,
            mean_motion_dot=row.mean_motion_dot, mean_motion_ddot=row.mean_motion_ddot,
            element_set_no=int(row.element_set_no), rev_at_epoch=int(row.rev_at_epoch),
        ))

    # Objects: replace current metadata wholesale (cheap, and avoids per-dialect upserts).
    session.query(SpaceObject).delete()
    session.bulk_insert_mappings(SpaceObject, objects)
    snapshot.n_new_element_sets = _upsert_ignore(session, ElementSet.__table__, elsets)
    session.commit()
    log.info("Snapshot %d: %d objects, %d new element sets", snapshot.id, len(f),
             snapshot.n_new_element_sets)
    return snapshot.id


def load_catalog_from_db(session: Session) -> Catalog | None:
    """Rebuild the current catalog from stored element sets, without touching the network."""
    rows = session.execute(
        select(SpaceObject, ElementSet)
        .join(ElementSet, (ElementSet.norad_id == SpaceObject.norad_id)
              & (ElementSet.epoch == SpaceObject.latest_epoch))
    ).all()
    if not rows:
        return None
    records, satcat = [], []
    for obj, es in rows:
        records.append({
            "OBJECT_NAME": es.name, "OBJECT_ID": es.intl_designator or "",
            "EPOCH": es.epoch.replace(tzinfo=None).isoformat(timespec="microseconds"),
            "MEAN_MOTION": es.mean_motion, "ECCENTRICITY": es.eccentricity,
            "INCLINATION": es.inclination_deg, "RA_OF_ASC_NODE": es.raan_deg,
            "ARG_OF_PERICENTER": es.arg_perigee_deg, "MEAN_ANOMALY": es.mean_anomaly_deg,
            "EPHEMERIS_TYPE": 0, "CLASSIFICATION_TYPE": "U", "NORAD_CAT_ID": es.norad_id,
            "ELEMENT_SET_NO": es.element_set_no, "REV_AT_EPOCH": es.rev_at_epoch,
            "BSTAR": es.bstar, "MEAN_MOTION_DOT": es.mean_motion_dot,
            "MEAN_MOTION_DDOT": es.mean_motion_ddot,
        })
        satcat.append({"NORAD_CAT_ID": obj.norad_id, "OBJECT_TYPE": obj.object_type,
                       "OWNER": obj.owner, "RCS": obj.rcs_m2, "LAUNCH_DATE": None})
    return build_catalog(records, pd.DataFrame(satcat))


# ---------------------------------------------------------------------------------------
# Screening runs
# ---------------------------------------------------------------------------------------

def create_run(session: Session, cfg: ScreeningConfig, window_start: datetime | None = None) -> int:
    run = ScreeningRun(
        window_start=window_start or utcnow().replace(microsecond=0),
        horizon_hours=cfg.horizon_hours, step_s=cfg.step_s, threshold_km=cfg.threshold_km,
    )
    session.add(run)
    session.commit()
    return run.id


def _match_events(session: Session, run_id: int, rows: list[dict]) -> None:
    """Attach each assessment to an existing event (same pair, TCA within tolerance) or a new one."""
    if not rows:
        return
    tcas = [r["tca"] for r in rows]
    tol = timedelta(seconds=EVENT_MATCH_TOLERANCE_S)
    existing = session.scalars(
        select(ConjunctionEvent).where(ConjunctionEvent.tca.between(min(tcas) - tol, max(tcas) + tol))
    ).all()
    by_pair: dict[tuple[int, int], list[ConjunctionEvent]] = {}
    for ev in existing:
        by_pair.setdefault((ev.primary_norad, ev.secondary_norad), []).append(ev)

    for row in rows:
        pair = (row["primary_norad"], row["secondary_norad"])
        match = None
        for ev in by_pair.get(pair, []):
            if abs((ev.tca - row["tca"]).total_seconds()) <= EVENT_MATCH_TOLERANCE_S and ev.last_run_id != run_id:
                match = ev
                break
        if match is None:
            match = ConjunctionEvent(
                primary_norad=pair[0], secondary_norad=pair[1], tca=row["tca"],
                first_run_id=run_id, last_run_id=run_id, n_assessments=1,
                latest_pc=row["pc"], peak_pc=row["pc"], latest_miss_km=row["miss_km"],
            )
            session.add(match)
            by_pair.setdefault(pair, []).append(match)
        else:
            match.tca = row["tca"]
            match.last_run_id = run_id
            match.n_assessments += 1
            match.latest_pc = row["pc"]
            match.peak_pc = max(match.peak_pc, row["pc"])
            match.latest_miss_km = row["miss_km"]
        session.flush()
        row["event_id"] = match.id


def execute_run(run_id: int, factory: sessionmaker[Session], settings: Settings,
                catalog: Catalog | None = None, snapshot_id: int | None = None) -> None:
    """Run a queued screening job end to end. Errors are recorded on the run, not raised."""
    with factory() as session:
        run = session.get(ScreeningRun, run_id)
        run.status = "running"
        session.commit()
        cfg = ScreeningConfig(horizon_hours=run.horizon_hours, step_s=run.step_s,
                              threshold_km=run.threshold_km)
        window_start = run.window_start

    try:
        t0 = time.perf_counter()
        if catalog is None:
            with factory() as session:
                catalog, snapshot_id = ingest_catalog(session, settings)

        last = [0.0]

        def progress(p: float) -> None:
            if p - last[0] >= 0.05:
                last[0] = p
                with factory() as s:
                    s.get(ScreeningRun, run_id).progress = round(p, 3)
                    s.commit()

        result = screen(catalog, window_start, cfg, progress=progress)
        cov_model = load_covariance_model(settings.models_dir)
        assessed = assess_encounters(catalog, result.encounters, cov_model)

        keep = [a for a in assessed
                if a.pc >= PERSIST_MIN_PC or a.miss_km <= PERSIST_MAX_MISS_KM]
        rows = []
        for a in keep:
            d = a.as_dict()
            d["tca"] = d["tca"].to_pydatetime()
            d["time_to_tca_days"] = (d["tca"] - window_start).total_seconds() / 86400.0
            rows.append(d)

        tiers = pd.Series([a.risk_tier for a in assessed]).value_counts().to_dict() if assessed else {}
        stats = asdict(result.stats)
        stats["tiers"] = {k: int(v) for k, v in tiers.items()}
        stats["max_pc"] = float(max((a.pc for a in assessed), default=0.0))
        stats["timings_s"]["total"] = time.perf_counter() - t0

        with factory() as session:
            _match_events(session, run_id, rows)
            session.bulk_insert_mappings(Conjunction, [{**r, "run_id": run_id} for r in rows])
            run = session.get(ScreeningRun, run_id)
            run.status = "succeeded"
            run.progress = 1.0
            run.finished_at = utcnow()
            run.snapshot_id = snapshot_id
            run.n_objects = len(catalog)
            run.n_encounters = len(assessed)
            run.n_persisted = len(rows)
            run.covariance_source = cov_model.source
            run.stats = _jsonable(stats)
            session.commit()
        log.info("Run %d finished: %d encounters, %d persisted", run_id, len(assessed), len(rows))
    except Exception as exc:  # noqa: BLE001 - recorded on the run for the API to report
        log.exception("Run %d failed", run_id)
        with factory() as session:
            run = session.get(ScreeningRun, run_id)
            run.status = "failed"
            run.finished_at = utcnow()
            run.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"
            session.commit()


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def latest_successful_run(session: Session) -> ScreeningRun | None:
    return session.scalars(
        select(ScreeningRun).where(ScreeningRun.status == "succeeded")
        .order_by(ScreeningRun.id.desc()).limit(1)
    ).first()


def prune(session: Session, keep_runs: int = 14) -> int:
    """Delete assessments from all but the newest ``keep_runs`` runs (events are kept)."""
    ids = session.scalars(select(ScreeningRun.id).order_by(ScreeningRun.id.desc())).all()
    old = ids[keep_runs:]
    if not old:
        return 0
    n = session.query(Conjunction).filter(Conjunction.run_id.in_(old)).delete(synchronize_session=False)
    session.commit()
    return n
