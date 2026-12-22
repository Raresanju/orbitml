"""HTTP API (FastAPI). Run with ``orbitml serve``; interactive docs at /docs."""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from orbitml.api.schemas import (
    ConjunctionDetail,
    ConjunctionList,
    ConjunctionOut,
    ForecastRequest,
    ForecastResponse,
    ObjectOut,
    PositionsOut,
    RunCreate,
    RunOut,
    StatsOut,
    TrackOut,
)
from orbitml.catalog.catalog import Catalog
from orbitml.config import Settings, get_settings
from orbitml.db import (
    CatalogSnapshot,
    Conjunction,
    ConjunctionEvent,
    ScreeningRun,
    SpaceObject,
    session_factory,
)
from orbitml.pipeline import create_run, execute_run, latest_successful_run, load_catalog_from_db
from orbitml.propagation import jd_from_offsets, propagate, teme_to_geodetic
from orbitml.screening import ScreeningConfig

log = logging.getLogger(__name__)

TYPE_CODES = {"PAY": 0, "R/B": 1, "DEB": 2, "UNK": 3}


class CatalogCache:
    """The in-memory SGP4 catalog, rebuilt from the database when a new snapshot lands."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot_id: int | None = None
        self._catalog: Catalog | None = None

    def get(self, session: Session) -> Catalog:
        latest = session.scalar(select(func.max(CatalogSnapshot.id)))
        if latest is None:
            raise HTTPException(503, "No catalog yet: run `orbitml ingest` or POST /api/runs")
        with self._lock:
            if latest != self._snapshot_id or self._catalog is None:
                self._catalog = load_catalog_from_db(session)
                self._snapshot_id = latest
            return self._catalog


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = get_settings()
    app.state.settings = settings
    app.state.sessions = session_factory(settings.resolved_database_url)
    app.state.catalog = CatalogCache()
    app.state.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="screening")
    from orbitml.ml.service import ForecastService

    app.state.forecaster = ForecastService.load(settings.models_dir)
    yield
    app.state.executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="orbitml",
    version="0.2.0",
    description="Satellite conjunction screening, collision probability and ML risk forecasting.",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=2048)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def db(request: Request):
    with request.app.state.sessions() as session:
        yield session


DB = Annotated[Session, Depends(db)]


def _run_or_latest(session: Session, run_id: int | None) -> ScreeningRun:
    run = session.get(ScreeningRun, run_id) if run_id else latest_successful_run(session)
    if run is None:
        raise HTTPException(404, "No completed screening run")
    return run


# ----------------------------------------------------------------------------- status

@app.get("/api/health")
def health(session: DB):
    run = latest_successful_run(session)
    return {
        "status": "ok",
        "time": datetime.now(UTC).isoformat(),
        "latest_run_id": run.id if run else None,
        "objects": session.scalar(select(func.count()).select_from(SpaceObject)),
    }


@app.get("/api/stats", response_model=StatsOut)
def stats(session: DB):
    run = latest_successful_run(session)
    by_type = dict(session.execute(
        select(SpaceObject.object_type, func.count()).group_by(SpaceObject.object_type)).all())
    by_regime = dict(session.execute(
        select(SpaceObject.regime, func.count()).group_by(SpaceObject.regime)).all())
    snapshot = session.scalars(select(CatalogSnapshot).order_by(CatalogSnapshot.id.desc())).first()
    return StatsOut(
        objects=sum(by_type.values()),
        objects_by_type=by_type,
        objects_by_regime=by_regime,
        catalog_fetched_at=snapshot.fetched_at if snapshot else None,
        latest_run=RunOut.model_validate(run) if run else None,
    )


# ----------------------------------------------------------------------------- runs

@app.get("/api/runs", response_model=list[RunOut])
def list_runs(session: DB, limit: int = Query(20, le=100)):
    return session.scalars(select(ScreeningRun).order_by(ScreeningRun.id.desc()).limit(limit)).all()


@app.get("/api/runs/{run_id}", response_model=RunOut)
def get_run(run_id: int, session: DB):
    run = session.get(ScreeningRun, run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return run


@app.post("/api/runs", response_model=RunOut, status_code=202)
def start_run(body: RunCreate, request: Request, session: DB):
    busy = session.scalar(select(func.count()).select_from(ScreeningRun)
                          .where(ScreeningRun.status.in_(["queued", "running"])))
    if busy:
        raise HTTPException(409, "A screening run is already in progress")
    cfg = ScreeningConfig(horizon_hours=body.horizon_hours, step_s=body.step_s,
                          threshold_km=body.threshold_km)
    run_id = create_run(session, cfg)
    state = request.app.state
    state.executor.submit(execute_run, run_id, state.sessions, state.settings)
    return session.get(ScreeningRun, run_id)


# ----------------------------------------------------------------------------- conjunctions

SortKey = Literal["pc", "-pc", "tca", "miss_km", "rel_speed_kms"]


@app.get("/api/conjunctions", response_model=ConjunctionList)
def list_conjunctions(
    session: DB,
    run_id: int | None = None,
    tier: Literal["red", "amber", "green"] | None = None,
    min_pc: float = Query(0.0, ge=0.0),
    norad_id: int | None = None,
    q: str | None = Query(None, max_length=60),
    upcoming_only: bool = False,
    sort: SortKey = "-pc",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    run = _run_or_latest(session, run_id)
    stmt = select(Conjunction).where(Conjunction.run_id == run.id, Conjunction.pc >= min_pc)
    if tier:
        stmt = stmt.where(Conjunction.risk_tier == tier)
    if norad_id is not None:
        stmt = stmt.where(or_(Conjunction.primary_norad == norad_id,
                              Conjunction.secondary_norad == norad_id))
    if q:
        like = f"%{q.upper()}%"
        stmt = stmt.where(or_(func.upper(Conjunction.primary_name).like(like),
                              func.upper(Conjunction.secondary_name).like(like)))
    if upcoming_only:
        stmt = stmt.where(Conjunction.tca >= datetime.now(UTC))
    total = session.scalar(select(func.count()).select_from(stmt.subquery()))
    column = getattr(Conjunction, sort.lstrip("-"))
    order = column.desc() if sort.startswith("-") else column.asc()
    items = session.scalars(stmt.order_by(order).limit(limit).offset(offset)).all()
    return ConjunctionList(run_id=run.id, total=total or 0,
                           items=[ConjunctionOut.model_validate(c) for c in items])


@app.get("/api/conjunctions/{conj_id}", response_model=ConjunctionDetail)
def get_conjunction(conj_id: int, request: Request, session: DB,
                    window_s: float = Query(600.0, ge=10.0, le=3600.0)):
    conj = session.get(Conjunction, conj_id)
    if conj is None:
        raise HTTPException(404, "Conjunction not found")
    history = session.scalars(
        select(Conjunction).where(Conjunction.event_id == conj.event_id).order_by(Conjunction.run_id)
    ).all()
    event = session.get(ConjunctionEvent, conj.event_id)
    objects = {o.norad_id: o for o in session.scalars(select(SpaceObject).where(
        SpaceObject.norad_id.in_([conj.primary_norad, conj.secondary_norad])))}

    trajectories = None
    catalog: Catalog = request.app.state.catalog.get(session)
    try:
        idx = [catalog.index_of(conj.primary_norad), catalog.index_of(conj.secondary_norad)]
        offsets = np.linspace(-window_s, window_s, 121)
        r, _, ok = propagate([catalog.satrecs[i] for i in idx], conj.tca, offsets)
        if ok.all():
            trajectories = {"offsets_s": offsets.round(2).tolist(),
                            "primary": r[0].round(4).tolist(), "secondary": r[1].round(4).tolist()}
    except KeyError:
        pass  # object no longer in the current catalog

    return ConjunctionDetail(
        **ConjunctionOut.model_validate(conj).model_dump(),
        secondary_state=conj.secondary_state,
        event_n_assessments=event.n_assessments if event else 1,
        history=[ConjunctionOut.model_validate(h) for h in history],
        primary=ObjectOut.model_validate(objects[conj.primary_norad]) if conj.primary_norad in objects else None,
        secondary=ObjectOut.model_validate(objects[conj.secondary_norad]) if conj.secondary_norad in objects else None,
        trajectories=trajectories,
        forecast=request.app.state.forecaster.forecast_history(history),
    )


# ----------------------------------------------------------------------------- objects

@app.get("/api/objects", response_model=list[ObjectOut])
def search_objects(session: DB, q: str = Query("", max_length=60), limit: int = Query(20, le=100)):
    stmt = select(SpaceObject)
    if q.strip().isdigit():
        stmt = stmt.where(SpaceObject.norad_id == int(q))
    elif q:
        stmt = stmt.where(func.upper(SpaceObject.name).like(f"%{q.upper()}%"))
    return session.scalars(stmt.order_by(SpaceObject.norad_id).limit(limit)).all()


@app.get("/api/objects/{norad_id}", response_model=ObjectOut)
def get_object(norad_id: int, session: DB):
    obj = session.get(SpaceObject, norad_id)
    if obj is None:
        raise HTTPException(404, "Object not found")
    return obj


@app.get("/api/objects/{norad_id}/track", response_model=TrackOut)
def object_track(norad_id: int, request: Request, session: DB,
                 minutes: float = Query(100.0, gt=0, le=1440), points: int = Query(180, ge=2, le=2000),
                 start: datetime | None = None):
    catalog: Catalog = request.app.state.catalog.get(session)
    try:
        i = catalog.index_of(norad_id)
    except KeyError as exc:
        raise HTTPException(404, "Object not in current catalog") from exc
    t0 = (start or datetime.now(UTC)).astimezone(UTC)
    offsets = np.linspace(0, minutes * 60.0, points)
    r, _, ok = propagate([catalog.satrecs[i]], t0, offsets)
    jd, fr = jd_from_offsets(t0, offsets)
    geo = teme_to_geodetic(r[0], jd, fr)
    keep = ok[0]
    return TrackOut(norad_id=norad_id, start=t0, offsets_s=offsets[keep].round(1).tolist(),
                    teme_km=r[0][keep].round(3).tolist(), geodetic=geo[keep].round(4).tolist())


@app.get("/api/positions", response_model=PositionsOut)
def positions(request: Request, session: DB, at: datetime | None = None):
    """Positions of every catalogued object at one instant (TEME, km), for the 3-D view."""
    catalog: Catalog = request.app.state.catalog.get(session)
    t = (at or datetime.now(UTC)).astimezone(UTC)
    if abs(t - datetime.now(UTC)) > timedelta(days=30):
        raise HTTPException(400, "Time must be within 30 days of now")
    r, _, ok = propagate(catalog.satrecs, t, np.array([0.0]))
    sel = ok[:, 0]
    f = catalog.frame[sel]
    return PositionsOut(
        time=t,
        norad_ids=f["norad_id"].astype(int).tolist(),
        type_codes=f["object_type"].map(TYPE_CODES).fillna(3).astype(int).tolist(),
        xyz_km=r[sel, 0].round(1).ravel().tolist(),
    )


# ----------------------------------------------------------------------------- ML

@app.get("/api/ml/model-card")
def model_card(request: Request):
    card = request.app.state.forecaster.card
    if card is None:
        raise HTTPException(404, "No trained model: run `orbitml cac prepare` then `orbitml cac train`")
    return card


@app.post("/api/ml/forecast", response_model=ForecastResponse)
def forecast(body: ForecastRequest, request: Request):
    service = request.app.state.forecaster
    if not service.ready:
        raise HTTPException(503, "No trained model available")
    return service.forecast_cdms([c.model_dump() for c in body.cdms])


# ----------------------------------------------------------------------------- web UI

_STATIC = Path(os.getenv("ORBITML_STATIC_DIR", "")).resolve() if os.getenv("ORBITML_STATIC_DIR") else None

if _STATIC and (_STATIC / "index.html").is_file():

    @app.get("/{path:path}", include_in_schema=False)
    def web_ui(path: str):
        """Serve the built frontend; unknown paths fall back to index.html (client-side routes)."""
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        candidate = (_STATIC / path).resolve()
        if candidate.is_file() and candidate.is_relative_to(_STATIC):
            return FileResponse(candidate)
        return FileResponse(_STATIC / "index.html")
