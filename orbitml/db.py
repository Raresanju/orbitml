"""Persistence: SQLite by default, any SQLAlchemy URL (e.g. PostgreSQL) via ORBITML_DATABASE_URL.

Tables
------
catalog_snapshots   one row per catalog download
space_objects       current metadata per object (name, type, size, orbit shape)
element_sets        every distinct element set ever seen, keyed by (norad_id, epoch). This
                    history is what the covariance calibration learns from.
screening_runs      one row per screening job, with its configuration and statistics
conjunction_events  a physical close approach, tracked across runs (same pair, TCA within
                    a tolerance) so its risk can be followed as new data arrives
conjunctions        one assessment of an event by one run, the equivalent of a conjunction
                    data message (CDM)
analyses            what-if studies (constellation scenarios, size sweeps, breakups,
                    avoidance manoeuvres, density): parameters in, JSON result out
"""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator):
    """Store naive UTC, always hand back timezone-aware UTC (SQLite drops tzinfo)."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is not None:
            value = value.astimezone(UTC).replace(tzinfo=None)
        return value

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=UTC) if value is not None else None


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class CatalogSnapshot(Base):
    __tablename__ = "catalog_snapshots"
    id: Mapped[int] = mapped_column(primary_key=True)
    fetched_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    groups: Mapped[str] = mapped_column(String(500))
    n_objects: Mapped[int] = mapped_column(Integer)
    n_new_element_sets: Mapped[int] = mapped_column(Integer, default=0)


class SpaceObject(Base):
    __tablename__ = "space_objects"
    norad_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String(100), index=True)
    intl_designator: Mapped[str | None] = mapped_column(String(20))
    object_type: Mapped[str] = mapped_column(String(8))
    owner: Mapped[str | None] = mapped_column(String(16))
    rcs_m2: Mapped[float | None] = mapped_column(Float)
    hbr_m: Mapped[float] = mapped_column(Float)
    regime: Mapped[str] = mapped_column(String(4))
    perigee_km: Mapped[float] = mapped_column(Float)
    apogee_km: Mapped[float] = mapped_column(Float)
    inclination_deg: Mapped[float] = mapped_column(Float)
    period_min: Mapped[float] = mapped_column(Float)
    latest_epoch: Mapped[datetime] = mapped_column(UTCDateTime)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class ElementSet(Base):
    __tablename__ = "element_sets"
    __table_args__ = (UniqueConstraint("norad_id", "epoch", name="uq_elset_norad_epoch"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    norad_id: Mapped[int] = mapped_column(Integer, index=True)
    epoch: Mapped[datetime] = mapped_column(UTCDateTime)
    snapshot_id: Mapped[int] = mapped_column(ForeignKey("catalog_snapshots.id"))
    name: Mapped[str] = mapped_column(String(100))
    intl_designator: Mapped[str | None] = mapped_column(String(20))
    mean_motion: Mapped[float] = mapped_column(Float)
    eccentricity: Mapped[float] = mapped_column(Float)
    inclination_deg: Mapped[float] = mapped_column(Float)
    raan_deg: Mapped[float] = mapped_column(Float)
    arg_perigee_deg: Mapped[float] = mapped_column(Float)
    mean_anomaly_deg: Mapped[float] = mapped_column(Float)
    bstar: Mapped[float] = mapped_column(Float)
    mean_motion_dot: Mapped[float] = mapped_column(Float)
    mean_motion_ddot: Mapped[float] = mapped_column(Float)
    element_set_no: Mapped[int] = mapped_column(Integer)
    rev_at_epoch: Mapped[int] = mapped_column(Integer)


class ScreeningRun(Base):
    __tablename__ = "screening_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    snapshot_id: Mapped[int | None] = mapped_column(ForeignKey("catalog_snapshots.id"))
    window_start: Mapped[datetime] = mapped_column(UTCDateTime)
    horizon_hours: Mapped[float] = mapped_column(Float)
    step_s: Mapped[float] = mapped_column(Float)
    threshold_km: Mapped[float] = mapped_column(Float)
    n_objects: Mapped[int | None] = mapped_column(Integer)
    n_encounters: Mapped[int | None] = mapped_column(Integer)
    n_persisted: Mapped[int | None] = mapped_column(Integer)
    covariance_source: Mapped[str | None] = mapped_column(String(200))
    stats: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)


class ConjunctionEvent(Base):
    __tablename__ = "conjunction_events"
    __table_args__ = (Index("ix_event_pair_tca", "primary_norad", "secondary_norad", "tca"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    primary_norad: Mapped[int] = mapped_column(Integer)
    secondary_norad: Mapped[int] = mapped_column(Integer)
    tca: Mapped[datetime] = mapped_column(UTCDateTime, index=True)
    first_run_id: Mapped[int] = mapped_column(ForeignKey("screening_runs.id"))
    last_run_id: Mapped[int] = mapped_column(ForeignKey("screening_runs.id"))
    n_assessments: Mapped[int] = mapped_column(Integer, default=1)
    latest_pc: Mapped[float] = mapped_column(Float)
    peak_pc: Mapped[float] = mapped_column(Float)
    latest_miss_km: Mapped[float] = mapped_column(Float)


class Conjunction(Base):
    __tablename__ = "conjunctions"
    __table_args__ = (Index("ix_conj_run_pc", "run_id", "pc"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("screening_runs.id", ondelete="CASCADE"))
    event_id: Mapped[int] = mapped_column(ForeignKey("conjunction_events.id"), index=True)
    primary_norad: Mapped[int] = mapped_column(Integer, index=True)
    secondary_norad: Mapped[int] = mapped_column(Integer, index=True)
    primary_name: Mapped[str] = mapped_column(String(100))
    secondary_name: Mapped[str] = mapped_column(String(100))
    primary_type: Mapped[str] = mapped_column(String(8))
    secondary_type: Mapped[str] = mapped_column(String(8))
    tca: Mapped[datetime] = mapped_column(UTCDateTime, index=True)
    time_to_tca_days: Mapped[float] = mapped_column(Float)
    miss_km: Mapped[float] = mapped_column(Float)
    rel_speed_kms: Mapped[float] = mapped_column(Float)
    miss_r_km: Mapped[float] = mapped_column(Float)
    miss_t_km: Mapped[float] = mapped_column(Float)
    miss_n_km: Mapped[float] = mapped_column(Float)
    approach_angle_deg: Mapped[float] = mapped_column(Float)
    primary_age_days: Mapped[float] = mapped_column(Float)
    secondary_age_days: Mapped[float] = mapped_column(Float)
    hbr_m: Mapped[float] = mapped_column(Float)
    pc: Mapped[float] = mapped_column(Float)
    pc_max: Mapped[float] = mapped_column(Float)
    mahalanobis: Mapped[float] = mapped_column(Float)
    dilution: Mapped[bool] = mapped_column(Boolean)
    sigma_major_km: Mapped[float] = mapped_column(Float)
    sigma_minor_km: Mapped[float] = mapped_column(Float)
    ellipse_angle_rad: Mapped[float] = mapped_column(Float)
    risk_tier: Mapped[str] = mapped_column(String(8), index=True)
    primary_state: Mapped[list] = mapped_column(JSON)
    secondary_state: Mapped[list] = mapped_column(JSON)


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(24), index=True)
    title: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("screening_runs.id", ondelete="SET NULL"))
    params: Mapped[dict] = mapped_column(JSON)
    summary: Mapped[dict | None] = mapped_column(JSON)   # headline numbers for list views
    result: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)


def _sqlite_pragmas(dbapi_conn, _):
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")      # readers do not block the screening writer
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.close()


def make_engine(url: str) -> Engine:
    connect_args = {"check_same_thread": False, "timeout": 30} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args)
    if url.startswith("sqlite"):
        event.listen(engine, "connect", _sqlite_pragmas)
    Base.metadata.create_all(engine)
    return engine


@lru_cache(maxsize=4)
def _cached_engine(url: str) -> Engine:
    return make_engine(url)


def session_factory(url: str) -> sessionmaker[Session]:
    return sessionmaker(bind=_cached_engine(url), expire_on_commit=False)
