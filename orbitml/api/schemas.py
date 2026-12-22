"""Request and response models for the HTTP API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RunCreate(BaseModel):
    horizon_hours: float = Field(24.0, gt=0, le=72)
    step_s: float = Field(60.0, ge=10, le=120)
    threshold_km: float = Field(5.0, gt=0, le=20)


class RunOut(ORM):
    id: int
    created_at: datetime
    finished_at: datetime | None
    status: str
    progress: float
    window_start: datetime
    horizon_hours: float
    step_s: float
    threshold_km: float
    n_objects: int | None
    n_encounters: int | None
    n_persisted: int | None
    covariance_source: str | None
    stats: dict | None
    error: str | None


class ObjectOut(ORM):
    norad_id: int
    name: str
    intl_designator: str | None
    object_type: str
    owner: str | None
    rcs_m2: float | None
    hbr_m: float
    regime: str
    perigee_km: float
    apogee_km: float
    inclination_deg: float
    period_min: float
    latest_epoch: datetime


class StatsOut(BaseModel):
    objects: int
    objects_by_type: dict[str, int]
    objects_by_regime: dict[str, int]
    catalog_fetched_at: datetime | None
    latest_run: RunOut | None


class ConjunctionOut(ORM):
    id: int
    run_id: int
    event_id: int
    primary_norad: int
    secondary_norad: int
    primary_name: str
    secondary_name: str
    primary_type: str
    secondary_type: str
    tca: datetime
    time_to_tca_days: float
    miss_km: float
    rel_speed_kms: float
    miss_r_km: float
    miss_t_km: float
    miss_n_km: float
    approach_angle_deg: float
    primary_age_days: float
    secondary_age_days: float
    hbr_m: float
    pc: float
    pc_max: float
    mahalanobis: float
    dilution: bool
    sigma_major_km: float
    sigma_minor_km: float
    ellipse_angle_rad: float
    risk_tier: str
    primary_state: list[float]  # TEME position (km) and velocity (km/s) at TCA


class ConjunctionList(BaseModel):
    run_id: int
    total: int
    items: list[ConjunctionOut]


class Forecast(BaseModel):
    predicted_final_log10_pc: float
    latest_log10_pc: float
    high_risk_probability: float | None = None
    model: str
    caveat: str


class ConjunctionDetail(ConjunctionOut):
    secondary_state: list[float]
    event_n_assessments: int
    history: list[ConjunctionOut]
    primary: ObjectOut | None
    secondary: ObjectOut | None
    trajectories: dict | None
    forecast: Forecast | None


class TrackOut(BaseModel):
    norad_id: int
    start: datetime
    offsets_s: list[float]
    teme_km: list[list[float]]
    geodetic: list[list[float]]  # lat deg, lon deg, alt km


class PositionsOut(BaseModel):
    time: datetime
    norad_ids: list[int]
    type_codes: list[int]  # 0 payload, 1 rocket body, 2 debris, 3 unknown
    xyz_km: list[float]    # flattened [x0, y0, z0, x1, ...]


class CdmIn(BaseModel):
    """One conjunction data message, using the portable feature subset (see orbitml.ml.features)."""

    time_to_tca: float = Field(..., description="days until TCA when this CDM was issued")
    risk: float = Field(..., description="log10 of the collision probability")
    miss_distance: float = Field(..., description="metres")
    relative_speed: float = Field(..., description="m/s")
    relative_position_r: float = 0.0
    relative_position_t: float = 0.0
    relative_position_n: float = 0.0


class ForecastRequest(BaseModel):
    cdms: list[CdmIn] = Field(..., min_length=1, max_length=50)


class ForecastResponse(Forecast):
    pass


# ----------------------------------------------------------------------------- analyses

class AnalysisOut(ORM):
    id: int
    kind: str
    title: str
    created_at: datetime
    finished_at: datetime | None
    status: str
    progress: float
    run_id: int | None
    params: dict
    summary: dict | None
    error: str | None


class AnalysisDetail(AnalysisOut):
    result: dict | None


class ShellIn(BaseModel):
    n_sats: int = Field(20_000, ge=10, le=60_000)
    altitude_km: float = Field(550.0, ge=250, le=2000)
    inclination_deg: float = Field(53.0, ge=0, le=180)
    planes: int | None = Field(None, ge=1, le=2000, description="default sqrt(N / 2)")
    phasing: int = Field(1, ge=0, le=1000)
    altitude_spread_km: float = Field(0.0, ge=0, le=200)
    hbr_m: float = Field(5.0, gt=0, le=50)
    name: str = Field("shell", max_length=24, pattern=r"^[A-Za-z0-9_-]+$")


class ConstellationCreate(BaseModel):
    shells: list[ShellIn] = Field(..., min_length=1, max_length=4)
    horizon_hours: float = Field(24.0, gt=0, le=48)


class SweepCreate(BaseModel):
    n_values: list[int] = Field([1250, 2500, 5000, 10000, 20000], min_length=2, max_length=8)
    altitude_km: float = Field(550.0, ge=250, le=2000)
    inclination_deg: float = Field(53.0, ge=0, le=180)
    horizon_hours: float = Field(12.0, gt=0, le=24)


class BreakupCreate(BaseModel):
    conjunction_id: int | None = None
    norad_a: int | None = None
    norad_b: int | None = None
    when: datetime | None = None
    mass_a_kg: float | None = Field(None, gt=0, le=500_000)
    mass_b_kg: float | None = Field(None, gt=0, le=500_000)
    lc_min_m: float = Field(0.10, ge=0.05, le=1.0)
    horizon_hours: float = Field(24.0, gt=0, le=48)


class ManeuverCreate(BaseModel):
    conjunction_id: int
    target_pc: float = Field(1e-6, ge=1e-9, le=1e-3)
    max_lead_hours: float = Field(48.0, gt=0, le=72)
    satellite_mass_kg: float = Field(500.0, gt=0, le=500_000)
    isp_s: float = Field(1500.0, ge=50, le=10_000)
