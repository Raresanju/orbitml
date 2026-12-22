"""Queue, run and store analyses. Same contract as screening runs: errors land on the row."""

from __future__ import annotations

import logging
import math
import traceback
from datetime import UTC, datetime

import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from orbitml.analysis.breakup import BreakupSpec, run_breakup
from orbitml.analysis.common import baseline_from_run
from orbitml.analysis.constellation import ShellSpec, run_scenario, run_sweep
from orbitml.analysis.density import altitude_density
from orbitml.analysis.maneuver import ManeuverRequest, plan
from orbitml.config import Settings
from orbitml.db import Analysis, Conjunction, ScreeningRun, utcnow
from orbitml.pipeline import latest_successful_run, load_catalog_from_db
from orbitml.risk.covariance import load_covariance_model
from orbitml.screening import ScreeningConfig

log = logging.getLogger(__name__)
KINDS = ("constellation", "sweep", "breakup", "maneuver", "density")


def clean(obj):
    """JSON-safe: numpy scalars to Python, non-finite floats to None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def create_analysis(session: Session, kind: str, params: dict, title: str) -> int:
    if kind not in KINDS:
        raise ValueError(f"Unknown analysis kind {kind!r}")
    run = latest_successful_run(session)
    row = Analysis(kind=kind, title=title, params=clean(params), run_id=run.id if run else None)
    session.add(row)
    session.commit()
    return row.id


def _headline(kind: str, result: dict) -> dict:
    if kind == "constellation":
        # Headline is risk against objects the operator does not control; passes between its
        # own satellites are set by the constellation design and coordinated with precise orbits.
        t = result["new_vs_catalog"]["per_day"]
        b = (result.get("baseline") or {}).get("per_day", {})
        w = result["within_constellation"]["per_day"]
        return {"n_new": result["n_new"], "encounters_per_day": t["encounters_5km"],
                "expected_collisions_per_day": t["expected_collisions"],
                "maneuvers_per_day_1e-5": t["pc_ge_1e-05"],
                "internal_passes_5km_per_day": w["encounters_5km"],
                "internal_passes_1km_per_day": w["encounters_1km"],
                "baseline_expected_collisions_per_day": b.get("expected_collisions")}
    if kind == "sweep":
        return {"points": len(result["points"]), "fits": result["fits"]}
    if kind == "breakup":
        return {"fragments": result["fragments_in_orbit"], "catastrophic": result["catastrophic"],
                "payloads_endangered": result["payloads_endangered"],
                "increase": result.get("increase_in_expected_collisions")}
    if kind == "maneuver":
        rec = result.get("recommended") or {}
        return {"dv_mm_s": rec.get("dv_mm_s"), "lead_hours": rec.get("lead_hours"),
                "direction": rec.get("direction"),
                "max_new_pc": (result.get("verification") or {}).get("max_new_pc")}
    if kind == "density":
        return {"peak_band_km": result["peak_band_km"]}
    return {}


def execute_analysis(analysis_id: int, factory: sessionmaker[Session], settings: Settings) -> None:
    with factory() as session:
        row = session.get(Analysis, analysis_id)
        row.status = "running"
        session.commit()
        kind, params = row.kind, dict(row.params)

    last = [0.0]

    def progress(p: float) -> None:
        if p - last[0] >= 0.05 or p >= 1.0:
            last[0] = p
            with factory() as s:
                s.get(Analysis, analysis_id).progress = round(min(p, 1.0), 3)
                s.commit()

    try:
        with factory() as session:
            catalog = load_catalog_from_db(session)
            if catalog is None:
                raise RuntimeError("No catalog: run `orbitml ingest` first")
            run = latest_successful_run(session)
            baseline = baseline_from_run(session, run) if run else None
            start = run.window_start if run else datetime.now(UTC).replace(microsecond=0)
            conj = (session.get(Conjunction, params["conjunction_id"])
                    if params.get("conjunction_id") else None)
            if params.get("conjunction_id") and conj is None:
                raise ValueError("Conjunction not found")
            conj_run_start = None
            if conj is not None:
                conj_run_start = session.get(ScreeningRun, conj.run_id).window_start
        cov = load_covariance_model(settings.models_dir)

        if kind == "constellation":
            cfg = ScreeningConfig(horizon_hours=params.get("horizon_hours", 24.0),
                                  step_s=params.get("step_s", 60.0))
            shells = [ShellSpec(**s) for s in params["shells"]]
            result = run_scenario(catalog, shells, start, cfg, cov, progress)
            result["baseline"] = baseline
        elif kind == "sweep":
            cfg = ScreeningConfig(horizon_hours=params.get("horizon_hours", 12.0))
            result = run_sweep(catalog, params["n_values"], params.get("altitude_km", 550.0),
                               params.get("inclination_deg", 53.0), start, cfg, cov, progress)
            result["baseline"] = baseline
        elif kind == "breakup":
            if conj is not None:
                a, b, when = conj.primary_norad, conj.secondary_norad, conj.tca
            else:
                a, b = params["norad_a"], params["norad_b"]
                when = datetime.fromisoformat(params["when"])
            spec = BreakupSpec(a, b, when, params.get("mass_a_kg"), params.get("mass_b_kg"),
                               params.get("lc_min_m", 0.10), params.get("max_fragments", 5000))
            cfg = ScreeningConfig(horizon_hours=params.get("horizon_hours", 24.0))
            result = run_breakup(catalog, spec, cfg, cov,
                                 baseline["per_day"] if baseline else None, progress)
            result["conjunction_id"] = params.get("conjunction_id")
        elif kind == "maneuver":
            if conj is None:
                raise ValueError("A manoeuvre plan needs conjunction_id")
            req = ManeuverRequest(**{k: v for k, v in params.items()
                                     if k in ManeuverRequest.__dataclass_fields__})
            result = plan(catalog, conj.primary_norad, conj.secondary_norad, conj.tca,
                          conj_run_start, cov, req)
            result["conjunction_id"] = conj.id
        else:  # density
            result = altitude_density(catalog, start)

        result = clean(result)
        with factory() as session:
            row = session.get(Analysis, analysis_id)
            row.result = result
            row.summary = clean(_headline(kind, result))
            row.status = "succeeded"
            row.progress = 1.0
            row.finished_at = utcnow()
            session.commit()
        log.info("Analysis %d (%s) finished", analysis_id, kind)
    except Exception as exc:  # noqa: BLE001 - recorded for the API
        log.exception("Analysis %d failed", analysis_id)
        with factory() as session:
            row = session.get(Analysis, analysis_id)
            row.status = "failed"
            row.finished_at = utcnow()
            row.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
            session.commit()
