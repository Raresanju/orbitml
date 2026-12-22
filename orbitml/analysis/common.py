"""Shared summaries so that every analysis reports risk in the same units.

The headline unit is the **expected number of collisions**, the sum of Pc over encounters.
Unlike counts above a threshold it does not depend on an arbitrary cut, it adds up across
events, and it is directly comparable between today's catalog and a what-if scenario.
Manoeuvre load is reported at the two thresholds operators actually use: 1e-4 (common
industry practice) and 1e-5 (SpaceX's published Starlink threshold).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from orbitml.assessment import AssessedConjunction
from orbitml.db import Conjunction, ScreeningRun

PC_LEVELS = (1e-6, 1e-5, 1e-4)


def summarise(items: Iterable[AssessedConjunction], days: float) -> dict:
    items = list(items)
    pc = np.array([a.pc for a in items], dtype=float)
    miss = np.array([a.miss_km for a in items], dtype=float)
    out = {
        "encounters_5km": len(items),
        "encounters_1km": int((miss <= 1.0).sum()),
        "expected_collisions": float(pc.sum()),
        "max_pc": float(pc.max()) if len(pc) else 0.0,
        "days": days,
    }
    for level in PC_LEVELS:
        out[f"pc_ge_{level:.0e}"] = int((pc >= level).sum())
    return with_rates(out)


RATE_KEYS = ("encounters_5km", "encounters_1km", "expected_collisions",
             *(f"pc_ge_{level:.0e}" for level in PC_LEVELS))


def with_rates(summary: dict) -> dict:
    days = summary["days"] or 1.0
    summary["per_day"] = {k: summary[k] / days for k in RATE_KEYS if k in summary}
    return summary


def _family(name: str) -> str:
    """Constellation family from an object name: STARLINK-1234 -> STARLINK."""
    return name.replace(" ", "-").split("-")[0].upper()


def baseline_from_run(session: Session, run: ScreeningRun) -> dict:
    """Today's catalog-vs-catalog risk from a stored run, in the same shape as ``summarise``.

    Runs persist every assessment with Pc >= 1e-10 or miss <= 1 km, so all counts here are
    complete and the expected-collision sum misses only negligible Pc < 1e-10 terms.
    """
    base = select(Conjunction).where(Conjunction.run_id == run.id).subquery()

    def count(*conds) -> int:
        return int(session.scalar(select(func.count()).select_from(base).where(*conds)) or 0)

    out = {
        "encounters_5km": int(run.n_encounters or 0),
        "encounters_1km": count(base.c.miss_km <= 1.0),
        "expected_collisions": float(session.scalar(select(func.sum(base.c.pc))) or 0.0),
        "max_pc": float(session.scalar(select(func.max(base.c.pc))) or 0.0),
        "days": run.horizon_hours / 24.0,
        "run_id": run.id,
        "n_objects": run.n_objects,
    }
    for level in PC_LEVELS:
        out[f"pc_ge_{level:.0e}"] = count(base.c.pc >= level)

    # Who carries the risk: object-type pairs, and pairs inside one operator's constellation
    # (coordinated with precise ephemerides, so the public-data Pc overstates them most).
    days = out["days"] or 1.0
    by_pair: dict[str, dict] = {}
    same_family = {"encounters": 0, "expected_collisions": 0.0}
    rows = session.execute(select(base.c.primary_type, base.c.secondary_type, base.c.primary_name,
                                  base.c.secondary_name, base.c.pc)).all()
    for p_type, s_type, p_name, s_name, pc in rows:
        key = "-".join(sorted((p_type, s_type)))
        e = by_pair.setdefault(key, {"encounters": 0, "expected_collisions_per_day": 0.0})
        e["encounters"] += 1
        e["expected_collisions_per_day"] += pc / days
        if p_type == s_type == "PAY" and _family(p_name) == _family(s_name):
            same_family["encounters"] += 1
            same_family["expected_collisions"] += pc
    out["by_pair_type"] = by_pair
    out["same_constellation_per_day"] = same_family["expected_collisions"] / days
    return with_rates(out)


def histogram(values: Iterable[float], edges: np.ndarray) -> dict:
    counts, _ = np.histogram(np.asarray(list(values), dtype=float), bins=edges)
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def altitude_km(state: list[float]) -> float:
    return float(np.linalg.norm(state[:3]) - 6378.137)
