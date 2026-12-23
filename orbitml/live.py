"""Element sets for the browser's live 3-D view.

The browser propagates every object itself with satellite.js, a port of the same SGP4
(WGS-72, improved mode) the backend uses, so the server only has to send mean elements.
They are exported from the backend's own ``Satrec`` objects, not from the raw OMM text, so
catalogued objects, breakup fragments and hypothetical constellation shells all travel in
the browser exactly as they did in the analyses.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import numpy as np
from sgp4.api import Satrec

from orbitml.analysis.breakup import BreakupSpec, fragment_cloud
from orbitml.analysis.constellation import ShellSpec, walker_shell
from orbitml.catalog.catalog import Catalog
from orbitml.synthetic import SYNTHETIC_NORAD_BASE

UNIX_EPOCH_JD = 2440587.5
REV_DAY_PER_RAD_MIN = 1440.0 / (2.0 * math.pi)
TYPE_CODES = {"PAY": 0, "R/B": 1, "DEB": 2, "UNK": 3}


def omm_elements(satrecs: Sequence[Satrec]) -> dict[str, list]:
    """OMM mean elements (CCSDS units) of SGP4 models, column by column."""
    jd = np.array([s.jdsatepoch for s in satrecs]) + np.array([s.jdsatepochF for s in satrecs])
    micros = np.round((jd - UNIX_EPOCH_JD) * 86400e6).astype("int64")
    epochs = np.datetime_as_string(micros.astype("datetime64[us]"), unit="us")

    def col(attr: str, scale: float = 1.0, digits: int = 8) -> list[float]:
        return np.round(np.array([getattr(s, attr) for s in satrecs]) * scale, digits).tolist()

    deg = 180.0 / math.pi
    return {
        "EPOCH": epochs.tolist(),
        "MEAN_MOTION": col("no_kozai", REV_DAY_PER_RAD_MIN, 10),
        "ECCENTRICITY": col("ecco", digits=9),
        "INCLINATION": col("inclo", deg),
        "RA_OF_ASC_NODE": col("nodeo", deg),
        "ARG_OF_PERICENTER": col("argpo", deg),
        "MEAN_ANOMALY": col("mo", deg),
        "BSTAR": col("bstar", digits=10),
    }


def catalog_payload(catalog: Catalog) -> dict:
    f = catalog.frame
    return {
        "count": len(catalog),
        "norad_id": f["norad_id"].astype(int).tolist(),
        "name": f["name"].astype(str).tolist(),
        "intl_designator": f["intl_designator"].astype(str).tolist(),
        "type_code": f["object_type"].map(TYPE_CODES).fillna(3).astype(int).tolist(),
        "elements": omm_elements(catalog.satrecs),
    }


def _when(value: str | datetime) -> datetime:
    t = datetime.fromisoformat(value) if isinstance(value, str) else value
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def breakup_payload(catalog: Catalog, result: dict) -> dict:
    """Rebuild a stored breakup analysis's fragment cloud (same seed, so the same fragments)."""
    spec_d = dict(result["spec"])
    spec_d["when"] = _when(spec_d["when"])
    spec = BreakupSpec(**spec_d)
    cloud = fragment_cloud(catalog, spec)
    r0 = cloud.states[0][0]
    return {
        "when": spec.when.isoformat(),
        "collision_teme_km": [round(float(x), 3) for x in r0],
        "impact_speed_kms": cloud.impact_speed_kms,
        "parents": [
            {"norad_id": int(catalog.frame.at[i, "norad_id"]),
             "name": str(catalog.frame.at[i, "name"]), "object_type": cloud.types[n]}
            for n, i in enumerate(cloud.parent_index)],
        "count": len(cloud.objects),
        "lc_m": np.round(cloud.kept_lc, 4).tolist(),
        "elements": omm_elements([o.satrec for o in cloud.objects]),
    }


def shell_payload(result: dict) -> dict:
    """Rebuild a stored constellation scenario's Walker shells at their screening epoch."""
    start = _when(result["window_start"])
    objects = []
    shells = []
    for s in result["shells"]:
        spec = ShellSpec(**{k: v for k, v in s.items() if k in ShellSpec.__dataclass_fields__})
        built = walker_shell(spec, start, SYNTHETIC_NORAD_BASE + len(objects))
        shells.append({"name": spec.name, "n_sats": len(built), "altitude_km": spec.altitude_km,
                       "inclination_deg": spec.inclination_deg, "planes": spec.planes})
        objects += built
    return {
        "epoch": start.isoformat(),
        "shells": shells,
        "count": len(objects),
        "elements": omm_elements([o.satrec for o in objects]),
    }


class PayloadCache:
    """Small keyed cache of encoded payloads, which are pure functions of their key
    (catalog snapshot, analysis id)."""

    def __init__(self, size: int = 8) -> None:
        self._lock = threading.Lock()
        self._items: dict[tuple, bytes] = {}
        self._size = size

    def get(self, key: tuple, build: Callable[[], dict]) -> bytes:
        with self._lock:
            if key in self._items:
                return self._items[key]
        value = json.dumps(build(), separators=(",", ":"), allow_nan=False).encode()
        with self._lock:
            if len(self._items) >= self._size:
                self._items.pop(next(iter(self._items)))
            self._items[key] = value
        return value
