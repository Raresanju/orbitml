"""Spatial density of the catalog by altitude: where is low Earth orbit actually crowded?

Each object is sampled at many random times over a day, which approximates the fraction of
its orbit it spends in each altitude band (the time-averaged residence). Dividing by the
volume of each spherical shell gives objects per km^3, the quantity collision-rate models
use (rate ~ density x relative speed x cross-section).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from orbitml.catalog.catalog import Catalog
from orbitml.constants import EARTH_RADIUS_KM
from orbitml.propagation import propagate

EDGES = np.arange(200.0, 2010.0, 10.0)


def altitude_density(catalog: Catalog, start: datetime, samples: int = 48,
                     seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    offsets = np.sort(rng.uniform(0, 86400.0, samples))
    r, _, ok = propagate(catalog.satrecs, start, offsets)
    alt = np.linalg.norm(r, axis=-1) - EARTH_RADIUS_KM
    r_lo, r_hi = EARTH_RADIUS_KM + EDGES[:-1], EARTH_RADIUS_KM + EDGES[1:]
    volume = 4.0 / 3.0 * np.pi * (r_hi**3 - r_lo**3)
    types = catalog.frame["object_type"].to_numpy()
    out = {"edges_km": EDGES.tolist(), "per_km3": {}, "objects": {}}
    for kind in ("PAY", "DEB", "R/B", "UNK"):
        sel = types == kind
        if not sel.any():
            continue
        a = alt[sel][ok[sel]]
        counts, _ = np.histogram(a, bins=EDGES)
        mean_objects = counts / samples
        out["objects"][kind] = mean_objects.round(3).tolist()
        out["per_km3"][kind] = (mean_objects / volume).tolist()
    total = sum(np.array(v) for v in out["objects"].values())
    peak = int(np.argmax(total))
    out["peak_band_km"] = [float(EDGES[peak]), float(EDGES[peak + 1])]
    out["peak_objects"] = float(total[peak])
    return out
