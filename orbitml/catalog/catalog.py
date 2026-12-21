"""The screening catalog: one row per object with its latest element set and physical data.

Element sets are loaded straight into SGP4 from OMM fields (``sgp4.omm.initialize``) so
that BSTAR, the mean-motion derivatives and full-precision angles are kept. The legacy
prototype rebuilt TLE text by hand and dropped the drag term, which is why some of its
objects ended up two million km from Earth.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sgp4 import omm
from sgp4.api import Satrec

from orbitml.constants import EARTH_RADIUS_KM, MU_EARTH

log = logging.getLogger(__name__)

OMM_FIELDS = [
    "OBJECT_NAME", "OBJECT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
    "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "EPHEMERIS_TYPE",
    "CLASSIFICATION_TYPE", "NORAD_CAT_ID", "ELEMENT_SET_NO", "REV_AT_EPOCH", "BSTAR",
    "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT",
]

# Hard-body radius (m) used when SATCAT has no radar cross-section for an object.
DEFAULT_HBR_M = {"PAY": 2.0, "R/B": 3.0, "DEB": 0.5, "UNK": 1.0}
HBR_BOUNDS_M = (0.1, 20.0)


@dataclass
class Catalog:
    """Objects (``frame``) aligned index-for-index with their SGP4 models (``satrecs``)."""

    frame: pd.DataFrame
    satrecs: list[Satrec]

    def __len__(self) -> int:
        return len(self.satrecs)

    def index_of(self, norad_id: int) -> int:
        hits = np.flatnonzero(self.frame["norad_id"].to_numpy() == norad_id)
        if hits.size == 0:
            raise KeyError(norad_id)
        return int(hits[0])

    def subset(self, mask: np.ndarray) -> Catalog:
        idx = np.flatnonzero(mask)
        return Catalog(self.frame.iloc[idx].reset_index(drop=True), [self.satrecs[i] for i in idx])


def _normalise_epoch(epoch: str) -> str:
    # sgp4.omm expects fractional seconds; CelesTrak omits them when they are zero.
    epoch = epoch.rstrip("Z")
    return epoch if "." in epoch else epoch + ".000000"


def satrec_from_omm(record: dict) -> Satrec:
    fields = {k: str(record[k]) for k in OMM_FIELDS}
    fields["EPOCH"] = _normalise_epoch(fields["EPOCH"])
    sat = Satrec()
    omm.initialize(sat, fields)
    return sat


def orbit_shape(mean_motion_rev_day: np.ndarray, ecc: np.ndarray) -> dict[str, np.ndarray]:
    """Semi-major axis, perigee/apogee altitude (km) and period (min) from mean elements."""
    n_rad_s = np.asarray(mean_motion_rev_day, dtype=float) * 2 * np.pi / 86400.0
    a = np.cbrt(MU_EARTH / n_rad_s**2)
    ecc = np.asarray(ecc, dtype=float)
    return {
        "semi_major_axis_km": a,
        "perigee_km": a * (1 - ecc) - EARTH_RADIUS_KM,
        "apogee_km": a * (1 + ecc) - EARTH_RADIUS_KM,
        "period_min": 1440.0 / np.asarray(mean_motion_rev_day, dtype=float),
    }


def regime(perigee_km: np.ndarray, apogee_km: np.ndarray, period_min: np.ndarray) -> np.ndarray:
    out = np.full(len(perigee_km), "MEO", dtype=object)
    out[apogee_km < 2000] = "LEO"
    out[(perigee_km < 2000) & (apogee_km >= 2000)] = "HEO"
    out[np.abs(period_min - 1436.1) < 60] = "GEO"
    return out


def estimate_hbr_m(object_type: pd.Series, rcs_m2: pd.Series) -> np.ndarray:
    """Hard-body radius: radius of a disk with the object's radar cross-section, else a type default."""
    from_rcs = np.sqrt(pd.to_numeric(rcs_m2, errors="coerce").to_numpy(dtype=float) / np.pi)
    default = object_type.map(DEFAULT_HBR_M).fillna(DEFAULT_HBR_M["UNK"]).to_numpy(dtype=float)
    hbr = np.where(np.isfinite(from_rcs) & (from_rcs > 0), from_rcs, default)
    return np.clip(hbr, *HBR_BOUNDS_M)


def build_catalog(records: Iterable[dict], satcat: pd.DataFrame | None = None) -> Catalog:
    """Deduplicate OMM records (latest epoch per object), attach SATCAT data and build SGP4 models."""
    df = pd.DataFrame(list(records))
    if df.empty:
        raise ValueError("No element sets supplied")
    df = df.dropna(subset=["NORAD_CAT_ID", "EPOCH", "MEAN_MOTION"])
    df["NORAD_CAT_ID"] = df["NORAD_CAT_ID"].astype(int)
    df["_epoch"] = pd.to_datetime(df["EPOCH"], utc=True, format="ISO8601")
    df = (
        df.sort_values("_epoch")
        .drop_duplicates("NORAD_CAT_ID", keep="last")
        .sort_values("NORAD_CAT_ID")
        .reset_index(drop=True)
    )

    satrecs, keep = [], []
    for i, rec in enumerate(df.to_dict("records")):
        try:
            sat = satrec_from_omm(rec)
        except (KeyError, ValueError) as exc:
            log.debug("Skipping %s: %s", rec.get("NORAD_CAT_ID"), exc)
            continue
        if sat.error:
            continue
        satrecs.append(sat)
        keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)

    frame = pd.DataFrame({
        "norad_id": df["NORAD_CAT_ID"].to_numpy(),
        "name": df["OBJECT_NAME"].fillna("").str.strip(),
        "intl_designator": df["OBJECT_ID"].fillna(""),
        "epoch": df["_epoch"],
        "mean_motion": df["MEAN_MOTION"].astype(float),
        "eccentricity": df["ECCENTRICITY"].astype(float),
        "inclination_deg": df["INCLINATION"].astype(float),
        "raan_deg": df["RA_OF_ASC_NODE"].astype(float),
        "arg_perigee_deg": df["ARG_OF_PERICENTER"].astype(float),
        "mean_anomaly_deg": df["MEAN_ANOMALY"].astype(float),
        "bstar": df["BSTAR"].astype(float),
        "mean_motion_dot": df["MEAN_MOTION_DOT"].astype(float),
        "mean_motion_ddot": df["MEAN_MOTION_DDOT"].astype(float),
        "element_set_no": df["ELEMENT_SET_NO"].astype(int),
        "rev_at_epoch": df["REV_AT_EPOCH"].astype(int),
    })
    shape = orbit_shape(frame["mean_motion"].to_numpy(), frame["eccentricity"].to_numpy())
    for key, values in shape.items():
        frame[key] = values
    frame["regime"] = regime(frame["perigee_km"].to_numpy(), frame["apogee_km"].to_numpy(),
                             frame["period_min"].to_numpy())

    if satcat is not None and not satcat.empty:
        sc = satcat.rename(columns={"NORAD_CAT_ID": "norad_id"})
        sc = sc[["norad_id", "OBJECT_TYPE", "OWNER", "RCS", "LAUNCH_DATE"]].drop_duplicates("norad_id")
        frame = frame.merge(sc, on="norad_id", how="left")
        frame = frame.rename(columns={"OBJECT_TYPE": "object_type", "OWNER": "owner",
                                      "RCS": "rcs_m2", "LAUNCH_DATE": "launch_date"})
    else:
        frame["object_type"], frame["owner"], frame["rcs_m2"], frame["launch_date"] = (
            None, None, np.nan, None)
    frame["object_type"] = frame["object_type"].fillna("UNK")
    frame["rcs_m2"] = pd.to_numeric(frame["rcs_m2"], errors="coerce")
    frame["hbr_m"] = estimate_hbr_m(frame["object_type"], frame["rcs_m2"])

    log.info("Catalog built: %d objects", len(frame))
    return Catalog(frame, satrecs)
