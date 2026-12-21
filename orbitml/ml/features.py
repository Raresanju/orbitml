"""Event-level features from a sequence of conjunction data messages (CDMs).

Each collision event is a time series of CDMs. A forecast is made from the CDMs available at
some cut-off (``time_to_tca >= cutoff``) and targets the risk of the final CDM. Features are
the latest CDM's values plus summaries of how the sequence has been moving (trend of the
risk, miss distance and uncertainties), because the latest risk alone is already a very
strong predictor: the useful signal is in whether and how it is still changing.

``PORTABLE`` is the subset of CDM fields this system also produces for its own screening
results, so a model trained on it can be applied to live events (with a domain-shift caveat).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RISK_FLOOR = -30.0
HIGH_RISK = -6.0

PORTABLE = [
    "risk", "miss_distance", "relative_speed",
    "relative_position_r", "relative_position_t", "relative_position_n",
]

# Heavy-tailed positive quantities are modelled on a log scale.
LOG_COLUMNS = {
    "miss_distance", "mahalanobis_distance", "t_position_covariance_det",
    "c_position_covariance_det", "t_sigma_r", "c_sigma_r", "t_sigma_t", "c_sigma_t",
    "t_sigma_n", "c_sigma_n", "t_sigma_rdot", "c_sigma_rdot", "t_sigma_tdot", "c_sigma_tdot",
    "t_sigma_ndot", "c_sigma_ndot", "max_risk_scaling", "t_span", "c_span",
}
TREND_COLUMNS = ["risk", "miss_distance", "max_risk_estimate", "mahalanobis_distance",
                 "t_sigma_t", "c_sigma_t", "c_sigma_r", "c_sigma_n"]
OBJECT_TYPES = ["DEBRIS", "PAYLOAD", "ROCKET BODY", "UNKNOWN"]
EXCLUDE = {"event_id", "time_to_tca", "c_object_type", "true_risk"}


def transform(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in LOG_COLUMNS & set(out.columns):
        out[col] = np.log10(out[col].clip(lower=1e-12))
    if "risk" in out:
        out["risk"] = out["risk"].clip(lower=RISK_FLOOR)
    return out


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 2 or np.ptp(t[ok]) == 0:
        return 0.0
    return float(np.polyfit(t[ok], y[ok], 1)[0])


def event_features(cdms: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per event_id. ``cdms`` must already be transformed and cut off."""
    cdms = cdms.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    trend_cols = [c for c in TREND_COLUMNS if c in columns]
    rows = []
    for event_id, g in cdms.groupby("event_id", sort=True):
        last = g.iloc[-1]
        # Elapsed time (days) increases along the sequence: -time_to_tca.
        elapsed = -g["time_to_tca"].to_numpy()
        row = {"event_id": event_id, "n_cdms": len(g), "time_to_tca": last["time_to_tca"],
               "sequence_span_days": float(np.ptp(elapsed)) if len(g) > 1 else 0.0}
        for col in columns:
            row[f"last_{col}"] = last[col]
        for col in trend_cols:
            values = g[col].to_numpy(dtype=float)
            row[f"slope_{col}"] = _slope(elapsed, values)
            row[f"delta_{col}"] = values[-1] - values[-2] if len(values) > 1 else 0.0
        risk = g["risk"].to_numpy(dtype=float)
        row["risk_max"] = risk.max()
        row["risk_mean"] = risk.mean()
        row["risk_first"] = risk[0]
        if "c_object_type" in g:
            for t in OBJECT_TYPES:
                row[f"chaser_{t.lower().replace(' ', '_')}"] = float(last["c_object_type"] == t)
        rows.append(row)
    return pd.DataFrame(rows).set_index("event_id")


def full_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]


def final_risk(df: pd.DataFrame) -> pd.Series:
    """Risk of the last CDM (smallest time_to_tca) per event."""
    idx = df.groupby("event_id")["time_to_tca"].idxmin()
    return df.loc[idx].set_index("event_id")["risk"].clip(lower=RISK_FLOOR)
