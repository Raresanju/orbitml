"""Serving the portable risk-forecast model to the API."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from orbitml.ml.features import PORTABLE, RISK_FLOOR, event_features, transform

log = logging.getLogger(__name__)

CAVEAT = ("Trained on ESA operational CDMs (precise covariances); live inputs use TLE-based "
          "Pc from this system. Treat as indicative, not calibrated.")
# The portable model was trained on cut-offs between 1 and 7 days before TCA.
MIN_TIME_TO_TCA_DAYS = 1.0


@dataclass
class ForecastService:
    model: object | None = None
    card: dict | None = None

    @classmethod
    def load(cls, models_dir: Path) -> ForecastService:
        model_path = models_dir / "cac_portable.joblib"
        card_path = models_dir / "cac_model_card.json"
        model = card = None
        try:
            if model_path.exists():
                model = joblib.load(model_path)
            if card_path.exists():
                card = json.loads(card_path.read_text())
        except Exception:  # noqa: BLE001 - a broken model file must not take the API down
            log.exception("Could not load the forecast model from %s", models_dir)
            model = None
        return cls(model, card)

    @property
    def ready(self) -> bool:
        return self.model is not None

    def forecast_cdms(self, cdms: Sequence[dict]) -> dict:
        frame = pd.DataFrame(list(cdms))
        frame["event_id"] = 0
        frame["risk"] = frame["risk"].clip(lower=RISK_FLOOR)
        X = event_features(transform(frame), PORTABLE)
        latest = X["last_risk"].to_numpy(float)
        p_high = float(self.model.proba(X)[0])
        predicted = float(self.model.predict(X, latest)[0])
        return {
            "predicted_final_log10_pc": predicted,
            "latest_log10_pc": float(latest[0]),
            "high_risk_probability": p_high,
            "model": "portable gate (ESA CAC)",
            "caveat": CAVEAT,
        }

    def forecast_history(self, history: Sequence) -> dict | None:
        """Forecast for a live event from its assessments (each one plays the role of a CDM)."""
        if not self.ready:
            return None
        cdms = [{
            "time_to_tca": h.time_to_tca_days,
            "risk": float(np.log10(max(h.pc, 1e-30))),
            "miss_distance": h.miss_km * 1000.0,
            "relative_speed": h.rel_speed_kms * 1000.0,
            "relative_position_r": h.miss_r_km * 1000.0,
            "relative_position_t": h.miss_t_km * 1000.0,
            "relative_position_n": h.miss_n_km * 1000.0,
        } for h in history if h.time_to_tca_days >= MIN_TIME_TO_TCA_DAYS]
        if not cdms:
            return None
        return self.forecast_cdms(cdms)
