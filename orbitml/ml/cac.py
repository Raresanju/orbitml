"""ESA Collision Avoidance Challenge: dataset preparation, training and evaluation.

Task (as in the 2019 Kelvins competition, Uriot et al. 2021): for each conjunction event,
given the CDMs issued at least 2 days before TCA, predict the log10 risk of the final CDM.
Training events must have a final CDM less than 1 day before TCA. The official test set
and its private labels are used only for the final evaluation; all model selection (the
classification threshold) uses out-of-fold predictions on the training set.

Models compared (details in the "Models" section below)
---------------
naive           the latest available CDM's risk (the competition's reference baseline)
hgb-regression  boosted trees regressing final-minus-latest risk over all events
gate            calibrated high-risk classifier gating the latest risk, training prior
gate+shift      the same gate with the test prior estimated by EM (label-shift correction)
gru+shift       a GRU classifier over raw CDM sequences, same gating (optional, needs torch)
portable+shift  the gate on the six CDM fields this system computes itself; this is the
                model the API applies to live screening events
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from orbitml.config import Settings
from orbitml.ml.features import (
    HIGH_RISK,
    PORTABLE,
    RISK_FLOOR,
    event_features,
    final_risk,
    full_columns,
    transform,
)
from orbitml.ml.metrics import bootstrap_score, challenge_score, paired_bootstrap

log = logging.getLogger(__name__)

ZIP_NAME = "esa_cac.zip"
ZIP_URL = ("https://zenodo.org/api/records/4463683/files/"
           "Collision%20Avoidance%20Challenge%20-%20Dataset.zip/content")
INNER = "Collision Avoidance Challenge - Dataset/kelvins_competition_data/"
FORECAST_CUTOFF_DAYS = 2.0
TRAIN_FINAL_MAX_DAYS = 1.0
PORTABLE_MIN_CUTOFF_DAYS = 1.0


def cac_dir(settings: Settings) -> Path:
    return settings.data_dir / "cac"


# ---------------------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------------------

def prepare_dataset(settings: Settings, keep_zip: bool = False) -> str:
    """Convert the Zenodo archive to compact parquet files (about 10x smaller than the CSVs)."""
    raw = settings.data_dir / "raw" / ZIP_NAME
    if not raw.exists():
        import requests

        raw.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading the ESA CAC dataset (221 MB) from Zenodo")
        with requests.get(ZIP_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with raw.open("wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)

    out = cac_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw) as zf:
        with zf.open(INNER + "train_data.zip") as inner_bytes:
            with zipfile.ZipFile(io.BytesIO(inner_bytes.read())) as inner:
                with inner.open("train_data.csv") as fh:
                    train = pd.read_csv(fh)
        with zf.open(INNER + "test_data.csv") as fh:
            test = pd.read_csv(fh)
        with zf.open(INNER + "test_data_private.csv") as fh:
            labels = pd.read_csv(fh)[["event_id", "time_to_tca", "true_risk"]]

    for frame, name in ((train, "train"), (test, "test"), (labels, "test_labels")):
        compact(frame).to_parquet(out / f"{name}.parquet", index=False, compression="zstd")

    if not keep_zip:
        raw.unlink()
        extracted = raw.parent / "Collision Avoidance Challenge - Dataset"
        if extracted.exists():
            shutil.rmtree(extracted)
    size_mb = sum(p.stat().st_size for p in out.glob("*.parquet")) / 1e6
    return (f"train: {train.event_id.nunique()} events / {len(train)} CDMs; "
            f"test: {test.event_id.nunique()} events / {len(test)} CDMs; parquet {size_mb:.0f} MB")


def compact(df: pd.DataFrame) -> pd.DataFrame:
    """float64 -> float32 where values fit (CDM fields carry far fewer than 7 significant
    digits); columns with magnitudes beyond float32 range, such as covariance determinants,
    stay float64."""
    out = df.copy()
    limit = np.finfo(np.float32).max / 10
    for col in out.select_dtypes("float64").columns:
        if np.nanmax(np.abs(out[col].to_numpy()), initial=0.0) < limit:
            out[col] = out[col].astype("float32")
    return out


def load_raw(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    d = cac_dir(settings)
    if not (d / "train.parquet").exists():
        raise FileNotFoundError("Run `orbitml cac prepare` first")
    train = pd.read_parquet(d / "train.parquet")
    test = pd.read_parquet(d / "test.parquet")
    labels = pd.read_parquet(d / "test_labels.parquet").set_index("event_id")["true_risk"]
    return train, test, labels.clip(lower=RISK_FLOOR)


# ---------------------------------------------------------------------------------------
# Supervised datasets
# ---------------------------------------------------------------------------------------

@dataclass
class EventSet:
    X: pd.DataFrame
    latest: np.ndarray          # latest available risk, the naive forecast
    y: np.ndarray | None
    groups: np.ndarray          # original event id, for grouped cross-validation


def training_events(train: pd.DataFrame) -> pd.Index:
    g = train.groupby("event_id")["time_to_tca"]
    ok = (g.min() < TRAIN_FINAL_MAX_DAYS) & (g.max() >= FORECAST_CUTOFF_DAYS)
    return ok[ok].index


def build_set(cdms: pd.DataFrame, columns: list[str], cutoff: float,
              targets: pd.Series | None) -> EventSet:
    t = transform(cdms[cdms["time_to_tca"] >= cutoff])
    X = event_features(t, columns)
    y = targets.loc[X.index].to_numpy(float) if targets is not None else None
    return EventSet(X, X["last_risk"].to_numpy(float), y, X.index.to_numpy())


def build_prefix_set(cdms: pd.DataFrame, columns: list[str], targets: pd.Series,
                     max_prefixes: int = 6) -> EventSet:
    """Several training examples per event: every cut-off from 2+ days down to 1 day before TCA."""
    cdms = cdms.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    pieces = []
    for event_id, g in cdms.groupby("event_id"):
        cut_points = g["time_to_tca"][g["time_to_tca"] >= PORTABLE_MIN_CUTOFF_DAYS].to_numpy()
        if len(cut_points) == 0:
            continue
        chosen = np.unique(cut_points[np.linspace(0, len(cut_points) - 1,
                                                  min(max_prefixes, len(cut_points))).astype(int)])
        for k, cut in enumerate(chosen):
            prefix = g[g["time_to_tca"] >= cut].copy()
            prefix["orig_event"] = event_id
            prefix["event_id"] = event_id * 100 + k
            pieces.append(prefix)
    stacked = pd.concat(pieces, ignore_index=True)
    orig = stacked.groupby("event_id")["orig_event"].first()
    t = transform(stacked.drop(columns="orig_event"))
    X = event_features(t, columns)
    groups = orig.loc[X.index].to_numpy()
    return EventSet(X, X["last_risk"].to_numpy(float), targets.loc[groups].to_numpy(float), groups)


# ---------------------------------------------------------------------------------------
# Models: a learned high-risk gate on top of the latest-CDM forecast
# ---------------------------------------------------------------------------------------
#
# The metric only scores regression error on events that truly end high-risk, and the
# latest CDM risk is already an excellent estimate for those. What a model can add is a
# better decision about *which side of -6* an event ends on. So every learned model here is
# a classifier whose (calibrated) probability gates the latest-risk forecast.
#
# Label shift. The official test set contains ~9x more high-risk events (6.9%) than the
# training set (0.8%), while adversarial validation cannot tell their inputs apart
# (AUC ~0.53): the test set was selected on the outcome. A classifier trained on the
# training prior is then badly miscalibrated on test. The fix used here is the EM procedure
# of Saerens, Latinne & Decaestecker (2002): estimate the new prior from the *unlabelled*
# test inputs, then rescale the calibrated posteriors to it.

def gate(r_hat: np.ndarray, p_high: np.ndarray, tau: float) -> np.ndarray:
    """Put the forecast on the side of the -6 decision boundary the classifier chose."""
    return np.where(p_high >= tau, np.maximum(r_hat, HIGH_RISK), np.minimum(r_hat, HIGH_RISK - 0.001))


def shift_prior(p: np.ndarray, new_prior: float, old_prior: float) -> np.ndarray:
    a = new_prior / old_prior * p
    b = (1 - new_prior) / (1 - old_prior) * (1 - p)
    return a / (a + b)


def estimate_prior_em(p_calibrated: np.ndarray, train_prior: float, tol: float = 1e-7) -> float:
    prior = train_prior
    for _ in range(1000):
        new = float(shift_prior(p_calibrated, prior, train_prior).mean())
        if abs(new - prior) < tol:
            return new
        prior = new
    return prior


def choose_tau(y: np.ndarray, r_hat: np.ndarray, p_high: np.ndarray,
               weights: np.ndarray | None = None, seed: int = 0) -> tuple[float, float]:
    """Threshold minimising the challenge score, optionally under importance weights
    (implemented by weighted resampling, since the score is not a sum over events)."""
    if weights is not None:
        idx = np.random.default_rng(seed).choice(len(y), size=40_000, p=weights / weights.sum())
        y, r_hat, p_high = y[idx], r_hat[idx], p_high[idx]
    best = (0.5, float("inf"))
    for tau in np.linspace(0.01, 0.99, 99):
        s = challenge_score(y, gate(r_hat, p_high, tau))["score"]
        if s < best[1]:
            best = (float(tau), s)
    return best


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))[:, None]


@dataclass
class GatedForecaster:
    """Calibrated high-risk classifier gating the latest-CDM risk.

    ``train_prior`` is the high-risk rate the calibrated probabilities refer to;
    ``deploy_prior`` the rate they are rescaled to at prediction time (``None``: no shift).
    """

    tau: float = 0.5
    feature_names: list[str] = field(default_factory=list)
    classifier: HistGradientBoostingClassifier | None = None
    calibrator: LogisticRegression | None = None
    train_prior: float = 0.01
    deploy_prior: float | None = None

    @staticmethod
    def new_classifier(seed: int = 0) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, class_weight="balanced", random_state=seed)

    def raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(X.reindex(columns=self.feature_names))[:, 1]

    def proba(self, X: pd.DataFrame, prior: float | None = None) -> np.ndarray:
        p = self.calibrator.predict_proba(_logit(self.raw_proba(X)))[:, 1]
        prior = self.deploy_prior if prior is None else prior
        return shift_prior(p, prior, self.train_prior) if prior else p

    def predict(self, X: pd.DataFrame, latest: np.ndarray, prior: float | None = None) -> np.ndarray:
        return gate(np.maximum(latest, RISK_FLOOR), self.proba(X, prior), self.tau)


def out_of_fold_proba(data: EventSet, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold raw classifier probabilities, folds grouped by original event."""
    p = np.zeros(len(data.y))
    strat = (data.y >= HIGH_RISK).astype(int)
    if len(np.unique(data.groups)) == len(data.groups):
        splits = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(data.X, strat)
    else:
        splits = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(
            data.X, strat, data.groups)
    for tr, va in splits:
        clf = GatedForecaster.new_classifier(seed).fit(data.X.iloc[tr], strat[tr])
        p[va] = clf.predict_proba(data.X.iloc[va])[:, 1]
    return p


def fit_gate(data: EventSet, unlabelled: pd.DataFrame | None = None) -> tuple[GatedForecaster, dict]:
    """Fit classifier + Platt calibration; if ``unlabelled`` inputs are given, estimate their
    high-risk prior with EM and choose the threshold for that prior."""
    y_bin = (data.y >= HIGH_RISK).astype(int)
    train_prior = float(y_bin.mean())
    p_oof = out_of_fold_proba(data)
    calibrator = LogisticRegression(C=10.0).fit(_logit(p_oof), y_bin)
    c_oof = calibrator.predict_proba(_logit(p_oof))[:, 1]

    model = GatedForecaster(feature_names=list(data.X.columns),
                            classifier=GatedForecaster.new_classifier().fit(data.X, y_bin),
                            calibrator=calibrator, train_prior=train_prior)
    info: dict = {"train_prior": train_prior}
    latest = np.maximum(data.latest, RISK_FLOOR)
    if unlabelled is not None:
        prior = estimate_prior_em(model.proba(unlabelled, prior=0.0), train_prior)
        model.deploy_prior = prior
        weights = np.where(y_bin == 1, prior / train_prior, (1 - prior) / (1 - train_prior))
        tau, oof = choose_tau(data.y, latest, shift_prior(c_oof, prior, train_prior), weights)
        info["estimated_deploy_prior"] = prior
    else:
        tau, oof = choose_tau(data.y, latest, c_oof)
    model.tau = tau
    info.update({"tau": tau, "oof_score": oof})
    return model, info


def fit_residual_hgb(data: EventSet) -> HistGradientBoostingRegressor:
    """Plain regression of (final - latest) risk over all events: the obvious approach, kept
    as a reference because it fails instructively (it learns that risk usually collapses)."""
    reg = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                        min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    return reg.fit(data.X, data.y - data.latest)


def adversarial_auc(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """How well a classifier can tell two sets of inputs apart (0.5 = indistinguishable)."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    X = pd.concat([a, b])
    d = np.r_[np.zeros(len(a)), np.ones(len(b))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05), X, d,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
    return float(roc_auc_score(d, p[:, 1]))


# ---------------------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------------------

def _finite(v):
    return v if not isinstance(v, float) or np.isfinite(v) else None


def _clean(obj):
    """Recursively make a structure JSON-safe (numpy scalars -> Python, non-finite -> null)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    return _finite(obj)


def _row(name: str, y: np.ndarray, pred: np.ndarray, naive: np.ndarray, notes: str) -> dict:
    """One results-table row. Non-finite scores (F2 = 0) become null so the JSON stays valid."""
    metrics = {k: _finite(v) for k, v in challenge_score(y, pred).items()}
    lo, hi = bootstrap_score(y, pred)
    p_better = None if name == "naive" else _finite(paired_bootstrap(y, pred, naive))
    return {"model": name, **metrics, "score_ci95": [_finite(lo), _finite(hi)],
            "p_better_than_naive": p_better, "notes": notes}


def train_and_evaluate(settings: Settings, deep: bool = False) -> str:
    train, test, test_labels = load_raw(settings)
    events = training_events(train)
    train = train[train["event_id"].isin(events)]
    targets = final_risk(train)
    cols = full_columns(train)

    log.info("Building features: %d training events", len(events))
    tr = build_set(train, cols, FORECAST_CUTOFF_DAYS, targets)
    te = build_set(test, cols, FORECAST_CUTOFF_DAYS, test_labels)
    y = te.y
    naive = np.maximum(te.latest, RISK_FLOOR)
    selection: dict = {"adversarial_auc_train_vs_test": adversarial_auc(tr.X, te.X)}

    rows = [_row("naive", y, naive, naive, "latest CDM risk (competition baseline)")]

    reg = fit_residual_hgb(tr)
    rows.append(_row("hgb-regression", y, np.maximum(te.latest + reg.predict(te.X), RISK_FLOOR),
                     naive, "boosted trees regressing final-minus-latest risk over all events"))

    gate_plain, selection["gate"] = fit_gate(tr)
    rows.append(_row("gate", y, gate_plain.predict(te.X, te.latest), naive,
                     "learned high-risk gate, trained prior (no shift correction)"))

    gate_ls, selection["gate+shift"] = fit_gate(tr, unlabelled=te.X)
    gate_pred = gate_ls.predict(te.X, te.latest)
    rows.append(_row("gate+shift", y, gate_pred, naive,
                     "learned gate, test prior estimated by EM from unlabelled inputs"))

    if deep:
        from orbitml.ml.sequence import train_gru

        gru_pred, selection["gru+shift"] = train_gru(train, test, targets, cols, te.X.index)
        rows.append(_row("gru+shift", y, gru_pred, naive, "GRU over raw CDM sequences, EM prior"))

    log.info("Training the portable model on prefixes (cut-offs 1-7 days before TCA)")
    tr_port = build_prefix_set(train, PORTABLE, targets)
    te_port = build_set(test, PORTABLE, FORECAST_CUTOFF_DAYS, test_labels)
    portable, selection["portable"] = fit_gate(tr_port)
    port_eval_prior = estimate_prior_em(portable.proba(te_port.X, prior=0.0), portable.train_prior)
    rows.append(_row("portable+shift", y, portable.predict(te_port.X, te_port.latest,
                                                          prior=port_eval_prior), naive,
                     "6 fields this system computes itself; the model applied to live events"))

    out = settings.models_dir
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(portable, out / "cac_portable.joblib")
    joblib.dump(gate_ls, out / "cac_gate.joblib")

    interesting = (y >= -10) | (naive >= -10)
    card = {
        "title": "Final collision-risk forecasting from CDM sequences",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {
            "name": "ESA Collision Avoidance Challenge (Kelvins, 2019)",
            "source": "https://zenodo.org/records/4463683",
            "train_events": int(len(tr.y)),
            "train_high_risk": int((tr.y >= HIGH_RISK).sum()),
            "test_events": int(len(y)),
            "test_high_risk": int((y >= HIGH_RISK).sum()),
            "portable_training_examples": int(len(tr_port.y)),
        },
        "task": ("Given the CDMs issued >= 2 days before TCA, predict log10 risk of the final "
                 "CDM (< 1 day before TCA). High risk = final log10 risk >= -6."),
        "metric": "L = MSE over high-risk events / F2 (lower is better). Naive baseline: 0.694.",
        "results": rows,
        "model_selection": selection,
        "findings": [
            "The latest CDM's risk is an extremely strong forecast; regression on all events "
            "learns that risk usually collapses to the -30 floor and misses every high-risk event.",
            f"Label shift: high-risk events are {(tr.y >= HIGH_RISK).mean():.1%} of training events "
            f"but {(y >= HIGH_RISK).mean():.1%} of test events, while adversarial validation "
            f"cannot separate the inputs (AUC {selection['adversarial_auc_train_vs_test']:.2f}).",
            f"EM prior estimation from unlabelled test inputs recovers the shift "
            f"({selection['gate+shift']['estimated_deploy_prior']:.3f} estimated vs "
            f"{(y >= HIGH_RISK).mean():.3f} true) and brings the learned gate from far worse "
            f"than the baseline to parity with it.",
        ],
        "scatter": {
            "true": y[interesting].round(3).tolist(),
            "naive": naive[interesting].round(3).tolist(),
            "model": gate_pred[interesting].round(3).tolist(),
        },
        "caveats": [
            "Only 66 training events end high-risk; differences between models are within the "
            "bootstrap confidence intervals (score_ci95).",
            "The portable model sees TLE-based Pc from this system in production, while it was "
            "trained on ESA's operational risk computed from precise covariances. Its live "
            "output is indicative, not calibrated.",
        ],
    }
    (out / "cac_model_card.json").write_text(json.dumps(_clean(card), indent=2, allow_nan=False))

    lines = [f"{'model':<15} {'score':>7} {'95% CI':>17} {'MSE_HR':>7} {'F2':>6} {'P(<naive)':>9}"]
    for r in rows:
        def fmt(v, width=7):
            return f"{v:>{width}.3f}" if v is not None else f"{'inf':>{width}}"

        p = "" if r["p_better_than_naive"] is None else f"{r['p_better_than_naive']:.2f}"
        lines.append(f"{r['model']:<15} {fmt(r['score'])} [{fmt(r['score_ci95'][0], 5)}, "
                     f"{fmt(r['score_ci95'][1], 5)}] {fmt(r['mse_hr'])} {fmt(r['f2'], 6)} {p:>9}")
    lines.append(f"adversarial AUC {selection['adversarial_auc_train_vs_test']:.3f}; "
                 f"EM prior {selection['gate+shift']['estimated_deploy_prior']:.4f}")
    return "\n".join(lines)
