"""GRU classifier over raw CDM sequences (optional; requires ``torch``, ``--extra deep``).

Each event is the sequence of its CDMs up to the cut-off, every CDM a vector of the
log-transformed, standardised numeric fields plus time-to-TCA and a missing-value mask. The
network outputs the probability that the event ends high-risk; like the tree model it is
Platt-calibrated out of fold, shifted to the EM-estimated test prior, and used to gate the
latest-CDM risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torch import nn

from orbitml.ml.cac import (
    FORECAST_CUTOFF_DAYS,
    _logit,
    choose_tau,
    estimate_prior_em,
    gate,
    shift_prior,
)
from orbitml.ml.features import HIGH_RISK, RISK_FLOOR, transform

MAX_LEN = 24


class GRUClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(hidden, 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, h = self.gru(packed)
        return self.head(h[-1]).squeeze(-1)


def _tensors(cdms: pd.DataFrame, cols: list[str], event_ids: pd.Index, stats=None):
    t = transform(cdms[cdms["time_to_tca"] >= FORECAST_CUTOFF_DAYS])
    t = t[t["event_id"].isin(event_ids)].sort_values(["event_id", "time_to_tca"],
                                                     ascending=[True, False])
    values = t[cols + ["time_to_tca"]].to_numpy(np.float32)
    if stats is None:
        stats = (np.nanmean(values, 0), np.nanstd(values, 0) + 1e-6)
    z = (values - stats[0]) / stats[1]
    mask = np.isnan(z)
    feats = np.concatenate([np.where(mask, 0.0, z), mask.astype(np.float32)], axis=1)

    x = np.zeros((len(event_ids), MAX_LEN, feats.shape[1]), np.float32)
    lengths = np.zeros(len(event_ids), np.int64)
    latest = np.zeros(len(event_ids), np.float32)
    pos = {e: i for i, e in enumerate(event_ids)}
    ev = t["event_id"].to_numpy()
    risk = t["risk"].to_numpy(np.float32)
    starts = np.flatnonzero(np.r_[True, ev[1:] != ev[:-1]])
    ends = np.r_[starts[1:], len(ev)]
    for s, e in zip(starts, ends, strict=True):
        i = pos[ev[s]]
        seq = feats[s:e][-MAX_LEN:]
        x[i, :len(seq)] = seq
        lengths[i] = len(seq)
        latest[i] = risk[e - 1]
    return torch.from_numpy(x), torch.from_numpy(lengths), latest, stats


def _fit(x, lengths, y_bin, seed: int, epochs: int = 30):
    torch.manual_seed(seed)
    model = GRUClassifier(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    target = torch.from_numpy(y_bin.astype(np.float32))
    rate = float(target.mean())
    pos_weight = torch.tensor((1 - rate) / max(rate, 1e-3))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(target))
        for b in range(0, len(target), 128):
            idx = perm[b:b + 128]
            loss = loss_fn(model(x[idx], lengths[idx]), target[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def _proba(models, x, lengths):
    out = []
    for m in models:
        m.eval()
        out.append(torch.sigmoid(m(x, lengths)).numpy())
    return np.mean(out, 0)


def train_gru(train: pd.DataFrame, test: pd.DataFrame, targets: pd.Series, cols: list[str],
              test_events: pd.Index, seeds: tuple[int, ...] = (0, 1, 2)):
    train_events = targets.index
    x, lengths, latest, stats = _tensors(train, cols, train_events)
    y = targets.loc[train_events].to_numpy(np.float32)
    y_bin = (y >= HIGH_RISK).astype(int)
    train_prior = float(y_bin.mean())

    p_oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y_bin):
        p_oof[va] = _proba([_fit(x[tr], lengths[tr], y_bin[tr], seed=0)], x[va], lengths[va])
    calibrator = LogisticRegression(C=10.0).fit(_logit(p_oof), y_bin)
    c_oof = calibrator.predict_proba(_logit(p_oof))[:, 1]

    models = [_fit(x, lengths, y_bin, seed=s) for s in seeds]
    xt, lt, latest_t, _ = _tensors(test, cols, test_events, stats)
    c_test = calibrator.predict_proba(_logit(_proba(models, xt, lt)))[:, 1]

    prior = estimate_prior_em(c_test, train_prior)
    weights = np.where(y_bin == 1, prior / train_prior, (1 - prior) / (1 - train_prior))
    tau, oof = choose_tau(y, np.maximum(latest, RISK_FLOOR),
                          shift_prior(c_oof, prior, train_prior), weights)
    pred = gate(np.maximum(latest_t, RISK_FLOOR), shift_prior(c_test, prior, train_prior), tau)
    return pred, {"tau": tau, "oof_score": oof, "estimated_deploy_prior": prior}
