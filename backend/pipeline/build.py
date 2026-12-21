from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pathlib import Path

from pipeline.fetch import fetch_gp_json_safe
from pipeline.parse import parse_gp_json_to_tles
from pipeline.propagate import propagate_sats
from pipeline.features import compute_features
from pipeline.labels import add_labels
from pipeline.sequences import build_sequences

OUT_DIR = Path("datasets")
OUT_DIR.mkdir(exist_ok=True)


def main():
    print("[*] Fetching GP JSON (cache-aware)...")
    gp_json = fetch_gp_json_safe()

    print("[*] Parsing GP JSON to TLEs...")
    sats = parse_gp_json_to_tles(gp_json)
    if not sats:
        raise RuntimeError("No satellites parsed from GP JSON.")

    print("[*] Building time grid...")
    start = datetime.utcnow()
    times = [start + timedelta(minutes=30 * i) for i in range(48)]  # 24 hours

    print("[*] Propagating orbits...")
    prop, _ = propagate_sats(sats, times)

    print("[*] Building raw dataframe...")
    rows = []
    for _, recs in prop.items():
        for r in recs:
            rows.append(r)
    raw_df = pd.DataFrame(rows)

    if raw_df.empty:
        raise RuntimeError("Propagation produced no data.")

    print("[*] Computing features...")
    feat_df = compute_features(raw_df, neighbor_radius_km=50.0)

    print("[*] Adding labels...")
    feat_df = add_labels(feat_df, miss_dist_km=5.0, horizon_sec=6*3600)

    print("[*] Saving time-series table...")
    feat_df.to_csv(OUT_DIR / "orbit_timeseries.csv", index=False)

    print("[*] Building sequences...")
    X, y = build_sequences(feat_df, seq_len=8, pred_horizon=3, target_col="severity")

    np.save(OUT_DIR / "X_sequences.npy", X)
    np.save(OUT_DIR / "y_targets.npy", y)

    print("[+] Done!")
    print("    Rows:", len(feat_df))
    print("    Sequences:", X.shape, y.shape)


if __name__ == "__main__":
    main()
