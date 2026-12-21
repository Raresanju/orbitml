import numpy as np

def add_labels(df, miss_dist_km=5.0, horizon_sec=6*3600, eps=1e-6):
    out = df.copy()

    # Continuous severity: high if fast and close
    out["severity"] = out["rel_speed"] / (out["d_ca"] + eps)

    # Binary near-term conjunction label
    cond = (
        (out["d_ca"] < miss_dist_km) &
        (out["t_ca"] >= 0.0) &
        (out["t_ca"] <= horizon_sec)
    )
    out["is_high_risk"] = cond.astype(int)

    return out