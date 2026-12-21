import numpy as np

FEATURE_COLS = [
    "speed", "altitude", "nearest_dist", "local_density",
    "rel_speed", "t_ca", "d_ca"
]

def build_sequences(df, seq_len=8, pred_horizon=3, target_col="severity"):
    X_list, y_list = [], []

    for obj_id, g in df.sort_values("time").groupby("object_id"):
        feats = g[FEATURE_COLS].values
        target = g[target_col].values

        if len(g) < seq_len + pred_horizon:
            continue

        for i in range(len(g) - seq_len - pred_horizon + 1):
            X_seq = feats[i:i+seq_len]
            y_val = np.max(target[i+seq_len:i+seq_len+pred_horizon])
            X_list.append(X_seq)
            y_list.append(y_val)

    return np.array(X_list), np.array(y_list)
