import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

EARTH_RADIUS_KM = 6371.0

def _tca_and_dca(dr, dv, eps=1e-9):
    dv2 = np.dot(dv, dv) + eps
    t_ca = - np.dot(dr, dv) / dv2
    dvec = dr + t_ca * dv
    d_ca = np.linalg.norm(dvec)
    return t_ca, d_ca

def compute_features(df, neighbor_radius_km=50.0, k_nn=5):
    rows = []

    for t, frame in df.groupby("time"):
        pos = frame[["x", "y", "z"]].values
        vel = frame[["vx", "vy", "vz"]].values

        tree = KDTree(pos)
        dists, idxs = tree.query(pos, k=min(k_nn + 1, len(pos)))
        counts = tree.query_radius(pos, r=neighbor_radius_km, count_only=True)

        for i in range(len(frame)):
            p = pos[i]
            v = vel[i]

            speed = np.linalg.norm(v)
            altitude = np.linalg.norm(p) - EARTH_RADIUS_KM

            if dists.shape[1] > 1:
                j = idxs[i, 1]
                nn_dist = dists[i, 1]
                dr = p - pos[j]
                dv = v - vel[j]
                rel_speed = np.linalg.norm(dv)
                t_ca, d_ca = _tca_and_dca(dr, dv)
            else:
                nn_dist = np.nan
                rel_speed = np.nan
                t_ca = np.nan
                d_ca = np.nan

            local_density = counts[i] / ((4/3) * np.pi * neighbor_radius_km**3)

            rows.append({
                "object_id": frame.iloc[i]["object_id"],
                "sat_name": frame.iloc[i].get("sat_name", "Unknown"),
                "time": t,
                "x": p[0], "y": p[1], "z": p[2],
                "vx": v[0], "vy": v[1], "vz": v[2],
                "speed": speed,
                "altitude": altitude,
                "nearest_dist": nn_dist,
                "local_density": local_density,
                "rel_speed": rel_speed,
                "t_ca": t_ca,
                "d_ca": d_ca,
            })

    return pd.DataFrame(rows)

