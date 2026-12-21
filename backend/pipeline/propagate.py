import numpy as np
from sgp4.api import Satrec, jday

def propagate_sats(sats, times_utc):
    """
    sats: list of (name, l1, l2)
    times_utc: list of datetime
    returns: dict[obj_id] -> list of records, and dict[obj_id] -> name
    """
    data = {}
    name_map = {}

    for idx, (name, l1, l2) in enumerate(sats):
        try:
            sat = Satrec.twoline2rv(l1, l2)
            if sat.error != 0:
                continue
        except Exception:
            continue
        
        records = []
        name_map[idx] = name

        for t in times_utc:
            try:
                jd, fr = jday(
                    t.year, t.month, t.day,
                    t.hour, t.minute,
                    t.second + t.microsecond * 1e-6
                )
                e, r, v = sat.sgp4(jd, fr)
                if e != 0:
                    continue

                records.append({
                    "object_id": idx,
                    "sat_name": name,
                    "time": t,
                    "x": r[0], "y": r[1], "z": r[2],
                    "vx": v[0], "vy": v[1], "vz": v[2],
                })
            except Exception:
                continue

        if records:
            data[idx] = records

    print(f"[+] Propagated {len(data)} satellites")
    return data, name_map
