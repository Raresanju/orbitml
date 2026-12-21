"""CelesTrak client: GP element sets (OMM JSON) and the SATCAT, with a polite file cache.

CelesTrak blocks clients that re-download unchanged data too often, so every response is
cached on disk and only refreshed once it is older than ``celestrak_min_refresh_s``. If a
refresh fails, the stale copy is used and the caller is told how old it is.
"""

from __future__ import annotations

import io
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from orbitml.config import Settings, get_settings

log = logging.getLogger(__name__)

GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
SATCAT_URL = "https://celestrak.org/pub/satcat.csv"


class CelestrakError(RuntimeError):
    pass


@dataclass(frozen=True)
class CachedPayload:
    path: Path
    age_s: float
    from_network: bool


def _get(url: str, params: dict | None, settings: Settings) -> bytes:
    resp = requests.get(
        url, params=params, headers={"User-Agent": settings.http_user_agent}, timeout=60
    )
    if resp.status_code != 200:
        raise CelestrakError(f"{url} returned HTTP {resp.status_code}")
    return resp.content


def _cached_fetch(
    cache_name: str, url: str, params: dict | None, settings: Settings, force: bool = False
) -> CachedPayload:
    cache_dir = settings.cache_dir / "celestrak"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / cache_name
    age = time.time() - path.stat().st_mtime if path.exists() else float("inf")

    if path.exists() and age < settings.celestrak_min_refresh_s and not force:
        return CachedPayload(path, age, from_network=False)

    try:
        body = _get(url, params, settings)
    except (requests.RequestException, CelestrakError) as exc:
        if path.exists():
            log.warning("CelesTrak refresh of %s failed (%s); using cache %.1fh old",
                        cache_name, exc, age / 3600)
            return CachedPayload(path, age, from_network=False)
        raise CelestrakError(f"Could not fetch {cache_name} and no cache exists") from exc

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(path)
    return CachedPayload(path, 0.0, from_network=True)


def fetch_gp_group(group: str, settings: Settings | None = None, force: bool = False) -> list[dict]:
    """Return the OMM records (list of dicts) for one CelesTrak GP group."""
    settings = settings or get_settings()
    payload = _cached_fetch(
        f"gp_{group}.json", GP_URL, {"GROUP": group, "FORMAT": "json"}, settings, force
    )
    raw = payload.path.read_bytes()
    try:
        records = json.loads(raw)
    except json.JSONDecodeError as exc:
        # CelesTrak answers unknown groups with a plain-text message and HTTP 200.
        payload.path.unlink(missing_ok=True)
        raise CelestrakError(f"GP group {group!r}: {raw[:120]!r}") from exc
    if not isinstance(records, list):
        raise CelestrakError(f"GP group {group!r}: unexpected payload")
    return records


def fetch_satcat(settings: Settings | None = None, force: bool = False) -> pd.DataFrame:
    """Return the CelesTrak SATCAT (object type, owner, radar cross-section...)."""
    settings = settings or get_settings()
    payload = _cached_fetch("satcat.csv", SATCAT_URL, None, settings, force)
    return pd.read_csv(io.BytesIO(payload.path.read_bytes()), low_memory=False)
