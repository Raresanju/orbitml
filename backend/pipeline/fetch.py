# pipeline/fetch.py
import requests
from pathlib import Path
from datetime import datetime, timedelta
import json
import time

# Use absolute path relative to this file
CACHE_DIR = Path(__file__).parent.parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# Use the new GP API (JSON).
GP_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=JSON"

# CelesTrak rate limiting: 3-6 second minimum between requests (be conservative)
MAX_AGE = timedelta(hours=24)  # Cache for 24 hours to avoid hitting API
MIN_REQUEST_INTERVAL = 30  # 30 seconds between any API requests

# Track last request time
_last_request_time = 0

def _read_cache(path):
    with open(path, "r") as f:
        return json.load(f)

def _write_cache(path, data):
    with open(path, "w") as f:
        json.dump(data, f)

def _rate_limit():
    """Enforce minimum gap between requests"""
    global _last_request_time
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < MIN_REQUEST_INTERVAL:
        wait = MIN_REQUEST_INTERVAL - elapsed
        print(f"[*] Rate limiting: waiting {wait:.1f}s...")
        time.sleep(wait)
    _last_request_time = time.time()

def fetch_gp_json_safe(timeout=30, max_retries=2):
    """
    Returns parsed JSON from CelesTrak GP API.
    Uses local cache and only refreshes if older than 24 hours.
    Implements strict rate limiting to avoid 403 errors.
    """
    cache_file = CACHE_DIR / "gp_active.json"

    # 1) Prefer cache if it exists and is fresh
    if cache_file.exists():
        mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
        age = datetime.utcnow() - mtime
        if age < MAX_AGE:
            cache_age_hours = age.total_seconds() / 3600
            print(f"[*] Cache hit (age: {cache_age_hours:.1f}h)")
            return _read_cache(cache_file)

    # 2) Cache is stale, try to download with rate limiting
    print("[*] Cache expired, fetching from CelesTrak...")
    _rate_limit()
    
    tries = 0
    last_error = None

    while tries < max_retries:
        tries += 1
        try:
            headers = {
                "User-Agent": "OrbitML/1.0 (+github.com/orbit_ml)"
            }
            
            print(f"[*] Attempting download (try {tries}/{max_retries})...")
            r = requests.get(GP_URL, headers=headers, timeout=timeout)

            if r.status_code == 200:
                data = r.json()
                _write_cache(cache_file, data)
                print("[+] Download successful")
                return data
            elif r.status_code == 403:
                print(f"[!] HTTP 403 (Rate limited by CelesTrak)")
                if tries < max_retries:
                    wait = 60 * tries  # 60s, then 120s
                    print(f"[!] Waiting {wait}s before retry...")
                    time.sleep(wait)
                last_error = RuntimeError(f"HTTP 403: Rate limited")
            else:
                print(f"[!] HTTP {r.status_code}")
                last_error = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(5)

        except requests.RequestException as e:
            print(f"[!] Network error: {e}")
            last_error = e
            time.sleep(5)

    # 3) Download failed, use any cache (even if stale)
    if cache_file.exists():
        print("[!] Using stale cache (download failed)")
        return _read_cache(cache_file)

    # 4) No cache and no download = failure
    raise RuntimeError("Could not fetch GP data and no cache available.") from last_error

