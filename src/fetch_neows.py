"""Download NASA NeoWs feed windows with resumable on-disk caching."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import time
from pathlib import Path
from typing import Iterator

import requests

BASE_URL = "https://api.nasa.gov/neo/rest/v1/feed"


def date_windows(start: dt.date, end: dt.date) -> Iterator[tuple[dt.date, dt.date]]:
    """Yield inclusive windows of at most seven days."""
    if end < start:
        raise ValueError("end date must be on or after start date")
    cursor = start
    while cursor <= end:
        window_end = min(cursor + dt.timedelta(days=6), end)
        yield cursor, window_end
        cursor = window_end + dt.timedelta(days=1)


def fetch_window(start: dt.date, end: dt.date, cache_dir: Path, api_key: str,
                 session: requests.Session | None = None, polite_sleep: float = 1.0,
                 max_retries: int = 6) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"feed_{start.isoformat()}_{end.isoformat()}.json"
    if path.exists():
        # Validate cached JSON so partial/corrupt files can be recovered.
        try:
            with path.open(encoding="utf-8") as stream:
                cached = json.load(stream)
            if "near_earth_objects" in cached:
                return path
        except (OSError, json.JSONDecodeError):
            pass
        path.unlink(missing_ok=True)

    client = session or requests.Session()
    params = {"start_date": start.isoformat(), "end_date": end.isoformat(), "api_key": api_key}
    for attempt in range(max_retries + 1):
        try:
            response = client.get(BASE_URL, params=params, timeout=60)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == max_retries:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else min(60.0, 2 ** attempt + random.random())
                time.sleep(delay)
                continue
            response.raise_for_status()
            payload = response.json()
            if "near_earth_objects" not in payload:
                raise ValueError("NeoWs response is missing near_earth_objects")
            temp_path = path.with_suffix(".json.tmp")
            with temp_path.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream)
            temp_path.replace(path)
            if polite_sleep:
                time.sleep(polite_sleep)
            return path
        except (requests.RequestException, ValueError):
            if attempt == max_retries:
                raise
            time.sleep(min(60.0, 2 ** attempt + random.random()))
    raise RuntimeError("unreachable retry state")


def fetch_range(start: dt.date, end: dt.date, cache_dir: Path,
                api_key: str | None = None, polite_sleep: float = 1.0) -> list[Path]:
    key = api_key or os.environ.get("NASA_API_KEY")
    if not key:
        raise RuntimeError("Set NASA_API_KEY in the environment (never pass it on the command line).")
    return [fetch_window(a, b, cache_dir, key, polite_sleep=polite_sleep)
            for a, b in date_windows(start, end)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=dt.date.fromisoformat)
    parser.add_argument("--end", required=True, type=dt.date.fromisoformat)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--sleep", type=float, default=1.0, help="Polite delay after each successful request")
    args = parser.parse_args()
    for path in fetch_range(args.start, args.end, args.cache_dir, polite_sleep=args.sleep):
        print(path)


if __name__ == "__main__":
    main()
