"""Flatten cached NeoWs feed responses into one row per close approach."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _number(value: Any) -> float:
    try:
        return float(value) if value not in (None, "") else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def flatten_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for approaches in payload.get("near_earth_objects", {}).values():
        for neo in approaches:
            diam = neo.get("estimated_diameter", {}).get("kilometers", {})
            meters = neo.get("estimated_diameter", {}).get("meters", {})
            orbit = neo.get("orbital_data", {}) or {}
            for approach in neo.get("close_approach_data", []) or [{}]:
                velocity = approach.get("relative_velocity", {})
                miss = approach.get("miss_distance", {})
                rows.append({
                    "id": neo.get("id"), "neo_reference_id": str(neo.get("neo_reference_id", neo.get("id", ""))),
                    "name": neo.get("name"), "is_potentially_hazardous_asteroid": neo.get("is_potentially_hazardous_asteroid"),
                    "is_sentry_object": neo.get("is_sentry_object"), "absolute_magnitude_h": _number(neo.get("absolute_magnitude_h")),
                    "diameter_min_km": _number(diam.get("estimated_diameter_min")), "diameter_max_km": _number(diam.get("estimated_diameter_max")),
                    "diameter_min_m": _number(meters.get("estimated_diameter_min")), "diameter_max_m": _number(meters.get("estimated_diameter_max")),
                    "close_approach_date": approach.get("close_approach_date"),
                    "relative_velocity_km_s": _number(velocity.get("kilometers_per_second")), "relative_velocity_km_h": _number(velocity.get("kilometers_per_hour")),
                    "miss_distance_au": _number(miss.get("astronomical")), "miss_distance_lunar": _number(miss.get("lunar")),
                    "miss_distance_km": _number(miss.get("kilometers")), "orbiting_body": approach.get("orbiting_body"),
                    "minimum_orbit_intersection_au": _number(orbit.get("minimum_orbit_intersection")),
                    "eccentricity": _number(orbit.get("eccentricity")),
                    "semi_major_axis_au": _number(orbit.get("semi_major_axis")),
                    "inclination_deg": _number(orbit.get("inclination")),
                    "perihelion_distance_au": _number(orbit.get("perihelion_distance")),
                    "orbital_period_days": _number(orbit.get("orbital_period")),
                })
    return rows


def build(raw_dir: Path, output: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(raw_dir.glob("feed_*.json")):
        with path.open(encoding="utf-8") as stream:
            rows.extend(flatten_payload(json.load(stream)))
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["close_approach_date"] = pd.to_datetime(frame["close_approach_date"], errors="coerce")
        frame = frame.drop_duplicates(["neo_reference_id", "close_approach_date"]).reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(output, index=False)
    except ImportError as exc:
        raise RuntimeError("Parquet output requires pyarrow (install requirements.txt).") from exc
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/neos.parquet"))
    args = parser.parse_args()
    frame = build(args.raw_dir, args.output)
    print(f"Wrote {len(frame):,} close-approach rows to {args.output}")


if __name__ == "__main__":
    main()
