"""Feature definitions that make NASA label leakage explicit."""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL = "is_potentially_hazardous_asteroid"
MOID_COLUMNS = ["minimum_orbit_intersection_au", "moid_au"]
H_COLUMNS = ["absolute_magnitude_h", "diameter_min_km", "diameter_max_km", "diameter_min_m", "diameter_max_m",
             "diameter_midpoint_km", "diameter_min_max_ratio", "kinetic_energy_proxy"]
ORBIT_COLUMNS = ["eccentricity", "semi_major_axis_au", "inclination_deg", "perihelion_distance_au", "orbital_period_days"]
GEOMETRY_COLUMNS = ["relative_velocity_km_s", "relative_velocity_km_h", "miss_distance_au", "miss_distance_lunar", "miss_distance_km", "log_miss_distance_km", "is_sentry_object"]


def engineer(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    for col in data.columns:
        if col not in ("neo_reference_id", "name", "close_approach_date", "orbiting_body"):
            data[col] = pd.to_numeric(data[col], errors="coerce")
    lo, hi = data.get("diameter_min_km", np.nan), data.get("diameter_max_km", np.nan)
    data["diameter_midpoint_km"] = (lo + hi) / 2
    data["diameter_min_max_ratio"] = lo / hi.replace(0, np.nan) if isinstance(hi, pd.Series) else np.nan
    if "miss_distance_km" in data:
        data["log_miss_distance_km"] = np.log1p(data["miss_distance_km"].clip(lower=0))
    if "diameter_midpoint_km" in data and "relative_velocity_km_s" in data:
        data["kinetic_energy_proxy"] = data["diameter_midpoint_km"].clip(lower=0) ** 3 * data["relative_velocity_km_s"].clip(lower=0) ** 2
    return data


def feature_columns(frame: pd.DataFrame, mode: str) -> list[str]:
    data = engineer(frame)
    forbidden = {LABEL, "id", "neo_reference_id", "name", "close_approach_date", "orbiting_body"}
    candidates = [c for c in data.columns if c not in forbidden and pd.api.types.is_numeric_dtype(data[c])
                  and data[c].notna().any()]
    if mode == "A":
        keep = set(candidates)
    elif mode == "B":
        keep = set(candidates) - set(MOID_COLUMNS)
    elif mode == "C":
        keep = set(candidates) - set(MOID_COLUMNS) - set(H_COLUMNS)
    else:
        raise ValueError("mode must be A, B, or C")
    return [c for c in candidates if c in keep]
