import pandas as pd
import pytest

from src.build_dataset import flatten_payload
from src.fetch_neows import date_windows
from src.splits import assert_no_group_overlap
from src.features import feature_columns


def test_date_windows_are_at_most_seven_days():
    from datetime import date
    windows = list(date_windows(date(2024, 1, 1), date(2024, 1, 17)))
    assert windows == [(date(2024, 1, 1), date(2024, 1, 7)),
                       (date(2024, 1, 8), date(2024, 1, 14)),
                       (date(2024, 1, 15), date(2024, 1, 17))]


def test_flatten_extracts_one_row_per_approach_and_casts_strings():
    payload = {"near_earth_objects": {"2024-01-01": [{
        "id": "1", "neo_reference_id": "42", "name": "Test", "absolute_magnitude_h": "20.1",
        "is_potentially_hazardous_asteroid": True, "estimated_diameter": {"kilometers": {
            "estimated_diameter_min": "0.1", "estimated_diameter_max": "0.2"}},
        "close_approach_data": [{"close_approach_date": "2024-01-01", "relative_velocity": {"kilometers_per_second": "3"},
                                 "miss_distance": {"astronomical": "0.1", "lunar": "39", "kilometers": "100"}, "orbiting_body": "Earth"}]
    }]}}
    rows = flatten_payload(payload)
    assert len(rows) == 1 and rows[0]["absolute_magnitude_h"] == 20.1
    assert rows[0]["relative_velocity_km_s"] == 3


def test_group_split_assertion_rejects_overlap():
    train = pd.DataFrame({"neo_reference_id": ["1", "2"]})
    test = pd.DataFrame({"neo_reference_id": ["2", "3"]})
    with pytest.raises(AssertionError):
        assert_no_group_overlap(train, test)


def test_group_split_assertion_allows_disjoint_groups():
    assert_no_group_overlap(pd.DataFrame({"neo_reference_id": ["1"]}),
                            pd.DataFrame({"neo_reference_id": ["2"]}))


def test_hard_mode_excludes_all_magnitude_and_diameter_columns():
    frame = pd.DataFrame({"is_potentially_hazardous_asteroid": [0, 1], "neo_reference_id": ["1", "2"],
                          "absolute_magnitude_h": [20, 21], "diameter_min_km": [1, 2],
                          "diameter_max_km": [2, 3], "diameter_min_m": [1000, 2000],
                          "diameter_max_m": [2000, 3000], "relative_velocity_km_s": [3, 4],
                          "miss_distance_km": [100, 200]})
    columns = feature_columns(frame, "C")
    assert not any("diameter" in name or name == "absolute_magnitude_h" for name in columns)
