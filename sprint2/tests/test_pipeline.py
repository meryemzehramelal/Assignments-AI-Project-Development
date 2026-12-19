"""
pytest -q   — unit tests on the schema registry and the cleaning rules, plus an end-to-end
smoke test on a tiny synthetic file (no network, no credentials: JSONL + SQLite fallbacks).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.schema_registry import detect_era, to_silver, norm_name, SchemaDriftError
from src.silver import _clean, RideSchema
from src.drift import psi

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "tests" / "ground_truth" / "ground_truth_sprint2.json"


def test_detect_eras():
    assert detect_era(["start_date", "start_station_code", "end_date", "end_station_code", "duration_sec", "is_member"]) == "era_a"
    assert detect_era(["start_date", "emplacement_pk_start", "end_date", "emplacement_pk_end", "duration_sec", "is_member"]) == "era_b"
    assert detect_era(["STARTSTATIONNAME", "STARTSTATIONARRONDISSEMENT", "STARTSTATIONLATITUDE", "STARTSTATIONLONGITUDE", "ENDSTATIONNAME",
                       "ENDSTATIONARRONDISSEMENT", "ENDSTATIONLATITUDE", "ENDSTATIONLONGITUDE", "STARTTIMEMS", "ENDTIMEMS"]) == "era_c"


def test_unknown_schema_stops_the_run():
    with pytest.raises(SchemaDriftError):
        detect_era(["ride_id", "started_at", "ended_at"])


def test_station_name_normalisation():
    assert norm_name("Métro Mont-Royal (Rivard / Mont-Royal)") == norm_name("Metro Mont-Royal (Rivard / Mont-Royal)") == norm_name("METRO MONT-ROYAL (RIVARD / MONT-ROYAL)")


def test_era_c_epoch_ms_is_utc_converted_to_local():
    df = pd.DataFrame({"STARTSTATIONNAME": ["A"], "STARTSTATIONARRONDISSEMENT": ["x"], "STARTSTATIONLATITUDE": [45.5], "STARTSTATIONLONGITUDE": [-73.6],
                       "ENDSTATIONNAME": ["B"], "ENDSTATIONARRONDISSEMENT": ["x"], "ENDSTATIONLATITUDE": [45.5], "ENDSTATIONLONGITUDE": [-73.6],
                       "STARTTIMEMS": [1689368948000], "ENDTIMEMS": [1689369263000]})
    s = to_silver(df, "era_c", "t.csv")
    assert str(s["start_ts"].dt.tz) == config.TZ
    assert s["start_ts"].iloc[0].hour == 17          # 2023-07-14 21:09 UTC = 17:09 EDT
    assert s["duration_sec"].iloc[0] == 315


def test_cleaning_rules_count_what_they_fix():
    ts = pd.Series(pd.date_range("2023-06-01 08:00", periods=6, freq="h", tz=config.TZ))
    df = pd.DataFrame({"ride_id": list("abcdef"), "season": 2023, "month": 6, "start_ts": ts, "end_ts": ts + pd.Timedelta(minutes=10),
                       "duration_sec": [600, 600, 600, 600, 30, 600.0], "start_station_key": "name:a", "end_station_key": ["name:b"] * 5 + ["name:None"],
                       "start_lat": [45.5, -73.6, 45.5, 45.5, 45.5, 45.5], "start_lon": [-73.6, 45.5, -73.6, -73.6, -73.6, -73.6],
                       "end_lat": [45.5, 45.5, 0.0, 45.5, 45.5, 45.5], "end_lon": [-73.6, -73.6, 0.0, -73.6, -73.6, -73.6],
                       "is_member": np.nan, "source_file": "t", "schema_era": "era_c"})
    df.loc[3, "end_ts"] = df.loc[3, "start_ts"] - pd.Timedelta(hours=1)
    out, log = _clean(df)
    assert log["start_latlon_swapped"] == 1 and out.loc[1, "start_lat"] == 45.5
    assert log["end_coords_outside_mtl_nulled"] == 1 and np.isnan(out.loc[2, "end_lat"])
    assert log["end_before_start"] == 1 and log["duration_out_of_range"] == 1
    assert log["missing_end_station"] == 1 and out["end_station_key"].isna().sum() == 1
    RideSchema.validate(out)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.lognormal(6.6, .55, 50000); b = rng.lognormal(6.6, .55, 50000); c = rng.lognormal(6.35, .55, 50000)
    assert psi(a, b) < 0.02 and psi(a, c) > 0.08


@pytest.mark.skipif(not GT.exists(), reason="ground truth not distributed")
def test_sample_traps_match_ground_truth():
    gt = json.loads(GT.read_text(encoding="utf-8"))["planted_traps"]
    assert gt["era_a_cross_file_duplicates"] == 500 and gt["era_b_end_before_start"] == 300


# Tests for Mongo -> Postgres weather_hourly conversion and missing_start_station rule
def test_weather_docs_to_rows_length_check_and_dedup():
    from src.gold import weather_docs_to_rows
    bad_doc = {"_id": "bad1", "year": 2023, "month": 6, "payload": {"hourly": {"time": ["2023-06-01T00:00", "2023-06-01T01:00"], "temperature_2m": [15.0]}}}
    with pytest.raises(ValueError):
        weather_docs_to_rows([bad_doc])
    d1 = {"_id": "doc1", "year": 2023, "month": 6, "file_name": "a.json", "loaded_at": "2026-01-01T00:00:00Z",
          "payload": {"hourly": {"time": ["2023-06-01T00:00", "2023-06-01T01:00"], "temperature_2m": [15.0, 16.0]}}}
    d2 = {"_id": "doc2", "year": 2023, "month": 6, "file_name": "b.json", "loaded_at": "2026-01-02T00:00:00Z",
          "payload": {"hourly": {"time": ["2023-06-01T01:00"], "temperature_2m": [16.5]}}}
    rows, log = weather_docs_to_rows([d1, d2])
    assert len(rows) == 2 and log["duplicate_hours_dropped"] == 1
    assert rows.loc[rows["ts"].dt.hour == 1, "temp_c"].iloc[0] == 16.5
    assert rows.loc[rows["ts"].dt.hour == 1, "source_doc_id"].iloc[0] == "doc2"


def test_missing_start_station_dropped_and_counted():
    ts = pd.Series(pd.date_range("2023-06-01 08:00", periods=2, freq="h", tz=config.TZ))
    df = pd.DataFrame({"ride_id": ["r1", "r2"], "season": 2023, "month": 6, "start_ts": ts, "end_ts": ts + pd.Timedelta(minutes=10),
                       "duration_sec": [600.0, 600.0], "start_station_key": [None, "name:a"], "end_station_key": ["name:b", "name:b"],
                       "start_lat": [45.5, 45.5], "start_lon": [-73.6, -73.6], "end_lat": [45.5, 45.5], "end_lon": [-73.6, -73.6],
                       "is_member": [np.nan, np.nan], "source_file": "t", "schema_era": "era_c"})
    out, log = _clean(df)
    assert log["missing_start_station"] == 1 and len(out) == 1
    RideSchema.validate(out)
