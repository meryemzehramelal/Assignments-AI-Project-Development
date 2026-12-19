"""
gold.py — silver → gold marts in PostgreSQL (Neon) or SQLite fallback.

Marts (one row per …):
  gold.daily_rides      date            rides, median/mean duration, member share (NULL when the era has no flag),
                                        weather of the day (mean temp, total precip), weekday flag
  gold.hourly_profile   season × hour   share of rides starting at that hour
  gold.station_day      station × date  departures, arrivals (keyed by code: or name: key)
  gold.weather_daily    date            mean/min/max temp, precipitation, rainy-day flag
  ops.schema_registry   file            era, columns, rows in/out (from the manifest)
  ops.dq_results        run × file      cleaning log + warnings
  ops.pipeline_runs     step            status log (mirror of Mongo pipeline_runs)
  gold.weather_hourly   hour            Mongo weather_raw documents -> one typed row per hour (roadmap step 6)

Loading is idempotent: every load deletes the partition (season/month) it is about to write.
"""
from __future__ import annotations

import json

import pandas as pd
from sqlalchemy import text

from . import config
from .silver import read_silver_rides, read_silver_weather
from .storage import gold_engine, qualify, bronze_db
from . import storage
from .bronze import log_run


MANIFEST_COLS = ["sha256", "file_name", "path", "kind", "size_bytes", "columns", "schema_era", "registered_at", "processed",
                 "rows_in", "rows_out", "processed_at", "season", "url", "members", "fetched_at", "source_doc_id"]


DQ_COLS = ["stage", "file", "schema_era", "rows_in", "rows_out", "cleaning_log", "warnings", "partitions", "year", "month",
           "partition", "seasons", "cross_file_duplicates_dropped", "note", "source_doc_id"]


def _delete_insert(df: pd.DataFrame, table: str, key_cols: list[str]) -> int:
    """Delete rows whose key values appear in df, then append df. Works on Postgres and SQLite."""
    eng = gold_engine(); t = qualify(table)
    if df.empty:
        return 0
    with eng.begin() as con:
        try:
            keys = df[key_cols].drop_duplicates()
            for _, row in keys.iterrows():
                cond = " AND ".join(f"{c} = :{c}" for c in key_cols)
                con.execute(text(f"DELETE FROM {t} WHERE {cond}"), {c: (row[c].item() if hasattr(row[c], 'item') else row[c]) for c in key_cols})
        except Exception:  # table may not exist yet on SQLite
            pass
    # rows per INSERT bounded by the bind-parameter limit (SQLite 32 766, Postgres 65 535)
    chunk = max(1, 30_000 // max(1, len(df.columns)))
    df.to_sql(t.split(".")[-1], eng, schema=(None if "." not in t else t.split(".")[0]), if_exists="append", index=False, method="multi", chunksize=chunk)
    return len(df)


def build_daily_rides(rides: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    r = rides.copy(); r["date"] = r["start_ts"].dt.tz_convert(config.TZ).dt.date
    g = r.groupby("date").agg(rides=("ride_id", "count"), mean_duration_min=("duration_sec", lambda s: s.mean() / 60),
                              median_duration_min=("duration_sec", lambda s: s.median() / 60),
                              member_share=("is_member", "mean"), schema_era=("schema_era", "first")).reset_index()
    g["date"] = pd.to_datetime(g["date"]); g["season"] = g["date"].dt.year; g["month"] = g["date"].dt.month
    g["is_weekend"] = g["date"].dt.weekday >= 5
    if not weather.empty:
        w = weather.copy(); w["date"] = w["ts"].dt.tz_convert(config.TZ).dt.normalize().dt.tz_localize(None)
        wd = w.groupby("date").agg(temp_mean_c=("temp_c", "mean"), temp_max_c=("temp_c", "max"), precip_mm=("precip_mm", "sum")).reset_index()
        g = g.merge(wd, on="date", how="left")
    else:
        g["temp_mean_c"] = g["temp_max_c"] = g["precip_mm"] = None
    return g[["date", "season", "month", "is_weekend", "rides", "mean_duration_min", "median_duration_min", "member_share", "temp_mean_c", "temp_max_c", "precip_mm", "schema_era"]]


def build_hourly_profile(rides: pd.DataFrame) -> pd.DataFrame:
    r = rides.copy(); r["hour"] = r["start_ts"].dt.tz_convert(config.TZ).dt.hour; r["season"] = r["season"].astype(int)
    g = r.groupby(["season", "hour"]).size().rename("rides").reset_index()
    g["share"] = g["rides"] / g.groupby("season")["rides"].transform("sum")
    return g


def build_station_day(rides: pd.DataFrame) -> pd.DataFrame:
    r = rides.copy(); r["date"] = pd.to_datetime(r["start_ts"].dt.tz_convert(config.TZ).dt.date)
    dep = r.groupby(["date", "start_station_key"]).size().rename("departures").reset_index().rename(columns={"start_station_key": "station_key"})
    arr = r.dropna(subset=["end_station_key"]).groupby(["date", "end_station_key"]).size().rename("arrivals").reset_index().rename(columns={"end_station_key": "station_key"})
    g = dep.merge(arr, on=["date", "station_key"], how="outer").fillna({"departures": 0, "arrivals": 0})
    g["season"] = g["date"].dt.year; g["month"] = g["date"].dt.month
    return g[["date", "season", "month", "station_key", "departures", "arrivals"]]


def build_weather_daily(weather: pd.DataFrame) -> pd.DataFrame:
    if weather.empty:
        return pd.DataFrame()
    w = weather.copy(); w["date"] = w["ts"].dt.tz_convert(config.TZ).dt.normalize().dt.tz_localize(None)
    g = w.groupby("date").agg(temp_mean_c=("temp_c", "mean"), temp_min_c=("temp_c", "min"), temp_max_c=("temp_c", "max"),
                              precip_mm=("precip_mm", "sum"), snow_cm=("snow_cm", "sum"), wind_max_kmh=("wind_kmh", "max"),
                              hours_observed=("temp_c", "count")).reset_index()
    g["rainy_day"] = g["precip_mm"] >= 1.0; g["season"] = g["date"].dt.year; g["month"] = g["date"].dt.month
    return g


def load_gold(seasons: list[int] | None = None) -> dict:
    rides = read_silver_rides(seasons); weather = read_silver_weather()
    if rides.empty:
        raise RuntimeError("no silver rides to load")
    counts = {}
    daily = build_daily_rides(rides, weather); counts["gold.daily_rides"] = _delete_insert(daily, "gold.daily_rides", ["season", "month"])
    hp = build_hourly_profile(rides); counts["gold.hourly_profile"] = _delete_insert(hp, "gold.hourly_profile", ["season"])
    sd = build_station_day(rides); counts["gold.station_day"] = _delete_insert(sd, "gold.station_day", ["season", "month"])
    wd = build_weather_daily(weather)
    if not wd.empty:
        counts["gold.weather_daily"] = _delete_insert(wd, "gold.weather_daily", ["season", "month"])
    # ops tables from the bronze store
    man = pd.DataFrame(bronze_db()["file_manifest"].find({}))
    if not man.empty:
        # project the documents onto the fixed columns of ops.schema_registry: manifest documents
        # have optional fields (zip downloads carry url/members, CSVs carry columns/era) -> missing = NULL,
        # lists -> JSON text. Without this, a new optional field in Mongo would break the Postgres load.
        man["source_doc_id"] = man["_id"].astype(str) if "_id" in man.columns else None
        for c in MANIFEST_COLS:
            if c not in man.columns: man[c] = None
        man = man[MANIFEST_COLS].copy()
        for c in ("columns", "members"):
            man[c] = man[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else None)
        for c in ("size_bytes", "rows_in", "rows_out", "season"):
            man[c] = pd.to_numeric(man[c], errors="coerce")
        eng = gold_engine()
        with eng.begin() as con:
            try: con.execute(text(f"DELETE FROM {qualify('ops.schema_registry')}"))
            except Exception: pass
        man.to_sql("schema_registry", eng, schema=None if storage.IS_SQLITE else "ops", if_exists="append", index=False) if not storage.IS_SQLITE else man.to_sql("ops_schema_registry", eng, if_exists="append", index=False)
        counts["ops.schema_registry"] = len(man)
    dq = pd.DataFrame(bronze_db()["dq_results"].find({}))
    if not dq.empty:
        # same projection rule as the manifest: fixed columns, missing -> NULL, nested -> JSON text
        dq["source_doc_id"] = dq["_id"].astype(str) if "_id" in dq.columns else None
        for c in DQ_COLS:
            if c not in dq.columns: dq[c] = None
        dq = dq[DQ_COLS].copy()
        for c in ("cleaning_log", "warnings", "partitions", "seasons"):
            dq[c] = dq[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
        for c in ("rows_in", "rows_out", "year", "month", "cross_file_duplicates_dropped"):
            dq[c] = pd.to_numeric(dq[c], errors="coerce")
        eng = gold_engine()
        with eng.begin() as con:
            try: con.execute(text(f"DELETE FROM {qualify('ops.dq_results')}"))
            except Exception: pass
        (dq.to_sql("dq_results", eng, schema="ops", if_exists="append", index=False) if not storage.IS_SQLITE else dq.to_sql("ops_dq_results", eng, if_exists="append", index=False))
        counts["ops.dq_results"] = len(dq)
    # MongoDB documents -> PostgreSQL rows (roadmap step 6)
    counts["gold.weather_hourly"] = load_weather_hourly()
    counts["ops.pipeline_runs"] = load_pipeline_runs()
    log_run("gold.load", "ok", **counts)
    return counts


# ----------------------------------------------------------------------------------------------
# Mongo documents -> Postgres rows.
# Procedure (roadmap "MongoDB -> PostgreSQL" tab): grain -> fields -> flatten -> explode arrays
# -> type -> key -> provenance.
WEATHER_FIELDS = {"temperature_2m": "temp_c", "precipitation": "precip_mm", "rain": "rain_mm",
                  "snowfall": "snow_cm", "wind_speed_10m": "wind_kmh", "relative_humidity_2m": "humidity_pct"}


def weather_docs_to_rows(docs: list[dict]) -> tuple[pd.DataFrame, dict]:
    """weather_raw documents (parallel arrays) -> one row per hour, keyed by ts.

    Grain: one hour. Arrays are zipped only after checking they all have the same length as
    `time` (a missing value would otherwise shift every later hour silently)."""
    frames, log = [], {"documents": len(docs), "length_mismatch_docs": 0, "dst_ambiguous_dropped": 0, "duplicate_hours_dropped": 0}
    for d in docs:
        h = (d.get("payload") or {}).get("hourly") or {}
        times = h.get("time") or []
        bad = [k for k in WEATHER_FIELDS if k in h and len(h[k]) != len(times)]
        if bad:
            log["length_mismatch_docs"] += 1
            raise ValueError(f"weather_raw {d.get('year')}-{d.get('month')}: arrays {bad} do not match len(time)={len(times)}")
        f = pd.DataFrame({"ts": pd.to_datetime(times)})
        for src, dst in WEATHER_FIELDS.items():
            f[dst] = pd.to_numeric(pd.Series(h.get(src, [None] * len(times))), errors="coerce")
        f["source_doc_id"] = str(d.get("_id")); f["source_file"] = d.get("file_name"); f["doc_loaded_at"] = d.get("loaded_at")
        frames.append(f)
    if not frames:
        return pd.DataFrame(), log
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = df["ts"].dt.tz_localize(config.TZ, ambiguous="NaT", nonexistent="shift_forward")
    log["dst_ambiguous_dropped"] = int(df["ts"].isna().sum()); df = df[df["ts"].notna()]
    # re-fetch overlaps: same hour in two documents -> keep the most recently loaded document
    df = df.sort_values(["ts", "doc_loaded_at"])
    dup = df.duplicated("ts", keep="last"); log["duplicate_hours_dropped"] = int(dup.sum()); df = df[~dup]
    df["year"] = df["ts"].dt.year.astype(int); df["month"] = df["ts"].dt.month.astype(int)
    df["loaded_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    cols = ["ts", "year", "month", *WEATHER_FIELDS.values(), "source_doc_id", "source_file", "loaded_at"]
    return df[cols].reset_index(drop=True), log


def load_weather_hourly() -> int:
    docs = list(bronze_db()["weather_raw"].find({}))
    rows, log = weather_docs_to_rows(docs)
    bronze_db()["dq_results"].insert_one({"stage": "gold_weather_hourly", "cleaning_log": log, "rows_out": len(rows)})
    return _delete_insert(rows, "gold.weather_hourly", ["year", "month"]) if not rows.empty else 0


def load_pipeline_runs() -> int:
    """pipeline_runs documents -> ops.pipeline_runs (flat columns + the rest kept as JSON text)."""
    docs = list(bronze_db()["pipeline_runs"].find({}))
    if not docs:
        return 0
    core = ("_id", "step", "status", "at", "error")
    df = pd.DataFrame([{"run_doc_id": str(d.get("_id")), "step": d.get("step"), "status": d.get("status"), "at": d.get("at"),
                        "error": d.get("error"), "details": json.dumps({k: v for k, v in d.items() if k not in core}, default=str)}
                       for d in docs])
    eng = gold_engine(); t = qualify("ops.pipeline_runs")
    with eng.begin() as con:
        try: con.execute(text(f"DELETE FROM {t}"))
        except Exception: pass
    df.to_sql(t.split(".")[-1], eng, schema=(None if "." not in t else t.split(".")[0]), if_exists="append", index=False)
    return len(df)
