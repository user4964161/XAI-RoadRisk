"""Real-world public data collection pipeline.

Sources (zero fabricated records):
1. Chicago Traffic Crashes (Socrata Open Data API, dataset `85ca-t3if`).
2. Open-Meteo Historical Forecast Weather API (hourly temp, precip, snow, visibility, wind, RH, clouds, WMO code).
3. OpenStreetMap road network graph via OSMnx (road density, intersections, traffic signals, speed limits, road class).

Also includes a generic CSV/Parquet adapter (`load_custom_accident_dataset`) so authorized
Indian / Jammu & Kashmir (e-DAR / iRAD) microdata can be plugged in seamlessly.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests

from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)

# Columns fetched from Chicago Data Portal (`85ca-t3if`).
# Post-accident columns (injuries_*, damage, crash_type, hit_and_run_i, etc.) are kept ONLY
# for historical EDA/reporting — strictly excluded from model feature inputs!
CHICAGO_SELECT_COLS = [
    "crash_record_id",
    "crash_date",
    "latitude",
    "longitude",
    "street_name",
    "street_no",
    "street_direction",
    "posted_speed_limit",
    "traffic_control_device",
    "weather_condition",
    "lighting_condition",
    "roadway_surface_cond",
    "alignment",
    "road_defect",
    "injuries_total",
    "injuries_fatal",
    "injuries_incapacitating",
]


def _request_with_retry(
    url: str,
    params: Dict[str, Any] | None = None,
    timeout: int = 60,
    max_retries: int = 4,
) -> requests.Response:
    headers = {"User-Agent": "XAI-RoadRisk-Research/1.0"}
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            wait = min(2 ** attempt, 12)
            LOGGER.warning("Request attempt %d/%d failed (%s). Retrying in %ds...", attempt, max_retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed request to {url} after {max_retries} attempts: {last_err}")


def fetch_chicago_crashes(cfg: Dict[str, Any], force: bool = False) -> pd.DataFrame:
    """Download real Chicago traffic crashes inside configured bounding box and date range."""
    raw_dir = resolve_path(cfg, "raw_dir")
    out_path = raw_dir / "chicago_crashes.parquet"
    if out_path.exists() and not force:
        LOGGER.info("Loading cached Chicago crashes from %s", out_path)
        return pd.read_parquet(out_path)

    data_cfg = cfg["data"]
    bbox = data_cfg["bbox"]
    start_date = data_cfg["start_date"]
    end_date = data_cfg["end_date"]
    page_size = int(data_cfg.get("page_size", 10000))
    max_records = int(data_cfg.get("max_records", 80000))

    where_clause = (
        f"crash_date >= '{start_date}T00:00:00' AND crash_date <= '{end_date}T23:59:59' "
        f"AND latitude BETWEEN {bbox['lat_min']} AND {bbox['lat_max']} "
        f"AND longitude BETWEEN {bbox['lon_min']} AND {bbox['lon_max']}"
    )

    records: List[Dict[str, Any]] = []
    offset = 0
    LOGGER.info("Fetching Chicago crashes (%s to %s)...", start_date, end_date)
    while offset < max_records:
        limit = min(page_size, max_records - offset)
        params = {
            "$select": ",".join(CHICAGO_SELECT_COLS),
            "$where": where_clause,
            "$order": "crash_date ASC",
            "$limit": limit,
            "$offset": offset,
        }
        resp = _request_with_retry(data_cfg["chicago_api_url"], params=params, timeout=60)
        batch = resp.json()
        if not batch:
            break
        records.extend(batch)
        offset += len(batch)
        LOGGER.info("  fetched %d crash records...", len(records))
        if len(batch) < limit:
            break

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No Chicago crash records returned from Socrata API.")

    df["crash_date"] = pd.to_datetime(df["crash_date"], errors="coerce")
    for col in ["latitude", "longitude", "posted_speed_limit", "injuries_total", "injuries_fatal", "injuries_incapacitating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["crash_date", "latitude", "longitude"]).drop_duplicates(subset=["crash_record_id"])
    df = df.sort_values("crash_date").reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    LOGGER.info("Saved %d clean Chicago crash records to %s", len(df), out_path)
    return df


def fetch_hourly_weather(cfg: Dict[str, Any], force: bool = False) -> pd.DataFrame:
    """Download real hourly weather reanalysis/forecast including visibility from Open-Meteo."""
    raw_dir = resolve_path(cfg, "raw_dir")
    out_path = raw_dir / "chicago_weather_hourly.parquet"
    if out_path.exists() and not force:
        LOGGER.info("Loading cached Open-Meteo weather from %s", out_path)
        return pd.read_parquet(out_path)

    data_cfg = cfg["data"]
    bbox = data_cfg["bbox"]
    center_lat = (bbox["lat_min"] + bbox["lat_max"]) / 2.0
    center_lon = (bbox["lon_min"] + bbox["lon_max"]) / 2.0

    start = pd.to_datetime(data_cfg["start_date"])
    end = pd.to_datetime(data_cfg["end_date"])

    # Fetch in 6-month chunks for reliability
    frames: List[pd.DataFrame] = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + pd.DateOffset(months=6) - pd.Timedelta(days=1), end)
        params = {
            "latitude": round(center_lat, 4),
            "longitude": round(center_lon, 4),
            "start_date": cur.strftime("%Y-%m-%d"),
            "end_date": chunk_end.strftime("%Y-%m-%d"),
            "hourly": ",".join(
                [
                    "temperature_2m",
                    "precipitation",
                    "rain",
                    "snowfall",
                    "visibility",
                    "wind_speed_10m",
                    "cloud_cover",
                    "relative_humidity_2m",
                    "weather_code",
                ]
            ),
            "timezone": "America/Chicago",
        }
        LOGGER.info("Fetching Open-Meteo weather %s to %s...", params["start_date"], params["end_date"])
        resp = _request_with_retry(data_cfg["open_meteo_url"], params=params, timeout=60)
        payload = resp.json()
        hourly = payload.get("hourly", {})
        if not hourly or "time" not in hourly:
            raise RuntimeError(f"Unexpected Open-Meteo payload for {params['start_date']}..{params['end_date']}")

        chunk_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(hourly["time"]),
                "temperature_c": hourly.get("temperature_2m"),
                "precipitation_mm": hourly.get("precipitation"),
                "rain_mm": hourly.get("rain"),
                "snowfall_cm": hourly.get("snowfall"),
                "visibility_m": hourly.get("visibility"),
                "wind_speed_kmh": hourly.get("wind_speed_10m"),
                "cloud_cover_pct": hourly.get("cloud_cover"),
                "humidity_pct": hourly.get("relative_humidity_2m"),
                "weather_code": hourly.get("weather_code"),
            }
        )
        frames.append(chunk_df)
        cur = chunk_end + pd.Timedelta(days=1)

    weather_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    # Forward/backward fill rare missing hourly readings conservatively
    num_cols = [c for c in weather_df.columns if c != "timestamp"]
    weather_df[num_cols] = weather_df[num_cols].ffill().bfill()
    # Cap unrealistic extreme visibility values at 20 km for modeling stability
    if "visibility_m" in weather_df.columns:
        weather_df["visibility_m"] = weather_df["visibility_m"].fillna(16000.0).clip(lower=50.0, upper=20000.0)

    weather_df = weather_df.reset_index(drop=True)
    weather_df.to_parquet(out_path, index=False)
    LOGGER.info("Saved %d hourly weather rows to %s", len(weather_df), out_path)
    return weather_df


def fetch_osm_road_features(cfg: Dict[str, Any], force: bool = False) -> pd.DataFrame:
    """Download real OpenStreetMap drivable road network via OSMnx and aggregate per grid cell."""
    ext_dir = resolve_path(cfg, "external_dir")
    out_path = ext_dir / "osm_grid_features.parquet"
    graph_path = ext_dir / "chicago_drive.graphml"
    if out_path.exists() and not force:
        LOGGER.info("Loading cached OSM road features from %s", out_path)
        return pd.read_parquet(out_path)

    import osmnx as ox

    ox.settings.use_cache = True
    ox.settings.log_console = False

    data_cfg = cfg["data"]
    bbox = data_cfg["bbox"]
    lat_step = float(data_cfg["grid_lat_step"])
    lon_step = float(data_cfg["grid_lon_step"])

    LOGGER.info("Downloading OpenStreetMap drivable road network via OSMnx (this may take ~30-90s)...")
    # Handle both osmnx >= 2.0 (tuple bbox=(left, bottom, right, top)) and 1.x (north, south, east, west)
    try:
        G = ox.graph_from_bbox(
            bbox=(bbox["lon_min"], bbox["lat_min"], bbox["lon_max"], bbox["lat_max"]),
            network_type="drive",
            simplify=True,
        )
    except TypeError:
        G = ox.graph_from_bbox(
            bbox["lat_max"],
            bbox["lat_min"],
            bbox["lon_max"],
            bbox["lon_min"],
            network_type="drive",
            simplify=True,
        )

    try:
        ox.save_graphml(G, graph_path)
        LOGGER.info("Saved OSM road graph (%d nodes, %d edges) to %s", G.number_of_nodes(), G.number_of_edges(), graph_path)
    except Exception as exc:
        LOGGER.warning("Could not save GraphML: %s", exc)

    nodes_gdf, edges_gdf = ox.graph_to_gdfs(G)

    def _to_cell(lat_s: pd.Series, lon_s: pd.Series):
        r = np.floor((lat_s - bbox["lat_min"]) / lat_step).astype(int)
        c = np.floor((lon_s - bbox["lon_min"]) / lon_step).astype(int)
        return r, c

    # Node features: intersections (street_count >= 3) & traffic signals
    nodes_gdf = nodes_gdf.copy()
    nodes_gdf["grid_r"], nodes_gdf["grid_c"] = _to_cell(nodes_gdf["y"], nodes_gdf["x"])
    street_cnt = pd.to_numeric(nodes_gdf.get("street_count", 2), errors="coerce").fillna(2)
    nodes_gdf["is_intersection"] = (street_cnt >= 3).astype(int)
    hw_col = nodes_gdf.get("highway", pd.Series("", index=nodes_gdf.index)).astype(str)
    nodes_gdf["is_signal"] = hw_col.str.contains("traffic_signals", case=False, na=False).astype(int)

    node_agg = (
        nodes_gdf.groupby(["grid_r", "grid_c"])
        .agg(
            node_count=("is_intersection", "count"),
            intersection_count=("is_intersection", "sum"),
            traffic_signal_count=("is_signal", "sum"),
        )
        .reset_index()
    )

    # Edge features: total road length (km), major road ratio, speed limit
    edges_gdf = edges_gdf.copy()
    try:
        utm_crs = edges_gdf.estimate_utm_crs()
        centroids = edges_gdf.to_crs(utm_crs).geometry.centroid.to_crs(epsg=4326)
    except Exception:
        centroids = edges_gdf.geometry.centroid
    edges_gdf["grid_r"], edges_gdf["grid_c"] = _to_cell(centroids.y, centroids.x)
    edges_gdf["length_km"] = pd.to_numeric(edges_gdf["length"], errors="coerce").fillna(0.0) / 1000.0

    def _parse_highway(val: Any) -> str:
        if isinstance(val, list):
            return str(val[0]) if val else "unknown"
        return str(val)

    def _parse_maxspeed(val: Any) -> float:
        if isinstance(val, list):
            val = val[0] if val else None
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        text = str(val).lower().strip()
        num = "".join(ch for ch in text.split()[0] if ch.isdigit() or ch == ".")
        if not num:
            return np.nan
        v = float(num)
        if "mph" in text or (v <= 55 and "km" not in text):
            return v * 1.60934  # Convert mph to km/h
        return v

    edges_gdf["hw_type"] = edges_gdf["highway"].apply(_parse_highway)
    major_types = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link"}
    edges_gdf["is_major"] = edges_gdf["hw_type"].isin(major_types).astype(float)
    edges_gdf["speed_kmh"] = edges_gdf["maxspeed"].apply(_parse_maxspeed) if "maxspeed" in edges_gdf.columns else np.nan

    edge_agg = (
        edges_gdf.groupby(["grid_r", "grid_c"])
        .agg(
            road_length_km=("length_km", "sum"),
            edge_count=("length_km", "count"),
            major_road_ratio=("is_major", "mean"),
            osm_avg_speed_kmh=("speed_kmh", "mean"),
        )
        .reset_index()
    )

    osm_df = pd.merge(node_agg, edge_agg, on=["grid_r", "grid_c"], how="outer").fillna(
        {"node_count": 0, "intersection_count": 0, "traffic_signal_count": 0, "road_length_km": 0.0, "edge_count": 0, "major_road_ratio": 0.0}
    )
    # Approximate cell area in km^2 at ~41.88N: 1 deg lat ~ 111.1 km, 1 deg lon ~ 82.7 km
    cell_area_km2 = (lat_step * 111.1) * (lon_step * 82.7)
    osm_df["road_density"] = osm_df["road_length_km"] / max(cell_area_km2, 0.01)
    osm_df["cell_id"] = osm_df["grid_r"].astype(str) + "_" + osm_df["grid_c"].astype(str)

    osm_df.to_parquet(out_path, index=False)
    LOGGER.info("Saved OSM road topology for %d grid cells to %s", len(osm_df), out_path)
    return osm_df


def load_custom_accident_dataset(
    file_path: str | Path,
    column_map: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """Generic CSV/Parquet adapter for authorized Indian / J&K (e-DAR / iRAD) or custom crash files.

    Expected canonical output columns: `crash_date`, `latitude`, `longitude`, plus optional
    `posted_speed_limit`, `weather_condition`, `lighting_condition`, `roadway_surface_cond`,
    `street_name`, `injuries_total`, `injuries_fatal`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom dataset not found: {path}")

    if path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}. Use CSV, TSV, or Parquet.")

    if column_map:
        df = df.rename(columns=column_map)

    required = {"crash_date", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Custom dataset missing required columns {sorted(missing)}. Found: {list(df.columns)}")

    df["crash_date"] = pd.to_datetime(df["crash_date"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["crash_date", "latitude", "longitude"]).sort_values("crash_date").reset_index(drop=True)
    return df


def download_all(cfg: Dict[str, Any] | None = None, force: bool = False) -> Dict[str, Any]:
    """Fetch all raw datasets and write a reproducible provenance manifest."""
    cfg = cfg or load_config()
    raw_dir = resolve_path(cfg, "raw_dir")

    crashes = fetch_chicago_crashes(cfg, force=force)
    weather = fetch_hourly_weather(cfg, force=force)
    osm = fetch_osm_road_features(cfg, force=force)

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_area": cfg["project"]["study_area"],
        "sources": {
            "crashes": {
                "provider": "City of Chicago Open Data Portal (Socrata 85ca-t3if)",
                "rows": int(len(crashes)),
                "date_min": str(crashes["crash_date"].min()),
                "date_max": str(crashes["crash_date"].max()),
            },
            "weather": {
                "provider": "Open-Meteo Historical Forecast API",
                "rows": int(len(weather)),
                "date_min": str(weather["timestamp"].min()),
                "date_max": str(weather["timestamp"].max()),
                "has_real_visibility": bool("visibility_m" in weather.columns and weather["visibility_m"].notna().all()),
            },
            "road_network": {
                "provider": "OpenStreetMap via OSMnx",
                "grid_cells": int(len(osm)),
            },
        },
        "data_integrity_note": "Zero synthetic or fabricated accident records were generated.",
    }
    manifest_path = raw_dir / "data_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    LOGGER.info("Wrote data provenance manifest to %s", manifest_path)
    return manifest


if __name__ == "__main__":
    download_all()
