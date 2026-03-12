# ---------------------------------------------------------------------------
# preprocess_enhancement_data.py — Clean enhancement data before merging
# ---------------------------------------------------------------------------
# Prepares weather, event, and sports DataFrames for use in the notebook:
# drops missing values, filters outliers, and normalizes categoricals so
# merged features are consistent and avoid leaking bad data into df_processed.
# ---------------------------------------------------------------------------

import pandas as pd
import numpy as np
from typing import Optional


def preprocess_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans weather DataFrame so it is safe to merge on (date, hour).

    - Drops rows with missing date, hour, or weather_code (required for merge).
    - Converts date to YYYY-MM-DD string and hour to [0, 23] int.
    - Clips weather_code to a small integer set (e.g. 0–4) to treat as categorical;
      any value outside 0–9 is treated as missing and filled with 0 (unknown).
    - Drops duplicate (date, hour) rows, keeping the first.

    Args:
        weather: Raw weather DataFrame (expects columns date, hour, weather_code or code).

    Returns:
        pd.DataFrame: Cleaned weather with columns date, hour, weather_code.
    """
    out = weather.copy()
    if "code" in out.columns and "weather_code" not in out.columns:
        out = out.rename(columns={"code": "weather_code"})
    if "status" in out.columns:
        out = out.drop(columns=["status"])
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    if "hour" not in out.columns:
        out["hour"] = 0
    out["hour"] = pd.to_numeric(out["hour"], errors="coerce").fillna(0).astype(int)
    out["hour"] = out["hour"].clip(0, 23)
    if "weather_code" not in out.columns:
        out["weather_code"] = 0
    out["weather_code"] = pd.to_numeric(out["weather_code"], errors="coerce").fillna(0).astype(int)
    out["weather_code"] = out["weather_code"].clip(0, 9)
    out = out[["date", "hour", "weather_code"]].drop_duplicates(subset=["date", "hour"], keep="first")
    return out.reset_index(drop=True)
    

# ---------------------------------------------------------------------------
# Shared preprocessing for Ticketmaster + Parks events
# ---------------------------------------------------------------------------

def standardize_events(
    events: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    source_label: Optional[str] = None,
) -> pd.DataFrame:
    """
    Standardizes raw event data from Ticketmaster or NYC Parks.

    This function is intentionally generic so that both the Ticketmaster API
    output and Parks CSV output can be cleaned in the same way. It:

    - Ensures a single ``event_datetime`` column (from either ``start_datetime``
      or ``event_datetime`` if already present).
    - Optionally filters to a date window.
    - Ensures the presence of ``event_id``, ``name``, ``venue_lat``,
      ``venue_lon``, and ``source`` columns.

    Args:
        events: Raw events DataFrame (from Ticketmaster or Parks loader).
        start_date: Optional start date filter (YYYY-MM-DD).
        end_date: Optional end date filter (YYYY-MM-DD).
        source_label: Optional string label to identify the source
            (e.g. "ticketmaster" or "parks").

    Returns:
        pd.DataFrame: Events with a standardized schema ready for downstream use.
    """
    if events is None or len(events) == 0:
        return pd.DataFrame(
            columns=["event_id", "name", "event_datetime", "venue_lat", "venue_lon", "source"]
        )

    df = events.copy()

    # Choose the time column to normalize into event_datetime
    time_col = None
    if "event_datetime" in df.columns:
        time_col = "event_datetime"
    elif "start_datetime" in df.columns:
        time_col = "start_datetime"

    if time_col is None:
        raise ValueError(
            "standardize_events expects a time column named 'start_datetime' or 'event_datetime'."
        )

    df["event_datetime"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["event_datetime"])

    # Optional date filtering on the normalized event_datetime
    if start_date is not None:
        start = pd.to_datetime(start_date)
        df = df[df["event_datetime"] >= start]
    if end_date is not None:
        # inclusive end of day
        end = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        df = df[df["event_datetime"] <= end]

    # Ensure id and name columns exist
    if "event_id" not in df.columns:
        df["event_id"] = df.index.astype(str)
    if "name" not in df.columns:
        df["name"] = ""

    # Normalize latitude/longitude columns
    for col in ["venue_lat", "venue_lon"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    # Add / override a simple source label if requested
    if source_label is not None:
        df["source"] = source_label
    elif "source" not in df.columns:
        df["source"] = ""

    return df


def preprocess_events_for_distance(events: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans a standardized event DataFrame for distance/time features.

    This function assumes you already ran ``standardize_events`` (or otherwise
    created an ``event_datetime`` column plus ``venue_lat`` and ``venue_lon``).
    It then:

    - Drops rows missing venue_lat, venue_lon, or event_datetime (needed for
      event_within_2km, num_events_within_5km, event_size_proxy).
    - Converts event_datetime to datetime; drops rows that fail.
    - Drops outliers by lat/lon (e.g. outside a rough NYC bounding box) so
      far-away typos do not affect counts. Here we only drop if lat/lon are
      clearly invalid (e.g. 0, 0 or NaN).
    - Leaves capacity as-is; caller can fill missing capacity later.

    Args:
        events: Event DataFrame with columns event_datetime, venue_lat, venue_lon
                (typically the output of ``standardize_events``).

    Returns:
        pd.DataFrame: Cleaned events with no missing required columns, suitable
        for distance-based feature engineering.
    """
    out = events.copy()
    required = ["venue_lat", "venue_lon", "event_datetime"]
    for c in required:
        if c not in out.columns:
            return pd.DataFrame()
    out["event_datetime"] = pd.to_datetime(out["event_datetime"], errors="coerce")
    out = out.dropna(subset=["event_datetime", "venue_lat", "venue_lon"])
    out["venue_lat"] = pd.to_numeric(out["venue_lat"], errors="coerce")
    out["venue_lon"] = pd.to_numeric(out["venue_lon"], errors="coerce")
    out = out.dropna(subset=["venue_lat", "venue_lon"])
    # Drop clearly invalid coordinates (e.g. 0,0 or outside rough NYC area)
    out = out[
        (out["venue_lat"] >= 40.4) & (out["venue_lat"] <= 41.0) &
        (out["venue_lon"] >= -74.3) & (out["venue_lon"] <= -73.6)
    ]
    return out.reset_index(drop=True)


def preprocess_sports_schedule(games: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans sports schedule DataFrame for is_game_day and venue features.

    - Drops rows missing date (or game date column) and optional start_time.
    - Converts date and game_datetime to datetime; drops rows that fail.
    - Ensures venue_lat, venue_lon exist (from VENUE_COORDS in event_data_integration);
      rows with missing venue coords are dropped so proximity features are consistent.
    - Drops duplicate games (same date + venue) to avoid double-counting.

    Args:
        games: Raw schedule (date, start_time optional, venue; venue_lat/venue_lon
               may be added by load_sports_schedule).

    Returns:
        pd.DataFrame: Cleaned schedule with date, game_datetime, venue_lat, venue_lon.
    """
    out = games.copy()
    if "date" not in out.columns:
        return pd.DataFrame()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    if "game_datetime" not in out.columns and "start_time" in out.columns:
        out["game_datetime"] = pd.to_datetime(
            out["date"].astype(str) + " " + out["start_time"].astype(str),
            errors="coerce",
        )
    elif "game_datetime" not in out.columns:
        out["game_datetime"] = out["date"]
    else:
        out["game_datetime"] = pd.to_datetime(out["game_datetime"], errors="coerce")
    out = out.dropna(subset=["game_datetime"])
    if "venue_lat" in out.columns and "venue_lon" in out.columns:
        out = out.dropna(subset=["venue_lat", "venue_lon"])
    out = out.drop_duplicates(subset=["date", "game_datetime"], keep="first")
    return out.reset_index(drop=True)
