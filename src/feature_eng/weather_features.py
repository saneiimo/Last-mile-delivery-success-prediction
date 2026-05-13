"""Weather feature engineering via the Open-Meteo API.

Design rationale
----------------
Delivery outcomes are influenced by weather conditions (precipitation, extreme
cold, high winds).  Two Open-Meteo endpoints are used:

* **Archive** (``archive-api.open-meteo.com/v1/archive``) — ERA5-based
  reanalysis; covers dates from 1940 to ~5 days ago.  Used as the default for
  historical model training.

* **Forecast** (``api.open-meteo.com/v1/forecast``) — NWP model output; covers
  up to 92 past days plus 16 future days.  Use this in production inference so
  that the features seen at prediction time match what the model was designed
  for — i.e. forecast-style data, not reanalysis.

Both endpoints expose the same logical variables; minor naming differences
between endpoints (``windspeed_10m_max`` vs ``wind_speed_10m_max``,
``weathercode`` vs ``weather_code``) are resolved internally.  All output
columns carry an explicit unit suffix so the physical meaning is unambiguous
(e.g. ``precipitation_sum_mm``, ``snowfall_sum_cm``).

**Unit note — precipitation (mm) vs snowfall (cm)**

``precipitation_sum_mm`` is the liquid-water equivalent of everything that fell
(rain + melted snow).  ``snowfall_sum_cm`` is the physical snow depth before
melting.  A typical snowfall yields ~7 cm of snow per 1 mm of water, so a
heavy 7 cm snowstorm shows as only ~1 mm of precipitation — both columns
capture different aspects of the same event and should be kept as separate
features.  Source: `Open-Meteo historical weather API
<https://open-meteo.com/en/docs/historical-weather-api>`_.

Usage
-----
Training pipeline (historical data, uses archive by default)::

    from src.feature_eng.weather_features import add_weather_features
    df = add_weather_features(df)

Production inference (uses forecast API for recent / upcoming dates,
automatically falls back to archive for older ones)::

    df = add_weather_features(df, use_forecast=True)

HTTP responses are optionally cached via ``requests_cache`` — install it and
call ``requests_cache.install_cache(...)`` before running this module.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
from src.config.config import DATETIME_COL

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# API endpoints and request constants
# ---------------------------------------------------------------------------

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Maximum look-back supported by the forecast endpoint (Open-Meteo limit).
_FORECAST_MAX_PAST_DAYS = 92

# Daily variables requested from both endpoints.  The archive and forecast APIs
# use slightly different names; see _normalise_wx_columns() for the mapping.
_ARCHIVE_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "snowfall_sum",
    "windspeed_10m_max",  # archive name
    "weathercode",  # archive name
]
_FORECAST_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "snowfall_sum",
    "wind_speed_10m_max",  # forecast name — normalised on ingest
    "weather_code",  # forecast name — normalised on ingest
]

# Canonical output column names (unit-suffixed) used throughout this module.
# Precipitation uses mm (liquid-water equivalent); snowfall uses cm (snow depth).
# These differ by design — see the module docstring for the explanation.
WX_COLS = [
    "temperature_2m_max_c",    # max air temp at 2 m height (°C)
    "temperature_2m_min_c",    # min air temp at 2 m height (°C)
    "precipitation_sum_mm",    # total daily liquid-equiv. precipitation (mm)
    "snowfall_sum_cm",         # total daily snow depth accumulation (cm)
    "windspeed_10m_max_kmh",   # max wind speed at 10 m height (km/h)
    "weathercode",             # WMO weather interpretation code (dimensionless)
]

# Mapping from raw API names (both archive and forecast) to canonical names.
# Handles both the archive/forecast naming difference and the unit suffixes.
_CANONICAL_RENAME: dict[str, str] = {
    "temperature_2m_max":  "temperature_2m_max_c",
    "temperature_2m_min":  "temperature_2m_min_c",
    "precipitation_sum":   "precipitation_sum_mm",
    "snowfall_sum":        "snowfall_sum_cm",
    "windspeed_10m_max":   "windspeed_10m_max_kmh",   # archive name
    "wind_speed_10m_max":  "windspeed_10m_max_kmh",   # forecast name
    "weathercode":         "weathercode",              # archive name (kept as-is)
    "weather_code":        "weathercode",              # forecast name
}

# ---------------------------------------------------------------------------
# WMO weather-code groups used to derive binary flags
# ---------------------------------------------------------------------------

# WMO codes that represent precipitation (rain, drizzle, freezing rain,
# snow, showers, thunderstorms).
# WMO Weather Interpretation Codes (WW):
#     0           : Clear sky
#     1, 2, 3     : Mainly clear, partly cloudy, and overcast
#     45, 48      : Fog and depositing rime fog
#     51, 53, 55  : Drizzle: Light, moderate, and dense intensity
#     56, 57      : Freezing Drizzle: Light and dense intensity
#     61, 63, 65  : Rain: Slight, moderate and heavy intensity
#     66, 67      : Freezing Rain: Light and heavy intensity
#     71, 73, 75  : Snow fall: Slight, moderate, and heavy intensity
#     77          : Snow grains
#     80, 81, 82  : Rain showers: Slight, moderate, and violent
#     85, 86      : Snow showers slight and heavy
#     95          : Thunderstorm: Slight or moderate
#     96, 99      : Thunderstorm with slight and heavy hail
_PRECIP_CODES: frozenset[int] = frozenset(
    [
        51,
        53,
        55,
        56,
        57,
        61,
        63,
        65,
        66,
        67,
        71,
        73,
        75,
        77,
        80,
        81,
        82,
        85,
        86,
        95,
        96,
        99,
    ]
)
# WMO codes that represent snowfall or snow showers.
_SNOW_CODES: frozenset[int] = frozenset([71, 73, 75, 77, 85, 86])
# WMO codes considered operationally adverse (fog, heavy precip, storms).
_ADVERSE_CODES: frozenset[int] = frozenset(
    [45, 48, 55, 57, 65, 67, 75, 77, 82, 86, 95, 96, 99]
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _rename_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw API column names to canonical unit-suffixed output names.

    Handles both the archive/forecast endpoint naming difference and the
    addition of unit suffixes (e.g. ``precipitation_sum`` → ``precipitation_sum_mm``).
    Unknown columns are left untouched.
    """
    return df.rename(columns=_CANONICAL_RENAME)


def _fetch_archive(
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
    timezone: str = "America/Toronto",
    timeout: int = 60,
) -> pd.DataFrame:
    """Fetch daily weather from the Open-Meteo ERA5 archive endpoint.

    Parameters
    ----------
    lat, lon:
        Geographic coordinates (decimal degrees).
    start_date, end_date:
        Inclusive date range for the request.
    timezone:
        IANA timezone string forwarded to Open-Meteo.
    timeout:
        HTTP request timeout in seconds.

    Returns
    -------
    pd.DataFrame
        One row per date with columns ``date`` (datetime64) plus all
        :data:`WX_COLS`.
    """
    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": ",".join(_ARCHIVE_DAILY_VARS),
        "timezone": timezone,
    }
    resp = requests.get(_ARCHIVE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    daily = resp.json()["daily"]
    out = pd.DataFrame(daily).rename(columns={"time": "date"})
    out["date"] = pd.to_datetime(out["date"])
    return _rename_to_canonical(out)


def _fetch_forecast(
    lat: float,
    lon: float,
    past_days: int,
    forecast_days: int = 1,
    timezone: str = "America/Toronto",
    timeout: int = 60,
) -> pd.DataFrame:
    """Fetch daily weather from the Open-Meteo NWP forecast endpoint.

    This is the endpoint that would be available on the *morning of a
    delivery day*, making it the correct source for production inference.
    It returns model-output (forecast-style) data rather than reanalysis,
    so features at inference time match the distribution seen during training
    when ``use_forecast=True``.

    Parameters
    ----------
    lat, lon:
        Geographic coordinates (decimal degrees).
    past_days:
        Number of past days to include (max 92).
    forecast_days:
        Number of future days to include (1 = today only).
    timezone:
        IANA timezone string forwarded to Open-Meteo.
    timeout:
        HTTP request timeout in seconds.

    Returns
    -------
    pd.DataFrame
        One row per date with columns ``date`` (datetime64) plus all
        :data:`WX_COLS`.
    """
    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "past_days": min(int(past_days), _FORECAST_MAX_PAST_DAYS),
        "forecast_days": forecast_days,
        "daily": ",".join(_FORECAST_DAILY_VARS),
        "timezone": timezone,
    }
    resp = requests.get(_FORECAST_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    daily = resp.json()["daily"]
    out = pd.DataFrame(daily).rename(columns={"time": "date"})
    out["date"] = pd.to_datetime(out["date"])
    return _rename_to_canonical(out)


def _fetch_weather_for_terminal(
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
    use_forecast: bool,
    timezone: str,
    timeout: int,
) -> pd.DataFrame:
    """Fetch weather for a single terminal, routing between API endpoints.

    When ``use_forecast=True`` the logic is:
    - Dates within the last :data:`_FORECAST_MAX_PAST_DAYS` days (or future):
      use the forecast endpoint (NWP model output, representative of what
      would be available on the morning of the delivery day).
    - Older dates: fall back to the archive endpoint.

    Both paths are unioned and returned as a single DataFrame so callers
    do not need to worry about which endpoint was used.
    """
    if not use_forecast:
        return _fetch_archive(lat, lon, start_date, end_date, timezone, timeout)

    today = date.today()
    forecast_cutoff = today - timedelta(days=_FORECAST_MAX_PAST_DAYS)

    frames: list[pd.DataFrame] = []

    # --- dates older than the forecast window: use archive ---
    if start_date < forecast_cutoff:
        archive_end = min(end_date, forecast_cutoff - timedelta(days=1))
        logger.debug("Archive fetch: %s → %s", start_date, archive_end)
        frames.append(
            _fetch_archive(lat, lon, start_date, archive_end, timezone, timeout)
        )

    # --- recent / future dates: use forecast endpoint ---
    forecast_start = max(start_date, forecast_cutoff)
    if forecast_start <= end_date:
        past_days = (today - forecast_start).days
        forecast_days = max(1, (end_date - today).days + 1)
        logger.debug(
            "Forecast fetch: past_days=%d, forecast_days=%d", past_days, forecast_days
        )
        frames.append(
            _fetch_forecast(lat, lon, past_days, forecast_days, timezone, timeout)
        )

    if not frames:
        return pd.DataFrame(columns=["date"] + WX_COLS)

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date"])
    return combined.sort_values("date").reset_index(drop=True)


def _add_derived_wx_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Append binary weather condition flags derived from ``weathercode``.

    Added columns
    -------------
    is_precipitation : int8
        1 when any precipitation (rain, snow, drizzle, shower, storm)
        occurred that day, 0 otherwise.
    is_snowing : int8
        1 when snowfall was recorded (WMO snow codes), 0 otherwise.
    is_adverse_weather : int8
        1 when conditions are operationally adverse (fog, heavy
        precipitation, freezing rain, thunderstorm), 0 otherwise.
    """
    code = pd.to_numeric(df["weathercode"], errors="coerce").fillna(-1).astype(int)
    df["is_precipitation"] = code.isin(_PRECIP_CODES).astype("int8")
    df["is_snowing"] = code.isin(_SNOW_CODES).astype("int8")
    df["is_adverse_weather"] = code.isin(_ADVERSE_CODES).astype("int8")
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def add_weather_features(
    df: pd.DataFrame,
    datetime_col: str = DATETIME_COL,
    terminal_col: str = "terminal_id",
    lat_col: str = "gps_latitude",
    lon_col: str = "gps_longitude",
    use_forecast: bool = False,
    timezone: str = "America/Toronto",
    timeout: int = 60,
    copy_df: bool = True,
) -> pd.DataFrame:
    """Enrich a delivery events dataframe with daily weather features.

    One HTTP request is made per unique terminal; within each request the
    full date range of the data is covered.  The centroid for each terminal
    is the **median** latitude and longitude across all its scan rows (robust
    to a handful of mislocated GPS pings).  Weather is then joined back on
    ``(terminal_id, date)``.

    **Forecast vs archive**

    ``use_forecast=False`` (default, training mode)
        Always calls the ERA5 archive endpoint.  Best for building and
        evaluating models on historical data.

    ``use_forecast=True`` (production / inference mode)
        Calls the NWP forecast endpoint for dates within the last 92 days
        (or future dates); automatically falls back to the archive for older
        dates.  Use this when you want the features at prediction time to
        reflect the weather *forecast* that would have been available on the
        morning of the delivery, rather than the verified reanalysis.

    Added columns
    -------------
    temperature_2m_max_c : float
        Maximum daily air temperature at 2 m height (°C).
    temperature_2m_min_c : float
        Minimum daily air temperature at 2 m height (°C).
    precipitation_sum_mm : float
        Total daily liquid-water-equivalent precipitation (rain + snowmelt, mm).
        Note: this is *not* the same as snowfall depth — it is the water content.
    snowfall_sum_cm : float
        Total daily snow depth accumulation (cm).  Roughly 7 cm ≈ 1 mm of
        liquid-water equivalent, but the ratio varies with snow density.
        Source: `Open-Meteo historical weather API
        <https://open-meteo.com/en/docs/historical-weather-api>`_.
    windspeed_10m_max_kmh : float
        Maximum daily wind speed at 10 m height (km/h).
    weathercode : int
        WMO weather interpretation code for the most severe condition of
        the day (dimensionless).  See the module-level comment for the full
        code table.
    is_precipitation : int8
        1 when any precipitation occurred, 0 otherwise.
    is_snowing : int8
        1 when snowfall occurred, 0 otherwise.
    is_adverse_weather : int8
        1 when conditions are operationally adverse (fog, heavy precipitation,
        freezing rain, or thunderstorm), 0 otherwise.

    Parameters
    ----------
    df:
        Input dataframe.  Must contain ``datetime_col``, ``terminal_col``,
        ``lat_col``, and ``lon_col``.
    datetime_col:
        Name of the event datetime column.  Parsed with ``pd.to_datetime``
        if not already datetime64.
    terminal_col:
        Name of the terminal identifier column used to group rows and build
        location centroids.
    lat_col, lon_col:
        Names of the GPS latitude and longitude columns.
    use_forecast:
        When ``True``, use the NWP forecast endpoint for recent / future
        dates (production mode).  When ``False`` (default), always use the
        ERA5 archive.
    timezone:
        IANA timezone string forwarded to Open-Meteo (affects which calendar
        day a UTC observation belongs to).
    timeout:
        Per-request HTTP timeout in seconds.
    copy_df:
        When ``True`` (default) operate on a copy so the caller's dataframe
        is not mutated.

    Returns
    -------
    pd.DataFrame
        Input dataframe with weather columns appended.  Rows where the
        terminal centroid could not be determined or the API call failed
        will have ``NaN`` in all weather columns.
    """
    out = df.copy() if copy_df else df

    # --- ensure datetime column is parsed ---
    if not pd.api.types.is_datetime64_any_dtype(out[datetime_col]):
        out[datetime_col] = pd.to_datetime(out[datetime_col], errors="coerce")

    # Add a tz-naive date column for the join key.
    out["date"] = out[datetime_col].dt.normalize()

    # --- build per-terminal centroids (median lat/lon) ---
    valid_gps = out.dropna(subset=[lat_col, lon_col])
    centroids = (
        valid_gps.groupby(terminal_col)[[lat_col, lon_col]]
        .median()
        .reset_index()
        .rename(columns={lat_col: "_lat", lon_col: "_lon"})
    )
    logger.info("%d terminal centroids to query.", len(centroids))

    date_min: date = out["date"].dropna().min().date()
    date_max: date = out["date"].dropna().max().date()

    # --- fetch weather for each terminal and union results ---
    frames: list[pd.DataFrame] = []
    for _, row in centroids.iterrows():
        tid = row[terminal_col]
        try:
            wx = _fetch_weather_for_terminal(
                lat=row["_lat"],
                lon=row["_lon"],
                start_date=date_min,
                end_date=date_max,
                use_forecast=use_forecast,
                timezone=timezone,
                timeout=timeout,
            )
            wx[terminal_col] = tid
            frames.append(wx)
            logger.debug("Terminal %s: %d weather rows fetched.", tid, len(wx))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Weather fetch failed for terminal %s: %s", tid, exc)

    if not frames:
        logger.warning("No weather data fetched; all weather columns will be NaN.")
        for col in WX_COLS + ["is_precipitation", "is_snowing", "is_adverse_weather"]:
            out[col] = np.nan
        return out

    wx_all = pd.concat(frames, ignore_index=True)

    # --- merge weather onto the events dataframe ---
    out = out.merge(wx_all, on=[terminal_col, "date"], how="left")

    # --- derived binary flags from WMO weather code ---
    out = _add_derived_wx_flags(out)

    null_rates = out[WX_COLS].isna().mean().round(4)
    if null_rates.max() > 0:
        logger.warning("Non-zero null rates after weather merge:\n%s", null_rates)

    return out
