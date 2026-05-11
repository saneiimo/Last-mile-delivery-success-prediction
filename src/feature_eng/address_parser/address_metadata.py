"""Geocode addresses with SQLite caching using OpenStreetMap Nominatim.

Typical usage
-------------
    from src.feature_eng.address_parser import geocode_address

    results = geocode_address("123 Main St", postal_code="M5V2T6")
"""

from __future__ import annotations

from typing import Any
from pathlib import Path
import json
import sqlite3
import time

import requests
from src.config.paths import DB_PATH, USER_AGENT, BASE_URL
from src.config.config import SLEEP_SECONDS


def setup_db(db_path: Path) -> tuple[sqlite3.Connection, sqlite3.Cursor]:
    """Open/create the cache database and ensure the cache table exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS geocode_cache (
            query TEXT PRIMARY KEY,
            response TEXT
        )
        """
    )
    conn.commit()
    return conn, cur


def geocode_address(
    address: str | None,
    postal_code: str,
    city: str = "Toronto",
    province: str = "Ontario",
    country: str = "Canada",
    db_path: Path = DB_PATH,
    user_agent: str = USER_AGENT,
    base_url: str = BASE_URL,
    sleep_seconds: float = SLEEP_SECONDS,
) -> list[dict[str, Any]]:
    """
    Geocode an address using OpenStreetMap Nominatim with SQLite-backed caching.

    This function builds one free-form query text for Nominatim's `q` parameter
    from the input address fields and uses that final query text as the cache key
    in SQLite. If a cached response exists, it returns the cached JSON payload.
    Otherwise, it calls Nominatim, stores the response in cache, waits for
    `sleep_seconds` to respect rate limits, and returns the result.

    Parameters
    ----------
    address : str
        Street address line (e.g., house number and street).
    postal_code : str
        Postal/ZIP code for the target address.
    city : str, default "Toronto"
        City name used in the geocoding query.
    province : str, default "Ontario"
        Province/state used in the geocoding query.
    country : str, default "Canada"
        Country used in the geocoding query.
    db_path : Path, default DB_PATH
        Path to the SQLite cache database file.
    user_agent : str, default USER_AGENT
        HTTP User-Agent header required by Nominatim usage policy.
    base_url : str, default BASE_URL
        Nominatim search endpoint URL.
    sleep_seconds : float, default SLEEP_SECONDS
        Delay applied after uncached API requests to limit request rate.

    Returns
    -------
    list[dict[str, Any]]
        Parsed Nominatim response (typically a list with up to one item when
        `limit=1`, or an empty list when no match is found).

    Raises
    ------
    requests.HTTPError
        If the Nominatim request returns a non-success status code.
    requests.RequestException
        If the request fails due to connectivity, timeout, or transport issues.
    sqlite3.Error
        If a database operation fails.
    json.JSONDecodeError
        If cached JSON cannot be decoded.
    """
    conn, cur = setup_db(db_path)
    try:
        # Build one free-form query string (Nominatim parses it).
        parts = [
            str(address).strip() if address is not None else "",
            str(city).strip() if city is not None else "",
            str(province).strip() if province is not None else "",
            str(postal_code).strip() if postal_code is not None else "",
            str(country).strip() if country is not None else "",
        ]
        query_text = ", ".join(part for part in parts if part)
        if not query_text:
            return []

        # Try cache first to avoid unnecessary API calls
        cur.execute("SELECT response FROM geocode_cache WHERE query = ?", (query_text,))
        cached = cur.fetchone()
        if cached:
            return json.loads(cached[0])

        # Prepare Nominatim query payload using free-form text parsing.
        params = {
            "q": query_text,
            "format": "json",
            "addressdetails": 1,
            "extratags": 1,
            "limit": 1,
        }

        # Request fresh geocode result from Nominatim
        response = requests.get(
            base_url,
            params=params,
            headers={"User-Agent": user_agent},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        # Save API response in SQLite cache for future reuse
        cur.execute(
            "INSERT OR REPLACE INTO geocode_cache (query, response) VALUES (?, ?)",
            (query_text, json.dumps(data, separators=(",", ":"), ensure_ascii=False)),
        )
        conn.commit()

        # Respect rate limits before next uncached call
        time.sleep(sleep_seconds)
        return data
    finally:
        # Always close DB connection, even on errors
        conn.close()
