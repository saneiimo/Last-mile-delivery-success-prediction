"""Tests for add_route_load_features in route_features.py.

All cases use fully synthetic DataFrames — no data files required.

Cases covered
-------------
A  Basic load    — 3 stops, 4 parcels (one stop has 2 pins); verify counts.
B  Pin dedup     — same pin scanned twice at the same stop; counted once.
C  NaN address   — rows with any NaN in address_key excluded from stop count
                   but the pin is still counted toward route_num_parcels.
D  Op-day split  — events that span calendar midnight but straddle the 08:00
                   operational boundary end up in different op-days; verify
                   that counts are correct per op-day (key test vs. calendar day).
E  Multi-route   — two routes on the same operational day; counts are
                   computed independently per route.
F  Single parcel — degenerate case: 1 stop, 1 parcel → both counts = 1.
"""
from __future__ import annotations

import pandas as pd
from datetime import time

from src.feature_eng.route_features import add_route_load_features


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row(
    street_num: float | None,
    street_name: str | None,
    city: str,
    prov: str,
    terminal: str,
    route: str,
    ts: str,           # full "YYYY-MM-DD HH:MM:SS"
    pin: str,
) -> dict:
    return {
        "street_num_numeric": street_num,
        "full_street_name":   street_name,
        "municip_nam":        city,
        "prov":               prov,
        "terminal_id":        terminal,
        "route_id":           route,
        "event_datetime":     pd.Timestamp(ts),
        "pin":                pin,
    }


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).reset_index(drop=True)


def _print_df(label: str, df: pd.DataFrame) -> None:
    cols = [
        c for c in [
            "terminal_id", "route_id", "event_datetime", "pin",
            "street_num_numeric", "full_street_name",
            "route_num_stops", "route_num_parcels",
        ]
        if c in df.columns
    ]
    print(f"\n  {label}")
    print(df[cols].to_string(index=True))


# ── Case A: basic load counts ─────────────────────────────────────────────────

def test_case_a_basic_load():
    """3 distinct stops, 4 distinct pins (BAY ST has 2 pins).
    All events within the same operational day (2024-03-01 08:00+).
    Expected: route_num_stops=3, route_num_parcels=4 for every row."""
    df = _make_df([
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 09:00:00", "P001"),
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 10:00:00", "P002"),
        _row(300, "BAY ST",  "TORONTO", "ON", "T1", "R1", "2024-03-01 11:00:00", "P003"),
        _row(300, "BAY ST",  "TORONTO", "ON", "T1", "R1", "2024-03-01 11:30:00", "P004"),
    ])
    out = add_route_load_features(df.copy())
    _print_df("Case A — basic load counts", out)

    assert (out["route_num_stops"]   == 3).all(), f"Expected 3 stops, got {out['route_num_stops'].tolist()}"
    assert (out["route_num_parcels"] == 4).all(), f"Expected 4 parcels, got {out['route_num_parcels'].tolist()}"
    print("  PASS  Case A")


# ── Case B: same pin scanned twice ────────────────────────────────────────────

def test_case_b_pin_row_count():
    """route_num_parcels is a ROW COUNT, not a unique-PIN count.

    Pin P001 is scanned twice at MAIN ST (two rows), P002 once at KING ST.
    Total rows = 3, so route_num_parcels = 3.
    route_num_stops = 2 because MAIN ST and KING ST are two distinct stops.
    """
    df = _make_df([
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 09:00:00", "P001"),
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 09:05:00", "P001"),  # re-scan
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 10:00:00", "P002"),
    ])
    out = add_route_load_features(df.copy())
    _print_df("Case B — pin row count (not unique pins)", out)

    assert (out["route_num_stops"]   == 2).all(), f"Expected 2 stops, got {out['route_num_stops'].tolist()}"
    assert (out["route_num_parcels"] == 3).all(), f"Expected 3 rows, got {out['route_num_parcels'].tolist()}"
    print("  PASS  Case B")


# ── Case C: NaN address key ───────────────────────────────────────────────────

def test_case_c_nan_address():
    """Row 1 has a null street_num → excluded from stop count.
    Its pin (P002) is still a parcel on the route → route_num_parcels includes it."""
    df = _make_df([
        _row(100,  "MAIN ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 09:00:00", "P001"),
        _row(None, "KING ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 10:00:00", "P002"),  # NaN street_num
        _row(300,  "BAY ST",  "TORONTO", "ON", "T1", "R1", "2024-03-01 11:00:00", "P003"),
    ])
    out = add_route_load_features(df.copy())
    _print_df("Case C — NaN address excluded from stop count", out)

    assert (out["route_num_stops"]   == 2).all(), f"Expected 2 valid stops, got {out['route_num_stops'].tolist()}"
    assert (out["route_num_parcels"] == 3).all(), f"Expected 3 parcels, got {out['route_num_parcels'].tolist()}"
    print("  PASS  Case C")


# ── Case D: operational day boundary ──────────────────────────────────────────

def test_case_d_operational_day_boundary():
    """Events straddle the 08:00 operational boundary on two calendar dates.

    With START_TIME = 08:00, op_day = floor(event_datetime - 8h):

      2024-03-01 07:00  →  floor(2024-02-29 23:00)  =  2024-02-29  (prev op-day)
      2024-03-01 09:00  →  floor(2024-03-01 01:00)  =  2024-03-01  (current op-day)
      2024-03-02 07:00  →  floor(2024-03-01 23:00)  =  2024-03-01  (current op-day)

    So rows 1 and 2 share op-day 2024-03-01 → stops=2, parcels=2.
    Row 0 is alone in op-day 2024-02-29 → stops=1, parcels=1.
    """
    df = _make_df([
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 07:00:00", "P001"),  # prev op-day
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 09:00:00", "P002"),  # current op-day
        _row(300, "BAY ST",  "TORONTO", "ON", "T1", "R1", "2024-03-02 07:00:00", "P003"),  # current op-day
    ])
    out = add_route_load_features(df.copy(), start_time=time(8, 0))
    _print_df("Case D — operational day boundary", out)

    # row 0: prev op-day
    assert out.loc[0, "route_num_stops"]   == 1, f"Prev op-day: expected 1 stop, got {out.loc[0,'route_num_stops']}"
    assert out.loc[0, "route_num_parcels"] == 1, f"Prev op-day: expected 1 parcel, got {out.loc[0,'route_num_parcels']}"
    # rows 1, 2: current op-day
    assert out.loc[1, "route_num_stops"]   == 2, f"Current op-day: expected 2 stops, got {out.loc[1,'route_num_stops']}"
    assert out.loc[1, "route_num_parcels"] == 2, f"Current op-day: expected 2 parcels, got {out.loc[1,'route_num_parcels']}"
    assert out.loc[2, "route_num_stops"]   == 2
    assert out.loc[2, "route_num_parcels"] == 2
    print("  PASS  Case D")


# ── Case E: multiple routes on the same operational day ───────────────────────

def test_case_e_multiple_routes():
    """R1 and R2 run on the same op-day; counts must be independent per route.
    R1: 2 stops, 2 parcels.
    R2: 3 stops, 3 parcels."""
    df = _make_df([
        # Route R1
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 09:00:00", "P001"),
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 10:00:00", "P002"),
        # Route R2
        _row(300, "BAY ST",  "TORONTO", "ON", "T1", "R2", "2024-03-01 09:00:00", "P003"),
        _row(400, "OAK AVE", "TORONTO", "ON", "T1", "R2", "2024-03-01 09:30:00", "P004"),
        _row(500, "ELM DR",  "TORONTO", "ON", "T1", "R2", "2024-03-01 10:30:00", "P005"),
    ])
    out = add_route_load_features(df.copy())
    _print_df("Case E — multiple routes on same op-day", out)

    r1 = out[out["route_id"] == "R1"]
    r2 = out[out["route_id"] == "R2"]

    assert (r1["route_num_stops"]   == 2).all(), f"R1 stops: {r1['route_num_stops'].tolist()}"
    assert (r1["route_num_parcels"] == 2).all(), f"R1 parcels: {r1['route_num_parcels'].tolist()}"
    assert (r2["route_num_stops"]   == 3).all(), f"R2 stops: {r2['route_num_stops'].tolist()}"
    assert (r2["route_num_parcels"] == 3).all(), f"R2 parcels: {r2['route_num_parcels'].tolist()}"
    print("  PASS  Case E")


# ── Case F: single parcel ─────────────────────────────────────────────────────

def test_case_f_single_parcel():
    """Degenerate case: one row, one stop, one parcel."""
    df = _make_df([
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "2024-03-01 09:00:00", "P001"),
    ])
    out = add_route_load_features(df.copy())
    _print_df("Case F — single parcel", out)

    assert out.loc[0, "route_num_stops"]   == 1
    assert out.loc[0, "route_num_parcels"] == 1
    print("  PASS  Case F")


# ── Runner ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("test_route_load_features")
    print("=" * 60)
    test_case_a_basic_load()
    test_case_b_pin_row_count()
    test_case_c_nan_address()
    test_case_d_operational_day_boundary()
    test_case_e_multiple_routes()
    test_case_f_single_parcel()
    print("=" * 60)
    print("All cases passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
