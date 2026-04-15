"""
Tests for add_stop_sequence_features and add_stop_seq_features_in_time_win.

All cases use a fully synthetic DataFrame so no data files are needed.

Cases covered
-------------
A  Basic ordering — two stops on the same route, verify stop_num and ratio.
B  Multiple parcels at the same stop — all should get the same stop_num.
C  Single-stop route — stop_num=1, route_progress_ratio=0.0.
D  Invalid address (NaN in address key) — features must be NaN.
E  Time-window wrapper — rows outside the window get NaN, rows inside are
   computed correctly.
F  Tie-breaking — two stops scanned at the same time are ranked stably.
G  Multiple routes on the same day — ranks are independent per route.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from datetime import time

from src.feature_eng.stop_sequence_features import (
    add_stop_sequence_features,
    add_stop_seq_features_in_time_win,
)

# ── Helpers ──────────────────────────────────────────────────────────────────

BASE = pd.Timestamp("2024-03-01")


def _row(
    street_num: float | None,
    street_name: str | None,
    city: str,
    prov: str,
    terminal: str,
    route: str,
    scan_time: str,
    date: str = "2024-03-01",
) -> dict:
    return {
        "street_num_numeric": street_num,
        "full_street_name":   street_name,
        "municip_nam":        city,
        "prov":               prov,
        "terminal_id":        terminal,
        "route_id":           route,
        "event_datetime":     pd.Timestamp(f"{date} {scan_time}"),
        "event_date":         pd.Timestamp(date),
    }


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).reset_index(drop=True)


# ── Case A: basic two-stop route ─────────────────────────────────────────────

def test_case_a_basic_ordering():
    """Stop 1 is scanned first → stop_num=1, ratio=0.0.
       Stop 2 is scanned second → stop_num=2, ratio=1.0."""
    df = _make_df([
        _row(100, "MAIN ST",  "TORONTO", "ON", "T1", "R1", "09:00"),
        _row(200, "KING ST",  "TORONTO", "ON", "T1", "R1", "10:00"),
    ])
    out = add_stop_sequence_features(df.copy())

    assert out.loc[0, "stop_num"] == 1.0, f"Expected 1, got {out.loc[0,'stop_num']}"
    assert out.loc[1, "stop_num"] == 2.0, f"Expected 2, got {out.loc[1,'stop_num']}"
    assert out.loc[0, "route_progress_ratio"] == 0.0
    assert out.loc[1, "route_progress_ratio"] == 1.0
    print("  PASS  Case A: basic two-stop ordering")


# ── Case B: multiple parcels at the same stop ────────────────────────────────

def test_case_b_same_stop_multiple_parcels():
    """Three parcels at stop 1, one parcel at stop 2.
       All parcels at stop 1 share stop_num=1, ratio=0.0."""
    df = _make_df([
        # Three parcels at 100 MAIN ST (same stop), scanned at different times
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "09:00"),
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "09:05"),
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "09:10"),
        # One parcel at a different stop, scanned later
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "10:00"),
    ])
    out = add_stop_sequence_features(df.copy())

    assert (out.loc[:2, "stop_num"] == 1.0).all(), "All MAIN ST parcels should be stop 1"
    assert (out.loc[:2, "route_progress_ratio"] == 0.0).all()
    assert out.loc[3, "stop_num"] == 2.0
    assert out.loc[3, "route_progress_ratio"] == 1.0
    print("  PASS  Case B: multiple parcels at same stop")


# ── Case C: single-stop route ────────────────────────────────────────────────

def test_case_c_single_stop():
    """A route with only one stop: stop_num=1, ratio=0.0 (not NaN)."""
    df = _make_df([
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "09:00"),
    ])
    out = add_stop_sequence_features(df.copy())

    assert out.loc[0, "stop_num"] == 1.0
    assert out.loc[0, "route_progress_ratio"] == 0.0
    print("  PASS  Case C: single-stop route, ratio=0.0")


# ── Case D: invalid address (NaN in address key) ─────────────────────────────

def test_case_d_null_address_key():
    """Rows with any NaN in the address key must receive NaN for both features."""
    df = _make_df([
        _row(100,  "MAIN ST", "TORONTO", "ON", "T1", "R1", "09:00"),
        _row(None, "KING ST", "TORONTO", "ON", "T1", "R1", "09:30"),  # null street_num
        _row(300,  None,      "TORONTO", "ON", "T1", "R1", "10:00"),  # null street_name
    ])
    out = add_stop_sequence_features(df.copy())

    assert out.loc[0, "stop_num"] == 1.0, "Valid row should have stop_num"
    assert pd.isna(out.loc[1, "stop_num"]), "Null street_num → stop_num must be NaN"
    assert pd.isna(out.loc[2, "stop_num"]), "Null street_name → stop_num must be NaN"
    assert pd.isna(out.loc[1, "route_progress_ratio"])
    assert pd.isna(out.loc[2, "route_progress_ratio"])
    print("  PASS  Case D: NaN address key rows receive NaN features")


# ── Case E: time-window wrapper ───────────────────────────────────────────────

def test_case_e_time_window():
    """Rows inside the window [09:00, 19:00) are computed; rows outside get NaN."""
    df = _make_df([
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "07:00"),  # before window
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "09:00"),  # in window, stop 1
        _row(300, "BAY ST",  "TORONTO", "ON", "T1", "R1", "10:00"),  # in window, stop 2
        _row(400, "ELM ST",  "TORONTO", "ON", "T1", "R1", "20:00"),  # after window
    ])
    out = add_stop_seq_features_in_time_win(
        df.copy(),
        start_time=time(9, 0),
        end_time=time(19, 0),
    )

    assert pd.isna(out.loc[0, "stop_num"]),  "07:00 row must be NaN (before window)"
    assert pd.isna(out.loc[3, "stop_num"]),  "20:00 row must be NaN (after window)"
    assert out.loc[1, "stop_num"] == 1.0,    "09:00 is first in-window stop"
    assert out.loc[2, "stop_num"] == 2.0,    "10:00 is second in-window stop"
    assert out.loc[1, "route_progress_ratio"] == 0.0
    assert out.loc[2, "route_progress_ratio"] == 1.0
    print("  PASS  Case E: time-window wrapper")


# ── Case F: tie in scan time ──────────────────────────────────────────────────

def test_case_f_tie_in_scan_time():
    """Two stops scanned at exactly the same time: both get valid (different) stop_nums."""
    df = _make_df([
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "09:00"),
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "09:00"),  # same time
    ])
    out = add_stop_sequence_features(df.copy())

    nums = sorted(out["stop_num"].dropna().astype(int).tolist())
    assert nums == [1, 2], f"Expected [1, 2], got {nums}"
    ratios = sorted(out["route_progress_ratio"].dropna().tolist())
    assert ratios == [0.0, 1.0], f"Expected [0.0, 1.0], got {ratios}"
    print("  PASS  Case F: tied scan times produce stable distinct ranks")


# ── Case G: multiple routes on the same day ───────────────────────────────────

def test_case_g_multiple_routes():
    """stop_num ranks must be independent per (terminal, route, date)."""
    df = _make_df([
        # Route R1: 3 stops
        _row(100, "MAIN ST", "TORONTO", "ON", "T1", "R1", "09:00"),
        _row(200, "KING ST", "TORONTO", "ON", "T1", "R1", "10:00"),
        _row(300, "BAY ST",  "TORONTO", "ON", "T1", "R1", "11:00"),
        # Route R2: 2 stops (same terminal, same day)
        _row(400, "OAK AVE", "TORONTO", "ON", "T1", "R2", "09:00"),
        _row(500, "ELM DR",  "TORONTO", "ON", "T1", "R2", "09:30"),
    ])
    out = add_stop_sequence_features(df.copy())

    r1 = out[out["route_id"] == "R1"].reset_index(drop=True)
    r2 = out[out["route_id"] == "R2"].reset_index(drop=True)

    assert list(r1["stop_num"]) == [1.0, 2.0, 3.0], f"R1 stop_nums: {list(r1['stop_num'])}"
    assert list(r2["stop_num"]) == [1.0, 2.0],      f"R2 stop_nums: {list(r2['stop_num'])}"

    # R1: 3 stops → ratios 0.0, 0.5, 1.0
    np.testing.assert_allclose(r1["route_progress_ratio"].tolist(), [0.0, 0.5, 1.0])
    # R2: 2 stops → ratios 0.0, 1.0
    np.testing.assert_allclose(r2["route_progress_ratio"].tolist(), [0.0, 1.0])

    print("  PASS  Case G: multiple routes ranked independently")


# ── Runner ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("test_stop_sequence_features")
    print("=" * 60)
    test_case_a_basic_ordering()
    test_case_b_same_stop_multiple_parcels()
    test_case_c_single_stop()
    test_case_d_null_address_key()
    test_case_e_time_window()
    test_case_f_tie_in_scan_time()
    test_case_g_multiple_routes()
    print("=" * 60)
    print("All cases passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
