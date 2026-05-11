"""Tests for route_distance.py.

All cases use fully synthetic DataFrames — no data files required.

Cases covered
-------------
A  Haversine unit    — analytical values for _manhattan_haversine_km.
B  Two-stop N-S      — pure meridional segment, known distance.
C  Three-stop L      — two segments (E-W then N-S) summed correctly.
D  Single stop       — no segments → distance = 0.
E  Time window       — out-of-window stops excluded from distance.
F  Multiple routes   — distances computed independently per route.
G  NaN coordinates   — bad-GPS stop contributes 0 to its segment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import time

from src.feature_eng.route_features.route_distance import (
    add_route_distance,
    _manhattan_haversine_km,
    _EARTH_RADIUS_KM,
)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _row(
    lat: float | None,
    lon: float | None,
    street_num: float | None,
    street_name: str | None,
    city: str,
    prov: str,
    terminal: str,
    route: str,
    ts: str,  # "YYYY-MM-DD HH:MM:SS"
    outcome: float = 0.0,
) -> dict:
    return {
        "gps_latitude": lat,
        "gps_longitude": lon,
        "street_num_numeric": street_num,
        "full_street_name": street_name,
        "municip_nam": city,
        "prov": prov,
        "terminal_id": terminal,
        "route_id": route,
        "event_datetime": pd.Timestamp(ts),
        "ifFailed_dlvry": outcome,
    }


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).reset_index(drop=True)


def _print_df(label: str, df: pd.DataFrame) -> None:
    cols = [
        c
        for c in [
            "terminal_id",
            "route_id",
            "event_datetime",
            "gps_latitude",
            "gps_longitude",
            "full_street_name",
            "route_len_km",
        ]
        if c in df.columns
    ]
    print(f"\n  {label}")
    # Compact view (handy for quick scanning).
    print(df[cols].to_string(index=True))
    # Full view (so you can manually inspect all columns/values).
    print("\n  Full DataFrame")
    print(df.to_string(index=True))


# ── Case A: _manhattan_haversine_km unit tests ────────────────────────────────


def test_case_a_haversine_helper():
    """Validate the helper against analytically derivable values.

    At 0° lat, 1° of latitude and 1° of longitude both equal R·π/180 ~ 111.193 km.
    At 60°N, 1° of longitude equals R·2·arcsin(0.5·sin(π/360)) ~ 55.597 km.
    """
    R = _EARTH_RADIUS_KM
    one_deg_km = R * np.pi / 180  # 1° meridional arc

    # Same point → 0 km
    d = _manhattan_haversine_km(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
    )
    np.testing.assert_allclose(d, [0.0], atol=1e-9)

    # 1° pure N-S (any longitude)
    d = _manhattan_haversine_km(
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
        np.array([0.0]),
    )
    np.testing.assert_allclose(d, [one_deg_km], rtol=1e-6)

    # 1° pure E-W at equator: cos(0)=1, so equals one_deg_km exactly
    d = _manhattan_haversine_km(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
    )
    np.testing.assert_allclose(d, [one_deg_km], rtol=1e-6)

    # 1° pure E-W at 60°N: parallel arc shrinks by cos(60°) = 0.5
    d = _manhattan_haversine_km(
        np.array([60.0]),
        np.array([0.0]),
        np.array([60.0]),
        np.array([1.0]),
    )
    expected_60n = (
        R * 2.0 * np.arcsin(np.cos(np.radians(60.0)) * np.sin(np.radians(0.5)))
    )
    np.testing.assert_allclose(d, [expected_60n], rtol=1e-6)

    print(
        f"  PASS  Case A  "
        f"(1° ~ {one_deg_km:.3f} km, 1° E-W@60°N ~ {expected_60n:.3f} km)"
    )


# ── Case B: basic two-stop N-S route ─────────────────────────────────────────


def test_case_b_two_stop_ns():
    """Two stops 1° apart in latitude (pure N-S) → exactly R·π/180 km."""
    df = _make_df(
        [
            _row(
                43.0,
                -79.0,
                100,
                "MAIN ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 09:00:00",
            ),
            _row(
                44.0,
                -79.0,
                200,
                "KING ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 10:00:00",
            ),
        ]
    )
    out = add_route_distance(df.copy())
    _print_df("Case B — two-stop N-S route", out)

    expected = _EARTH_RADIUS_KM * np.pi / 180
    np.testing.assert_allclose(
        out["route_len_km"].values,
        expected,
        rtol=1e-4,
    )
    print(
        f"  PASS  Case B  "
        f"(expected ~{expected:.3f} km, got {out['route_len_km'].iloc[0]:.3f} km)"
    )


# ── Case C: three-stop L-shaped route ─────────────────────────────────────────


def test_case_c_three_stop_l_shape():
    """(43,−79) → (43,−78) [E-W, 1°] → (44,−78) [N-S, 1°].

    Total = seg1 + seg2 computed directly from the helper, so the test
    does not depend on a hardcoded expected value.
    """
    df = _make_df(
        [
            _row(
                43.0,
                -79.0,
                100,
                "MAIN ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 09:00:00",
            ),
            _row(
                43.0,
                -78.0,
                200,
                "KING ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 10:00:00",
            ),
            _row(
                44.0,
                -78.0,
                300,
                "BAY ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 11:00:00",
            ),
        ]
    )
    out = add_route_distance(df.copy())
    _print_df("Case C — three-stop L-shaped route", out)

    seg1 = _manhattan_haversine_km(
        np.array([43.0]),
        np.array([-79.0]),
        np.array([43.0]),
        np.array([-78.0]),
    )[0]
    seg2 = _manhattan_haversine_km(
        np.array([43.0]),
        np.array([-78.0]),
        np.array([44.0]),
        np.array([-78.0]),
    )[0]
    expected = seg1 + seg2

    np.testing.assert_allclose(
        out["route_len_km"].values,
        expected,
        rtol=1e-4,
    )
    assert (
        out["route_len_km"].nunique() == 1
    ), "All rows in the same route-day must share the same distance"
    print(
        f"  PASS  Case C  "
        f"(seg1={seg1:.3f} km + seg2={seg2:.3f} km = {expected:.3f} km)"
    )


# ── Case D: single stop ───────────────────────────────────────────────────────


def test_case_d_single_stop():
    """A route-day with one stop has no segment → distance = 0.0 km."""
    df = _make_df(
        [
            _row(
                43.0,
                -79.0,
                100,
                "MAIN ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 09:00:00",
            ),
        ]
    )
    out = add_route_distance(df.copy())
    _print_df("Case D — single stop", out)

    assert (
        out.loc[0, "route_len_km"] == 0.0
    ), f"Single-stop route: expected 0.0, got {out.loc[0, 'route_len_km']}"
    print("  PASS  Case D")


# ── Case E: time-window filtering ─────────────────────────────────────────────


def test_case_e_time_window():
    """The 07:00 stop (outside [08:00, 19:00)) is excluded from the distance.

    Route distance = dist(09:00 stop → 10:00 stop) only.
    The 07:00 row still receives the correct route-day distance because the
    result is broadcast by (event_date, terminal_id, route_id).
    """
    df = _make_df(
        [
            _row(
                42.0,
                -79.0,
                50,
                "OAK AVE",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 07:00:00",
            ),  # out
            _row(
                43.0,
                -79.0,
                100,
                "MAIN ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 09:00:00",
            ),  # in
            _row(
                44.0,
                -79.0,
                200,
                "KING ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 10:00:00",
            ),  # in
        ]
    )
    out = add_route_distance(df.copy(), start_time=time(8, 0), end_time=time(19, 0))
    _print_df("Case E — time window filtering", out)

    expected = _manhattan_haversine_km(
        np.array([43.0]),
        np.array([-79.0]),
        np.array([44.0]),
        np.array([-79.0]),
    )[0]
    # All rows share the same route-day key → all receive the same distance
    np.testing.assert_allclose(
        out["route_len_km"].values,
        expected,
        rtol=1e-4,
    )
    print(
        f"  PASS  Case E  "
        f"(in-window distance ~{expected:.3f} km, "
        f"07:00 row also gets {out.loc[0, 'route_len_km']:.3f} km)"
    )


# ── Case F: multiple routes on the same day ───────────────────────────────────


def test_case_f_multiple_routes():
    """R1 (two stops, 1° N-S) and R2 (three stops, 1°+1° E-W at 43°N) run on
    the same day; their distances are computed independently and are different.
    E-W at 43°N is shorter than N-S (cos(43°) < 1), so R2 < R1 per segment."""
    df = _make_df(
        [
            # R1: pure N-S
            _row(
                43.0,
                -79.0,
                100,
                "MAIN ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 09:00:00",
            ),
            _row(
                44.0,
                -79.0,
                200,
                "KING ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 10:00:00",
            ),
            # R2: pure E-W at 43°N (shorter per degree than N-S)
            _row(
                43.0,
                -79.0,
                300,
                "BAY ST",
                "TORONTO",
                "ON",
                "T1",
                "R2",
                "2024-03-01 09:00:00",
            ),
            _row(
                43.0,
                -78.0,
                400,
                "OAK AVE",
                "TORONTO",
                "ON",
                "T1",
                "R2",
                "2024-03-01 10:00:00",
            ),
            _row(
                43.0,
                -77.0,
                500,
                "ELM DR",
                "TORONTO",
                "ON",
                "T1",
                "R2",
                "2024-03-01 11:00:00",
            ),
        ]
    )
    out = add_route_distance(df.copy())
    _print_df("Case F — multiple routes same day", out)

    r1_dist = out[out["route_id"] == "R1"]["route_len_km"].iloc[0]
    r2_dist = out[out["route_id"] == "R2"]["route_len_km"].iloc[0]

    expected_r1 = _manhattan_haversine_km(
        np.array([43.0]),
        np.array([-79.0]),
        np.array([44.0]),
        np.array([-79.0]),
    )[0]
    expected_r2 = (
        _manhattan_haversine_km(
            np.array([43.0]),
            np.array([-79.0]),
            np.array([43.0]),
            np.array([-78.0]),
        )[0]
        + _manhattan_haversine_km(
            np.array([43.0]),
            np.array([-78.0]),
            np.array([43.0]),
            np.array([-77.0]),
        )[0]
    )

    np.testing.assert_allclose(r1_dist, expected_r1, rtol=1e-4)
    np.testing.assert_allclose(r2_dist, expected_r2, rtol=1e-4)
    print(f"  PASS  Case F  (R1={r1_dist:.3f} km, R2={r2_dist:.3f} km)")


# ── Case G: NaN coordinates ───────────────────────────────────────────────────


def test_case_g_nan_coordinates():
    """A stop with NaN lat/lon cannot form a valid segment in either direction.
    Both adjacent segments are NaN → treated as 0 by groupby.sum(skipna=True).
    The route distance is non-negative and not NaN.
    """
    df = _make_df(
        [
            _row(
                43.0,
                -79.0,
                100,
                "MAIN ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 09:00:00",
            ),
            _row(
                None,
                None,
                200,
                "KING ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 10:00:00",
            ),
            _row(
                45.0,
                -79.0,
                300,
                "BAY ST",
                "TORONTO",
                "ON",
                "T1",
                "R1",
                "2024-03-01 11:00:00",
            ),
        ]
    )
    out = add_route_distance(df.copy())
    _print_df("Case G — NaN coordinates", out)

    d = out["route_len_km"].iloc[0]
    assert not np.isnan(d), "Route distance must not be NaN when other stops are valid"
    assert d >= 0.0, f"Route distance must be non-negative, got {d}"
    print(f"  PASS  Case G  (distance={d:.3f} km; NaN-coord segments treated as 0)")


# ── Runner ────────────────────────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("test_route_distance")
    print("=" * 60)
    test_case_a_haversine_helper()
    test_case_b_two_stop_ns()
    test_case_c_three_stop_l_shape()
    test_case_d_single_stop()
    test_case_e_time_window()
    test_case_f_multiple_routes()
    test_case_g_nan_coordinates()
    print("=" * 60)
    print("All cases passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
