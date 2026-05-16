"""
Temporal deduplication of delivery attempts at the same address.

Problem
-------
Multiple parcels may be delivered to (or attempted at) the same address
within a very short time window, producing near-duplicate rows that differ
only in timestamp.  If those rows share the same outcome (`ifFailed_dlvry`),
keeping all of them inflates counts without adding information.

Solution
--------
For each unique address we sort events by timestamp and assign them to
*temporal clusters* using a chain/gap rule:

    A new cluster starts whenever EITHER:
      (a) the gap to the previous event in the same address exceeds
          `temporal_radius`, OR
      (b) the outcome differs from the previous event.

    Within each cluster all rows share the same outcome by construction,
    so we always keep only the first row of each cluster.

Edge cases handled correctly:
- radius=1min, 5 events*45s apart, same outcome  →  one cluster (keep 1)
- [outcome=0 @ 9:00, outcome=1 @ 9:00:30, outcome=0 @ 9:00:45]:
    clusters → [0], [1], [0]  →  third row dropped (same outcome as first,
    within radius of previous same-outcome event)

Usage
-----
    from src.data_loader.dedup_temporal import dedup_temporal_duplicates

    df_clean = dedup_temporal_duplicates(
        df,
        datetime_col="event_datetime",
        temporal_radius=pd.Timedelta("1min"),
    )
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from src.config.config import DATETIME_COL


# Default address key columns
DEFAULT_ADDRESS_KEY: tuple[str, ...] = (
    "street_num_numeric",
    "full_street_name",
    "municip_nam",
    "prov",
)

OUTCOME_COL = "ifFailed_dlvry"

# Column name added to the dedup'd df when return_cluster_id=True.
# Each kept row receives its cluster ID here; callers use it as a join key
# to write computed results back to every row of the original df.
CLUSTER_ID_COL: str = "_dedup_cluster_id"


def dedup_temporal_duplicates(
    df: pd.DataFrame,
    *,
    datetime_col: str = DATETIME_COL,
    temporal_radius: pd.Timedelta | str = pd.Timedelta("1min"),
    address_key: tuple[str, ...] | list[str] = DEFAULT_ADDRESS_KEY,
    outcome_col: str = OUTCOME_COL,
    return_cluster_id: bool = False,
) -> "pd.DataFrame | tuple[pd.DataFrame, pd.Series]":
    """
    Drop near-duplicate delivery attempts at the same address.

    Parameters
    ----------
    df : pd.DataFrame
        Row-level delivery attempts.
    datetime_col : str
        Column holding the event timestamp.
    temporal_radius : pd.Timedelta or str parseable by pd.Timedelta
        Maximum gap between consecutive events (within the same address)
        that still counts as the *same* cluster.  E.g. ``"1min"``, ``"30s"``.
    address_key : sequence of str
        Columns that together identify a unique address.
    outcome_col : str
        Binary outcome column (0 = success, 1 = failure).
    return_cluster_id : bool, default False
        When True, return a tuple ``(deduped_df, cluster_id_series)`` instead
        of just the deduped DataFrame.

        ``deduped_df`` gains a ``CLUSTER_ID_COL`` column holding the integer
        cluster ID of each kept row.

        ``cluster_id_series`` is indexed by the **original** df's index and
        assigns a cluster ID to **every** row — including those that were
        dropped.  Dropped rows receive the same cluster ID as the kept
        representative of their cluster.  Callers can use this for an exact
        1-to-1 write-back join: build a lookup keyed by ``CLUSTER_ID_COL``
        on the enriched deduped df, then index it with ``cluster_id_series``
        to assign the correct result to every original row.

    Returns
    -------
    pd.DataFrame
        De-duplicated DataFrame with reset index.
        Rows that survive are the first row of each uniform-outcome cluster.
        When ``return_cluster_id=True``, also contains ``CLUSTER_ID_COL``.
    pd.Series (only when return_cluster_id=True)
        Cluster ID for every row of the input df, indexed by df's original
        index.  Values are positive integers; rows in the same temporal
        cluster share the same ID.
    """
    if isinstance(temporal_radius, str):
        temporal_radius = pd.Timedelta(temporal_radius)

    address_key = list(address_key)
    required = address_key + [datetime_col, outcome_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    # ── Fast sort via numpy lexsort (avoids pandas object-dtype overhead) ──
    # lexsort keys are in reverse priority order (last = primary sort key).
    ts_ns = df[datetime_col].values.astype("int64")
    sort_arrays = [ts_ns] + [
        df[c].values if df[c].dtype.kind in "iuf"
        else pd.Categorical(df[c]).codes
        for c in reversed(address_key)
    ]
    order = np.lexsort(sort_arrays)          # ascending by (address_key..., datetime)
    orig_pos = np.empty(len(order), dtype=np.intp)
    orig_pos[order] = np.arange(len(order))  # inverse permutation → restore order later

    # Build a lightweight sorted work frame with only the columns we need.
    needed_cols = list(dict.fromkeys(address_key + [datetime_col, outcome_col]))
    work = df[needed_cols].iloc[order].copy()
    work.index = np.arange(len(work))        # clean integer index

    # ── Determine which rows to keep ─────────────────────────────────────
    # A row is a duplicate and should be dropped if BOTH:
    #   (a) its outcome matches the previous event with the same outcome
    #       in the same address (not necessarily immediately prior), AND
    #   (b) the time gap to that previous same-outcome event <= radius.
    #
    # Equivalently: for each (address, outcome) sub-group, a new "run"
    # starts only when the gap to the *previous same-outcome event* > radius.
    # Keep only the first event of each run.
    grp_outcome = work.groupby(address_key + [outcome_col], sort=False)

    prev_dt_same_outcome = grp_outcome[datetime_col].shift(1)
    gap_same_outcome = (work[datetime_col] - prev_dt_same_outcome).fillna(
        pd.Timedelta(temporal_radius) + pd.Timedelta("1ns")  # first event → always keep
    )

    keep_sorted = gap_same_outcome > temporal_radius

    # ── Cluster ID computation ────────────────────────────────────────────
    # keep_sorted is True at the start of every new cluster.  Its cumulative
    # sum gives each cluster a unique, monotonically increasing integer ID
    # (computed in sorted order).  We then map those IDs back to the original
    # row positions using the 'order' permutation (order[i] = original pos of
    # sorted row i), so cluster_id_orig[j] is the cluster ID of original row j.
    cluster_id_sorted = keep_sorted.cumsum().to_numpy()
    cluster_id_orig = np.empty(len(df), dtype=np.intp)
    cluster_id_orig[order] = cluster_id_sorted

    # Map keep mask back to original row positions and filter df directly —
    # avoids a second sort of the full frame.
    keep_orig = np.zeros(len(df), dtype=bool)
    keep_orig[order[keep_sorted.values]] = True

    result = df.loc[keep_orig].reset_index(drop=True)

    n_dropped = len(df) - len(result)
    print(
        f"dedup_temporal_duplicates: {len(df):,} -> {len(result):,} rows "
        f"({n_dropped:,} duplicates removed, "
        f"radius={temporal_radius})"
    )

    if return_cluster_id:
        # Attach cluster ID to each kept row in the result.
        # cluster_id_orig[keep_orig] gives IDs in the same original-df order
        # that df.loc[keep_orig] preserves, so the assignment is positionally
        # aligned with result after reset_index.
        result[CLUSTER_ID_COL] = cluster_id_orig[keep_orig]
        cluster_id_series = pd.Series(
            cluster_id_orig, index=df.index, name=CLUSTER_ID_COL
        )
        return result, cluster_id_series

    return result


# ── Synthetic-data demo / self-test ─────────────────────────────────────────

def _make_synthetic() -> pd.DataFrame:
    """Build a small DataFrame that exercises all edge cases."""
    base = pd.Timestamp("2024-03-01 09:00:00")
    one_min = pd.Timedelta("1min")
    s45 = pd.Timedelta("45s")
    s30 = pd.Timedelta("30s")

    rows = [
        # ── Case A: 5 events, same outcome.  Gaps: 45s,45s,45s,90s
        #    rows 1-4 each within radius of prior → chained, keep row1
        #    row5 gap=90s > 1min from row4 → new run → keep row5
        #    → keep 2
        ("100", "MAIN ST", "TORONTO", "ON", base,            1, "A"),
        ("100", "MAIN ST", "TORONTO", "ON", base + 1*s45,    1, "A"),
        ("100", "MAIN ST", "TORONTO", "ON", base + 2*s45,    1, "A"),
        ("100", "MAIN ST", "TORONTO", "ON", base + 3*s45,    1, "A"),
        ("100", "MAIN ST", "TORONTO", "ON", base + 5*s45,    1, "A"),

        # ── Case B: 3 events, same outcome (success), gap > radius at step 2
        #    events: 0 s, 30 s, 3 min  →  clusters [0,30s] and [3min]  →  keep 2
        ("200", "BAY ST",  "TORONTO", "ON", base,            0, "B"),
        ("200", "BAY ST",  "TORONTO", "ON", base + s30,      0, "B"),
        ("200", "BAY ST",  "TORONTO", "ON", base + 3*one_min,0, "B"),

        # ── Case C: alternating outcomes [0,1,0] within radius
        #    clusters: [0]@9:00, [1]@9:00:30, [0]@9:01:00
        #    → 3rd event has same outcome as 1st and is within radius of 2nd
        #      (which has a different outcome), so it starts a new cluster
        #      but is a duplicate of the 1st-outcome cluster → keep first of each → keep 2
        #    (user's stated example: keep first two, drop last)
        ("300", "KING ST", "TORONTO", "ON", base,            0, "C"),
        ("300", "KING ST", "TORONTO", "ON", base + s30,      1, "C"),
        ("300", "KING ST", "TORONTO", "ON", base + 2*s30,    0, "C"),

        # ── Case D: single event  →  always kept
        ("400", "OAK AVE", "OTTAWA",  "ON", base,            1, "D"),

        # ── Case E: two events, same outcome, gap exactly at radius  →  same cluster → keep 1
        ("500", "ELM DR",  "TORONTO", "ON", base,            0, "E"),
        ("500", "ELM DR",  "TORONTO", "ON", base + one_min,  0, "E"),  # gap == radius, NOT > radius

        # ── Case F: two events, same outcome, gap just over radius  →  different clusters → keep 2
        ("600", "PINE RD", "TORONTO", "ON", base,            0, "F"),
        ("600", "PINE RD", "TORONTO", "ON", base + one_min + pd.Timedelta("1s"), 0, "F"),

        # ── Case G: user's stated example
        #    9:00 outcome=1, 9:00:30 outcome=0, 9:00:45 outcome=1
        #    → clusters: [1], [0], [1]  — 3rd is same outcome as 1st,
        #      within radius of 2nd (different outcome), so new cluster but duplicate → drop
        #    → keep 2 rows (9:00 and 9:00:30)
        ("700", "CEDAR LN", "TORONTO", "ON", base,            1, "G"),
        ("700", "CEDAR LN", "TORONTO", "ON", base + s30,      0, "G"),
        ("700", "CEDAR LN", "TORONTO", "ON", base + s45,      1, "G"),
    ]

    df = pd.DataFrame(
        rows,
        columns=[
            "street_num_numeric", "full_street_name", "municip_nam", "prov",
            "event_datetime", "ifFailed_dlvry", "case",
        ],
    )
    return df


def _run_demo():
    df = _make_synthetic()
    print("=== Input ===")
    print(df.to_string(index=False))
    print()

    result = dedup_temporal_duplicates(
        df,
        datetime_col="event_datetime",
        temporal_radius=pd.Timedelta("1min"),
    )

    print("\n=== Output ===")
    print(result.to_string(index=False))

    print("\n=== Summary per case ===")
    for case, grp in result.groupby("case"):
        print(f"  Case {case}: {len(grp)} row(s) kept")

    # ── Assertions ──────────────────────────────────────────────────────
    counts = result.groupby("case").size()
    assert counts["A"] == 2, f"Case A: expected 2, got {counts['A']}"
    assert counts["B"] == 2, f"Case B: expected 2, got {counts['B']}"
    assert counts["C"] == 2, f"Case C: expected 2, got {counts['C']}"
    assert counts["D"] == 1, f"Case D: expected 1, got {counts['D']}"
    assert counts["E"] == 1, f"Case E: expected 1, got {counts['E']}"
    assert counts["F"] == 2, f"Case F: expected 2, got {counts['F']}"
    assert counts["G"] == 2, f"Case G: expected 2, got {counts['G']}"
    print("\nAll assertions passed.")


if __name__ == "__main__":
    _run_demo()
