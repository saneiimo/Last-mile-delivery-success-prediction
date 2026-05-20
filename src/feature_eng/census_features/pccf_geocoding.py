"""
PCCF geocoding utilities for attaching DA-level identifiers to delivery data.

The Postal Code Conversion File (PCCF) is the canonical Statistics Canada
lookup that maps a Canada Post postal code to census geography identifiers
(DAuid, CDuid, CSDuid, …) and a representative point (LAT_PCCF, LONG_PCCF).
This module wraps the low-level PCCF loader from ``src.data_loader.pccf`` and
exposes ``add_pccf_geocoding``, which performs all of the following in a single
call:

  1. Load the active PCCF (and optionally the retired file).
  2. Filter each to its single best record per postal code (``SLI == 1``).
  3. Stack the two lookups, with active rows winning on conflicts.
  4. Left-merge the requested columns onto the delivery DataFrame.
  5. Attach a ``pccf_flag`` column:
       0  = matched from the active PCCF
       1  = matched only from the retired PCCF (stale postal code)
       NA = no match in either file (data-quality signal)

Usage
-----
>>> from src.feature_eng.census_features.pccf_geocoding import add_pccf_geocoding
>>> df_geo, active_pccf, retired_pccf = add_pccf_geocoding(df)
>>> # df_geo now has 'DAuid', 'LAT_PCCF', 'LONG_PCCF', 'Rep_Pt_Type', 'pccf_flag'

Notes on retired postal codes
------------------------------
A postal code present in the delivery data but absent from the active PCCF is
likely one that Canada Post has retired.  Rather than silently dropping these
rows, we fall back to the retired PCCF and tag them with ``pccf_flag=1`` so
downstream QA can identify and investigate stale addresses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from src.data_loader.pccf import load_pccf
from src.feature_eng.census_features.config import DEFAULT_PCCF_COLS


def add_pccf_geocoding(
    df: Union[pd.DataFrame, str, Path],
    pccf_cols: list[str] = DEFAULT_PCCF_COLS,
    key_col: str = "postal_code",
    include_retired: bool = True,
    cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Left-join PCCF geocoding columns onto *df* keyed by postal code.

    Loads the active PCCF (and optionally the retired file), filters each to
    its single best record per postal code (``SLI == 1``), stacks them with
    active rows winning on conflicts, then left-merges ``pccf_cols`` into
    *df*.  Postal codes with no PCCF match receive NaN — treat this as a
    data-quality signal rather than dropping rows silently.

    A ``pccf_flag`` column is also attached to the result:
      * ``0``  — matched from the active PCCF
      * ``1``  — matched only from the retired PCCF (likely a stale postal code)
      * ``NA`` — no match in either file

    Parameters
    ----------
    df : DataFrame | str | Path
        Delivery DataFrame already in memory, or a path to a ``.parquet`` /
        ``.csv`` file.  Must contain ``key_col``.
    pccf_cols : list[str]
        PCCF columns to attach to *df*.  Must include ``key_col``.
        Defaults to ``DEFAULT_PCCF_COLS`` defined in ``config.py``.
    key_col : str
        Name of the postal-code column used as the join key.
        Default: ``"postal_code"``.
    include_retired : bool
        If ``True`` (default), also consult the retired PCCF so that
        historical postal codes not present in the active file are resolved.
        Matched retired rows receive ``pccf_flag=1``.
    cache : bool
        Forwarded to :func:`~src.data_loader.pccf.load_pccf`.  When ``True``
        a Parquet cache is written/reused beside the source ``.txt`` file.

    Returns
    -------
    df_enriched : pd.DataFrame
        Copy of *df* with ``pccf_cols`` and ``pccf_flag`` appended.
        Row count is identical to the input; unmatched rows get NaN.
    active : pd.DataFrame
        Full active PCCF table (all columns, all rows) as loaded by
        ``load_pccf``.  Returned for inspection / QA purposes.
    retired : pd.DataFrame
        Full retired PCCF table.  Returns an empty DataFrame when
        ``include_retired=False``.

    Raises
    ------
    ValueError
        If ``key_col`` is not present in *df* or in ``pccf_cols``.
    """
    # ── Load input ────────────────────────────────────────────────────────────
    if isinstance(df, (str, Path)):
        p = Path(df)
        df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)

    # Validate that the join key exists in both the input frame and the
    # requested column list so the merge is well-defined.
    if key_col not in df.columns:
        raise ValueError(
            f"Join key '{key_col}' not found in the input DataFrame columns: "
            f"{df.columns.tolist()}"
        )
    if key_col not in pccf_cols:
        raise ValueError(
            f"Join key '{key_col}' must be included in pccf_cols={pccf_cols}."
        )

    # ── Load PCCF files ───────────────────────────────────────────────────────
    print("\t[pccf_geocoding] Loading active PCCF …")
    active = load_pccf(cache=cache)

    # Filter to the single best record per postal code.  Within one file,
    # SLI=1 is guaranteed to be unique per postal code.
    lookup = active.loc[active["SLI"] == 1, pccf_cols].copy()
    lookup["pccf_flag"] = 0  # matched from the active file

    retired: pd.DataFrame = pd.DataFrame()

    if include_retired:
        print("\t[pccf_geocoding] Loading retired PCCF …")
        retired = load_pccf(retired=True, cache=cache)
        retired_lookup = retired.loc[retired["SLI"] == 1, pccf_cols].copy()
        retired_lookup["pccf_flag"] = 1  # matched from the retired file

        # Stack: active rows first so drop_duplicates(keep="first") preserves
        # the active record when a postal code exists in both files (i.e. was
        # retired and later reintroduced at a different location).
        lookup = pd.concat([lookup, retired_lookup], ignore_index=True)
        lookup = lookup.drop_duplicates(subset=[key_col], keep="first")

    # ── Merge ─────────────────────────────────────────────────────────────────
    df_enriched = df.merge(lookup, how="left", on=key_col)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_total   = len(df_enriched)
    n_active  = int((df_enriched["pccf_flag"] == 0).sum())
    n_retired = int((df_enriched["pccf_flag"] == 1).sum()) if include_retired else 0
    n_missing = int(df_enriched["pccf_flag"].isna().sum())
    print(
        f"\t[pccf_geocoding] Matched {n_active:,} active, "
        f"{n_retired:,} retired, {n_missing:,} unmatched "
        f"(out of {n_total:,} rows)."
    )

    return df_enriched, active, retired
