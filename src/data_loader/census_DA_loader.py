"""Load Statistics Canada Census Profile rows for a set of Dissemination Areas.

The Census Profile download (98-401-X2021006) ships three files:
  * ``*_CSV_data_<province>.csv``  — the profile data (tens of millions of rows)
  * ``*_Geo_starting_row_<province>.CSV`` — index mapping each geography to the
    1-indexed line where its block of data begins in the data file
  * ``*_English_meta.txt`` — metadata

This module reads only the slice of the data file belonging to a given set of
DAuids, using the starting-row index to avoid parsing the whole file.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import warnings
from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Union, cast
from src.config.paths import SURVEY_DIR, SURVEY_ROW_DIR
import pandas as pd


# -----------------------------------------------------------------------------
# Census Profile data file schema (from README_meta.txt record layout)
# -----------------------------------------------------------------------------
# String columns preserve leading zeros (ALT_GEO_CODE "01", DATA_QUALITY_FLAG
# "20000") and identifiers (DGUID). CHARACTERISTIC_NAME keeps its leading
# whitespace, which encodes indent level in the characteristic hierarchy.
# Nullable Int / Float dtypes let blank cells become <NA> instead of forcing
# the column to object.
COLUMN_DTYPES: dict[str, str] = {
    "CENSUS_YEAR": "Int16",
    "DGUID": "string",
    "ALT_GEO_CODE": "string",
    "GEO_LEVEL": "string",
    "GEO_NAME": "string",
    "TNR_SF": "Float64",
    "TNR_LF": "Float64",
    "DATA_QUALITY_FLAG": "string",
    "CHARACTERISTIC_ID": "Int16",
    "CHARACTERISTIC_NAME": "string",
    "CHARACTERISTIC_NOTE": "Int16",
    "C1_COUNT_TOTAL": "Float64",
    "C2_COUNT_MEN+": "Float64",
    "C3_COUNT_WOMEN+": "Float64",
    "C10_RATE_TOTAL": "Float64",
    "C11_RATE_MEN+": "Float64",
    "C12_RATE_WOMEN+": "Float64",
}

# The raw header has six identical "SYMBOL" entries (one per count column).
# pandas auto-suffixes them on read; rename so each symbol is tied to its
# preceding count column.
SYMBOL_RENAME: dict[str, str] = {
    "SYMBOL": "SYMBOL_C1",
    "SYMBOL.1": "SYMBOL_C2",
    "SYMBOL.2": "SYMBOL_C3",
    "SYMBOL.3": "SYMBOL_C10",
    "SYMBOL.4": "SYMBOL_C11",
    "SYMBOL.5": "SYMBOL_C12",
}

DEFAULT_READ_CSV_KWARGS: dict = {
    "encoding": "latin-1",  # Statistics Canada files use latin-1 / ISO-8859-1
    "dtype": COLUMN_DTYPES,
    "low_memory": False,
}


def load_census_rows_by_da(
    da_source: Union[pd.DataFrame, str, Path],
    geo_starting_row_path: Union[str, Path] = SURVEY_ROW_DIR,
    census_data_path: Union[str, Path] = SURVEY_DIR,
    da_column: str = "DAuid",
    geo_name_col: str = "Geo Name",
    line_number_col: str = "Line Number",
    cache: bool = True,
    **read_csv_kwargs,
) -> tuple[pd.DataFrame, list[str]]:
    """Return the census rows belonging to a set of DAuids.

    For each DAuid, the rows span from its starting line in the geo file up to
    (but not including) the starting line of the next geography listed there.

    Parameters
    ----------
    da_source : DataFrame | str | Path
        Either a DataFrame containing ``da_column``, or a path to a
        ``.csv`` / ``.parquet`` file with one.
    geo_starting_row_path : str | Path
        Path to ``*_Geo_starting_row_*.CSV``.
    census_data_path : str | Path
        Path to the main ``*_CSV_data_*.csv`` file.
    da_column : str
        Column holding DAuids in ``da_source``. Default ``"DAuid"``.
    geo_name_col : str
        Column in the geo file matching ``DAuid``. Default ``"Geo Name"``.
    line_number_col : str
        Column in the geo file with the 1-indexed starting line.
        Default ``"Line Number"``.
    cache : bool
        If True (default), reuse or write a Parquet cache (and a sidecar JSON
        for the ``missing`` list) next to the census data file. The cache key
        is a hash of the requested DAuid set, so different DA selections get
        independent cache files.
    **read_csv_kwargs :
        Extra kwargs forwarded to ``pd.read_csv`` when reading the census data
        file (e.g. ``dtype``, ``encoding``, ``usecols``).

    Returns
    -------
    data : pd.DataFrame
        Concatenated census rows for every matched DAuid, in the order they
        appear in the data file.
    missing : list[str]
        DAuids present in ``da_source`` but not found in the geo file.
    """
    da_list = _extract_da_list(da_source, da_column)

    census_data_path = Path(census_data_path)
    cache_parquet, cache_missing = _cache_paths(census_data_path, da_list)
    if cache and cache_parquet.exists():
        data, missing = _read_cache(cache_parquet, cache_missing)
        print("\t\t--> Loaded census slice from the Parquet cache.")
        return data, missing

    geo_by_name = _load_geo_index(geo_starting_row_path, geo_name_col, line_number_col)
    ranges, missing = _resolve_da_line_ranges(da_list, geo_by_name, line_number_col)

    if not ranges:
        empty = pd.DataFrame()
        if cache:
            _write_cache(empty, missing, cache_parquet, cache_missing)
        return empty, missing

    starts, ends = _merge_ranges(ranges)
    data = _read_census_slice(census_data_path, starts, ends, read_csv_kwargs)

    _add_characteristic_depth(data)
    _add_parent_characteristic_id(data)
    data["CHARACTERISTIC_NAME"] = data["CHARACTERISTIC_NAME"].str.strip()

    print("\t\t--> Loaded census slice from the CSV file.")

    if cache:
        _write_cache(data, missing, cache_parquet, cache_missing)

    return data, missing


def _extract_da_list(
    da_source: Union[pd.DataFrame, str, Path],
    da_column: str,
) -> list[str]:
    """Return the unique, stripped DAuids from a DataFrame or file path.

    ``da_source`` can be a DataFrame already in memory, or a path to a
    ``.csv`` / ``.parquet`` file containing ``da_column``. Values are coerced
    to string and stripped so that "  35060001 " and "35060001" collapse to
    one entry, and so leading-zero identifiers survive any prior int casting.
    """
    if isinstance(da_source, pd.DataFrame):
        da_df = da_source
    else:
        src = Path(da_source)
        if src.suffix.lower() == ".parquet":
            da_df = pd.read_parquet(src)
        else:
            da_df = pd.read_csv(src)

    return da_df[da_column].dropna().astype(str).str.strip().unique().tolist()


def _cache_paths(
    census_data_path: Path,
    da_list: list[str],
) -> tuple[Path, Path]:
    """Return the (parquet, missing-json) cache paths for a given DA selection.

    The cache key is a 12-char MD5 over the sorted DAuid list, so different
    selections get independent cache files sitting next to the source CSV.
    """
    cache_key = hashlib.md5("|".join(sorted(da_list)).encode("utf-8")).hexdigest()[:12]
    cache_parquet = census_data_path.with_name(
        f"{census_data_path.stem}__da_{cache_key}.parquet"
    )
    cache_missing = cache_parquet.with_suffix(".missing.json")
    return cache_parquet, cache_missing


def _read_cache(
    cache_parquet: Path,
    cache_missing: Path,
) -> tuple[pd.DataFrame, list[str]]:
    """Load a previously-cached census slice and its sidecar missing list."""
    data = pd.read_parquet(cache_parquet)
    missing = json.loads(cache_missing.read_text()) if cache_missing.exists() else []
    return data, missing


def _write_cache(
    data: pd.DataFrame,
    missing: list[str],
    cache_parquet: Path,
    cache_missing: Path,
) -> None:
    """Persist the census slice to Parquet and the missing list to a JSON sidecar."""
    data.to_parquet(cache_parquet, index=False)
    cache_missing.write_text(json.dumps(missing))


def _load_geo_index(
    geo_starting_row_path: Union[str, Path],
    geo_name_col: str,
    line_number_col: str,
) -> pd.DataFrame:
    """Read the Geo_starting_row CSV and return it indexed by geo name.

    The returned frame is sorted by ``line_number_col`` and gains a
    ``_next_line`` column holding the starting line of the next geography —
    together they form the [start, end) range for each geography's block.

    Two CSV-specific points are handled here:
      * Encoding: like the rest of the StatCan release, latin-1 / ISO-8859-1.
        Without this, CSD / CD names with accented characters
        (e.g. "Trois-Rivières", "Québec") mojibake when read as UTF-8.
      * Geo identifier as string: the matching column is a numeric-looking
        identifier (DAuid like "35060001"). Reading it as int would drop any
        leading zeros and silently break joins against the requested DA list.
    """
    geo = pd.read_csv(
        geo_starting_row_path,
        dtype={geo_name_col: str},
        encoding="latin-1",
    )
    geo[geo_name_col] = geo[geo_name_col].str.strip()
    geo = geo.sort_values(line_number_col).reset_index(drop=True)
    geo["_next_line"] = geo[line_number_col].shift(-1)
    return geo.set_index(geo_name_col)


def _resolve_da_line_ranges(
    da_list: list[str],
    geo_by_name: pd.DataFrame,
    line_number_col: str,
) -> tuple[list[tuple[int, float]], list[str]]:
    """Map each DAuid to its [start, end) line range in the census data file.

    Returns a list of (start, end) ranges (end is ``float("inf")`` for the
    last geography in the file) and a list of DAuids that were not found in
    the geo index.
    """
    ranges: list[tuple[int, float]] = []
    missing: list[str] = []
    for da in da_list:
        if da not in geo_by_name.index:
            missing.append(da)
            continue
        start = int(geo_by_name.at[da, line_number_col])
        nxt = geo_by_name.at[da, "_next_line"]
        end = int(nxt) if pd.notna(nxt) else float("inf")
        ranges.append((start, end))
    return ranges, missing


def _merge_ranges(
    ranges: list[tuple[int, float]],
) -> tuple[list[float], list[float]]:
    """Collapse overlapping / adjacent (start, end) ranges into sorted starts/ends.

    Returned as two parallel lists so the skiprows predicate can binary-search
    starts with ``bisect`` in O(log n) per row.
    """
    ranges = sorted(ranges)
    merged: list[list[float]] = [list(ranges[0])]
    for s, e in ranges[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    starts = [r[0] for r in merged]
    ends = [r[1] for r in merged]
    return starts, ends


def _make_skiprows_predicate(
    starts: list[float],
    ends: list[float],
) -> Callable[[Hashable], bool]:
    """Build the ``skiprows`` callable for ``pd.read_csv``.

    pandas passes 0-indexed row numbers (the header is row 0, i.e. line 1).
    A line number N (1-indexed) is kept iff it falls in one of the merged
    ranges; the bisect lookup keeps the per-row check O(log n).
    """

    def should_skip(row_idx: Hashable) -> bool:
        idx = cast(int, row_idx)  # pandas passes int row indices for CSV files
        if idx == 0:
            return False  # keep header
        line_no = idx + 1
        i = bisect.bisect_right(starts, line_no) - 1
        if i < 0:
            return True
        return not (starts[i] <= line_no < ends[i])

    return should_skip


def _read_census_slice(
    census_data_path: Union[str, Path],
    starts: list[float],
    ends: list[float],
    read_csv_kwargs: dict,
) -> pd.DataFrame:
    """Single-pass read of the census CSV, keeping only rows in the merged ranges.

    Applies ``DEFAULT_READ_CSV_KWARGS`` first so caller-supplied kwargs win,
    then renames the six duplicate ``SYMBOL`` columns so each one is bound to
    its preceding count column (SYMBOL_C1, SYMBOL_C2, ...).
    """
    skiprows = _make_skiprows_predicate(starts, ends)
    read_kwargs = {**DEFAULT_READ_CSV_KWARGS, **read_csv_kwargs}
    data = pd.read_csv(census_data_path, skiprows=skiprows, **read_kwargs)
    return data.rename(columns=SYMBOL_RENAME)


def _add_characteristic_depth(data: pd.DataFrame) -> None:
    """Add ``CHARACTERISTIC_DEPTH`` (Int8) derived from leading whitespace.

    CHARACTERISTIC_NAME is indented with two spaces per level to encode the
    hierarchy of the 2,631 published characteristics (e.g. "Total - Age groups"
    at depth 0, "0 to 14 years" at depth 1, "0 to 4 years" at depth 2). The
    whitespace is the ONLY signal of hierarchy in the file — there is no
    separate parent-id column.

    Downstream we want to pivot characteristics into columns and build derived
    features. Two problems arise if we keep the indented name:
      * The same label appears at multiple depths (e.g. "English" shows up
        under mother tongue, language at home, and language at work), so
        pivoting on the raw name silently collides rows.
      * Whitespace in column headers / labels is fragile — Excel exports,
        joins, and string comparisons all tend to drop or corrupt it.

    Capturing depth as its own integer column BEFORE stripping the name lets
    pivots and feature lookups key off CHARACTERISTIC_ID (the stable
    1..2631 identifier) with the cleaned name + depth attached as metadata.

    Also emits a ``UserWarning`` if any row has an odd leading-space count —
    that would indicate either a StatCan format change or in-transit
    corruption (e.g. an editor stripped a space).
    """
    leading_spaces = (
        data["CHARACTERISTIC_NAME"].str.len()
        - data["CHARACTERISTIC_NAME"].str.lstrip().str.len()
    )

    odd_mask = (leading_spaces % 2) != 0
    if odd_mask.any():
        bad_ids = data.loc[odd_mask, "CHARACTERISTIC_ID"].unique().tolist()
        warnings.warn(
            f"Odd leading-space count for CHARACTERISTIC_IDs {bad_ids} — "
            "depth/parent inference may be off for these rows."
        )

    data["CHARACTERISTIC_DEPTH"] = (leading_spaces // 2).astype("Int8")


def _add_parent_characteristic_id(data: pd.DataFrame) -> None:
    """Add ``PARENT_CHARACTERISTIC_ID`` (Int16, nullable) by walking the depth tree.

    The 2,631 characteristics form a tree, but the file only encodes the
    parent link implicitly via indent depth. Walk the (id, depth) pairs in
    file order with a stack: when we see a row at depth d, its parent is the
    most recent row whose depth is < d. Pop the stack until the top has
    depth < d, record the top as the parent, then push the current row.

    The hierarchy is identical for every geography in the file (same 2,631
    characteristics in the same order), so we compute the map once from one
    geography's rows and broadcast it via ``.map()``.

    Requires ``CHARACTERISTIC_DEPTH`` to be present — call
    ``_add_characteristic_depth`` first.
    """
    first_geo = data["DGUID"].iloc[0]
    sample = data.loc[
        data["DGUID"] == first_geo,
        ["CHARACTERISTIC_ID", "CHARACTERISTIC_DEPTH"],
    ]
    parent_map: dict[int, int] = {}
    stack: list[tuple[int, int]] = []  # (depth, characteristic_id)
    for cid, depth in zip(sample["CHARACTERISTIC_ID"], sample["CHARACTERISTIC_DEPTH"]):
        cid_i, depth_i = int(cid), int(depth)
        while stack and stack[-1][0] >= depth_i:
            stack.pop()
        if stack:
            parent_map[cid_i] = stack[-1][1]
        stack.append((depth_i, cid_i))

    # `.map(dict)` works at runtime but the pandas stubs only declare Callable
    # overloads — wrap with `dict.get` so the call is unambiguously a Callable.
    # Missing keys (depth-0 rows with no parent) come back as None, which the
    # nullable Int16 cast then promotes to <NA>.
    data["PARENT_CHARACTERISTIC_ID"] = (
        data["CHARACTERISTIC_ID"].map(parent_map.get).astype("Int16")
    )


# =============================================================================
# COLUMN REFERENCE
# A plain-English guide to every column in the returned DataFrame.
# =============================================================================

COLUMN_REFERENCE = """
COLUMN REFERENCE — Census Profile, 2021 (98-401-X2021006)
===============================================================================

GEOGRAPHY IDENTIFIERS
---------------------
CENSUS_YEAR     : Reference year of the Census (Int16). For this release: 2021.

DGUID           : Dissemination Geography Unique Identifier (string, ~20 chars).
                  Globally unique across all Statistics Canada geographies. Format:
                  YYYY + Type + Schema + UID (e.g. "2021A00073506...").
                  Use as the canonical join key when combining geographies of
                  different levels.

ALT_GEO_CODE    : Alternative geographic code (string). Province/territory two-digit
                  code, CSDuid, DAuid, etc. — depends on GEO_LEVEL. Stored as string
                  to preserve leading zeros (e.g. "01" for NL).

GEO_LEVEL       : Type of geography this row describes (string), e.g. "Country",
                  "Province", "Census subdivision", "Dissemination area".
                  For DA-filtered loads this should be uniformly "Dissemination area".

GEO_NAME        : Human-readable name of the geography (string). For DAs this is the
                  8-char DAuid; for higher levels it's a place name (e.g. "Toronto").

QUALITY METRICS
---------------
TNR_SF          : Total Non-Response rate, Short Form (Float64, percentage).
                  Share of in-scope private dwellings that did not return a usable
                  short-form questionnaire. Higher = lower confidence in counts.

TNR_LF          : Total Non-Response rate, Long Form (Float64, percentage).
                  Same as TNR_SF but for the 2A-L long-form sample. Long-form data
                  drives most rate/income/education characteristics.

DATA_QUALITY_FLAG : 5-digit string flag (kept as string to preserve leading zeros).
                  Each digit is a separate quality indicator from the StatCan meta:
                    digit 1 — incomplete enumeration / suppression flag
                    digit 2 — short-form non-response above threshold
                    digit 3 — long-form non-response above threshold
                    digit 4 — global non-response thresholding
                    digit 5 — additional quality / suppression marker
                  "00000" = no quality concerns. Higher digits flag specific issues
                  documented in the *_English_meta.txt file accompanying the release.

CHARACTERISTIC COLUMNS
----------------------
CHARACTERISTIC_ID    : Stable integer identifier 1..2631 (Int16). The recommended
                       key for pivots and feature lookups — never changes across
                       geographies, and is robust to label whitespace / renaming.

CHARACTERISTIC_NAME  : Cleaned (whitespace-stripped) characteristic label (string).
                       Same label can appear at multiple depths (e.g. "English"
                       under mother tongue, language at home, and language at work),
                       so prefer CHARACTERISTIC_ID for unique matching.

CHARACTERISTIC_NOTE  : Footnote reference number (Int16, nullable). Points into the
                       footnotes section of the *_English_meta.txt file.

CHARACTERISTIC_DEPTH : Derived. Indentation depth in the characteristic tree (Int8).
                       0 = top-level header (e.g. "Total - Age groups"),
                       1 = first level breakdown (e.g. "0 to 14 years"),
                       2 = sub-breakdown (e.g. "0 to 4 years"), etc.

PARENT_CHARACTERISTIC_ID : Derived. CHARACTERISTIC_ID of the immediate parent in the
                       tree (Int16, <NA> for depth-0 rows). Computed by walking the
                       (id, depth) sequence with a stack — see code for details.
                       Useful for: rolling sub-categories up to their group, sanity
                       checks that a child's count <= parent's count, drill-down UIs.

COUNT COLUMNS (population counts)
---------------------------------
C1_COUNT_TOTAL  : Total count for this characteristic (Float64, nullable).
C2_COUNT_MEN+   : Count for "Men+" (men and non-binary persons assigned this category
                  per the 2021 gender concept).
C3_COUNT_WOMEN+ : Count for "Women+" (women and non-binary persons assigned this
                  category). C2 + C3 may not exactly equal C1 due to the +
                  attribution rules; consult the meta file for exact semantics.

RATE COLUMNS (percentages, rates, medians, averages — depends on characteristic)
--------------------------------------------------------------------------------
C10_RATE_TOTAL  : "Rate" / derived value for the total population (Float64).
                  Despite the name, this column holds whatever derived value the
                  characteristic produces — could be a percentage (e.g. unemployment
                  rate), a median (e.g. median household income), or an average
                  (e.g. average age). Interpret in context of CHARACTERISTIC_NAME.
C11_RATE_MEN+   : Same as C10_RATE_TOTAL, restricted to Men+.
C12_RATE_WOMEN+ : Same as C10_RATE_TOTAL, restricted to Women+.

SYMBOL COLUMNS (data-quality flags, one per count/rate column)
--------------------------------------------------------------
SYMBOL_C1, SYMBOL_C2, SYMBOL_C3, SYMBOL_C10, SYMBOL_C11, SYMBOL_C12

These are renamed from the six identical "SYMBOL" headers in the raw file. Each
symbol applies to the count/rate column with the matching number. Possible values:

    ""     : (blank) value is reliable, no flag.
    "..  " : Not available for this geographic area.
    "... " : Not applicable (concept does not apply for this row).
    "E"    : Use with caution — coefficient of variation 16.6%-33.3%.
    "F"    : Too unreliable to publish — coefficient of variation > 33.3%.
             The corresponding count/rate is suppressed (NaN).
    "r"    : Revised since the previous release.
    "x"    : Suppressed to meet confidentiality requirements (small cell counts
             that could identify an individual). Count/rate will be NaN.
    "rE"   : Revised AND use with caution (combination of "r" and "E").

When building features, prefer to drop or impute rows where the symbol is "F" or
"x" (the underlying value is unreliable or missing); rows flagged "E" can be
kept but should be tagged so downstream models can downweight them.
"""


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

if __name__ == "__main__":

    sample = pd.DataFrame({"DAuid": ["35060001", "35060002", "99999999"]})

    df, missing = load_census_rows_by_da(
        da_source=sample,
    )

    print(f"Loaded {len(df):,} rows for {sample['DAuid'].nunique() - len(missing)} DAs")
    print(f"Missing DAuids: {missing}")
    print(df.head())
