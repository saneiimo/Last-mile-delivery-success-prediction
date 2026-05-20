"""
Configuration constants for the census feature engineering sub-package.

All characteristic ID → midpoint mappings and default column lists live here.
Nothing is hardcoded elsewhere in this sub-package — downstream modules import
from this file so that tuning (e.g. extending income brackets) requires only a
single edit.

Characteristic IDs
------------------
The 2021 Census Profile (98-401-X2021006) assigns a stable integer
CHARACTERISTIC_ID (1–2631) to each published statistic.  These IDs do not
change across geographies, making them the recommended join key for pivots and
feature lookups (unlike CHARACTERISTIC_NAME, which can appear at multiple
hierarchy depths with different meanings).

References
----------
* Statistics Canada, 2021 Census Profile (98-401-X2021006)
* Statistics Canada, PCCF Reference Guide, March 2025 release
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# PCCF geocoding
# ---------------------------------------------------------------------------

# Default columns to pull from the PCCF and attach to the delivery DataFrame.
# ``postal_code`` is the join key; ``DAuid`` links to the census profile;
# ``LAT_PCCF`` / ``LONG_PCCF`` are the representative-point coordinates;
# ``Rep_Pt_Type`` signals how precisely the postal code was geocoded
# (1=blockface, 2=DA, 3=CSD, etc.).
DEFAULT_PCCF_COLS: list[str] = [
    "postal_code",
    "DAuid",
    "LAT_PCCF",
    "LONG_PCCF",
    "Rep_Pt_Type",
]

# ---------------------------------------------------------------------------
# Age bracket midpoints  (CHARACTERISTIC_IDs → midpoint age in years)
# ---------------------------------------------------------------------------
# IDs 10–12  : ages 0–14   (three 5-year brackets)
# IDs 14–23  : ages 15–64  (ten 5-year brackets)
# IDs 25–33  : ages 65–99+ (nine 5-year brackets, last one open-ended)
#
# ID 33 ("100 years and over") is capped at 102.5 to limit leverage on the
# variance calculation; the exact cap is a modelling choice rather than a
# census definition.
AGE_BRACKET_MIDPOINTS: dict[int, float] = {
    10: 2.5,   11: 7.5,   12: 12.5,                                    # 0–14
    14: 17.5,  15: 22.5,  16: 27.5,  17: 32.5,  18: 37.5,  19: 42.5,  # 15–44
    20: 47.5,  21: 52.5,  22: 57.5,  23: 62.5,                         # 45–64
    25: 67.5,  26: 72.5,  27: 77.5,  28: 82.5,                         # 65–84
    30: 87.5,  31: 92.5,  32: 97.5,  33: 102.5,                        # 85+
}

# ---------------------------------------------------------------------------
# Income bracket midpoints  (CHARACTERISTIC_IDs → midpoint income in CAD)
# ---------------------------------------------------------------------------
# IDs 158–167 : $0–$99,999  (ten $10,000-wide brackets)
# ID  168     : "$100,000 and over" — EXCLUDED because it is the sum of
#               IDs 169 + 170, so including it would double-count the 100k+
#               population in the weighted average.
# ID  169     : $100,000–$149,999  → midpoint $125,000
# ID  170     : "$150,000 and over" — open-ended; capped at $175,000 to
#               limit leverage, analogous to the age-bracket cap above.
INCOME_BRACKET_MIDPOINTS: dict[int, float] = {
    158:   5_000,
    159:  15_000,
    160:  25_000,
    161:  35_000,
    162:  45_000,
    163:  55_000,
    164:  65_000,
    165:  75_000,
    166:  85_000,
    167:  95_000,
    169: 125_000,
    170: 175_000,  # open-ended; capped for variance stability
}

# ---------------------------------------------------------------------------
# Household-size bracket midpoints  (CHARACTERISTIC_IDs → persons per HH)
# ---------------------------------------------------------------------------
# IDs 51–54 : 1–4 persons (exact counts)
# ID  55    : "5 or more persons" — capped at 6 (a pragmatic midpoint for
#             the open-ended upper tail; most large households in the census
#             data are 5–6 persons).
HH_SIZE_MIDPOINTS: dict[int, float] = {
    51: 1.0,
    52: 2.0,
    53: 3.0,
    54: 4.0,
    55: 6.0,  # "5 or more"; capped at 6
}

# ---------------------------------------------------------------------------
# Point-estimate characteristic IDs
# ---------------------------------------------------------------------------
# These IDs are used by build_census_features() to pull a single numeric value
# per DA directly from the census profile, rather than aggregating brackets.
#
# Each entry is: (CHARACTERISTIC_ID, human-readable label used in comments)
CHAR_ID_POP_DENSITY:         int = 6    # Population density per km²
CHAR_ID_TOTAL_DWELLINGS:     int = 4    # Total private dwellings
CHAR_ID_OCC_DWELLINGS:       int = 5    # Occupied private dwellings
CHAR_ID_APT_5PLUS_RATE:      int = 47   # Apartments (5+ storeys) rate (C10)
CHAR_ID_HH_1PERSON_RATE:     int = 51   # 1-person households rate (C10)
CHAR_ID_HH_SIZE_AVG:         int = 57   # Average household size (C1)
CHAR_ID_MARRIED_RATE:        int = 59   # Married / common-law rate (C10/C11/C12)
CHAR_ID_MARKET_INCOME_RATE:  int = 149  # % with market income (C1/C2/C3)
CHAR_ID_GOV_TRANSFERS_RATE:  int = 151  # % receiving govt transfers (C1/C2/C3)
CHAR_ID_AGE_AVG:             int = 39   # Average age (C1/C2/C3)
CHAR_ID_PCT_0_TO_14:         int = 35   # % aged 0–14 (C1 distribution)
CHAR_ID_INCOME_MEDIAN:       int = 113  # Median total income (C1/C2/C3)
