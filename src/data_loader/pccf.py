import pandas as pd
import os
from src.config.paths import EXTERNAL_DIR, PCCF_FILENAME, PCCF_RETIRED_FILENAME
from pathlib import Path

# =============================================================================
# PCCF LOADER
# Loads the Statistics Canada Postal Code Conversion File (PCCF) as a
# fixed-width text file using the record layout from the official reference
# guide (March 2025 release).
# =============================================================================


# -----------------------------------------------------------------------------
# Fixed-width column specification from Table 4.1 of the reference guide.
# Each tuple is (start_position, end_position) — converted to 0-indexed below.
# Format: (field_name, (start, end)) where start/end are 1-indexed from the doc
# -----------------------------------------------------------------------------
COLSPECS_1INDEXED = [
    ("postal_code",              (1,   6)),
    ("FSA",                      (7,   9)),
    ("PR",                       (10,  11)),
    ("CDuid",                    (12,  15)),
    ("CSDuid",                   (16,  22)),
    ("CSDname",                  (23,  92)),
    ("CSDtype",                  (93,  95)),
    ("CCScode",                  (96,  98)),
    ("SAC",                      (99,  101)),
    ("SACtype",                  (102, 102)),
    ("CTname",                   (103, 109)),
    ("ER",                       (110, 111)),
    ("DPL",                      (112, 115)),
    ("FED13uid",                 (116, 120)),
    ("POP_CNTR_RA",              (121, 124)),
    ("POP_CNTR_RA_type",         (125, 125)),
    ("DAuid",                    (126, 133)),
    ("dissemination_block",      (134, 136)),
    ("Rep_Pt_Type",              (137, 137)),
    ("LAT_PCCF",                 (138, 148)),
    ("LONG_PCCF",                (149, 161)),
    ("SLI",                      (162, 162)),
    ("PCtype",                   (163, 163)),
    ("Comm_Name",                (164, 193)),
    ("DMT",                      (194, 194)),
    ("H_DMT",                    (195, 195)),
    ("Birth_Date",               (196, 203)),
    ("Ret_Date",                 (204, 211)),
    ("PO",                       (212, 212)),
    ("QI",                       (213, 215)),
    ("Source",                   (216, 216)),
    ("POP_CNTR_RA_SIZE_CLASS",   (217, 217)),
]

# Convert 1-indexed (start, end) to 0-indexed (start, end) for pd.read_fwf
colspecs = [(s - 1, e) for _, (s, e) in COLSPECS_1INDEXED]
colnames = [name for name, _ in COLSPECS_1INDEXED]

# Column data types — numeric fields cast explicitly, everything else is string
DTYPES = {
    "LAT_PCCF":  float,
    "LONG_PCCF": float,
    "SLI":  "Int8",   # nullable integer (some records may be blank)
}


def load_pccf(
    filepath: str | Path | None = None,
    retired: bool = False,
    cache: bool = True,
) -> pd.DataFrame:
    """
    Load a PCCF fixed-width text file into a pandas DataFrame.

    Parameters
    ----------
    filepath : str | Path | None
        Optional full path to the .txt file. If not provided, the file is
        selected from ``retired``:
        - ``retired=False`` -> ``PCCF_FILENAME``
        - ``retired=True``  -> ``PCCF_RETIRED_FILENAME``
    retired : bool
        Select which default PCCF file to load when ``filepath`` is ``None``.
        - ``False`` (default): load active/postal-code file ``PCCF_FILENAME``.
        - ``True``: load retired-postal-code file ``PCCF_RETIRED_FILENAME``.
    cache : bool
        If True, reuse or write a Parquet cache beside the source .txt file for
        faster reloads.

    Returns
    -------
    pd.DataFrame
    """
    if filepath is None:
        filename = PCCF_RETIRED_FILENAME if retired else PCCF_FILENAME
        filepath = os.path.join(EXTERNAL_DIR, filename)
    filepath = Path(filepath)
    cache_path = filepath.with_suffix(".parquet")

    if cache and cache_path.exists():
        df = pd.read_parquet(cache_path)
        print("\t\t--> Loaded PCCF from the Parquet file.")
        return df

    df = pd.read_fwf(
        filepath,
        colspecs=colspecs,
        names=colnames,
        dtype=str,          # read everything as string first to avoid truncation
        encoding="latin-1", # Statistics Canada files use latin-1 / ISO-8859-1
        header=None,
    )
    print("\t\t--> Loaded PCCF from the txt file.")
    # Cast numeric columns
    df["LAT_PCCF"]  = pd.to_numeric(df["LAT_PCCF"],  errors="coerce")
    df["LONG_PCCF"] = pd.to_numeric(df["LONG_PCCF"], errors="coerce")
    df["SLI"]  = pd.to_numeric(df["SLI"],  errors="coerce").astype("Int8")

    # Strip whitespace from all string columns
    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda col: col.str.strip())

    if cache:
        df_to_save = df.copy()
        obj_cols = df_to_save.select_dtypes(include="object").columns
        df_to_save[obj_cols] = df_to_save[obj_cols].astype(str)
        df_to_save.to_parquet(cache_path, index=False)

    return df


# =============================================================================
# COLUMN REFERENCE
# A plain-English guide to every column in the DataFrame.
# =============================================================================

COLUMN_REFERENCE = """
COLUMN REFERENCE — PCCF (March 2025 release, linked to 2021 Census geography)
===============================================================================

POSTAL CODE IDENTIFIERS
-----------------------
postal_code     : Six-character Canada Post postal code (format: ANA NAN, e.g. "M5V 2H1").
                  Letters D, F, I, O, Q, U are never used; W and Z only appear in positions 2-6.

FSA             : Forward Sortation Area — first 3 characters of the postal code (e.g. "M5V").
                  Rural FSAs have "0" as the second character (e.g. "K0A"). Urban FSAs have 1-9.

PROVINCE / TERRITORY
--------------------
PR              : Two-digit province/territory code.
                  10=NL  11=PEI  12=NS  13=NB  24=QC  35=ON
                  46=MB  47=SK   48=AB  59=BC   60=YT  61=NT  62=NU

CENSUS GEOGRAPHY (smallest → largest)
--------------------------------------
DAuid           : Dissemination Area unique identifier (8 chars: PR + CD + DA).
                  The DA is the smallest unit with FULL census data (~400-700 dwellings).
                  This is the recommended join key to the 2021 Census profile tables.

dissemination_block : 3-digit code. Combine with DAuid to uniquely ID a Dissemination Block (DB).
                  A DB is bounded on all sides by roads/boundaries. Has population & dwelling
                  counts only — no other census variables are published at this level.
                  Value is "000" when Rep_Pt_Type is 3, 4, or 5 (not geocoded to a DB).

CDuid           : Census Division unique identifier (4 chars). First 2 digits = PR.
                  CDs are groups of municipalities (e.g. counties, regional municipalities).

CSDuid          : Census Subdivision unique identifier (7 chars = PR + CD + CSD).
                  A CSD is essentially a municipality (city, town, township, reserve, etc.).

CSDname         : Name of the census subdivision as of January 1, 2021 (up to 70 chars).

CSDtype         : Abbreviation for the CSD type (e.g. "CY"=City, "TP"=Township, "RGM"=Regional
                  Municipality). Full list in Statistics Canada's 2021 Census Dictionary.

CCScode         : Census Consolidated Subdivision code (3 chars). Combine with CDuid to
                  uniquely identify a CCS, which groups adjacent CSDs for comparability.

CTname          : Census Tract name (7 chars). Only populated inside CMAs and tracted CAs.
                  Non-tracted areas get "99" + 2-digit PR code (e.g. "9935.00" for ON outside CMA).
                  Splits are indicated by the decimal (e.g. CT 0042.01 and 0042.02).

ER              : Economic Region code (2 chars). Combine with PR to uniquely identify.
                  ERs group CSDs for labour market and economic analysis.

DPL             : Designated Place code (4 chars). Combine with PR to uniquely identify.
                  Areas outside a DPL get "99" + PR (e.g. "9935" for areas outside DPLs in ON).

STATISTICAL AREA CLASSIFICATION
---------------------------------
SAC             : Statistical Area Classification code (3 chars).
                  001-995 = CMA or CA unique identifier
                  996     = Strongly influenced zone
                  997     = Moderately influenced zone
                  998     = Weakly influenced zone
                  999     = No influenced zone
                  000     = Territories

SACtype         : Type of Statistical Area Classification.
                  1=CMA  2=Tracted CA  3=Non-tracted CA
                  4=Strongly influenced  5=Moderately influenced
                  6=Weakly influenced    7=No influenced zone  8=Territories

POPULATION CENTRE / RURAL AREA
--------------------------------
POP_CNTR_RA     : Population centre or rural area code (4 chars).
                  Urban codes are unique sequential 4-digit identifiers.
                  Rural area codes = "99" + 2-digit PR (e.g. "9946" for rural MB).
                  "0000" when Rep_Pt_Type is 3, 4, or 5.

POP_CNTR_RA_type: Relationship of the pop centre to CMA/CA structure.
                  1=Core  2=Fringe  3=Rural area inside CMA/CA
                  4=Pop centre outside CMA/CA  5=Rural area outside CMA/CA
                  6=Secondary core  9=Unknown
                  "9" when Rep_Pt_Type is 3, 4, or 5.

POP_CNTR_RA_SIZE_CLASS : Size class of the population centre or rural area.
                  0=Unknown  1=Rural area
                  2=Small pop centre (1,000-29,999)
                  3=Medium pop centre (30,000-99,999)
                  4=Large urban pop centre (100,000+)
                  "0" when Rep_Pt_Type is 3, 4, or 5.

FEDERAL ELECTORAL DISTRICT
---------------------------
FED13uid        : Federal Electoral District unique identifier — 2013 Representation Order
                  (5 chars). First 2 digits = PR.

GEOCODING COORDINATES
----------------------
LAT_PCCF        : Latitude in decimal degrees of the representative point. What this
                  represents depends on Rep_Pt_Type (see below). NOT necessarily the
                  centroid of the postal code — it's the centroid of the lowest-level
                  geographic area the postal code was geocoded to.

LONG_PCCF       : Longitude in decimal degrees (negative = west of prime meridian).

Rep_Pt_Type     : Identifies the geographic level of the representative point (and thus
                  the precision of LAT/LONG).
                  1=Blockface (most precise — midpoint along one side of a city block)
                  2=Dissemination Block
                  3=Dissemination Area
                  4=Census Subdivision
                  5=Province/Territory (least precise)

POSTAL CODE FLAGS
------------------
SLI             : Single Link Indicator. Use this to get exactly ONE record per postal code.
                  1 = the primary/best record for this postal code (use this row)
                  0 = a secondary record (postal code straddles multiple geographic areas)
                  Filter df[df["SLI"] == 1] for a one-to-one postal code → geography mapping.

PCtype          : Type of addresses the postal code serves.
                  0=Unknown  1=Street address (letter carrier)  2=Street address (route service)
                  3=Post office box  4=Route service  5=General delivery

DMT             : Delivery Mode Type — how mail is delivered.
                  A=Blockface address  B=Apartment building  E=Business building
                  G=Large volume receiver  H=Rural route  J=General delivery
                  K=PO box (not community mailbox)  M=Large volume PO box
                  T=Suburban service  W=Rural postal code (second digit of FSA is "0")
                  X=Mobile route  Z=Retired (no further delivery)

H_DMT           : Historic Delivery Mode Type — the previous DMT value. If unknown,
                  contains the same value as DMT.

CANADA POST METADATA
---------------------
Comm_Name       : Community name as defined by Canada Post — the city/town/village recognized
                  as a valid mailing address (up to 30 chars).

Birth_Date      : Date the postal code became effective (format: YYYYMMDD).
                  Codes created before December 1992 all have Birth_Date = "19921220".

Ret_Date        : Date the postal code was retired (format: YYYYMMDD).
                  Active postal codes have Ret_Date = "19000001" (sentinel value).
                  Note: some postal codes have been retired and later reintroduced.

PO              : Delivery installation flag.
                  0=Coded to the area serviced by the postal code (normal)
                  1=Coded to a post office or postal installation
                  2=Unknown

QUALITY INDICATORS
-------------------
QI              : 3-character Quality Indicator (QI_1 + QI_2 + QI_3) from automated geocoding.
                  "AAA" = highest confidence,  "CCC" = lowest confidence.

                  QI_1 (char 1) — confidence the postal code is in the correct CSD:
                    A=Good, verifiable geocoding
                    B=Good, based on 2021 Census search area
                    C=Satisfactory approximation (place name match to CSD only)
                    N=Unknown

                  QI_2 (char 2) — confidence of match to the correct street:
                    A=Good, matched on street name + type + direction
                    B=Good, matched on street name + type only
                    C=Satisfactory, matched on street name only (or name + direction)
                    N=Unknown / not applicable (PCtype 3/4/5 with PO=0 or 2)

                  QI_3 (char 3) — confidence of match to the correct address range:
                    A=Good, parity matched on both sides of the street
                    B=Good, parity matched on one side only
                    C=Satisfactory, parity not matched but ranges overlap
                    N=Unknown / not applicable (PCtype 3/4/5 with PO=0 or 2)

Source          : Primary geocoding method used for this record.
                  1=Automated geocoding to Census geography
                  2=Geocoded using Census response
                  3=Converted from previous Census geography
                  4=Manually geocoded
                  5=Geocoded using lat/lon coordinates
                  6=Geocoded using imputation match


# =============================================================================
# NOTE: DUPLICATE SLI=1 RECORDS WHEN CONCATENATING ACTIVE + RETIRED FILES
# =============================================================================
#
# Within each file individually, SLI=1 is guaranteed to be unique per postal
# code — there will always be exactly one SLI=1 record per postal code in the
# active file, and exactly one per postal code (per retirement date) in the
# retired file.
#
# However, if you concatenate both files and filter to SLI=1, you CAN get two
# rows for the same postal code. This happens when a postal code has been
# retired and later reintroduced by Canada Post (possibly at a different
# location). In that case:
#   - The retired file contains the old record with SLI=1
#   - The active file contains the new record with SLI=1
#   - The two rows may point to DIFFERENT geographic areas (different DAuid,
#     different LAT/LONG), because the reintroduced postal code may serve a
#     different location than the original
#
# For most use cases (enriching active delivery data with census variables),
# you should join against the active file only and ignore the retired file.
# The retired file is only relevant for historical analysis or when working
# with older datasets that may reference decommissioned postal codes.
#
# If a postal code in your delivery data has no match in the active file, it
# likely means Canada Post has retired it — this is a useful data quality
# signal worth logging or flagging rather than silently dropping.
# ====================


"""


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

if __name__ == "__main__":
    pccf_path = os.path.join(EXTERNAL_DIR, PCCF_FILENAME)
    print(f"Loading PCCF from: {pccf_path}")

    df = load_pccf(pccf_path)

    print(f"Loaded {len(df):,} records, {df['postal_code'].nunique():,} unique postal codes")
    print(df.head())

    # --- Common use case: one record per postal code, linked to DA ---
    # Filter to the single best geographic link per postal code
    df_single = df[df["SLI"] == 1].copy()
    print(f"\nAfter SLI=1 filter: {len(df_single):,} records")

    # Print column reference
    print(COLUMN_REFERENCE)