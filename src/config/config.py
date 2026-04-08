from __future__ import annotations
from datetime import time
import re


# Minimal daily workflow (solo work)
# git status
# git add ./ git add -p

# y - stage this hunk
# n - do not stage this hunk
# q - quit; do not stage this hunk or any remaining ones
# a - stage this hunk and all later hunks in the file
# d - do not stage this hunk or any later hunks in the file
# K - leave this hunk undecided, see previous undecided hunk
# j - leave this hunk undecided, see next undecided hunk
# J - leave this hunk undecided, see next hunk
# g - select a hunk to go to
# / - search for a hunk matching regex
# s - split the current hunk into smaller hunks
# e - manually edit the current hunk
# p - print the current hunk again
# ? - show help

# git commit -m "what changed"
# git push


TRAIN_VAL_TEST = [0.7, 0.15, 0.15]
DATE_COL = "event_date"
DELIVERY_FLAG_COL = "ifDelivery"
FAILED_FLAG_COL = "ifFailed_dlvry"

COLS_TO_DROP = [
    "stop_id",
    "event_code",
    "event_reason_code",
    "event_description",
    "location_code",
    "location_code_description",
    "barcode_delivery_time",
    "barcode_shipment_type",
    "barcode_delivery_type",
    "barcode_diversion_code",
    "revised_product_code",
    "destination_low_density_indicator",
    "weight",
    "weight_unit",
    "length",
    "width",
    "height",
    "measurement_unit",
]

SLEEP_SECONDS: float = 1.05  # Respect rate limit (max 1 req/sec recommended)
EVENT_DATETIME_FORMAT: str = "%Y-%m-%d %H:%M:%S"
# Inclusive daily time window used to filter delivery attempts by time of day.
# START_TIME = time(9, 0)
# END_TIME = time(17, 0)
START_TIME = time(8, 0)  # None
END_TIME = time(19, 0)  # None

# Used to round lat/lon to a fixed decimal points
LATLON_PREC = 5

# Bayesian smoothing and rolling feature calculation parameters
GLOBAL_PRIOR_KEY = "global"
ROLLING_FEATURES = {
    "terminal": ["terminal_id"],
    "FSA": ["FSA"],
    "p_code": ["postal_code"],
    "street": ["prov", "municip_nam", "full_street_name"],
    "building": ["prov", "municip_nam", "full_street_name", "street_num_numeric"],
    "route": ["terminal_id", "route_id"],
    "dow": ["event_day_name"],
    GLOBAL_PRIOR_KEY: [],
}

# Per-feature rolling-source policy.
# True  -> compute rolling stats on "good addresses" only:
#          good_mask = df["street_nam"].notna() & df["street_num_status"].eq("OK")
# False -> compute rolling stats on all rows.
# Note: regardless of compute source, features are merged back onto the full dataframe.
ROLLING_DROP_POLICY = {
    "terminal": False,
    "FSA": False,
    "p_code": True,
    "street": True,
    "building": True,
    "route": False,
    "dow": False,
    GLOBAL_PRIOR_KEY: False,
}
ALPHA = {
    "terminal": 50.0,
    "FSA": 30.0,
    "p_code": 20.0,
    "street": 10.0,
    "building": 5.0,
    "route": 25.0,
    "dow": 50,
}
# Used in computing SE(fail_rate) and log(deliveries)
# for the first day of data, global deliveries is 0, so it is used to avoid
# division by zero that leads to inf SE.
ALPHA_N_GLOBAL = 5

TIME_WINDOWS = [None, 1, 3, 7, 10]


# If your province column sometimes has full names, map them to 2-letter codes.
PROV_NAME_TO_CODE = {
    "ONTARIO": "ON",
    "QUEBEC": "QC",
    "BRITISH COLUMBIA": "BC",
    "ALBERTA": "AB",
    "MANITOBA": "MB",
    "SASKATCHEWAN": "SK",
    "NOVA SCOTIA": "NS",
    "NEW BRUNSWICK": "NB",
    "NEWFOUNDLAND AND LABRADOR": "NL",
    "PRINCE EDWARD ISLAND": "PE",
    "YUKON": "YT",
    "NORTHWEST TERRITORIES": "NT",
    "NUNAVUT": "NU",
}


SUCCESSFUL_REASON_CODE = [
    "SIGNATURE_RECV",
    "SIGNATURE_RECV_BULK",
]

FAILURE_REASON_CODE = [
    "NEXT_DAY",
    "SAME_DAY",
    "LEFT_MSG",
    "NOT_HOME",
    "NO_ADULT_TO_SIGN",
    "NO_ANSWER",
    #    "DOOR_DOCK_NOT_AVAIL",
    #    "NEED_DELIV_DATE",
    #    "NO_ACCESS",
    "NO_RECEIVER_AVAILABLE",
    "NO_RECEIVER",
]

DLV_PCKP_CODES = [
    "Delivery",
    "Regular Pickup",
    "Courier Pickup",
    "Delivery - COS DG",
    "Adhoc Pickup",
    "6 - Door Knocker Left",
    "Delivery - ASR - NO COS",
    "Adhoc Pickup With Delivery",
    "Regular Bulk Hub Express Pickup",
    "1 - Closed",
    "8 - Appointment Required",
    "Closed",
    "Not at Home",
    "ASR Undeliverable",
    "Not Accessible",
    "I know they are closed",
    "Picked up while l delivered",
]


# # Infohub reason codes treated as successful outcomes.
# sccss_evnt = ["SIGNATURE_RECV", "ADHOC"]

# # Scan Event values treated as delivery attempts.
# dlvry_evnt = [
#     "Delivery",
#     "Delivery - COS DG",
#     "6 - Door Knocker Left",
#     "Delivery - ASR - NO COS",
#     "1 - Closed",
#     "8 - Appointment Required",
#     "Closed",
#     "Not at Home",
#     "ASR Undeliverable",
#     "Not Accessible",
#     "I know they are closed",
# ]

# # Service Type values treated as pickup-related.
# pckup_evnt = [
#     "Call In Pickup",
#     "Regular Pickup",
#     "Regular Bulk Pickup (Express)",
#     "Bulk Pickup",
# ]


# exc_evnt = [
#     "Loaded for Delivery",
#     "20 - Out For Delivery",
#     "Out For Delivery",
#     "Job List Clearing",
#     "Unloaded from Vehicle",
#     "REMOVED",
#     "Cancelled by Cust",
#     "Nothing to pickup",
#     "Not My Route",
# ]

# Create normalization mappings for common street types and directions
# These are standardized abbreviations - add more as needed
STREET_DIR_MAPPING = {
    # English cardinal
    "EAST": "E",
    "WEST": "W",
    "NORTH": "N",
    "SOUTH": "S",
    # English intercardinal
    "NORTHEAST": "NE",
    "NORTHWEST": "NW",
    "SOUTHEAST": "SE",
    "SOUTHWEST": "SW",
    "NORTH EAST": "NE",
    "NORTH WEST": "NW",
    "SOUTH EAST": "SE",
    "SOUTH WEST": "SW",
    # French cardinal
    "EST": "E",
    "OUEST": "O",
    "NORD": "N",
    "SUD": "S",
    # French intercardinal
    "NORD-EST": "NE",
    "NORD EST": "NE",
    "NORD OUEST": "NO",
    "NORD-OUEST": "NO",
    "SUD-EST": "SE",
    "SUD EST": "SE",
    "SUD OUEST": "SO",
    "SUD-OUEST": "SO",
    "NOREST": "NE",
    "NORDOUEST": "NO",
    "SUDEST": "SE",
    "SUDOUEST": "SO",
}

STREET_TYP_MAPPING = {
    # Core street types
    "STREET": "ST",
    "ROAD": "RD",
    "AVENUE": "AVE",
    "BOULEVARD": "BLVD",
    "DRIVE": "DR",
    "COURT": "CRT",
    "CRESCENT": "CRES",
    "CRESENT": "CRES",  # common typo of CRESCENT
    "CIRCLE": "CIR",
    "LANE": "LN",
    "PLACE": "PL",
    "TERRACE": "TER",
    # Major roads
    "HIGHWAY": "HWY",
    "PARKWAY": "PKY",
    "FREEWAY": "FWY",
    "EXPRESSWAY": "EXPY",
    "BYPASS": "BYP",
    "ROUTE": "RTE",
    # Community / residential
    "HEIGHTS": "HTS",
    "GARDENS": "GDNS",
    "PROMENADE": "PROM",
    "LOOKOUT": "LKOUT",
    "ESTATES": "EST",
    # Landscape / geography
    "MOUNTAIN": "MTN",
    # Urban / civic
    "CENTRE": "CTR",
    "CENTER": "CTR",
    # Infrastructure
    "BRIDGE": "BR",
    "SIDEROAD": "SIDERD",
    "CONCESSION": "CONC",
    "CORNERS": "CRNRS",
    "PATHWAY": "PTWAY",
    "CIRCUIT": "CIRCT",
    "DRIVEWAY": "DRWY",
    "GATEWAY": "GTWY",
    "EXTENSION": "EXTEN",
    "PLATEAU": "PLAT",
    "TURNABOUT": "TRNABT",
    # French (Canada)
    "CROISSANT": "CROIS",
    "RUELLE": "RLE",
    "IMPASSE": "IMP",
    "AUTOROUTE": "AUT",
    "SENTIER": "SENT",
    "TERRASSE": "TSSE",
    "DESSERTE": "DESSTE",
    "CARREFOUR": "CARREF",
}

# ---------------------------------------------------------------------
# Regex patterns for secondary address information
# ---------------------------------------------------------------------
# These patterns remove information that is useful for delivery execution
# but not useful for identifying the base street against the master file.
#
# The intent is to remove things like:
# - suite / unit / apartment numbers
# - room / floor / level info
# - buzzer / entry / gate / access codes
#
# This lets the matcher focus on the street itself rather than building-access
# details that should not influence street-name matching.
SECONDARY_ADDRESS_PATTERNS = [
    # Unit/suite fragments: remove only the label + unit identifier.
    # Examples removed: "UNIT 36-2510", "SUITE-17", "APT #4", "RM 12"
    re.compile(
        r"\b(?:APT|APARTMENT|UNIT|SUITE|STE|ROOM|RM|DEPT|DEPARTMENT|"
        r"PH|PENTHOUSE|BLDG|BUILDING|LOT|TRLR|TRAILER)\b"
        r"\s*[:#\-]?\s*#?\s*[A-Z0-9]+(?:-[A-Z0-9]+)?\b"
    ),
    # Floor/level fragments WITHOUT removing street words like UPPER HIGHLANDS.
    # Examples removed: "FLOOR 2", "FL 3", "LEVEL-4", "BSMT"
    re.compile(
        r"\b(?:FLOOR|FLR|FL|LEVEL|LVL|BASEMENT|BSMT)\b"
        r"(?:\s*[:#\-]?\s*#?\s*[A-Z0-9]+(?:-[A-Z0-9]+)?)?"
    ),
    # Access-code fragments.
    re.compile(
        r"\b(?:BUZZER|BUZ|ENTRY\s+CODE|ENTRYCODE|ACCESS\s+CODE|"
        r"GATE\s+CODE|INTERCOM|DOOR\s+CODE|CODE)\b"
        r"\s*[:#\-]?\s*#?\s*[A-Z0-9\-]+"
    ),
    # Standalone hash-unit fragments.
    re.compile(r"(?<!\w)#\s*[A-Z0-9\-]+\b"),
]


# ---------------------------------------------------------------------------
# Module-level column constants (Used in parse_address.py)
# ---------------------------------------------------------------------------

# Columns that uniquely identify a street record in the address-ranges master table.
LOOKUP_COLUMNS: tuple[str, ...] = (
    "country_cd",
    "prov_stat_cd",
    "municip_nam",
    "fsa",
    "post_cd",
    "street_nam",
    "street_typ",
    "street_dir",
)

# Columns that uniquely identify a declared customer address in delivery attempts.
# Serve as the primary merge key throughout the pipeline.
DELIVERY_ADDRESS_COLUMNS: tuple[str, ...] = (
    "postal_code",
    "address_line",
    "city",
    "province",
)

# Canonical street-name metadata columns appended by add_street_name() to the declared addresses
MATCH_RESULT_COLUMNS: tuple[str, ...] = (
    "prov_stat_cd",
    "municip_nam",
    "street_nam",
    "street_typ",
    "street_dir",
    "match_score",
    "name_score",
)

# Street-name metadata columns expected by add_street_number() in addition to
# DELIVERY_ADDRESS_COLUMNS.  Together they form a unique composite dedup key so
# that addresses matched to different canonical streets are processed
# independently.  Including these does not violate uniqueness because
# add_street_name() appends them per unique declared address and then merges
# them back to the delivery DataFrame.
STREET_NAME_COLUMNS: tuple[str, ...] = MATCH_RESULT_COLUMNS

# Output columns produced by extract_street_num() that are propagated back to
# the delivery DataFrame after the street-number validation step.
STREET_NUMBER_RESULT_COLUMNS: tuple[str, ...] = (
    "street_num_numeric",
    "street_num_flagged",
    "street_num_status",
)
