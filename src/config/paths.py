from pathlib import Path

# project/
#   src/config/paths.py  -> parents[2] is project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILE_NAME = "data_extract_new.txt"
ADD_NAME = "address_ranges_can_wide.txt"
AGEFSA_NAME = "AgeFSA.csv"
PROCESSED_NAME = "df_new.parquet"
CENSUS_ENRICHED_NAME = "df_deduped_census.parquet"  # output of the census enrichment pipeline
PCCF_FILENAME = "pccf_fccp_V2503_2021.txt"
PCCF_RETIRED_FILENAME = "pccf_retired_fccp_retraite_V2503_2021.txt"
SURVEY_DATA = "98-401-X2021006_English_CSV_data_Ontario.csv"
SURVEY_STARTING_ROW = "98-401-X2021006_Geo_starting_row_Ontario.csv"

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
EXTERNAL_DIR = DATA_DIR / "external"
PROCESSED_DIR = DATA_DIR / "processed"

FILE_DIR = RAW_DIR / FILE_NAME
ADDRESS_DIR = RAW_DIR / ADD_NAME
AGEFSA_DIR = EXTERNAL_DIR / AGEFSA_NAME
SURVEY_DIR = EXTERNAL_DIR / SURVEY_DATA
SURVEY_ROW_DIR = EXTERNAL_DIR / SURVEY_STARTING_ROW
CHECKPOINT_DIR = PROCESSED_DIR / PROCESSED_NAME

# NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


# DB CONFIG
DB_PATH: Path = DATA_DIR / "osm_cache.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

USER_AGENT: str = "mosi.saneii@gmail.com"  # REQUIRED by Nominatim policy
BASE_URL: str = "https://nominatim.openstreetmap.org/search"

# Model artifacts
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_CACHE_DIR = ARTIFACTS_DIR / "model_cache"
