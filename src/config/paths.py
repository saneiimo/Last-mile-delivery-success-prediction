from pathlib import Path

# project/
#   src/config/paths.py  -> parents[2] is project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILE_NAME = "data_extract_new.txt"
ADD_NAME = "address_ranges_can_wide.txt"
AGEFSA_NAME = "AgeFSA.csv"
PROCESSED_NAME = "df_new.parquet"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FILE_DIR = RAW_DIR / FILE_NAME
ADDRESS_DIR = RAW_DIR / ADD_NAME
PROCESSED_DIR = DATA_DIR / "processed"
AGEFSA_DIR = DATA_DIR / "external" / AGEFSA_NAME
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
