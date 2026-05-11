"""Address parsing and geocoding package.

Provides a full end-to-end address-parsing pipeline and individual step
functions for street-name matching, street-number extraction, and
Nominatim-based geocoding.

Quick start
-----------
Run the complete pipeline in one call::

    from src.feature_eng.address_parser import parse_address

    df = parse_address(df)

Individual pipeline steps are also importable for selective use::

    from src.feature_eng.address_parser import add_street_name, add_street_number

Geocoding utility::

    from src.feature_eng.address_parser import geocode_address

Sub-modules
-----------
address_main
    Pipeline orchestrator — :func:`parse_address`, :func:`add_street_name`,
    :func:`add_street_number`.
address_metadata
    Nominatim geocoding with SQLite-backed caching — :func:`geocode_address`,
    :func:`setup_db`.
address_loader
    Loads the address-ranges master table (Parquet-cached).
preprocess_address_ranges
    Cleans and normalises the raw address-ranges table.
street_name_parser
    Fuzzy street-name matching against the canonical lookup.
street_number_parser
    Street-number extraction and range validation.
"""

from src.feature_eng.address_parser.address_main import (
    parse_address,
    add_street_name,
    add_street_number,
)
from src.feature_eng.address_parser.address_metadata import (
    geocode_address,
    setup_db,
)

__all__ = [
    "parse_address",
    "add_street_name",
    "add_street_number",
    "geocode_address",
    "setup_db",
]
