import sys
import os
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.getcwd()

from src.config.paths import PROCESSED_DIR
from src.data_loader.checkpoint_io import (
    _save_checkpoint,
    _save_labels,
    _load_checkpoint,
    _load_labels,
)
from src.config.config_validation import validate_config

PROCESSED_NAME = "df_2603029.parquet"
processed_path = PROCESSED_DIR / PROCESSED_NAME

if processed_path.is_file():
    df = _load_checkpoint(processed_path)
    delivery_labels, failed_labels, rate_labels = _load_labels(processed_path)

else:
    print("No checkpoint found:")
    validate_config()
    from src.data_loader.data_loader import load_infohub_data
    from src.data_loader.preprocessing import clean_data
    from src.feature_eng.feature_main import build_features

    df = load_infohub_data(cache=True, num_days=None)
    print(df.shape)
    df = clean_data(df, start_time=None, end_time=None)  # Skipping filtering by time
    print(df.shape)
    df = build_features(df)
    print(df.shape)
    # from src.config.paths import ADDRESS_DIR
    # address_df_ = pd.read_csv(ADDRESS_DIR, delimiter="|", low_memory=False)
    # from src.feature_eng.address_parser.address_loader import load_address_ranges
    # address_df = load_address_ranges(cache=True)
    # from src.feature_eng.address_parser.preprocess_address_ranges import preprocess_address_ranges
    # address_df = preprocess_address_ranges(address_df)
    # from src.feature_eng.parse_address import add_street_name, add_street_number
    # df_st_name = add_street_name(df, address_ranges_df=address_df)
    # df_st_num = add_street_number(df_st_name, address_ranges_df=address_df)
    from src.feature_eng.parse_address import parse_address

    df = parse_address(df, drop_bad_addresses=False, drop_weekends=True)
    print(df.shape)
    from src.feature_eng.rolling_features import add_rolling_fail_rates

    df = add_rolling_fail_rates(df)
    delivery_labels = []
    failed_labels = []
    rate_labels = []
    print(df.shape)
    _save_checkpoint(df, processed_path)
    _save_labels(delivery_labels, failed_labels, rate_labels, processed_path)

    # import importlib
# importlib.reload(src.data_loader)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

# Set option to display all columns
pd.set_option("display.max_columns", None)
# To revert to the default display settings
# pd.reset_option('display.max_columns')

# from src.feature_eng.address_parser.address_loader import load_address_ranges
# address_df = load_address_ranges(cache=True)
# Using ALPHA to compute smoothed fail rates for all rolling features
from src.feature_eng.rolling_features import smooth_fail_rates, add_logit_and_se

df, delivery_labels, failed_labels, rate_labels = smooth_fail_rates(df)
df, logit_cols, se_cols, log_count_cols = add_logit_and_se(
    df, rate_labels=rate_labels, delivery_labels=delivery_labels
)

# Dropping scans which were potentially done in the depot
from src.data_loader.preprocessing import filter_by_time_window
from datetime import time

START_TIME = time(8, 0)
END_TIME = time(19, 0)
df = filter_by_time_window(df, START_TIME, END_TIME)
# Recalculating route order seq num and progress ratio after dropping depot scans
from src.feature_eng.feature_main import add_route_sequence_features

df = add_route_sequence_features(df)


priority_cols = [
    "event_date",
    "ifFailed_dlvry",
    "pin",
    "if_attempted",
    "terminal_id",
    "route_id",
    "seq_num",
    "route_progress_ratio",
    "postal_code",
    "address_line",
    "street_num_numeric",
    "full_street_name",
    "street_nam",
    "street_typ",
    "street_dir",
    "match_score",
    "name_score",
    "street_num_flagged",
    "street_num_status",
    "municip_nam",
    "city",
    "prov",
    "province",
    "gps_latitude",
    "gps_longitude",
    "event_code",
    "event_reason_code",
    "event_description",
    "event_datetime",
    "event_day_name",
    "dow",
    "is_weekend",
    "is_fed_holiday",
    "is_prov_holiday",
    "event_minute",
    "event_minute_sin",
    "event_minute_cos",
    "FSA",
    "destination_low_density_indicator",
    "weight",
    "weight_unit",
    "length",
    "width",
    "height",
    "measurement_unit",
    "ifDelivery",
    "ifFailed",
]
temp = set(
    priority_cols
    + delivery_labels
    + failed_labels
    + rate_labels
    + logit_cols
    + se_cols
    + log_count_cols
)
rem_cols = [x for x in df.columns if x not in temp]
col_order = (
    priority_cols
    + rate_labels
    + logit_cols
    + se_cols
    + log_count_cols
    + rem_cols
    + delivery_labels
    + failed_labels
)
# Reorder columns
df = df.reindex(columns=col_order)
df = df.sort_values(
    by=["event_datetime", "terminal_id", "route_id"],
    ascending=[True, True, True],
    na_position="last",
    kind="mergesort",
).reset_index(drop=True)

roll_features = [x for x in logit_cols if ("xpdng" not in x) and ("10d" not in x)]
delv_features = [x for x in se_cols if ("xpdng" not in x) and ("10d" not in x)]

row_id = [
    "event_datetime",
    "event_date",
    "pin",
    "terminal_id",
    "route_id",
    "seq_num",
    "postal_code",
    "address_line",
    "municip_nam",
    "gps_latitude",
    "gps_longitude",
    "event_reason_code",
    "event_description",
]
label = ["ifFailed_dlvry"]
features = (
    [
        "if_attempted",
        "route_progress_ratio",
        "event_minute",
        "is_Monday",
        "is_Tuesday",
        "is_Wednesday",
        "is_Thursday",
    ]
    + roll_features
    + delv_features
)

from src.visualization.route_viewer import serve_dashboard

server = serve_dashboard(df, features, delivery_labels, failed_labels, rate_labels)
# open http://127.0.0.1:8000

# Keep the main thread alive so the daemon server thread stays running.
# Press Ctrl-C to stop.
try:
    while not server.should_exit:
        import time as _time

        _time.sleep(1)
except KeyboardInterrupt:
    server.should_exit = True
    print("\n[dashboard] Server stopped.")
