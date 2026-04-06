"""FastAPI backend for the Purolator intervention dashboard.

All FastAPI / uvicorn imports are lazy (inside ``create_app`` / ``serve_dashboard``)
so that importing ``route_viewer`` does NOT require FastAPI to be installed.

Module-level state is populated once by ``init_state`` before the server starts.
"""

from __future__ import annotations

import datetime
import json
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module-level server state (populated by init_state before uvicorn starts)
# ---------------------------------------------------------------------------

_model_store: dict | None = None
_ui_frame: pd.DataFrame | None = None
_filter_options: dict | None = None
_features: list[str] | None = None
# Stores the raw dict returned by run_decision (keeps the stops DataFrame intact
# so /api/time-chart can do .iloc[stop_index])
_last_decision: dict | None = None
# Stores the last exploration subset (indexed 0..N-1 matching _stopIdx in the UI)
_last_exploration_stops: pd.DataFrame | None = None


def init_state(
    model_store: dict,
    ui_frame: pd.DataFrame,
    filter_options: dict,
    features: list[str],
) -> None:
    """Populate module-level state before the FastAPI app starts."""
    global _model_store, _ui_frame, _filter_options, _features
    _model_store = model_store
    _ui_frame = ui_frame
    _filter_options = filter_options
    _features = features


# ---------------------------------------------------------------------------
# JSON serialisation helper
# ---------------------------------------------------------------------------


def _safe_serialize(obj: Any) -> Any:
    """Convert pandas / numpy types to plain Python builtins for JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    if hasattr(obj, "isoformat"):  # pd.Timestamp
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _df_to_records(df: pd.DataFrame) -> list[dict]:
    """Serialize a DataFrame to a list of plain-Python dicts."""
    # pandas .to_json handles NaN → null and Timestamps → ISO strings correctly.
    # Using date_format="iso" ensures datetime columns serialize consistently.
    return json.loads(
        df.to_json(orient="records", date_format="iso", default_handler=str)
    )


# ---------------------------------------------------------------------------
# FastAPI app factory (all heavy imports are inside this function)
# ---------------------------------------------------------------------------


def create_app():
    """Create and return the FastAPI application object."""
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    # Import the dashboard HTML template from route_viewer (lazy but cheap)
    from src.visualization.route_viewer import _DASHBOARD_TEMPLATE

    app = FastAPI(title="Purolator Dashboard")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1:*",
            "http://localhost:*",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # GET /
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def serve_ui():
        return HTMLResponse(content=_DASHBOARD_TEMPLATE)

    # ------------------------------------------------------------------
    # GET /api/filter-options
    # ------------------------------------------------------------------
    @app.get("/api/filter-options")
    async def filter_options():
        if _filter_options is None:
            raise HTTPException(status_code=503, detail="Server not initialised.")
        # DECISION_CRITERIA values contain only plain Python types — safe for JSONResponse
        return JSONResponse(content=_filter_options)

    # ------------------------------------------------------------------
    # GET /api/route-data   (used by Exploration MapView)
    # ------------------------------------------------------------------
    @app.get("/api/route-data")
    async def route_data(
        date: str = Query(...),
        terminal: str = Query(...),
        routes: str = Query(default=""),  # comma-separated route IDs (empty = all)
    ):
        if _ui_frame is None or _filter_options is None:
            raise HTTPException(status_code=503, detail="Server not initialised.")

        global _last_exploration_stops

        mask = _ui_frame["event_date"] == date
        if terminal != "Global":
            mask &= _ui_frame["terminal_id"].astype(str) == str(terminal)

        subset = _ui_frame.loc[mask].copy()

        if routes:
            route_list = [r.strip() for r in routes.split(",") if r.strip()]
            # route_id may be str or int in the frame
            subset = subset[subset["route_id"].astype(str).isin(route_list)]

        # MapView expects a `prob` column — use the first model's probabilities
        model_names = _filter_options.get("model_names", [])
        if model_names:
            subset["prob"] = subset[f"prob__{model_names[0]}"]
        else:
            subset["prob"] = 0.0

        # MapView expects `actual` (0/1) for the failure ring toggle
        subset["actual"] = subset["y_true"]

        # Store the full subset (with all feature columns) for exploration time-chart.
        # Reset index so .iloc[stop_index] matches the _stopIdx tags in the UI.
        _last_exploration_stops = subset.reset_index(drop=True)

        keep_cols = [
            "event_datetime",
            "event_date",
            "terminal_id",
            "route_id",
            "seq_num",
            "address_line",
            "municip_nam",
            "gps_latitude",
            "gps_longitude",
            "prob",
            "actual",
        ]
        keep_cols = [c for c in keep_cols if c in subset.columns]
        subset = subset[keep_cols]

        # compute stop-counts per route for RouteSelector bubble sizing
        stop_counts: dict[str, int] = subset.groupby("route_id").size().to_dict()
        # convert keys to strings for consistent JS consumption
        stop_counts = {str(k): int(v) for k, v in stop_counts.items()}

        return Response(
            content=json.dumps(
                {"stops": _df_to_records(subset), "stop_counts": stop_counts},
                default=_safe_serialize,
            ),
            media_type="application/json",
        )

    # ------------------------------------------------------------------
    # POST /api/run-decision
    # NOTE: We cannot use locally-imported types in route signatures because
    # `from __future__ import annotations` makes all annotations lazy strings,
    # and FastAPI's get_type_hints() resolves them from module globals only —
    # local imports inside create_app() are invisible to it.
    # Solution: use Body() as a default value (evaluated at runtime, not as an
    # annotation) so FastAPI knows these are body parameters.
    # ------------------------------------------------------------------
    from fastapi import Body

    @app.post("/api/run-decision")
    async def run_decision_endpoint(
        date: str = Body(...),
        terminal: str = Body("Global"),
        method: str = Body(...),
        method_kwargs: dict = Body(default={}),
    ):
        global _last_decision
        if _ui_frame is None or _model_store is None:
            raise HTTPException(status_code=503, detail="Server not initialised.")

        terminal = str(terminal)
        method_kwargs = method_kwargs or {}

        from src.visualization.ui_data import run_decision

        try:
            result = run_decision(
                _ui_frame,
                _model_store,
                date=date,
                terminal=terminal,
                method=method,
                **method_kwargs,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        _last_decision = result

        stops_records = _df_to_records(result["stops"])

        response_body = {
            "stops": stops_records,
            "best_model": result["best_model"],
            "decision_type": result["decision_type"],
            "decision_value": float(result["decision_value"]),
            "implied_threshold": float(result["implied_threshold"]),
            "summary": {
                k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                for k, v in result["summary"].items()
            },
        }

        return Response(
            content=json.dumps(response_body, default=_safe_serialize),
            media_type="application/json",
        )

    # ------------------------------------------------------------------
    # POST /api/time-chart
    # ------------------------------------------------------------------
    @app.post("/api/time-chart")
    async def time_chart_endpoint(stop_index: int = Body(..., embed=True)):
        if _last_decision is None:
            raise HTTPException(
                status_code=400,
                detail="No decision has been run yet. Call /api/run-decision first.",
            )
        if _model_store is None or _features is None:
            raise HTTPException(status_code=503, detail="Server not initialised.")

        stops_df: pd.DataFrame = _last_decision["stops"]
        if stop_index < 0 or stop_index >= len(stops_df):
            raise HTTPException(
                status_code=400,
                detail=f"stop_index {stop_index} out of range (0–{len(stops_df)-1}).",
            )

        stop_row = stops_df.iloc[stop_index]
        best_model = _last_decision["best_model"]
        model_data = _model_store["models"][best_model]
        model = model_data["model"]
        uses_filled = model_data.get("uses_filled", False)
        norm_stats = (
            _model_store["splits"].get("normalization_stats") if uses_filled else None
        )

        from src.visualization.ui_data import build_time_chart_data
        from src.config.config import START_TIME, END_TIME

        try:
            chart = build_time_chart_data(
                stop_row,
                model,
                _features,
                implied_threshold=_last_decision["implied_threshold"],
                decision_type=_last_decision["decision_type"],
                decision_value=_last_decision["decision_value"],
                start_time=START_TIME if START_TIME is not None else "08:00",
                end_time=END_TIME if END_TIME is not None else "19:00",
                normalization_stats=norm_stats,
            )

        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return Response(
            content=json.dumps(chart, default=_safe_serialize),
            media_type="application/json",
        )

    # ------------------------------------------------------------------
    # POST /api/exploration-time-chart
    # Uses the same first model and probabilities as the exploration map.
    # ------------------------------------------------------------------
    @app.post("/api/exploration-time-chart")
    async def exploration_time_chart_endpoint(stop_index: int = Body(..., embed=True)):
        if _last_exploration_stops is None:
            raise HTTPException(
                status_code=400,
                detail="No exploration data loaded yet. Load a route first.",
            )
        if _model_store is None or _features is None or _filter_options is None:
            raise HTTPException(status_code=503, detail="Server not initialised.")

        stops_df: pd.DataFrame = _last_exploration_stops
        if stop_index < 0 or stop_index >= len(stops_df):
            raise HTTPException(
                status_code=400,
                detail=f"stop_index {stop_index} out of range (0–{len(stops_df)-1}).",
            )

        # Use the same model whose probabilities are shown on the exploration map.
        model_names = _filter_options.get("model_names", [])
        if not model_names:
            raise HTTPException(status_code=500, detail="No models available.")
        first_model_name = model_names[0]
        model_data = _model_store["models"][first_model_name]
        model = model_data["model"]
        uses_filled = model_data.get("uses_filled", False)
        norm_stats = (
            _model_store["splits"].get("normalization_stats") if uses_filled else None
        )

        stop_row = stops_df.iloc[stop_index]

        # For exploration we have no decision threshold — use 0.5 as a neutral line.
        from src.visualization.ui_data import build_time_chart_data
        from src.config.config import START_TIME, END_TIME

        try:
            chart = build_time_chart_data(
                stop_row,
                model,
                _features,
                implied_threshold=0.5,
                decision_type="threshold",
                decision_value=0.5,
                start_time=START_TIME if START_TIME is not None else "08:00",
                end_time=END_TIME if END_TIME is not None else "19:00",
                normalization_stats=norm_stats,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return Response(
            content=json.dumps(chart, default=_safe_serialize),
            media_type="application/json",
        )

    return app
