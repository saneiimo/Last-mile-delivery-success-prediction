"""Interactive route viewer v2: multi-step wizard + React + Leaflet."""

from __future__ import annotations

import tempfile
import webbrowser
from pathlib import Path

import pandas as pd

_REQUIRED_COLUMNS = [
    "event_datetime",
    "event_date",
    "terminal_id",
    "route_id",
    "seq_num",
    "gps_latitude",
    "gps_longitude",
    "prob",
    "actual",
    "address_line",
    "municip_nam",
]


# ---------------------------------------------------------------------------
# Dashboard server entry point
# ---------------------------------------------------------------------------


def serve_dashboard(
    df: pd.DataFrame,
    features: list[str],
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    use_mild_weights: bool = False,
    strict_cache: bool = False,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Train models (or load from cache), build UI frame, and start the dashboard server.

    All heavy imports (fastapi, uvicorn, model_pipeline) are lazy — importing
    route_viewer does NOT require FastAPI or CatBoost to be installed.

    Parameters
    ----------
    df : pd.DataFrame
        Full processed dataframe (will be split internally).
    features : list[str]
        Model input feature column names.
    delivery_labels, failed_labels, rate_labels : list[str]
        Column label groups used by the imputation step.
    host : str
        Bind address for the server (default ``"127.0.0.1"``).
    port : int
        Port to listen on (default ``8000``).
    """
    from src.modeling.model_pipeline import train_models
    from src.visualization.ui_data import build_ui_frame, build_filter_options
    import src.visualization.dashboard_server as _server

    print("[dashboard] Training models (or loading from cache)…")
    model_store = train_models(
        df=df,
        features=features,
        label="ifFailed_dlvry",
        delivery_labels=delivery_labels,
        failed_labels=failed_labels,
        rate_labels=rate_labels,
        use_mild_weights=use_mild_weights,
        strict_cache=strict_cache,
        print_progress=True,
    )

    # Use the imputed test frame so all metadata columns are populated
    test_df = model_store["splits"]["test_df_f"]

    print("[dashboard] Building UI frame…")
    ui_frame = build_ui_frame(model_store, test_df, feature_columns=features)

    print("[dashboard] Building filter options…")
    filter_options = build_filter_options(ui_frame)

    _server.init_state(model_store, ui_frame, filter_options, features)

    import uvicorn
    import threading

    app = _server.create_app()
    print(f"[dashboard] Running at http://{host}:{port}  (Ctrl-C to stop)")

    # Jupyter already runs an asyncio event loop, so uvicorn.run() (which calls
    # asyncio.run()) would raise "cannot be called from a running event loop".
    # Running uvicorn in a daemon thread sidesteps this entirely.
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    print(f"[dashboard] Server started in background thread. Open http://{host}:{port}")
    print(f"[dashboard] To stop: server.should_exit = True")
    return server


def show_route_map(
    df: pd.DataFrame,
    *,
    open_browser: bool = True,
    output_path: str | Path | None = None,
) -> Path:
    """Generate an interactive route-viewer HTML file and open it in a browser.

    Parameters
    ----------
    df : pd.DataFrame
        Prediction frame with at least the columns listed in ``_REQUIRED_COLUMNS``.
    open_browser : bool
        If *True* (default), open the generated file in the system browser.
    output_path : str | Path | None
        Where to write the HTML.  *None* -> a temp file.

    Returns
    -------
    Path
        Path to the generated HTML file.
    """
    missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing required columns: {missing}. "
            f"Expected all of: {_REQUIRED_COLUMNS}"
        )

    subset = df[_REQUIRED_COLUMNS].copy()
    subset["event_date"] = pd.to_datetime(subset["event_date"]).dt.strftime("%Y-%m-%d")
    subset["event_datetime"] = pd.to_datetime(subset["event_datetime"]).dt.strftime(
        "%Y-%m-%dT%H:%M:%S"
    )
    subset = subset.dropna(subset=["gps_latitude", "gps_longitude"])
    subset["prob"] = subset["prob"].fillna(0).clip(0, 1)
    subset["address_line"] = subset["address_line"].fillna("")
    subset["municip_nam"] = subset["municip_nam"].fillna("")

    json_str = subset.to_json(orient="records")
    html = _HTML_TEMPLATE.replace("__DATA_PLACEHOLDER__", json_str)

    if output_path is not None:
        dest = Path(output_path).resolve()
    else:
        tmp = tempfile.NamedTemporaryFile(
            suffix=".html", delete=False, prefix="route_viewer_"
        )
        tmp.close()
        dest = Path(tmp.name)

    dest.write_text(html, encoding="utf-8")

    if open_browser:
        webbrowser.open(dest.as_uri())

    return dest


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

_DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Purolator Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Antic&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
/* ---- reset ---- */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, #root { height: 100%; width: 100%; overflow: hidden; }
body {
  font-family: 'Antic', 'Inter', system-ui, -apple-system, sans-serif;
  background: #f5f6f8;
  color: #1a1a2e;
}

/* ---- typewriter effect ---- */
@keyframes tw { from { max-width: 0; } to { max-width: 100%; } }
@keyframes blink { 0%, 100% { border-right-color: currentColor; } 50% { border-right-color: transparent; } }
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
@keyframes doorLeft  { from { transform: translateX(0); } to { transform: translateX(-105%); } }
@keyframes doorRight { from { transform: translateX(0); } to { transform: translateX( 105%); } }
@keyframes revealIn  { from { opacity: 0; transform: scaleY(0.88); } to { opacity: 1; transform: scaleY(1); } }

.tw-line {
  overflow: hidden;
  white-space: nowrap;
  max-width: 0;
  display: inline-block;
  border-right: 2px solid transparent;
  vertical-align: bottom;
}
.tw-line.active {
  border-right-color: currentColor;
  animation: tw var(--tw-dur, 3s) steps(var(--tw-steps, 20), end) var(--tw-delay, 0s) forwards,
             blink 0.65s step-end infinite;
}
.tw-line.done {
  max-width: 100%;
  border-right: none;
}
.tw-row { text-align: center; line-height: 1.3; }
.tw-row-1 { font-size: 4rem; font-weight: 400; color: #1a1a2e; letter-spacing: -0.01em; }
.tw-row-2 { font-size: 1.35rem; font-weight: 400; color: #475569; margin-top: 14px; letter-spacing: 0.01em; }
.tw-row-3 { font-size: 1rem; font-weight: 400; color: #94a3b8; margin-top: 10px; }

.onboarding-subtitle {
  margin-top: 32px;
  font-size: 1rem;
  color: #9ca3af;
  font-weight: 300;
  opacity: 0;
}
.onboarding-subtitle.visible {
  animation: fadeIn 0.8s ease forwards;
}

/* ---- product-demo banner + split doors ---- */
.ob-banner-wrap {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
}
.ob-banner {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  background: #ffffff;
  border: 2px solid #e2e8f0;
  padding: 40px 80px;
  min-width: 480px;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: padding 0.6s cubic-bezier(.4,0,.2,1),
              min-height 0.6s cubic-bezier(.4,0,.2,1),
              box-shadow 0.6s ease;
  box-shadow: 0 4px 32px rgba(26,26,46,0.08);
  min-height: 116px;
}
.ob-banner.split-open {
  padding: 52px 80px 56px;
  min-height: 280px;
  box-shadow: 0 12px 48px rgba(26,26,46,0.14);
}
.ob-title-text {
  font-size: 5rem;
  font-weight: 400;
  color: #1a1a2e;
  letter-spacing: -0.02em;
  white-space: nowrap;
  position: relative;
  z-index: 4;
  transition: opacity 0.25s ease;
}
.ob-banner.split-open .ob-title-text { opacity: 0; pointer-events: none; }
.ob-door {
  position: absolute;
  top: 0; bottom: 0;
  width: 50%;
  background: #ffffff;
  z-index: 3;
  will-change: transform;
}
.ob-door-left  { left: 0;  border-radius: 20px 0 0 20px; }
.ob-door-right { right: 0; border-radius: 0 20px 20px 0; }
.ob-door-left.slide  { animation: doorLeft  0.7s cubic-bezier(.4,0,.2,1) forwards; }
.ob-door-right.slide { animation: doorRight 0.7s cubic-bezier(.4,0,.2,1) forwards; }
.ob-inner {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  z-index: 1;
  opacity: 0;
  pointer-events: none;
  padding: 32px 48px;
}
.ob-inner.visible {
  animation: revealIn 0.5s ease 0.35s forwards;
  pointer-events: auto;
}
.ob-inner-row { text-align: center; line-height: 1.35; }
.ob-inner-row-1 { font-size: 2.2rem; font-weight: 400; color: #1a1a2e; margin-bottom: 14px; letter-spacing: 0.01em; }
.ob-inner-row-2 { font-size: 1.4rem; font-weight: 300; color: #475569; letter-spacing: 0.04em; }

/* ---- onboarding overlay ---- */
.onboarding {
  position: fixed;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  background: #f5f6f8;
  z-index: 9999;
  cursor: pointer;
  transition: opacity 0.5s ease;
}
.onboarding.fade-out { opacity: 0; pointer-events: none; }

/* ---- app layout ---- */
.app { display: flex; height: 100vh; width: 100vw; }

/* ---- left pane ---- */
.left-pane-wrapper {
  display: flex; flex-shrink: 0;
  transition: width 0.25s ease, min-width 0.25s ease;
  overflow: hidden;
}
.left-pane-wrapper.open { width: 272px; min-width: 272px; }
.left-pane-wrapper.collapsed { width: 0; min-width: 0; }
.left-pane {
  width: 272px;
  min-width: 272px;
  background: #ffffff;
  border-right: 1px solid #e2e8f0;
  padding: 28px 22px;
  display: flex;
  flex-direction: column;
  gap: 18px;
  overflow-y: auto;
  z-index: 10;
}
.left-pane::-webkit-scrollbar { width: 4px; }
.left-pane::-webkit-scrollbar-thumb { background: #d1d5db; border-radius: 2px; }
.pane-toggle {
  align-self: flex-start; margin-top: 12px; flex-shrink: 0; z-index: 20;
  width: 22px; height: 48px; border-radius: 0 6px 6px 0;
  background: #f8fafc; border: 1px solid #e2e8f0; border-left: none;
  box-shadow: 2px 0 6px rgba(0,0,0,0.06);
  display: flex; align-items: center; justify-content: center;
  cursor: pointer; transition: background 0.15s, color 0.15s;
  font-size: 10px; color: #94a3b8;
}
.pane-toggle:hover { background: #e0f2fe; color: #0ea5e9; }
.pane-header {
  font-size: 15px;
  font-weight: 600;
  color: #1a1a2e;
  letter-spacing: -0.01em;
  padding-bottom: 6px;
  border-bottom: 1px solid #f0f1f3;
}
.pane-section-title {
  font-size: 10px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #9ca3af;
  margin-bottom: 6px;
}

/* ---- chips ---- */
.chip {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 14px;
  background: #f8f9fb;
  border: 1px solid #e8eaed;
  border-radius: 10px;
  font-size: 13px;
  font-weight: 500;
  color: #1a1a2e;
  transition: all 0.2s;
}
.chip.clickable { cursor: pointer; }
.chip.clickable:hover { background: #eef0f4; border-color: #d1d5db; }
.chip-icon {
  width: 28px; height: 28px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 11px; font-weight: 700; color: #fff;
  flex-shrink: 0;
}
.chip-sub { font-size: 10px; color: #9ca3af; font-weight: 400; }

/* ---- route chips ---- */
.route-chips { display: flex; flex-direction: column; gap: 5px; }
.route-chip {
  padding: 7px 12px;
  background: #f8f9fb;
  border: 1px solid #e8eaed;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 500;
  color: #374151;
}
.route-chip-count { color: #9ca3af; font-size: 11px; font-weight: 400; margin-left: 4px; }

/* ---- toggles ---- */
.toggle-section { margin-top: auto; padding-top: 12px; border-top: 1px solid #f0f1f3; }
.toggle-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 0;
}
.toggle-label { font-size: 12px; color: #374151; font-weight: 400; }
.toggle-switch {
  position: relative;
  width: 38px; height: 20px;
  background: #d1d5db;
  border-radius: 10px;
  cursor: pointer;
  transition: background 0.2s;
  flex-shrink: 0;
}
.toggle-switch.on { background: #3b82f6; }
.toggle-knob {
  position: absolute;
  top: 2px; left: 2px;
  width: 16px; height: 16px;
  background: #fff;
  border-radius: 50%;
  transition: transform 0.2s;
  box-shadow: 0 1px 3px rgba(0,0,0,0.12);
}
.toggle-switch.on .toggle-knob { transform: translateX(18px); }

/* ---- main area ---- */
.main-area {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  position: relative;
  overflow: hidden;
}

/* ---- step content ---- */
.step-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 28px;
  padding: 40px;
  max-width: 920px;
  width: 100%;
  animation: fadeSlideIn 0.4s ease both;
}
@keyframes fadeSlideIn {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}
.step-title {
  font-size: 2.2rem;
  font-weight: 300;
  color: #1a1a2e;
  text-align: center;
  letter-spacing: -0.01em;
}
.step-subtitle {
  font-size: 1rem;
  color: #9ca3af;
  text-align: center;
  margin-top: -16px;
  font-weight: 300;
}

/* ---- circle grid ---- */
.circle-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  justify-content: center;
  max-height: 58vh;
  overflow-y: auto;
  padding: 8px 4px;
}
.circle-grid::-webkit-scrollbar { width: 4px; }
.circle-grid::-webkit-scrollbar-thumb { background: #d1d5db; border-radius: 2px; }

/* ---- circular button ---- */
.circle-btn {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  cursor: pointer;
  transition: all 0.22s ease;
  border: 1.5px solid #e2e5e9;
  background: radial-gradient(circle at 38% 32%, #ffffff 0%, #f0f1f3 100%);
  box-shadow: 0 2px 8px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.06),
              inset 0 1px 0 rgba(255,255,255,0.7);
  user-select: none;
}
.circle-btn:hover {
  transform: scale(1.07);
  box-shadow: 0 4px 16px rgba(0,0,0,0.08), 0 2px 4px rgba(0,0,0,0.06);
  border-color: #c7cad0;
}
.circle-btn:active { transform: scale(0.96); }
.circle-btn.selected {
  border: 2.5px solid #3b82f6;
  box-shadow: 0 0 0 4px rgba(59,130,246,0.10), 0 2px 8px rgba(0,0,0,0.06);
  background: radial-gradient(circle at 38% 32%, #eff6ff 0%, #e0eafc 100%);
}

/* date button parts */
.date-btn-day { font-size: 22px; font-weight: 600; color: #1a1a2e; line-height: 1; }
.date-btn-month { font-size: 12px; font-weight: 500; color: #6b7280; margin-top: 1px; }
.date-btn-year {
  font-size: 10px; font-weight: 400; color: #9ca3af;
  background: rgba(0,0,0,0.05); border-radius: 4px;
  padding: 1px 6px; margin-top: 3px;
}
/* terminal button */
.terminal-btn-text { font-size: 16px; font-weight: 600; color: #1a1a2e; }
/* route button */
.route-btn-id { font-size: 12px; font-weight: 600; color: #1a1a2e; line-height: 1.1; }
.route-btn-stops { font-size: 9px; color: #9ca3af; margin-top: 2px; }

/* ---- view-routes button ---- */
.btn-view {
  padding: 12px 44px;
  border: none;
  border-radius: 8px;
  font-size: 14px;
  font-weight: 600;
  color: #fff;
  background: #3b82f6;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
}
.btn-view:hover { background: #2563eb; }
.btn-view:disabled { background: #d1d5db; cursor: not-allowed; }

/* ---- map ---- */
.map-container { width: 100%; height: 100%; position: relative; }
#map { width: 100%; height: 100%; }

/* ---- prob legend ---- */
.legend {
  position: absolute;
  bottom: 24px; right: 24px;
  background: #fff;
  border-radius: 10px;
  padding: 12px 16px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.10);
  z-index: 1000;
  font-size: 11px;
}
.legend-title { font-weight: 600; margin-bottom: 6px; color: #374151; }
.legend-bar {
  width: 160px; height: 10px; border-radius: 5px;
  background: linear-gradient(to right,
    hsl(220,75%,55%), hsl(170,75%,55%), hsl(50,80%,55%),
    hsl(20,80%,55%), hsl(0,75%,55%));
}
.legend-labels { display: flex; justify-content: space-between; margin-top: 3px; color: #6b7280; }

/* ---- route legend ---- */
.route-legend {
  position: absolute;
  top: 12px; right: 12px;
  background: #fff;
  border-radius: 10px;
  padding: 12px 16px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.10);
  z-index: 1000;
  font-size: 11px;
  max-height: 220px;
  overflow-y: auto;
}
.route-legend-title { font-weight: 600; margin-bottom: 6px; color: #374151; }
.route-legend-item { display: flex; align-items: center; gap: 6px; padding: 2px 0; }
.route-legend-swatch { width: 18px; height: 3px; border-radius: 2px; }

/* ---- new-selection button ---- */
.btn-new-selection {
  width: 100%;
  padding: 9px 0;
  border: 1px solid #e2e5e9;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 500;
  color: #6b7280;
  background: transparent;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  margin-top: 8px;
}
.btn-new-selection:hover { background: #f3f4f6; color: #374151; border-color: #d1d5db; }

/* ================================================================
   INTERVENTION — new CSS (all intv- prefixed)
   ================================================================ */

/* ---- mode selector cards ---- */
.intv-mode-row {
  display: flex;
  gap: 24px;
  justify-content: center;
}
.intv-mode-card {
  width: 260px; height: 180px;
  border-radius: 16px;
  border: 2px solid #e8eaed;
  background: #fff;
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 12px; cursor: pointer;
  transition: all 0.22s;
  user-select: none;
}
.intv-mode-card:hover {
  border-color: #3b82f6;
  box-shadow: 0 4px 20px rgba(59,130,246,0.13);
  transform: translateY(-2px);
}
.intv-mode-icon { font-size: 2rem; }
.intv-mode-label { font-size: 1.1rem; font-weight: 600; color: #1a1a2e; }
.intv-mode-desc { font-size: 0.78rem; color: #9ca3af; text-align: center; padding: 0 16px; }

/* ---- criteria cards ---- */
.intv-criteria-row {
  display: flex; gap: 16px; width: 100%;
  justify-content: center;
}
.intv-criteria-card {
  flex: 1; min-width: 200px; max-width: 280px;
  border-radius: 12px;
  border: 2px solid #e8eaed;
  background: #f8f9fb;
  padding: 20px;
  cursor: pointer;
  transition: all 0.2s;
  display: flex; flex-direction: column; gap: 8px;
}
.intv-criteria-card:hover { border-color: #93c5fd; }
.intv-criteria-selected { border-color: #3b82f6 !important; background: #eff6ff !important; }
.intv-criteria-title { font-size: 14px; font-weight: 600; color: #1a1a2e; }
.intv-criteria-desc { font-size: 12px; color: #6b7280; }
.intv-criteria-inputs { display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }
.intv-input-label { font-size: 11px; font-weight: 500; color: #374151; margin-bottom: 2px; }
.intv-input {
  width: 100%;
  padding: 6px 10px;
  border: 1px solid #d1d5db;
  border-radius: 6px;
  font-size: 13px;
  font-family: inherit;
  color: #1a1a2e;
  background: #fff;
}
.intv-input:focus { outline: none; border-color: #3b82f6; }

/* ---- run button ---- */
.intv-run-btn {
  padding: 12px 44px;
  border: none; border-radius: 8px;
  font-size: 14px; font-weight: 600;
  color: #fff; background: #2a9d8f;
  cursor: pointer; transition: all 0.2s;
  font-family: inherit;
}
.intv-run-btn:hover { background: #21867a; }
.intv-run-btn:disabled { background: #d1d5db; cursor: not-allowed; }

/* ---- spinner ---- */
.intv-spinner {
  width: 20px; height: 20px;
  border: 2px solid rgba(255,255,255,0.4);
  border-top-color: #fff;
  border-radius: 50%;
  animation: intv-spin 0.7s linear infinite;
  display: inline-block; margin-left: 8px; vertical-align: middle;
}
@keyframes intv-spin { to { transform: rotate(360deg); } }

/* ---- summary banner ---- */
.intv-summary-banner {
  width: 100%;
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 10px;
  padding: 14px 20px;
  font-size: 13px;
  color: #1a1a2e;
  line-height: 1.9;
}
.intv-summary-banner strong { font-weight: 600; }
.intv-summary-row { display: flex; flex-wrap: wrap; gap: 6px 20px; align-items: center; }
.intv-summary-dot { color: #93c5fd; }

/* ---- placeholder ---- */
.intv-placeholder {
  width: 100%; padding: 32px;
  background: #f3f4f6; border: 1px dashed #d1d5db;
  border-radius: 12px; text-align: center;
  color: #6b7280; font-size: 14px;
}

/* ---- two-column layout ---- */
.intv-result-area {
  display: flex;
  flex-direction: column;
  width: 100%; height: 100%;
  overflow: hidden;
  padding: 16px 20px;
  gap: 12px;
}
.intv-two-col {
  display: flex;
  flex: 1;
  overflow: hidden;
  border-radius: 10px;
  border: 1px solid #e8eaed;
}
.intv-stop-list-wrapper {
  display: flex; flex-shrink: 0;
  transition: width 0.25s ease, min-width 0.25s ease;
  overflow: hidden;
  border-right: 1px solid #e8eaed;
}
.intv-stop-list-wrapper.open { width: 340px; min-width: 340px; }
.intv-stop-list-wrapper.collapsed { width: 0; min-width: 0; }
.intv-stop-list {
  width: 340px; min-width: 340px;
  overflow-y: auto;
  padding: 10px;
  background: #fff;
}
.intv-stop-list::-webkit-scrollbar { width: 4px; }
.intv-stop-list::-webkit-scrollbar-thumb { background: #d1d5db; border-radius: 2px; }
.stop-list-toggle {
  align-self: flex-start; margin-top: 12px; flex-shrink: 0; z-index: 20;
  width: 22px; height: 48px; border-radius: 0 6px 6px 0;
  background: #f8fafc; border: 1px solid #e8eaed; border-left: none;
  box-shadow: 2px 0 6px rgba(0,0,0,0.06);
  display: flex; align-items: center; justify-content: center;
  cursor: pointer; transition: background 0.15s, color 0.15s;
  font-size: 10px; color: #94a3b8;
}
.stop-list-toggle:hover { background: #e0f2fe; color: #0ea5e9; }
.intv-map-col { flex: 1; position: relative; background: #f5f6f8; }

/* ---- stop cards ---- */
.intv-card {
  border-radius: 10px;
  border: 1px solid #e2e8f0;
  border-left-width: 4px;
  background: #fff;
  padding: 10px 12px;
  margin-bottom: 7px;
  cursor: pointer;
  transition: box-shadow 0.18s, background 0.15s, border-color 0.15s;
}
.intv-card:hover { box-shadow: 0 3px 12px rgba(14,165,233,0.12); background: #f0f9ff; border-left-color: #38bdf8; }
.intv-card-header { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; }
.intv-card-left { flex: 1; min-width: 0; }
.intv-rank { font-size: 10px; font-weight: 700; color: #9ca3af; margin-bottom: 2px; }
.intv-address { font-size: 13px; font-weight: 500; color: #1a1a2e; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.intv-prob { font-size: 12px; color: #6b7280; margin-top: 1px; }
.intv-badges { display: flex; flex-direction: column; gap: 3px; flex-shrink: 0; }
.intv-badge {
  display: inline-block; font-size: 10px; font-weight: 600;
  padding: 2px 7px; border-radius: 4px;
}
.intv-badge-failure { background: #fee2e2; color: #dc2626; }
.intv-badge-alarm { background: #ffedd5; color: #f97316; }
.intv-badge-tp { background: #dcfce7; color: #16a34a; }
.intv-card-collapsed { display: flex; align-items: center; gap: 8px; }
.intv-chevron { color: #9ca3af; font-size: 12px; margin-left: auto; }

/* ---- map hover popup with action icons ---- */
.stop-hover-tooltip .leaflet-popup-content-wrapper {
  border-radius: 8px; padding: 0;
  box-shadow: 0 4px 14px rgba(0,0,0,0.1);
}
.stop-hover-tooltip .leaflet-popup-content { margin: 12px 16px 10px; }
.stop-hover-tooltip .leaflet-popup-tip { border-top-color: #fff; }
.stop-hover-tooltip .stop-popup-btn:hover { color: #3b82f6 !important; }

/* ---- stop card action icons ---- */
.stop-actions { display: flex; gap: 2px; margin-top: 5px; }
.stop-action-btn {
  width: 22px; height: 22px; border: none; background: none;
  display: flex; align-items: center; justify-content: center;
  cursor: pointer; transition: color 0.15s, opacity 0.15s; flex-shrink: 0; padding: 0;
  opacity: 0.55;
}
.stop-action-btn:hover { opacity: 1; }
.stop-action-btn.active { opacity: 1; }
.stop-action-btn svg { width: 15px; height: 15px; }
.stop-action-info { color: #0891b2; }
.stop-action-info:hover, .stop-action-info.active { color: #0e7490; }
.stop-action-chart { color: #7c3aed; }
.stop-action-chart:hover, .stop-action-chart.active { color: #6d28d9; }

/* ---- info popover ---- */
.stop-info-popover {
  margin-top: 6px; padding: 8px 10px; background: #f8fafc;
  border: 1px solid #e2e8f0; border-radius: 6px; font-size: 11px;
  color: #475569; line-height: 1.6; animation: fadeSlideIn 0.2s ease both;
}
.stop-info-popover strong { color: #1e293b; font-weight: 600; }

/* ---- time chart panel ---- */
.time-chart-panel {
  border-top: 1px solid #e5e7eb; background: #fff; padding: 12px 16px;
  overflow-y: auto; animation: fadeSlideIn 0.25s ease both;
}
.time-chart-panel canvas { width: 100% !important; }

/* ---- resize handle ---- */
.resize-handle {
  height: 6px; cursor: ns-resize; background: #f1f5f9;
  border-top: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0; user-select: none;
}
.resize-handle:hover { background: #e0f2fe; }
.resize-handle::after {
  content: ''; width: 32px; height: 2px; border-radius: 1px; background: #94a3b8;
}

/* ---- back link ---- */
.intv-back-link {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 12px; color: #3b82f6; cursor: pointer;
  padding: 6px 0; margin-bottom: 4px;
  background: none; border: none; font-family: inherit;
}
.intv-back-link:hover { color: #2563eb; }

/* ---- smooth pulse for highlighted map marker ---- */
@keyframes marker-pulse {
  0%   { r: 7; opacity: 0.85; }
  50%  { r: 11; opacity: 0.6; }
  100% { r: 7; opacity: 0.85; }
}
@keyframes pulse-ring {
  0%   { transform: scale(1); opacity: 0.5; }
  100% { transform: scale(2.4); opacity: 0; }
}
.intv-pulse-ring {
  width: 18px; height: 18px;
  border-radius: 50%;
  background: rgba(14, 165, 233, 0.35);
  animation: pulse-ring 1.8s ease-out infinite;
  position: absolute;
  top: 50%; left: 50%;
  transform: translate(-50%, -50%);
  pointer-events: none;
}
</style>
</head>
<body>
<div id="root"></div>

<script src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
<script src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
<script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<script type="text/babel">
const { useState, useEffect, useRef, useMemo, useCallback } = React;

/* ========== helpers ========== */

const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];

const ROUTE_PALETTE = [
  '#457b9d','#2a9d8f','#e9c46a','#f4a261',
  '#264653','#606c38','#bc6c25','#9b5de5',
  '#00bbf9','#f15bb5',
];

function probToColor(p) {
  const v = Math.min(1, Math.max(0, p));
  return `hsl(${220 - 220 * v}, 75%, 55%)`;
}

function assignRouteColors(ids) {
  const m = {};
  ids.forEach((id, i) => { m[id] = ROUTE_PALETTE[i % ROUTE_PALETTE.length]; });
  return m;
}

function groupByRoute(data) {
  const g = {};
  data.forEach(r => { (g[r.route_id] = g[r.route_id] || []).push(r); });
  return g;
}

function parseDate(dateStr) {
  const [y, m, d] = dateStr.split('-');
  return { day: parseInt(d, 10), month: MONTHS[parseInt(m, 10) - 1], year: y };
}

function formatTime(dt) {
  if (!dt) return '';
  return dt.slice(11, 16);
}

function unique(arr) { return [...new Set(arr)].sort(); }

function buildTooltip(stop) {
  const time = formatTime(stop.event_datetime);
  const pc = probToColor(stop.prob);
  return '<div style="font-size:12px;line-height:1.55;min-width:155px;font-family:Inter,system-ui,sans-serif;">'
    + '<div style="color:#374151;font-weight:500;">' + (stop.address_line || 'N/A') + '</div>'
    + '<div style="color:#6b7280;">Time: <strong>' + time + '</strong></div>'
    + '<div>Prob: <strong style="color:' + pc + '">' + (stop.prob * 100).toFixed(1) + '%</strong></div>'
    + '</div>';
}

/* ========== Onboarding ========== */

function Onboarding({ onProceed }) {
  const [fading, setFading] = useState(false);
  // phases: 0=idle 1=typing"Product Demo" 2=done typing 3=banner grows 4=doors slide 5=inner typing 6=inner done
  const [phase, setPhase] = useState(0);
  const [innerPhase, setInnerPhase] = useState(0); // 0=idle 1=line1 2=line2 3=done
  const timersRef = useRef([]);

  const push = (fn, ms) => { const id = setTimeout(fn, ms); timersRef.current.push(id); };

  useEffect(() => {
    // "Product Demo" starts typing at 100ms, done at ~3100ms
    push(() => setPhase(1), 100);
    push(() => setPhase(2), 3200);
    // brief pause, then card grows
    push(() => setPhase(3), 3600);
    // doors start sliding
    push(() => setPhase(4), 3900);
    // inner text begins typing after doors open (~700ms animation)
    push(() => { setPhase(5); setInnerPhase(1); }, 4700);
    // line 2 inner text
    push(() => setInnerPhase(2), 6400);
    // all done
    push(() => { setPhase(6); setInnerPhase(3); }, 8000);
    return () => timersRef.current.forEach(clearTimeout);
  }, []);

  const skipToEnd = () => {
    timersRef.current.forEach(clearTimeout);
    setPhase(6);
    setInnerPhase(3);
  };

  const handleClick = () => {
    if (phase >= 6) {
      setFading(true);
      setTimeout(onProceed, 450);
    } else {
      skipToEnd();
    }
  };

  const titleCls = phase === 1 ? 'tw-line active' : phase >= 2 ? 'tw-line done' : 'tw-line';

  const innerCls = (line) => {
    if (innerPhase > line) return 'tw-line done';
    if (innerPhase === line) return 'tw-line active';
    return 'tw-line';
  };

  return (
    <div className={'onboarding' + (fading ? ' fade-out' : '')} onClick={handleClick}>
      <div className="ob-banner-wrap">
        <div className={'ob-banner' + (phase >= 3 ? ' split-open' : '')}>
          {/* title text — fades out when doors open */}
          <span className={'ob-title-text'}>
            <span className={titleCls} style={{ '--tw-dur':'3s', '--tw-steps':12 }}>Product Demo</span>
          </span>
          {/* door halves — slide apart at phase 4 */}
          <div className={'ob-door ob-door-left'  + (phase >= 4 ? ' slide' : '')} />
          <div className={'ob-door ob-door-right' + (phase >= 4 ? ' slide' : '')} />
          {/* inner reveal panel */}
          <div className={'ob-inner' + (phase >= 5 ? ' visible' : '')}>
            <div className="ob-inner-row ob-inner-row-1">
              <span className={innerCls(1)} style={{ '--tw-dur':'1.6s', '--tw-steps':38 }}>Purolator Delivery Failure Prediction</span>
            </div>
            <div className="ob-inner-row ob-inner-row-2">
              <span className={innerCls(2)} style={{ '--tw-dur':'1.2s', '--tw-steps':16 }}>By: Mostafa Saneii</span>
            </div>
          </div>
        </div>
      </div>
      <p className={'onboarding-subtitle' + (phase >= 6 ? ' visible' : '')}>Click anywhere to proceed</p>
    </div>
  );
}

/* ========== DateSelector ========== */

function DateSelector({ dates, onSelect }) {
  if (!dates || dates.length === 0) {
    return (
      <div className="step-content">
        <h2 className="step-title">Loading dates…</h2>
      </div>
    );
  }
  return (
    <div className="step-content" key="s1">
      <h2 className="step-title">Choose a date</h2>
      <div className="circle-grid">
        {dates.map(d => {
          const p = parseDate(d);
          return (
            <div key={d} className="circle-btn" style={{ width: 88, height: 88 }}
                 onClick={() => onSelect(d)}>
              <span className="date-btn-day">{p.day}</span>
              <span className="date-btn-month">{p.month}</span>
              <span className="date-btn-year">{p.year}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ========== ModeSelector ========== */

function ModeSelector({ onSelect }) {
  return (
    <div className="step-content">
      <h2 className="step-title">Choose a mode</h2>
      <p className="step-subtitle">How would you like to use the model predictions?</p>
      <div className="intv-mode-row">
        <div className="intv-mode-card" onClick={() => onSelect('exploration')}>
          <span className="intv-mode-icon">🗺</span>
          <span className="intv-mode-label">Exploration</span>
          <span className="intv-mode-desc">Browse model predictions on the map by terminal and route</span>
        </div>
        <div className="intv-mode-card" onClick={() => onSelect('intervention')}>
          <span className="intv-mode-icon">⚡</span>
          <span className="intv-mode-label">Intervention</span>
          <span className="intv-mode-desc">Act on predictions and flag stops using a decision rule</span>
        </div>
      </div>
    </div>
  );
}

/* ========== TerminalSelector ========== */

function TerminalSelector({ terminals, onSelect }) {
  return (
    <div className="step-content" key="s2">
      <h2 className="step-title">Choose a terminal</h2>
      <div className="circle-grid">
        {terminals.map(t => (
          <div key={t} className="circle-btn" style={{ width: 88, height: 88 }}
               onClick={() => onSelect(t)}>
            <span className="terminal-btn-text">{t}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ========== RouteSelector ========== */

function RouteSelector({ routes, stopCounts, onConfirm }) {
  const [selected, setSelected] = useState(new Set());

  const sqrts = useMemo(() => routes.map(r => Math.sqrt(stopCounts[r] || 1)), [routes, stopCounts]);
  const minS = Math.min(...sqrts);
  const maxS = Math.max(...sqrts);
  const sRange = maxS - minS || 1;

  const getSize = (id) => {
    if (routes.length <= 1) return 80;
    const s = Math.sqrt(stopCounts[id] || 1);
    return 56 + 64 * (s - minS) / sRange;
  };

  const toggle = (id) => {
    setSelected(prev => {
      const n = new Set(prev);
      n.has(id) ? n.delete(id) : n.add(id);
      return n;
    });
  };

  return (
    <div className="step-content" key="s3">
      <h2 className="step-title">Choose routes</h2>
      <p className="step-subtitle">Circle size is proportional to the number of stops</p>
      <div className="circle-grid">
        {routes.map(r => {
          const sz = getSize(r);
          return (
            <div key={r}
                 className={'circle-btn' + (selected.has(r) ? ' selected' : '')}
                 style={{ width: sz, height: sz }}
                 onClick={() => toggle(r)}>
              <span className="route-btn-id">{r}</span>
              <span className="route-btn-stops">{stopCounts[r]}</span>
            </div>
          );
        })}
      </div>
      <button className="btn-view" disabled={selected.size === 0}
              onClick={() => onConfirm(selected)}>
        View Routes
      </button>
    </div>
  );
}

/* ========== LeftPane ========== */

function LeftPane({
  step, mode, selectedDate, selectedTerminal, selectedRoutes,
  stopCounts, showActual, showLines, showGradient,
  intvTerminal, intvMethod, intvKwargs, intvRunning, filterOptions,
  onToggleActual, onToggleLines, onToggleGradient,
  onDateClick, onModeClick, onExplTerminalClick, onIntvTerminalClick, onIntvMethodClick,
  onRoutesClick, onKwargsUpdate, onNewSelection
}) {
  const [editedKwargs, setEditedKwargs] = React.useState({});
  const [kwargsOpen, setKwargsOpen] = React.useState(false);
  const [kwargsState, setKwargsState] = React.useState('idle'); // 'idle' | 'running' | 'done'
  React.useEffect(() => { setEditedKwargs(intvKwargs || {}); }, [intvKwargs]);
  React.useEffect(() => {
    if (!intvRunning && kwargsState === 'running') {
      setKwargsState('done');
      setTimeout(() => setKwargsState('idle'), 800);
    }
    if (intvRunning) setKwargsState('running');
  }, [intvRunning]);
  if (step < 1) return null;

  const modeLabel = mode === 'exploration' ? 'Exploration' : mode === 'intervention' ? 'Intervention' : null;
  const criteriaLabel = intvMethod && filterOptions?.decision_criteria?.[intvMethod]?.label
    ? filterOptions.decision_criteria[intvMethod].label
    : intvMethod;

  return (
    <div className="left-pane">
      <div className="pane-header">Route Viewer</div>

      {selectedDate && (() => {
        const dayName = new Date(selectedDate + 'T00:00:00').toLocaleDateString('en-US', { weekday: 'short' });
        return (
        <div>
          <div className="pane-section-title">Date</div>
          <div className="chip clickable" onClick={onDateClick}>
            <div className="chip-icon" style={{ background: '#dbeafe' }}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#2563eb" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
            </div>
            <div>
              <div>{selectedDate} ({dayName})</div>
              <div className="chip-sub">Click to change</div>
            </div>
          </div>
        </div>
        ); })()}

      {modeLabel && (
        <div>
          <div className="pane-section-title">Mode</div>
          <div className="chip clickable" onClick={onModeClick}>
            <div className="chip-icon" style={{ background: mode === 'exploration' ? '#ede9fe' : '#fef3c7' }}>
              {mode === 'exploration'
                ? <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#7c3aed" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>
                : <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#d97706" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
              }
            </div>
            <div>
              <div>{modeLabel}</div>
              <div className="chip-sub">Click to change</div>
            </div>
          </div>
        </div>
      )}

      {mode === 'exploration' && selectedTerminal && (
        <div>
          <div className="pane-section-title">Terminal</div>
          <div className="chip clickable" onClick={onExplTerminalClick}>
            <div className="chip-icon" style={{ background: '#ccfbf1' }}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#0f766e" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 21h18"/><path d="M5 21V7l7-4 7 4v14"/><path d="M9 21v-4h6v4"/><line x1="9" y1="10" x2="9" y2="10.01"/><line x1="15" y1="10" x2="15" y2="10.01"/><line x1="9" y1="14" x2="9" y2="14.01"/><line x1="15" y1="14" x2="15" y2="14.01"/></svg>
            </div>
            <div>
              <div>{selectedTerminal}</div>
              <div className="chip-sub">Click to change</div>
            </div>
          </div>
        </div>
      )}

      {mode === 'intervention' && intvTerminal && (
        <div>
          <div className="pane-section-title">Terminal</div>
          <div className="chip clickable" onClick={onIntvTerminalClick}>
            <div className="chip-icon" style={{ background: '#ccfbf1' }}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#0f766e" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 21h18"/><path d="M5 21V7l7-4 7 4v14"/><path d="M9 21v-4h6v4"/><line x1="9" y1="10" x2="9" y2="10.01"/><line x1="15" y1="10" x2="15" y2="10.01"/><line x1="9" y1="14" x2="9" y2="14.01"/><line x1="15" y1="14" x2="15" y2="14.01"/></svg>
            </div>
            <div>
              <div>{intvTerminal}</div>
              <div className="chip-sub">Click to change</div>
            </div>
          </div>
        </div>
      )}

      {mode === 'intervention' && intvMethod && (() => {
        const schema = filterOptions?.decision_criteria?.[intvMethod]?.kwargs_schema || [];
        return (
          <div>
            <div className="pane-section-title">Criteria</div>
            <div className="chip clickable" onClick={onIntvMethodClick}>
              <div className="chip-icon" style={{ background: '#fee2e2' }}>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#dc2626" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
              </div>
              <div>
                <div>{criteriaLabel}</div>
                <div className="chip-sub">Click to change</div>
              </div>
            </div>
            {schema.length > 0 && (
              <div style={{ marginTop: 6 }}>
                <div
                  onClick={() => setKwargsOpen(v => !v)}
                  style={{ display:'flex', alignItems:'center', justifyContent:'space-between',
                           padding:'6px 10px',
                           background: kwargsState === 'running' ? '#fefce8' : kwargsState === 'done' ? '#f0fdf4' : '#f1f5f9',
                           border: `1px solid ${kwargsState === 'running' ? '#fde68a' : kwargsState === 'done' ? '#bbf7d0' : '#e2e8f0'}`,
                           borderRadius: kwargsOpen ? '6px 6px 0 0' : 6,
                           cursor:'pointer', fontSize:12,
                           color: kwargsState === 'running' ? '#92400e' : kwargsState === 'done' ? '#166534' : '#475569',
                           fontWeight:500, transition:'background 0.3s, border-color 0.3s, color 0.3s' }}
                >
                  <span>{kwargsState === 'running' ? 'Updating\u2026' : kwargsState === 'done' ? '\u2713 Updated' : 'Update parameters'}</span>
                  <span style={{ fontSize:10, transition:'transform .2s',
                                 transform: kwargsOpen ? 'rotate(180deg)' : 'none' }}>▼</span>
                </div>
                {kwargsOpen && (
                  <div style={{ padding:'8px 10px',
                                background: kwargsState === 'running' ? '#fefce8' : kwargsState === 'done' ? '#f0fdf4' : '#f8fafc',
                                border: `1px solid ${kwargsState === 'running' ? '#fde68a' : kwargsState === 'done' ? '#bbf7d0' : '#e2e8f0'}`,
                                borderTop:'none', borderRadius:'0 0 6px 6px', fontSize:12,
                                transition:'background 0.3s, border-color 0.3s' }}>
                    {schema.map(field => {
                      const isPercent = field.max === 1.0;
                      const minVal = isPercent ? (field.min ?? 0.01) * 100 : (field.min ?? 0);
                      const maxVal = isPercent ? 100 : (field.max ?? 100);
                      const step = isPercent ? 1 : (field.type === 'float' ? 0.1 : 1);
                      const displayVal = isPercent
                        ? Math.round((editedKwargs[field.name] ?? field.default) * 100)
                        : (editedKwargs[field.name] ?? field.default);
                      const handleChange = (raw) => {
                        const parsed = parseFloat(raw);
                        const val = isPercent ? parsed / 100 : parsed;
                        setEditedKwargs(prev => ({ ...prev, [field.name]: isNaN(val) ? field.default : val }));
                      };
                      return (
                        <div key={field.name} style={{ marginBottom: 10 }}>
                          <div style={{ display:'flex', alignItems:'center', gap:6, marginBottom:4 }}>
                            <input
                              type="number"
                              step={step}
                              min={minVal}
                              max={maxVal}
                              value={displayVal}
                              onChange={e => handleChange(e.target.value)}
                              style={{ width:52, padding:'2px 4px', border:'1px solid #cbd5e1',
                                       borderRadius:4, fontSize:12, background:'#fff', textAlign:'center' }}
                            />
                            <span style={{ color:'#64748b', fontSize:11, flex:1 }}>{field.label}{isPercent && !field.label.includes('%') ? ' (%)' : ''}</span>
                          </div>
                          <input
                            type="range"
                            step={step}
                            min={minVal}
                            max={maxVal}
                            value={displayVal}
                            onChange={e => handleChange(e.target.value)}
                            style={{ width:'100%', accentColor:'#3b82f6' }}
                          />
                        </div>
                      );
                    })}
                    <button
                      onClick={() => { onKwargsUpdate(editedKwargs); }}
                      disabled={intvRunning}
                      style={{ width: '100%', padding: '5px 8px',
                               background: kwargsState === 'running' ? '#94a3b8' : '#3b82f6',
                               color: '#fff', border: 'none', borderRadius: 5, fontSize: 12,
                               cursor: intvRunning ? 'default' : 'pointer', fontWeight: 600 }}
                    >
                      {intvRunning ? 'Running\u2026' : '\u21ba Update'}
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })()}

      {mode === 'exploration' && selectedRoutes.length > 0 && (
        <div>
          <div className="pane-section-title">Routes</div>
          <div className="chip clickable" onClick={onRoutesClick} style={{ marginBottom: 6 }}>
            <div className="chip-icon" style={{ background: '#ede9fe' }}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="6" cy="6" r="3"/><circle cx="18" cy="18" r="3"/><path d="M6 9v3a3 3 0 0 0 3 3h6"/></svg>
            </div>
            <div>
              <div>{selectedRoutes.length} route{selectedRoutes.length > 1 ? 's' : ''} selected</div>
              <div className="chip-sub">Click to change</div>
            </div>
          </div>
          <div className="route-chips">
            {selectedRoutes.map(r => (
              <div key={r} className="route-chip">
                {r}<span className="route-chip-count">({stopCounts[r] || '?'} packages)</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {step === 'map' && (
        <div className="toggle-section">
          <div className="toggle-row">
            <span className="toggle-label">Show actual outcomes</span>
            <div className={'toggle-switch' + (showActual ? ' on' : '')} onClick={onToggleActual}>
              <div className="toggle-knob"></div>
            </div>
          </div>
          <div className="toggle-row">
            <span className="toggle-label">Show route lines</span>
            <div className={'toggle-switch' + (showLines ? ' on' : '')} onClick={onToggleLines}>
              <div className="toggle-knob"></div>
            </div>
          </div>
          <div className="toggle-row">
            <span className="toggle-label">Show probabilities</span>
            <div className={'toggle-switch' + (showGradient ? ' on' : '')} onClick={onToggleGradient}>
              <div className="toggle-knob"></div>
            </div>
          </div>
          <button className="btn-new-selection" onClick={onNewSelection}>
            &#8635; New Selection
          </button>
        </div>
      )}
    </div>
  );
}

/* ========== MapView (Exploration) ========== */

function MapView({ data, showActual, showLines, showGradient, selectedStop, onStopHover, onStopInfo, onStopChart }) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);
  const [routeColors, setRouteColors] = useState({});
  const onStopHoverRef = useRef(onStopHover);
  const onStopInfoRef  = useRef(onStopInfo);
  const onStopChartRef = useRef(onStopChart);
  useEffect(() => { onStopHoverRef.current = onStopHover; }, [onStopHover]);
  useEffect(() => { onStopInfoRef.current  = onStopInfo;  }, [onStopInfo]);
  useEffect(() => { onStopChartRef.current = onStopChart; }, [onStopChart]);

  useEffect(() => {
    if (!containerRef.current) return;
    const ro = new ResizeObserver(() => { if (mapRef.current) mapRef.current.invalidateSize(); });
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (mapRef.current) return;
    const map = L.map(containerRef.current, { zoomControl: true }).setView([43.7, -79.4], 11);
    L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', {
      attribution: '\u00a9 <a href="https://carto.com/">CARTO</a>',
      maxZoom: 19,
    }).addTo(map);
    mapRef.current = map;
    layerRef.current = L.layerGroup().addTo(map);
    return () => { map.remove(); mapRef.current = null; };
  }, []);

  useEffect(() => {
    if (!mapRef.current || !layerRef.current) return;
    const lg = layerRef.current;
    lg.clearLayers();

    if (!data || data.length === 0) { setRouteColors({}); return; }

    const groups = groupByRoute(data);
    const ids = Object.keys(groups).sort();
    const colors = assignRouteColors(ids);
    setRouteColors(colors);

    const allCoords = [];

    ids.forEach(routeId => {
      const stops = groups[routeId].slice().sort((a, b) => a.seq_num - b.seq_num);
      const coords = stops.map(s => [s.gps_latitude, s.gps_longitude]);
      allCoords.push(...coords);

      if (showLines && coords.length > 1) {
        L.polyline(coords, {
          color: colors[routeId], weight: 3, opacity: 0.55, dashArray: '8 6',
        }).addTo(lg);
      }

      stops.forEach(stop => {
        if (stop.gps_latitude == null || stop.gps_longitude == null) return;
        const isFail = stop.actual === 1;
        const isHighlighted = selectedStop && (stop === selectedStop || stop._stopIdx === selectedStop._stopIdx);
        const coord = [stop.gps_latitude, stop.gps_longitude];

        const hoverHtml = buildTooltip(stop)
          + '<div style="display:flex;gap:6px;margin-top:6px;border-top:1px solid #e5e7eb;padding-top:5px;justify-content:center;">'
          + '<div class="stop-popup-btn" data-action="info" style="cursor:pointer;color:#94a3b8;display:flex;align-items:center;gap:3px;font-size:10px;font-weight:500;" title="Details">'
          + '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
          + '<span>Info</span></div>'
          + '<div class="stop-popup-btn" data-action="chart" style="cursor:pointer;color:#94a3b8;display:flex;align-items:center;gap:3px;font-size:10px;font-weight:500;" title="Time chart">'
          + '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><polyline points="7 14 11 10 14 13 17 8"/></svg>'
          + '<span>Chart</span></div>'
          + '</div>';

        const marker = L.circleMarker(coord, {
          radius: isHighlighted ? 9 : 7,
          fillColor: showGradient ? probToColor(stop.prob) : (isFail && showActual ? '#dc2626' : '#006B3C'),
          color: isHighlighted ? '#0ea5e9' : ((showActual && isFail) ? '#dc2626' : '#ffffff'),
          weight: isHighlighted ? 3 : ((showActual && isFail) ? 3.5 : 2),
          opacity: 1,
          fillOpacity: 0.85,
        })
        .bindPopup(hoverHtml, { className: 'stop-hover-tooltip', closeButton: false, offset: [0, -6], autoPan: false })
        .addTo(lg);

        let closeTimer = null;
        const cancelClose = () => { if (closeTimer) { clearTimeout(closeTimer); closeTimer = null; } };
        const scheduleClose = () => { cancelClose(); closeTimer = setTimeout(() => marker.closePopup(), 300); };

        marker.on('mouseover', () => {
          cancelClose(); marker.openPopup();
          if (onStopHoverRef.current) onStopHoverRef.current(stop);
        });
        marker.on('mouseout', () => {
          scheduleClose();
          if (onStopHoverRef.current) onStopHoverRef.current(null);
        });
        marker.on('popupopen', () => {
          setTimeout(() => {
            const el = marker.getPopup() && marker.getPopup().getElement();
            if (!el) return;
            el.addEventListener('mouseenter', cancelClose);
            el.addEventListener('mouseleave', scheduleClose);
            el.querySelectorAll('.stop-popup-btn').forEach(btn => {
              btn.onmouseenter = () => { btn.style.color = '#3b82f6'; };
              btn.onmouseleave = () => { btn.style.color = '#94a3b8'; };
              btn.onclick = (e) => {
                e.stopPropagation();
                const action = btn.getAttribute('data-action');
                if (action === 'info'  && onStopInfoRef.current)  onStopInfoRef.current(stop);
                if (action === 'chart' && onStopChartRef.current) onStopChartRef.current(stop);
                marker.closePopup();
              };
            });
          }, 30);
        });

        if (isHighlighted) {
          const pulseIcon = L.divIcon({
            className: '',
            html: '<div class="intv-pulse-ring"></div>',
            iconSize: [18, 18], iconAnchor: [9, 9],
          });
          L.marker(coord, { icon: pulseIcon, interactive: false, zIndexOffset: -10 }).addTo(lg);
        }
      });
    });

    if (allCoords.length > 0) {
      mapRef.current.fitBounds(L.latLngBounds(allCoords), { padding: [40, 40] });
    }
    setTimeout(() => { if (mapRef.current) mapRef.current.invalidateSize(); }, 200);
  }, [data, showActual, showLines, showGradient, selectedStop]);

  const routeIds = Object.keys(routeColors).sort();

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <div ref={containerRef} style={{ width: '100%', height: '100%' }}></div>
      {data && data.length > 0 && (
        <React.Fragment>
          {showGradient && (
            <div className="legend" style={{ bottom: 16, right: 16 }}>
              <div className="legend-title">Failure Probability</div>
              <div className="legend-bar"></div>
              <div className="legend-labels"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
          )}
          <div className="route-legend">
            <div className="route-legend-title">Routes</div>
            {routeIds.map(id => (
              <div key={id} className="route-legend-item">
                <div className="route-legend-swatch" style={{ background: routeColors[id] }}></div>
                <span>{id}</span>
              </div>
            ))}
          </div>
        </React.Fragment>
      )}
    </div>
  );
}

/* ---------- ExplorationView ---------- */

function ExplorationView({ data, showActual, showLines, showGradient }) {
  const [infoStop, setInfoStop] = useState(null);
  const [chartStop, setChartStop] = useState(null);
  const [chartPct, setChartPct] = useState(50);
  const mapColRef = useRef(null);

  // Tag each stop with its index for time-chart lookups
  const taggedData = useMemo(() => (data || []).map((s, i) => ({ ...s, _stopIdx: i })), [data]);

  return (
    <div className="map-container" style={{ position: 'relative', display: 'flex', flexDirection: 'column' }}>
      <div ref={mapColRef} style={{ flex: 1, minHeight: 0, position: 'relative', display: 'flex', flexDirection: 'column' }}>
        <div style={{ height: chartStop !== null ? (100 - chartPct) + '%' : '100%', minHeight: 0, transition: chartStop !== null ? 'none' : 'height 0.3s' }}>
          <MapView
            data={taggedData}
            showActual={showActual}
            showLines={showLines}
            showGradient={showGradient}
            onStopInfo={(stop) => setInfoStop(prev => prev && prev._stopIdx === stop._stopIdx ? null : stop)}
            onStopChart={(stop) => setChartStop(prev => prev && prev._stopIdx === stop._stopIdx ? null : stop)}
          />
        </div>
        {chartStop !== null && (
          <>
            <div className="resize-handle" onMouseDown={e => {
              e.preventDefault();
              const col = mapColRef.current;
              if (!col) return;
              const startY = e.clientY;
              const startPct = chartPct;
              const colH = col.getBoundingClientRect().height;
              const onMove = (ev) => {
                const dy = ev.clientY - startY;
                const newPct = Math.max(20, Math.min(80, startPct - (dy / colH) * 100));
                setChartPct(newPct);
              };
              const onUp = () => { document.removeEventListener('mousemove', onMove); document.removeEventListener('mouseup', onUp); };
              document.addEventListener('mousemove', onMove);
              document.addEventListener('mouseup', onUp);
            }} />
            <div style={{ height: chartPct + '%', minHeight: 0 }}>
              <TimeChart
                stopIdx={chartStop._stopIdx}
                stop={chartStop}
                onClose={() => setChartStop(null)}
                showLabels={false}
                endpoint='/api/exploration-time-chart'
              />
            </div>
          </>
        )}
      </div>
      {/* Info popover overlay */}
      {infoStop && (() => {
        const stop = infoStop;
        const pc = stop.postal_code ?? '';
        const fmtPC = pc.length === 6 ? pc.slice(0,3) + ' ' + pc.slice(3) : pc || 'N/A';
        return (
          <div style={{
            position: 'absolute', top: 16, left: 16, zIndex: 800,
            background: '#fff', border: '1px solid #e2e8f0', borderRadius: 10,
            padding: '12px 16px', fontSize: 12, lineHeight: 1.7,
            boxShadow: '0 4px 20px rgba(0,0,0,0.12)', minWidth: 220,
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <span style={{ fontWeight: 600, color: '#1a1a2e', fontSize: 13 }}>Package Details</span>
              <span style={{ cursor: 'pointer', color: '#94a3b8', fontSize: 16, lineHeight: 1 }}
                    onClick={() => setInfoStop(null)}>×</span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '2px 16px' }}>
              <div><strong>Terminal:</strong> {stop.terminal_id ?? 'N/A'}</div>
              <div><strong>Route:</strong> {stop.route_id ?? 'N/A'}</div>
              <div><strong>Postal Code:</strong> {fmtPC}</div>
              <div><strong>Municipality:</strong> {stop.municip_nam ?? 'N/A'}</div>
              <div><strong>Sequence:</strong> #{stop.seq_num ?? 'N/A'}</div>
              <div><strong>Probability:</strong> {((stop.prob ?? 0) * 100).toFixed(1)}%</div>
            </div>
          </div>
        );
      })()}
    </div>
  );
}

/* ========== INTERVENTION COMPONENTS ========== */

/* ---------- CriteriaSelector ---------- */

function CriteriaSelector({ criteria, onRun, loading }) {
  const methods = Object.keys(criteria);

  // Seed defaults from the first method's schema (both have min_recall_failure)
  const seedDefaults = (method) => {
    const defaults = {};
    (criteria[method]?.kwargs_schema || []).forEach(f => { defaults[f.name] = f.default; });
    return defaults;
  };

  const [selected, setSelected] = useState(null);
  const [kwargs, setKwargs] = useState(seedDefaults(methods[0] || 'pr_auc'));

  const handleSelect = (method) => {
    setSelected(method);
    // Reset to this method's own defaults — don't carry over params from other methods.
    setKwargs(seedDefaults(method));
  };

  const handleChange = (name, value) => {
    setKwargs(prev => ({ ...prev, [name]: parseFloat(value) }));
  };

  const handleRun = () => {
    if (selected) onRun(selected, kwargs);
  };

  const minRecallPct = Math.round((kwargs['min_recall_failure'] ?? 0.15) * 100);

  const methodDesc = {
    pr_auc: 'Selects the model with the best precision-recall tradeoff on held-out validation data.',
    intervention_cost: 'Selects the model and threshold that minimizes net cost: false alarms × cost_fp + missed failures × cost_fn − caught failures × saving_tp.',
  };

  return (
    <div className="step-content" style={{ maxWidth: 700 }}>
      <h2 className="step-title">Choose model selection method</h2>
      <p className="step-subtitle">How should the best model be picked?</p>

      {/* Selection cards */}
      <div className="intv-criteria-row" style={{ justifyContent: 'center' }}>
        {methods.map(method => {
          const info = criteria[method];
          const isSelected = selected === method;
          // Cost fields: everything except min_recall_failure (shown separately below)
          const costFields = info.kwargs_schema.filter(f => f.name !== 'min_recall_failure');
          return (
            <div
              key={method}
              className={'intv-criteria-card' + (isSelected ? ' intv-criteria-selected' : '')}
              style={{ maxWidth: 300 }}
              onClick={() => handleSelect(method)}
            >
              <div className="intv-criteria-title">{info.label}</div>
              <div className="intv-criteria-desc">{methodDesc[method]}</div>
              {isSelected && costFields.length > 0 && (
                <div className="intv-criteria-inputs" onClick={e => e.stopPropagation()}>
                  {costFields.map(field => (
                    <div key={field.name}>
                      <div className="intv-input-label">{field.label}</div>
                      <input
                        className="intv-input"
                        type="number"
                        min={field.min ?? 0}
                        step={0.5}
                        value={kwargs[field.name] ?? field.default}
                        onChange={e => handleChange(field.name, e.target.value)}
                      />
                    </div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Shared min_recall slider — only for pr_auc (cost sweep doesn't need a recall floor) */}
      {selected && selected !== 'intervention_cost' && (
        <div style={{ marginTop: 24, padding: '16px 20px', background: '#f8f9fb',
                      border: '1px solid #e2e8f0', borderRadius: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: '#374151' }}>Minimum recall</span>
            <span style={{ fontSize: 15, fontWeight: 700, color: '#3b82f6' }}>{minRecallPct}%</span>
          </div>
          <input
            type="range"
            min={1} max={100} step={1}
            value={minRecallPct}
            onChange={e => handleChange('min_recall_failure', parseFloat(e.target.value) / 100)}
            style={{ width: '100%', accentColor: '#3b82f6' }}
          />
          <div style={{ fontSize: 11, color: '#9ca3af', marginTop: 4 }}>
            Flag the fewest stops that still catch at least {minRecallPct}% of true failures.
          </div>
        </div>
      )}

      <button
        className="intv-run-btn"
        style={{ marginTop: 24 }}
        disabled={!selected || loading}
        onClick={handleRun}
      >
        {loading ? (
          <span>Running… <span className="intv-spinner"></span></span>
        ) : (
          'Run Intervention'
        )}
      </button>
    </div>
  );
}

/* ---------- DecisionSummary ---------- */

function DecisionSummary({ result }) {
  const { best_model, decision_type, decision_value, implied_threshold, summary } = result;

  const flagLabel = decision_type === 'k_rate'
    ? `Top ${(decision_value * 100).toFixed(1)}% of stops (threshold ≈ ${implied_threshold.toFixed(3)})`
    : `Threshold = ${implied_threshold.toFixed(3)}`;

  return (
    <div className="intv-summary-banner">
      <div className="intv-summary-row">
        <span><strong>Best model:</strong> {best_model}</span>
        <span className="intv-summary-dot">·</span>
        <span><strong>Flagging:</strong> {flagLabel}</span>
      </div>
      <div className="intv-summary-row" style={{ marginTop: 4 }}>
        <span><strong>Precision:</strong> {summary.precision.toFixed(2)}</span>
        <span className="intv-summary-dot">·</span>
        <span><strong>Recall:</strong> {summary.recall.toFixed(2)}</span>
        <span className="intv-summary-dot">·</span>
        <span><strong>Flagged:</strong> {summary.n_flagged} / {summary.n_total}</span>
        <span className="intv-summary-dot">·</span>
        <span><strong>True failures:</strong> {summary.n_true_failures}</span>
      </div>
    </div>
  );
}

/* ---------- PlaceholderResult ---------- */

function PlaceholderResult() {
  return (
    <div className="intv-placeholder">
      Detailed stop-level view coming soon. Use the summary metrics above.
    </div>
  );
}

/* ---------- InterventionMapView ---------- */

function InterventionMapView({ allStops, routeStops, selectedStop, showGradient, showLines, onStopClick, onStopDblClick, onStopInfo, onStopChart, onStopHover }) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);
  // Store callbacks in refs so Leaflet event handlers see latest versions
  const onStopInfoRef = useRef(onStopInfo);
  const onStopChartRef = useRef(onStopChart);
  const onStopHoverRef = useRef(onStopHover);
  const onStopClickRef = useRef(onStopClick);
  const onStopDblClickRef = useRef(onStopDblClick);
  useEffect(() => { onStopInfoRef.current = onStopInfo; }, [onStopInfo]);
  useEffect(() => { onStopChartRef.current = onStopChart; }, [onStopChart]);
  useEffect(() => { onStopHoverRef.current = onStopHover; }, [onStopHover]);
  useEffect(() => { onStopClickRef.current = onStopClick; }, [onStopClick]);
  useEffect(() => { onStopDblClickRef.current = onStopDblClick; }, [onStopDblClick]);

  // Resize map when container changes size (e.g. chart panel opens/closes)
  useEffect(() => {
    if (!containerRef.current) return;
    const ro = new ResizeObserver(() => { if (mapRef.current) mapRef.current.invalidateSize(); });
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  // Init map once
  useEffect(() => {
    if (mapRef.current) return;
    const map = L.map(containerRef.current, { zoomControl: true }).setView([43.7, -79.4], 11);
    L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', {
      attribution: '\u00a9 <a href="https://carto.com/">CARTO</a>',
      maxZoom: 19,
    }).addTo(map);
    mapRef.current = map;
    layerRef.current = L.layerGroup().addTo(map);
    return () => { map.remove(); mapRef.current = null; };
  }, []);

  // Redraw when data or gradient changes
  useEffect(() => {
    if (!mapRef.current || !layerRef.current) return;
    const lg = layerRef.current;
    lg.clearLayers();

    const stops = routeStops || allStops;
    if (!stops || stops.length === 0) return;

    const allCoords = [];

    // Draw polyline for route view (only when showLines)
    if (showLines && routeStops && routeStops.length > 1) {
      const sorted = routeStops.slice().sort((a, b) => a.seq_num - b.seq_num);
      const coords = sorted.map(s => [s.gps_latitude, s.gps_longitude]);
      L.polyline(coords, {
        color: '#457b9d', weight: 3, opacity: 0.55, dashArray: '8 6',
      }).addTo(lg);
    }

    stops.forEach(stop => {
      if (stop.gps_latitude == null || stop.gps_longitude == null) return;
      const coord = [stop.gps_latitude, stop.gps_longitude];
      allCoords.push(coord);

      const isHighlighted = selectedStop && stop === selectedStop;
      const radius = isHighlighted ? 9 : 7;

      const hoverHtml = buildTooltip(stop)
        + '<div style="display:flex;gap:6px;margin-top:6px;border-top:1px solid #e5e7eb;padding-top:5px;justify-content:center;">'
        + '<div class="stop-popup-btn" data-action="info" style="cursor:pointer;color:#94a3b8;display:flex;align-items:center;gap:3px;font-size:10px;font-weight:500;" title="Details">'
        + '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
        + '<span>Info</span></div>'
        + '<div class="stop-popup-btn" data-action="chart" style="cursor:pointer;color:#94a3b8;display:flex;align-items:center;gap:3px;font-size:10px;font-weight:500;" title="Time chart">'
        + '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><polyline points="7 14 11 10 14 13 17 8"/></svg>'
        + '<span>Chart</span></div>'
        + '</div>';

      const marker = L.circleMarker(coord, {
        radius,
        fillColor: showGradient ? probToColor(stop.prob) : '#006B3C',
        color: isHighlighted ? '#0ea5e9' : '#ffffff',
        weight: isHighlighted ? 3 : 2,
        opacity: 1,
        fillOpacity: 0.85,
      })
      .bindPopup(hoverHtml, {
        className: 'stop-hover-tooltip', closeButton: false,
        offset: [0, -6], autoPan: false,
      })
      .addTo(lg);

      // Distinguish single click (scroll + highlight) from double click (enter route).
      // On a double click Leaflet fires: click → click → dblclick.
      // We debounce the click so only the single-click action fires when there
      // is no follow-up click within 250 ms.
      let clickTimer = null;
      marker.on('click', (e) => {
        if (clickTimer) {
          clearTimeout(clickTimer);
          clickTimer = null;
          if (onStopDblClickRef.current) onStopDblClickRef.current(stop);
        } else {
          clickTimer = setTimeout(() => {
            clickTimer = null;
            if (onStopClickRef.current) onStopClickRef.current(stop);
          }, 250);
        }
      });
      // Prevent Leaflet's default double-click map zoom.
      marker.on('dblclick', (e) => { L.DomEvent.stopPropagation(e); });

      // Hover-to-open popup with delayed close so user can reach it
      let closeTimer = null;
      const cancelClose = () => { if (closeTimer) { clearTimeout(closeTimer); closeTimer = null; } };
      const scheduleClose = () => { cancelClose(); closeTimer = setTimeout(() => marker.closePopup(), 300); };

      marker.on('mouseover', () => {
        cancelClose(); marker.openPopup();
        if (onStopHoverRef.current) onStopHoverRef.current(stop);
      });
      marker.on('mouseout', () => {
        scheduleClose();
        if (onStopHoverRef.current) onStopHoverRef.current(null);
      });

      marker.on('popupopen', () => {
        setTimeout(() => {
          const el = marker.getPopup() && marker.getPopup().getElement();
          if (!el) return;
          // Keep popup open while mouse is inside it
          el.addEventListener('mouseenter', cancelClose);
          el.addEventListener('mouseleave', scheduleClose);
          el.querySelectorAll('.stop-popup-btn').forEach(btn => {
            btn.onmouseenter = () => { btn.style.color = '#3b82f6'; };
            btn.onmouseleave = () => { btn.style.color = '#94a3b8'; };
            btn.onclick = (e) => {
              e.stopPropagation();
              const action = btn.getAttribute('data-action');
              if (action === 'info' && onStopInfoRef.current) onStopInfoRef.current(stop);
              if (action === 'chart' && onStopChartRef.current) onStopChartRef.current(stop);
              marker.closePopup();
            };
          });
        }, 30);
      });

      if (isHighlighted) {
        const pulseIcon = L.divIcon({
          className: '',
          html: '<div class="intv-pulse-ring"></div>',
          iconSize: [18, 18],
          iconAnchor: [9, 9],
        });
        L.marker(coord, { icon: pulseIcon, interactive: false, zIndexOffset: -10 }).addTo(lg);
      }
    });

    if (allCoords.length > 0) {
      mapRef.current.fitBounds(L.latLngBounds(allCoords), { padding: [40, 40] });
    }
    setTimeout(() => { if (mapRef.current) mapRef.current.invalidateSize(); }, 150);
  }, [allStops, routeStops, selectedStop, showGradient, showLines]);

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <div ref={containerRef} style={{ width: '100%', height: '100%' }}></div>
      {showGradient && (
        <div className="legend" style={{ bottom: 16, right: 16 }}>
          <div className="legend-title">Failure Probability</div>
          <div className="legend-bar"></div>
          <div className="legend-labels"><span>0%</span><span>50%</span><span>100%</span></div>
        </div>
      )}
    </div>
  );
}

/* ---------- TimeChart ---------- */

function TimeChart({ stopIdx, stop, onClose, showLabels, endpoint = '/api/time-chart' }) {
  const canvasRef = useRef(null);
  const chartRef = useRef(null);
  // Keep chartData and selectedDayIdx in refs so Effect 2 can read latest values
  // without being a dependency — this prevents unnecessary chart rebuilds.
  const chartDataRef = useRef(null);
  const selectedDayIdxRef = useRef(0);
  // Threshold ref read by the band plugin on every draw call.
  const thresholdRef = useRef(0.5);

  // Custom plugin: draws red (Fail) band above threshold and green (Success) band below.
  // Reads thresholdRef so it always uses the latest value without recreating the chart.
  const bandPluginRef = useRef({
    id: 'thresholdBands',
    beforeDraw(chart) {
      const { ctx, chartArea: { top, bottom, left, right }, scales } = chart;
      if (!scales.y) return;
      const yThresh = scales.y.getPixelForValue(thresholdRef.current);
      const clampedY = Math.max(top, Math.min(bottom, yThresh));

      ctx.save();
      // Clip all drawing to the chart plot area only
      ctx.beginPath();
      ctx.rect(left, top, right - left, bottom - top);
      ctx.clip();

      // Red (Fail) band above threshold
      ctx.fillStyle = '#FAEDED';
      ctx.fillRect(left, top, right - left, clampedY - top);

      // Green (Success) band below threshold
      ctx.fillStyle = '#EDF9ED';
      ctx.fillRect(left, clampedY, right - left, bottom - clampedY);

      // Watermark text — use rgba() since canvas ignores 8-digit hex alpha
      ctx.textAlign = 'right';
      ctx.font = 'bold 11px sans-serif';

      if (clampedY - top > 16) {
        ctx.fillStyle = 'rgba(174, 43, 41, 0.25)';
        ctx.fillText('Fail', right - 4, top + 14);
      }

      if (bottom - clampedY > 16) {
        ctx.fillStyle = 'rgba(45, 122, 45, 0.25)';
        ctx.fillText('Success', right - 4, bottom - 4);
      }

      ctx.restore();
    },
  });

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  // renderTick increments whenever the chart should redraw (but NOT reset zoom).
  const [renderTick, setRenderTick] = useState(0);
  // selectedDayIdx as state so the slider UI stays reactive.
  const [selectedDayIdx, setSelectedDayIdx] = useState(0);

  const setDay = (idx) => {
    selectedDayIdxRef.current = idx;
    setSelectedDayIdx(idx);
    setRenderTick(t => t + 1);
  };

  // Effect 1: fetch data when stop changes. Never clears the existing chart.
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stop_index: stopIdx }),
    })
      .then(r => { if (!r.ok) throw new Error('Failed to load chart'); return r.json(); })
      .then(data => {
        if (cancelled) return;
        chartDataRef.current = data;
        selectedDayIdxRef.current = 0;
        setSelectedDayIdx(0);
        setLoading(false);
        setRenderTick(t => t + 1);
      })
      .catch(e => { if (!cancelled) { setError(e.message); setLoading(false); } });

    return () => { cancelled = true; };
  }, [stopIdx]);

  // Derive ordered days for the slider UI (computed from ref, not state)
  const orderedDays = chartDataRef.current ? (() => {
    const seen = new Set(), days = [];
    for (const dc of chartDataRef.current.curves) {
      if (!seen.has(dc.day_name)) { days.push(dc.day_name); seen.add(dc.day_name); }
    }
    return days;
  })() : [];

  // Effect 2: update chart whenever renderTick changes.
  // Uses refs for data/dayIdx so it never resets zoom when only day or stop changes.
  useEffect(() => {
    const data = chartDataRef.current;
    if (!data || !canvasRef.current) return;

    const dayIdx = selectedDayIdxRef.current;
    const days = (() => {
      const seen = new Set(), d = [];
      for (const dc of data.curves) { if (!seen.has(dc.day_name)) { d.push(dc.day_name); seen.add(dc.day_name); } }
      return d;
    })();
    const selectedDayName = days[dayIdx] ?? days[0] ?? null;
    const isRefDay = dayIdx === 0;

    const displayCurves = selectedDayName
      ? data.curves.filter(dc => dc.day_name === selectedDayName)
      : [...data.curves];
    displayCurves.sort((a, b) => a.event_minute - b.event_minute);

    const xMin = data.start_minute ?? (displayCurves[0]?.event_minute ?? 0);
    const xMax = data.end_minute ?? (displayCurves[displayCurves.length - 1]?.event_minute ?? 1200);

    // Update threshold ref so the band plugin picks up the new value on next draw.
    thresholdRef.current = data.decision_line ?? 0.5;

    const datasets = [{
      label: selectedDayName || 'Curve',
      data: displayCurves.map(dc => ({ x: dc.event_minute, y: dc.proba_failure })),
      borderColor: '#1e40af',
      backgroundColor: 'transparent',
      borderWidth: 2.5,
      pointRadius: 0,
      tension: 0.3,
      fill: false,
      order: 1,
    }];

    if (isRefDay && data.reference && data.reference.minute != null) {
      const refPoint = displayCurves.find(dc => dc.is_reference) ??
        displayCurves.reduce((best, dc) =>
          Math.abs(dc.event_minute - data.reference.minute) < Math.abs(best.event_minute - data.reference.minute) ? dc : best,
          displayCurves[0]);
      const refProba = refPoint ? refPoint.proba_failure : data.decision_line;
      const markerColor = showLabels
        ? ((stop && stop.y_true === 1) ? '#AE2B29' : '#2D7A2D')
        : '#475569';
      datasets.push({
        label: 'Attempted delivery',
        data: [{ x: data.reference.minute, y: refProba }],
        borderColor: markerColor,
        backgroundColor: markerColor,
        pointRadius: 7,
        pointStyle: 'circle',
        showLine: false,
        _isMarker: true,
        order: 0,
      });
    }

    if (chartRef.current) {
      // Update data in-place — do NOT touch x.min / x.max so zoom is preserved.
      chartRef.current.data.datasets = datasets;
      chartRef.current.update('none');
    } else {
      chartRef.current = new Chart(canvasRef.current, {
        type: 'line',
        data: { datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          scales: {
            x: {
              type: 'linear',
              min: xMin,
              max: xMax,
              grid: { display: false },
              ticks: {
                stepSize: 30,
                callback: v => {
                  if (v % 60 === 0) {
                    return String(Math.floor(v / 60)).padStart(2,'0') + ':00';
                  }
                  return '';
                },
                font: { size: 10 },
                maxRotation: 45,
                autoSkip: false,
              },
            },
            y: {
              grid: { display: false },
              title: { display: true, text: 'P(failure)', font: { size: 11 } },
              min: 0, max: 1,
              ticks: { font: { size: 10 } },
            },
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              filter: ctx => ctx.dataset._isMarker !== true,
              callbacks: {
                title: () => '',
                label: ctx => {
                  const v = ctx.parsed.x;
                  const h = String(Math.floor(v / 60)).padStart(2,'0');
                  const m = String(v % 60).padStart(2,'0');
                  return [
                    (ctx.parsed.y * 100).toFixed(1) + '%',
                    h + ':' + m,
                  ];
                },
              },
            },
          },
        },
        plugins: [bandPluginRef.current],
      });
    }
  }, [renderTick, showLabels]);

  // Destroy only on unmount
  useEffect(() => {
    return () => { if (chartRef.current) { chartRef.current.destroy(); chartRef.current = null; } };
  }, []);

  // Format stop info line
  const infoLine = (() => {
    if (!stop) return '';
    const pc = stop.postal_code ?? '';
    const fmtPC = pc.length === 6 ? pc.slice(0,3) + ' ' + pc.slice(3) : pc || '';
    const refDay = chartDataRef.current?.reference?.day_name ?? '';
    const parts = [stop.address_line, fmtPC, stop.terminal_id, stop.route_id, refDay]
      .filter(Boolean);
    return parts.join(' | ');
  })();

  const dayAbbr = name => name ? name.slice(0, 3) : '';

  return (
    <div className="time-chart-panel" style={{ height: '100%', display:'flex', flexDirection:'column' }}>
      {/* Header: title centered, close button top-right */}
      <div style={{ position:'relative', textAlign:'center', marginBottom:2, flexShrink:0 }}>
        <span style={{ fontSize:13, fontWeight:600, color:'#334155' }}>Time-Sensitivity Chart</span>
        <button onClick={onClose} style={{ position:'absolute', right:0, top:0, background:'none', border:'none', cursor:'pointer', fontSize:16, color:'#94a3b8', lineHeight:1 }}>✕</button>
      </div>
      {/* Info line */}
      {infoLine && (
        <div style={{ textAlign:'center', fontSize:10, color:'#64748b', marginBottom:6, flexShrink:0, whiteSpace:'nowrap', overflow:'hidden', textOverflow:'ellipsis' }}>
          {infoLine}
        </div>
      )}
      {loading && <div style={{ color:'#94a3b8', fontSize:12, textAlign:'center', padding:24 }}>Loading chart…</div>}
      {error && <div style={{ color:'#dc2626', fontSize:12, textAlign:'center', padding:24 }}>{error}</div>}
      {/* Chart + slider row */}
      <div style={{ flex:1, minHeight:0, display:'flex', gap:4 }}>
        <div style={{ flex:1, minHeight:0, position:'relative' }}>
          <canvas ref={canvasRef} style={{ display: loading || error ? 'none' : 'block' }}></canvas>
        </div>
        {/* Vertical day slider */}
        {!loading && !error && orderedDays.length > 0 && (
          <div style={{ display:'flex', flexDirection:'column', alignItems:'center', justifyContent:'space-between', paddingTop:8, paddingBottom:24, flexShrink:0, width:36 }}>
            {/* Day labels top→bottom = idx 4→0; slider goes 0(bottom) to 4(top) */}
            {[...orderedDays].reverse().map((name, revIdx) => {
              const idx = orderedDays.length - 1 - revIdx;
              return (
                <span
                  key={name}
                  onClick={() => setDay(idx)}
                  style={{
                    fontSize: 9, fontWeight: selectedDayIdx === idx ? 700 : 400,
                    color: selectedDayIdx === idx ? '#6366f1' : '#94a3b8',
                    cursor: 'pointer', userSelect: 'none', lineHeight: 1,
                    borderBottom: selectedDayIdx === idx ? '2px solid #6366f1' : '2px solid transparent',
                  }}
                >{dayAbbr(name)}</span>
              );
            })}
            <input
              type="range"
              min={0} max={orderedDays.length - 1}
              value={selectedDayIdx}
              onChange={e => setDay(Number(e.target.value))}
              style={{ writingMode:'vertical-lr', direction:'rtl', height:'calc(100% - 10px)', width:18, cursor:'pointer', accentColor:'#6366f1' }}
            />
          </div>
        )}
      </div>
    </div>
  );
}

/* ---------- StopCard ---------- */

function StopCard({ stop, rank, inRouteView, isCollapsed, isHighlighted, showLabels, showGradient, onClick, onDoubleClick, onInfoToggle, onChartToggle, showInfo, showChart }) {
  // Left border: gradient mode → prob color; else flagged=warm amber, not-flagged=soft indigo
  const borderColor = showGradient
    ? probToColor(stop.prob)
    : '#4a646c';
  const highlightStyle = isHighlighted ? { background: '#e0f2fe', borderLeftColor: '#0ea5e9', borderLeftWidth: 4, boxShadow: '0 2px 10px rgba(14,165,233,0.2)' } : {};

  // Model prediction badge (always visible)
  const predBadge = stop.flagged === 1
    ? { text: '⚡ Flagged', style: { background: '#fff7ed', color: '#c2410c', border: '1px solid #fed7aa' } }
    : { text: '○ Not flagged', style: { background: '#f0fdf4', color: '#166534', border: '1px solid #bbf7d0' } };

  // Actual outcome badge (only when showLabels)
  let outcomeBadge = null;
  if (showLabels && stop.y_true !== undefined && stop.flagged !== undefined) {
    const tp = stop.y_true === 1 && stop.flagged === 1;
    const fp = stop.y_true === 0 && stop.flagged === 1;
    const fn = stop.y_true === 1 && stop.flagged === 0;
    const tn = stop.y_true === 0 && stop.flagged === 0;
    if (tp)  outcomeBadge = { text: '✓ True positive',   style: { background: '#dcfce7', color: '#15803d', border: '1px solid #86efac' } };
    if (fp)  outcomeBadge = { text: '⚠ False alarm',     style: { background: '#fef9c3', color: '#854d0e', border: '1px solid #fde047' } };
    if (fn)  outcomeBadge = { text: '✗ Missed failure',  style: { background: '#fee2e2', color: '#991b1b', border: '1px solid #fca5a5' } };
    if (tn)  outcomeBadge = { text: '– True negative',   style: { background: '#f1f5f9', color: '#475569', border: '1px solid #cbd5e1' } };
  }

  const badgeStyle = { fontSize: 10, fontWeight: 600, padding: '2px 6px', borderRadius: 4, whiteSpace: 'nowrap' };

  if (isCollapsed) {
    return (
      <div className="intv-card" style={{ borderLeftColor: borderColor, ...highlightStyle }} onClick={onClick}>
        <div className="intv-card-collapsed">
          {!inRouteView && <><span className="intv-rank" style={{ marginRight: 4 }}>{rank}</span><span style={{ color: '#94a3b8', marginRight: 6, fontSize: 12 }}>|</span></>}
          <span className="intv-address" style={{ flex: 1, fontSize: 12 }}>{stop.address_line || 'N/A'}</span>
          {onClick && <span className="intv-chevron">▼</span>}
        </div>
      </div>
    );
  }

  const infoSvg = (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>
    </svg>
  );
  const chartSvg = (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="3" y="3" width="18" height="18" rx="2"/><polyline points="7 14 11 10 14 13 17 8"/>
    </svg>
  );

  return (
    <div className="intv-card" style={{ borderLeftColor: borderColor, ...highlightStyle }}>
      <div className="intv-card-header" onClick={onClick} onDoubleClick={onDoubleClick}>
        <div className="intv-card-left">
          {inRouteView ? (
            <div style={{ marginBottom:2 }}>
              <span style={{ fontSize:10, fontWeight:600, color:'#94a3b8', textTransform:'uppercase', letterSpacing:'0.05em' }}>Stop #{rank}</span>
              <div className="intv-address" style={{ marginTop:1 }}>{stop.address_line || 'N/A'}</div>
            </div>
          ) : (
            <div style={{ display:'flex', alignItems:'baseline', gap:6, marginBottom:2 }}>
              <span className="intv-rank">{rank}</span>
              <span style={{ color:'#94a3b8', fontSize:12 }}>|</span>
              <span className="intv-address">{stop.address_line || 'N/A'}</span>
            </div>
          )}
          <div className="intv-prob">prob: {(stop.prob ?? 0).toFixed(2)}</div>
        </div>
        <div className="intv-badges" style={{ gap: 4 }}>
          <span style={{ ...badgeStyle, ...predBadge.style }}>{predBadge.text}</span>
          {outcomeBadge && <span style={{ ...badgeStyle, ...outcomeBadge.style }}>{outcomeBadge.text}</span>}
        </div>
      </div>
      {/* Action icons */}
      <div className="stop-actions">
        <div
          className={'stop-action-btn stop-action-info' + (showInfo ? ' active' : '')}
          title="Stop details"
          onClick={e => { e.stopPropagation(); onInfoToggle && onInfoToggle(); }}
        >{infoSvg}</div>
        <div
          className={'stop-action-btn stop-action-chart' + (showChart ? ' active' : '')}
          title="Time-sensitivity chart"
          onClick={e => { e.stopPropagation(); onChartToggle && onChartToggle(); }}
        >{chartSvg}</div>
      </div>
      {/* Info popover */}
      {showInfo && (() => {
        const pc = stop.postal_code ?? '';
        const fmtPC = pc.length === 6 ? pc.slice(0,3) + ' ' + pc.slice(3) : pc || 'N/A';
        return (
          <div className="stop-info-popover" style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:'2px 16px' }}>
            <div><strong>Terminal:</strong> {stop.terminal_id ?? 'N/A'}</div>
            <div><strong>Route:</strong> {stop.route_id ?? 'N/A'}</div>
            <div><strong>Postal Code:</strong> {fmtPC}</div>
            <div><strong>Municipality:</strong> {stop.municip_nam ?? 'N/A'}</div>
            <div><strong>Sequence:</strong> #{stop.seq_num ?? 'N/A'}</div>
          </div>
        );
      })()}
    </div>
  );
}

/* ---------- StopCardList ---------- */

function StopCardList({ flaggedStops, allStops, onBack }) {
  // selectedFlaggedIdx: which flagged stop was clicked → enters route view
  const [selectedFlaggedIdx, setSelectedFlaggedIdx] = useState(null);
  // highlightedStop: the stop highlighted on the map (any stop in route view, or null)
  const [highlightedStop, setHighlightedStop] = useState(null);
  const [showGradient, setShowGradient] = useState(false);
  const [showLabels, setShowLabels] = useState(false);
  const [showLines, setShowLines] = useState(true);
  const [infoStopIdx, setInfoStopIdx] = useState(null);   // which stop's info popover is open
  const [chartStopIdx, setChartStopIdx] = useState(null);  // which stop's chart is shown
  const [hoveredMapStop, setHoveredMapStop] = useState(null); // stop hovered on map
  const [chartPct, setChartPct] = useState(50); // chart panel height as % of map col
  const [stopListCollapsed, setStopListCollapsed] = useState(false);
  const cardRefs = useRef([]);
  const mapColRef = useRef(null);

  // Reset to flagged-stop view whenever the result is updated (flaggedStops array changes)
  useEffect(() => {
    setSelectedFlaggedIdx(null);
    setHighlightedStop(null);
    setInfoStopIdx(null);
    setChartStopIdx(null);
  }, [flaggedStops]);

  const inRouteView = selectedFlaggedIdx !== null;
  const anchorStop = inRouteView ? flaggedStops[selectedFlaggedIdx] : null;

  // All stops in the anchor stop's route+terminal, sorted by sequence
  const routeStops = useMemo(() => {
    if (!anchorStop) return null;
    return allStops
      .filter(s =>
        String(s.route_id) === String(anchorStop.route_id) &&
        String(s.terminal_id) === String(anchorStop.terminal_id)
      )
      .sort((a, b) => (a.seq_num ?? 0) - (b.seq_num ?? 0));
  }, [anchorStop, allStops]);

  const enterRouteView = (idx) => {
    setSelectedFlaggedIdx(idx);
    setHighlightedStop(flaggedStops[idx]);
  };

  const exitRouteView = () => {
    setSelectedFlaggedIdx(null);
    setHighlightedStop(null);
  };

  // Map marker single click: scroll to card + highlight (but don't enter route view)
  const handleMapStopClick = (stop) => {
    setHighlightedStop(stop);
    const idx = listStops.findIndex(s => s === stop || s.seq_num === stop.seq_num);
    if (idx >= 0) {
      if (cardRefs.current[idx]) cardRefs.current[idx].scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      if (chartStopIdx !== null) setChartStopIdx(idx);
    }
  };

  // Map marker double click: enter route view (flagged stops) or no-op in route view
  const handleMapStopDblClick = (stop) => {
    if (!inRouteView) {
      const idx = flaggedStops.findIndex(s => s === stop || s.seq_num === stop.seq_num);
      if (idx >= 0) enterRouteView(idx);
    }
  };

  // Toggle row helper
  const ToggleRow = ({ label, value, onChange }) => (
    <div style={{ display:'flex', alignItems:'center', gap:8, fontSize:12, color:'#374151' }}>
      <span style={{ flex:1 }}>{label}</span>
      <div
        style={{ width:36, height:20, borderRadius:10, background: value ? '#0ea5e9' : '#cbd5e1',
                 cursor:'pointer', position:'relative', transition:'background .2s', flexShrink:0 }}
        onClick={() => onChange(v => !v)}
      >
        <div style={{ position:'absolute', top:3, left: value ? 19 : 3, width:14, height:14,
                      borderRadius:'50%', background:'#fff', transition:'left .2s' }} />
      </div>
    </div>
  );

  const listStops = inRouteView ? (routeStops || []) : flaggedStops;

  return (
    <div className="intv-two-col" style={{ flexDirection:'column' }}>
      {/* Toggle bar */}
      <div style={{ display:'flex', gap:24, padding:'8px 16px', borderBottom:'1px solid #e2e8f0',
                    background:'#f8fafc', flexShrink:0 }}>
        <ToggleRow label="Probability gradient" value={showGradient} onChange={setShowGradient} />
        <ToggleRow label="Show actual labels" value={showLabels} onChange={setShowLabels} />
        {inRouteView && <ToggleRow label="Show route lines" value={showLines} onChange={setShowLines} />}
      </div>
      {/* Two-column body */}
      <div style={{ display:'flex', flex:1, minHeight:0 }}>
        <div className={'intv-stop-list-wrapper ' + (stopListCollapsed ? 'collapsed' : 'open')}>
        <div className="intv-stop-list">
          {inRouteView ? (
            <div>
              <button className="intv-back-link" style={{ display:'block', padding:'6px 12px' }} onClick={exitRouteView}>← All flagged stops</button>
              <div style={{ margin:'0 8px 8px', padding:'10px 14px',
                            background:'linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%)',
                            border:'1px solid #bae6fd', borderRadius:8,
                            boxShadow:'0 1px 3px rgba(14,165,233,0.08)' }}>
                <div style={{ fontWeight:700, fontSize:13, color:'#0c4a6e', letterSpacing:'0.02em' }}>
                  Route {anchorStop.route_id}
                </div>
                <div style={{ fontSize:11, color:'#0369a1', marginTop:2 }}>
                  Terminal {anchorStop.terminal_id} · {listStops.length} package{listStops.length !== 1 ? 's' : ''} in sequence
                </div>
              </div>
            </div>
          ) : (
            <div style={{ padding:'6px 12px', fontSize:11, color:'#6b7280' }}>
              {flaggedStops.length} flagged package{flaggedStops.length !== 1 ? 's' : ''} — double-click to see its route
            </div>
          )}
          {listStops.map((stop, idx) => (
            <div key={idx} ref={el => cardRefs.current[idx] = el}>
              <StopCard
                stop={stop}
                rank={inRouteView ? (stop.seq_num ?? idx + 1) : idx + 1}
                inRouteView={inRouteView}
                isCollapsed={!inRouteView && selectedFlaggedIdx !== null && selectedFlaggedIdx !== idx}
                isHighlighted={(highlightedStop && (stop === highlightedStop || stop.seq_num === highlightedStop.seq_num))
                  || (hoveredMapStop && (stop === hoveredMapStop || stop._stopIdx === hoveredMapStop._stopIdx))}
                showLabels={showLabels}
                showGradient={showGradient}
                showInfo={infoStopIdx === idx}
                showChart={chartStopIdx === idx}
                onInfoToggle={() => setInfoStopIdx(prev => prev === idx ? null : idx)}
                onChartToggle={() => setChartStopIdx(prev => prev === idx ? null : idx)}
                onClick={() => {
                  setHighlightedStop(stop);
                  if (chartStopIdx !== null) setChartStopIdx(idx);
                }}
                onDoubleClick={() => {
                  if (!inRouteView) enterRouteView(idx);
                }}
              />
            </div>
          ))}
        </div>
        </div>
        {/* Stop list toggle — outside wrapper so it stays visible when collapsed */}
        <div className="stop-list-toggle"
             onClick={() => setStopListCollapsed(v => !v)}
             title={stopListCollapsed ? 'Show stop cards' : 'Hide stop cards'}>
          {stopListCollapsed ? '▶' : '◀'}
        </div>
        <div className="intv-map-col" ref={mapColRef} style={{ display:'flex', flexDirection:'column' }}>
          <div style={{ height: chartStopIdx !== null ? (100 - chartPct) + '%' : '100%', minHeight:0, transition: chartStopIdx !== null ? 'none' : 'height 0.3s' }}>
            <InterventionMapView
              allStops={flaggedStops}
              routeStops={inRouteView ? routeStops : null}
              selectedStop={highlightedStop}
              showGradient={showGradient}
              showLines={showLines}
              onStopClick={handleMapStopClick}
              onStopInfo={(stop) => {
                const idx = listStops.findIndex(s => s === stop || s._stopIdx === stop._stopIdx);
                if (idx >= 0) {
                  setInfoStopIdx(prev => prev === idx ? null : idx);
                  if (cardRefs.current[idx]) cardRefs.current[idx].scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                }
              }}
              onStopChart={(stop) => {
                const idx = listStops.findIndex(s => s === stop || s._stopIdx === stop._stopIdx);
                if (idx >= 0) setChartStopIdx(prev => prev === idx ? null : idx);
              }}
              onStopHover={(stop) => { setHoveredMapStop(stop); }}
              onStopDblClick={handleMapStopDblClick}
            />
          </div>
          {chartStopIdx !== null && listStops[chartStopIdx] && (<>
            <div className="resize-handle" onMouseDown={e => {
              e.preventDefault();
              const col = mapColRef.current;
              if (!col) return;
              const startY = e.clientY;
              const startPct = chartPct;
              const colH = col.getBoundingClientRect().height;
              const onMove = (ev) => {
                const dy = ev.clientY - startY;
                const newPct = Math.max(20, Math.min(80, startPct - (dy / colH) * 100));
                setChartPct(newPct);
              };
              const onUp = () => { document.removeEventListener('mousemove', onMove); document.removeEventListener('mouseup', onUp); };
              document.addEventListener('mousemove', onMove);
              document.addEventListener('mouseup', onUp);
            }} />
            <div style={{ height: chartPct + '%', minHeight:0 }}>
              <TimeChart
                stopIdx={listStops[chartStopIdx]._stopIdx}
                stop={listStops[chartStopIdx]}
                onClose={() => setChartStopIdx(null)}
                showLabels={showLabels}
              />
            </div>
          </>)}
        </div>
      </div>
    </div>
  );
}

/* ---------- InterventionWizard ---------- */

function InterventionWizard({ date, terminalsForDate, filterOptions,
  terminal, subStep, selectedMethod,
  decisionResult, loading, error,
  onTerminalSelect, onSubStepChange, onRun }) {

  const criteria = filterOptions?.decision_criteria || {};
  const terminals = terminalsForDate || [];

  if (subStep === 'term') {
    return <TerminalSelector terminals={terminals} onSelect={(t) => { onTerminalSelect(t); onSubStepChange('crit'); }} />;
  }

  if (subStep === 'crit') {
    return (
      <div style={{ width: '100%', height: '100%', display: 'flex', flexDirection: 'column' }}>
        {error && (
          <div style={{ padding: '8px 20px', background: '#fee2e2', color: '#dc2626', fontSize: 13 }}>
            Error: {error}
          </div>
        )}
        <div style={{ flex: 1, overflow: 'auto', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <CriteriaSelector criteria={criteria} onRun={onRun} loading={loading} />
        </div>
      </div>
    );
  }

  if (subStep === 'result' && decisionResult) {
    const flaggedStops = decisionResult.stops.filter(s => s.flagged === 1);
    const allStops = decisionResult.stops;

    return (
      <div className="intv-result-area">
        <DecisionSummary result={decisionResult} />
        <StopCardList
          flaggedStops={flaggedStops}
          allStops={allStops}
          onBack={null}
        />
      </div>
    );
  }

  return null;
}

/* ========== App ========== */

function App() {
  const [step, setStep] = useState(0);
  const [paneCollapsed, setPaneCollapsed] = useState(false);
  const [mode, setMode] = useState(null);  // 'exploration' | 'intervention'
  const [selectedDate, setSelectedDate] = useState(null);
  const [selectedTerminal, setSelectedTerminal] = useState(null);
  const [selectedRoutes, setSelectedRoutes] = useState([]);
  const [displayedData, setDisplayedData] = useState([]);
  const [routeData, setRouteData] = useState({ stops: [], stop_counts: {} });
  const [routeDataError, setRouteDataError] = useState(null);
  const [showActual, setShowActual] = useState(false);
  const [showLines, setShowLines] = useState(true);
  const [showGradient, setShowGradient] = useState(false);

  // API-driven filter options
  const [filterOptions, setFilterOptions] = useState(null);

  useEffect(() => {
    fetch('/api/filter-options')
      .then(r => r.json())
      .then(data => setFilterOptions(data))
      .catch(err => console.error('Failed to load filter options:', err));
  }, []);

  const dates = filterOptions?.dates ?? [];

  // For exploration: terminals from API (no "Global")
  const terminalsForDate = useMemo(() => {
    if (!selectedDate || !filterOptions) return [];
    const all = filterOptions.terminals_by_date?.[selectedDate] ?? [];
    // Exploration: exclude "Global" (it's included for Intervention)
    return all.filter(t => t !== 'Global');
  }, [selectedDate, filterOptions]);

  // For intervention: include "Global"
  const terminalsForDateIntv = useMemo(() => {
    if (!selectedDate || !filterOptions) return [];
    return filterOptions.terminals_by_date?.[selectedDate] ?? [];
  }, [selectedDate, filterOptions]);

  // Fetch route list when date+terminal change (exploration)
  useEffect(() => {
    if (!selectedDate || !selectedTerminal || mode !== 'exploration') return;
    setRouteDataError(null);
    const params = new URLSearchParams({ date: selectedDate, terminal: String(selectedTerminal) });
    fetch(`/api/route-data?${params}`)
      .then(r => {
        if (!r.ok) return r.json().then(e => { throw new Error(e.detail || `HTTP ${r.status}`); });
        return r.json();
      })
      .then(data => setRouteData(data))
      .catch(err => { console.error('Failed to load route data:', err); setRouteDataError(err.message); });
  }, [selectedDate, selectedTerminal, mode]);

  const routes = useMemo(() => unique(routeData.stops.map(s => String(s.route_id))), [routeData]);
  const stopCounts = routeData.stop_counts || {};

  // Lifted intervention state
  const [intvTerminal, setIntvTerminal] = useState(null);
  const [intvSubStep, setIntvSubStep] = useState('term');
  const [intvMethod, setIntvMethod] = useState(null);
  const [intvKwargs, setIntvKwargs] = useState({});
  const [intvDecisionResult, setIntvDecisionResult] = useState(null);
  const [intvRunning, setIntvRunning] = useState(false);
  const [intvError, setIntvError] = useState(null);

  const handleIntvRun = async (method, kwargs) => {
    setIntvRunning(true);
    setIntvError(null);
    setIntvMethod(method);
    setIntvKwargs(kwargs);
    try {
      const resp = await fetch('/api/run-decision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          date: selectedDate,
          terminal: String(intvTerminal || 'Global'),
          method,
          method_kwargs: kwargs,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json();
        const detail = Array.isArray(err.detail)
          ? err.detail.map(e => (e.loc ? e.loc.slice(1).join('.') + ': ' : '') + (e.msg || JSON.stringify(e))).join('; ')
          : (err.detail || 'Request failed');
        throw new Error(detail);
      }
      const data = await resp.json();
      // Tag each stop with its positional index so we can call /api/time-chart
      data.stops = data.stops.map((s, i) => ({ ...s, _stopIdx: i }));
      setIntvDecisionResult(data);
      setIntvSubStep('result');
    } catch (e) {
      setIntvError(e.message);
    } finally {
      setIntvRunning(false);
    }
  };

  const handleDateSelect = (d) => {
    setSelectedDate(d);
    setSelectedTerminal(null);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setRouteData({ stops: [], stop_counts: {} });
    setMode(null);
    setIntvTerminal(null); setIntvSubStep('term'); setIntvMethod(null);
    setIntvKwargs({}); setIntvDecisionResult(null); setIntvError(null);
    setStep('mode');
  };

  const handleModeSelect = (m) => {
    setMode(m);
    setIntvTerminal(null); setIntvSubStep('term'); setIntvMethod(null);
    setIntvKwargs({}); setIntvDecisionResult(null); setIntvError(null);
    setStep(m === 'exploration' ? 2 : 'intervention');
  };

  const handleTerminalSelect = (t) => {
    setSelectedTerminal(t);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setStep(3);
  };

  const handleModeClick = () => {
    setMode(null);
    setSelectedTerminal(null); setSelectedRoutes([]); setDisplayedData([]);
    setIntvTerminal(null); setIntvSubStep('term'); setIntvMethod(null);
    setIntvKwargs({}); setIntvDecisionResult(null); setIntvError(null);
    setStep('mode');
  };

  const handleExplTerminalClick = () => {
    setSelectedTerminal(null);
    setSelectedRoutes([]); setDisplayedData([]);
    setStep(2);
  };

  const handleRoutesClick = () => {
    setSelectedRoutes([]); setDisplayedData([]);
    setStep(3);
  };

  const handleIntvTerminalClick = () => {
    setIntvTerminal(null); setIntvSubStep('term'); setIntvMethod(null);
    setIntvKwargs({}); setIntvDecisionResult(null); setIntvError(null);
  };

  const handleIntvMethodClick = () => {
    setIntvSubStep('crit'); setIntvMethod(null);
    setIntvKwargs({}); setIntvDecisionResult(null); setIntvError(null);
  };

  const handleRoutesConfirm = async (routeSet) => {
    const routeParam = [...routeSet].join(',');
    const params = new URLSearchParams({
      date: selectedDate,
      terminal: selectedTerminal,
      routes: routeParam,
    });
    try {
      const resp = await fetch(`/api/route-data?${params}`);
      const data = await resp.json();
      setDisplayedData(data.stops);
    } catch (e) {
      console.error('Failed to load route stops:', e);
    }
    setSelectedRoutes([...routeSet].sort());
    setStep('map');
  };

  const handleDateClick = () => {
    setSelectedDate(null);
    setSelectedTerminal(null);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setMode(null);
    setIntvTerminal(null); setIntvSubStep('term'); setIntvMethod(null);
    setIntvKwargs({}); setIntvDecisionResult(null); setIntvError(null);
    setStep(1);
  };

  const handleNewSelection = () => {
    setSelectedDate(null);
    setSelectedTerminal(null);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setShowActual(false);
    setShowLines(true);
    setMode(null);
    setIntvTerminal(null); setIntvSubStep('term'); setIntvMethod(null);
    setIntvKwargs({}); setIntvDecisionResult(null); setIntvError(null);
    setStep(1);
  };

  return (
    <div className="app">
      {step === 0 && <Onboarding onProceed={() => setStep(1)} />}

      <div className={'left-pane-wrapper ' + (paneCollapsed ? 'collapsed' : 'open')}>
        <LeftPane
          step={step}
          mode={mode}
          selectedDate={selectedDate}
          selectedTerminal={selectedTerminal}
          selectedRoutes={selectedRoutes}
          stopCounts={stopCounts}
          showActual={showActual}
          showLines={showLines}
          showGradient={showGradient}
          intvTerminal={intvTerminal}
          intvMethod={intvMethod}
          intvKwargs={intvKwargs}
          intvRunning={intvRunning}
          filterOptions={filterOptions}
          onToggleActual={() => setShowActual(v => !v)}
          onToggleLines={() => setShowLines(v => !v)}
          onToggleGradient={() => setShowGradient(v => !v)}
          onDateClick={handleDateClick}
          onModeClick={handleModeClick}
          onExplTerminalClick={handleExplTerminalClick}
          onIntvTerminalClick={handleIntvTerminalClick}
          onIntvMethodClick={handleIntvMethodClick}
          onRoutesClick={handleRoutesClick}
          onKwargsUpdate={(newKwargs) => handleIntvRun(intvMethod, newKwargs)}
          onNewSelection={handleNewSelection}
        />
      </div>
      {/* Pane toggle — outside wrapper so it stays visible when collapsed */}
      <div className={'pane-toggle' + (paneCollapsed ? ' pane-toggle-collapsed' : '')}
           onClick={() => setPaneCollapsed(v => !v)}
           title={paneCollapsed ? 'Show sidebar' : 'Hide sidebar'}>
        {paneCollapsed ? '▶' : '◀'}
      </div>

      <div className="main-area">
        {step === 1 && <DateSelector dates={dates} onSelect={handleDateSelect} />}
        {step === 'mode' && <ModeSelector onSelect={handleModeSelect} />}
        {step === 2 && <TerminalSelector terminals={terminalsForDate} onSelect={handleTerminalSelect} />}
        {step === 3 && (routeDataError
          ? <div style={{padding:'40px 20px',color:'#dc2626',fontSize:13}}>Failed to load routes: {routeDataError}</div>
          : <RouteSelector routes={routes} stopCounts={stopCounts} onConfirm={handleRoutesConfirm} />
        )}
        {step === 'map' && <ExplorationView data={displayedData} showActual={showActual} showLines={showLines} showGradient={showGradient} />}
        {step === 'intervention' && (
          <InterventionWizard
            date={selectedDate}
            terminalsForDate={terminalsForDateIntv}
            filterOptions={filterOptions}
            terminal={intvTerminal}
            subStep={intvSubStep}
            selectedMethod={intvMethod}
            decisionResult={intvDecisionResult}
            loading={intvRunning}
            error={intvError}
            onTerminalSelect={setIntvTerminal}
            onSubStepChange={setIntvSubStep}
            onMethodChange={setIntvMethod}
            onRun={handleIntvRun}
          />
        )}
      </div>
    </div>
  );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
</script>
</body>
</html>"""

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Purolator Route Viewer</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Antic&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<style>
/* ---- reset ---- */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, #root { height: 100%; width: 100%; overflow: hidden; }
body {
  font-family: 'Antic', 'Inter', system-ui, -apple-system, sans-serif;
  background: #f5f6f8;
  color: #1a1a2e;
}

/* ---- typewriter effect ---- */
@keyframes tw { from { max-width: 0; } to { max-width: 100%; } }
@keyframes blink { 0%, 100% { border-right-color: currentColor; } 50% { border-right-color: transparent; } }
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
@keyframes doorLeft  { from { transform: translateX(0); } to { transform: translateX(-105%); } }
@keyframes doorRight { from { transform: translateX(0); } to { transform: translateX( 105%); } }
@keyframes revealIn  { from { opacity: 0; transform: scaleY(0.88); } to { opacity: 1; transform: scaleY(1); } }

.tw-line {
  overflow: hidden;
  white-space: nowrap;
  max-width: 0;
  display: inline-block;
  border-right: 2px solid transparent;
  vertical-align: bottom;
}
.tw-line.active {
  border-right-color: currentColor;
  animation: tw var(--tw-dur, 3s) steps(var(--tw-steps, 20), end) var(--tw-delay, 0s) forwards,
             blink 0.65s step-end infinite;
}
.tw-line.done {
  max-width: 100%;
  border-right: none;
}
.tw-row { text-align: center; line-height: 1.3; }
.tw-row-1 { font-size: 4rem; font-weight: 400; color: #1a1a2e; letter-spacing: -0.01em; }
.tw-row-2 { font-size: 1.35rem; font-weight: 400; color: #475569; margin-top: 14px; letter-spacing: 0.01em; }
.tw-row-3 { font-size: 1rem; font-weight: 400; color: #94a3b8; margin-top: 10px; }

.onboarding-subtitle {
  margin-top: 32px;
  font-size: 1rem;
  color: #9ca3af;
  font-weight: 300;
  opacity: 0;
}
.onboarding-subtitle.visible {
  animation: fadeIn 0.8s ease forwards;
}

/* ---- product-demo banner + split doors ---- */
.ob-banner-wrap {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
}
.ob-banner {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  background: #ffffff;
  border: 2px solid #e2e8f0;
  padding: 40px 80px;
  min-width: 480px;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: padding 0.6s cubic-bezier(.4,0,.2,1),
              min-height 0.6s cubic-bezier(.4,0,.2,1),
              box-shadow 0.6s ease;
  box-shadow: 0 4px 32px rgba(26,26,46,0.08);
  min-height: 116px;
}
.ob-banner.split-open {
  padding: 52px 80px 56px;
  min-height: 280px;
  box-shadow: 0 12px 48px rgba(26,26,46,0.14);
}
.ob-title-text {
  font-size: 5rem;
  font-weight: 400;
  color: #1a1a2e;
  letter-spacing: -0.02em;
  white-space: nowrap;
  position: relative;
  z-index: 4;
  transition: opacity 0.25s ease;
}
.ob-banner.split-open .ob-title-text { opacity: 0; pointer-events: none; }
.ob-door {
  position: absolute;
  top: 0; bottom: 0;
  width: 50%;
  background: #ffffff;
  z-index: 3;
  will-change: transform;
}
.ob-door-left  { left: 0;  border-radius: 20px 0 0 20px; }
.ob-door-right { right: 0; border-radius: 0 20px 20px 0; }
.ob-door-left.slide  { animation: doorLeft  0.7s cubic-bezier(.4,0,.2,1) forwards; }
.ob-door-right.slide { animation: doorRight 0.7s cubic-bezier(.4,0,.2,1) forwards; }
.ob-inner {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  z-index: 1;
  opacity: 0;
  pointer-events: none;
  padding: 32px 48px;
}
.ob-inner.visible {
  animation: revealIn 0.5s ease 0.35s forwards;
  pointer-events: auto;
}
.ob-inner-row { text-align: center; line-height: 1.35; }
.ob-inner-row-1 { font-size: 2.2rem; font-weight: 400; color: #1a1a2e; margin-bottom: 14px; letter-spacing: 0.01em; }
.ob-inner-row-2 { font-size: 1.4rem; font-weight: 300; color: #475569; letter-spacing: 0.04em; }

/* ---- onboarding overlay ---- */
.onboarding {
  position: fixed;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  background: #f5f6f8;
  z-index: 9999;
  cursor: pointer;
  transition: opacity 0.5s ease;
}
.onboarding.fade-out { opacity: 0; pointer-events: none; }

/* ---- app layout ---- */
.app { display: flex; height: 100vh; width: 100vw; }

/* ---- left pane ---- */
.left-pane-wrapper {
  display: flex; flex-shrink: 0;
  transition: width 0.25s ease, min-width 0.25s ease;
  overflow: hidden;
}
.left-pane-wrapper.open { width: 272px; min-width: 272px; }
.left-pane-wrapper.collapsed { width: 0; min-width: 0; }
.left-pane {
  width: 272px;
  min-width: 272px;
  background: #ffffff;
  border-right: 1px solid #e2e8f0;
  padding: 28px 22px;
  display: flex;
  flex-direction: column;
  gap: 18px;
  overflow-y: auto;
  z-index: 10;
}
.left-pane::-webkit-scrollbar { width: 4px; }
.left-pane::-webkit-scrollbar-thumb { background: #d1d5db; border-radius: 2px; }
.pane-toggle {
  align-self: flex-start; margin-top: 12px; flex-shrink: 0; z-index: 20;
  width: 22px; height: 48px; border-radius: 0 6px 6px 0;
  background: #f8fafc; border: 1px solid #e2e8f0; border-left: none;
  box-shadow: 2px 0 6px rgba(0,0,0,0.06);
  display: flex; align-items: center; justify-content: center;
  cursor: pointer; transition: background 0.15s, color 0.15s;
  font-size: 10px; color: #94a3b8;
}
.pane-toggle:hover { background: #e0f2fe; color: #0ea5e9; }
.pane-header {
  font-size: 15px;
  font-weight: 600;
  color: #1a1a2e;
  letter-spacing: -0.01em;
  padding-bottom: 6px;
  border-bottom: 1px solid #f0f1f3;
}
.pane-section-title {
  font-size: 10px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #9ca3af;
  margin-bottom: 6px;
}

/* ---- chips ---- */
.chip {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 14px;
  background: #f8f9fb;
  border: 1px solid #e8eaed;
  border-radius: 10px;
  font-size: 13px;
  font-weight: 500;
  color: #1a1a2e;
  transition: all 0.2s;
}
.chip.clickable { cursor: pointer; }
.chip.clickable:hover { background: #eef0f4; border-color: #d1d5db; }
.chip-icon {
  width: 28px; height: 28px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 11px; font-weight: 700; color: #fff;
  flex-shrink: 0;
}
.chip-sub { font-size: 10px; color: #9ca3af; font-weight: 400; }

/* ---- route chips ---- */
.route-chips { display: flex; flex-direction: column; gap: 5px; }
.route-chip {
  padding: 7px 12px;
  background: #f8f9fb;
  border: 1px solid #e8eaed;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 500;
  color: #374151;
}
.route-chip-count { color: #9ca3af; font-size: 11px; font-weight: 400; margin-left: 4px; }

/* ---- toggles ---- */
.toggle-section { margin-top: auto; padding-top: 12px; border-top: 1px solid #f0f1f3; }
.toggle-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 0;
}
.toggle-label { font-size: 12px; color: #374151; font-weight: 400; }
.toggle-switch {
  position: relative;
  width: 38px; height: 20px;
  background: #d1d5db;
  border-radius: 10px;
  cursor: pointer;
  transition: background 0.2s;
  flex-shrink: 0;
}
.toggle-switch.on { background: #3b82f6; }
.toggle-knob {
  position: absolute;
  top: 2px; left: 2px;
  width: 16px; height: 16px;
  background: #fff;
  border-radius: 50%;
  transition: transform 0.2s;
  box-shadow: 0 1px 3px rgba(0,0,0,0.12);
}
.toggle-switch.on .toggle-knob { transform: translateX(18px); }

/* ---- main area ---- */
.main-area {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  position: relative;
  overflow: hidden;
}

/* ---- step content ---- */
.step-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 28px;
  padding: 40px;
  max-width: 920px;
  width: 100%;
  animation: fadeSlideIn 0.4s ease both;
}
@keyframes fadeSlideIn {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}
.step-title {
  font-size: 2.2rem;
  font-weight: 300;
  color: #1a1a2e;
  text-align: center;
  letter-spacing: -0.01em;
}
.step-subtitle {
  font-size: 1rem;
  color: #9ca3af;
  text-align: center;
  margin-top: -16px;
  font-weight: 300;
}

/* ---- circle grid ---- */
.circle-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  justify-content: center;
  max-height: 58vh;
  overflow-y: auto;
  padding: 8px 4px;
}
.circle-grid::-webkit-scrollbar { width: 4px; }
.circle-grid::-webkit-scrollbar-thumb { background: #d1d5db; border-radius: 2px; }

/* ---- circular button ---- */
.circle-btn {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  cursor: pointer;
  transition: all 0.22s ease;
  border: 1.5px solid #e2e5e9;
  background: radial-gradient(circle at 38% 32%, #ffffff 0%, #f0f1f3 100%);
  box-shadow: 0 2px 8px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.06),
              inset 0 1px 0 rgba(255,255,255,0.7);
  user-select: none;
}
.circle-btn:hover {
  transform: scale(1.07);
  box-shadow: 0 4px 16px rgba(0,0,0,0.08), 0 2px 4px rgba(0,0,0,0.06);
  border-color: #c7cad0;
}
.circle-btn:active { transform: scale(0.96); }
.circle-btn.selected {
  border: 2.5px solid #3b82f6;
  box-shadow: 0 0 0 4px rgba(59,130,246,0.10), 0 2px 8px rgba(0,0,0,0.06);
  background: radial-gradient(circle at 38% 32%, #eff6ff 0%, #e0eafc 100%);
}

/* date button parts */
.date-btn-day { font-size: 22px; font-weight: 600; color: #1a1a2e; line-height: 1; }
.date-btn-month { font-size: 12px; font-weight: 500; color: #6b7280; margin-top: 1px; }
.date-btn-year {
  font-size: 10px; font-weight: 400; color: #9ca3af;
  background: rgba(0,0,0,0.05); border-radius: 4px;
  padding: 1px 6px; margin-top: 3px;
}
/* terminal button */
.terminal-btn-text { font-size: 16px; font-weight: 600; color: #1a1a2e; }
/* route button */
.route-btn-id { font-size: 12px; font-weight: 600; color: #1a1a2e; line-height: 1.1; }
.route-btn-stops { font-size: 9px; color: #9ca3af; margin-top: 2px; }

/* ---- view-routes button ---- */
.btn-view {
  padding: 12px 44px;
  border: none;
  border-radius: 8px;
  font-size: 14px;
  font-weight: 600;
  color: #fff;
  background: #3b82f6;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
}
.btn-view:hover { background: #2563eb; }
.btn-view:disabled { background: #d1d5db; cursor: not-allowed; }

/* ---- map ---- */
.map-container { width: 100%; height: 100%; position: relative; }
#map { width: 100%; height: 100%; }

/* ---- prob legend ---- */
.legend {
  position: absolute;
  bottom: 24px; right: 24px;
  background: #fff;
  border-radius: 10px;
  padding: 12px 16px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.10);
  z-index: 1000;
  font-size: 11px;
}
.legend-title { font-weight: 600; margin-bottom: 6px; color: #374151; }
.legend-bar {
  width: 160px; height: 10px; border-radius: 5px;
  background: linear-gradient(to right,
    hsl(220,75%,55%), hsl(170,75%,55%), hsl(50,80%,55%),
    hsl(20,80%,55%), hsl(0,75%,55%));
}
.legend-labels { display: flex; justify-content: space-between; margin-top: 3px; color: #6b7280; }

/* ---- route legend ---- */
.route-legend {
  position: absolute;
  top: 12px; right: 12px;
  background: #fff;
  border-radius: 10px;
  padding: 12px 16px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.10);
  z-index: 1000;
  font-size: 11px;
  max-height: 220px;
  overflow-y: auto;
}
.route-legend-title { font-weight: 600; margin-bottom: 6px; color: #374151; }
.route-legend-item { display: flex; align-items: center; gap: 6px; padding: 2px 0; }
.route-legend-swatch { width: 18px; height: 3px; border-radius: 2px; }

/* ---- new-selection button ---- */
.btn-new-selection {
  width: 100%;
  padding: 9px 0;
  border: 1px solid #e2e5e9;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 500;
  color: #6b7280;
  background: transparent;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  margin-top: 8px;
}
.btn-new-selection:hover { background: #f3f4f6; color: #374151; border-color: #d1d5db; }

/* ---- hover tooltip ---- */
.stop-hover-tooltip .leaflet-popup-content-wrapper {
  border-radius: 10px; box-shadow: 0 4px 20px rgba(0,0,0,0.12); padding: 0;
}
.stop-hover-tooltip .leaflet-popup-content { margin: 12px 16px 10px; }
.stop-hover-tooltip .leaflet-popup-tip { border-top-color: #fff; }

/* ---- resize handle ---- */
.resize-handle {
  height: 6px; cursor: ns-resize; background: #f1f5f9;
  border-top: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0; user-select: none;
}
.resize-handle:hover { background: #e0f2fe; }
.resize-handle::after {
  content: ''; width: 32px; height: 2px; border-radius: 1px; background: #94a3b8;
}

/* ---- pulse ring ---- */
@keyframes pulse-ring { 0% { transform: translate(-50%,-50%) scale(1); opacity: 0.6; } 100% { transform: translate(-50%,-50%) scale(2.2); opacity: 0; } }
.intv-pulse-ring {
  width: 18px; height: 18px; border-radius: 50%;
  background: rgba(14,165,233,0.35);
  animation: pulse-ring 1.8s ease-out infinite;
  position: absolute; top: 50%; left: 50%;
  transform: translate(-50%,-50%); pointer-events: none;
}
</style>
</head>
<body>
<div id="root"></div>

<script src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
<script src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
<script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<script>
  var DATA = __DATA_PLACEHOLDER__;
</script>

<script type="text/babel">
const { useState, useEffect, useRef, useMemo } = React;

/* ========== helpers ========== */

const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];

const ROUTE_PALETTE = [
  '#457b9d','#2a9d8f','#e9c46a','#f4a261',
  '#264653','#606c38','#bc6c25','#9b5de5',
  '#00bbf9','#f15bb5',
];

function probToColor(p) {
  const v = Math.min(1, Math.max(0, p));
  return `hsl(${220 - 220 * v}, 75%, 55%)`;
}

function assignRouteColors(ids) {
  const m = {};
  ids.forEach((id, i) => { m[id] = ROUTE_PALETTE[i % ROUTE_PALETTE.length]; });
  return m;
}

function groupByRoute(data) {
  const g = {};
  data.forEach(r => { (g[r.route_id] = g[r.route_id] || []).push(r); });
  return g;
}

function parseDate(dateStr) {
  const [y, m, d] = dateStr.split('-');
  return { day: parseInt(d, 10), month: MONTHS[parseInt(m, 10) - 1], year: y };
}

function formatTime(dt) {
  if (!dt) return '';
  return dt.slice(11, 16);
}

function unique(arr) { return [...new Set(arr)].sort(); }

function buildTooltip(stop) {
  const time = formatTime(stop.event_datetime);
  const pc = probToColor(stop.prob);
  return '<div style="font-size:12px;line-height:1.55;min-width:155px;font-family:Inter,system-ui,sans-serif;">'
    + '<div style="color:#374151;font-weight:500;">' + (stop.address_line || 'N/A') + '</div>'
    + '<div style="color:#6b7280;">Time: <strong>' + time + '</strong></div>'
    + '<div>Prob: <strong style="color:' + pc + '">' + (stop.prob * 100).toFixed(1) + '%</strong></div>'
    + '</div>';
}

/* ========== Onboarding ========== */

function Onboarding({ onProceed }) {
  const [fading, setFading] = useState(false);
  // phases: 0=idle 1=typing"Product Demo" 2=done typing 3=banner grows 4=doors slide 5=inner typing 6=inner done
  const [phase, setPhase] = useState(0);
  const [innerPhase, setInnerPhase] = useState(0); // 0=idle 1=line1 2=line2 3=done
  const timersRef = useRef([]);

  const push = (fn, ms) => { const id = setTimeout(fn, ms); timersRef.current.push(id); };

  useEffect(() => {
    // "Product Demo" starts typing at 100ms, done at ~3100ms
    push(() => setPhase(1), 100);
    push(() => setPhase(2), 3200);
    // brief pause, then card grows
    push(() => setPhase(3), 3600);
    // doors start sliding
    push(() => setPhase(4), 3900);
    // inner text begins typing after doors open (~700ms animation)
    push(() => { setPhase(5); setInnerPhase(1); }, 4700);
    // line 2 inner text
    push(() => setInnerPhase(2), 6400);
    // all done
    push(() => { setPhase(6); setInnerPhase(3); }, 8000);
    return () => timersRef.current.forEach(clearTimeout);
  }, []);

  const skipToEnd = () => {
    timersRef.current.forEach(clearTimeout);
    setPhase(6);
    setInnerPhase(3);
  };

  const handleClick = () => {
    if (phase >= 6) {
      setFading(true);
      setTimeout(onProceed, 450);
    } else {
      skipToEnd();
    }
  };

  const titleCls = phase === 1 ? 'tw-line active' : phase >= 2 ? 'tw-line done' : 'tw-line';

  const innerCls = (line) => {
    if (innerPhase > line) return 'tw-line done';
    if (innerPhase === line) return 'tw-line active';
    return 'tw-line';
  };

  return (
    <div className={'onboarding' + (fading ? ' fade-out' : '')} onClick={handleClick}>
      <div className="ob-banner-wrap">
        <div className={'ob-banner' + (phase >= 3 ? ' split-open' : '')}>
          {/* title text — fades out when doors open */}
          <span className={'ob-title-text'}>
            <span className={titleCls} style={{ '--tw-dur':'3s', '--tw-steps':12 }}>Product Demo</span>
          </span>
          {/* door halves — slide apart at phase 4 */}
          <div className={'ob-door ob-door-left'  + (phase >= 4 ? ' slide' : '')} />
          <div className={'ob-door ob-door-right' + (phase >= 4 ? ' slide' : '')} />
          {/* inner reveal panel */}
          <div className={'ob-inner' + (phase >= 5 ? ' visible' : '')}>
            <div className="ob-inner-row ob-inner-row-1">
              <span className={innerCls(1)} style={{ '--tw-dur':'1.6s', '--tw-steps':38 }}>Purolator Delivery Failure Prediction</span>
            </div>
            <div className="ob-inner-row ob-inner-row-2">
              <span className={innerCls(2)} style={{ '--tw-dur':'1.2s', '--tw-steps':16 }}>By: Mostafa Saneii</span>
            </div>
          </div>
        </div>
      </div>
      <p className={'onboarding-subtitle' + (phase >= 6 ? ' visible' : '')}>Click anywhere to proceed</p>
    </div>
  );
}

/* ========== DateSelector ========== */

function DateSelector({ dates, onSelect }) {
  return (
    <div className="step-content" key="s1">
      <h2 className="step-title">Choose a date</h2>
      <div className="circle-grid">
        {dates.map(d => {
          const p = parseDate(d);
          return (
            <div key={d} className="circle-btn" style={{ width: 88, height: 88 }}
                 onClick={() => onSelect(d)}>
              <span className="date-btn-day">{p.day}</span>
              <span className="date-btn-month">{p.month}</span>
              <span className="date-btn-year">{p.year}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ========== TerminalSelector ========== */

function TerminalSelector({ terminals, onSelect }) {
  return (
    <div className="step-content" key="s2">
      <h2 className="step-title">Choose a terminal</h2>
      <div className="circle-grid">
        {terminals.map(t => (
          <div key={t} className="circle-btn" style={{ width: 88, height: 88 }}
               onClick={() => onSelect(t)}>
            <span className="terminal-btn-text">{t}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ========== RouteSelector ========== */

function RouteSelector({ routes, stopCounts, onConfirm }) {
  const [selected, setSelected] = useState(new Set());

  const sqrts = useMemo(() => routes.map(r => Math.sqrt(stopCounts[r] || 1)), [routes, stopCounts]);
  const minS = Math.min(...sqrts);
  const maxS = Math.max(...sqrts);
  const sRange = maxS - minS || 1;

  const getSize = (id) => {
    if (routes.length <= 1) return 80;
    const s = Math.sqrt(stopCounts[id] || 1);
    return 56 + 64 * (s - minS) / sRange;
  };

  const toggle = (id) => {
    setSelected(prev => {
      const n = new Set(prev);
      n.has(id) ? n.delete(id) : n.add(id);
      return n;
    });
  };

  return (
    <div className="step-content" key="s3">
      <h2 className="step-title">Choose routes</h2>
      <p className="step-subtitle">Circle size is proportional to the number of stops</p>
      <div className="circle-grid">
        {routes.map(r => {
          const sz = getSize(r);
          return (
            <div key={r}
                 className={'circle-btn' + (selected.has(r) ? ' selected' : '')}
                 style={{ width: sz, height: sz }}
                 onClick={() => toggle(r)}>
              <span className="route-btn-id">{r}</span>
              <span className="route-btn-stops">{stopCounts[r]}</span>
            </div>
          );
        })}
      </div>
      <button className="btn-view" disabled={selected.size === 0}
              onClick={() => onConfirm(selected)}>
        View Routes
      </button>
    </div>
  );
}

/* ========== LeftPane ========== */

function LeftPane({
  step, selectedDate, selectedTerminal, selectedRoutes,
  stopCounts, showActual, showLines, showGradient,
  onToggleActual, onToggleLines, onToggleGradient, onDateClick, onNewSelection
}) {
  if (step < 1) return null;

  return (
    <div className="left-pane">
      <div className="pane-header">Route Viewer</div>

      {selectedDate && (
        <div>
          <div className="pane-section-title">Date</div>
          <div className="chip clickable" onClick={onDateClick}>
            <div className="chip-icon" style={{ background: '#3b82f6' }}>D</div>
            <div>
              <div>{selectedDate}</div>
              <div className="chip-sub">Click to change</div>
            </div>
          </div>
        </div>
      )}

      {selectedTerminal && (
        <div>
          <div className="pane-section-title">Terminal</div>
          <div className="chip">
            <div className="chip-icon" style={{ background: '#2a9d8f' }}>T</div>
            <div>{selectedTerminal}</div>
          </div>
        </div>
      )}

      {selectedRoutes.length > 0 && (
        <div>
          <div className="pane-section-title">Routes</div>
          <div className="route-chips">
            {selectedRoutes.map(r => (
              <div key={r} className="route-chip">
                {r}<span className="route-chip-count">({stopCounts[r] || '?'} packages)</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {step === 'map' && (
        <div className="toggle-section">
          <div className="toggle-row">
            <span className="toggle-label">Show actual outcomes</span>
            <div className={'toggle-switch' + (showActual ? ' on' : '')} onClick={onToggleActual}>
              <div className="toggle-knob"></div>
            </div>
          </div>
          <div className="toggle-row">
            <span className="toggle-label">Show route lines</span>
            <div className={'toggle-switch' + (showLines ? ' on' : '')} onClick={onToggleLines}>
              <div className="toggle-knob"></div>
            </div>
          </div>
          <div className="toggle-row">
            <span className="toggle-label">Show probabilities</span>
            <div className={'toggle-switch' + (showGradient ? ' on' : '')} onClick={onToggleGradient}>
              <div className="toggle-knob"></div>
            </div>
          </div>
          <button className="btn-new-selection" onClick={onNewSelection}>
            &#8635; New Selection
          </button>
        </div>
      )}
    </div>
  );
}

/* ========== MapView ========== */

function MapView({ data, showActual, showLines, showGradient, selectedStop, onStopHover, onStopInfo, onStopChart }) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);
  const [routeColors, setRouteColors] = useState({});
  const onStopHoverRef = useRef(onStopHover);
  const onStopInfoRef  = useRef(onStopInfo);
  const onStopChartRef = useRef(onStopChart);
  useEffect(() => { onStopHoverRef.current = onStopHover; }, [onStopHover]);
  useEffect(() => { onStopInfoRef.current  = onStopInfo;  }, [onStopInfo]);
  useEffect(() => { onStopChartRef.current = onStopChart; }, [onStopChart]);

  useEffect(() => {
    if (!containerRef.current) return;
    const ro = new ResizeObserver(() => { if (mapRef.current) mapRef.current.invalidateSize(); });
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  /* init map once */
  useEffect(() => {
    if (mapRef.current) return;
    const map = L.map(containerRef.current, { zoomControl: true }).setView([43.7, -79.4], 11);
    L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', {
      attribution: '\u00a9 <a href="https://carto.com/">CARTO</a>',
      maxZoom: 19,
    }).addTo(map);
    mapRef.current = map;
    layerRef.current = L.layerGroup().addTo(map);
    return () => { map.remove(); mapRef.current = null; };
  }, []);

  /* redraw layers on data / toggle change */
  useEffect(() => {
    if (!mapRef.current || !layerRef.current) return;
    const lg = layerRef.current;
    lg.clearLayers();

    if (!data || data.length === 0) { setRouteColors({}); return; }

    const groups = groupByRoute(data);
    const ids = Object.keys(groups).sort();
    const colors = assignRouteColors(ids);
    setRouteColors(colors);

    const allCoords = [];

    ids.forEach(routeId => {
      const stops = groups[routeId].slice().sort((a, b) => a.seq_num - b.seq_num);
      const coords = stops.map(s => [s.gps_latitude, s.gps_longitude]);
      allCoords.push(...coords);

      /* polyline */
      if (showLines && coords.length > 1) {
        L.polyline(coords, {
          color: colors[routeId], weight: 3, opacity: 0.55, dashArray: '8 6',
        }).addTo(lg);
      }

      /* markers */
      stops.forEach(stop => {
        if (stop.gps_latitude == null || stop.gps_longitude == null) return;
        const isFail = stop.actual === 1;
        const isHighlighted = selectedStop && (stop === selectedStop || stop._stopIdx === selectedStop._stopIdx);
        const coord = [stop.gps_latitude, stop.gps_longitude];

        const hoverHtml = buildTooltip(stop)
          + '<div style="display:flex;gap:6px;margin-top:6px;border-top:1px solid #e5e7eb;padding-top:5px;justify-content:center;">'
          + '<div class="stop-popup-btn" data-action="info" style="cursor:pointer;color:#94a3b8;display:flex;align-items:center;gap:3px;font-size:10px;font-weight:500;" title="Details">'
          + '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
          + '<span>Info</span></div>'
          + '<div class="stop-popup-btn" data-action="chart" style="cursor:pointer;color:#94a3b8;display:flex;align-items:center;gap:3px;font-size:10px;font-weight:500;" title="Time chart">'
          + '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><polyline points="7 14 11 10 14 13 17 8"/></svg>'
          + '<span>Chart</span></div>'
          + '</div>';

        const marker = L.circleMarker(coord, {
          radius: isHighlighted ? 9 : 7,
          fillColor: showGradient ? probToColor(stop.prob) : (isFail && showActual ? '#dc2626' : '#006B3C'),
          color: isHighlighted ? '#0ea5e9' : ((showActual && isFail) ? '#dc2626' : '#ffffff'),
          weight: isHighlighted ? 3 : ((showActual && isFail) ? 3.5 : 2),
          opacity: 1,
          fillOpacity: 0.85,
        })
        .bindPopup(hoverHtml, { className: 'stop-hover-tooltip', closeButton: false, offset: [0, -6], autoPan: false })
        .addTo(lg);

        let closeTimer = null;
        const cancelClose = () => { if (closeTimer) { clearTimeout(closeTimer); closeTimer = null; } };
        const scheduleClose = () => { cancelClose(); closeTimer = setTimeout(() => marker.closePopup(), 300); };

        marker.on('mouseover', () => {
          cancelClose(); marker.openPopup();
          if (onStopHoverRef.current) onStopHoverRef.current(stop);
        });
        marker.on('mouseout', () => {
          scheduleClose();
          if (onStopHoverRef.current) onStopHoverRef.current(null);
        });
        marker.on('popupopen', () => {
          setTimeout(() => {
            const el = marker.getPopup() && marker.getPopup().getElement();
            if (!el) return;
            el.addEventListener('mouseenter', cancelClose);
            el.addEventListener('mouseleave', scheduleClose);
            el.querySelectorAll('.stop-popup-btn').forEach(btn => {
              btn.onmouseenter = () => { btn.style.color = '#3b82f6'; };
              btn.onmouseleave = () => { btn.style.color = '#94a3b8'; };
              btn.onclick = (e) => {
                e.stopPropagation();
                const action = btn.getAttribute('data-action');
                if (action === 'info'  && onStopInfoRef.current)  onStopInfoRef.current(stop);
                if (action === 'chart' && onStopChartRef.current) onStopChartRef.current(stop);
                marker.closePopup();
              };
            });
          }, 30);
        });

        if (isHighlighted) {
          const pulseIcon = L.divIcon({
            className: '',
            html: '<div class="intv-pulse-ring"></div>',
            iconSize: [18, 18], iconAnchor: [9, 9],
          });
          L.marker(coord, { icon: pulseIcon, interactive: false, zIndexOffset: -10 }).addTo(lg);
        }
      });
    });

    if (allCoords.length > 0) {
      mapRef.current.fitBounds(L.latLngBounds(allCoords), { padding: [40, 40] });
    }
    setTimeout(() => { if (mapRef.current) mapRef.current.invalidateSize(); }, 200);
  }, [data, showActual, showLines, showGradient, selectedStop]);

  const routeIds = Object.keys(routeColors).sort();

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <div ref={containerRef} style={{ width: '100%', height: '100%' }}></div>
      {data && data.length > 0 && (
        <React.Fragment>
          {showGradient && (
            <div className="legend" style={{ bottom: 16, right: 16 }}>
              <div className="legend-title">Failure Probability</div>
              <div className="legend-bar"></div>
              <div className="legend-labels"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
          )}
          <div className="route-legend">
            <div className="route-legend-title">Routes</div>
            {routeIds.map(id => (
              <div key={id} className="route-legend-item">
                <div className="route-legend-swatch" style={{ background: routeColors[id] }}></div>
                <span>{id}</span>
              </div>
            ))}
          </div>
        </React.Fragment>
      )}
    </div>
  );
}

/* ---------- TimeChart (stub — no API in standalone viewer) ---------- */
function TimeChart({ onClose }) {
  return (
    <div style={{ display:'flex', alignItems:'center', justifyContent:'center', height:'100%', color:'#94a3b8', fontSize:13 }}>
      <span>Time chart unavailable in standalone viewer</span>
      <button onClick={onClose} style={{ marginLeft:12, fontSize:11, color:'#94a3b8', background:'none', border:'1px solid #e2e8f0', borderRadius:4, padding:'2px 8px', cursor:'pointer' }}>Close</button>
    </div>
  );
}

/* ---------- ExplorationView ---------- */

function ExplorationView({ data, showActual, showLines, showGradient }) {
  const [infoStop, setInfoStop] = useState(null);
  const [chartStop, setChartStop] = useState(null);
  const [chartPct, setChartPct] = useState(50);
  const mapColRef = useRef(null);

  const taggedData = useMemo(() => (data || []).map((s, i) => ({ ...s, _stopIdx: i })), [data]);

  return (
    <div className="map-container" style={{ position: 'relative', display: 'flex', flexDirection: 'column' }}>
      <div ref={mapColRef} style={{ flex: 1, minHeight: 0, position: 'relative', display: 'flex', flexDirection: 'column' }}>
        <div style={{ height: chartStop !== null ? (100 - chartPct) + '%' : '100%', minHeight: 0, transition: chartStop !== null ? 'none' : 'height 0.3s' }}>
          <MapView
            data={taggedData}
            showActual={showActual}
            showLines={showLines}
            showGradient={showGradient}
            onStopInfo={(stop) => setInfoStop(prev => prev && prev._stopIdx === stop._stopIdx ? null : stop)}
            onStopChart={(stop) => setChartStop(prev => prev && prev._stopIdx === stop._stopIdx ? null : stop)}
          />
        </div>
        {chartStop !== null && (
          <>
            <div className="resize-handle" onMouseDown={e => {
              e.preventDefault();
              const col = mapColRef.current;
              if (!col) return;
              const startY = e.clientY;
              const startPct = chartPct;
              const colH = col.getBoundingClientRect().height;
              const onMove = (ev) => {
                const dy = ev.clientY - startY;
                const newPct = Math.max(20, Math.min(80, startPct - (dy / colH) * 100));
                setChartPct(newPct);
              };
              const onUp = () => { document.removeEventListener('mousemove', onMove); document.removeEventListener('mouseup', onUp); };
              document.addEventListener('mousemove', onMove);
              document.addEventListener('mouseup', onUp);
            }} />
            <div style={{ height: chartPct + '%', minHeight: 0 }}>
              <TimeChart
                stopIdx={chartStop._stopIdx}
                stop={chartStop}
                onClose={() => setChartStop(null)}
                showLabels={false}
                endpoint='/api/exploration-time-chart'
              />
            </div>
          </>
        )}
      </div>
      {infoStop && (() => {
        const stop = infoStop;
        const pc = stop.postal_code ?? '';
        const fmtPC = pc.length === 6 ? pc.slice(0,3) + ' ' + pc.slice(3) : pc || 'N/A';
        return (
          <div style={{
            position: 'absolute', top: 16, left: 16, zIndex: 800,
            background: '#fff', border: '1px solid #e2e8f0', borderRadius: 10,
            padding: '12px 16px', fontSize: 12, lineHeight: 1.7,
            boxShadow: '0 4px 20px rgba(0,0,0,0.12)', minWidth: 220,
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <span style={{ fontWeight: 600, color: '#1a1a2e', fontSize: 13 }}>Package Details</span>
              <span style={{ cursor: 'pointer', color: '#94a3b8', fontSize: 16, lineHeight: 1 }}
                    onClick={() => setInfoStop(null)}>×</span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '2px 16px' }}>
              <div><strong>Terminal:</strong> {stop.terminal_id ?? 'N/A'}</div>
              <div><strong>Route:</strong> {stop.route_id ?? 'N/A'}</div>
              <div><strong>Postal Code:</strong> {fmtPC}</div>
              <div><strong>Municipality:</strong> {stop.municip_nam ?? 'N/A'}</div>
              <div><strong>Sequence:</strong> #{stop.seq_num ?? 'N/A'}</div>
              <div><strong>Probability:</strong> {((stop.prob ?? 0) * 100).toFixed(1)}%</div>
            </div>
          </div>
        );
      })()}
    </div>
  );
}

/* ========== App ========== */

function App() {
  const [step, setStep] = useState(0);
  const [selectedDate, setSelectedDate] = useState(null);
  const [selectedTerminal, setSelectedTerminal] = useState(null);
  const [selectedRoutes, setSelectedRoutes] = useState([]);
  const [displayedData, setDisplayedData] = useState([]);
  const [showActual, setShowActual] = useState(false);
  const [showLines, setShowLines] = useState(true);
  const [showGradient, setShowGradient] = useState(false);

  const dates = useMemo(() => unique(DATA.map(r => r.event_date)), []);

  const terminals = useMemo(() => {
    if (!selectedDate) return [];
    return unique(DATA.filter(r => r.event_date === selectedDate).map(r => String(r.terminal_id)));
  }, [selectedDate]);

  const routes = useMemo(() => {
    if (!selectedDate || !selectedTerminal) return [];
    return unique(
      DATA.filter(r => r.event_date === selectedDate && String(r.terminal_id) === selectedTerminal)
          .map(r => r.route_id)
    );
  }, [selectedDate, selectedTerminal]);

  const stopCounts = useMemo(() => {
    const c = {};
    DATA.filter(r => r.event_date === selectedDate && String(r.terminal_id) === selectedTerminal)
        .forEach(r => { c[r.route_id] = (c[r.route_id] || 0) + 1; });
    return c;
  }, [selectedDate, selectedTerminal]);

  const handleDateSelect = (d) => {
    setSelectedDate(d);
    setSelectedTerminal(null);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setStep(2);
  };

  const handleTerminalSelect = (t) => {
    setSelectedTerminal(t);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setStep(3);
  };

  const handleRoutesConfirm = (routeSet) => {
    const arr = [...routeSet].sort();
    setSelectedRoutes(arr);
    setDisplayedData(
      DATA.filter(r =>
        r.event_date === selectedDate
        && String(r.terminal_id) === selectedTerminal
        && routeSet.has(r.route_id)
      )
    );
    setStep('map');
  };

  const handleDateClick = () => {
    setSelectedDate(null);
    setSelectedTerminal(null);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setStep(1);
  };

  const handleNewSelection = () => {
    setSelectedDate(null);
    setSelectedTerminal(null);
    setSelectedRoutes([]);
    setDisplayedData([]);
    setShowActual(false);
    setShowLines(true);
    setStep(1);
  };

  return (
    <div className="app">
      {step === 0 && <Onboarding onProceed={() => setStep(1)} />}

      <LeftPane
        step={step}
        selectedDate={selectedDate}
        selectedTerminal={selectedTerminal}
        selectedRoutes={selectedRoutes}
        stopCounts={stopCounts}
        showActual={showActual}
        showLines={showLines}
        showGradient={showGradient}
        onToggleActual={() => setShowActual(v => !v)}
        onToggleLines={() => setShowLines(v => !v)}
        onToggleGradient={() => setShowGradient(v => !v)}
        onDateClick={handleDateClick}
        onNewSelection={handleNewSelection}
      />

      <div className="main-area">
        {step === 1 && <DateSelector dates={dates} onSelect={handleDateSelect} />}
        {step === 2 && <TerminalSelector terminals={terminals} onSelect={handleTerminalSelect} />}
        {step === 3 && <RouteSelector routes={routes} stopCounts={stopCounts} onConfirm={handleRoutesConfirm} />}
        {step === 'map' && <ExplorationView data={displayedData} showActual={showActual} showLines={showLines} showGradient={showGradient} />}
      </div>
    </div>
  );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
</script>
</body>
</html>"""
