import io
import json
import hashlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="SPATIAL//OS — Multi-Dimensional Telemetry & ML Workbench",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Institutional dark UI, monospace telemetry styling, zero Streamlit chrome
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: #06080B;
        color: #E2E8F0;
    }
    .stApp {
        background-color: #06080B;
    }
    #MainMenu, footer, header[data-testid="stHeader"],
    [data-testid="stToolbar"], [data-testid="stDecoration"], .stDeployButton {
        display: none !important;
    }
    .block-container {
        padding: 0.75rem 1.25rem 2rem 1.25rem !important;
        max-width: 1480px !important;
    }

    /* Brand Top Bar */
    .os-topbar {
        background-color: #0B0F17;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.75rem 1.15rem;
        margin-bottom: 0.75rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .os-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .os-logo {
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 600;
        font-size: 0.95rem;
        letter-spacing: 0.08em;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 4px 10px;
        border-radius: 4px;
    }
    .os-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F8FAFC;
    }
    .os-sub {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #64748B;
    }
    .os-telemetry-pill {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #94A3B8;
        background: #06080B;
        border: 1px solid #1E293B;
        padding: 5px 10px;
        border-radius: 4px;
    }

    /* Navigation Radio styled as enterprise module switcher */
    div[role="radiogroup"] {
        background-color: #0B0F17;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 5px;
        display: flex;
        flex-wrap: wrap;
        gap: 4px;
        margin-bottom: 0.85rem;
    }
    div[role="radiogroup"] > label {
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 5px !important;
        padding: 6px 12px !important;
        margin: 0 !important;
        cursor: pointer;
        transition: all 0.15s ease;
    }
    div[role="radiogroup"] > label:hover {
        background-color: #111827 !important;
        border-color: #334155 !important;
    }
    div[role="radiogroup"] > label[data-checked="true"],
    div[role="radiogroup"] > label:has(input:checked) {
        background-color: rgba(56, 189, 248, 0.12) !important;
        border-color: #38BDF8 !important;
    }
    div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[role="radiogroup"] > label p {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.04em;
        color: #CBD5E1 !important;
        margin: 0 !important;
    }
    div[role="radiogroup"] > label:has(input:checked) p {
        color: #38BDF8 !important;
    }

    /* Compact controls */
    [data-testid="stFileUploader"] section {
        background-color: #0B0F17 !important;
        border: 1px dashed #334155 !important;
        border-radius: 6px !important;
        padding: 0.35rem 0.75rem !important;
    }
    [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] svg {
        display: none !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #0B0F17 !important;
        border-color: #1E293B !important;
        color: #E2E8F0 !important;
        font-size: 0.82rem !important;
    }
    label[data-testid="stWidgetLabel"] p {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.7rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B !important;
    }

    /* Telemetry KPI Cards */
    .kpi-box {
        background-color: #0B0F17;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
    }
    .kpi-kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-val {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.45rem;
        font-weight: 600;
        color: #F8FAFC;
    }
    .kpi-sub {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #94A3B8;
        margin-top: 0.25rem;
    }

    .panel-card {
        background-color: #0B0F17;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .panel-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #38BDF8;
        margin-bottom: 0.65rem;
    }

    div.stDownloadButton > button {
        background-color: #0F172A !important;
        color: #38BDF8 !important;
        border: 1px solid #38BDF8 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.78rem !important;
        border-radius: 6px !important;
    }
    div.stDownloadButton > button:hover {
        background-color: rgba(56, 189, 248, 0.15) !important;
    }

    iframe {
        border: 1px solid #1E293B !important;
        border-radius: 8px !important;
        display: block;
    }
</style>
""", unsafe_allow_html=True)

PALETTE_HEX = ["#38BDF8", "#34D399", "#A78BFA", "#FBBF24", "#FB7185", "#2DD4BF", "#F97316", "#818CF8"]


# Built-in realistic domain datasets
@st.cache_data
def get_builtin_dataset(preset_name: str) -> pd.DataFrame:
    rng = np.random.default_rng(108)

    if preset_name == "Supply Chain & Freight Telemetry":
        hubs = [
            {"hub": "Riyadh-Central", "dist": 380, "hours": 14, "cost": 620, "val": 8500, "temp": 1.2, "load": 78},
            {"hub": "Jeddah-Port", "dist": 950, "hours": 32, "cost": 1480, "val": 19200, "temp": 2.4, "load": 88},
            {"hub": "Dammam-East", "dist": 520, "hours": 19, "cost": 840, "val": 12400, "temp": 1.6, "load": 82},
            {"hub": "Cairo-6Oct", "dist": 180, "hours": 7, "cost": 310, "val": 4800, "temp": 0.9, "load": 65},
            {"hub": "Dubai-JebelAli", "dist": 1150, "hours": 41, "cost": 1950, "val": 27500, "temp": 3.1, "load": 92},
        ]
        rows = []
        for i in range(450):
            h = hubs[i % len(hubs)]
            dist = max(40.0, rng.normal(h["dist"], h["dist"] * 0.18))
            hours = max(2.0, dist * rng.normal(0.035, 0.005))
            load = np.clip(rng.normal(h["load"], 8.5), 25, 100)
            cost = max(80.0, dist * rng.normal(1.48, 0.18) + hours * 4.2 + load * 1.5)
            val = max(500.0, rng.normal(h["val"], h["val"] * 0.24))
            temp = max(0.1, abs(rng.normal(h["temp"], 0.6)))
            rows.append({
                "Shipment_ID": f"SHP-{10400 + i}",
                "Corridor": h["hub"],
                "Distance_KM": round(dist, 1),
                "Freight_Cost_USD": round(cost, 2),
                "Transit_Hours": round(hours, 1),
                "Cargo_Value_USD": round(val, 2),
                "Load_Factor_Pct": round(load, 1),
                "Temp_Drift_C": round(temp, 2)
            })
        df = pd.DataFrame(rows)
        for idx in [17, 53, 89, 134, 178, 211, 265, 309, 355, 398, 421]:
            df.loc[idx, "Transit_Hours"] = round(df.loc[idx, "Transit_Hours"] * 2.45, 1)
            df.loc[idx, "Freight_Cost_USD"] = round(df.loc[idx, "Freight_Cost_USD"] * 2.15, 2)
            df.loc[idx, "Temp_Drift_C"] = round(df.loc[idx, "Temp_Drift_C"] + 4.9, 2)
        return df

    elif preset_name == "FinTech Transaction Risk":
        tiers = [
            {"tier": "Retail-Standard", "amt": 140, "vel": 2, "dist": 12, "age": 420, "risk": 18},
            {"tier": "Corporate-Wire", "amt": 4800, "vel": 5, "dist": 85, "age": 980, "risk": 24},
            {"tier": "Cross-Border-FX", "amt": 2650, "vel": 4, "dist": 1450, "age": 310, "risk": 41},
            {"tier": "Instant-P2P", "amt": 320, "vel": 9, "dist": 35, "age": 95, "risk": 36},
        ]
        rows = []
        for i in range(450):
            t = tiers[i % len(tiers)]
            amt = max(10.0, rng.normal(t["amt"], t["amt"] * 0.28))
            vel = max(1, int(round(rng.normal(t["vel"], 1.8))))
            dist = max(1.0, abs(rng.normal(t["dist"], t["dist"] * 0.3)))
            age = max(5, int(round(rng.normal(t["age"], t["age"] * 0.25))))
            score = np.clip(t["risk"] + vel * 2.4 + (dist / 120.0) - (age / 60.0) + rng.normal(0, 5), 1, 99)
            rows.append({
                "Txn_ID": f"TXN-{88000 + i}",
                "Channel": t["tier"],
                "Amount_USD": round(amt, 2),
                "Risk_Index": round(score, 1),
                "Geo_Jump_KM": round(dist, 1),
                "Velocity_24H": vel,
                "Account_Age_Days": age
            })
        df = pd.DataFrame(rows)
        for idx in [12, 48, 95, 140, 192, 244, 301, 367, 412]:
            df.loc[idx, "Amount_USD"] = round(df.loc[idx, "Amount_USD"] * 3.8, 2)
            df.loc[idx, "Velocity_24H"] += 16
            df.loc[idx, "Geo_Jump_KM"] += 3200.0
            df.loc[idx, "Risk_Index"] = round(min(99.4, df.loc[idx, "Risk_Index"] + 45), 1)
        return df

    else:  # SaaS Product & Infrastructure Telemetry
        plans = [
            {"plan": "Starter-Team", "seats": 8, "api": 14, "lat": 42, "mrr": 290, "cpu": 28},
            {"plan": "Growth-Pro", "seats": 34, "api": 68, "lat": 55, "mrr": 1150, "cpu": 52},
            {"plan": "Enterprise-Dedicated", "seats": 145, "api": 240, "lat": 31, "mrr": 4800, "cpu": 67},
        ]
        rows = []
        for i in range(420):
            p = plans[i % len(plans)]
            seats = max(2, int(round(rng.normal(p["seats"], p["seats"] * 0.22))))
            api = max(2.0, rng.normal(p["api"], p["api"] * 0.25))
            cpu = np.clip(rng.normal(p["cpu"], 11), 8, 98)
            lat = max(12.0, rng.normal(p["lat"], 9) + (cpu * 0.25))
            mrr = round(seats * 28.5 + api * 3.2 + rng.normal(0, 45), 2)
            rows.append({
                "Tenant_ID": f"ORG-{3100 + i}",
                "Tier": p["plan"],
                "Active_Seats": seats,
                "Monthly_ARR_USD": max(99.0, mrr),
                "API_Calls_K": round(api, 1),
                "P95_Latency_MS": round(lat, 1),
                "CPU_Utilization_Pct": round(cpu, 1)
            })
        df = pd.DataFrame(rows)
        for idx in [25, 77, 130, 188, 250, 315, 389]:
            df.loc[idx, "P95_Latency_MS"] = round(df.loc[idx, "P95_Latency_MS"] * 3.4, 1)
            df.loc[idx, "CPU_Utilization_Pct"] = 97.8
        return df


@st.cache_data
def run_ml_engine(df_json: str, num_cols: list, x_col: str, y_col: str, z_col: str, k_clusters: int, contamination: float):
    df = pd.read_json(io.StringIO(df_json), orient="split")
    X_all = df[num_cols].values
    scaler_all = StandardScaler()
    X_all_scaled = scaler_all.fit_transform(X_all)

    # Spatial 3D features
    X_3d = df[[x_col, y_col, z_col]].values
    scaler_3d = StandardScaler()
    X_3d_scaled = scaler_3d.fit_transform(X_3d)

    k_actual = min(k_clusters, len(df) - 1)
    km = KMeans(n_clusters=k_actual, n_init=10, random_state=42)
    clusters = km.fit_predict(X_3d_scaled)
    sil = round(float(silhouette_score(X_3d_scaled, clusters)), 3) if k_actual > 1 else 0.0

    # Elbow & Silhouette diagnostics across K=2..7
    k_range = list(range(2, min(8, len(df))))
    inertias, sils = [], []
    for k_test in k_range:
        km_t = KMeans(n_clusters=k_test, n_init=8, random_state=42)
        lbl_t = km_t.fit_predict(X_3d_scaled)
        inertias.append(round(float(km_t.inertia_), 1))
        sils.append(round(float(silhouette_score(X_3d_scaled, lbl_t)), 3))

    # Isolation Forest across all numeric dimensions
    iso = IsolationForest(contamination=contamination, random_state=42)
    iso_pred = iso.fit_predict(X_all_scaled)
    iso_scores = -iso.score_samples(X_all_scaled)  # Higher = more anomalous
    anomalies = (iso_pred == -1)

    # PCA across all numeric dimensions
    n_comp = min(3, len(num_cols))
    pca = PCA(n_components=n_comp, random_state=42)
    pca_coords = pca.fit_transform(X_all_scaled)
    ev_ratio = (pca.explained_variance_ratio_ * 100).round(2).tolist()
    loadings = pca.components_.T  # shape: (n_features, n_comp)

    return {
        "clusters": clusters.tolist(),
        "silhouette": sil,
        "k_range": k_range,
        "inertias": inertias,
        "sils": sils,
        "anomalies": anomalies.tolist(),
        "iso_scores": np.round(iso_scores, 4).tolist(),
        "z_matrix": np.round(X_all_scaled, 3).tolist(),
        "pca_coords": np.round(pca_coords, 4).tolist(),
        "ev_ratio": ev_ratio,
        "loadings": np.round(loadings, 4).tolist()
    }


# Top Brand Header
st.markdown("""
<div class="os-topbar">
    <div class="os-brand">
        <div class="os-logo">SPATIAL//OS</div>
        <div>
            <div class="os-title">Multi-Dimensional Telemetry, Clustering & Predictive Workbench</div>
            <div class="os-sub">WebGL 3D Viewport &bull; PCA Manifold &bull; Isolation Forensics &bull; Random Forest Simulator</div>
        </div>
    </div>
    <div class="os-telemetry-pill">ENGINE: THREE.JS r128 + SCIKIT-LEARN</div>
</div>
""", unsafe_allow_html=True)

# Global Data Ingestion & Axis Mapping Strip
c_src, c_up, c_x, c_y, c_z, c_k, c_id = st.columns([1.25, 1.25, 1.0, 1.0, 1.0, 0.65, 0.95])

with c_src:
    preset_choice = st.selectbox(
        "Telemetry Source",
        options=[
            "Supply Chain & Freight Telemetry",
            "FinTech Transaction Risk",
            "SaaS Product & Infrastructure Telemetry"
        ]
    )

with c_up:
    uploaded_file = st.file_uploader("Or Upload Custom CSV / XLSX", type=["csv", "xlsx", "xls"])

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
        active_ds_name = uploaded_file.name
    except Exception as exc:
        st.error(f"Dataset ingestion failed: {exc}")
        st.stop()
else:
    raw_df = get_builtin_dataset(preset_choice)
    active_ds_name = preset_choice.upper().replace(" ", "_")

# Clean numeric columns
num_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
all_cols = raw_df.columns.tolist()

if len(num_cols) < 3:
    st.error("At least 3 numeric columns are required to project a 3D coordinate space and train multivariate models.")
    st.stop()

with c_x:
    x_col = st.selectbox("X-Axis (Longitude)", options=num_cols, index=0)
with c_y:
    y_col = st.selectbox("Y-Axis (Elevation / Target)", options=num_cols, index=min(1, len(num_cols) - 1))
with c_z:
    z_col = st.selectbox("Z-Axis (Depth)", options=num_cols, index=min(2, len(num_cols) - 1))
with c_k:
    k_clusters = st.selectbox("Clusters (K)", options=[2, 3, 4, 5, 6], index=2)
with c_id:
    non_num_cols = [c for c in all_cols if c not in num_cols]
    id_options = non_num_cols + num_cols
    id_col = st.selectbox("Entity ID", options=id_options, index=0)

# Clean rows
clean_df = raw_df.replace([np.inf, -np.inf], np.nan).dropna(subset=num_cols + [id_col]).copy()
if len(clean_df) < 15:
    st.error("Dataset requires at least 15 complete numeric rows.")
    st.stop()

if len(clean_df) > 1500:
    clean_df = clean_df.sample(1500, random_state=42).reset_index(drop=True)
else:
    clean_df = clean_df.reset_index(drop=True)

# Page Navigation Bar (6 Modules)
active_page = st.radio(
    "Module Navigation",
    options=[
        "01 // 3D SPATIAL VIEWPORT",
        "02 // PCA & CORRELATION",
        "03 // CLUSTER PROFILER",
        "04 // ANOMALY FORENSICS",
        "05 // PREDICTIVE SIMULATOR",
        "06 // DATA SCHEMA & AUDIT"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

# Contamination setting (shared or tuned in Page 04)
if "contamination_rate" not in st.session_state:
    st.session_state["contamination_rate"] = 0.04

df_json_str = clean_df.to_json(orient="split")
ml_res = run_ml_engine(
    df_json_str,
    num_cols,
    x_col,
    y_col,
    z_col,
    k_clusters,
    st.session_state["contamination_rate"]
)

clean_df["Cluster"] = [f"Cluster 0{c + 1}" for c in ml_res["clusters"]]
clean_df["Cluster_ID"] = ml_res["clusters"]
clean_df["Anomaly_Flag"] = ml_res["anomalies"]
clean_df["Anomaly_Score"] = ml_res["iso_scores"]

# ==============================================================================
# PAGE 01: 3D WEBGL SPATIAL VIEWPORT (THREE.JS)
# ==============================================================================
if active_page == "01 // 3D SPATIAL VIEWPORT":
    def normalize_vec(arr, low, high):
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-9:
            return np.full_like(arr, (low + high) / 2.0, dtype=float)
        return low + ((arr - mn) / (mx - mn)) * (high - low)

    nx = normalize_vec(clean_df[x_col].values, -48.0, 48.0)
    ny = normalize_vec(clean_df[y_col].values, 3.0, 56.0)
    nz = normalize_vec(clean_df[z_col].values, -48.0, 48.0)

    # Fit least-squares 3D regression plane: ny = wx * nx + wz * nz + b
    A_mat = np.c_[nx, nz, np.ones_like(nx)]
    plane_weights, _, _, _ = np.linalg.lstsq(A_mat, ny, rcond=None)
    wx, wz, wb = [round(float(v), 5) for v in plane_weights]

    # Compute normalized 3D cluster centroids
    centroids_3d = []
    for c_idx in range(k_clusters):
        mask = (clean_df["Cluster_ID"].values == c_idx)
        if np.any(mask):
            centroids_3d.append({
                "c": int(c_idx),
                "x": round(float(np.mean(nx[mask])), 3),
                "y": round(float(np.mean(ny[mask])), 3),
                "z": round(float(np.mean(nz[mask])), 3),
                "count": int(np.sum(mask))
            })

    points_payload = []
    for i in range(len(clean_df)):
        points_payload.append({
            "id": str(clean_df.loc[i, id_col]),
            "x": round(float(nx[i]), 3),
            "y": round(float(ny[i]), 3),
            "z": round(float(nz[i]), 3),
            "rx": round(float(clean_df.loc[i, x_col]), 2),
            "ry": round(float(clean_df.loc[i, y_col]), 2),
            "rz": round(float(clean_df.loc[i, z_col]), 2),
            "c": int(clean_df.loc[i, "Cluster_ID"]),
            "anom": bool(clean_df.loc[i, "Anomaly_Flag"]),
            "score": round(float(clean_df.loc[i, "Anomaly_Score"]), 3)
        })

    # 16x16 interpolated elevation terrain
    grid_n = 16
    gx_lin = np.linspace(-48.0, 48.0, grid_n)
    gz_lin = np.linspace(-48.0, 48.0, grid_n)
    terrain_heights = []
    for gz_val in gz_lin:
        row_h = []
        for gx_val in gx_lin:
            d2 = (nx - gx_val) ** 2 + (nz - gz_val) ** 2 + 18.0
            w = 1.0 / d2
            row_h.append(round(float(np.sum(w * ny) / np.sum(w)), 2))
        terrain_heights.append(row_h)

    scene_payload = json.dumps({
        "dataset": active_ds_name,
        "count": len(points_payload),
        "anomalies": int(clean_df["Anomaly_Flag"].sum()),
        "silhouette": ml_res["silhouette"],
        "xLabel": x_col,
        "yLabel": y_col,
        "zLabel": z_col,
        "points": points_payload,
        "centroids": centroids_3d,
        "plane": [wx, wz, wb],
        "terrain": terrain_heights
    })

    threejs_code = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="UTF-8" />
    <style>
      @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap');
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        background: #06080B;
        overflow: hidden;
        font-family: 'IBM Plex Mono', monospace;
        color: #E2E8F0;
        user-select: none;
      }}
      #webgl-root {{
        width: 100vw;
        height: 100vh;
        position: relative;
      }}
      .hud-card {{
        position: absolute;
        background: rgba(11, 15, 23, 0.82);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 6px;
        padding: 12px 14px;
      }}
      #hud-tl {{ top: 16px; left: 16px; min-width: 275px; }}
      #hud-tr {{ top: 16px; right: 16px; width: 285px; border-color: rgba(148, 163, 184, 0.25); }}
      #hud-bl {{ bottom: 16px; left: 16px; display: flex; gap: 12px; align-items: center; font-size: 11px; flex-wrap: wrap; }}
      #hud-br {{ bottom: 16px; right: 16px; display: flex; gap: 6px; padding: 8px; flex-wrap: wrap; }}

      .kicker {{ font-size: 10px; letter-spacing: 0.11em; color: #38BDF8; text-transform: uppercase; margin-bottom: 4px; }}
      .title {{ font-size: 13px; font-weight: 600; color: #F8FAFC; margin-bottom: 9px; }}
      .row {{ display: flex; justify-content: space-between; font-size: 11px; padding: 3px 0; border-top: 1px solid rgba(30, 41, 59, 0.75); color: #94A3B8; }}
      .row span:last-child {{ color: #F8FAFC; font-weight: 600; }}
      .alert span:last-child {{ color: #F43F5E; }}

      .leg {{ display: flex; align-items: center; gap: 6px; cursor: pointer; }}
      .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}

      .btn {{
        background: #0F172A;
        color: #CBD5E1;
        border: 1px solid #1E293B;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10.5px;
        padding: 6px 9px;
        border-radius: 4px;
        cursor: pointer;
        transition: all 0.15s ease;
      }}
      .btn:hover {{ border-color: #38BDF8; color: #FFF; }}
      .btn.active {{ background: rgba(56, 189, 248, 0.16); border-color: #38BDF8; color: #38BDF8; }}

      .axis-pill {{
        position: absolute;
        top: 0; left: 0;
        font-size: 10px;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 3px;
        background: rgba(6, 8, 11, 0.88);
        border: 1px solid #334155;
        color: #94A3B8;
        pointer-events: none;
        white-space: nowrap;
      }}
    </style>
    </head>
    <body>
    <div id="webgl-root">
      <div id="hud-tl" class="hud-card">
        <div class="kicker">WEBGL SPATIAL TELEMETRY</div>
        <div class="title" id="ds-title">DATASET</div>
        <div class="row"><span>PROJECTED NODES</span><span id="m-nodes">0</span></div>
        <div class="row"><span>CLUSTER SILHOUETTE</span><span id="m-sil">0.00</span></div>
        <div class="row alert"><span>ISOLATION ANOMALIES</span><span id="m-anom">0</span></div>
      </div>

      <div id="hud-tr" class="hud-card">
        <div class="kicker">RAYCAST NODE INSPECTOR</div>
        <div id="insp" style="font-size:11px; color:#64748B; line-height:1.5;">
          Hover any 3D point in space to inspect exact coordinates, cluster centroid membership, and anomaly score.
        </div>
      </div>

      <div id="hud-bl" class="hud-card"></div>

      <div id="hud-br" class="hud-card">
        <button class="btn active" id="b-scatter" onclick="setMode('scatter')">3D SCATTER</button>
        <button class="btn" id="b-terrain" onclick="setMode('terrain')">TERRAIN MESH</button>
        <button class="btn active" id="b-centroids" onclick="toggleLayer('centroids', 'b-centroids')">CENTROIDS</button>
        <button class="btn" id="b-plane" onclick="toggleLayer('plane', 'b-plane')">TREND PLANE</button>
        <button class="btn active" id="b-stems" onclick="toggleLayer('stems', 'b-stems')">STEMS</button>
        <button class="btn active" id="b-orbit" onclick="toggleOrbit()">ORBIT</button>
        <button class="btn" onclick="resetCam()">RESET</button>
      </div>

      <div id="tag-x" class="axis-pill">X</div>
      <div id="tag-y" class="axis-pill">Y</div>
      <div id="tag-z" class="axis-pill">Z</div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    <script>
    const D = {scene_payload};
    const PAL = [0x38bdf8, 0x34d399, 0xa78bfa, 0xfbbf24, 0xfb7185, 0x2dd4bf];
    const HEX = ["#38BDF8", "#34D399", "#A78BFA", "#FBBF24", "#FB7185", "#2DD4BF"];

    document.getElementById("ds-title").textContent = D.dataset;
    document.getElementById("m-nodes").textContent = D.count.toLocaleString();
    document.getElementById("m-sil").textContent = D.silhouette.toFixed(3);
    document.getElementById("m-anom").textContent = D.anomalies;

    document.getElementById("tag-x").textContent = "X: " + D.xLabel;
    document.getElementById("tag-y").textContent = "Y: " + D.yLabel;
    document.getElementById("tag-z").textContent = "Z: " + D.zLabel;

    const legBox = document.getElementById("hud-bl");
    D.centroids.forEach(c => {{
      const el = document.createElement("div");
      el.className = "leg";
      el.innerHTML = `<span class="dot" style="background:${{HEX[c.c % HEX.length]}}"></span><span>C0${{c.c + 1}} (${{c.count}})</span>`;
      legBox.appendChild(el);
    }});
    const aEl = document.createElement("div");
    aEl.className = "leg";
    aEl.innerHTML = `<span class="dot" style="border:2px solid #F43F5E;"></span><span style="color:#F43F5E;">OUTLIER</span>`;
    legBox.appendChild(aEl);

    const root = document.getElementById("webgl-root");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x06080B);
    scene.fog = new THREE.FogExp2(0x06080B, 0.0036);

    const camera = new THREE.PerspectiveCamera(46, root.clientWidth / root.clientHeight, 0.1, 1000);
    camera.position.set(84, 64, 88);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: "high-performance" }});
    renderer.setSize(root.clientWidth, root.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    root.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.target.set(0, 22, 0);
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.6;

    scene.add(new THREE.AmbientLight(0xffffff, 0.68));
    const l1 = new THREE.DirectionalLight(0x38bdf8, 0.9);
    l1.position.set(60, 100, 50);
    scene.add(l1);
    const l2 = new THREE.DirectionalLight(0xa78bfa, 0.5);
    l2.position.set(-60, 40, -60);
    scene.add(l2);

    scene.add(new THREE.GridHelper(104, 20, 0x1e293b, 0x0f172a));
    const axisGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-52, 0, -52), new THREE.Vector3(54, 0, -52),
      new THREE.Vector3(-52, 0, -52), new THREE.Vector3(-52, 62, -52),
      new THREE.Vector3(-52, 0, -52), new THREE.Vector3(-52, 0, 54)
    ]);
    scene.add(new THREE.LineSegments(axisGeo, new THREE.LineBasicMaterial({{ color: 0x334155 }})));

    // Scatter nodes
    const pointsGroup = new THREE.Group();
    const sGeo = new THREE.SphereGeometry(0.92, 16, 16);
    const oGeo = new THREE.OctahedronGeometry(1.75, 0);
    const oMat = new THREE.MeshBasicMaterial({{ color: 0xf43f5e, wireframe: true }});
    const stemsArr = [];
    const meshes = [];

    D.points.forEach(p => {{
      const col = PAL[p.c % PAL.length];
      const m = new THREE.Mesh(sGeo, new THREE.MeshStandardMaterial({{
        color: col, emissive: col, emissiveIntensity: 0.35, roughness: 0.25, metalness: 0.4
      }}));
      m.position.set(p.x, p.y, p.z);
      m.userData = p;
      pointsGroup.add(m);
      meshes.push(m);

      if (p.anom) {{
        const halo = new THREE.Mesh(oGeo, oMat);
        halo.position.set(p.x, p.y, p.z);
        pointsGroup.add(halo);
      }}
      stemsArr.push(p.x, 0, p.z, p.x, p.y, p.z);
    }});
    scene.add(pointsGroup);

    // Stems layer
    const stemGeo = new THREE.BufferGeometry();
    stemGeo.setAttribute("position", new THREE.Float32BufferAttribute(stemsArr, 3));
    const stemsLayer = new THREE.LineSegments(stemGeo, new THREE.LineBasicMaterial({{ color: 0x1e293b, transparent: true, opacity: 0.55 }}));
    scene.add(stemsLayer);

    // Centroids layer
    const centroidsLayer = new THREE.Group();
    const cGeo = new THREE.IcosahedronGeometry(2.4, 0);
    D.centroids.forEach(c => {{
      const col = PAL[c.c % PAL.length];
      const cm = new THREE.Mesh(cGeo, new THREE.MeshBasicMaterial({{ color: col, wireframe: true }}));
      cm.position.set(c.x, c.y, c.z);
      centroidsLayer.add(cm);
    }});
    scene.add(centroidsLayer);

    // Regression Hyperplane layer
    const planeGeo = new THREE.PlaneGeometry(96, 96, 12, 12);
    planeGeo.rotateX(-Math.PI / 2);
    const pAttr = planeGeo.attributes.position;
    const [wx, wz, wb] = D.plane;
    for (let i = 0; i < pAttr.count; i++) {{
      const px = pAttr.getX(i);
      const pz = pAttr.getZ(i);
      const py = Math.min(Math.max(wx * px + wz * pz + wb, 1), 60);
      pAttr.setY(i, py);
    }}
    planeGeo.computeVertexNormals();
    const planeLayer = new THREE.Group();
    planeLayer.add(new THREE.Mesh(planeGeo, new THREE.MeshBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.12, side: THREE.DoubleSide }})));
    planeLayer.add(new THREE.Mesh(planeGeo, new THREE.MeshBasicMaterial({{ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.28 }})));
    planeLayer.visible = false;
    scene.add(planeLayer);

    // Terrain Mesh layer
    const gN = D.terrain.length;
    const tGeo = new THREE.PlaneGeometry(96, 96, gN - 1, gN - 1);
    tGeo.rotateX(-Math.PI / 2);
    const tPos = tGeo.attributes.position;
    const tCols = [];
    for (let i = 0; i < tPos.count; i++) {{
      const r = Math.floor(i / gN);
      const c = i % gN;
      const h = D.terrain[r][c];
      tPos.setY(i, h);
      const t = Math.min(Math.max((h - 3) / 53, 0), 1);
      const col = new THREE.Color().setHSL(0.58 - t * 0.45, 0.85, 0.48);
      tCols.push(col.r, col.g, col.b);
    }}
    tGeo.setAttribute("color", new THREE.Float32BufferAttribute(tCols, 3));
    tGeo.computeVertexNormals();
    const terrainLayer = new THREE.Group();
    terrainLayer.add(new THREE.Mesh(tGeo, new THREE.MeshStandardMaterial({{ vertexColors: true, transparent: true, opacity: 0.55, side: THREE.DoubleSide }})));
    terrainLayer.add(new THREE.Mesh(tGeo, new THREE.MeshBasicMaterial({{ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.22 }})));
    terrainLayer.visible = false;
    scene.add(terrainLayer);

    const ring = new THREE.Mesh(new THREE.RingGeometry(1.5, 2.1, 24), new THREE.MeshBasicMaterial({{ color: 0xffffff, side: THREE.DoubleSide }}));
    ring.visible = false;
    scene.add(ring);

    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2(-99, -99);
    let hovered = null;

    renderer.domElement.addEventListener("mousemove", e => {{
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    }});
    renderer.domElement.addEventListener("pointerdown", () => {{
      if (controls.autoRotate) {{
        controls.autoRotate = false;
        document.getElementById("b-orbit").classList.remove("active");
      }}
    }});

    function setMode(m) {{
      const isScat = m === "scatter";
      pointsGroup.visible = isScat;
      stemsLayer.visible = isScat && document.getElementById("b-stems").classList.contains("active");
      terrainLayer.visible = !isScat;
      document.getElementById("b-scatter").classList.toggle("active", isScat);
      document.getElementById("b-terrain").classList.toggle("active", !isScat);
    }}

    function toggleLayer(name, btnId) {{
      const btn = document.getElementById(btnId);
      btn.classList.toggle("active");
      const on = btn.classList.contains("active");
      if (name === "centroids") centroidsLayer.visible = on;
      if (name === "plane") planeLayer.visible = on;
      if (name === "stems") stemsLayer.visible = on && pointsGroup.visible;
    }}

    function toggleOrbit() {{
      const btn = document.getElementById("b-orbit");
      controls.autoRotate = !controls.autoRotate;
      btn.classList.toggle("active", controls.autoRotate);
    }}

    function resetCam() {{
      camera.position.set(84, 64, 88);
      controls.target.set(0, 22, 0);
      controls.update();
    }}

    const tips = [
      {{ el: document.getElementById("tag-x"), v: new THREE.Vector3(56, 0, -52) }},
      {{ el: document.getElementById("tag-y"), v: new THREE.Vector3(-52, 64, -52) }},
      {{ el: document.getElementById("tag-z"), v: new THREE.Vector3(-52, 0, 56) }}
    ];

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      centroidsLayer.children.forEach(c => {{ c.rotation.y += 0.015; c.rotation.x += 0.01; }});

      if (pointsGroup.visible) {{
        raycaster.setFromCamera(mouse, camera);
        const hits = raycaster.intersectObjects(meshes);
        if (hits.length > 0) {{
          const obj = hits[0].object;
          if (hovered !== obj) {{
            if (hovered) hovered.scale.set(1, 1, 1);
            hovered = obj;
            hovered.scale.set(1.65, 1.65, 1.65);
            const d = obj.userData;
            ring.position.copy(obj.position);
            ring.lookAt(camera.position);
            ring.visible = true;
            const st = d.anom
              ? `<span style="color:#F43F5E; font-weight:600;">ANOMALY (${{d.score}})</span>`
              : `<span style="color:#34D399;">NOMINAL (${{d.score}})</span>`;
            document.getElementById("insp").innerHTML = `
              <div style="font-size:12px; color:#FFF; font-weight:600; margin-bottom:6px;">${{d.id}}</div>
              <div class="row"><span>CLUSTER</span><span>0${{d.c + 1}}</span></div>
              <div class="row"><span>${{D.xLabel}}</span><span>${{d.rx.toLocaleString()}}</span></div>
              <div class="row"><span>${{D.yLabel}}</span><span>${{d.ry.toLocaleString()}}</span></div>
              <div class="row"><span>${{D.zLabel}}</span><span>${{d.rz.toLocaleString()}}</span></div>
              <div class="row"><span>STATUS</span>${{st}}</div>
            `;
          }}
        }} else if (hovered) {{
          hovered.scale.set(1, 1, 1);
          hovered = null;
          ring.visible = false;
        }}
      }}

      const w = root.clientWidth, h = root.clientHeight;
      tips.forEach(t => {{
        const p = t.v.clone().project(camera);
        t.el.style.transform = `translate(${{(p.x * 0.5 + 0.5) * w}}px, ${{( -p.y * 0.5 + 0.5) * h}}px) translate(-50%, -50%)`;
        t.el.style.display = p.z < 1 ? "block" : "none";
      }});
      renderer.render(scene, camera);
    }}

    window.addEventListener("resize", () => {{
      camera.aspect = root.clientWidth / root.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(root.clientWidth, root.clientHeight);
    }});
    animate();
    </script>
    </body>
    </html>
    """
    components.html(threejs_code, height=730, scrolling=False)


# ==============================================================================
# PAGE 02: PCA MANIFOLD & FEATURE CORRELATION
# ==============================================================================
elif active_page == "02 // PCA & CORRELATION":
    ev = ml_res["ev_ratio"]
    pca_coords = np.array(ml_res["pca_coords"])
    loadings = np.array(ml_res["loadings"])

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi-box"><div class="kpi-kicker">Input Dimensions</div><div class="kpi-val">{len(num_cols)}</div><div class="kpi-sub">Standardized numeric features</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-box"><div class="kpi-kicker">PC1 Variance Explained</div><div class="kpi-val">{ev[0]:.1f}%</div><div class="kpi-sub">Primary latent axis</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-box"><div class="kpi-kicker">PC2 Variance Explained</div><div class="kpi-val">{ev[1]:.1f}%</div><div class="kpi-sub">Orthogonal secondary axis</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-box"><div class="kpi-kicker">Cumulative 3-PC Variance</div><div class="kpi-val">{sum(ev):.1f}%</div><div class="kpi-sub">Total retained information</div></div>', unsafe_allow_html=True)

    st.write("")
    c_left, c_right = st.columns([1.25, 1])

    with c_left:
        st.markdown('<div class="panel-card"><div class="panel-header">PCA Latent Space Biplot & Feature Loading Vectors</div>', unsafe_allow_html=True)
        fig_pca = go.Figure()
        for c_idx in range(k_clusters):
            mask = (clean_df["Cluster_ID"].values == c_idx)
            fig_pca.add_trace(go.Scatter(
                x=pca_coords[mask, 0],
                y=pca_coords[mask, 1],
                mode="markers",
                name=f"Cluster 0{c_idx + 1}",
                marker=dict(size=6, color=PALETTE_HEX[c_idx % len(PALETTE_HEX)], opacity=0.75),
                text=clean_df.loc[mask, id_col],
                hovertemplate="<b>%{text}</b><br>PC1: %{x:.2f}<br>PC2: %{y:.2f}<extra></extra>"
            ))

        scale_arrow = max(np.max(np.abs(pca_coords[:, 0])), np.max(np.abs(pca_coords[:, 1]))) * 0.75
        for f_idx, feat_name in enumerate(num_cols):
            vx = loadings[f_idx, 0] * scale_arrow
            vy = loadings[f_idx, 1] * scale_arrow
            fig_pca.add_annotation(
                x=vx, y=vy, ax=0, ay=0,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=1.8,
                arrowcolor="#F8FAFC"
            )
            fig_pca.add_annotation(
                x=vx * 1.12, y=vy * 1.12,
                text=feat_name, showarrow=False,
                font=dict(family="IBM Plex Mono", size=10, color="#F8FAFC")
            )

        fig_pca.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#06080B",
            legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11)),
            xaxis=dict(title=f"PC1 ({ev[0]:.1f}%)", gridcolor="#1E293B", zerolinecolor="#334155"),
            yaxis=dict(title=f"PC2 ({ev[1]:.1f}%)", gridcolor="#1E293B", zerolinecolor="#334155")
        )
        st.plotly_chart(fig_pca, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c_right:
        st.markdown('<div class="panel-card"><div class="panel-header">Multivariate Pearson Correlation Matrix</div>', unsafe_allow_html=True)
        corr_df = clean_df[num_cols].corr().round(2)
        fig_corr = go.Figure(go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.index,
            text=corr_df.values,
            texttemplate="%{text:.2f}",
            textfont=dict(family="IBM Plex Mono", size=10, color="#F8FAFC"),
            colorscale=[[0.0, "#F43F5E"], [0.5, "#0F172A"], [1.0, "#38BDF8"]],
            zmin=-1, zmax=1,
            showscale=False,
            xgap=2, ygap=2
        ))
        fig_corr.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#0B0F17",
            xaxis=dict(tickfont=dict(family="IBM Plex Mono", size=10, color="#94A3B8")),
            yaxis=dict(autorange="reversed", tickfont=dict(family="IBM Plex Mono", size=10, color="#94A3B8"))
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 03: CLUSTER PROFILER & ELBOW DIAGNOSTICS
# ==============================================================================
elif active_page == "03 // CLUSTER PROFILER":
    c1, c2 = st.columns([1.2, 1])

    with c1:
        st.markdown('<div class="panel-card"><div class="panel-header">Normalized Cluster Signature Profile (Z-Score Means)</div>', unsafe_allow_html=True)
        z_df = pd.DataFrame(ml_res["z_matrix"], columns=num_cols)
        z_df["Cluster"] = clean_df["Cluster"]
        cluster_sigs = z_df.groupby("Cluster").mean().reset_index()

        fig_sig = go.Figure()
        for idx, row in cluster_sigs.iterrows():
            fig_sig.add_trace(go.Scatterpolar(
                r=[row[c] for c in num_cols] + [row[num_cols[0]]],
                theta=num_cols + [num_cols[0]],
                fill="toself",
                name=row["Cluster"],
                line=dict(color=PALETTE_HEX[idx % len(PALETTE_HEX)], width=2),
                opacity=0.75
            ))
        fig_sig.update_layout(
            height=380,
            margin=dict(l=30, r=30, t=25, b=25),
            paper_bgcolor="#0B0F17",
            polar=dict(
                bgcolor="#06080B",
                radialaxis=dict(visible=True, gridcolor="#1E293B", color="#64748B"),
                angularaxis=dict(gridcolor="#1E293B", color="#CBD5E1", tickfont=dict(family="IBM Plex Mono", size=10))
            ),
            legend=dict(orientation="h", y=-0.12, x=0)
        )
        st.plotly_chart(fig_sig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel-card"><div class="panel-header">Optimal K Validation (Silhouette & Inertia Curve)</div>', unsafe_allow_html=True)
        fig_elb = go.Figure()
        fig_elb.add_trace(go.Bar(
            x=[f"K={k}" for k in ml_res["k_range"]],
            y=ml_res["sils"],
            name="Silhouette Score",
            marker_color="#38BDF8",
            yaxis="y1"
        ))
        fig_elb.add_trace(go.Scatter(
            x=[f"K={k}" for k in ml_res["k_range"]],
            y=ml_res["inertias"],
            name="WCSS Inertia",
            mode="lines+markers",
            line=dict(color="#FBBF24", width=2.2),
            yaxis="y2"
        ))
        fig_elb.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=25, b=25),
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#06080B",
            legend=dict(orientation="h", y=1.1, x=0),
            xaxis=dict(showgrid=False, color="#94A3B8"),
            yaxis=dict(title="Silhouette", gridcolor="#1E293B", color="#38BDF8"),
            yaxis2=dict(title="Inertia", overlaying="y", side="right", showgrid=False, color="#FBBF24")
        )
        st.plotly_chart(fig_elb, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel-card"><div class="panel-header">Cluster Centroid Telemetry Summary (Raw Means & Population Share)</div>', unsafe_allow_html=True)
    summary_tbl = clean_df.groupby("Cluster", as_index=False).agg(
        Records=(id_col, "count"),
        Anomalies=("Anomaly_Flag", "sum"),
        **{col: (col, "mean") for col in num_cols}
    )
    summary_tbl["Share_Pct"] = (summary_tbl["Records"] / len(clean_df) * 100).round(1)
    st.dataframe(summary_tbl.round(2), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 04: ANOMALY FORENSICS & ROOT-CAUSE ATTRIBUTION
# ==============================================================================
elif active_page == "04 // ANOMALY FORENSICS":
    ctrl1, ctrl2 = st.columns([1, 2.2])
    with ctrl1:
        new_contam = st.slider(
            "Isolation Forest Contamination Sensitivity (%)",
            min_value=1, max_value=15,
            value=int(st.session_state["contamination_rate"] * 100)
        )
        if new_contam / 100.0 != st.session_state["contamination_rate"]:
            st.session_state["contamination_rate"] = new_contam / 100.0
            st.rerun()

    outliers_df = clean_df[clean_df["Anomaly_Flag"]].sort_values("Anomaly_Score", ascending=False)

    with ctrl2:
        st.markdown(f"""
        <div class="kpi-box" style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div class="kpi-kicker">Flagged Operational Outliers</div>
                <div class="kpi-val" style="color:#F43F5E;">{len(outliers_df)} / {len(clean_df)} Records ({len(outliers_df)/len(clean_df)*100:.1f}%)</div>
            </div>
            <div class="kpi-sub">Scored across all {len(num_cols)} standardized dimensions</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    f_left, f_right = st.columns([1.15, 1])

    with f_left:
        st.markdown('<div class="panel-card"><div class="panel-header">Anomaly Score Distribution & Cutoff Threshold</div>', unsafe_allow_html=True)
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=clean_df[~clean_df["Anomaly_Flag"]]["Anomaly_Score"],
            name="Nominal Operations",
            marker_color="#38BDF8",
            opacity=0.75,
            nbinsx=30
        ))
        fig_hist.add_trace(go.Histogram(
            x=outliers_df["Anomaly_Score"],
            name="Flagged Anomalies",
            marker_color="#F43F5E",
            opacity=0.9,
            nbinsx=15
        ))
        fig_hist.update_layout(
            height=330,
            barmode="overlay",
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#06080B",
            legend=dict(orientation="h", y=1.1, x=0),
            xaxis=dict(title="Isolation Forest Anomaly Score", gridcolor="#1E293B"),
            yaxis=dict(title="Record Count", gridcolor="#1E293B")
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with f_right:
        st.markdown('<div class="panel-card"><div class="panel-header">Single-Record Root-Cause Z-Score Attribution</div>', unsafe_allow_html=True)
        if len(outliers_df) > 0:
            selected_outlier = st.selectbox("Select Flagged Entity ID for Root-Cause Breakdown", options=outliers_df[id_col].tolist())
            row_idx = clean_df[clean_df[id_col] == selected_outlier].index[0]
            z_vals = ml_res["z_matrix"][row_idx]
            bar_cols = ["#F43F5E" if abs(v) >= 2.0 else "#38BDF8" for v in z_vals]

            fig_rc = go.Figure(go.Bar(
                x=z_vals,
                y=num_cols,
                orientation="h",
                marker_color=bar_cols,
                hovertemplate="<b>%{y}</b><br>Deviation: %{x:+.2f}σ<extra></extra>"
            ))
            fig_rc.update_layout(
                height=265,
                margin=dict(l=10, r=10, t=5, b=10),
                paper_bgcolor="#0B0F17",
                plot_bgcolor="#06080B",
                xaxis=dict(title="Standard Deviations from Global Mean (σ)", gridcolor="#1E293B", zerolinecolor="#64748B"),
                yaxis=dict(showgrid=False, tickfont=dict(family="IBM Plex Mono", size=10))
            )
            st.plotly_chart(fig_rc, use_container_width=True)
        else:
            st.info("No anomalies flagged at current sensitivity threshold.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel-card"><div class="panel-header">Prioritized Anomaly Forensics Log</div>', unsafe_allow_html=True)
    st.dataframe(outliers_df[[id_col, "Cluster", "Anomaly_Score"] + num_cols].round(2), use_container_width=True, hide_index=True)
    st.download_button(
        label="EXPORT FLAGGED ANOMALIES (CSV)",
        data=outliers_df.to_csv(index=False).encode("utf-8"),
        file_name="anomaly_forensics_report.csv",
        mime="text/csv"
    )
    st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 05: PREDICTIVE REGRESSOR & WHAT-IF SIMULATOR
# ==============================================================================
elif active_page == "05 // PREDICTIVE SIMULATOR":
    target_col = st.selectbox("Select Target Metric to Model & Simulate", options=num_cols, index=num_cols.index(y_col))
    feature_cols = [c for c in num_cols if c != target_col]

    X_reg = clean_df[feature_cols].values
    y_reg = clean_df[target_col].values
    X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_te)

    r2 = r2_score(y_te, y_pred)
    mae = mean_absolute_error(y_te, y_pred)

    # Fit on full dataset for simulator
    rf.fit(X_reg, y_reg)

    m1, m2, m3 = st.columns(3)
    m1.markdown(f'<div class="kpi-box"><div class="kpi-kicker">Validation R&sup2; Score</div><div class="kpi-val" style="color:#34D399;">{r2:.3f}</div><div class="kpi-sub">Variance explained on 20% holdout</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="kpi-box"><div class="kpi-kicker">Mean Absolute Error (MAE)</div><div class="kpi-val">{mae:,.2f}</div><div class="kpi-sub">In units of {target_col}</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="kpi-box"><div class="kpi-kicker">Ensemble Architecture</div><div class="kpi-val">150 Trees</div><div class="kpi-sub">Random Forest Regressor (Depth 8)</div></div>', unsafe_allow_html=True)

    st.write("")
    s_left, s_right = st.columns([1.1, 1])

    with s_left:
        st.markdown('<div class="panel-card"><div class="panel-header">Interactive What-If Scenario Simulator</div>', unsafe_allow_html=True)
        sim_inputs = []
        for f_col in feature_cols:
            c_min = float(clean_df[f_col].min())
            c_max = float(clean_df[f_col].max())
            c_med = float(clean_df[f_col].median())
            if c_max - c_min < 1e-6:
                sim_inputs.append(c_med)
            else:
                val = st.slider(
                    f"{f_col}",
                    min_value=round(c_min, 2),
                    max_value=round(c_max, 2),
                    value=round(c_med, 2)
                )
                sim_inputs.append(val)

        input_arr = np.array([sim_inputs])
        tree_preds = np.array([tree.predict(input_arr)[0] for tree in rf.estimators_])
        pred_mean = float(np.mean(tree_preds))
        pred_std = float(np.std(tree_preds))

        st.markdown(f"""
        <div class="kpi-box" style="border-color:#38BDF8; margin-top:0.5rem;">
            <div class="kpi-kicker">Simulated Predicted {target_col}</div>
            <div class="kpi-val" style="color:#38BDF8; font-size:1.85rem;">{pred_mean:,.2f}</div>
            <div class="kpi-sub">Ensemble 90% Interval: [{pred_mean - 1.64*pred_std:,.2f} &mdash; {pred_mean + 1.64*pred_std:,.2f}]</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with s_right:
        st.markdown('<div class="panel-card"><div class="panel-header">Feature Predictive Importance (%)</div>', unsafe_allow_html=True)
        imp_df = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": (rf.feature_importances_ * 100).round(2)
        }).sort_values("Importance", ascending=True)

        fig_imp = go.Figure(go.Bar(
            x=imp_df["Importance"],
            y=imp_df["Feature"],
            orientation="h",
            marker_color="#38BDF8",
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.1f}%<extra></extra>"
        ))
        fig_imp.update_layout(
            height=240,
            margin=dict(l=10, r=10, t=5, b=10),
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#06080B",
            xaxis=dict(gridcolor="#1E293B", ticksuffix="%"),
            yaxis=dict(showgrid=False, tickfont=dict(family="IBM Plex Mono", size=10))
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown('<div class="panel-header">Holdout Actual vs. Predicted Fit</div>', unsafe_allow_html=True)
        fig_fit = go.Figure()
        fig_fit.add_trace(go.Scatter(
            x=y_te, y=y_pred, mode="markers",
            marker=dict(color="#34D399", size=6, opacity=0.75),
            name="Test Records"
        ))
        min_v, max_v = float(min(y_te.min(), y_pred.min())), float(max(y_te.max(), y_pred.max()))
        fig_fit.add_trace(go.Scatter(
            x=[min_v, max_v], y=[min_v, max_v],
            mode="lines", line=dict(color="#64748B", dash="dash"),
            name="Ideal Fit"
        ))
        fig_fit.update_layout(
            height=230,
            margin=dict(l=10, r=10, t=5, b=10),
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#06080B",
            showlegend=False,
            xaxis=dict(title="Actual", gridcolor="#1E293B"),
            yaxis=dict(title="Predicted", gridcolor="#1E293B")
        )
        st.plotly_chart(fig_fit, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 06: DATA SCHEMA, HEALTH AUDIT & ENRICHED EXPORT
# ==============================================================================
elif active_page == "06 // DATA SCHEMA & AUDIT":
    st.markdown('<div class="panel-card"><div class="panel-header">Automated Schema & Statistical Health Audit</div>', unsafe_allow_html=True)
    audit_rows = []
    for col in raw_df.columns:
        s = raw_df[col]
        null_pct = round(float(s.isna().mean() * 100), 2)
        if pd.api.types.is_numeric_dtype(s):
            clean_s = s.dropna()
            q1, q3 = clean_s.quantile(0.25), clean_s.quantile(0.75)
            iqr = q3 - q1
            iqr_outliers = int(((clean_s < (q1 - 1.5 * iqr)) | (clean_s > (q3 + 1.5 * iqr))).sum())
            audit_rows.append({
                "Column": col,
                "Dtype": str(s.dtype),
                "Missing_Pct": null_pct,
                "Mean": round(float(clean_s.mean()), 2),
                "Std_Dev": round(float(clean_s.std()), 2),
                "Skewness": round(float(clean_s.skew()), 2),
                "IQR_Outliers": iqr_outliers
            })
        else:
            audit_rows.append({
                "Column": col,
                "Dtype": str(s.dtype),
                "Missing_Pct": null_pct,
                "Mean": None,
                "Std_Dev": None,
                "Skewness": None,
                "IQR_Outliers": int(s.nunique())
            })
    st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel-card"><div class="panel-header">Enriched Dataset Explorer (With Cluster & Anomaly Labels)</div>', unsafe_allow_html=True)
    f_col1, f_col2 = st.columns([1, 1])
    with f_col1:
        sel_clusters = st.multiselect("Filter by Cluster", options=sorted(clean_df["Cluster"].unique()), default=sorted(clean_df["Cluster"].unique()))
    with f_col2:
        only_anom = st.checkbox("Show Flagged Anomalies Only", value=False)

    view_df = clean_df[clean_df["Cluster"].isin(sel_clusters)]
    if only_anom:
        view_df = view_df[view_df["Anomaly_Flag"]]

    st.dataframe(view_df.round(3), use_container_width=True, hide_index=True)
    st.download_button(
        label="EXPORT ENRICHED TELEMETRY DATASET (CSV)",
        data=view_df.to_csv(index=False).encode("utf-8"),
        file_name="spatial_os_enriched_dataset.csv",
        mime="text/csv"
    )
    st.markdown('</div>', unsafe_allow_html=True)