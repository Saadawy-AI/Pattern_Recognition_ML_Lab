
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import base64
import json
import os
import time

# Keep native numerical libraries within the small shared CPU budget on Community Cloud.
for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_thread_env] = "1"

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_validation import validate_feature_frame
from src.data_cleaning import clean_feature_frame
from src.benchmark_metrics import load_benchmark_metrics, metrics_fingerprint
from dashboard.benchmark_views import (
    render_algorithm_workbench,
    render_cross_algorithm_benchmark,
    render_overview_benchmark_brief,
)

ARTIFACTS = ROOT / "artifacts"
METRICS_DIR = ARTIFACTS / "metrics"
MODELS_DIR = ARTIFACTS / "models"
DATA_CACHE = Path(os.environ.get("FORESTIQ_CACHE_DIR", Path.home() / ".cache" / "forestiq"))

st.set_page_config(page_title="ForestIQ | Pattern Recognition Lab", page_icon="🌲", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--pine:#173f35;--forest:#246b52;--leaf:#3f8f68;--mint:#dcefe4;--gold:#d5a84f;--ink:#1d3029;--muted:#718078;--line:#e3ebe5;--paper:#ffffff}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 8% 0%,#edf5ed 0%,transparent 38%),linear-gradient(145deg,#f5f7f1 0%,#f8faf7 55%,#edf3ec 100%);color:var(--ink)}
.block-container{padding-top:1.45rem;padding-bottom:2.8rem;max-width:1500px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#142f29 0%,#1c4939 58%,#245a43 100%)}
[data-testid="stSidebar"] *{color:#edf7ef!important}
[data-testid="stSidebar"] hr{border-color:#426a55}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:5px 8px;border-radius:9px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(220,239,228,.12)}
[data-testid="stMetric"]{background:var(--paper);border:1px solid var(--line);padding:18px 19px;border-radius:17px;box-shadow:0 8px 25px rgba(30,65,46,.06)}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-weight:600}
[data-testid="stMetricValue"]{color:var(--pine)!important;font-family:'Space Grotesk',sans-serif}
.stButton>button,.stDownloadButton>button{border:0;border-radius:11px;font-weight:700;background:linear-gradient(105deg,#246b52,#3f8f68);color:white;padding:.58rem 1.1rem;box-shadow:0 5px 14px rgba(36,107,82,.17)}
.stButton>button:hover,.stDownloadButton>button:hover{color:white;border:0;filter:brightness(1.07);box-shadow:0 7px 18px rgba(36,107,82,.23)}
.stButton>button:focus,.stDownloadButton>button:focus{outline:2px solid #d5a84f}
div[data-testid="stFileUploader"]{background:#fff;border:1px dashed #a9c5b1;border-radius:15px;padding:12px}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:var(--pine)}
.hero{padding:32px 36px;border-radius:24px;color:white;background:linear-gradient(112deg,#173f35 0%,#246b52 58%,#58936b 100%);box-shadow:0 17px 42px rgba(23,63,53,.18);margin:0 0 23px 0;border:1px solid rgba(255,255,255,.12)}
.hero h1{color:#fff!important;font-size:2.3rem;margin:0;letter-spacing:-1px}
.hero p{color:#e0eee4;font-size:1rem;margin:.6rem 0 0 0;max-width:760px;line-height:1.65}
.eyebrow{color:#f0d28d;text-transform:uppercase;letter-spacing:2px;font-size:.72rem;font-weight:800;margin-bottom:10px}
.kicker{color:#347b58;font-size:.75rem;font-weight:800;text-transform:uppercase;letter-spacing:1.7px;margin-bottom:4px}
.panel{background:var(--paper);border:1px solid var(--line);border-radius:18px;padding:20px 22px;box-shadow:0 8px 25px rgba(30,65,46,.045)}
.panel h3{margin-top:0;color:var(--pine)}
.quick-card{height:100%;background:#fff;border:1px solid var(--line);border-radius:16px;padding:17px 19px;box-shadow:0 7px 22px rgba(30,65,46,.04)}
.quick-card h4{margin:0 0 7px;color:var(--pine);font-size:1rem}
.quick-card p{margin:0;color:var(--muted);font-size:.86rem;line-height:1.55}
.muted{color:var(--muted);font-size:.88rem}
.pill{display:inline-block;padding:6px 11px;border-radius:30px;background:#e3f1e5;color:#205c43;font-size:.75rem;font-weight:800;margin-right:6px;border:1px solid #cfe5d3}
.algo-hero{padding:24px 28px;border-radius:20px;background:linear-gradient(115deg,#153d34,#236c52 65%,#4d8b68);color:#f4fbf5;margin:10px 0 20px;box-shadow:0 12px 32px rgba(23,63,53,.14)}
.algo-hero h2{color:#fff!important;margin:12px 0 5px;font-size:1.75rem}
.algo-hero p{color:#e0eee4;margin:0 0 12px;line-height:1.6}
.algo-tag{display:inline-block;margin:0 7px 5px 0;padding:5px 10px;border-radius:20px;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.2);font-size:.73rem;font-weight:700;color:#f4fbf5}
.algo-selected{color:#f5e2b4;font-size:.92rem;margin-top:10px}
.stAlert{border-radius:13px}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False, ttl="12h", max_entries=1)
def load_forest_dataset():
    # Lightweight deterministic data keeps UI smoke tests offline and reproducible.
    if os.environ.get("FORESTIQ_SMOKE_TEST") == "1":
        bundle = load_bundle(str(MODELS_DIR / "decision_tree.joblib"))
        feature_names = bundle["feature_names"]
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(rng.normal(size=(512, len(feature_names))), columns=feature_names)
        for name in feature_names:
            if name.startswith(("Wilderness_Area_", "Soil_Type_")):
                frame[name] = rng.integers(0, 2, size=len(frame))
        elevation = rng.integers(1800, 4000, size=len(frame))
        if "Elevation" in frame.columns:
            frame["Elevation"] = elevation
        else:
            frame.insert(0, "Elevation", elevation)
        frame["Cover_Type"] = rng.integers(1, 8, size=len(frame))
        return frame

    from sklearn.datasets import fetch_covtype

    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    # A short retry handles two local Streamlit workers starting the first download together.
    for attempt in range(3):
        try:
            bunch = fetch_covtype(data_home=str(DATA_CACHE), download_if_missing=True, as_frame=True)
            break
        except FileExistsError:
            if attempt == 2:
                raise
            time.sleep(1)
    # Float32 halves the resident memory of the 581k x 54 feature matrix.
    frame = bunch.data.astype(np.float32, copy=True)
    frame["Cover_Type"] = bunch.target.astype(np.int8, copy=False)
    return frame

@st.cache_data(show_spinner=False, ttl="10m", max_entries=1)
def load_metrics(cache_token):
    # Cache invalidates automatically whenever a metric file is added or updated.
    return load_benchmark_metrics(METRICS_DIR)

@st.cache_resource(show_spinner=False, max_entries=7)
def load_bundle(path):
    # Convert legacy sklearn pickle metadata once, cache the verified runtime copy,
    # and refuse conversion if a deterministic prediction changes.
    from src.artifact_compat import load_compatible_artifact

    return load_compatible_artifact(path, DATA_CACHE / "compatible_models")

def section(kicker, title, subtitle=""):
    st.markdown(f"<div class='kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f"<p class='muted'>{subtitle}</p>", unsafe_allow_html=True)

def chart_style(fig, height=380):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans",color="#334155"), margin=dict(l=15,r=15,t=55,b=20),
        legend_title_text="", xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#edf1f7"))
    return fig

def render_svg_image(filename: str, alt: str) -> None:
    """Render a repository SVG as a responsive, self-contained image."""
    image_path = ROOT / "assets" / filename
    if not image_path.is_file():
        st.caption(f"Illustration unavailable: {filename}")
        return
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    st.markdown(
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="{alt}" '
        'style="display:block;width:100%;height:auto;border-radius:18px;">',
        unsafe_allow_html=True,
    )


def task_metrics(task):
    if metrics.empty or "task" not in metrics:
        return pd.DataFrame()
    return metrics[metrics["task"].astype(str).str.lower()==task].copy()

@st.fragment(run_every="30s")
def render_live_stream_fragment(model, stream_frame, batch_size, signature):
    """Auto-refreshing, replayable stream simulation bounded to a rolling window."""
    from src.streaming import score_stream_batch, append_stream_history
    if st.session_state.get("forestiq_stream_signature") != signature:
        st.session_state["forestiq_stream_signature"] = signature
        st.session_state["forestiq_stream_active"] = False
        st.session_state["forestiq_stream_cursor"] = 0
        st.session_state["forestiq_stream_cycle"] = 0
        st.session_state["forestiq_stream_sequence"] = 1
        st.session_state["forestiq_stream_history"] = pd.DataFrame()

    start_col, pause_col, reset_col = st.columns(3)
    if start_col.button("▶ Start stream", key="forestiq_stream_start"):
        st.session_state["forestiq_stream_active"] = True
    if pause_col.button("Ⅱ Pause stream", key="forestiq_stream_pause"):
        st.session_state["forestiq_stream_active"] = False
    if reset_col.button("↺ Reset stream", key="forestiq_stream_reset"):
        st.session_state["forestiq_stream_cursor"] = 0
        st.session_state["forestiq_stream_cycle"] = 0
        st.session_state["forestiq_stream_sequence"] = 1
        st.session_state["forestiq_stream_history"] = pd.DataFrame()

    if st.session_state.get("forestiq_stream_active", False):
        cursor = int(st.session_state.get("forestiq_stream_cursor", 0))
        cycle = int(st.session_state.get("forestiq_stream_cycle", 0))
        if cursor >= len(stream_frame):
            cursor = 0
            cycle += 1
            st.session_state["forestiq_stream_cycle"] = cycle
        batch = stream_frame.iloc[cursor:cursor + batch_size]
        sequence_start = int(st.session_state.get("forestiq_stream_sequence", 1))
        scored = score_stream_batch(model, batch, sequence_start=sequence_start)
        st.session_state["forestiq_stream_history"] = append_stream_history(
            st.session_state.get("forestiq_stream_history"), scored, max_rows=200
        )
        st.session_state["forestiq_stream_cursor"] = cursor + len(batch)
        st.session_state["forestiq_stream_sequence"] = int(st.session_state.get("forestiq_stream_sequence", 1)) + len(batch)

    history = st.session_state.get("forestiq_stream_history", pd.DataFrame())
    active = st.session_state.get("forestiq_stream_active", False)
    a, b, c = st.columns(3)
    a.metric("Stream status", "RUNNING" if active else "PAUSED")
    b.metric("Rows scored", f"{len(history):,}" if history is not None else "0")
    c.metric("Playback cycle", int(st.session_state.get("forestiq_stream_cycle", 0)) + 1)
    if history is not None and not history.empty:
        distribution = history["prediction"].value_counts().rename_axis("Prediction").reset_index(name="Rows")
        chart = px.bar(distribution, x="Prediction", y="Rows", color="Prediction", title="Prediction distribution · rolling window")
        st.plotly_chart(chart_style(chart, 300), use_container_width=True)
        st.dataframe(history.iloc[::-1].head(30), use_container_width=True)
        st.download_button("⬇ Download recent stream window", history.to_csv(index=False), "forest_live_stream_window.csv", "text/csv")
    else:
        st.info("Press Start stream. A new prediction window will be processed automatically every ten seconds.")


metrics, metrics_source = load_metrics(metrics_fingerprint(METRICS_DIR))
if not metrics.empty:
    metrics.columns = [str(c).strip() for c in metrics.columns]

def _activate_primary_view() -> None:
    st.session_state["forestiq_active_navigation"] = "primary"


def _activate_advanced_view() -> None:
    st.session_state["forestiq_active_navigation"] = "advanced"


PRIMARY_PAGES = ["Overview", "Algorithm Results", "All Algorithms Comparison"]
ADVANCED_PAGES = [
    "Dataset Explorer", "Data Quality Studio", "Model Arena", "Model Advisor",
    "Explainability & Importance", "Anomaly Detection", "Algorithm Guide",
    "Prediction Studio", "Live Prediction Stream", "Clustering Studio",
    "Experiment Monitor", "Performance Lab", "Model Monitoring",
]
ADVANCED_PLACEHOLDER = "Choose an advanced tool…"

with st.sidebar:
    st.markdown("<div style='font-family:Space Grotesk;font-size:1.45rem;font-weight:800'>🌲 Forest<span style='color:#5eead4'>IQ</span></div>", unsafe_allow_html=True)
    st.caption("PATTERN RECOGNITION LAB")
    st.markdown("---")
    st.markdown("**MAIN DASHBOARDS**")
    primary_page = st.radio(
        "MAIN DASHBOARDS",
        PRIMARY_PAGES,
        label_visibility="collapsed",
        key="forestiq_primary_page",
        on_change=_activate_primary_view,
    )
    st.markdown("---")
    st.markdown("**ADVANCED TOOLS**")
    advanced_page = st.selectbox(
        "ADVANCED TOOLS",
        [ADVANCED_PLACEHOLDER, *ADVANCED_PAGES],
        label_visibility="collapsed",
        key="forestiq_advanced_page",
        on_change=_activate_advanced_view,
    )
    active_navigation = st.session_state.get("forestiq_active_navigation", "primary")
    page = advanced_page if active_navigation == "advanced" and advanced_page != ADVANCED_PLACEHOLDER else primary_page
    st.markdown("---")
    st.markdown("**DATASET**")
    st.caption("UCI Forest CoverType · Auto-loaded")
    st.caption("581,012 rows · 54 predictors · 7 classes")
    st.caption("Manual, CSV and replayable live-stream inputs supported")
    count = len(list(MODELS_DIR.glob("*.joblib"))) if MODELS_DIR.exists() else 0
    st.markdown("---")
    st.caption(f"🧠 {count}/7 trained model artifacts")
    st.caption("ForestIQ · Interactive ML workspace")

if not metrics.empty and metrics_source != "current consolidated notebook export":
    st.info(
        f"Displaying {metrics_source}. Run the full "
        "notebooks/00_Run_All_Notebooks_Colab.ipynb workflow to refresh "
        "the consolidated benchmark metrics."
    )

if (
    "execution_mode" in metrics.columns
    and metrics["execution_mode"].astype(str).eq("provisional_artifact_repair_refit").any()
):
    st.warning(
        "The Logistic Regression artifact was repaired with a 40,000-row refit. "
        "Its selected parameters came from smoke-mode validation; its CV/tuning fields "
        "are intentionally blank. Run the full notebook 03 search before using this row "
        "as a final benchmark result."
    )

if page == "Overview":
    hero_copy, hero_art = st.columns([1.15, 0.85], vertical_alignment="center")
    with hero_copy:
        st.markdown("""
        <div class="hero">
          <div class="eyebrow">PATTERN RECOGNITION · MACHINE LEARNING</div>
          <h1>ForestIQ</h1>
          <p>Understand forest terrain data, compare machine-learning models, and explore predictions — all in one clear workspace.</p>
          <div style="margin-top:17px"><span class="pill">Explore</span><span class="pill">Compare</span><span class="pill">Predict</span></div>
        </div>""", unsafe_allow_html=True)
    with hero_art:
        render_svg_image("forestiq-hero.svg", "Forest landscape and data illustration")

    a, b, c, d = st.columns(4)
    a.metric("Dataset records", "581,012")
    b.metric("Input features", "54")
    c.metric("Forest-cover classes", "7")
    d.metric("Algorithm studies", "7")

    st.markdown("### Start here")
    quick = st.columns(3)
    cards = [
        ("01 · Explore", "Understand the dataset, feature distributions, and data quality."),
        ("02 · Compare", "Review model scores and settings using task-appropriate metrics."),
        ("03 · Predict", "Try a single observation or upload a CSV to generate predictions."),
    ]
    for column, (title, description) in zip(quick, cards):
        column.markdown(
            f'<div class="quick-card"><h4>{title}</h4><p>{description}</p></div>',
            unsafe_allow_html=True,
        )

    with st.expander("How the project works", expanded=False):
        st.markdown("The workflow moves from raw terrain observations to evaluated models and predictions.")
        render_svg_image("forestiq-workflow.svg", "Five-step ForestIQ data and machine-learning workflow")
        st.markdown("### Three different machine-learning tasks")
        render_svg_image("forestiq-learning-tasks.svg", "Regression, classification and clustering explained")

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("""<div class="panel"><h3>What the models do</h3>
        <p><b>Regression</b> estimates a numeric value: terrain elevation in metres.</p>
        <p><b>Classification</b> predicts one of seven forest-cover categories.</p>
        <p><b>Clustering</b> groups similar terrain observations without using cover labels.</p>
        <p class="muted">The benchmark uses the UCI Forest CoverType dataset. Model comparisons use the project's saved evaluation results.</p></div>""", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='panel'><h3>Benchmark highlights</h3></div>", unsafe_allow_html=True)
        overview_classification = task_metrics("classification")
        overview_regression = task_metrics("regression")
        if {"algorithm", "f1_macro", "accuracy"}.issubset(overview_classification.columns):
            ranked = overview_classification.assign(
                _f1=pd.to_numeric(overview_classification["f1_macro"], errors="coerce")
            ).dropna(subset=["_f1"])
            if not ranked.empty:
                best_classifier = ranked.sort_values("_f1", ascending=False).iloc[0]
                st.metric("Top classifier · Macro F1", str(best_classifier["algorithm"]))
                st.metric(
                    "Accuracy · Macro F1",
                    f"{float(best_classifier['accuracy']):.1%} · {float(best_classifier['f1_macro']):.1%}",
                )
            else:
                st.caption("Classification scores are not available in the current export.")
        else:
            st.caption("Classification scores are not available in the current export.")
        if {"R2", "RMSE"}.issubset(overview_regression.columns):
            regression_scores = overview_regression.assign(
                _rmse=pd.to_numeric(overview_regression["RMSE"], errors="coerce")
            ).dropna(subset=["_rmse"])
            if not regression_scores.empty:
                best_regression = regression_scores.sort_values("_rmse").iloc[0]
                st.metric("Regression R²", f"{float(best_regression['R2']):.3f}")
            else:
                st.caption("Regression scores are not available in the current export.")
        else:
            st.caption("Regression scores are not available in the current export.")

    cls = task_metrics("classification")
    chart_metrics = [name for name in ("accuracy", "balanced_accuracy", "f1_macro") if name in cls.columns]
    if not cls.empty and chart_metrics:
        chart_data = cls[["algorithm", *chart_metrics]].copy()
        chart_data[chart_metrics] = chart_data[chart_metrics].apply(pd.to_numeric, errors="coerce")
        chart_data = chart_data.melt("algorithm", var_name="Metric", value_name="Score").dropna()
        chart_data["Metric"] = chart_data["Metric"].map({
            "accuracy": "Accuracy",
            "balanced_accuracy": "Balanced accuracy",
            "f1_macro": "Macro F1",
        })
        fig = px.bar(
            chart_data,
            x="Score",
            y="algorithm",
            color="Metric",
            barmode="group",
            orientation="h",
            range_x=[0, 1],
            title="Classification results · higher is better",
            color_discrete_sequence=["#8ab99a", "#d5a84f", "#246b52"],
        )
        fig.update_layout(xaxis_tickformat=".0%")
        st.plotly_chart(chart_style(fig, 390), use_container_width=True)
        st.caption("Accuracy measures overall correctness. Balanced accuracy and Macro F1 give each class more equal importance.")
    else:
        st.info("Classification comparison charts will appear when valid benchmark metrics are available.")

    st.info("Regression, classification, and clustering answer different questions. Their scores should not be ranked on one shared scale.")
    render_overview_benchmark_brief(metrics, METRICS_DIR)

elif page == "All Algorithms Comparison":
    render_cross_algorithm_benchmark(metrics, METRICS_DIR)

elif page == "Algorithm Results":
    render_algorithm_workbench(metrics, METRICS_DIR)


elif page == "Dataset Explorer":
    section("DATA WORKSPACE","Dataset Explorer","The Forest CoverType dataset loads automatically. No upload is needed.")
    try:
        with st.spinner("Loading Forest CoverType dataset. First use downloads and caches the official data..."):
            df=load_forest_dataset()
        a,b,c,d=st.columns(4)
        a.metric("Observations",f"{len(df):,}")
        b.metric("Columns",f"{len(df.columns):,}")
        c.metric("Predictors","54")
        d.metric("Missing values",f"{int(df.isna().sum().sum()):,}")
        st.success("Dataset ready · Cached locally for future launches.")
        st.dataframe(df.head(100),use_container_width=True)
        numeric=df.select_dtypes(include=np.number).columns.tolist()
        l,r=st.columns(2)
        with l:
            feature=st.selectbox("Feature distribution",numeric,index=0)
            fig=px.histogram(df.sample(min(30000,len(df)),random_state=42),x=feature,nbins=45,color_discrete_sequence=["#3f8f68"])
            st.plotly_chart(chart_style(fig),use_container_width=True)
        with r:
            defaults=[x for x in ["Elevation","Aspect","Slope","Horizontal_Distance_To_Hydrology","Horizontal_Distance_To_Roadways","Horizontal_Distance_To_Fire_Points","Cover_Type"] if x in numeric]
            chosen=st.multiselect("Correlation features",numeric,default=defaults)
            if len(chosen)>=2:
                corr=df[chosen].sample(min(50000,len(df)),random_state=42).corr()
                fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1)
                st.plotly_chart(chart_style(fig),use_container_width=True)
        counts=df["Cover_Type"].value_counts().sort_index().rename_axis("Cover Type").reset_index(name="Observations")
        fig=px.bar(counts,x="Cover Type",y="Observations",color="Cover Type",text_auto=",",title="Seven forest-cover classes")
        st.plotly_chart(chart_style(fig,330),use_container_width=True)
        st.download_button("⬇ Download dataset CSV",df.to_csv(index=False),"covtype_dataset.csv","text/csv")
    except Exception as e:
        st.error(f"Dataset could not be loaded: {e}")
        st.info("Check internet access for the first download. The downloaded dataset is cached under data/cache.")

elif page == "Model Arena":
    section("PERFORMANCE","Model Arena","Compare models using metrics designed for each learning task.")
    if metrics.empty:
        st.warning("No metrics file found in artifacts/metrics.")
    else:
        label=st.segmented_control("Select task",["Classification","Regression","Clustering"],default="Classification")
        key={"Classification":"classification","Regression":"regression","Clustering":"clustering"}[label]
        view=task_metrics(key)
        if view.empty:
            st.info("No results for this task.")
        elif key=="classification":
            sort=st.selectbox("Rank by",["f1_macro","accuracy","precision_macro","recall_macro","cv_f1_macro"])
            view=view.sort_values(sort,ascending=False)
            best=view.iloc[0]
            a,b,c,d=st.columns(4)
            a.metric("Top model",best["algorithm"])
            b.metric("Accuracy",f"{best['accuracy']:.2%}")
            c.metric("Macro F1",f"{best['f1_macro']:.2%}")
            d.metric("CV Macro F1",f"{best['cv_f1_macro']:.2%}")
            fig=px.bar(view.sort_values(sort),x=sort,y="algorithm",orientation="h",color="algorithm",text=sort,title=f"Classification ranking · {sort}")
            fig.update_traces(texttemplate="%{text:.3f}",textposition="outside")
            st.plotly_chart(chart_style(fig,420),use_container_width=True)
            cols=[x for x in ["algorithm","accuracy","precision_macro","recall_macro","f1_macro","validation_f1_macro","cv_f1_macro","train_rows","test_rows"] if x in view]
            st.dataframe(view[cols],use_container_width=True)
        elif key=="regression":
            row=view.iloc[0]
            a,b,c=st.columns(3)
            a.metric("R²",f"{row['R2']:.3f}")
            b.metric("RMSE",f"{row['RMSE']:.2f}")
            c.metric("MAE",f"{row['MAE']:.2f}")
            fig=px.bar(pd.DataFrame({"Metric":["MAE","RMSE"],"Value":[row["MAE"],row["RMSE"]]}),x="Metric",y="Value",color="Metric",text_auto=".2f")
            st.plotly_chart(chart_style(fig,320),use_container_width=True)
            st.dataframe(view,use_container_width=True)
        else:
            row=view.iloc[0]
            a,b,c,d=st.columns(4)
            a.metric("Clusters",int(row["n_clusters"]))
            b.metric("Silhouette",f"{row['silhouette']:.3f}")
            c.metric("Davies–Bouldin",f"{row['davies_bouldin']:.3f}")
            d.metric("Fit time",f"{row['fit_seconds']:.2f}s")
            st.dataframe(view,use_container_width=True)
            st.caption("Silhouette: higher is better. Davies–Bouldin: lower is better. Current metrics are calculated on the clustering training sample.")
        st.download_button("⬇ Export task metrics",view.to_csv(index=False),f"{key}_metrics.csv","text/csv")


elif page == "Model Advisor":
    from src.model_advisor import rank_classification_models
    section("DECISION SUPPORT", "Model Advisor", "Automatically rank trained classifiers using the benchmark's recorded validation, cross-validation and held-out metrics.")
    if metrics.empty:
        st.warning("No benchmark metrics are available. Run the Colab controller and add the generated metrics first.")
    else:
        objective = st.selectbox("What matters most?", ["Balanced performance", "Prioritize minority classes", "Prioritize overall accuracy"])
        ranking = rank_classification_models(metrics, objective=objective)
        if ranking.empty:
            st.info("No classification benchmark rows were found.")
        else:
            best = ranking.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Recommended model", str(best["algorithm"]))
            b.metric("Recommendation score", f"{best['recommendation_score']:.1%}")
            c.metric("Macro F1", f"{float(best.get('f1_macro', float('nan'))):.1%}")
            st.success(f"Recommendation: **{best['algorithm']}** for the selected objective. This is computed from saved benchmark metrics, not from a new training run.")
            chart = px.bar(ranking.sort_values("recommendation_score"), x="recommendation_score", y="algorithm", orientation="h", color="recommendation_score", text="recommendation_score", title=f"Classifier ranking · {objective}", color_continuous_scale=["#dcefe4", "#246b52"])
            chart.update_traces(texttemplate="%{text:.1%}", textposition="outside")
            chart.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%")
            st.plotly_chart(chart_style(chart, 380), use_container_width=True)
            display = [name for name in ["rank", "algorithm", "recommendation_score", "accuracy", "precision_macro", "recall_macro", "f1_macro", "validation_f1_macro", "cv_f1_macro", "train_rows"] if name in ranking.columns]
            st.dataframe(ranking[display], use_container_width=True)
            st.caption("The score is a transparent weighted ranking of existing benchmark metrics. It is not a meta-model and does not guarantee the same ranking on a different dataset.")
            st.download_button("⬇ Download recommendation ranking", ranking.to_csv(index=False), "model_recommendations.csv", "text/csv")

elif page == "Explainability & Importance":
    from sklearn.model_selection import train_test_split
    from src.explainability import permutation_importance_report, shap_local_explanation, local_perturbation_explanation
    section("MODEL TRANSPARENCY", "Explainability & Feature Importance", "Measure global feature importance on labeled evaluation data and explain an individual prediction.")
    model_choices = {
        "Decision Tree": ("decision_tree.joblib", "classification", "Cover_Type"),
        "Logistic Regression": ("logistic_regression.joblib", "classification", "Cover_Type"),
        "Linear SVM": ("svm.joblib", "classification", "Cover_Type"),
        "KNN": ("knn.joblib", "classification", "Cover_Type"),
        "Gaussian Naive Bayes": ("naive_bayes.joblib", "classification", "Cover_Type"),
        "Linear Regression": ("linear_regression.joblib", "regression", "Elevation"),
    }
    available = {name: values for name, values in model_choices.items() if (MODELS_DIR / values[0]).exists()}
    if not available:
        st.error("No model bundles are available.")
    else:
        selected = st.selectbox("Model to explain", list(available), key="explain_model")
        filename, task, target_name = available[selected]
        bundle = load_bundle(str(MODELS_DIR / filename))
        features = bundle["feature_names"]
        try:
            with st.spinner("Preparing a leakage-safe held-out test sample..."):
                dataset = load_forest_dataset()
            # Reproduce the benchmark's deterministic 70/15/15 split using row
            # indices, then draw explanations only from the untouched test pool.
            # This keeps feature-importance evaluation independent of model fitting.
            all_indices = np.arange(len(dataset))
            all_targets = dataset[target_name].to_numpy()
            stratify_all = all_targets if task == "classification" else None
            _, temporary_indices = train_test_split(
                all_indices, test_size=0.30, random_state=42, stratify=stratify_all
            )
            stratify_temporary = all_targets[temporary_indices] if task == "classification" else None
            _, test_indices = train_test_split(
                temporary_indices, test_size=0.50, random_state=42,
                stratify=stratify_temporary,
            )
            stratify_test = all_targets[test_indices] if task == "classification" else None
            if task == "classification":
                # Leave at least one held-out example per class in tiny smoke-test
                # datasets so stratified sampling remains valid.
                minimum_remainder = np.unique(all_targets[test_indices]).size
                sample_size = min(256, max(1, len(test_indices) - minimum_remainder))
            else:
                sample_size = min(256, max(1, len(test_indices) - 1))
            evaluation_indices, _ = train_test_split(
                test_indices, train_size=sample_size, random_state=42,
                stratify=stratify_test,
            )
            evaluation = dataset.iloc[evaluation_indices]
            X_eval = validate_feature_frame(evaluation, features)
            y_eval = evaluation[target_name].astype(int if task == "classification" else float)
            st.caption(f"Evaluation sample: {len(X_eval):,} rows · {len(features)} features · target: {target_name}. Permutation importance uses true target labels.")
            st.subheader("Global feature importance")
            repeats = st.select_slider("Permutation repeats", options=[1, 2, 3], value=2)
            if st.button("Calculate permutation importance", type="primary"):
                with st.spinner("Permuting features and measuring the change in model score..."):
                    importance = permutation_importance_report(bundle["model"], X_eval, y_eval, task=task, n_repeats=int(repeats), random_state=42)
                st.session_state["forestiq_importance"] = importance
                st.session_state["forestiq_importance_model"] = selected
            importance = st.session_state.get("forestiq_importance")
            if importance is not None and st.session_state.get("forestiq_importance_model") == selected:
                top = importance.head(20).sort_values("importance_mean")
                chart = px.bar(top, x="importance_mean", y="feature", orientation="h", error_x="importance_std", title="Top 20 permutation importances", color="importance_mean", color_continuous_scale=["#dcefe4", "#246b52"])
                chart.update_layout(coloraxis_showscale=False)
                st.plotly_chart(chart_style(chart, 520), use_container_width=True)
                st.dataframe(importance, use_container_width=True)
                st.download_button("⬇ Download feature importance", importance.to_csv(index=False), f"{selected.lower().replace(' ', '_')}_feature_importance.csv", "text/csv")

            st.divider()
            st.subheader("Local explanation for one prediction")
            row_index = st.slider("Choose evaluation row", 0, len(X_eval) - 1, 0, key="shap_row")
            row = X_eval.iloc[[row_index]]
            background = X_eval.drop(index=X_eval.index[row_index]).sample(n=min(30, max(1, len(X_eval) - 1)), random_state=7)
            predicted = bundle["model"].predict(row)[0]
            st.metric("Model prediction", str(predicted))
            left, right = st.columns(2)
            with left:
                if st.button("Generate SHAP explanation"):
                    try:
                        with st.spinner("Calculating model-agnostic SHAP values..."):
                            shap_report, predicted_label, target_label = shap_local_explanation(bundle["model"], background, row)
                        st.session_state["forestiq_shap"] = shap_report
                        st.session_state["forestiq_shap_model"] = selected
                        st.session_state["forestiq_shap_target"] = target_label
                        st.success(f"SHAP explanation calculated for {target_label}: {predicted_label}.")
                    except ImportError as exc:
                        st.warning(str(exc))
                    except Exception as exc:
                        st.error(f"SHAP explanation failed: {exc}")
            with right:
                if st.button("Generate quick sensitivity explanation"):
                    sensitivity = local_perturbation_explanation(bundle["model"], background, row)
                    st.session_state["forestiq_sensitivity"] = sensitivity
                    st.session_state["forestiq_sensitivity_model"] = selected

            shap_report = st.session_state.get("forestiq_shap")
            if shap_report is not None and st.session_state.get("forestiq_shap_model") == selected:
                st.caption("SHAP values show feature contributions relative to the selected background sample. For multiclass outputs, the explained output is the predicted class probability.")
                chart = px.bar(shap_report.head(20).sort_values("shap_value"), x="shap_value", y="feature", orientation="h", title="SHAP contribution for the selected prediction", color="shap_value", color_continuous_scale=["#c65b54", "#dcefe4", "#246b52"])
                st.plotly_chart(chart_style(chart, 520), use_container_width=True)
                st.dataframe(shap_report, use_container_width=True)
                st.download_button("⬇ Download SHAP values", shap_report.to_csv(index=False), "local_shap_explanation.csv", "text/csv")

            sensitivity = st.session_state.get("forestiq_sensitivity")
            if sensitivity is not None and st.session_state.get("forestiq_sensitivity_model") == selected:
                st.caption("Sensitivity analysis: each feature is replaced individually with its reference median/mode. This is not an additive explanation and correlated features can affect interpretation.")
                chart = px.bar(sensitivity.head(20).sort_values("score_change_when_replaced"), x="score_change_when_replaced", y="feature", orientation="h", title="Change in model output after replacing one feature")
                st.plotly_chart(chart_style(chart, 500), use_container_width=True)
                st.dataframe(sensitivity, use_container_width=True)
        except Exception as exc:
            st.error(f"Explainability workspace failed: {exc}")

elif page == "Anomaly Detection":
    from src.anomaly_detection import detect_anomalies
    section("UNSUPERVISED QUALITY CHECK", "Anomaly Detection", "Find unusual terrain observations using a reference-trained Isolation Forest.")
    st.caption("The detector is fitted only on the reference population. The uploaded/current batch is scored afterward and is not used to redefine normal behavior.")
    path = MODELS_DIR / "decision_tree.joblib"
    if not path.exists():
        st.error("The model bundle is missing, so the canonical 54-feature schema is unavailable.")
    else:
        feature_names = load_bundle(str(path))["feature_names"]
        contamination = st.slider("Expected anomaly fraction", min_value=0.005, max_value=0.10, value=0.02, step=0.005, format="%.3f")
        source = st.radio("Current batch", ["Built-in demonstration sample", "Upload CSV"], horizontal=True, key="anomaly_source")
        try:
            with st.spinner("Loading the reference terrain population..."):
                data = load_forest_dataset()
            reference_count = min(10000, max(1, int(len(data) * 0.70)))
            reference_source = data.sample(n=reference_count, random_state=42)
            current_pool = data.drop(index=reference_source.index)
            reference = validate_feature_frame(reference_source, feature_names)
            current = None
            if source == "Upload CSV":
                upload = st.file_uploader("Upload a numeric CSV with the 54 model feature columns", type=["csv"], key="anomaly_csv")
                if upload is not None:
                    current, cleaning_audit, cleaning_summary = clean_feature_frame(pd.read_csv(upload), feature_names)
                    st.success(f"Cleaned {len(current):,} candidate observations · {cleaning_summary['cells_imputed']:,} cells imputed · {cleaning_summary['duplicates_removed']:,} duplicates removed.")
                    with st.expander("View automatic cleaning audit"):
                        st.json(cleaning_summary)
                        st.dataframe(cleaning_audit, use_container_width=True)
                else:
                    st.info("Upload a feature CSV to start anomaly detection.")
            else:
                if current_pool.empty:
                    raise ValueError("Not enough rows to create a separate current batch.")
                current = current_pool.sample(n=min(2000, len(current_pool)), random_state=2026)[feature_names].copy()
                st.caption("A disjoint held-out sample is scored against the reference population.")

            if current is not None and st.button("Detect unusual observations", type="primary"):
                with st.spinner("Fitting Isolation Forest on the reference sample and scoring the current batch..."):
                    results, detector = detect_anomalies(reference, current, contamination=float(contamination), random_state=42)
                anomaly_count = int((results["anomaly_label"] == -1).sum())
                a, b, c = st.columns(3)
                a.metric("Rows scored", f"{len(results):,}")
                b.metric("Potential anomalies", f"{anomaly_count:,}")
                c.metric("Anomaly share", f"{anomaly_count / len(results):.1%}")
                counts = results["anomaly_status"].value_counts().rename_axis("Status").reset_index(name="Rows")
                chart = px.bar(counts, x="Status", y="Rows", color="Status", text="Rows", title="Normal vs unusual observations", color_discrete_map={"Normal": "#3f8f68", "Anomaly": "#c65b54"})
                st.plotly_chart(chart_style(chart, 330), use_container_width=True)
                st.subheader("Highest anomaly scores")
                st.dataframe(results.head(100), use_container_width=True)
                st.download_button("⬇ Download anomaly report", results.to_csv(index=False), "forest_anomaly_report.csv", "text/csv")
                st.info("Isolation Forest flags statistical outliers relative to this reference sample. An anomaly is not automatically an incorrect record or a harmful event; review it in context.")
        except Exception as exc:
            st.error(f"Anomaly detection failed: {exc}")

elif page == "Algorithm Guide":
    section("LEARN THE MODELS","Algorithm Guide","A concise guide to the seven algorithms used in the experiments.")
    guide={
      "Linear Regression Family":("Regression","Compares OLS, Ridge, Lasso, Elastic Net and SGD linear models for Elevation prediction.","MAE · RMSE · R²","Linear Regression"),
      "Logistic Regression":("Classification","Compares multinomial LBFGS/L2, SAGA/Elastic Net and SGD log-loss classifiers.","Accuracy · Macro F1","Logistic Regression"),
      "SVM Family":("Classification","Compares LinearSVC, SGD hinge, exact RBF SVC and an approximate Nystroem-RBF model.","Accuracy · Macro F1","Linear SVM"),
      "KNN":("Classification","Compares Brute, KD Tree and Ball Tree search structures with tuned neighbor count, distance and weighting.","Accuracy · Macro F1","KNN"),
      "Naive Bayes Family":("Classification","Compares Gaussian, Multinomial, Complement and Bernoulli likelihood assumptions.","Accuracy · Macro F1","Gaussian Naive Bayes"),
      "Tree & Boosting Family":("Classification","Compares CART, ExtraTree, Random Forest and Histogram Gradient Boosting with depth, leaf-size, regularization and pruning searches.","Accuracy · Macro F1","Decision Tree"),
      "K-Means Family":("Clustering","Compares KMeans, MiniBatchKMeans and BisectingKMeans using validation silhouette without target labels.","Silhouette · Davies–Bouldin","K-Means")
    }
    for name,(task,desc,ev,metric_name) in guide.items():
        with st.expander(f"{name} · {task}",expanded=name=="Decision Tree"):
            st.write(desc)
            st.caption(f"Evaluation: {ev}")
            if not metrics.empty and "algorithm" in metrics:
                rows=metrics[metrics["algorithm"].astype(str).eq(metric_name)]
                if not rows.empty:
                    st.dataframe(rows,use_container_width=True)

elif page == "Prediction Studio":
    from src.performance import predict_in_batches
    section("INFERENCE WORKSPACE","Prediction Studio","Run batch predictions, upload a CSV, or enter one terrain observation manually.")
    model_map={
      "Elevation · Linear Regression":("linear_regression.joblib","Regression"),
      "Cover Type · Decision Tree":("decision_tree.joblib","Classification"),
      "Cover Type · Logistic Regression":("logistic_regression.joblib","Classification"),
      "Cover Type · Linear SVM":("svm.joblib","Classification"),
      "Cover Type · KNN":("knn.joblib","Classification"),
      "Cover Type · Gaussian Naive Bayes":("naive_bayes.joblib","Classification")
    }
    available={k:(MODELS_DIR/v[0],v[1]) for k,v in model_map.items() if (MODELS_DIR/v[0]).exists()}
    if not available:
        st.error("No trained models found in artifacts/models.")
    else:
        choice=st.selectbox("Choose model",list(available))
        path,task=available[choice]
        bundle=load_bundle(str(path))
        features=bundle["feature_names"]
        with st.expander("Model input features"):
            st.write(f"{len(features)} input features")
            st.code(", ".join(features))

        source=st.radio("Prediction input",["Built-in dataset sample","Upload CSV","Manual single-row form"],horizontal=True,key="prediction_source")
        feature_frame=None
        try:
            if source=="Upload CSV":
                uploaded=st.file_uploader("Upload a CSV containing the model's numeric feature columns",type=["csv"],key="prediction_csv")
                if uploaded is not None:
                    raw=pd.read_csv(uploaded)
                    feature_frame, cleaning_audit, cleaning_summary = clean_feature_frame(raw, features)
                    st.success(f"Cleaned {len(feature_frame):,} rows · {cleaning_summary['cells_imputed']:,} cells imputed · {cleaning_summary['duplicates_removed']:,} duplicates removed.")
                    with st.expander("View automatic cleaning audit"):
                        st.json(cleaning_summary)
                        st.dataframe(cleaning_audit, use_container_width=True)
                    st.dataframe(feature_frame.head(20),use_container_width=True)
                else:
                    st.info("Upload a CSV to enable batch prediction. Extra columns are ignored; missing/invalid values are repaired and reported.")
            elif source=="Manual single-row form":
                manual_key=f"forestiq_manual_prediction_{choice}"
                binary_features=[name for name in features if name.startswith(("Wilderness_Area_","Soil_Type_"))]
                numeric_features=[name for name in features if name not in binary_features]
                defaults={
                    "Aspect":(0.0,360.0,180.0,1.0),
                    "Slope":(0.0,90.0,15.0,1.0),
                    "Horizontal_Distance_To_Hydrology":(0.0,1400.0,200.0,1.0),
                    "Vertical_Distance_To_Hydrology":(-200.0,700.0,0.0,1.0),
                    "Horizontal_Distance_To_Roadways":(0.0,7200.0,1000.0,1.0),
                    "Hillshade_9am":(0.0,255.0,220.0,1.0),
                    "Hillshade_Noon":(0.0,255.0,230.0,1.0),
                    "Hillshade_3pm":(0.0,255.0,140.0,1.0),
                    "Horizontal_Distance_To_Fire_Points":(0.0,7200.0,1500.0,1.0),
                }
                st.markdown("Choose terrain measurements and one wilderness area and soil category.")
                with st.form(f"manual_prediction_form_{choice}"):
                    value_columns=st.columns(3)
                    numeric_values={}
                    for index,name in enumerate(numeric_features):
                        low,high,default,step=defaults.get(name,(0.0,10000.0,0.0,1.0))
                        numeric_values[name]=value_columns[index%3].number_input(name,min_value=low,max_value=high,value=default,step=step,key=f"manual_{choice}_{name}")
                    wilderness=[name for name in binary_features if name.startswith("Wilderness_Area_")]
                    soils=[name for name in binary_features if name.startswith("Soil_Type_")]
                    left,right=st.columns(2)
                    selected_wilderness=left.selectbox("Wilderness area",wilderness,key=f"manual_wilderness_{choice}")
                    selected_soil=right.selectbox("Soil type",soils,key=f"manual_soil_{choice}")
                    submitted=st.form_submit_button("Save manual observation")
                if submitted:
                    values={name:0.0 for name in features}
                    values.update(numeric_values)
                    values[selected_wilderness]=1.0
                    values[selected_soil]=1.0
                    st.session_state[manual_key]=pd.DataFrame([values],columns=features)
                feature_frame=st.session_state.get(manual_key)
                if feature_frame is not None:
                    st.success("Manual observation is ready for inference.")
                    st.dataframe(feature_frame,use_container_width=True)
            else:
                with st.spinner("Loading built-in dataset..."):
                    data=load_forest_dataset()
                max_rows=min(500,len(data))
                size=st.slider("Number of rows to predict",1,max_rows,min(25,max_rows),key="prediction_sample_size")
                seed=st.number_input("Sample seed",0,999999,42,key="prediction_seed")
                feature_frame=data.sample(n=size,random_state=int(seed))[features].copy()
                st.caption("A reproducible sample is selected automatically.")
                st.dataframe(feature_frame.head(20),use_container_width=True)

            if feature_frame is not None and st.button("✨ Generate predictions",type="primary"):
                pred=predict_in_batches(bundle["model"],feature_frame,batch_size=2048)
                result=feature_frame.copy()
                result["prediction"]=pred
                if task=="Classification" and hasattr(bundle["model"],"predict_proba"):
                    try:
                        confidence=[]
                        for start in range(0,len(feature_frame),2048):
                            probabilities=bundle["model"].predict_proba(feature_frame.iloc[start:start+2048])
                            confidence.extend(np.asarray(probabilities).max(axis=1))
                        result["confidence"]=confidence
                    except Exception:
                        pass
                a,b=st.columns(2)
                a.metric("Predictions generated",f"{len(result):,}")
                b.metric("Model task",task)
                st.success("Predictions generated successfully using bounded batches.")
                st.dataframe(result,use_container_width=True)
                st.download_button("⬇ Download predictions",result.to_csv(index=False),"forest_predictions.csv","text/csv")
        except Exception as e:
            st.error(f"Prediction input or inference failed: {e}")

elif page == "Clustering Studio":
    section("UNSUPERVISED LEARNING","Clustering Studio","Assign rows from the built-in dataset or an uploaded feature CSV to the fitted K-Means clusters.")
    path=MODELS_DIR/"kmeans_bundle.joblib"
    if not path.exists():
        st.error("K-Means bundle not found.")
    else:
        bundle=load_bundle(str(path))
        features=bundle["feature_names"]
        st.markdown(f"<div class='panel'><h3>Cluster model ready</h3><p>Clusters: <b>{bundle['model'].n_clusters}</b> · Features: <b>{len(features)}</b></p></div>",unsafe_allow_html=True)
        source=st.radio("Clustering input",["Built-in dataset sample","Upload CSV"],horizontal=True,key="clustering_source")
        try:
            X=None
            if source=="Upload CSV":
                uploaded=st.file_uploader("Upload a CSV containing the required numeric feature columns",type=["csv"],key="clustering_csv")
                if uploaded is not None:
                    raw=pd.read_csv(uploaded)
                    X, cleaning_audit, cleaning_summary = clean_feature_frame(raw, features)
                    st.success(f"Cleaned {len(X):,} rows · {cleaning_summary['cells_imputed']:,} cells imputed · {cleaning_summary['duplicates_removed']:,} duplicates removed.")
                    with st.expander("View automatic cleaning audit"):
                        st.json(cleaning_summary)
                        st.dataframe(cleaning_audit, use_container_width=True)
                    st.dataframe(X.head(20),use_container_width=True)
                else:
                    st.info("Upload a CSV to enable batch cluster assignment. Extra columns are ignored.")
            else:
                with st.spinner("Loading built-in dataset..."):
                    df=load_forest_dataset()
                max_rows=min(10000,len(df))
                min_rows=min(100,max_rows)
                default_rows=min(2000,max_rows)
                size=st.slider("Rows to cluster",min_rows,max_rows,default_rows,step=max(1,min_rows),key="cluster_sample_size")
                seed=st.number_input("Sample seed",0,999999,42,key="cluster_seed")
                X=df.sample(n=size,random_state=int(seed))[features]
                st.dataframe(X.head(20),use_container_width=True)

            if X is not None and st.button("🧩 Assign clusters",type="primary"):
                scaled=bundle["scaler"].transform(X)
                labels=bundle["model"].predict(scaled)
                result=X.copy()
                result["cluster"]=labels
                counts=pd.Series(labels).value_counts().sort_index().rename_axis("Cluster").reset_index(name="Rows")
                a,b=st.columns(2)
                a.metric("Rows assigned",f"{len(result):,}")
                b.metric("Clusters represented",int(pd.Series(labels).nunique()))
                fig=px.bar(counts,x="Cluster",y="Rows",color="Cluster",text="Rows",title="Cluster distribution")
                st.plotly_chart(chart_style(fig,340),use_container_width=True)
                st.dataframe(result.head(100),use_container_width=True)
                st.download_button("⬇ Download cluster assignments",result.to_csv(index=False),"cluster_assignments.csv","text/csv")
        except Exception as e:
            st.error(f"Clustering input or assignment failed: {e}")

elif page == "Model Monitoring":
    from src.monitoring import feature_drift_report, categorical_prediction_drift, numeric_prediction_drift
    section("MODEL HEALTH","Model Monitoring","On-demand feature drift and prediction drift checks between a reference sample and a current batch.")
    monitor_models={
      "Elevation · Linear Regression":("linear_regression.joblib","Regression"),
      "Cover Type · Decision Tree":("decision_tree.joblib","Classification"),
      "Cover Type · Logistic Regression":("logistic_regression.joblib","Classification"),
      "Cover Type · Linear SVM":("svm.joblib","Classification"),
      "Cover Type · KNN":("knn.joblib","Classification"),
      "Cover Type · Gaussian Naive Bayes":("naive_bayes.joblib","Classification")
    }
    available={name:(MODELS_DIR/filename,task) for name,(filename,task) in monitor_models.items() if (MODELS_DIR/filename).exists()}
    if not available:
        st.error("No model artifacts are available for monitoring.")
    else:
        selected=st.selectbox("Model to monitor",list(available),key="monitor_model")
        model_path,task=available[selected]
        bundle=load_bundle(str(model_path))
        features=bundle["feature_names"]
        st.caption("Monitoring is performed on demand. It does not yet run as a scheduled production service or persist historical snapshots.")
        source=st.radio("Current batch source",["Built-in reference dataset sample","Upload current batch CSV"],horizontal=True,key="monitor_source")
        try:
            with st.spinner("Preparing the reference dataset sample..."):
                frame=load_forest_dataset()
            ref_size=min(5000,len(frame))
            reference=frame.sample(n=ref_size,random_state=42)[features].copy()
            current=None
            if source=="Upload current batch CSV":
                uploaded=st.file_uploader("Upload the current numeric feature batch (same schema as the selected model)",type=["csv"],key="monitor_csv")
                if uploaded is not None:
                    current, cleaning_audit, cleaning_summary = clean_feature_frame(pd.read_csv(uploaded), features)
                    st.success(f"Current batch cleaned: {len(current):,} rows · {cleaning_summary['cells_imputed']:,} cells imputed.")
                    with st.expander("View automatic cleaning audit"):
                        st.json(cleaning_summary)
                        st.dataframe(cleaning_audit, use_container_width=True)
                else:
                    st.info("Upload a CSV to calculate drift.")
            else:
                current_size=min(2500,len(frame))
                current=frame.sample(n=current_size,random_state=2026)[features].copy()
                st.caption("A second reproducible sample is used as a demonstration current batch.")

            if current is not None:
                drift=feature_drift_report(reference,current)
                reference_predictions=bundle["model"].predict(reference)
                current_predictions=bundle["model"].predict(current)
                st.subheader("Feature drift")
                high=int((drift["drift_level"]=="High").sum()) if not drift.empty else 0
                moderate=int((drift["drift_level"]=="Moderate").sum()) if not drift.empty else 0
                a,b,c=st.columns(3)
                a.metric("Features checked",len(drift))
                b.metric("Moderate drift",moderate)
                c.metric("High drift",high)
                if not drift.empty:
                    fig=px.bar(drift.head(15).sort_values("psi"),x="psi",y="feature",orientation="h",color="drift_level",
                        title="Top feature PSI scores",color_discrete_map={"Low":"#3f8f68","Moderate":"#d5a84f","High":"#c65b54"})
                    fig.add_vline(x=0.10,line_dash="dash",line_color="#d5a84f")
                    fig.add_vline(x=0.20,line_dash="dash",line_color="#c65b54")
                    st.plotly_chart(chart_style(fig,420),use_container_width=True)
                    st.dataframe(drift,use_container_width=True)
                    st.download_button("⬇ Download feature drift report",drift.to_csv(index=False),"feature_drift_report.csv","text/csv")
                st.subheader("Prediction drift")
                if task=="Classification":
                    psi,prediction_table=categorical_prediction_drift(reference_predictions,current_predictions)
                    status="High" if psi>=0.20 else ("Moderate" if psi>=0.10 else "Low")
                    a,b=st.columns(2)
                    a.metric("Prediction PSI",f"{psi:.4f}")
                    b.metric("Prediction drift level",status)
                    fig=px.bar(prediction_table.melt(id_vars="prediction",var_name="Batch",value_name="Share"),
                        x="prediction",y="Share",color="Batch",barmode="group",title="Predicted class distribution")
                    st.plotly_chart(chart_style(fig,340),use_container_width=True)
                    st.dataframe(prediction_table,use_container_width=True)
                else:
                    output_drift=numeric_prediction_drift(reference_predictions,current_predictions)
                    psi=output_drift["psi"]
                    status="High" if psi>=0.20 else ("Moderate" if psi>=0.10 else "Low")
                    a,b,c=st.columns(3)
                    a.metric("Prediction PSI",f"{psi:.4f}")
                    b.metric("KS statistic",f"{output_drift['ks_statistic']:.4f}")
                    c.metric("Drift level",status)
                st.info("PSI guide: < 0.10 low, 0.10–0.20 moderate, ≥ 0.20 high. These are screening heuristics, not proof of model degradation. Without ground-truth labels, predictive accuracy and concept drift cannot be measured.")
        except Exception as e:
            st.error(f"Monitoring failed: {e}")

elif page == "Experiment Monitor":
    section("REPRODUCIBILITY","Experiment Monitor","Inspect sample sizes, tuning effort, and model execution cost.")
    if metrics.empty:
        st.info("No experiment metrics available.")
    else:
        preferred=["algorithm","task","train_rows","validation_rows","test_rows","test_pool_rows","rows","tuning_seconds","fit_seconds","baseline_fit_seconds","prediction_seconds","cv_f1_macro","cv_rmse","best_params"]
        cols=[x for x in preferred if x in metrics.columns]
        st.dataframe(metrics[cols],use_container_width=True)
        timecols=[x for x in ["tuning_seconds","fit_seconds","baseline_fit_seconds","prediction_seconds"] if x in metrics.columns]
        if timecols:
            tidy=metrics.melt(id_vars=["algorithm"],value_vars=timecols,var_name="Phase",value_name="Seconds").dropna()
            if not tidy.empty:
                fig=px.bar(tidy,x="algorithm",y="Seconds",color="Phase",barmode="group",title="Runtime by model and phase")
                st.plotly_chart(chart_style(fig,420),use_container_width=True)
        st.warning("Classification models used different training sample sizes; test metrics use a stratified 10,000-row slice. K-Means metrics are in-sample on the clustering training sample.")
        if "best_params" in metrics:
            choice=st.selectbox("Inspect tuned parameters",metrics["algorithm"].dropna().tolist())
            row=metrics[metrics["algorithm"]==choice].iloc[0]
            st.code(str(row.get("best_params","Not recorded")),language="json")

elif page == "Data Quality Studio":
    section("DATA PREPARATION", "Data Quality Studio", "Upload a feature table, automatically repair common data issues, inspect the audit trail, and export a clean model-ready CSV.")
    schema_models = {
        "Classification schema": MODELS_DIR / "decision_tree.joblib",
        "Regression schema": MODELS_DIR / "linear_regression.joblib",
        "Clustering schema": MODELS_DIR / "kmeans_bundle.joblib",
    }
    schema_choice = st.selectbox("Feature schema", list(schema_models))
    schema_path = schema_models[schema_choice]
    if not schema_path.exists():
        st.error("The selected model bundle is unavailable.")
    else:
        expected = load_bundle(str(schema_path))["feature_names"]
        remove_duplicates = st.checkbox("Remove exact duplicate feature rows", value=False, help="Disabled by default to preserve legitimate repeated observations.")
        uploaded = st.file_uploader("Upload a CSV for data-quality checks", type=["csv"], key="quality_studio_csv")
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                cleaned, audit, summary = clean_feature_frame(raw, expected, drop_duplicates=remove_duplicates)
                a, b, c, d = st.columns(4)
                a.metric("Input rows", f"{summary['rows_before']:,}")
                b.metric("Clean rows", f"{summary['rows_after']:,}")
                c.metric("Cells imputed", f"{summary['cells_imputed']:,}")
                d.metric("Duplicates removed", f"{summary['duplicates_removed']:,}")
                st.metric("One-hot rows repaired", f"{summary['one_hot_rows_repaired']:,}")
                st.subheader("Per-feature cleaning audit")
                st.dataframe(audit, use_container_width=True)
                st.subheader("Cleaned preview")
                st.dataframe(cleaned.head(100), use_container_width=True)
                left, right = st.columns(2)
                left.download_button("⬇ Download cleaned CSV", cleaned.to_csv(index=False), "forest_cleaned_features.csv", "text/csv")
                right.download_button("⬇ Download cleaning audit", audit.to_csv(index=False), "forest_cleaning_audit.csv", "text/csv")
                st.info("The cleaner uses batch medians/modes and documented fallback values. This is appropriate for model-input preparation, but domain experts should review repairs before treating the output as source-of-truth data.")
            except Exception as exc:
                st.error(f"Data cleaning failed: {exc}")
        else:
            st.info(f"Upload a CSV containing these {len(expected)} required columns. Additional columns are ignored. The cleaner reports every repaired field.")

elif page == "Live Prediction Stream":
    section("CONTINUOUS INFERENCE", "Live Prediction Stream", "Watch new rows arrive in thirty-second windows and get predictions automatically.")
    stream_models = {
        "Cover Type · Decision Tree": "decision_tree.joblib",
        "Cover Type · Logistic Regression": "logistic_regression.joblib",
        "Cover Type · Linear SVM": "svm.joblib",
        "Cover Type · KNN": "knn.joblib",
        "Cover Type · Gaussian Naive Bayes": "naive_bayes.joblib",
        "Elevation · Linear Regression": "linear_regression.joblib",
    }
    stream_available = {name: MODELS_DIR / filename for name, filename in stream_models.items() if (MODELS_DIR / filename).exists()}
    if not stream_available:
        st.error("No trained models are available for streaming inference.")
    else:
        stream_choice = st.selectbox("Streaming model", list(stream_available), key="live_stream_model")
        stream_bundle = load_bundle(str(stream_available[stream_choice]))
        stream_features = stream_bundle["feature_names"]
        source = st.radio("Stream source", ["Built-in dataset playback", "Upload CSV playback"], horizontal=True, key="live_stream_source")
        stream_frame = None
        stream_source_signature = source
        if source == "Upload CSV playback":
            stream_upload = st.file_uploader("Upload CSV rows to replay as a stream", type=["csv"], key="live_stream_upload")
            if stream_upload is not None:
                try:
                    stream_frame, stream_audit, stream_summary = clean_feature_frame(pd.read_csv(stream_upload), stream_features)
                    stream_source_signature = f"{source}|{stream_upload.name}|{stream_upload.size}"
                    st.caption(f"{len(stream_frame):,} cleaned records ready · {stream_summary['cells_imputed']:,} cells imputed.")
                    with st.expander("Stream input cleaning audit"):
                        st.json(stream_summary)
                        st.dataframe(stream_audit, use_container_width=True)
                except Exception as exc:
                    st.error(f"Could not prepare stream input: {exc}")
        else:
            try:
                with st.spinner("Preparing a reproducible stream source..."):
                    stream_data = load_forest_dataset()
                max_stream_rows = min(5000, len(stream_data))
                min_stream_rows = min(100, max_stream_rows)
                default_stream_rows = min(1000, max_stream_rows)
                stream_rows = st.slider(
                    "Rows in stream playback",
                    min_stream_rows,
                    max_stream_rows,
                    default_stream_rows,
                    step=100,
                    key="live_stream_rows",
                )
                stream_seed = st.number_input("Playback seed", 0, 999999, 42, key="live_stream_seed")
                stream_frame = stream_data.sample(n=stream_rows, random_state=int(stream_seed))[stream_features].reset_index(drop=True)
                stream_source_signature = f"{source}|{stream_seed}|{stream_rows}"
            except Exception as exc:
                st.error(f"Could not prepare built-in stream: {exc}")

        if stream_frame is not None and not stream_frame.empty:
            batch_size = st.slider("Rows processed per thirty-second tick", 1, 100, 20, key="live_stream_batch")
            signature = f"{stream_choice}|{stream_source_signature}|{len(stream_frame)}"
            st.caption("This is a low-frequency auto-refreshing playback simulator using the selected dataset/CSV. It demonstrates continuous inference but is not connected to an external Kafka, IoT or production event broker.")
            render_live_stream_fragment(stream_bundle["model"], stream_frame, batch_size, signature)

elif page == "Performance Lab":
    from src.performance import benchmark_model_artifact
    section("RUNTIME EVALUATION", "Performance Lab", "Measure model loading, batch latency, p95 latency, throughput and artifact size on this machine.")
    performance_models = {
        "Decision Tree": "decision_tree.joblib",
        "Logistic Regression": "logistic_regression.joblib",
        "Linear SVM": "svm.joblib",
        "KNN": "knn.joblib",
        "Gaussian Naive Bayes": "naive_bayes.joblib",
        "Linear Regression": "linear_regression.joblib",
    }
    performance_available = {name: MODELS_DIR / filename for name, filename in performance_models.items() if (MODELS_DIR / filename).exists()}
    if performance_available:
        selected_model = st.selectbox("Model to benchmark", list(performance_available), key="performance_model")
        performance_path = performance_available[selected_model]
        performance_bundle = load_bundle(str(performance_path))
        performance_features = performance_bundle["feature_names"]
        try:
            with st.spinner("Preparing deterministic benchmark rows..."):
                performance_data = load_forest_dataset()
            test_rows = min(2048, len(performance_data))
            performance_frame = performance_data.sample(n=test_rows, random_state=42)[performance_features].reset_index(drop=True)
            repeats = st.slider("Repeated timing runs", 2, 5, 3, key="performance_repeats")
            st.caption(f"Benchmark input: {len(performance_frame):,} rows · {len(performance_features)} features · local warm inference.")
            if st.button("Run performance benchmark", type="primary"):
                with st.spinner("Measuring model load and batch inference..."):
                    report, details = benchmark_model_artifact(
                        performance_path, performance_frame,
                        batch_sizes=(1, 32, 128, 512, 1024), repeats=int(repeats),
                        cache_dir=DATA_CACHE / "compatible_models",
                    )
                a, b = st.columns(2)
                a.metric("Artifact size", f"{details['artifact_size_mb']:.2f} MB")
                b.metric("Model load time", f"{details['model_load_ms']:.1f} ms")
                st.subheader("Measured latency and throughput")
                st.dataframe(report, use_container_width=True)
                latency_chart = px.line(report, x="batch_size", y="median_latency_ms", markers=True, title="Median inference latency by batch size")
                st.plotly_chart(chart_style(latency_chart, 320), use_container_width=True)
                throughput_chart = px.line(report, x="batch_size", y="throughput_rows_per_second", markers=True, title="Measured throughput by batch size")
                st.plotly_chart(chart_style(throughput_chart, 320), use_container_width=True)
                st.download_button("⬇ Download benchmark report", report.to_csv(index=False), "forest_performance_benchmark.csv", "text/csv")
                best = report.sort_values("throughput_rows_per_second", ascending=False).iloc[0]
                st.success(f"Highest measured throughput in this run: {best['throughput_rows_per_second']:,.1f} rows/second at batch size {int(best['batch_size']):,}.")
                st.warning("Results depend on the current machine, CPU load, library versions and sample. They are local microbenchmarks, not cloud capacity or SLA guarantees.")
        except Exception as exc:
            st.error(f"Performance benchmark failed: {exc}")
    else:
        st.error("No model artifacts found.")

st.markdown("<div style='text-align:center;color:#94a3b8;font-size:.78rem;padding:26px 0 0'>ForestIQ · Pattern Recognition Lab · UCI Forest CoverType</div>",unsafe_allow_html=True)
