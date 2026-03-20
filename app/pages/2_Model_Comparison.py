"""Model Comparison page — side-by-side metrics, charts, and explanations."""

import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(page_title="Model Comparison", page_icon="📈", layout="wide")
st.title("📈 Model Comparison")


@st.cache_data
def load_metrics():
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path) as f:
        return json.load(f)


metrics = load_metrics()

if metrics is None:
    st.warning("No trained models found. Run `python src/train.py` first to train models.")
    st.stop()

# --- Metrics Table ---
st.header("Performance Metrics")

rows = []
for key, m in metrics.items():
    rows.append({
        "Model": m.get("model_name", key),
        "AUC": m.get("auc", 0),
        "Accuracy": m.get("accuracy", 0),
        "MAE": m.get("mae", 0),
        "RMSE": m.get("rmse", 0),
        "Log Loss": m.get("log_loss", 0),
    })

metrics_df = pd.DataFrame(rows)
st.dataframe(
    metrics_df.style.highlight_max(subset=["AUC", "Accuracy"], color="#c6efce")
    .highlight_min(subset=["MAE", "RMSE", "Log Loss"], color="#c6efce")
    .format({
        "AUC": "{:.4f}",
        "Accuracy": "{:.4f}",
        "MAE": "{:.4f}",
        "RMSE": "{:.4f}",
        "Log Loss": "{:.4f}",
    }),
    use_container_width=True,
)

# --- Bar Charts ---
st.header("Visual Comparison")

metric_choice = st.selectbox(
    "Select metric to compare",
    ["AUC", "Accuracy", "MAE", "RMSE", "Log Loss"],
)

# Color: green for higher-is-better, red for lower-is-better
higher_better = metric_choice in ["AUC", "Accuracy"]
color_scale = "Greens" if higher_better else "Reds_r"

fig_bar = px.bar(
    metrics_df.sort_values(metric_choice, ascending=not higher_better),
    x="Model", y=metric_choice,
    color=metric_choice,
    color_continuous_scale=color_scale,
    text=metric_choice,
)
fig_bar.update_traces(texttemplate="%{text:.4f}", textposition="outside")
fig_bar.update_layout(height=400)
st.plotly_chart(fig_bar, use_container_width=True)

# --- Radar Chart ---
st.header("Multi-Metric Radar")

# Normalize metrics to 0-1 range for radar
radar_metrics = ["AUC", "Accuracy"]
# For error metrics, invert so higher = better
for col in ["MAE", "RMSE", "Log Loss"]:
    metrics_df[f"{col} (inv)"] = 1 - metrics_df[col]
    radar_metrics.append(f"{col} (inv)")

fig_radar = go.Figure()
for _, row in metrics_df.iterrows():
    values = [row[m] for m in radar_metrics]
    values.append(values[0])  # close the polygon
    fig_radar.add_trace(go.Scatterpolar(
        r=values,
        theta=radar_metrics + [radar_metrics[0]],
        fill="toself",
        name=row["Model"],
        opacity=0.6,
    ))
fig_radar.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
    height=500,
)
st.plotly_chart(fig_radar, use_container_width=True)

# --- Training Curves (for neural net models) ---
st.header("Training Curves")

for key, m in metrics.items():
    if "training_history" in m:
        hist = m["training_history"]
        if hist.get("train_loss") and hist.get("val_loss"):
            st.subheader(m.get("model_name", key))
            epochs = list(range(1, len(hist["train_loss"]) + 1))
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=hist["train_loss"], name="Train Loss", mode="lines"
            ))
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=hist["val_loss"], name="Validation Loss", mode="lines"
            ))
            fig_loss.update_layout(
                xaxis_title="Epoch", yaxis_title="Loss (BCE)",
                height=350,
            )
            st.plotly_chart(fig_loss, use_container_width=True)

# --- Model Descriptions ---
st.header("Model Descriptions")

for key, m in metrics.items():
    with st.expander(m.get("model_name", key)):
        st.write(m.get("description", "No description available."))
        st.markdown(f"""
        | Metric | Value |
        |---|---|
        | AUC | {m.get('auc', 0):.4f} |
        | Accuracy | {m.get('accuracy', 0):.4f} |
        | MAE | {m.get('mae', 0):.4f} |
        | RMSE | {m.get('rmse', 0):.4f} |
        | Log Loss | {m.get('log_loss', 0):.4f} |
        """)
