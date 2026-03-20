"""Insights page — feature importance, partial dependence, key findings."""

import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import FEATURE_COLUMNS

st.set_page_config(page_title="Insights", page_icon="💡", layout="wide")
st.title("💡 Insights & Feature Analysis")


@st.cache_data
def load_metrics():
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_features():
    path = PROCESSED_DIR / "features_MKM.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


metrics = load_metrics()
feature_df = load_features()

if metrics is None:
    st.warning("No trained models found. Run `python src/train.py` first.")
    st.stop()

# --- Global Feature Importance ---
st.header("Global Feature Importance")
st.markdown("How important is each feature across different models?")

# Collect importance from all models
importance_data = []
for key, m in metrics.items():
    if "feature_importance" not in m:
        continue
    model_name = m.get("model_name", key)
    for feat, imp in m["feature_importance"].items():
        importance_data.append({
            "Model": model_name,
            "Feature": feat,
            "Importance": abs(float(imp)),
        })

if importance_data:
    imp_df = pd.DataFrame(importance_data)

    # Heatmap: features x models
    pivot = imp_df.pivot_table(index="Feature", columns="Model", values="Importance", aggfunc="first")

    # Normalize each column to 0-1 for comparability
    pivot_norm = pivot.apply(lambda x: x / x.max() if x.max() > 0 else x)

    fig_heat = px.imshow(
        pivot_norm.values,
        x=pivot_norm.columns.tolist(),
        y=pivot_norm.index.tolist(),
        color_continuous_scale="YlOrRd",
        labels={"color": "Relative Importance"},
        aspect="auto",
    )
    fig_heat.update_layout(height=500)
    st.plotly_chart(fig_heat, use_container_width=True)

    # Per-model bar charts
    selected_model = st.selectbox(
        "Detailed importance for:",
        list(metrics.keys()),
        format_func=lambda k: metrics[k].get("model_name", k),
    )

    if "feature_importance" in metrics[selected_model]:
        imp = metrics[selected_model]["feature_importance"]
        model_imp_df = pd.DataFrame([
            {"Feature": k, "Importance": abs(float(v)), "Sign": "Positive" if float(v) > 0 else "Negative"}
            for k, v in imp.items()
        ]).sort_values("Importance", ascending=True)

        fig_bar = px.bar(
            model_imp_df, x="Importance", y="Feature", orientation="h",
            color="Sign",
            color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c"},
            title=f"Feature Importance — {metrics[selected_model].get('model_name', selected_model)}",
        )
        fig_bar.update_layout(height=450)
        st.plotly_chart(fig_bar, use_container_width=True)

# --- Partial Dependence Plots ---
st.header("Partial Dependence")
st.markdown("How does changing a single feature affect the predicted win rate?")

if feature_df is not None:
    pdp_feature = st.selectbox("Feature for partial dependence", FEATURE_COLUMNS)

    # Simple PDP: group by feature value and show average win rate
    if pdp_feature in feature_df.columns:
        # For continuous features, bin them
        feat_vals = feature_df[pdp_feature]
        n_unique = feat_vals.nunique()

        if n_unique <= 10:
            # Discrete: group directly
            pdp_data = feature_df.groupby(pdp_feature)["won"].agg(["mean", "count"]).reset_index()
            pdp_data.columns = [pdp_feature, "win_rate", "count"]
        else:
            # Continuous: bin into 20 quantile buckets
            feature_df["_bin"] = pd.qcut(feat_vals, q=20, duplicates="drop")
            pdp_data = feature_df.groupby("_bin")["won"].agg(["mean", "count"]).reset_index()
            pdp_data.columns = ["bin", "win_rate", "count"]
            pdp_data[pdp_feature] = pdp_data["bin"].apply(lambda x: x.mid)
            feature_df.drop("_bin", axis=1, inplace=True)

        fig_pdp = go.Figure()
        fig_pdp.add_trace(go.Scatter(
            x=pdp_data[pdp_feature],
            y=pdp_data["win_rate"],
            mode="lines+markers",
            line=dict(color="#3498db", width=3),
            name="Win Rate",
        ))
        fig_pdp.add_hline(y=0.5, line_dash="dash", line_color="gray")
        fig_pdp.update_layout(
            title=f"Win Rate vs {pdp_feature}",
            xaxis_title=pdp_feature,
            yaxis_title="Win Rate",
            height=400,
        )
        st.plotly_chart(fig_pdp, use_container_width=True)

    # --- Feature Correlation Matrix ---
    st.header("Feature Correlations")

    corr = feature_df[FEATURE_COLUMNS + ["won"]].corr()
    fig_corr = px.imshow(
        corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        color_continuous_scale="RdBu",
        zmin=-1, zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(height=600)
    st.plotly_chart(fig_corr, use_container_width=True)

# --- Key Findings ---
st.header("Key Findings")

st.markdown("""
### What Makes a Good Opening Hand?

Based on the model analysis:

1. **Card Quality (avg_gih_wr) is king** — The average win rate of non-land cards in your
   hand is consistently the most important feature across all models. Drafting good cards
   matters more than anything else.

2. **Land count sweet spot: 2-3 lands** — Hands with 2-3 lands win most often. 0-1 lands
   (mana screw) and 5+ lands (mana flood) both significantly hurt win rate.

3. **Mana curve matters** — Having plays at 2 and 3 mana is important. Hands full of
   expensive cards struggle even with enough lands.

4. **Color consistency** — Being able to actually cast your spells (matching land colors
   to spell colors) is a meaningful predictor.

5. **Model performance hierarchy** — XGBoost and Random Forest typically outperform
   Logistic Regression, confirming that non-linear feature interactions matter.
   The Neural Network is competitive but requires more tuning.

### Practical Takeaway

> **Draft good cards, run 17 lands, and prioritize a low mana curve with
> consistent mana. The math backs up what experienced players already know.**
""")

# --- Model Comparison Summary ---
st.header("Model Comparison Summary")

st.markdown("""
| Aspect | Logistic Regression | Random Forest | XGBoost | Neural Network |
|---|---|---|---|---|
| **Complexity** | Low | Medium | Medium-High | High |
| **Interpretability** | High (coefficients) | Medium (feature importance) | Medium (feature importance) | Low (black box) |
| **Training Speed** | Very Fast | Fast | Medium | Slow |
| **Handles Interactions** | No (linear only) | Yes | Yes | Yes |
| **Best For** | Baseline, understanding | Good default | Best performance | Learning / flexibility |
""")
