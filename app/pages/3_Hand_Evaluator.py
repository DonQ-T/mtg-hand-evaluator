"""Interactive Hand Evaluator — pick 7 cards and get predictions from each model."""

import json
import pickle
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import load_or_generate_game_data
from features import compute_hand_features, FEATURE_COLUMNS

st.set_page_config(page_title="Hand Evaluator", page_icon="🃏", layout="wide")
st.title("🃏 Interactive Hand Evaluator")
st.markdown("Select 7 cards to form an opening hand and see how each model evaluates it.")


@st.cache_data
def load_data():
    _, card_stats, card_meta = load_or_generate_game_data()
    return card_stats, card_meta


@st.cache_resource
def load_models():
    models = {}
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
        "Neural Network": "neural_net.pkl",
    }
    for name, filename in model_files.items():
        path = MODELS_DIR / filename
        if path.exists():
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
    return models


@st.cache_data
def get_card_image_url(card_name: str) -> str:
    """Get card image URL from Scryfall API."""
    try:
        resp = requests.get(
            "https://api.scryfall.com/cards/named",
            params={"exact": card_name},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if "image_uris" in data:
                return data["image_uris"].get("normal", "")
            elif "card_faces" in data and data["card_faces"]:
                return data["card_faces"][0].get("image_uris", {}).get("normal", "")
    except Exception:
        pass
    return ""


card_stats, card_meta = load_data()
models = load_models()

if not models:
    st.warning("No trained models found. Run `python src/train.py` first.")
    st.stop()

# --- Card Selection ---
st.header("Build Your Hand")

card_names = sorted(card_stats["name"].dropna().unique().tolist())

col1, col2 = st.columns([2, 1])

with col1:
    selected_cards = []
    for i in range(7):
        card = st.selectbox(
            f"Card {i + 1}",
            options=["(none)"] + card_names,
            key=f"card_{i}",
        )
        if card != "(none)":
            selected_cards.append(card)

with col2:
    on_play = st.radio("Play/Draw", ["On the Play", "On the Draw"])
    on_play_val = 1 if on_play == "On the Play" else 0

# --- Card Images ---
if selected_cards:
    st.header("Your Hand")
    img_cols = st.columns(min(len(selected_cards), 7))
    for i, card in enumerate(selected_cards):
        with img_cols[i]:
            img_url = get_card_image_url(card)
            if img_url:
                st.image(img_url, caption=card, width=150)
            else:
                st.markdown(f"**{card}**")

# --- Predictions ---
if len(selected_cards) == 7:
    st.header("Model Predictions")

    # Compute features
    features = compute_hand_features(selected_cards, card_stats, card_meta, on_play_val)
    feature_vector = np.array([[features[col] for col in FEATURE_COLUMNS]])

    # Display features
    with st.expander("Hand Features"):
        feat_df = pd.DataFrame([features])
        st.dataframe(feat_df, use_container_width=True)

    # Get predictions from each model
    predictions = {}
    for name, model in models.items():
        try:
            proba = model.predict_proba(feature_vector)
            win_prob = proba[0][1] if proba.ndim > 1 else proba[0]
            predictions[name] = float(win_prob)
        except Exception as e:
            predictions[name] = None
            st.warning(f"{name} prediction failed: {e}")

    # Display predictions
    pred_cols = st.columns(len(predictions))
    for i, (name, prob) in enumerate(predictions.items()):
        with pred_cols[i]:
            if prob is not None:
                color = "🟢" if prob > 0.55 else "🔴" if prob < 0.45 else "🟡"
                st.metric(
                    label=name,
                    value=f"{prob:.1%}",
                    delta=f"{(prob - 0.5) * 100:+.1f}pp vs 50%",
                )
            else:
                st.metric(label=name, value="N/A")

    # Bar chart of predictions
    if any(v is not None for v in predictions.values()):
        pred_df = pd.DataFrame([
            {"Model": k, "Win Probability": v}
            for k, v in predictions.items() if v is not None
        ])
        import plotly.express as px
        fig = px.bar(
            pred_df, x="Model", y="Win Probability",
            color="Win Probability",
            color_continuous_scale="RdYlGn",
            range_color=[0.3, 0.7],
            text="Win Probability",
        )
        fig.update_traces(texttemplate="%{text:.1%}", textposition="outside")
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="50%")
        fig.update_layout(height=400, yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    # --- Feature importance for this prediction ---
    st.header("What Matters Most for This Hand")

    metrics_path = MODELS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)

        model_choice = st.selectbox(
            "Show feature importance for:",
            [k for k in all_metrics if "feature_importance" in all_metrics[k]],
            format_func=lambda k: all_metrics[k].get("model_name", k),
        )

        if model_choice and "feature_importance" in all_metrics[model_choice]:
            imp = all_metrics[model_choice]["feature_importance"]
            imp_df = pd.DataFrame([
                {"Feature": k, "Importance": abs(float(v))}
                for k, v in imp.items()
            ]).sort_values("Importance", ascending=True)

            fig_imp = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                title=f"Feature Importance — {all_metrics[model_choice].get('model_name', model_choice)}",
            )
            fig_imp.update_layout(height=450)
            st.plotly_chart(fig_imp, use_container_width=True)

elif selected_cards:
    st.info(f"Select {7 - len(selected_cards)} more card(s) to get predictions.")
else:
    st.info("Select 7 cards above to evaluate a hand.")
