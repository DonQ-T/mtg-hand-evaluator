"""Data Explorer page — browse dataset stats, card info, and distributions."""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import load_or_generate_game_data
from features import build_features, FEATURE_COLUMNS

st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")
st.title("📊 Data Explorer")


@st.cache_data
def load_data():
    game_data, card_stats, card_meta = load_or_generate_game_data()
    features_path = PROJECT_ROOT / "data" / "processed" / "features_MKM.csv"
    if features_path.exists():
        feature_df = pd.read_csv(features_path)
    else:
        feature_df = build_features(game_data, card_stats, card_meta)
    return game_data, card_stats, card_meta, feature_df


game_data, card_stats, card_meta, feature_df = load_data()

# --- Dataset Overview ---
st.header("Dataset Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Games", f"{len(game_data):,}")
col2.metric("Overall Win Rate", f"{game_data['won'].mean():.1%}")
col3.metric("Unique Cards", f"{card_stats.shape[0]}")
col4.metric("Features", f"{len(FEATURE_COLUMNS)}")

# --- Win/Loss Distribution ---
st.header("Win/Loss Distribution")
fig_pie = px.pie(
    values=game_data["won"].value_counts().values,
    names=["Loss", "Win"],
    color_discrete_sequence=["#e74c3c", "#2ecc71"],
)
fig_pie.update_layout(height=300)
st.plotly_chart(fig_pie, use_container_width=True)

# --- Card Stats Table ---
st.header("Card Statistics")

col_filter1, col_filter2 = st.columns(2)
with col_filter1:
    if "color" in card_stats.columns:
        colors = ["All"] + sorted(card_stats["color"].dropna().unique().tolist())
        selected_color = st.selectbox("Filter by color", colors)
    else:
        selected_color = "All"
with col_filter2:
    if "rarity" in card_stats.columns:
        rarities = ["All"] + sorted(card_stats["rarity"].dropna().unique().tolist())
        selected_rarity = st.selectbox("Filter by rarity", rarities)
    else:
        selected_rarity = "All"

filtered_stats = card_stats.copy()
if selected_color != "All" and "color" in filtered_stats.columns:
    filtered_stats = filtered_stats[filtered_stats["color"] == selected_color]
if selected_rarity != "All" and "rarity" in filtered_stats.columns:
    filtered_stats = filtered_stats[filtered_stats["rarity"] == selected_rarity]

sort_col = st.selectbox("Sort by", [c for c in filtered_stats.columns if c != "name"], index=0)
filtered_stats = filtered_stats.sort_values(sort_col, ascending=False)
st.dataframe(filtered_stats, use_container_width=True, height=400)

# --- GIH Win Rate Distribution ---
st.header("Card Win Rate Distribution (GIH WR)")
if "gih_wr" in card_stats.columns:
    fig_hist = px.histogram(
        card_stats.dropna(subset=["gih_wr"]),
        x="gih_wr",
        nbins=40,
        labels={"gih_wr": "Games In Hand Win Rate"},
    )
    fig_hist.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="50%")
    st.plotly_chart(fig_hist, use_container_width=True)

# --- Land Count vs Win Rate ---
st.header("Win Rate by Land Count")
land_wr = feature_df.groupby("num_lands")["won"].agg(["mean", "count"]).reset_index()
land_wr.columns = ["num_lands", "win_rate", "count"]

fig_land = make_subplots(specs=[[{"secondary_y": True}]])
fig_land.add_trace(
    go.Bar(x=land_wr["num_lands"], y=land_wr["count"], name="Games", opacity=0.5),
    secondary_y=False,
)
fig_land.add_trace(
    go.Scatter(
        x=land_wr["num_lands"], y=land_wr["win_rate"], name="Win Rate",
        mode="lines+markers", line=dict(color="red", width=3),
    ),
    secondary_y=True,
)
fig_land.update_layout(xaxis_title="Number of Lands in Hand")
fig_land.update_yaxes(title_text="Number of Games", secondary_y=False)
fig_land.update_yaxes(title_text="Win Rate", secondary_y=True)
st.plotly_chart(fig_land, use_container_width=True)

# --- Feature Distributions ---
st.header("Feature Distributions")
selected_feature = st.selectbox("Select feature", FEATURE_COLUMNS)
fig_feat = px.histogram(
    feature_df, x=selected_feature, color="won", barmode="overlay",
    opacity=0.6, nbins=30,
    labels={"won": "Won"},
    color_discrete_map={0: "#e74c3c", 1: "#2ecc71"},
)
st.plotly_chart(fig_feat, use_container_width=True)
