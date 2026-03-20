"""
MTG Hand Evaluator — Streamlit Home Page

Entry point for the Streamlit app.
Run with: streamlit run app/Home.py
"""

import streamlit as st

st.set_page_config(
    page_title="MTG Hand Evaluator",
    page_icon="🃏",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("MTG Hand Evaluator")
st.markdown("### Predicting Opening Hand Quality in Magic: The Gathering (Limited)")

st.markdown("""
---

This project uses machine learning to predict how likely a 7-card opening hand is to
lead to a win in Magic: The Gathering Limited (Draft) format.

**Data source:** [17lands.com](https://www.17lands.com/) — community-collected game data
from millions of MTG Arena draft games.

---

#### Models Compared

| Model | Type | Key Strength |
|---|---|---|
| **Logistic Regression** | Linear | Fast, interpretable baseline |
| **Random Forest** | Ensemble | Handles non-linear interactions |
| **XGBoost** | Gradient Boosting | State of the art for tabular data |
| **Neural Network (MLP)** | Deep Learning | Flexible learned representations |
| **Card Embeddings** | Deep Learning | Learns card-level representations |

---

#### Pages

- **Data Explorer** — Browse the dataset, card stats, and distributions
- **Model Comparison** — Side-by-side metrics and performance charts
- **Hand Evaluator** — Pick 7 cards and get real-time win predictions
- **Insights** — Feature importance, partial dependence, key findings

---

*Navigate using the sidebar to explore each section.*
""")

st.sidebar.success("Select a page above.")
st.sidebar.markdown("---")
st.sidebar.markdown("Built with Streamlit, scikit-learn, XGBoost, and PyTorch")
