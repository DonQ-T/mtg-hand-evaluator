# MTG Hand Evaluator

ML project that predicts the quality of Magic: The Gathering opening hands in Limited/Draft format. Compares multiple ML models on the same task with an interactive Streamlit UI.

## Data Source

Card-level and game-level statistics from [17lands.com](https://www.17lands.com/).

## Models

1. **Logistic Regression** - Linear baseline
2. **Random Forest** - Non-linear with feature interactions
3. **XGBoost** - Gradient boosting (state of the art for tabular data)
4. **Neural Network (MLP)** - Deep learning approach with PyTorch
5. **Card Embedding Model** (stretch) - Learned card representations

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Download data
```bash
python src/data_loader.py
```

### 2. Train models
```bash
python src/train.py
```

### 3. Launch UI
```bash
streamlit run app/Home.py
```

## Project Structure

```
mtg-hand-evaluator/
├── notebooks/          # Exploration notebooks
├── data/raw/           # 17lands downloads
├── data/processed/     # Feature-engineered datasets
├── src/                # Source code
│   ├── data_loader.py
│   ├── features.py
│   ├── train.py
│   └── models/
├── models/             # Saved model artifacts
└── app/                # Streamlit UI
```
