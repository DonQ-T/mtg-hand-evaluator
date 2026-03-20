"""
Data loader for 17lands game data and card statistics.

17lands publishes CSV datasets at https://www.17lands.com/public_datasets
Game data includes opening hand card names + game outcomes.
Card data includes per-card stats like GIH WR (Games In Hand Win Rate).
"""

import os
import json
import requests
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# 17lands public dataset URLs (game data + card ratings)
# These are large CSVs; we focus on 1-2 recent sets.
# Users should download from https://www.17lands.com/public_datasets
SEVENTEEN_LANDS_CARD_RATINGS_URL = (
    "https://www.17lands.com/card_ratings/data"
)

# Scryfall bulk data for card metadata (types, CMC, colors)
SCRYFALL_BULK_URL = "https://api.scryfall.com/bulk-data"


def ensure_dirs():
    """Create data directories if they don't exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def download_card_ratings(expansion: str = "MKM", format_type: str = "PremierDraft") -> pd.DataFrame:
    """
    Download card ratings from 17lands API for a given expansion.

    Args:
        expansion: Set code (e.g., "MKM" for Murders at Karlov Manor)
        format_type: Draft format (e.g., "PremierDraft", "TradDraft")

    Returns:
        DataFrame with per-card statistics
    """
    ensure_dirs()
    cache_path = RAW_DIR / f"card_ratings_{expansion}_{format_type}.csv"

    if cache_path.exists():
        print(f"Loading cached card ratings from {cache_path}")
        return pd.read_csv(cache_path)

    print(f"Downloading card ratings for {expansion} ({format_type})...")
    params = {"expansion": expansion, "format": format_type}
    resp = requests.get(SEVENTEEN_LANDS_CARD_RATINGS_URL, params=params, timeout=60)
    resp.raise_for_status()

    data = resp.json()
    df = pd.DataFrame(data)
    df.to_csv(cache_path, index=False)
    print(f"Saved {len(df)} cards to {cache_path}")
    return df


def load_card_ratings(expansion: str = "MKM", format_type: str = "PremierDraft") -> pd.DataFrame:
    """
    Load card ratings, downloading if necessary.
    Returns a clean DataFrame with key columns.
    """
    df = download_card_ratings(expansion, format_type)

    # 17lands API returns nested JSON; normalize key stats
    key_cols = {
        "name": "name",
        "color": "color",
        "rarity": "rarity",
        "ever_drawn_win_rate": "gih_wr",         # Games In Hand Win Rate
        "avg_seen": "alsa",                        # Average Last Seen At
        "avg_pick": "ata",                         # Average Taken At
        "drawn_improvement_win_rate": "iwd",       # Improvement When Drawn
        "never_drawn_win_rate": "gns_wr",          # Games Not Seen Win Rate
    }

    # Only keep columns that exist
    available = {k: v for k, v in key_cols.items() if k in df.columns}
    df_clean = df[list(available.keys())].rename(columns=available)

    return df_clean


def load_scryfall_cards(cache_name: str = "scryfall_default_cards.json") -> pd.DataFrame:
    """
    Download Scryfall default cards bulk data for card metadata.
    Returns DataFrame with name, type_line, cmc, colors, etc.
    """
    ensure_dirs()
    cache_path = RAW_DIR / cache_name

    if cache_path.exists():
        print(f"Loading cached Scryfall data from {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return pd.DataFrame(data)

    print("Downloading Scryfall bulk data index...")
    resp = requests.get(SCRYFALL_BULK_URL, timeout=30)
    resp.raise_for_status()
    bulk_entries = resp.json()["data"]

    # Find the "default_cards" entry
    default_entry = next(
        (e for e in bulk_entries if e["type"] == "default_cards"), None
    )
    if default_entry is None:
        raise RuntimeError("Could not find default_cards in Scryfall bulk data")

    download_url = default_entry["download_uri"]
    print(f"Downloading default cards from {download_url} (this may take a minute)...")
    resp = requests.get(download_url, timeout=300)
    resp.raise_for_status()
    data = resp.json()

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"Saved {len(data)} cards to {cache_path}")

    return pd.DataFrame(data)


def get_card_metadata(scryfall_df: pd.DataFrame, set_code: str = None) -> pd.DataFrame:
    """
    Extract relevant card metadata from Scryfall data.

    Returns DataFrame with: name, type_line, cmc, colors, is_creature, is_land, is_spell
    """
    df = scryfall_df.copy()

    # Filter to specific set if provided
    if set_code:
        df = df[df["set"].str.upper() == set_code.upper()]

    # Keep relevant columns
    cols = ["name", "type_line", "cmc", "colors", "color_identity", "mana_cost"]
    available_cols = [c for c in cols if c in df.columns]
    df = df[available_cols].copy()

    # Deduplicate by name (keep first printing)
    df = df.drop_duplicates(subset=["name"], keep="first")

    # Derive card type flags
    if "type_line" in df.columns:
        type_lower = df["type_line"].str.lower().fillna("")
        df["is_creature"] = type_lower.str.contains("creature").astype(int)
        df["is_land"] = type_lower.str.contains("land").astype(int)
        df["is_spell"] = ((~type_lower.str.contains("creature")) & (~type_lower.str.contains("land"))).astype(int)

    # Parse colors list
    if "colors" in df.columns:
        df["colors"] = df["colors"].apply(
            lambda x: x if isinstance(x, list) else []
        )
        df["num_card_colors"] = df["colors"].apply(len)

    return df.reset_index(drop=True)


def generate_synthetic_game_data(
    card_stats: pd.DataFrame,
    card_meta: pd.DataFrame,
    n_games: int = 50000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic game data for development/testing.

    Since 17lands game-level CSVs require manual download, this generates
    realistic synthetic data based on card stats. Each row represents a game
    with 7 cards in the opening hand and a win/loss outcome.

    The win probability is influenced by card quality (GIH WR) and land count,
    making the data learnable by ML models.
    """
    rng = np.random.default_rng(seed)

    # Merge stats with metadata
    merged = card_stats.merge(card_meta[["name", "is_creature", "is_land", "is_spell", "cmc"]],
                               on="name", how="left")

    # Separate lands and non-lands
    lands = merged[merged["is_land"] == 1]["name"].tolist()
    nonlands = merged[merged["is_land"] != 1]

    if not lands:
        # Fallback: create basic lands
        lands = ["Plains", "Island", "Swamp", "Mountain", "Forest"]

    if len(nonlands) == 0:
        raise ValueError("No non-land cards found in card stats")

    # Build probability weights for non-lands (better cards drafted more often)
    nonland_names = nonlands["name"].tolist()
    nonland_gih = nonlands["gih_wr"].fillna(0.5).values
    # Higher GIH WR = more likely to be in deck
    weights = np.clip(nonland_gih, 0.3, 0.7)
    weights = weights / weights.sum()

    games = []
    for _ in range(n_games):
        # Typical limited deck: ~17 lands, ~23 nonlands out of 40
        # Opening hand of 7 cards
        n_lands_in_hand = rng.binomial(7, 17 / 40)
        n_nonlands_in_hand = 7 - n_lands_in_hand

        # Pick lands
        hand_lands = list(rng.choice(lands, size=n_lands_in_hand, replace=True))

        # Pick non-lands weighted by quality
        hand_nonlands_idx = rng.choice(
            len(nonland_names), size=n_nonlands_in_hand, replace=False,
            p=weights
        ) if n_nonlands_in_hand <= len(nonland_names) else rng.choice(
            len(nonland_names), size=n_nonlands_in_hand, replace=True, p=weights
        )
        hand_nonlands = [nonland_names[i] for i in hand_nonlands_idx]

        hand = hand_lands + hand_nonlands

        # Calculate win probability based on hand quality
        hand_gih_wrs = []
        for card in hand_nonlands:
            row = nonlands[nonlands["name"] == card]
            if not row.empty:
                hand_gih_wrs.append(row["gih_wr"].values[0])

        avg_quality = np.mean(hand_gih_wrs) if hand_gih_wrs else 0.5

        # Land count penalty: ideal is 2-3 lands in opening 7
        land_penalty = -0.05 * abs(n_lands_in_hand - 2.5)

        # Win probability: base from card quality + land factor + noise
        win_prob = np.clip(avg_quality + land_penalty, 0.1, 0.9)
        won = int(rng.random() < win_prob)

        # On the play (random 50/50)
        on_play = int(rng.random() < 0.5)

        game = {
            "on_play": on_play,
            "won": won,
        }
        for i, card in enumerate(hand):
            game[f"card_{i+1}"] = card

        games.append(game)

    df = pd.DataFrame(games)
    return df


def load_or_generate_game_data(
    expansion: str = "MKM",
    format_type: str = "PremierDraft",
    n_games: int = 50000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Main entry point: load game data, card stats, and card metadata.

    Returns:
        (game_data, card_stats, card_metadata) DataFrames
    """
    ensure_dirs()
    game_cache = PROCESSED_DIR / f"game_data_{expansion}.csv"
    meta_cache = PROCESSED_DIR / f"card_metadata_{expansion}.csv"

    # Load card ratings from 17lands
    print("Loading card ratings...")
    card_stats = load_card_ratings(expansion, format_type)

    # Load card metadata from Scryfall
    print("Loading card metadata from Scryfall...")
    try:
        scryfall_df = load_scryfall_cards()
        card_meta = get_card_metadata(scryfall_df, set_code=expansion)
    except Exception as e:
        print(f"Scryfall download failed ({e}), generating minimal metadata from card stats...")
        card_meta = _generate_minimal_metadata(card_stats)

    card_meta.to_csv(meta_cache, index=False)

    # Load or generate game data
    if game_cache.exists():
        print(f"Loading cached game data from {game_cache}")
        game_data = pd.read_csv(game_cache)
    else:
        print(f"Generating synthetic game data ({n_games} games)...")
        game_data = generate_synthetic_game_data(card_stats, card_meta, n_games)
        game_data.to_csv(game_cache, index=False)
        print(f"Saved game data to {game_cache}")

    return game_data, card_stats, card_meta


def _generate_minimal_metadata(card_stats: pd.DataFrame) -> pd.DataFrame:
    """Generate minimal card metadata when Scryfall is unavailable."""
    df = card_stats[["name"]].copy()
    # Heuristic: cards with very high ALSA (late picks) in 17lands are often lands
    if "alsa" in card_stats.columns:
        df["is_land"] = (card_stats["alsa"] > 12).astype(int)
    else:
        df["is_land"] = 0
    df["is_creature"] = 0
    df["is_spell"] = 1 - df["is_land"]
    df["cmc"] = 3.0  # Default CMC
    df["colors"] = [[] for _ in range(len(df))]
    df["type_line"] = "Unknown"
    return df


if __name__ == "__main__":
    game_data, card_stats, card_meta = load_or_generate_game_data()
    print(f"\nGame data: {game_data.shape}")
    print(f"Card stats: {card_stats.shape}")
    print(f"Card metadata: {card_meta.shape}")
    print(f"\nSample game:\n{game_data.iloc[0]}")
    print(f"\nCard stats sample:\n{card_stats.head()}")
