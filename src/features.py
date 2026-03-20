"""
Feature engineering for MTG hand evaluation.

Transforms a 7-card opening hand into a fixed-size feature vector
suitable for ML models.
"""

import pandas as pd
import numpy as np


FEATURE_COLUMNS = [
    "num_lands",
    "num_creatures",
    "num_spells",
    "avg_gih_wr",
    "max_gih_wr",
    "min_gih_wr",
    "std_gih_wr",
    "avg_cmc",
    "curve_1",
    "curve_2",
    "curve_3",
    "curve_4",
    "curve_5plus",
    "num_colors",
    "color_consistency",
    "on_play",
]


def _get_hand_cards(row: pd.Series) -> list[str]:
    """Extract card names from a game data row."""
    cards = []
    for i in range(1, 8):
        col = f"card_{i}"
        if col in row.index and pd.notna(row[col]):
            cards.append(str(row[col]))
    return cards


def _lookup_card_stat(card_name: str, card_stats: pd.DataFrame, col: str, default=None):
    """Look up a stat for a card from the card stats DataFrame."""
    match = card_stats[card_stats["name"] == card_name]
    if not match.empty and col in match.columns:
        val = match[col].values[0]
        if pd.notna(val):
            return val
    return default


def _lookup_card_meta(card_name: str, card_meta: pd.DataFrame, col: str, default=None):
    """Look up metadata for a card from the card metadata DataFrame."""
    match = card_meta[card_meta["name"] == card_name]
    if not match.empty and col in match.columns:
        val = match[col].values[0]
        if pd.notna(val):
            return val
    return default


def compute_hand_features(
    hand_cards: list[str],
    card_stats: pd.DataFrame,
    card_meta: pd.DataFrame,
    on_play: int = 0,
) -> dict:
    """
    Compute features for a single 7-card hand.

    Args:
        hand_cards: List of card names in the hand
        card_stats: DataFrame with card ratings (must have 'name', 'gih_wr' columns)
        card_meta: DataFrame with card metadata (must have 'name', 'is_land', etc.)
        on_play: 1 if on the play, 0 if on the draw

    Returns:
        Dictionary of feature name -> value
    """
    # Classify each card
    lands = []
    creatures = []
    spells = []
    nonland_gih_wrs = []
    nonland_cmcs = []
    card_colors = set()
    land_colors = set()

    for card in hand_cards:
        is_land = _lookup_card_meta(card, card_meta, "is_land", 0)

        if is_land:
            lands.append(card)
            # Determine what colors this land produces (simplified)
            colors = _lookup_card_meta(card, card_meta, "colors", [])
            if isinstance(colors, list):
                land_colors.update(colors)
            elif isinstance(colors, str):
                # Handle string representation of lists
                for c in ["W", "U", "B", "R", "G"]:
                    if c in colors:
                        land_colors.add(c)
        else:
            is_creature = _lookup_card_meta(card, card_meta, "is_creature", 0)
            if is_creature:
                creatures.append(card)
            else:
                spells.append(card)

            # GIH win rate
            gih = _lookup_card_stat(card, card_stats, "gih_wr", None)
            if gih is not None:
                nonland_gih_wrs.append(gih)

            # CMC
            cmc = _lookup_card_meta(card, card_meta, "cmc", 3.0)
            nonland_cmcs.append(float(cmc))

            # Colors
            colors = _lookup_card_meta(card, card_meta, "colors", [])
            if isinstance(colors, list):
                card_colors.update(colors)
            elif isinstance(colors, str):
                for c in ["W", "U", "B", "R", "G"]:
                    if c in colors:
                        card_colors.add(c)

    num_lands = len(lands)
    num_creatures = len(creatures)
    num_spells = len(spells)

    # GIH WR stats
    avg_gih = np.mean(nonland_gih_wrs) if nonland_gih_wrs else 0.5
    max_gih = max(nonland_gih_wrs) if nonland_gih_wrs else 0.5
    min_gih = min(nonland_gih_wrs) if nonland_gih_wrs else 0.5
    std_gih = np.std(nonland_gih_wrs) if len(nonland_gih_wrs) > 1 else 0.0

    # Average CMC
    avg_cmc = np.mean(nonland_cmcs) if nonland_cmcs else 0.0

    # Mana curve
    curve = {1: 0, 2: 0, 3: 0, 4: 0, "5+": 0}
    for cmc in nonland_cmcs:
        if cmc <= 1:
            curve[1] += 1
        elif cmc <= 2:
            curve[2] += 1
        elif cmc <= 3:
            curve[3] += 1
        elif cmc <= 4:
            curve[4] += 1
        else:
            curve["5+"] += 1

    # Color consistency: fraction of non-land cards whose colors are covered by lands
    if card_colors and nonland_cmcs:
        castable = 0
        total_nonlands = num_creatures + num_spells
        for card in creatures + spells:
            colors = _lookup_card_meta(card, card_meta, "colors", [])
            if isinstance(colors, str):
                colors = [c for c in ["W", "U", "B", "R", "G"] if c in colors]
            if not colors or all(c in land_colors for c in colors):
                castable += 1
        color_consistency = castable / total_nonlands if total_nonlands > 0 else 1.0
    else:
        color_consistency = 1.0

    return {
        "num_lands": num_lands,
        "num_creatures": num_creatures,
        "num_spells": num_spells,
        "avg_gih_wr": avg_gih,
        "max_gih_wr": max_gih,
        "min_gih_wr": min_gih,
        "std_gih_wr": std_gih,
        "avg_cmc": avg_cmc,
        "curve_1": curve[1],
        "curve_2": curve[2],
        "curve_3": curve[3],
        "curve_4": curve[4],
        "curve_5plus": curve["5+"],
        "num_colors": len(card_colors),
        "color_consistency": color_consistency,
        "on_play": on_play,
    }


def build_features(
    game_df: pd.DataFrame,
    card_stats: pd.DataFrame,
    card_meta: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build feature matrix from game data.

    Args:
        game_df: DataFrame with columns card_1..card_7, on_play, won
        card_stats: Card ratings DataFrame
        card_meta: Card metadata DataFrame

    Returns:
        DataFrame with feature columns + 'won' target column
    """
    print(f"Building features for {len(game_df)} games...")

    # Pre-build lookup dicts for speed
    stat_lookup = card_stats.set_index("name").to_dict("index") if "name" in card_stats.columns else {}
    meta_lookup = card_meta.set_index("name").to_dict("index") if "name" in card_meta.columns else {}

    rows = []
    for idx, row in game_df.iterrows():
        hand_cards = _get_hand_cards(row)
        on_play = row.get("on_play", 0)
        features = compute_hand_features_fast(hand_cards, stat_lookup, meta_lookup, on_play)
        features["won"] = row.get("won", 0)
        rows.append(features)

        if (idx + 1) % 10000 == 0:
            print(f"  Processed {idx + 1} games...")

    result = pd.DataFrame(rows)
    print(f"Feature matrix shape: {result.shape}")
    return result


def compute_hand_features_fast(
    hand_cards: list[str],
    stat_lookup: dict,
    meta_lookup: dict,
    on_play: int = 0,
) -> dict:
    """
    Fast version of compute_hand_features using pre-built lookup dicts.
    """
    lands = []
    creatures = []
    spells = []
    nonland_gih_wrs = []
    nonland_cmcs = []
    card_colors = set()
    land_colors = set()

    for card in hand_cards:
        meta = meta_lookup.get(card, {})
        is_land = meta.get("is_land", 0)

        if is_land:
            lands.append(card)
            colors = meta.get("colors", [])
            if isinstance(colors, list):
                land_colors.update(colors)
            elif isinstance(colors, str):
                for c in ["W", "U", "B", "R", "G"]:
                    if c in colors:
                        land_colors.add(c)
        else:
            is_creature = meta.get("is_creature", 0)
            if is_creature:
                creatures.append(card)
            else:
                spells.append(card)

            stats = stat_lookup.get(card, {})
            gih = stats.get("gih_wr")
            if gih is not None and not (isinstance(gih, float) and np.isnan(gih)):
                nonland_gih_wrs.append(float(gih))

            cmc = meta.get("cmc", 3.0)
            if cmc is not None and not (isinstance(cmc, float) and np.isnan(cmc)):
                nonland_cmcs.append(float(cmc))
            else:
                nonland_cmcs.append(3.0)

            colors = meta.get("colors", [])
            if isinstance(colors, list):
                card_colors.update(colors)
            elif isinstance(colors, str):
                for c in ["W", "U", "B", "R", "G"]:
                    if c in colors:
                        card_colors.add(c)

    num_lands = len(lands)
    num_creatures = len(creatures)
    num_spells = len(spells)

    avg_gih = float(np.mean(nonland_gih_wrs)) if nonland_gih_wrs else 0.5
    max_gih = max(nonland_gih_wrs) if nonland_gih_wrs else 0.5
    min_gih = min(nonland_gih_wrs) if nonland_gih_wrs else 0.5
    std_gih = float(np.std(nonland_gih_wrs)) if len(nonland_gih_wrs) > 1 else 0.0

    avg_cmc = float(np.mean(nonland_cmcs)) if nonland_cmcs else 0.0

    curve = [0, 0, 0, 0, 0]  # 1, 2, 3, 4, 5+
    for cmc in nonland_cmcs:
        if cmc <= 1:
            curve[0] += 1
        elif cmc <= 2:
            curve[1] += 1
        elif cmc <= 3:
            curve[2] += 1
        elif cmc <= 4:
            curve[3] += 1
        else:
            curve[4] += 1

    # Color consistency
    total_nonlands = num_creatures + num_spells
    if card_colors and total_nonlands > 0:
        castable = 0
        for card in creatures + spells:
            meta = meta_lookup.get(card, {})
            colors = meta.get("colors", [])
            if isinstance(colors, str):
                colors = [c for c in ["W", "U", "B", "R", "G"] if c in colors]
            if not colors or all(c in land_colors for c in colors):
                castable += 1
        color_consistency = castable / total_nonlands
    else:
        color_consistency = 1.0

    return {
        "num_lands": num_lands,
        "num_creatures": num_creatures,
        "num_spells": num_spells,
        "avg_gih_wr": avg_gih,
        "max_gih_wr": max_gih,
        "min_gih_wr": min_gih,
        "std_gih_wr": std_gih,
        "avg_cmc": avg_cmc,
        "curve_1": curve[0],
        "curve_2": curve[1],
        "curve_3": curve[2],
        "curve_4": curve[3],
        "curve_5plus": curve[4],
        "num_colors": len(card_colors),
        "color_consistency": color_consistency,
        "on_play": on_play,
    }
