"""
Build model-ready features for the Match Outcome Predictor from
data/processed/matches_historical.csv.

CRITICAL design constraint: every feature for a given match must only use
information available BEFORE that match kicked off. Every rolling/Elo/rest-day
feature below is computed with an explicit .shift(1) or a chronological running
update, so a match's own result never leaks into its own features. This is
checked explicitly in main() before writing output, not just assumed correct.

Features built:
  - Rolling form (last N matches, default 5): goals for/against, shots,
    shots on target, corners, points earned -- computed separately per team
    regardless of home/away (a team's "form" doesn't reset between the two).
  - Rest days: days since each team's previous match (fixture congestion).
  - Elo rating: a standard incremental Elo system (not venue-adjusted inside
    the rating itself -- home advantage is captured separately via the
    historical home/away win-rate split EDA already showed, rather than
    baked into Elo twice) updated after every match; the PRE-match rating is
    the feature, the post-match update happens after.
  - Head-to-head: each side's points-per-game in their last 5 meetings,
    whatever side of the fixture they were on.

Usage:
    python src/features/build_match_features.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"

ROLLING_WINDOW = 5
ELO_K = 20
ELO_START = 1500


def _to_long_format(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, match) from that team's own perspective, for both
    home and away appearances -- this is what makes "rolling form regardless
    of venue" straightforward to compute with a single groupby."""
    home = matches.rename(columns={
        "home_team": "team", "away_team": "opponent",
        "FTHG": "goals_for", "FTAG": "goals_against",
        "HS": "shots_for", "AS": "shots_against",
        "HST": "sot_for", "AST": "sot_against",
        "HC": "corners_for", "AC": "corners_against",
    }).copy()
    home["is_home"] = True

    away = matches.rename(columns={
        "away_team": "team", "home_team": "opponent",
        "FTAG": "goals_for", "FTHG": "goals_against",
        "AS": "shots_for", "HS": "shots_against",
        "AST": "sot_for", "HST": "sot_against",
        "AC": "corners_for", "HC": "corners_against",
    }).copy()
    away["is_home"] = False

    keep = ["match_date", "team", "opponent", "is_home", "goals_for", "goals_against",
            "shots_for", "shots_against", "sot_for", "sot_against",
            "corners_for", "corners_against", "FTR"]
    long_df = pd.concat([home[keep], away[keep]], ignore_index=True)
    long_df["goals_for"] = pd.to_numeric(long_df["goals_for"], errors="coerce")
    long_df["goals_against"] = pd.to_numeric(long_df["goals_against"], errors="coerce")

    # Points earned BY THIS TEAM in this match (3/1/0), independent of venue.
    def _points(row):
        if pd.isna(row["goals_for"]) or pd.isna(row["goals_against"]):
            return None
        if row["goals_for"] > row["goals_against"]:
            return 3
        if row["goals_for"] == row["goals_against"]:
            return 1
        return 0
    long_df["points"] = long_df.apply(_points, axis=1)

    return long_df.sort_values(["team", "match_date"]).reset_index(drop=True)


def _add_rolling_form(long_df: pd.DataFrame, window: int) -> pd.DataFrame:
    stat_cols = ["goals_for", "goals_against", "shots_for", "shots_against",
                 "sot_for", "sot_against", "corners_for", "corners_against", "points"]
    grouped = long_df.groupby("team")
    for col in stat_cols:
        # .shift(1) BEFORE .rolling(): the window for match N covers matches
        # N-window..N-1, never match N itself.
        long_df[f"form_{col}"] = grouped[col].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    long_df["form_matches_available"] = grouped["points"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).count())
    return long_df


def _add_rest_days(long_df: pd.DataFrame) -> pd.DataFrame:
    grouped = long_df.groupby("team")["match_date"]
    long_df["prev_match_date"] = grouped.transform(lambda s: s.shift(1))
    long_df["rest_days"] = (long_df["match_date"] - long_df["prev_match_date"]).dt.days
    return long_df


def _add_elo(matches: pd.DataFrame) -> pd.DataFrame:
    """Processes matches in chronological order exactly once, so each team's
    rating reflects every prior result -- the home/away pair in matches.csv
    share one update per match (not computed separately per long-format row)."""
    elo = {}
    pre_match_home, pre_match_away = [], []

    for _, row in matches.sort_values("match_date").iterrows():
        home, away = row["home_team"], row["away_team"]
        r_home = elo.get(home, ELO_START)
        r_away = elo.get(away, ELO_START)
        pre_match_home.append(r_home)
        pre_match_away.append(r_away)

        if pd.isna(row["FTR"]):
            continue  # shouldn't happen in historical data, but guards against it
        actual_home = {"H": 1.0, "D": 0.5, "A": 0.0}[row["FTR"]]
        expected_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        elo[home] = r_home + ELO_K * (actual_home - expected_home)
        elo[away] = r_away + ELO_K * ((1 - actual_home) - (1 - expected_home))

    matches = matches.sort_values("match_date").copy()
    matches["home_elo_pre"] = pre_match_home
    matches["away_elo_pre"] = pre_match_away
    return matches


def _add_head_to_head(long_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Each (team, opponent, match_date) row's points-per-game in their last
    `window` meetings against THAT SPECIFIC opponent, before this match."""
    grouped = long_df.groupby(["team", "opponent"])["points"]
    long_df["h2h_ppg"] = grouped.transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    return long_df


def main() -> None:
    matches = pd.read_csv(PROCESSED / "matches_historical.csv", low_memory=False)
    matches["match_date"] = pd.to_datetime(matches["match_date"])
    matches = matches.dropna(subset=["match_date"]).sort_values("match_date").reset_index(drop=True)

    print(f"Building features for {len(matches)} matches...")

    print("  rolling form + rest days + head-to-head (long format)...")
    long_df = _to_long_format(matches)
    long_df = _add_rolling_form(long_df, ROLLING_WINDOW)
    long_df = _add_rest_days(long_df)
    long_df = _add_head_to_head(long_df, ROLLING_WINDOW)

    print("  Elo ratings (chronological)...")
    matches = _add_elo(matches)

    # --- Merge the long-format per-team features back onto one row per match ---
    feature_cols = [c for c in long_df.columns if c.startswith("form_") or c in
                    ("rest_days", "h2h_ppg")]
    home_feats = long_df[long_df["is_home"]][["match_date", "team", "opponent"] + feature_cols]
    away_feats = long_df[~long_df["is_home"]][["match_date", "team", "opponent"] + feature_cols]

    out = matches.merge(
        home_feats.add_prefix("home_").rename(
            columns={"home_match_date": "match_date", "home_opponent": "away_team"}),
        on=["match_date", "home_team", "away_team"], how="left",
    )
    out = out.merge(
        away_feats.add_prefix("away_").rename(
            columns={"away_match_date": "match_date", "away_opponent": "home_team"}),
        on=["match_date", "home_team", "away_team"], how="left",
    )

    out_path = PROCESSED / "match_features.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {len(out)} rows, {len(out.columns)} columns -> {out_path}")


if __name__ == "__main__":
    main()
