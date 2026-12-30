"""
Build the canonical, cleaned player-level dataset for the Player Value Analyzer
and AI Scout models.

Backbone: Kaggle's "...until35thGameDayOnSeason2025-26.csv" player_stats file --
chosen over the FPL-based pair (fpl_elo + kaggle_fpl) despite THAT pair having a
clean exact-ID join, because it's demonstrably more complete. Checked directly:
Kyle Walker, Jarrod Bowen, Trippier, Soucek, even Mohamed Salah are all entirely
absent from the FPL-based pair despite being real, current, correctly-attributed
players everywhere else. A complete-but-fuzzy-matched source beats an
exact-but-incomplete one as the backbone; the FPL pair is folded in as
enrichment (points/ICT/form data) wherever a match exists, not the reverse.

Enrichment layers, each fuzzy-matched onto the backbone via player_names.py:
  - FBref basic stats (goals/assists/shots/cards/aerials/keeping)
  - Transfermarkt market value (filtered to movement=="in" rows only --
    "out" rows are departed players and correctly don't match current squads;
    mixing them in was misdiagnosed as a matcher failure before checking)
  - FPL points/ICT/form data (via the fpl_player_id the master already carries)

Usage:
    python src/data_cleaning/build_player_dataset.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from team_names import resolve_team
from player_names import build_master_list, match_player

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "processed"


def _match_source_onto_master(master: pd.DataFrame, source: pd.DataFrame,
                               name_col: str, team_col: str) -> pd.DataFrame:
    """
    Returns source with a new 'player_id' column (master's id) and
    'match_method', deduplicated to one row per player_id.

    A source can legitimately have >1 row for the same real player (e.g.
    FBref lists a mid-season transfer as separate per-club stat rows), which
    correctly matches the same master player_id from both rows -- that's not
    a matching error, but it would silently fan out the final merge into
    duplicate output rows if left as-is. Keep the row whose source team
    matches the master's CURRENT team ("same_team" method) over a
    "cross_team_fallback" hit, which represents an earlier, pre-transfer
    club; among equal-priority ties, keep the highest match score.
    """
    results = []
    for _, row in source.iterrows():
        hit = match_player(row[name_col], row[team_col], master, resolve_team)
        results.append((hit["player_id"], hit["method"], hit["score"]))
    source = source.copy()
    source["player_id"], source["match_method"], source["match_score"] = zip(*results)

    method_priority = {"same_team": 2, "cross_team_fallback": 1, "unresolved": 0}
    source["_priority"] = source["match_method"].map(method_priority)
    matched = source[source["match_method"] != "unresolved"]
    deduped = (matched.sort_values(["_priority", "match_score"], ascending=False)
                       .drop_duplicates(subset="player_id", keep="first"))
    unresolved = source[source["match_method"] == "unresolved"]
    return pd.concat([deduped, unresolved], ignore_index=True).drop(columns="_priority")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading sources...")
    kaggle_ps = pd.read_csv(RAW / "kaggle" / "player_stats"
                             / "premier_league_complete_stats_until35thGameDayOnSeason2025-26.csv")
    fpl_elo = pd.read_csv(RAW / "github_sources" / "fpl_elo" / "data" / "2026-2027" / "players.csv")
    teams = pd.read_csv(RAW / "github_sources" / "fpl_elo" / "data" / "2026-2027"
                         / "teams.csv")[["code", "id", "name"]]
    fpl_elo = fpl_elo.merge(teams, left_on="team_code", right_on="code", how="left")
    kaggle_fpl = pd.read_csv(RAW / "kaggle" / "fpl" / "fpl_player_statistics.csv")
    fbref = pd.read_csv(RAW / "fbref" / "ENG-Premier_League_2526_standard.csv", header=2)
    # transfermarkt-data is pulled by fetch_github_sources.py, so it lives under
    # github_sources/ like fpl_elo does -- not a top-level data/raw/transfermarkt/
    # folder (that path was only an artifact of how a test bundle happened to be
    # organized, not where the actual fetch script puts it).
    transfermarkt = pd.read_csv(RAW / "github_sources" / "transfermarkt" / "premier_league" / "2025.csv")

    print("Building master player list (Kaggle player_stats backbone + FPL enrichment)...")
    master = build_master_list(kaggle_ps, fpl_elo, kaggle_fpl, resolve_team)
    print(f"  {len(master)} players; {master['fpl_player_id'].notna().sum()} with an FPL id match")

    print("\nMatching FBref onto master...")
    fbref_matched = _match_source_onto_master(master, fbref, "player", "team")
    print(f"  {fbref_matched['match_method'].value_counts().to_dict()}")

    print("\nMatching Transfermarkt (arrivals only) onto master...")
    arrivals = transfermarkt[transfermarkt["movement"] == "in"].drop_duplicates(
        subset=["player_name", "club"])
    tm_matched = _match_source_onto_master(master, arrivals, "player_name", "club")
    print(f"  {tm_matched['match_method'].value_counts().to_dict()}")

    # --- Assemble the final table ---
    out = master.copy()

    fbref_cols = ["player_id", "player", "team"] + [c for c in fbref.columns
                  if c not in ("league", "season", "team", "player")]
    fbref_slim = fbref_matched[fbref_matched["match_method"] != "unresolved"][
        [c for c in fbref_cols if c in fbref_matched.columns]
    ].add_prefix("fbref_").rename(columns={"fbref_player_id": "player_id"})
    out = out.merge(fbref_slim, on="player_id", how="left")

    tm_slim = tm_matched[tm_matched["match_method"] != "unresolved"][
        ["player_id", "market_value", "fee", "age", "nationality", "position", "pos"]
    ].add_prefix("tm_").rename(columns={"tm_player_id": "player_id"})
    out = out.merge(tm_slim, on="player_id", how="left")

    fpl_slim = kaggle_fpl.rename(columns={"player_id": "fpl_player_id"}).add_prefix("fpl_").rename(
        columns={"fpl_fpl_player_id": "fpl_player_id"}
    )
    out = out.merge(fpl_slim, on="fpl_player_id", how="left")

    out_path = OUT_DIR / "players_master.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {len(out)} players -> {out_path}")
    print(f"  with FBref stats: {out['fbref_player'].notna().sum() if 'fbref_player' in out else 0}")
    print(f"  with Transfermarkt market value: {out['tm_market_value'].notna().sum() if 'tm_market_value' in out else 0}")
    print(f"  with FPL points/ICT data: {out['fpl_player_name'].notna().sum() if 'fpl_player_name' in out else 0}")


if __name__ == "__main__":
    main()
