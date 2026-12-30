"""
Fetch Premier League player + team stats from FBref using the `soccerdata` package.

WHY THIS SOURCE: FBref has the deepest free stat set per player — passing, dribbling,
defensive actions, aerial duels, shot-creating actions, progressive carries, etc.
This is the attribute data the PLAYER RECOMMENDER model will run similarity on, and
it's the source for per-match/per-player stats on the "browse past matches" feature.

`soccerdata` handles FBref's scraping politely (caching, rate limiting, correct table
parsing) instead of us hand-rolling BeautifulSoup against a site that can change its
HTML at any time. Install it via requirements.txt: `pip install soccerdata`.

NOTE ON RUNNING THIS: same as the other acquisition script — run it locally, not in
Anthropic's sandbox (network restricted). First run will be slow (soccerdata caches
pages to disk after that, in ~/soccerdata/data by default).

Usage:
    python fetch_fbref.py --seasons 2223 2324 2425 2526
"""

import argparse
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "fbref"

# Stat groups FBref still publishes, per single league. This used to also include
# passing/passing_types/defense/possession, available only on FBref's "Big 5 European
# Leagues Combined" pages — but FBref removed those entirely site-wide on 20 Jan 2026
# (data-rights dispute with Stats Perform/Opta), so there is no URL, league parameter,
# or combination of the two that still returns them. Not attempting that fetch anymore.
# (Not currently needed anyway — the active model scope is Match Outcome Predictor,
# Player Value Analyzer, and AI Scout, none of which require FBref's deep passing/
# defense/possession tables; this basic tier is still useful for goals/assists/shots/
# cards/aerials/goalkeeping.)
SINGLE_LEAGUE_STAT_TYPES = ["standard", "shooting", "misc", "keeper"]


def fetch_season(league: str, season: str) -> dict[str, pd.DataFrame]:
    import soccerdata as sd  # imported here so the file still parses without the dep installed

    frames = {}
    fbref = sd.FBref(leagues=league, seasons=season)
    for stat_type in SINGLE_LEAGUE_STAT_TYPES:
        try:
            df = fbref.read_player_season_stats(stat_type=stat_type)
            frames[stat_type] = df
            print(f"  [ok]   {league} {season} / {stat_type}: {len(df)} rows")
        except Exception as exc:  # noqa: BLE001 - some tables can legitimately 404 for a season
            print(f"  [skip] {league} {season} / {stat_type}: {exc}")
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--league", type=str, default="ENG-Premier League",
                         help="soccerdata league name, e.g. 'ENG-Premier League'")
    parser.add_argument("--seasons", nargs="+", default=["2223", "2324", "2425", "2526"],
                         help="FBref season codes, e.g. 2425 for 2024/25")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for season in args.seasons:
        print(f"Fetching FBref data: {args.league} {season}...")
        frames = fetch_season(args.league, season)
        for stat_type, df in frames.items():
            dest = OUTPUT_DIR / f"{args.league.replace(' ', '_')}_{season}_{stat_type}.csv"
            df.to_csv(dest)
            print(f"  wrote {dest.name}")


if __name__ == "__main__":
    main()
