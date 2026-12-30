"""
Fetch historical Premier League match results + betting odds from football-data.co.uk.

WHY THIS SOURCE: football-data.co.uk publishes free, no-auth CSVs per season per league,
going back ~20+ seasons, including full-time/half-time scores, shots, corners, cards,
fouls, AND closing/opening odds from several bookmakers. This is the backbone for our
match predictor's historical training data (results + the "extra" markets: cards, fouls,
corners) and gives us a built-in benchmark (bookmaker odds) to compare our model against.

NOTE ON RUNNING THIS: Anthropic's sandbox network is restricted to package registries
and GitHub, so this script cannot be executed inside that environment. Run it locally
(e.g. in PyCharm) with `python fetch_football_data_co_uk.py`. It writes one CSV per
season into data/raw/football_data_co_uk/.

Usage:
    python fetch_football_data_co_uk.py --start-season 2015 --end-season 2026
"""

import argparse
import sys
import time
from pathlib import Path

import requests

# football-data.co.uk codes leagues by short strings; E0 = English Premier League.
# (Kept as a dict so this same script extends cleanly to the other 4 leagues later:
#  E0=EPL, SP1=La Liga, I1=Serie A, D1=Bundesliga, F1=Ligue 1)
LEAGUE_CODE = "E0"
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season_code}/{league_code}.csv"

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "football_data_co_uk"


def season_to_code(start_year: int) -> str:
    """2024 -> '2425' (their season-code format: start-year + end-year, 2 digits each)."""
    end_year = (start_year + 1) % 100
    return f"{start_year % 100:02d}{end_year:02d}"


def fetch_season(start_year: int, league_code: str = LEAGUE_CODE, timeout: int = 20) -> Path | None:
    season_code = season_to_code(start_year)
    url = BASE_URL.format(season_code=season_code, league_code=league_code)
    dest = OUTPUT_DIR / f"{league_code}_{start_year}_{start_year + 1}.csv"

    resp = requests.get(url, timeout=timeout)
    if resp.status_code != 200 or len(resp.content) < 500:
        # A too-small or non-200 response usually means that season/league combo
        # doesn't exist yet (e.g. you asked for a season that hasn't started).
        print(f"  [skip] {url} -> status {resp.status_code}, {len(resp.content)} bytes")
        return None

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    print(f"  [ok]   {dest.name} ({len(resp.content):,} bytes)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-season", type=int, default=1993,
                         help="First season's start year, e.g. 1993 for 1993/94 (the "
                              "earliest season football-data.co.uk has -- note it only "
                              "has final scores that far back, no HT scores/shots/cards/"
                              "odds; those start appearing in later-90s seasons)")
    parser.add_argument("--end-season", type=int, default=2026,
                         help="Last season's start year, e.g. 2026 for 2026/27")
    parser.add_argument("--league-code", type=str, default=LEAGUE_CODE,
                         help="football-data.co.uk league code (E0=EPL, SP1=La Liga, "
                              "I1=Serie A, D1=Bundesliga, F1=Ligue 1)")
    args = parser.parse_args()

    print(f"Fetching {args.league_code} seasons {args.start_season}-{args.end_season}...")
    ok, skipped = 0, 0
    for year in range(args.start_season, args.end_season + 1):
        result = fetch_season(year, args.league_code)
        ok += result is not None
        skipped += result is None
        time.sleep(1)  # be polite to the server

    print(f"\nDone. {ok} seasons downloaded, {skipped} skipped.")
    if ok == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
