"""
Pull the free, GitHub-hosted data sources for this project via a shallow git clone.

These need nothing but git — no Kaggle account, no API keys, no scraping. Unlike the
Kaggle/datahub-dependent scripts, these CAN be run from literally anywhere with git +
internet access, including Anthropic's sandbox (which is how these were first verified).

Sources pulled:
  - olbauday/FPL-Elo-Insights  : official FPL data + Opta-like match stats + Elo ratings,
                                  auto-refreshed twice daily, tracks the CURRENT season,
                                  and (bonus) also includes Champions League matches for
                                  Premier League clubs, broken down by gameweek, with
                                  shots/momentum/per-minute-xG files.
  - vaastav/Fantasy-Premier-League : historical FPL seasons with Understat xG/xA already
                                  scraped and committed by the community (fills the gap
                                  left by the broken live Understat scraper).
  - eordo/transfermarkt-data  : real transfer fees + market values, Premier League, La
                                  Liga, Bundesliga, Serie A, Ligue 1 (+ a few others),
                                  1992/93 through the current season.
  - openfootball/* repos      : free public-domain match results AND future (unplayed)
                                  fixtures for England, Germany, Spain, Italy domestic
                                  leagues, confirmed for the current 2026/27 season.
                                  NOTE: the "of_france" clone is actually openfootball's
                                  general "Europe" repo (misc smaller countries) -- Ligue 1
                                  is nested inside it at france/2026-27_fr1.txt, not at
                                  the top level. NOTE on Champions League: the dedicated
                                  "of_champions_league" repo is one season stale (latest
                                  folder is 2025-26) -- current-season UCL fixtures are
                                  only available, partially, via FPL-Elo-Insights's
                                  "By Tournament/Champions League" folder, and only for
                                  Premier League clubs' matches, not the full competition.

Usage:
    python fetch_github_sources.py
    python fetch_github_sources.py --only fpl_elo transfermarkt   # just some sources
"""

import argparse
import shutil
import subprocess
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "github_sources"

REPOS = {
    "fpl_elo": "https://github.com/olbauday/FPL-Elo-Insights.git",
    "vaastav_fpl": "https://github.com/vaastav/Fantasy-Premier-League.git",
    "transfermarkt": "https://github.com/eordo/transfermarkt-data.git",
    "of_england": "https://github.com/openfootball/eng-england.git",
    "of_germany": "https://github.com/openfootball/deutschland.git",
    "of_spain": "https://github.com/openfootball/espana.git",
    "of_italy": "https://github.com/openfootball/italy.git",
    "of_france": "https://github.com/openfootball/france.git",
    "of_champions_league": "https://github.com/openfootball/champions-league.git",
}


def clone_or_update(name: str, url: str, timeout: int = 600) -> None:
    dest = OUTPUT_DIR / name
    if dest.exists():
        print(f"  [skip] {name} already present at {dest} (delete the folder to re-pull)")
        return
    print(f"  cloning {name} from {url} (timeout {timeout}s)...")
    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(dest)],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        # Don't let one slow/large repo take the rest of the run down with it --
        # clean up the partial clone and move on; just re-run the script afterwards
        # to retry this one (already-completed sources are skipped automatically).
        print(f"  [fail] {name}: timed out after {timeout}s -- re-run this script to retry "
              f"just this source (others already done will be skipped)")
        shutil.rmtree(dest, ignore_errors=True)
        return
    if result.returncode != 0:
        print(f"  [fail] {name}: {result.stderr.strip()[-300:]}")
        shutil.rmtree(dest, ignore_errors=True)
    else:
        print(f"  [ok]   {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=list(REPOS.keys()), default=None,
                         help="Pull only these sources instead of all of them")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    names = args.only or list(REPOS.keys())
    # vaastav's repo has years of per-gameweek, per-player history -- give it more room
    # before giving up than the smaller repos get.
    timeouts = {"vaastav_fpl": 900}
    for name in names:
        clone_or_update(name, REPOS[name], timeout=timeouts.get(name, 600))

    print(f"\nDone. Data is in {OUTPUT_DIR}/<source_name>/ as each repo's native file layout.")
    print("These are deliberately NOT committed to git (see .gitignore) — re-run this "
          "script instead of checking them in; they're each pulled fresh and some are "
          "sizeable (FPL-Elo-Insights alone is ~180MB across seasons).")


if __name__ == "__main__":
    main()
