"""
Download the 3 Kaggle datasets for the Match Outcome Predictor, Player Value Analyzer,
and AI Scout models.

These are Premier-League-specific (none of the 3 cover the other top-5 leagues or the
Champions League) — they supplement, not replace, football-data.co.uk + the basic FBref
stats + the GitHub sources (see fetch_github_sources.py) which cover all 6 competitions.

Datasets (all require a free Kaggle account + API token — see SETUP below):
  - marcohuiii/english-premier-league-epl-match-data-2000-2025   (Match Outcome Predictor)
  - sananmuzaffarov/epl-2025-26-player-stats-gw1-31               (Player Value Analyzer, AI Scout)
  - calvinrostanto/fantasy-premier-league-2025-2026                (AI Scout)

SETUP REQUIRED (one-time, free, same as fetch_fifa_ratings.py if you set that up earlier):
    1. Free Kaggle account: https://www.kaggle.com
    2. kaggle.com -> profile picture -> Settings -> API -> "Create New Token"
    3. Place the downloaded kaggle.json at:
         Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json
         macOS/Linux: ~/.kaggle/kaggle.json
    4. `pip install kaggle` (already in requirements.txt)

NOTE ON RUNNING THIS: run locally, not in the Anthropic sandbox (Kaggle's API isn't on
the sandbox's allowed-domains list).

Usage:
    python fetch_kaggle_epl_datasets.py
    python fetch_kaggle_epl_datasets.py --only match_data player_stats
"""

import argparse
import zipfile
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "kaggle"

DATASETS = {
    "match_data": "marcohuiii/english-premier-league-epl-match-data-2000-2025",
    "player_stats": "sananmuzaffarov/epl-202526-player-stats-gw131",
    "fpl": "calvinrostanto/fantasy-premier-league-2025-2026",
}


def fetch(name: str, slug: str) -> bool:
    """Returns True on success, False on failure (never raises -- see main())."""
    import kaggle  # imported here so the file still parses without the dep installed

    dest = OUTPUT_DIR / name
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {slug} ...")
    try:
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(slug, path=str(dest), unzip=False)
    except Exception as exc:  # noqa: BLE001 - deliberately broad: a bad slug, a 403 for
        # not having accepted that dataset's rules on its Kaggle page, a network hiccup,
        # etc. can all raise different exception types here. We want to print whichever
        # one actually happened and move on to the next dataset either way, not let any
        # single failure kill the rest of the run (that's the bug this replaced).
        print(f"  [fail] {name} ({slug}): {exc}")
        print(f"  -> if this says 403/Forbidden, visit https://www.kaggle.com/datasets/{slug} "
              f"in your browser once and accept its terms, then re-run this script.")
        print(f"  -> if this says 404/Not Found, the slug may have changed -- search "
              f"kaggle.com for the dataset and update DATASETS in this file.")
        return False

    zip_path = dest / f"{slug.split('/')[-1]}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            zf.extractall(dest)
        print(f"  [ok] extracted {len(names)} file(s) to {dest}")
        return True
    else:
        print(f"  [warn] expected zip not found — check {dest} manually "
              f"(the dataset slug may have changed; verify on kaggle.com)")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=list(DATASETS.keys()), default=None)
    args = parser.parse_args()

    names = args.only or list(DATASETS.keys())
    results = {name: fetch(name, DATASETS[name]) for name in names}

    failed = [name for name, ok in results.items() if not ok]
    if failed:
        print(f"\n{len(failed)} of {len(names)} dataset(s) failed: {failed}")
        print("Re-run with --only " + " ".join(failed) + " once fixed, instead of "
              "re-downloading the ones that already succeeded.")


if __name__ == "__main__":
    main()
