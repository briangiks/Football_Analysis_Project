"""
Build the canonical, cleaned match-level dataset for the Match Outcome Predictor.

Produces two files in data/processed/:
  - matches_historical.csv : every played match from football-data.co.uk (1993/94-
    present), team names resolved to one canonical identity, ready for feature
    engineering + model training.
  - matches_upcoming.csv   : future (unplayed) fixtures the model will actually be
    asked to predict. football-data.co.uk's current-season file only contains
    matches already played (confirmed: 0 unplayed rows as of writing), so this
    comes from FPL-Elo-Insights's per-gameweek fixtures.csv instead, which already
    tracks the full 2026/27 schedule through gameweek 38.

Why not use the Kaggle "english-premier-league-epl-match-data-2000-2025" dataset
here: checked directly against what football-data.co.uk already covers -- Kaggle's
2000/01-2024/25 range is a strict subset of football-data.co.uk's 1993/94-2026/27
coverage, and its columns (no referee, no odds) are a subset too. It adds nothing,
so it's left out of this build rather than merged in for no benefit.

Usage:
    python src/data_cleaning/build_match_dataset.py
"""

import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from team_names import resolve_team

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FD_DIR = PROJECT_ROOT / "data" / "raw" / "football_data_co_uk"
FPL_ELO_DIR = PROJECT_ROOT / "data" / "raw" / "github_sources" / "fpl_elo"
OUT_DIR = PROJECT_ROOT / "data" / "processed"


def _read_fd_csv_robust(path: Path) -> pd.DataFrame:
    """
    football-data.co.uk's own files aren't internally consistent enough for
    pandas' strict C parser:
      - The earliest seasons (e.g. 1993/94) only recorded Div/Date/Teams/FT
        score/result -- every other column is blank, and some files have
        trailing fully-blank junk rows after the last real match.
      - A few mid-2000s seasons (e.g. 2003/04, 2004/05) added extra bookmaker
        odds columns PARTWAY through the season file itself, so later rows
        have more fields than the header does.
    Both are handled the same way: parse by row with the csv module (which
    doesn't enforce a fixed field count), truncate a too-long row to the
    header's length (we have no column name for the extra trailing odds data
    anyway, so there's nothing meaningful to keep), pad a too-short row with
    blanks, and drop rows that are entirely blank (the junk trailing rows).
    """
    # Files are inconsistently encoded across the ~30 years they span -- some are
    # plain latin1, some are UTF-8 with a BOM (which, read as latin1, mangles the
    # first header cell into "ï»¿Div" instead of "Div", silently splitting what
    # should be one column into two). Try utf-8-sig first (strips a BOM if present,
    # reads plain UTF-8 fine if not) and only fall back to latin1 if that fails.
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            lines = fh.readlines()
    except UnicodeDecodeError:
        with open(path, encoding="latin1", newline="") as fh:
            lines = fh.readlines()

    reader = csv.reader(lines)
    header = next(reader)
    n = len(header)
    rows = []
    for row in reader:
        if not any(cell.strip() for cell in row):
            continue  # fully-blank junk row
        if len(row) > n:
            row = row[:n]
        elif len(row) < n:
            row = row + [""] * (n - len(row))
        rows.append(row)
    df = pd.DataFrame(rows, columns=header)
    # Early seasons' headers have many blank placeholder column names (e.g.
    # "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,,,,,,,...") for stats that
    # weren't tracked yet -- those columns hold nothing, so drop them.
    return df.loc[:, df.columns != ""]


def _resolve_column(df: pd.DataFrame, col: str, unresolved_log: list) -> pd.Series:
    resolved, methods = [], []
    for raw in df[col]:
        canonical, method = resolve_team(raw)
        resolved.append(canonical)
        methods.append(method)
        if canonical is None:
            unresolved_log.append(raw)
    return pd.Series(resolved, index=df.index), pd.Series(methods, index=df.index)


def build_historical() -> pd.DataFrame:
    files = sorted(FD_DIR.glob("E0_*.csv"))
    if not files:
        raise FileNotFoundError(f"No football-data.co.uk files found in {FD_DIR}")

    frames = []
    unresolved = []
    for f in files:
        df = _read_fd_csv_robust(f)
        df["season"] = f.stem.replace("E0_", "").replace("_", "/")
        df["home_team"], df["home_match_method"] = _resolve_column(df, "HomeTeam", unresolved)
        df["away_team"], df["away_match_method"] = _resolve_column(df, "AwayTeam", unresolved)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    # format="mixed": date strings use DD/MM/YY in older seasons, DD/MM/YYYY in
    # newer ones -- "mixed" parses each element against whichever format fits,
    # instead of guessing once for the whole column (which triggers a warning).
    combined["match_date"] = pd.to_datetime(combined["Date"], dayfirst=True,
                                             format="mixed", errors="coerce")

    if unresolved:
        print(f"  [warn] {len(unresolved)} unresolved team name(s) across all seasons: "
              f"{sorted(set(unresolved))}")
    else:
        print("  all team names resolved cleanly")

    bad_dates = combined["match_date"].isna().sum()
    if bad_dates:
        print(f"  [warn] {bad_dates} row(s) have an unparseable Date -- check these manually")

    return combined


def build_upcoming() -> pd.DataFrame:
    teams_path = FPL_ELO_DIR / "data" / "2026-2027" / "teams.csv"
    if not teams_path.exists():
        print(f"  [warn] {teams_path} not found -- skipping upcoming fixtures "
              f"(run fetch_github_sources.py first)")
        return pd.DataFrame()

    teams = pd.read_csv(teams_path)[["id", "name"]].rename(columns={"id": "team_id"})

    gw_dir = FPL_ELO_DIR / "data" / "2026-2027" / "By Gameweek"
    rows = []
    for gw_folder in sorted(gw_dir.glob("GW*")):
        fx_path = gw_folder / "fixtures.csv"
        if not fx_path.exists():
            continue
        fx = pd.read_csv(fx_path)
        fx = fx[fx["finished"] == False].copy()  # noqa: E712 - pandas bool column, not a plain bool
        if fx.empty:
            continue
        fx["gameweek_folder"] = gw_folder.name
        rows.append(fx)

    if not rows:
        print("  no upcoming (unplayed) fixtures found in FPL-Elo-Insights")
        return pd.DataFrame()

    upcoming = pd.concat(rows, ignore_index=True, sort=False)
    upcoming = upcoming.merge(teams, left_on="home_team", right_on="team_id", how="left") \
                       .rename(columns={"name": "home_team_name"}).drop(columns="team_id")
    upcoming = upcoming.merge(teams, left_on="away_team", right_on="team_id", how="left") \
                       .rename(columns={"name": "away_team_name"}).drop(columns="team_id")

    unresolved = []
    upcoming["home_team"], _ = _resolve_column(upcoming.rename(columns={"home_team_name": "HomeTeam"}),
                                                "HomeTeam", unresolved)
    upcoming["away_team"], _ = _resolve_column(upcoming.rename(columns={"away_team_name": "AwayTeam"}),
                                                "AwayTeam", unresolved)
    # NaN here just means "this side is a non-PL club this source doesn't track"
    # (expected -- FPL-Elo-Insights only covers PL clubs' own fixtures), not a
    # real resolution failure. Only flag genuine unresolved strings.
    genuinely_unresolved = sorted({u for u in unresolved if isinstance(u, str) and u.strip()})
    if genuinely_unresolved:
        print(f"  [warn] {len(genuinely_unresolved)} genuinely unresolved team name(s): "
              f"{genuinely_unresolved}")

    both_sides_known = upcoming.dropna(subset=["home_team", "away_team"], how="any")
    both_sides_unknown = upcoming["home_team"].isna() & upcoming["away_team"].isna()
    print(f"  {len(upcoming)} unplayed fixture rows found: {len(both_sides_known)} with both "
          f"sides being PL clubs, {(~both_sides_unknown).sum() - len(both_sides_known)} with "
          f"one known PL side, {both_sides_unknown.sum()} with neither side known "
          f"(dropped -- not usable for prediction, and these are the source of what looked "
          f"like duplicate rows: distinct unknown-vs-unknown fixtures that happen to share a "
          f"kickoff time get flagged identical once both team names are NaN)")
    upcoming = upcoming[~both_sides_unknown].reset_index(drop=True)

    # One-sided rows (a PL club's non-domestic fixture, e.g. Champions League/cup,
    # where the opponent's raw ID is a real club but FPL-Elo-Insights has no name
    # mapping for anything outside the 20 current PL clubs -- confirmed by checking
    # every teams.csv in the repo). These aren't a Premier-League-vs-Premier-League
    # match, so they're not a valid Match Outcome Predictor target as-is; flag them
    # explicitly rather than leaving it as an implicit NaN for later code to guess at.
    upcoming["is_pl_vs_pl"] = upcoming["home_team"].notna() & upcoming["away_team"].notna()
    one_sided = (~upcoming["is_pl_vs_pl"]).sum()
    if one_sided:
        print(f"  {one_sided} row(s) flagged is_pl_vs_pl=False -- one side is a known PL club "
              f"with a genuine fixture, but the opponent is outside this source's coverage "
              f"(same gap as the Champions League issue flagged earlier). Kept in the output "
              f"(useful for schedule/fixture-congestion features later) but NOT a valid "
              f"home-vs-away prediction target until we find an opponent-name source.")

    # Many rows have only one side filled in (the FPL-tracked club) -- this source
    # only covers Premier League clubs' own fixtures, not a full neutral schedule,
    # so we don't actually lose anything by keeping those as-is; a later join against
    # openfootball could fill the other side if needed.
    return upcoming


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Building matches_historical.csv ...")
    historical = build_historical()
    historical.to_csv(OUT_DIR / "matches_historical.csv", index=False)
    print(f"  wrote {len(historical)} rows -> {OUT_DIR / 'matches_historical.csv'}")

    print("\nBuilding matches_upcoming.csv ...")
    upcoming = build_upcoming()
    if not upcoming.empty:
        upcoming.to_csv(OUT_DIR / "matches_upcoming.csv", index=False)
        print(f"  wrote {len(upcoming)} rows -> {OUT_DIR / 'matches_upcoming.csv'}")


if __name__ == "__main__":
    main()
