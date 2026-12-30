# Football Analysis Project

A personal data science / ML project covering the Champions League and Europe's top 5
leagues (Premier League, La Liga, Serie A, Bundesliga, Ligue 1).

## Current active scope (3 models)

1. **Match Outcome Predictor** -- win/draw/loss (and related markets) from historical
   results + odds.
2. **Player Value Analyzer** -- estimates a player's "fair" value from performance/age/
   position and compares it to their actual market value, to flag bargains/overpays.
3. **AI Scout** -- given a club's roster, identifies squad needs and uses an LLM
   (Claude API) to generate a scouting report ranking potential transfer targets.

Also planned, using data already in hand (see "Extra feature ideas" below): Home
Advantage Calculator, Schedule Difficulty Calculator, a Red Card Impact model
(coarse version), and an Expected Points Tracker.

A broader Player Recommender / similarity-engine model and the EA Sports FC ratings
dataset were explored earlier but are **not** part of the current active scope.

## Data sources

| Source | Covers | How to get it | Used for |
|---|---|---|---|
| football-data.co.uk | Results, odds, cards/fouls -- all top-5 leagues | `fetch_football_data_co_uk.py` (run locally) | Match Outcome Predictor |
| FBref (via `soccerdata`) | Basic stats only (goals/assists/shots/cards/aerials/keeping) -- see note below | `fetch_fbref.py` (run locally) | Match Outcome Predictor, Player Value Analyzer |
| Kaggle: marcohuiii EPL match data | EPL match results 2000-2025 | `fetch_kaggle_epl_datasets.py` (run locally, needs Kaggle token) | Match Outcome Predictor |
| Kaggle: sananmuzaffarov EPL player stats | EPL player stats, current season by gameweek | `fetch_kaggle_epl_datasets.py` (run locally) | Player Value Analyzer, AI Scout |
| Kaggle: calvinrostanto FPL data | Fantasy Premier League 2025/26 | `fetch_kaggle_epl_datasets.py` (run locally) | AI Scout |
| `olbauday/FPL-Elo-Insights` (GitHub) | Current-season FPL + Opta-like match stats + Elo ratings + Champions League matches (for PL clubs) | `fetch_github_sources.py` (**I can run this myself**, no account needed) | AI Scout, Expected Points Tracker |
| `vaastav/Fantasy-Premier-League` (GitHub) | Historical FPL seasons + Understat xG/xA (pre-scraped) | `fetch_github_sources.py` (**I can run this myself**) | Expected Points Tracker |
| `eordo/transfermarkt-data` (GitHub) | Real transfer fees + market values, all top-5 leagues, 1992/93-present | `fetch_github_sources.py` (**I can run this myself**) | Player Value Analyzer |
| `openfootball/*` (GitHub) | Match results for England/Germany/Spain/Italy/France domestic leagues AND Champions League (fills the gap football-data.co.uk leaves) | `fetch_github_sources.py` (**I can run this myself**) | Match Outcome Predictor (Champions League + other leagues) |

**Note on datahub.io:** considered and skipped -- its "English Premier League" dataset is
explicitly sourced from football-data.co.uk itself, so it's the same data already covered
above, not an independent source. `fetch_football_data_co_uk.py` now defaults to
`--start-season 1993` (football-data.co.uk's earliest season) so there's no coverage gap
from skipping it -- just note that 1993/94 only has final scores, no HT scores/shots/
cards/odds (those start appearing in later-90s seasons).

**Why some sources need to run locally and others don't:** Anthropic's sandbox network
only reaches package registries and GitHub -- it can't reach Kaggle's API or
football-data.co.uk directly. So the GitHub-hosted sources (FPL-Elo-Insights, vaastav's
repo, transfermarkt-data, openfootball) can be pulled directly by me in this
conversation. The Kaggle datasets and football-data.co.uk still need you to run the
scripts locally and either keep working there or upload samples back for me to build
the cleaning pipeline against.

## Important data note: FBref lost its advanced stats (Jan 2026)

On January 20, 2026, FBref removed all advanced stats (passing, dribbling, defense,
possession, GCA) site-wide after its data provider (Stats Perform/Opta) ended the
arrangement -- this isn't fixable by scraping differently; the data is gone from the
source entirely, for every league, at every URL. FBref now only has goals/assists/
minutes, basic shots, cards/fouls/aerials, and goalkeeping -- that's what
`fetch_fbref.py` pulls now. This isn't currently a blocker for the active 3-model scope.

## Important data note: Understat live scraping dropped

The original `understatapi` package (and its maintained fork) both broke due to
Understat moving to AJAX-loaded pages. Rather than keep fighting that, Expected Points
Tracker now sources xG from `vaastav/Fantasy-Premier-League`'s pre-scraped historical
Understat data and `FPL-Elo-Insights`'s current-season xG-by-minute files instead.

## Champions League + top-5-league scope: confirmed feasible

football-data.co.uk covers all 5 domestic leagues but has **no Champions League data at
all**. That gap is filled by `openfootball/champions-league` (match results) and
`FPL-Elo-Insights`'s Champions League breakdown (for PL clubs' European matches,
including shots/momentum/per-minute xG). Between football-data.co.uk + FBref's basic
stats + transfermarkt-data, all 5 domestic leagues have a consistent backbone. The
Kaggle/FPL-specific sources (and the richer GitHub sources) add extra depth for the
Premier League specifically -- that imbalance is expected and fine for a personal
project, not a reason to narrow the scope to EPL-only.

## Extra feature ideas: status

| Idea | Status |
|---|---|
| Home Advantage Calculator | Planned -- no new data needed |
| Schedule Difficulty Calculator | Planned -- uses fixture dates + Elo ratings |
| Player Similarity Engine | Same as the (currently inactive) Player Recommender |
| Red Card Impact Model | Planned, coarse version only (match-level counts, not minute-specific) |
| Expected Points Tracker | Planned -- feasible now via vaastav/FPL-Elo-Insights xG data |
| Comeback Probability Calculator | Deferred -- FPL-Elo-Insights's momentum/xG-by-minute data may make this more feasible than first thought; revisit once we've looked at it |
| Substitution Impact Analyzer | Deferred -- same reason as above |
| Formation Recognition Model | Out of scope -- needs match video + computer vision, no free broad dataset |
| Formation Change Detector | Out of scope -- same reason |

## Running this locally in PyCharm

1. Clone the repo and open it as a PyCharm project.
2. Create a virtual environment (PyCharm usually prompts you).
3. `pip install -r requirements.txt`
4. Set up a free Kaggle API token (Settings -> API -> Create New Token on kaggle.com),
   save `kaggle.json` to `~/.kaggle/` (or `C:\Users\<you>\.kaggle\` on Windows).
5. Run the acquisition scripts:
   ```bash
   python src/data_acquisition/fetch_football_data_co_uk.py --end-season 2026
   # (defaults to --start-season 1993, the earliest football-data.co.uk has -- pass a
   # later year, e.g. --start-season 2000, if you'd rather skip the sparser early seasons)
   python src/data_acquisition/fetch_fbref.py --seasons 2223 2324 2425 2526
   python src/data_acquisition/fetch_kaggle_epl_datasets.py
   python src/data_acquisition/fetch_github_sources.py
   ```
   Each writes into `data/raw/<source>/`. These folders are gitignored by default.

## What each script does

- **`fetch_football_data_co_uk.py`** -- downloads one CSV per season per league from
  football-data.co.uk: scores, shots, corners, cards, fouls, bookmaker odds. Parameterized
  by `--league-code` (E0/SP1/I1/D1/F1) to cover all 5 leagues.
- **`fetch_fbref.py`** -- pulls FBref's remaining basic player season stats (standard,
  shooting, misc, keeper) via `soccerdata`.
- **`fetch_kaggle_epl_datasets.py`** -- downloads the 3 Kaggle datasets (EPL match data,
  EPL player stats, Fantasy Premier League) via the Kaggle API.
- **`fetch_github_sources.py`** -- shallow-clones the 4 GitHub-hosted sources
  (FPL-Elo-Insights, vaastav's historical FPL+Understat data, transfermarkt-data,
  openfootball's domestic-league + Champions League results).

## Next steps (not yet built)
- Data cleaning + name-matching pipeline (reconciling player/team names across sources)
- EDA notebook
- Feature engineering
- Match Outcome Predictor, Player Value Analyzer, AI Scout -- model training + comparison
- Home Advantage / Schedule Difficulty / Red Card Impact / Expected Points Tracker
- Frontend (Streamlit, planned)
