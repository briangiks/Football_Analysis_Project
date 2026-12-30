"""
Train the Match Outcome Predictor, including the "all seasons vs recent era"
training-range comparison the project plan called for, with evidence.

Targets: FTR (H/D/A, the core model), over_2_5 (total goals > 2.5), btts (both
teams to score). Built together from the start per project decision.

Evaluation discipline:
  - Chronological split: train strictly on past seasons, test on 2025/26 (the
    most recently COMPLETED season -- 2026/27 is still in progress as of
    writing and would give an incomplete, non-comparable test set).
  - A bookmaker benchmark (from B365 odds, de-vigged) is reported alongside
    every model -- "better than random" isn't the bar that matters here;
    "competitive with/better than the market" is.
  - Rows with incomplete rolling-feature history (a team's first few
    ever matches, before ROLLING_WINDOW prior games exist) are dropped
    rather than imputed -- there's enough data (12.8k matches) that this
    costs negligible coverage while avoiding made-up feature values.

Usage:
    python src/models/train_match_outcome.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"

TEST_SEASON = "2025/2026"
RECENT_ERA_START = "2015/2016"

# home_h2h_ppg/away_h2h_ppg and form_matches_available are excluded/replaced
# here for the same reason found while building train_count_markets.py: the
# h2h pair is strongly collinear (one side's points and the other's are
# largely complementary within a fixture), and form_matches_available is
# constant (always 5.0) once rows without a full rolling window are dropped
# below. Together these caused a rank-deficient design matrix there; sklearn's
# regularized LogisticRegression and tree-based XGBoost tolerate that without
# erroring, which is why this script never visibly broke the way the
# statsmodels-based one did -- but the redundancy was silently present here
# too, so it's cleaned up the same way for consistency.
FEATURE_PREFIXES = ("home_form_", "away_form_", "home_elo_pre", "away_elo_pre",
                    "home_rest_days", "away_rest_days")


def load_data() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "match_features.csv", low_memory=False)
    df["match_date"] = pd.to_datetime(df["match_date"])

    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df["total_goals"] = df["FTHG"] + df["FTAG"]
    df["over_2_5"] = (df["total_goals"] > 2.5).astype(int)
    df["btts"] = ((df["FTHG"] > 0) & (df["FTAG"] > 0)).astype(int)

    for col in ["HY", "AY", "HR", "AR", "HF", "AF"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Cards line (yellow=1, red=2, a standard weighting) and fouls line chosen
    # near the real recent-era median/mean (checked: cards mean 3.74, fouls
    # median 21.5 from 2015/16+ data) so the split is close to balanced,
    # matching how bookmakers actually set these lines rather than an
    # arbitrary round number that'd make one class trivially dominant.
    df["total_cards"] = df["HY"] + df["AY"] + 2 * df["HR"] + 2 * df["AR"]
    df["over_4_5_cards"] = (df["total_cards"] > 4.5).astype(int)
    df["total_fouls"] = df["HF"] + df["AF"]
    df["over_21_5_fouls"] = (df["total_fouls"] > 21.5).astype(int)
    df["h2h_diff"] = df["home_h2h_ppg"] - df["away_h2h_ppg"]

    feature_cols = ([c for c in df.columns if c.startswith(FEATURE_PREFIXES)
                     and "matches_available" not in c] + ["h2h_diff"])
    before = len(df)
    df = df.dropna(subset=feature_cols + ["FTR"])
    print(f"Dropped {before - len(df)} rows with incomplete rolling history or missing result "
          f"({before} -> {len(df)})")
    return df, feature_cols


def bookmaker_benchmark(test_df: pd.DataFrame) -> dict:
    """De-vig the 1X2 odds (remove the bookmaker's overround) to get genuine
    implied probabilities, rather than just comparing raw inverse-odds, which
    overstates the market's true confidence."""
    inv = 1 / test_df[["B365H", "B365D", "B365A"]]
    probs = inv.div(inv.sum(axis=1), axis=0)
    probs.columns = ["H", "D", "A"]
    predicted = probs.idxmax(axis=1)
    actual = test_df["FTR"].values

    acc = accuracy_score(actual, predicted)
    label_order = ["A", "D", "H"]
    y_true_idx = test_df["FTR"].map({l: i for i, l in enumerate(label_order)})
    ll = log_loss(y_true_idx, probs[label_order].values)
    return {"accuracy": acc, "log_loss": ll}


def evaluate_ftr(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list,
                  model_name: str) -> dict:
    label_order = ["A", "D", "H"]
    label_to_idx = {l: i for i, l in enumerate(label_order)}
    X_train, y_train = train_df[feature_cols], train_df["FTR"].map(label_to_idx)
    X_test, y_test = test_df[feature_cols], test_df["FTR"].map(label_to_idx)

    if model_name == "logistic_regression":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_s, y_train)
        proba = model.predict_proba(X_test_s)
        preds = model.predict(X_test_s)
    else:  # xgboost
        model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                   objective="multi:softprob", num_class=3,
                                   eval_metric="mlogloss", random_state=42)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        preds = model.predict(X_test)

    return {"accuracy": accuracy_score(y_test, preds), "log_loss": log_loss(y_test, proba)}, model


def evaluate_binary_target(train_df: pd.DataFrame, test_df: pd.DataFrame,
                            feature_cols: list, target: str, model_name: str) -> dict:
    X_train, y_train = train_df[feature_cols], train_df[target]
    X_test, y_test = test_df[feature_cols], test_df[target]

    if model_name == "logistic_regression":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_s, y_train)
        proba = model.predict_proba(X_test_s)[:, 1]
    else:
        model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                   eval_metric="logloss", random_state=42)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]

    preds = (proba >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y_test, preds), "log_loss": log_loss(y_test, proba)}


def bookmaker_benchmark_binary(test_df: pd.DataFrame, target: str) -> dict:
    """Over/under 2.5 goals has its own market (B365>2.5/<2.5); BTTS doesn't
    have odds in this dataset at all, so there's no bookmaker comparison for
    it -- report what exists rather than fabricate a baseline for the other."""
    if target == "over_2_5" and {"B365>2.5", "B365<2.5"}.issubset(test_df.columns):
        inv_over = 1 / test_df["B365>2.5"]
        inv_under = 1 / test_df["B365<2.5"]
        prob_over = inv_over / (inv_over + inv_under)
        preds = (prob_over >= 0.5).astype(int)
        return {"accuracy": accuracy_score(test_df[target], preds),
                "log_loss": log_loss(test_df[target], prob_over)}
    return None


def main():
    df, feature_cols = load_data()
    print(f"Using {len(feature_cols)} features: {feature_cols}\n")

    test_df = df[df["season"] == TEST_SEASON]
    train_full = df[df["season"] < TEST_SEASON]
    train_recent = df[(df["season"] >= RECENT_ERA_START) & (df["season"] < TEST_SEASON)]
    print(f"Test season {TEST_SEASON}: {len(test_df)} matches")
    print(f"Train (all seasons, 1993/94-2024/25): {len(train_full)} matches")
    print(f"Train (recent era, {RECENT_ERA_START}-2024/25): {len(train_recent)} matches\n")

    print("=== Bookmaker benchmark (de-vigged B365 odds) ===")
    bm = bookmaker_benchmark(test_df)
    print(f"  accuracy={bm['accuracy']:.3f}  log_loss={bm['log_loss']:.3f}\n")

    print("=== Training-range comparison (evidence for all-seasons vs recent-era) ===")
    results = []
    for range_name, train_set in [("all_seasons", train_full), ("recent_era", train_recent)]:
        for model_name in ["logistic_regression", "xgboost"]:
            metrics, _ = evaluate_ftr(train_set, test_df, feature_cols, model_name)
            metrics.update(train_range=range_name, model=model_name, n_train=len(train_set))
            results.append(metrics)
            print(f"  {range_name:12} / {model_name:20} n={len(train_set):6} "
                  f"-> accuracy={metrics['accuracy']:.3f}  log_loss={metrics['log_loss']:.3f}")

    results_df = pd.DataFrame(results)
    best = results_df.sort_values("log_loss").iloc[0]
    print(f"\nBest by log_loss: {best['train_range']} / {best['model']} "
          f"(accuracy={best['accuracy']:.3f}, log_loss={best['log_loss']:.3f})")
    print(f"Bookmaker comparison: our best log_loss={best['log_loss']:.3f} vs "
          f"bookmaker log_loss={bm['log_loss']:.3f}")

    results_df.to_csv(PROCESSED / "match_outcome_training_range_comparison.csv", index=False)
    print(f"\nFull comparison table -> {PROCESSED / 'match_outcome_training_range_comparison.csv'}")

    # --- Goals (over/under 2.5) and BTTS, using the winning training range ---
    winning_range_name = best["train_range"]
    winning_train = train_full if winning_range_name == "all_seasons" else train_recent
    print(f"\n=== Goals (over 2.5) and BTTS, trained on the winning range ({winning_range_name}, "
          f"n={len(winning_train)}) ===")

    extra_results = []
    for target in ["over_2_5", "btts", "over_4_5_cards", "over_21_5_fouls"]:
        # Fouls/cards weren't tracked in the earliest seasons (same gap found
        # building matches_historical.csv back in Phase 2) -- filter NaN
        # target rows per-target rather than reuse the FTR-based dropna from
        # load_data(), which wouldn't catch this.
        train_t = winning_train.dropna(subset=[target])
        test_t = test_df.dropna(subset=[target])
        if test_t.empty or train_t.empty:
            print(f"  [{target}] skipped -- no rows with this target available in "
                  f"train and/or test range")
            continue
        dropped = len(winning_train) - len(train_t)
        if dropped:
            print(f"  [{target}] dropped {dropped} training rows with no data for this "
                  f"stat (older seasons didn't track it)")

        bm_binary = bookmaker_benchmark_binary(test_t, target)
        if bm_binary:
            print(f"  [{target}] bookmaker benchmark: accuracy={bm_binary['accuracy']:.3f}  "
                  f"log_loss={bm_binary['log_loss']:.3f}")
        else:
            print(f"  [{target}] no bookmaker odds available for this market in this dataset "
                  f"-- reporting model performance only, no market comparison")

        for model_name in ["logistic_regression", "xgboost"]:
            metrics = evaluate_binary_target(train_t, test_t, feature_cols, target, model_name)
            metrics.update(target=target, model=model_name, train_range=winning_range_name)
            extra_results.append(metrics)
            print(f"    {model_name:20} -> accuracy={metrics['accuracy']:.3f}  "
                  f"log_loss={metrics['log_loss']:.3f}")

    extra_df = pd.DataFrame(extra_results)
    extra_df.to_csv(PROCESSED / "match_goals_btts_results.csv", index=False)
    print(f"\nGoals/BTTS results -> {PROCESSED / 'match_goals_btts_results.csv'}")

    return results_df, extra_df, best, bm, df, feature_cols, test_df, train_full, train_recent


if __name__ == "__main__":
    main()
