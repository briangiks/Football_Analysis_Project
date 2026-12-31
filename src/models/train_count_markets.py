"""
Train count-based models for cards, fouls, and corners (and goals, as a bonus
check) that support ANY over/under threshold from one trained model per stat,
instead of a separate classifier per line.

Why this replaces the fixed-threshold classifiers in train_match_outcome.py
for these markets: total cards/fouls/corners are count data (non-negative
integers), which a Negative Binomial regression models directly -- predict
one expected count (mu) per match, then get P(over/under ANY line) from the
distribution's CDF. Checked the mean/variance ratio on real data first before
picking this over plain Poisson: cards 1.32, fouls 1.52, corners 1.19, goals
1.05 -- all moderately overdispersed except goals (the well-known result that
football goals are close to Poisson-distributed), so Negative Binomial is the
right choice for the first three; goals keeps its separate binary classifier
in train_match_outcome.py (already beats the bookmaker there) but is included
here too as a bonus free byproduct of the same technique, for comparison.

Usage:
    python src/models/train_count_markets.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"

TEST_SEASON = "2025/2026"
# home_h2h_ppg and away_h2h_ppg are excluded here on purpose -- they're
# strongly correlated (one side's head-to-head points and the other's are
# largely complementary within the same fixture: 3+0 or 1+1), which was
# causing a rank-deficient design matrix. Replaced below with a single
# h2h_diff contrast feature that carries the same signal without the
# redundancy, rather than just dropping one of the two and losing information.
FEATURE_PREFIXES = ("home_form_", "away_form_", "home_elo_pre", "away_elo_pre",
                    "home_rest_days", "away_rest_days")

# A handful of realistic lines per stat to validate against -- including some
# never trained on as a fixed threshold anywhere, to demonstrate the actual
# point of this approach (arbitrary lines from one model).
VALIDATION_LINES = {
    "total_cards": [2.5, 3.5, 4.5, 5.5],
    "total_fouls": [15.5, 18.5, 21.5, 24.5],
    "total_corners": [8.5, 9.5, 10.5, 11.5],
    "total_goals": [1.5, 2.5, 3.5],
}


def load_data():
    df = pd.read_csv(PROCESSED / "match_features.csv", low_memory=False)
    df["match_date"] = pd.to_datetime(df["match_date"])
    for col in ["HY", "AY", "HR", "AR", "HF", "AF", "HC", "AC", "FTHG", "FTAG"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["total_cards"] = df["HY"] + df["AY"] + 2 * df["HR"] + 2 * df["AR"]
    df["total_fouls"] = df["HF"] + df["AF"]
    df["total_corners"] = df["HC"] + df["AC"]
    df["total_goals"] = df["FTHG"] + df["FTAG"]
    df["h2h_diff"] = df["home_h2h_ppg"] - df["away_h2h_ppg"]

    # form_matches_available is excluded here -- it's constant (always 5.0)
    # once rows without a full rolling window are dropped below, so it
    # carries zero information for the model but DOES add a redundant
    # dimension to the design matrix. Confirmed directly: this plus
    # home/away_h2h_ppg's collinearity were jointly the entire rank
    # deficiency (26 columns, rank 24 -- exactly a deficiency of 2).
    feature_cols = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)
                    and "matches_available" not in c] + ["h2h_diff"]
    df = df.dropna(subset=feature_cols)
    return df, feature_cols


def fit_negative_binomial(train_df: pd.DataFrame, feature_cols: list, target: str):
    """
    Returns (model, scaler, alpha). Two numerical problems had to be fixed to
    get here, not just one:
      1. Unscaled features (Elo ~1500 vs h2h_ppg ~0-3) caused overflow in
         exp() during MLE -- fixed by standardizing features first.
      2. Even after scaling, jointly estimating alpha (dispersion) and the
         regression coefficients via statsmodels' full discrete NegativeBinomial
         MLE hit a singular Hessian -- genuine multicollinearity among the 26
         features, not just a scale issue. Fixed by NOT jointly estimating
         alpha via that route at all: fit a Poisson GLM first (IRLS, doesn't
         need Hessian inversion, much more stable), estimate alpha from the
         Poisson residuals via the standard NB2 method-of-moments estimator,
         then refit as a GLM with a NegativeBinomial family at that FIXED
         alpha -- GLM/IRLS handles a fixed-alpha NB fit robustly, where the
         joint MLE version didn't.
    """
    data = train_df.dropna(subset=[target])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[feature_cols])
    X = sm.add_constant(pd.DataFrame(X_scaled, columns=feature_cols, index=data.index))
    y = data[target]

    poisson_model = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    mu_poisson = poisson_model.predict(X)
    # NB2 method-of-moments dispersion estimator: Var(y) = mu + alpha*mu^2
    alpha = max(((y - mu_poisson) ** 2 - mu_poisson).mean() / (mu_poisson ** 2).mean(), 1e-4)

    nb_model = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
    return nb_model, scaler, alpha


def predict_mu(model, scaler, df: pd.DataFrame, feature_cols: list) -> np.ndarray:
    X_scaled = scaler.transform(df[feature_cols])
    X = sm.add_constant(pd.DataFrame(X_scaled, columns=feature_cols, index=df.index),
                         has_constant="add")
    X = X[model.params.index]  # GLM's params are just the coefficients, no "alpha" mixed in
    return model.predict(X)


def over_under_probability(mu: np.ndarray, alpha: float, line: float) -> np.ndarray:
    """P(count > line) under a Negative Binomial(mu, alpha) per match. Works
    for ANY line, not just ones seen during training -- that's the whole
    point: one fitted model answers every possible over/under question."""
    n = 1 / alpha
    p = n / (n + mu)
    return 1 - nbinom.cdf(np.floor(line), n, p)


def evaluate_target(train_df, test_df, feature_cols, target):
    model, scaler, alpha = fit_negative_binomial(train_df, feature_cols, target)
    mu_test = predict_mu(model, scaler, test_df, feature_cols)
    actual = test_df[target].values

    print(f"\n=== {target} (Negative Binomial, alpha={alpha:.3f}) ===")
    print(f"  mean predicted mu: {mu_test.mean():.2f}  |  actual mean: "
          f"{pd.Series(actual).mean():.2f}  (should be close -- a calibration check)")

    for line in VALIDATION_LINES[target]:
        prob_over = over_under_probability(mu_test, alpha, line)
        pred = (prob_over >= 0.5).astype(int)
        actual_over = (actual > line).astype(int)
        acc = accuracy_score(actual_over, pred)
        ll = log_loss(actual_over, prob_over, labels=[0, 1])
        # Sanity flag: a line far from the mean should give lopsided accuracy
        # in the OBVIOUS direction (almost-always-over or almost-always-under)
        # -- if accuracy is bad on an extreme line, something's still wrong.
        print(f"  line {line:5}: accuracy={acc:.3f}  log_loss={ll:.3f}  "
              f"(mean prob_over={prob_over.mean():.2f}, actual over-rate={actual_over.mean():.2f})")

    return model, scaler, alpha


def main():
    df, feature_cols = load_data()
    train_df = df[df["season"] < TEST_SEASON]
    test_df = df[df["season"] == TEST_SEASON]
    print(f"Train: {len(train_df)} matches | Test ({TEST_SEASON}): {len(test_df)} matches")

    models = {}
    for target in ["total_cards", "total_fouls", "total_corners", "total_goals"]:
        model, scaler, alpha = evaluate_target(train_df, test_df, feature_cols, target)
        models[target] = {"model": model, "scaler": scaler, "alpha": alpha}

    import pickle
    models_dir = PROJECT_ROOT / "data" / "processed" / "trained_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "count_market_models.pkl", "wb") as f:
        pickle.dump({"models": models, "feature_cols": feature_cols}, f)
    print(f"\nSaved all 4 count models -> {models_dir / 'count_market_models.pkl'}")


if __name__ == "__main__":
    main()
