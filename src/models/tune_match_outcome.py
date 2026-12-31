"""
Hyperparameter tuning + SHAP diagnostics for the Match Outcome Predictor
(FTR: H/D/A), completing the "feature selection, model comparison,
hyperparameter tuning, model diagnostics" plan for this specific model.

Tuning method: RandomizedSearchCV with TimeSeriesSplit, NOT a random K-fold --
this is time-series data, so cross-validation folds must respect chronological
order the same way the final train/test split does, or tuning would pick
hyperparameters that look good only because they leaked future information
within the CV folds themselves.

Diagnostics: SHAP values on the winning model, evaluated on the held-out test
season, to see which features actually drive predictions (not just how
accurate the model is in aggregate).

Usage:
    python src/models/tune_match_outcome.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from train_match_outcome import load_data, bookmaker_benchmark, TEST_SEASON

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "data" / "processed" / "reports"

LABEL_ORDER = ["A", "D", "H"]
LABEL_TO_IDX = {l: i for i, l in enumerate(LABEL_ORDER)}


def tune_xgboost(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5, 10],
    }
    base = xgb.XGBClassifier(objective="multi:softprob", num_class=3,
                              eval_metric="mlogloss", random_state=42)
    search = RandomizedSearchCV(
        base, param_grid, n_iter=40, scoring="neg_log_loss",
        cv=TimeSeriesSplit(n_splits=5), random_state=42, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"  Best XGBoost params: {search.best_params_}")
    print(f"  Best CV log_loss: {-search.best_score_:.4f}")
    return search.best_estimator_


def tune_logistic_regression(X_train, y_train):
    param_grid = {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    base = LogisticRegression(max_iter=1000)
    search = RandomizedSearchCV(
        base, param_grid, n_iter=6, scoring="neg_log_loss",
        cv=TimeSeriesSplit(n_splits=5), random_state=42, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"  Best LogisticRegression params: {search.best_params_}")
    print(f"  Best CV log_loss: {-search.best_score_:.4f}")
    return search.best_estimator_


def main():
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    df, feature_cols = load_data()
    train_df = df[df["season"] < TEST_SEASON]
    test_df = df[df["season"] == TEST_SEASON]

    X_train_raw = train_df[feature_cols]
    y_train = train_df["FTR"].map(LABEL_TO_IDX)
    X_test_raw = test_df[feature_cols]
    y_test = test_df["FTR"].map(LABEL_TO_IDX)

    print("=== Tuning XGBoost (TimeSeriesSplit CV, 40 random configs) ===")
    xgb_model = tune_xgboost(X_train_raw, y_train)
    xgb_proba = xgb_model.predict_proba(X_test_raw)
    xgb_preds = xgb_model.predict(X_test_raw)
    xgb_acc, xgb_ll = accuracy_score(y_test, xgb_preds), log_loss(y_test, xgb_proba)
    print(f"  Tuned XGBoost on held-out test: accuracy={xgb_acc:.3f}  log_loss={xgb_ll:.3f}")

    print("\n=== Tuning Logistic Regression (TimeSeriesSplit CV) ===")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    lr_model = tune_logistic_regression(X_train_scaled, y_train)
    lr_proba = lr_model.predict_proba(X_test_scaled)
    lr_preds = lr_model.predict(X_test_scaled)
    lr_acc, lr_ll = accuracy_score(y_test, lr_preds), log_loss(y_test, lr_proba)
    print(f"  Tuned LogisticRegression on held-out test: accuracy={lr_acc:.3f}  log_loss={lr_ll:.3f}")

    bm = bookmaker_benchmark(test_df)
    print(f"\n=== Comparison vs untuned baseline and bookmaker ===")
    print(f"  Untuned baseline (from train_match_outcome.py): accuracy=0.487  log_loss=1.040")
    print(f"  Tuned XGBoost:                                  accuracy={xgb_acc:.3f}  log_loss={xgb_ll:.3f}")
    print(f"  Tuned LogisticRegression:                        accuracy={lr_acc:.3f}  log_loss={lr_ll:.3f}")
    print(f"  Bookmaker:                                       accuracy={bm['accuracy']:.3f}  log_loss={bm['log_loss']:.3f}")

    winner = "xgboost" if xgb_ll < lr_ll else "logistic_regression"
    print(f"\nWinner after tuning: {winner}")

    print(f"\n=== SHAP diagnostics on the winning model ({winner}), evaluated on the "
          f"held-out test season ===")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if winner == "xgboost":
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_test_raw)
        # Multi-class XGBoost: shap_values is (n_samples, n_features, n_classes)
        # in recent SHAP versions -- average absolute impact across classes to
        # get one overall importance ranking per feature, rather than picking
        # just one class arbitrarily.
        if isinstance(shap_values, list):
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        else:
            mean_abs = np.abs(shap_values).mean(axis=(0, 2)) if shap_values.ndim == 3 \
                else np.abs(shap_values).mean(axis=0)
    else:
        explainer = shap.LinearExplainer(lr_model, X_train_scaled)
        shap_values = explainer.shap_values(X_test_scaled)
        mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0) \
            if isinstance(shap_values, list) else np.abs(shap_values).mean(axis=0)

    importance = pd.Series(mean_abs, index=feature_cols).sort_values(ascending=False)
    print("\nTop 15 features by mean |SHAP value| (averaged across H/D/A classes):")
    for feat, val in importance.head(15).items():
        print(f"  {feat:30} {val:.4f}")

    importance.to_csv(REPORTS_DIR / "match_outcome_shap_importance.csv", header=["mean_abs_shap"])
    print(f"\nFull SHAP importance table -> {REPORTS_DIR / 'match_outcome_shap_importance.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        importance.head(15).sort_values().plot(kind="barh")
        plt.xlabel("Mean |SHAP value| (avg across H/D/A classes)")
        plt.title(f"Match Outcome Predictor -- feature importance ({winner}, tuned)")
        plt.tight_layout()
        plot_path = REPORTS_DIR / "match_outcome_shap_importance.png"
        plt.savefig(plot_path, dpi=120)
        print(f"Plot saved -> {plot_path}")
    except Exception as exc:  # noqa: BLE001 -- plotting is a nice-to-have, not critical
        print(f"  [note] could not save plot: {exc}")

    return winner, xgb_model, lr_model, scaler, X_test_raw, X_test_scaled, feature_cols, test_df


if __name__ == "__main__":
    main()
