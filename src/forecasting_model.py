"""
Workload forecaster: predicts CPU utilisation and request rate
HORIZON_STEPS minutes ahead from lag/rolling/time-of-day features.

MODEL CHOICE (read this before your viva):
The review deck lists "LSTM / LightGBM" as candidate architectures. This
implementation uses LightGBM (gradient-boosted trees), not an LSTM,
because:
  1. It is one of the two architectures your own literature survey already
     names (slide 4, BIDACV 2025) -- so this is a documented choice, not a
     deviation from your proposal.
  2. It trains in seconds on a laptop CPU with no GPU, which matters for a
     project you need to demo live and re-run reproducibly on any machine.
  3. On tabular, lag-feature-based time series like this one, gradient
     boosting is a strong, well-established baseline that is frequently
     competitive with recurrent networks -- and is far less prone to
     silently failing to converge in a short training run.
An LSTM is a legitimate extension (see README's "Future Work" and the
optional src/lstm_model.py stub) but is NOT required for the core pipeline
to be honest, complete, or defensible.
"""

import os
import joblib
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src import config


def _lgb_params():
    return dict(
        objective="regression",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=config.RANDOM_SEED,
        verbosity=-1,
    )


class WorkloadForecaster:
    """Two independent LightGBM regressors: one for future CPU, one for
    future request rate. Kept separate (rather than one multi-output model)
    because LightGBM's native multi-output support is limited and the two
    targets have different scales/noise characteristics."""

    def __init__(self, feature_columns):
        self.feature_columns = feature_columns
        self.model_cpu = lgb.LGBMRegressor(**_lgb_params())
        self.model_req = lgb.LGBMRegressor(**_lgb_params())

    def fit(self, train_df, val_df):
        X_train = train_df[self.feature_columns]
        X_val = val_df[self.feature_columns]

        self.model_cpu.fit(
            X_train, train_df["target_cpu"],
            eval_set=[(X_val, val_df["target_cpu"])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        self.model_req.fit(
            X_train, train_df["target_req"],
            eval_set=[(X_val, val_df["target_req"])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        return self

    def predict(self, df):
        X = df[self.feature_columns]
        return self.model_cpu.predict(X), self.model_req.predict(X)

    def evaluate(self, test_df):
        pred_cpu, pred_req = self.predict(test_df)
        true_cpu = test_df["target_cpu"].to_numpy()
        true_req = test_df["target_req"].to_numpy()

        # Persistence baseline: "future value = current value" -- the
        # standard, honest baseline any forecaster must beat to justify
        # itself. Using the naive/persistence baseline (rather than only
        # comparing against a paper's reported numbers) is what makes the
        # RMSE improvement claim defensible on THIS trace.
        naive_cpu = test_df["cpu_util"].to_numpy()
        naive_req = test_df["request_rate"].to_numpy()

        def rmse(a, b):
            return float(np.sqrt(mean_squared_error(a, b)))

        metrics = {
            "cpu_rmse": rmse(true_cpu, pred_cpu),
            "cpu_mae": float(mean_absolute_error(true_cpu, pred_cpu)),
            "cpu_rmse_normalized": rmse(true_cpu, pred_cpu) / 100.0,
            "cpu_naive_rmse": rmse(true_cpu, naive_cpu),
            "req_rmse": rmse(true_req, pred_req),
            "req_mae": float(mean_absolute_error(true_req, pred_req)),
            "req_naive_rmse": rmse(true_req, naive_req),
        }
        metrics["cpu_rmse_improvement_pct"] = 100 * (
            1 - metrics["cpu_rmse"] / metrics["cpu_naive_rmse"]
        )
        metrics["req_rmse_improvement_pct"] = 100 * (
            1 - metrics["req_rmse"] / metrics["req_naive_rmse"]
        )
        return metrics

    def save(self, path=None):
        path = path or os.path.join(config.MODELS_DIR, "forecaster.joblib")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path=None):
        path = path or os.path.join(config.MODELS_DIR, "forecaster.joblib")
        return joblib.load(path)
