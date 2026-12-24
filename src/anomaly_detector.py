"""
Unsupervised anomaly filter (Isolation Forest), matching the review deck's
proposed objective 2: "filter out transient noise, bad requests, or DDoS
anomalies before triggering unnecessary scaling."

Trained WITHOUT the is_anomaly label -- that column exists only so
evaluate.py can later check precision/recall against the ground truth used
to generate the synthetic anomalies. This mirrors the real deployment
setting, where you would not have anomaly labels either.
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from src import config

ANOMALY_FEATURES = [
    "cpu_util", "mem_util", "request_rate",
    "cpu_util_rate_of_change", "request_rate_rate_of_change",
    "cpu_util_accel", "request_rate_accel",
]


class AnomalyDetector:
    def __init__(self, contamination=config.ANOMALY_CONTAMINATION):
        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=config.RANDOM_SEED,
        )
        self.features = ANOMALY_FEATURES

    def fit(self, train_df):
        X = train_df[self.features].to_numpy()
        self.model.fit(X)
        return self

    def predict(self, df):
        """Returns a boolean array: True where the point is flagged
        anomalous (i.e. should NOT be trusted to trigger a scaling
        decision)."""
        X = df[self.features].to_numpy()
        raw = self.model.predict(X)  # -1 = anomaly, 1 = normal
        return raw == -1

    def score(self, df):
        X = df[self.features].to_numpy()
        return -self.model.score_samples(X)  # higher = more anomalous

    def save(self, path=None):
        path = path or os.path.join(config.MODELS_DIR, "anomaly_detector.joblib")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path=None):
        path = path or os.path.join(config.MODELS_DIR, "anomaly_detector.joblib")
        return joblib.load(path)
