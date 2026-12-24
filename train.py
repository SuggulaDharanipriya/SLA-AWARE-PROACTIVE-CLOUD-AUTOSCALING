"""
Step 1 of the pipeline: generate the synthetic trace (if missing), build
features, train the forecasting model + anomaly detector, and save both to
outputs/models/.

Run:
    python train.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.preprocessing import build_dataset
from src.forecasting_model import WorkloadForecaster
from src.anomaly_detector import AnomalyDetector


def main():
    t0 = time.time()

    if not os.path.exists(config.RAW_DATA_PATH):
        print("No trace found -- generating synthetic workload trace...")
        from data.generate_workload import generate_trace
        os.makedirs(config.DATA_DIR, exist_ok=True)
        generate_trace().to_csv(config.RAW_DATA_PATH, index=False)
    else:
        print(f"Using existing trace at {config.RAW_DATA_PATH}")

    print("Building features + train/val/test split...")
    train_df, val_df, test_df, feature_columns = build_dataset()
    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}  "
          f"features={len(feature_columns)}")

    print("\nTraining workload forecaster (LightGBM)...")
    forecaster = WorkloadForecaster(feature_columns).fit(train_df, val_df)
    metrics = forecaster.evaluate(test_df)
    print("  Forecast metrics on held-out test period:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")
    forecaster_path = forecaster.save()
    print(f"  Saved -> {forecaster_path}")

    print("\nTraining anomaly detector (Isolation Forest)...")
    detector = AnomalyDetector().fit(train_df)
    detector_path = detector.save()
    print(f"  Saved -> {detector_path}")

    print(f"\nDone in {time.time() - t0:.1f}s. Next: python run_simulation.py")


if __name__ == "__main__":
    main()
