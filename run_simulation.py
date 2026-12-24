"""
Step 2 of the pipeline: load the trained forecaster + anomaly detector, run
the reactive-vs-proactive comparison simulation on the held-out test period,
and write plots + a JSON report to outputs/.

Run:
    python run_simulation.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.preprocessing import build_dataset
from src.forecasting_model import WorkloadForecaster
from src.anomaly_detector import AnomalyDetector
from src.simulator import run_simulation, summarize
from src.evaluate import plot_scaling_comparison, plot_metric_bars, write_report
from src.experiments import run_experiments, write_experiment_outputs


def main():
    print("Loading trained models...")
    forecaster = WorkloadForecaster.load()
    detector = AnomalyDetector.load()

    print("Rebuilding test split...")
    _, _, test_df, _ = build_dataset()
    forecast_metrics = forecaster.evaluate(test_df)

    print(f"Simulating {len(test_df)} minutes "
          f"({len(test_df)/1440:.1f} days) of test traffic under both "
          f"policies...")
    results = run_simulation(test_df, forecaster, detector)
    summary = summarize(results)

    print("\n=== Simulation summary ===")
    print(json.dumps(summary, indent=2))

    plot1 = plot_scaling_comparison(results)
    plot2 = plot_metric_bars(summary)
    report_path = write_report(forecast_metrics, summary)
    results.to_csv(os.path.join(config.REPORTS_DIR, "simulation_timeseries.csv"),
                    index=False)

    print("\nRunning policy comparison + ablations on the same test workload...")
    train_df, val_df, _, _ = build_dataset()
    exp_report, _ = run_experiments(
        test_df, forecaster, detector, forecast_metrics,
        split_sizes={"train": len(train_df), "val": len(val_df), "test": len(test_df),
                     "purge_gap_rows": config.HORIZON_STEPS})
    for name, m in exp_report["policies"].items():
        print(f"  {name:38s} viol={m['sla_violation_count']:4d} "
              f"inst_min={m['instance_minutes']:6d} cost=${m['total_cost_usd_illustrative']:.2f} "
              f"up={m['scale_up_ops']} down={m['scale_down_ops']} osc={m['oscillations']}")
    exp_paths = write_experiment_outputs(exp_report)

    print(f"\nWrote:\n  {plot1}\n  {plot2}\n  {report_path}\n"
          f"  {os.path.join(config.REPORTS_DIR, 'simulation_timeseries.csv')}\n  " + "\n  ".join(exp_paths))


if __name__ == "__main__":
    main()
