import math
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


def calculate_rmse_from_files(test_processed_path: str, output_file_name: str):
    """
    Calculates RMSE and error distribution by comparing ground truth
    ratings against model predictions.

    Only used during validation — when we have ground truth ratings
    to compare against. In competition this was yelp_val.csv where
    we knew the true ratings locally but submitted predictions to
    Vocareum for official scoring.

    Competition: this was inline in main() — mixed with orchestration
    logic, impossible to test independently.
    Production: isolated here so you can:
    - unit test RMSE calculation with known inputs
    - swap evaluation metric (MAE, NDCG) without touching pipeline
    - call from a monitoring job to evaluate model drift over time

    Production monitoring not applied here (time constraint):
    - track RMSE over time → sudden increase = model degradation
    - alert if RMSE crosses threshold → automatic retraining trigger
    - log error distribution per user segment → some user groups
      may have much higher error than overall RMSE suggests
      e.g. new users (cold start) vs veteran users
    """
    try:
        # load ground truth ratings and predictions
        test_df = pd.read_csv(test_processed_path)
        pred_df = pd.read_csv(output_file_name)

        if "rating" not in test_df.columns:
            print("Warning: rating column missing — cannot evaluate.")
            return

        # merge on user_id + business_id to align predictions
        # with ground truth — order may differ between files
        merged_df = pd.merge(
            test_df[["user_id", "business_id", "rating"]],
            pred_df[["user_id", "business_id", "prediction"]],
            on=["user_id", "business_id"],
            how="inner"
        )
        # Production validation not applied here (time constraint):
        # merged row count should equal test row count
        # if fewer rows merged → some predictions missing
        # e.g. assert len(merged_df) == len(test_df), \
        #     f"Missing predictions: {len(test_df) - len(merged_df)} pairs"

        merged_df.dropna(subset=["rating"], inplace=True)

        if merged_df.empty:
            print("Warning: no matching rows found for evaluation.")
            return

        actual    = merged_df["rating"]
        predicted = merged_df["prediction"]

        # RMSE — penalizes large errors more than small ones
        # a prediction of 3.0 when truth is 5.0 hurts more than
        # ten predictions off by 0.5 each
        # this is why we used Optuna to minimize RMSE specifically
        rmse = math.sqrt(mean_squared_error(actual, predicted))
        print(f"\nRMSE: {rmse:.6f}")
        # competition target: beat TA benchmark of 0.9800
        # our result: 0.974887 ✅

        # error distribution — breaks RMSE into 5 buckets
        # shows WHERE errors are concentrated
        # 74% within 1 star is strong for a 5-point scale
        merged_df["abs_error"] = abs(actual - predicted)
        bins   = [-np.inf, 1, 2, 3, 4, np.inf]
        labels = [">=0 and <1", ">=1 and <2",
                  ">=2 and <3", ">=3 and <4", ">=4"]

        merged_df["error_bucket"] = pd.cut(
            merged_df["abs_error"],
            bins=bins,
            labels=labels,
            right=False
        )

        distribution = (
            merged_df["error_bucket"]
            .value_counts()
            .sort_index()
        )

        print("\nError Distribution:")
        for label, count in distribution.items():
            pct = count / len(merged_df) * 100
            print(f"  {label}: {count:,} ({pct:.1f}%)")

        # Production: log these numbers to a monitoring dashboard
        # if >=0 and <1 bucket drops below 70% → model degrading
        # trigger retraining automatically

    except FileNotFoundError:
        print("Warning: prediction or test file not found.")
    except Exception as e:
        print(f"Error during evaluation: {e}")