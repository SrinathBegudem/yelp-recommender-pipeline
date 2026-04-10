from dataclasses import dataclass, field
from typing import List


class Path:
    """
    Temporary file paths for intermediate processed data.

    Competition: flat filenames written to the working directory — fine for
    a single Vocareum run, but collides if two jobs run simultaneously.
    Production: write to S3/HDFS with job-id prefixed paths so parallel
    runs never overwrite each other.
    """
    yelp_train_processed: str = "yelp_train_processed_final_21f.csv"
    yelp_test_processed: str = "yelp_test_processed_final_21f.csv"


class ModelConfig:
    """
    XGBoost hyperparameters and feature configuration.

    Parameters were found via 500+ Optuna trials run locally — heavy
    regularization (lambda=68.7, min_child_weight=112) was the key insight
    that pushed RMSE from 0.98 to 0.974.

    Competition: hardcoded params are fine — model is trained once and submitted.
    Production: these belong in a config file (YAML/JSON) or a model registry
    like MLflow so params are versioned alongside model artifacts.
    """
    # Columns dropped before training.
    # SHAP analysis showed these 4 user-business review features caused
    # overfitting — they leak information specific to the training pairs.
    features_to_drop: List[str] = [
        "ub_review_avg_stars",
        "ub_useful_votes",
        "ub_funny_votes",
        "ub_cool_votes",
    ]

    drop_cols: List[str] = ["user_id", "business_id", "rating"] + features_to_drop

    # Best params from 500+ Optuna trials.
    # High lambda + min_child_weight = strong regularization to prevent
    # overfitting on sparse user-business interaction features.
    params: dict = {
        "learning_rate": 0.01843630531111744,
        "n_estimators": 1200,
        "max_depth": 11,
        "min_child_weight": 112,
        "gamma": 0.8252496439150409,
        "subsample": 0.9537964027679018,
        "colsample_bytree": 0.352705973553061,
        "lambda": 68.75749748337805,
        "alpha": 0.19199863219597071,
        "random_state": 2020,
        "n_jobs": -1,
        "objective": "reg:linear",
    }

    pred_cols: List[str] = ["user_id", "business_id", "prediction"]
