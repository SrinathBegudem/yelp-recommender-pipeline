import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

from config import Path, ModelConfig


def train_predict_model(train_data_path: str, test_data_path: str):
    """
    Trains XGBoost on processed features and predicts val ratings.

    Runs entirely on driver machine — no Spark involved here.
    This is the local ML layer that sits after the Spark boundary
    in pipeline.py.

    Competition: this logic was inline in a single 500-line file —
    impossible to test in isolation, impossible to swap the model.
    Production: isolated here so you can:
    - unit test training logic independently
    - swap XGBoost for LightGBM or a neural net without touching pipeline
    - version the model separately from feature engineering

    Parameters came from 500+ Optuna trials run locally.
    High regularization (lambda=68.7, min_child_weight=112) was the
    key insight that pushed RMSE from 0.98 to 0.974.

    Production: these params belong in a config file or model registry
    like MLflow so they are versioned alongside model artifacts.
    When you retrain, old params are preserved for comparison.
    """
    start_time = time.time()
    print("Starting model training...")

    try:
        # Step 1: read processed CSVs saved by pipeline.py
        # these contain 25 features + user_id + business_id + rating
        train_df = pd.read_csv(train_data_path)
        test_df  = pd.read_csv(test_data_path)
        print(f"  Train shape: {train_df.shape}")
        print(f"  Test shape:  {test_df.shape}")

        # Production validation not applied here (time constraint):
        # 1. shape check — both should have exactly 27 columns
        #    if not, pipeline.py saved corrupted data
        #    e.g. assert train_df.shape[1] == 27
        # 2. rating check — train must have ratings, test must not
        #    e.g. assert train_df["rating"].notna().all()
        #    e.g. assert test_df["rating"].isna().all()
        # 3. feature drift check — mean/std of each feature should be
        #    similar between train and test
        #    large drift = distribution shift = predictions will be poor

        # Step 2: handle missing values and infinities
        # fillna(0) silently hides upstream NaN issues
        # Production: log which columns have NaN before filling
        # unexpected NaN in a column = upstream feature extractor bug
        train_df.fillna(0, inplace=True)
        test_df.fillna(0, inplace=True)
        train_df.replace([np.inf, -np.inf], 0, inplace=True)
        test_df.replace([np.inf, -np.inf], 0, inplace=True)

        # Step 3: drop columns not used for training
        # user_id, business_id → string IDs, not features
        # rating → target variable, not a feature
        # 4 ub_review features → SHAP showed these caused overfitting
        # they encode training-specific interactions that dont
        # generalize to val pairs the model has never seen
        X_train = train_df.drop(columns=ModelConfig.drop_cols)
        y_train = train_df["rating"]
        X_test  = test_df.drop(columns=ModelConfig.drop_cols)
        test_ids = test_df[["user_id", "business_id"]]

        print(f"  Training with {X_train.shape[1]} features.")
        # should print 21 — 25 total minus 4 dropped

        # Step 4: align column order between train and test
        # train and test must have identical column order for XGBoost
        # if pipeline.py ever changes feature order this line catches it
        X_test = X_test[X_train.columns.tolist()]

        # Step 5: MinMaxScaler — scale all features to 0-1 range
        # why scaling matters here:
        # usr_review_count ranges 0 → 10,000 (huge)
        # price_range      ranges 0 → 4      (tiny)
        # without scaling XGBoost tree splits are biased toward
        # high-magnitude features regardless of actual importance
        # scaling puts all features on equal footing
        #
        # Competition: fit on train, transform both train and test
        # this is correct — fitting on test would be data leakage
        # scaler learns the range from train data only
        print("  Scaling features...")
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)
        # Production: save scaler alongside model artifact
        # when serving predictions in production you need the
        # same scaler that was used during training
        # if scaler is lost, all predictions are wrong
        # e.g. joblib.dump(scaler, "artifacts/scaler.pkl")

        # Step 6: train XGBoost with Optuna-tuned parameters
        # 500+ trials to find these — key insights:
        # lambda=68.7 → strong L2 regularization prevents overfitting
        # min_child_weight=112 → requires many samples per leaf
        # both protect against sparse user-business interaction features
        print("  Training XGBoost...")
        model = XGBRegressor(**ModelConfig.params)
        model.fit(X_train_scaled, y_train)
        # Production: save model artifact for serving
        # e.g. model.save_model("artifacts/xgboost_model.json")
        # Production: log feature importances after training
        # sudden importance shift = upstream feature change worth investigating
        # e.g. importance_df = pd.DataFrame({
        #     "feature": X_train.columns,
        #     "importance": model.feature_importances_
        # }).sort_values("importance", ascending=False)

        # Step 7: predict and clip to valid rating range
        print("  Predicting...")
        y_pred = model.predict(X_test_scaled)

        # clip predictions to 1.0-5.0 — Yelp ratings are always in this range
        # XGBoost can predict outside this range (e.g. 5.3 or 0.8)
        # clipping prevents invalid output without changing model internals
        y_pred_clipped = np.clip(y_pred, 1.0, 5.0)

        # Step 8: format output
        output_df = test_ids.copy()
        output_df["prediction"] = y_pred_clipped
        pred_data = output_df.values.tolist()

    except FileNotFoundError:
        print(f"Error: processed file not found. Run pipeline.py first.")
        return None
    except Exception as e:
        import traceback
        print(f"Error during training: {e}")
        traceback.print_exc()
        return None

    elapsed = time.time() - start_time
    print(f"Training complete: {elapsed:.2f}s\n")
    return pred_data