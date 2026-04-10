import os
import sys
import time
import traceback
import collections
import collections.abc

from pyspark import SparkConf, SparkContext

from config import Path
from pipeline import process_data
from modeling.trainer import train_predict_model
from modeling.evaluator import calculate_rmse_from_files
from utils import save_predictions

# handle collections compatibility across Python versions
# pyspark 3.1.2 uses collections.Mapping which was moved to
# collections.abc in Python 3.10+
# competition ran on Python 3.6 on Vocareum — this guard kept it safe
if not hasattr(collections, "Mapping"):
    collections.Mapping = collections.abc.Mapping


def main(folder_path: str, test_file_name: str, output_file_name: str):
    """
    Orchestrates the full pipeline:
    1. Initialize SparkContext
    2. Process data  (Spark layer)
    3. Train model   (local ML layer)
    4. Save predictions
    5. Evaluate RMSE (validation only)
    6. Cleanup

    Competition: all of this plus feature engineering plus model training
    was in one 500-line file — impossible to read, test, or maintain.
    Production: main() should only orchestrate. Every step is
    delegated to a focused module. main() reads like a table of contents.

    SparkContext lifecycle managed here — one place to initialize,
    one place to stop. Competition had the same pattern but buried
    inside 500 lines making it hard to see the lifecycle clearly.

    Production: SparkContext would not be initialized here at all.
    It would be managed by a cluster manager (YARN, Kubernetes)
    and injected into the pipeline as a dependency.
    main() would just call process_data(sc, ...) with an externally
    managed sc — not create and destroy it itself.
    """
    overall_start = time.time()
    sc = None

    try:
        # Step 1: initialize SparkContext
        # try with 4g memory first — Vocareum cap is 4GB
        # fall back to default if 4g allocation fails
        print("Initializing SparkContext...")
        conf = SparkConf().setAppName("yelp-recommender-pipeline")
        try:
            conf.set("spark.driver.memory", "4g") \
                .set("spark.executor.memory", "4g")
            sc = SparkContext(conf=conf)
            sc.setLogLevel("ERROR")
            print("SparkContext initialized with 4g memory.")
        except Exception:
            print("4g memory failed — using default settings.")
            conf = SparkConf().setAppName("yelp-recommender-pipeline")
            sc = SparkContext(conf=conf)
            sc.setLogLevel("ERROR")

        # Production: SparkContext would be externally managed
        # e.g. on YARN: sc = SparkContext.getOrCreate()
        # on Kubernetes: managed by spark-operator
        # main() would never call SparkContext() directly

        # Step 2: Spark layer
        # reads 6 raw Yelp files, builds feature dicts,
        # assembles 25-feature vectors, saves processed CSVs
        # everything in this step runs distributed on cluster
        print("\n--- Stage 1: Data Processing (Spark) ---")
        process_data(folder_path, test_file_name, sc)

        # Step 3: local ML layer
        # reads processed CSVs, trains XGBoost, returns predictions
        # everything in this step runs on driver machine only
        print("--- Stage 2: Model Training (Local) ---")
        pred_data = train_predict_model(
            Path.yelp_train_processed,
            Path.yelp_test_processed
        )

        # Step 4: save predictions and evaluate
        if pred_data is not None:
            print("--- Stage 3: Save + Evaluate ---")
            save_predictions(pred_data, output_file_name)

            # evaluate only when ground truth available (validation mode)
            # for final grading test file has no ratings — evaluator
            # will exit gracefully with "rating column missing" warning
            calculate_rmse_from_files(
                Path.yelp_test_processed,
                output_file_name
            )
        else:
            print("Prediction generation failed — check trainer logs.")

    except Exception as e:
        print(f"Pipeline failed: {e}")
        traceback.print_exc()

    finally:
        # Step 5: cleanup — always runs even if pipeline fails
        # stop SparkContext safely
        if sc:
            try:
                if not sc._jsc.sc().isStopped():
                    print("\nStopping SparkContext...")
                    sc.stop()
                else:
                    print("\nSparkContext already stopped.")
            except Exception as e:
                print(f"Error stopping SparkContext: {e}")

        # remove intermediate processed CSV files
        # these are temporary — pipeline creates them, model reads them
        # no reason to keep them after pipeline completes
        # Production: these would never exist as local files
        # pipeline would write to S3, trainer would read from S3
        # nothing to clean up locally
        for path in [Path.yelp_train_processed, Path.yelp_test_processed]:
            try:
                if os.path.exists(path):
                    os.remove(path)
                    print(f"Cleaned up: {path}")
            except OSError as e:
                print(f"Error removing {path}: {e}")

        elapsed = time.time() - overall_start
        print(f"\nTotal execution time: {elapsed:.2f}s")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            "Usage: spark-submit main.py "
            "<folder_path> <test_file_name> <output_file_name>"
        )
        sys.exit(1)

    main(sys.argv[1], sys.argv[2], sys.argv[3])