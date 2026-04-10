import csv
from models import Prediction


def save_predictions(pred_data: list, output_file_name: str):
    """
    Saves final predictions to CSV in required format:
    user_id, business_id, prediction

    Competition: this was inline in main() mixed with orchestration.
    Production: isolated here so you can:
    - unit test output format independently
    - swap output destination (S3, database) without touching main()
    - add output validation in one place

    Competition output requirement (Vocareum):
    header must be exactly "user_id,business_id,prediction"
    any typo in header = zero points even if predictions are correct
    isolated here so format is defined once, never duplicated.

    Production: predictions would not go to a local CSV file.
    Instead write directly to:
    - S3 bucket for batch prediction jobs
    - database table for real-time serving
    - Kafka topic for streaming predictions
    Local CSV is fine for competition — wrong for production.
    """
    header = ["user_id", "business_id", "prediction"]

    try:
        with open(output_file_name, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(pred_data)

        print(f"Predictions saved to {output_file_name} "
              f"({len(pred_data):,} rows)")

        # Production validation not applied here (time constraint):
        # 1. row count check — saved rows should match input pred_data
        #    e.g. assert saved_count == len(pred_data)
        # 2. prediction range check — all values should be 1.0 to 5.0
        #    clipping in trainer.py handles this but verify here too
        #    defense in depth — never trust upstream to be correct
        #    e.g. assert all(1.0 <= row[2] <= 5.0 for row in pred_data)
        # 3. duplicate check — same (user, business) pair appearing twice
        #    would corrupt evaluation metrics
        #    e.g. pairs = [(r[0], r[1]) for r in pred_data]
        #    assert len(pairs) == len(set(pairs)), "duplicate pairs found"
        # 4. format check — user_id and business_id should be non-empty
        #    strings, prediction should be a float not None or NaN
        #    e.g. assert all(r[0] and r[1] and r[2] is not None
        #                    for r in pred_data)

    except Exception as e:
        print(f"Error saving predictions to {output_file_name}: {e}")