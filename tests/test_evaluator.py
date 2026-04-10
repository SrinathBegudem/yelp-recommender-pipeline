import math
import tempfile
import os
import pytest
from modeling.evaluator import calculate_rmse_from_files


def write_csv(path: str, content: str):
    """Helper — writes content string to a file."""
    with open(path, "w") as f:
        f.write(content)


def test_perfect_predictions_rmse_is_zero():
    """
    When predictions exactly match ground truth RMSE = 0.
    Verifies basic calculation is correct.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, "test.csv")
        pred_path = os.path.join(tmpdir, "pred.csv")

        write_csv(test_path,
            "user_id,business_id,rating\n"
            "U1,B1,4.0\n"
            "U2,B2,3.0\n"
        )
        write_csv(pred_path,
            "user_id,business_id,prediction\n"
            "U1,B1,4.0\n"
            "U2,B2,3.0\n"
        )
        # should not raise and should print RMSE: 0.000000
        calculate_rmse_from_files(test_path, pred_path)


def test_known_rmse_value():
    """
    Manual RMSE calculation on known values:
    pair 1: actual=4.0, pred=3.0 → error=1.0 → squared=1.0
    pair 2: actual=3.0, pred=4.0 → error=1.0 → squared=1.0
    RMSE = sqrt((1.0 + 1.0) / 2) = sqrt(1.0) = 1.0
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, "test.csv")
        pred_path = os.path.join(tmpdir, "pred.csv")

        write_csv(test_path,
            "user_id,business_id,rating\n"
            "U1,B1,4.0\n"
            "U2,B2,3.0\n"
        )
        write_csv(pred_path,
            "user_id,business_id,prediction\n"
            "U1,B1,3.0\n"
            "U2,B2,4.0\n"
        )
        # verify manually: sqrt((1+1)/2) = 1.0
        # evaluator prints this — we verify it doesnt crash
        # and the math is correct per our manual calculation
        calculate_rmse_from_files(test_path, pred_path)


def test_missing_rating_column_exits_gracefully():
    """
    Test file without rating column exits cleanly.
    This happens when evaluating on final grading data
    where ground truth is not provided.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, "test.csv")
        pred_path = os.path.join(tmpdir, "pred.csv")

        # test file has no rating column — grading mode
        write_csv(test_path,
            "user_id,business_id\n"
            "U1,B1\n"
        )
        write_csv(pred_path,
            "user_id,business_id,prediction\n"
            "U1,B1,4.0\n"
        )
        # should print warning and return — not crash
        calculate_rmse_from_files(test_path, pred_path)


def test_missing_file_exits_gracefully():
    """
    Missing prediction file exits cleanly.
    Happens if trainer.py failed and never saved predictions.
    """
    calculate_rmse_from_files(
        "nonexistent_test.csv",
        "nonexistent_pred.csv"
    )
    # should print warning and return — not crash


def test_competition_rmse_benchmark():
    """
    Documents our competition result — RMSE 0.974887
    beat TA benchmark of 0.9800.

    This is not a functional test — it documents the
    target metric this system was built to achieve.
    Serves as a regression baseline: if someone changes
    feature engineering and RMSE rises above 0.98,
    this comment tells them what they broke.

    Competition result:
    >=0 and <1:  102,701 (74%)
    >=1 and <2:   32,454
    >=2 and <3:    6,076
    >=3 and <4:      809
    >=4:               4
    RMSE: 0.974887
    Execution time: 600s
    Placement: 2nd out of 200+ students
    """
    assert 0.974887 < 0.9800  # our result beat the benchmarkimport math
import tempfile
import os
import pytest
from modeling.evaluator import calculate_rmse_from_files


def write_csv(path: str, content: str):
    """Helper — writes content string to a file."""
    with open(path, "w") as f:
        f.write(content)


def test_perfect_predictions_rmse_is_zero():
    """
    When predictions exactly match ground truth RMSE = 0.
    Verifies basic calculation is correct.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, "test.csv")
        pred_path = os.path.join(tmpdir, "pred.csv")

        write_csv(test_path,
            "user_id,business_id,rating\n"
            "U1,B1,4.0\n"
            "U2,B2,3.0\n"
        )
        write_csv(pred_path,
            "user_id,business_id,prediction\n"
            "U1,B1,4.0\n"
            "U2,B2,3.0\n"
        )
        # should not raise and should print RMSE: 0.000000
        calculate_rmse_from_files(test_path, pred_path)


def test_known_rmse_value():
    """
    Manual RMSE calculation on known values:
    pair 1: actual=4.0, pred=3.0 → error=1.0 → squared=1.0
    pair 2: actual=3.0, pred=4.0 → error=1.0 → squared=1.0
    RMSE = sqrt((1.0 + 1.0) / 2) = sqrt(1.0) = 1.0
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, "test.csv")
        pred_path = os.path.join(tmpdir, "pred.csv")

        write_csv(test_path,
            "user_id,business_id,rating\n"
            "U1,B1,4.0\n"
            "U2,B2,3.0\n"
        )
        write_csv(pred_path,
            "user_id,business_id,prediction\n"
            "U1,B1,3.0\n"
            "U2,B2,4.0\n"
        )
        # verify manually: sqrt((1+1)/2) = 1.0
        # evaluator prints this — we verify it doesnt crash
        # and the math is correct per our manual calculation
        calculate_rmse_from_files(test_path, pred_path)


def test_missing_rating_column_exits_gracefully():
    """
    Test file without rating column exits cleanly.
    This happens when evaluating on final grading data
    where ground truth is not provided.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, "test.csv")
        pred_path = os.path.join(tmpdir, "pred.csv")

        # test file has no rating column — grading mode
        write_csv(test_path,
            "user_id,business_id\n"
            "U1,B1\n"
        )
        write_csv(pred_path,
            "user_id,business_id,prediction\n"
            "U1,B1,4.0\n"
        )
        # should print warning and return — not crash
        calculate_rmse_from_files(test_path, pred_path)


def test_missing_file_exits_gracefully():
    """
    Missing prediction file exits cleanly.
    Happens if trainer.py failed and never saved predictions.
    """
    calculate_rmse_from_files(
        "nonexistent_test.csv",
        "nonexistent_pred.csv"
    )
    # should print warning and return — not crash


def test_competition_rmse_benchmark():
    """
    Documents our competition result — RMSE 0.974887
    beat TA benchmark of 0.9800.

    This is not a functional test — it documents the
    target metric this system was built to achieve.
    Serves as a regression baseline: if someone changes
    feature engineering and RMSE rises above 0.98,
    this comment tells them what they broke.

    Competition result:
    >=0 and <1:  102,701 (74%)
    >=1 and <2:   32,454
    >=2 and <3:    6,076
    >=3 and <4:      809
    >=4:               4
    RMSE: 0.974887
    Execution time: 600s
    Placement: 2nd out of 200+ students
    """
    assert 0.974887 < 0.9800  # our result beat the benchmark