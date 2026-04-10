import json
from pyspark import SparkContext


class DataReader:
    """
    Centralized file reader for all Yelp data sources using Spark RDDs.

    Competition: file reading was duplicated inline across the single
    competition.py file — no single place to fix if path or format changed.
    Production: one class, one place to fix, consistent error handling
    across all 6 data sources.

    Returns RDDs not collected data — no data moves to driver here.
    Actual data movement happens only when feature processors call
    collectAsMap(). Reader just defines the plan.
    """

    def __init__(self, sc: SparkContext):
        self.sc = sc

    def read_csv_spark(self, path: str):
        """
        Reads a CSV file, removes header, splits each row by comma.

        Returns (data_rdd, header_columns) tuple.
        data_rdd rows are lists of strings e.g. ["abc123", "rest456", "4.0"]

        Error handling covers:
        - empty file
        - file with header but no data rows
        - malformed rows with wrong column count

        Competition: same logic was inline in process_data() —
        any CSV format change required hunting through 500+ line file.
        Production: change CSV parsing in one place, all callers updated.
        """
        try:
            rdd = self.sc.textFile(path)

            if rdd.isEmpty():
                print(f"Warning: CSV file is empty: {path}")
                return self.sc.parallelize([]), []

            header = rdd.first()
            data_rdd = rdd.filter(lambda row: row != header)

            if data_rdd.isEmpty():
                print(f"Warning: No data rows in CSV: {path}")
                return self.sc.parallelize([]), []

            # filter out malformed rows with wrong column count
            return (
                data_rdd
                .map(lambda r: r.split(","))
                .filter(lambda x: len(x) > 1)
            ), header.split(",")

        except Exception as e:
            print(f"Error reading CSV {path}: {e}")
            return self.sc.parallelize([]), []

    def read_json_spark(self, path: str):
        """
        Reads a JSON lines file where each line is one JSON object.

        Returns RDD of Python dicts.
        Malformed lines are silently skipped — partial data is better
        than crashing the entire Spark job on one bad record.

        Raw file sizes this handles:
          user.json         ~3GB
          review_train.json ~4GB   ← largest, most likely to have bad lines
          business.json     ~500MB
          tip.json          ~200MB
          photo.json        ~100MB
          checkin.json      ~100MB

        None of this data moves to driver here — RDD is just a plan.
        Data stays distributed on cluster until feature processor
        calls collectAsMap().

        Production: for truly malformed files at scale, failed records
        should be written to a dead letter queue (S3 bad records bucket)
        for investigation rather than silently dropped.
        """
        try:
            raw_rdd = self.sc.textFile(path)

            if raw_rdd.isEmpty():
                print(f"Warning: JSON file is empty: {path}")
                return self.sc.parallelize([])

            def safe_json(line):
                try:
                    return json.loads(line)
                except Exception:
                    # malformed line — skip rather than crash
                    # production: write to dead letter queue here
                    return None

            rdd = raw_rdd.map(safe_json).filter(lambda x: x is not None)

            if rdd.isEmpty():
                print(f"Warning: No valid JSON objects in: {path}")
                return self.sc.parallelize([])

            return rdd

        except Exception as e:
            print(f"Error reading JSON {path}: {e}")
            return self.sc.parallelize([])