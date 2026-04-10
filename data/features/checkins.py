class CheckinData:
    """
    Extracts business-level checkin counts from the Yelp checkin.json RDD.

    Produces 1 feature per business:
    total_checkins

    Checkin count signals physical foot traffic — independent of
    star ratings. High checkins with low stars = tourist trap signal.
    Identified as important feature via SHAP analysis.

    Raw checkin.json = ~100MB on disk.
    After processing: 1 float per business = 8 bytes per business.
    """

    @staticmethod
    def process(rdd) -> dict:
        """
        Returns dict mapping business_id -> total_checkin_count.

        checkin.json stores checkins as a time dict:
        {"Monday-11:00": 5, "Monday-12:00": 12, ...}
        We sum all values to get total checkins regardless of time.

        reduceByKey handles rare case of duplicate business entries.
        Production: time distribution itself could be a feature —
        lunch vs dinner traffic patterns predict different user types.
        """
        if rdd.isEmpty():
            return {}
        try:
            def safe_map(row: dict):
                try:
                    bid = row.get("business_id")
                    time_dict = row.get("time")
                    if bid is None or not isinstance(time_dict, dict):
                        return None
                    return (bid, sum(time_dict.values()))
                except Exception:
                    return None

            return (
                rdd.map(safe_map)
                .filter(lambda x: x is not None)
                .reduceByKey(lambda x, y: x + y)
                .cache()
                .collectAsMap()
            )
        except Exception as e:
            print(f"Error processing CheckinData: {e}")
            return {}