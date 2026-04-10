class TipData:
    """
    Extracts user-business tip features from the Yelp tip.json RDD.

    Produces 2 features per (user, business) pair:
    tip_total_likes, tip_count

    Tips are shorter than reviews — signal of engagement without
    full review commitment. Like count indicates tip quality.

    Raw tip.json = ~200MB on disk.
    After processing: 2 floats per pair = 16 bytes per pair.
    Many pairs will have no tips — default (0, 0) used for cold start.
    """

    @staticmethod
    def process(rdd) -> dict:
        """
        Returns dict mapping (user_id, business_id) -> (total_likes, tip_count).

        reduceByKey aggregates multiple tips from same user at same business.
        Cold start handled in pipeline.py with default (0, 0).
        """
        if rdd.isEmpty():
            return {}
        try:
            def safe_map(row: dict):
                try:
                    uid = row.get("user_id")
                    bid = row.get("business_id")
                    if uid is None or bid is None:
                        return None
                    return (
                        (uid, bid),
                        (int(row.get("likes", 0)), 1)
                    )
                except Exception:
                    return None

            return (
                rdd.map(safe_map)
                .filter(lambda x: x is not None)
                .reduceByKey(
                    lambda a, b: (a[0]+b[0], a[1]+b[1])
                )
                .cache()
                .collectAsMap()
            )
        except Exception as e:
            print(f"Error processing TipData: {e}")
            return {}