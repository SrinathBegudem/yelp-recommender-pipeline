class ReviewData:
    """
    Extracts user-business interaction features from review_train.json RDD.

    Produces 4 features per (user, business) pair:
    avg_stars, avg_useful, avg_funny, avg_cool

    Key: (user_id, business_id) pair — not user alone or business alone.
    Only exists for pairs that appear in training data.

    Raw review_train.json = ~4GB on disk (largest file).
    Contains full review text which we discard — only metadata used.
    After processing: 4 floats per pair = 32 bytes per pair.

    Important: these 4 features were DROPPED before model training.
    SHAP analysis showed they caused overfitting — they encode
    training-specific interactions that don't generalize to val pairs.
    Still extracted here for completeness and future experimentation.
    """

    @staticmethod
    def process(rdd) -> dict:
        """
        Returns dict mapping (user_id, business_id) -> tuple of 4 floats.

        Uses reduceByKey to aggregate multiple reviews per pair —
        some users reviewed the same business multiple times.
        reduceByKey runs distributed on cluster, never brings
        raw 4GB to driver.

        Production: review text (discarded here) could feed a
        sentiment model for richer features — natural next step.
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
                        (
                            float(row.get("stars", 0)),
                            float(row.get("useful", 0)),
                            float(row.get("funny", 0)),
                            float(row.get("cool", 0)),
                            1  # count for averaging
                        )
                    )
                except Exception:
                    return None

            return (
                rdd.map(safe_map)
                .filter(lambda x: x is not None)
                .reduceByKey(
                    # sum all fields across multiple reviews per pair
                    lambda a, b: (
                        a[0]+b[0], a[1]+b[1],
                        a[2]+b[2], a[3]+b[3], a[4]+b[4]
                    )
                )
                .mapValues(
                    # divide by count to get averages
                    lambda v: (
                        v[0]/v[4], v[1]/v[4],
                        v[2]/v[4], v[3]/v[4]
                    ) if v[4] > 0 else (0, 0, 0, 0)
                )
                .cache()
                .collectAsMap()
            )
        except Exception as e:
            print(f"Error processing ReviewData: {e}")
            return {}