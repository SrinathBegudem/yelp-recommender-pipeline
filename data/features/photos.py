class PhotoData:
    """
    Extracts business-level photo features from the Yelp photo.json RDD.

    Produces 2 features per business:
    distinct_labels, total_photos

    Photo variety (distinct labels like food/drink/inside/outside)
    signals business engagement and completeness of listing.
    More photos generally correlates with more established businesses.

    Raw photo.json = ~100MB on disk.
    After processing: 2 floats per business = 16 bytes per business.
    """

    @staticmethod
    def process(rdd) -> dict:
        """
        Returns dict mapping business_id -> (distinct_labels, total_photos).

        distinct_labels computed via set() on aggregated label lists —
        reduceByKey concatenates label lists, mapValues deduplicates.

        Competition: this worked fine at 200K businesses.
        Production: accumulating label lists in memory per business
        could be expensive at 10M businesses — switch to
        countDistinct via Spark SQL or HyperLogLog approximation.
        """
        if rdd.isEmpty():
            return {}
        try:
            def safe_map(row: dict):
                try:
                    lbl = row.get("label")
                    bid = row.get("business_id")
                    if isinstance(lbl, str) and bid is not None:
                        return (bid, ([lbl], 1))
                    return None
                except Exception:
                    return None

            return (
                rdd.map(safe_map)
                .filter(lambda x: x is not None)
                .reduceByKey(
                    # concatenate label lists, sum photo counts
                    lambda a, b: (a[0]+b[0], a[1]+b[1])
                )
                .mapValues(
                    # deduplicate labels to get distinct count
                    lambda v: (len(set(v[0])), v[1])
                )
                .cache()
                .collectAsMap()
            )
        except Exception as e:
            print(f"Error processing PhotoData: {e}")
            return {}