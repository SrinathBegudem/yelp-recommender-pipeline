class BusinessData:
    """
    Extracts business-level features from the Yelp business.json RDD.

    Produces 6 features per business:
    avg_stars, review_count, is_open, num_attrs, num_categories, price_range

    Raw business.json = ~500MB on disk containing full business profiles
    including address, hours, all attributes.
    After processing: 6 floats per business = 48 bytes per business.
    """

    @staticmethod
    def parse_row(row: dict) -> dict:
        """
        Cleans one raw business JSON dict and computes derived features.
        price_range was identified as high importance by SHAP analysis —
        added after initial submission improved RMSE from 0.98 to 0.974.
        """
        attrs = row.get("attributes")
        cats_str = row.get("categories", "")

        row["num_attrs"] = len(attrs) if isinstance(attrs, dict) else 0
        row["num_categories"] = (
            len(cats_str.split(",")) if isinstance(cats_str, str) else 0
        )
        row["stars"] = float(row.get("stars", 3.5))
        row["review_count"] = int(row.get("review_count", 0))
        row["is_open"] = int(row.get("is_open", 0))

        # price_range extracted from nested attributes dict
        # competition: missed this initially, SHAP showed it was
        # one of the strongest predictors after avg_stars
        price_range = 0
        if isinstance(attrs, dict):
            try:
                price_range = int(attrs.get("RestaurantsPriceRange2", "0"))
            except Exception:
                price_range = 0
        row["price_range"] = price_range

        return row

    @staticmethod
    def process(rdd, active_businesses: set = None) -> dict:
        """
        Returns dict mapping business_id -> feature tuple of 6 floats.

        Raw business.json = ~500MB on disk across Spark cluster.
        After processing: 6 floats × 8 bytes = 48 bytes per business.
        collectAsMap pulls to driver = ~9.6MB (200K businesses).

        Production optimization: filter to active_businesses before
        collectAsMap — same pattern as UserData.
        At scale: 10M businesses × 48 bytes = 480MB without filter,
        potentially much less with filter.
        """
        if rdd.isEmpty():
            return {}
        try:
            if active_businesses:
                rdd = rdd.filter(
                    lambda r: r.get("business_id") in active_businesses
                )

            return (
                rdd.map(BusinessData.parse_row)
                .map(lambda row: (
                    row.get("business_id"),
                    (
                        row["stars"], row["review_count"], row["is_open"],
                        row["num_attrs"], row["num_categories"], row["price_range"]
                    )
                ))
                .filter(lambda x: x[0] is not None)
                .cache()
                .collectAsMap()
            )
        except Exception as e:
            print(f"Error processing BusinessData: {e}")
            return {}