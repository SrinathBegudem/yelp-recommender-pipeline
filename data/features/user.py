from datetime import datetime


class UserData:
    """
    Extracts user-level features from the Yelp user.json RDD.

    Produces 10 features per user:
    review_count, useful, funny, cool, fans, avg_stars,
    num_elite, num_friends, avg_compliment, membership_years

    Raw user.json = ~3GB on disk containing full user profiles
    including name, address, all review history metadata.
    After processing: 10 floats per user = 80 bytes per user.
    """

    compliment_keys = [
        "compliment_hot", "compliment_more", "compliment_profile",
        "compliment_cute", "compliment_list", "compliment_note",
        "compliment_plain", "compliment_cool", "compliment_funny",
        "compliment_writer", "compliment_photos"
    ]
    lc = len(compliment_keys)

    @staticmethod
    def parse_row(row: dict) -> dict:
        """
        Cleans one raw user JSON dict and computes derived features.
        All missing values get safe defaults so downstream code
        never receives None or crashes on bad data.
        """
        elite = row.get("elite", "None")
        friends = row.get("friends", "None")

        # "2019,2020,2021" → split → count → 3 years elite
        row["num_elite"] = (
            len(elite.split(","))
            if isinstance(elite, str) and elite != "None"
            else 0
        )

        # "xyz,def,ghi" → split → count → 3 friends
        row["num_friends"] = (
            len(friends.split(","))
            if isinstance(friends, str) and friends != "None"
            else 0
        )

        # average across all 11 compliment types into one signal
        # competition: kept separate → too sparse, added noise
        # production: aggregating reduces dimensionality, cleaner signal
        row["avg_compliment"] = float(
            sum(int(row.get(k, 0)) for k in UserData.compliment_keys)
        ) / UserData.lc

        # "2018-03-15" → years since joining → loyalty signal
        membership_years = 0.0
        if isinstance(row.get("yelping_since"), str):
            try:
                import pandas as pd
                yelp_since = pd.to_datetime(
                    row.get("yelping_since"), errors="coerce"
                )
                if not pd.isna(yelp_since):
                    membership_years = max(
                        0.0, (datetime.now() - yelp_since).days / 365.25
                    )
            except Exception:
                pass
        row["membership_years"] = membership_years

        row["average_stars"] = float(row.get("average_stars", 3.5))
        row["review_count"] = int(row.get("review_count", 0))
        row["useful"] = int(row.get("useful", 0))
        row["funny"] = int(row.get("funny", 0))
        row["cool"] = int(row.get("cool", 0))
        row["fans"] = int(row.get("fans", 0))

        return row

    @staticmethod
    def process(rdd, active_users: set = None) -> dict:
        """
        Returns dict mapping user_id -> feature tuple of 10 floats.

        Competition: loaded ALL 1.5M users regardless of whether they
        appeared in train or val data.

        Raw user.json = ~3GB on disk, spread across Spark cluster.
        parse_row strips each user from ~500 bytes (full JSON) down to
        10 floats × 8 bytes = 80 bytes.
        collectAsMap pulls stripped tuples to driver = ~120MB on driver.

        Problem: Spark still processed all 3GB and transferred all
        120MB across network from cluster to driver — even for users
        that never appear in any prediction pair.

        Production optimization: caller passes active_users set built
        from union of train + val user_ids. Filter runs inside Spark
        BEFORE parse_row and BEFORE collectAsMap.

        Impact:
          Cluster processing: ~3GB → ~1.6GB (800K users)
          Network transfer:   ~120MB → ~64MB (47% less)
          Driver RAM:         ~120MB → ~64MB
          At 100M users competition way crashes driver,
          optimized way stays manageable.

        Why set not list: O(1) vs O(n) lookup.
        At 800K active users checking a list = up to 800K comparisons
        per user. Set = always 1 hash check per user.
        """
        if rdd.isEmpty():
            return {}
        try:
            # filter inside Spark before parse_row and before collect
            # unwanted users never processed, never travel to driver
            if active_users:
                rdd = rdd.filter(
                    lambda r: r.get("user_id") in active_users
                )

            return (
                rdd.map(UserData.parse_row)
                .map(lambda row: (
                    row.get("user_id"),
                    (
                        row["review_count"], row["useful"], row["funny"],
                        row["cool"], row["fans"], row["average_stars"],
                        row["num_elite"], row["num_friends"],
                        row["avg_compliment"], row["membership_years"]
                    )
                ))
                .filter(lambda x: x[0] is not None)
                .cache()
                .collectAsMap()
            )
        except Exception as e:
            print(f"Error processing UserData: {e}")
            return {}