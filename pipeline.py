import os
import pandas as pd
from pyspark import SparkContext

from models import FeatureVector
from config import Path, ModelConfig
from data.reader import DataReader
from data.features.user import UserData
from data.features.business import BusinessData
from data.features.review import ReviewData
from data.features.tips import TipData
from data.features.photos import PhotoData
from data.features.checkins import CheckinData


def build_feature_vector(row, usr_dict, bus_dict, review_dict,
                         tip_dict, photo_dict, checkin_dict):
    """
    Assembles one FeatureVector for a single (user, business) pair
    by looking up all 6 feature dicts.

    Competition: returned a positional list — any index shift broke
    the model silently with no error.
    Production: returns FeatureVector dataclass with named fields.
    Adding a new feature requires adding a named field — wrong position
    is immediately caught as AttributeError.

    Cold start handled with defaults — user or business with no history
    gets neutral values (avg stars=3.5, counts=0) rather than crashing.

    Production validation not applied here (time constraint):
    - validate usr_id and bus_id are non-empty strings
    - validate all extracted values are finite floats
    - log cold start rate — high cold start % signals data pipeline issue
      e.g. if 50% of users hit default_user something is wrong upstream
    """
    # parse row — train rows have 3 cols, val rows have 2
    if len(row) == 3:
        usr_id, bus_id, rating_str = row
    elif len(row) == 2:
        usr_id, bus_id, rating_str = row[0], row[1], None
    else:
        return None

    try:
        rating = float(rating_str) if rating_str is not None else None
    except Exception:
        rating = None

    # default values for cold start
    # user or business never seen in training data
    # gets neutral mid-range values instead of crashing
    # Production: track how often defaults are hit per source
    # high default rate = data quality issue worth investigating
    default_user     = (0, 0, 0, 0, 0, 3.5, 0, 0, 0, 0)
    default_business = (3.5, 0, 0, 0, 0, 0)
    default_review   = (0, 0, 0, 0)
    default_tip      = (0, 0)
    default_photo    = (0, 0)

    # look up each dict — O(1) per lookup
    (usr_review_count, usr_useful, usr_funny, usr_cool, usr_fans,
     usr_avg_stars, num_elite, num_friends,
     usr_avg_compliment, membership_years) = usr_dict.get(usr_id, default_user)

    (bus_avg_stars, bus_review_count, bus_is_open,
     num_attrs, num_categories, price_range) = bus_dict.get(bus_id, default_business)

    (ub_review_avg_stars, ub_useful_votes,
     ub_funny_votes, ub_cool_votes) = review_dict.get((usr_id, bus_id), default_review)

    (tip_total_likes, tip_count) = tip_dict.get((usr_id, bus_id), default_tip)

    (photo_distinct_labels, photo_total_count) = photo_dict.get(bus_id, default_photo)

    total_checkins = checkin_dict.get(bus_id, 0)

    # wrap in FeatureVector — named fields, safe from index errors
    # competition: was a raw positional list assembled here
    # any new feature inserted in wrong position shifted all downstream
    # indices silently — model trained on wrong features with no error
    fv = FeatureVector(
        usr_review_count=float(usr_review_count),
        usr_useful=float(usr_useful),
        usr_funny=float(usr_funny),
        usr_cool=float(usr_cool),
        usr_fans=float(usr_fans),
        usr_avg_stars=float(usr_avg_stars),
        num_elite=float(num_elite),
        num_friends=float(num_friends),
        usr_avg_compliment=float(usr_avg_compliment),
        membership_years=float(membership_years),
        bus_avg_stars=float(bus_avg_stars),
        bus_review_count=float(bus_review_count),
        bus_is_open=float(bus_is_open),
        num_attrs=float(num_attrs),
        num_categories=float(num_categories),
        price_range=float(price_range),
        ub_review_avg_stars=float(ub_review_avg_stars),
        ub_useful_votes=float(ub_useful_votes),
        ub_funny_votes=float(ub_funny_votes),
        ub_cool_votes=float(ub_cool_votes),
        tip_total_likes=float(tip_total_likes),
        tip_count=float(tip_count),
        photo_distinct_labels=float(photo_distinct_labels),
        photo_total_count=float(photo_total_count),
        total_checkins=float(total_checkins),
    )

    return (usr_id, bus_id, fv, rating)


def process_data(folder_path: str, test_file_name: str, sc: SparkContext):
    """
    Main pipeline — reads all 6 Yelp data sources, builds feature dicts,
    assembles feature vectors, saves processed CSVs for model training.

    Two distinct execution environments in this function:
    Above collect(): Spark layer  — distributed across cluster
    Below collect(): Local layer  — pandas on driver machine

    Competition: both layers were invisible — mixed in one 500-line file.
    Production: this boundary should be explicit. Making it visible
    makes the scalability bottleneck obvious to anyone reading the code.

    Sequential dict loading — one source at a time:
    Competition: simple, works fine for this dataset size.
    Production: load all 6 sources in parallel using concurrent.futures
    or Spark's built-in cluster parallelism — cuts loading time by ~6x.
    """
    start_time = __import__('time').time()
    print("Starting data processing pipeline...")
    reader = DataReader(sc)

    # ----------------------------------------------------------------
    # SPARK LAYER — everything below runs distributed on cluster
    # ----------------------------------------------------------------

    # Step 1: load all 6 feature dicts sequentially
    # each collectAsMap() pulls processed tuples to driver
    # raw files stay on cluster — only stripped tuples travel

    print("  Loading user features...")
    usr_dict = UserData.process(
        reader.read_json_spark(os.path.join(folder_path, "user.json"))
    )
    # Production optimization not applied here (kept for clarity):
    # build active_users set from union of train+val user_ids first
    # filter user_rdd INSIDE Spark before collectAsMap
    # only matched users travel from cluster to driver
    # reduces driver RAM from ~120MB to ~64MB
    # at 100M users: competition way = 8GB on driver = crash
    #                optimized way   = ~4GB on driver = manageable

    print("  Loading business features...")
    bus_dict = BusinessData.process(
        reader.read_json_spark(os.path.join(folder_path, "business.json"))
    )
    # same active_businesses filter applies here
    # business.json ~500MB raw → after filter ~375MB processed

    print("  Loading review features...")
    review_dict = ReviewData.process(
        reader.read_json_spark(os.path.join(folder_path, "review_train.json"))
    )
    # review_train.json is the largest file at ~4GB
    # reduceByKey aggregates on cluster before collect
    # only aggregated tuples (not raw 4GB) travel to driver

    print("  Loading tip features...")
    tip_dict = TipData.process(
        reader.read_json_spark(os.path.join(folder_path, "tip.json"))
    )

    print("  Loading photo features...")
    photo_dict = PhotoData.process(
        reader.read_json_spark(os.path.join(folder_path, "photo.json"))
    )

    print("  Loading checkin features...")
    checkin_dict = CheckinData.process(
        reader.read_json_spark(os.path.join(folder_path, "checkin.json"))
    )

    print("  All feature dicts loaded.")

    # Step 2: load train and val CSV files
    train_rdd, _ = reader.read_csv_spark(
        os.path.join(folder_path, "yelp_train.csv")
    )
    test_rdd, _ = reader.read_csv_spark(test_file_name)

    # Step 3: build feature vectors for every pair using Spark
    # map runs distributed — each worker builds vectors for its partition
    print("  Building feature vectors...")
    train_vectors_rdd = train_rdd.map(
        lambda r: build_feature_vector(
            r, usr_dict, bus_dict, review_dict,
            tip_dict, photo_dict, checkin_dict
        )
    ).filter(lambda x: x is not None)

    test_vectors_rdd = test_rdd.map(
        lambda r: build_feature_vector(
            r, usr_dict, bus_dict, review_dict,
            tip_dict, photo_dict, checkin_dict
        )
    ).filter(lambda x: x is not None)

    # ----------------------------------------------------------------
    # THE BOUNDARY — this is where distributed becomes local
    # ----------------------------------------------------------------

    # collect() pulls all vectors from cluster to driver machine
    # THIS is the single scalability bottleneck in the entire pipeline
    #
    # Competition: 140K pairs × 25 features × 8 bytes = ~28MB → fine
    # Production at 100M pairs: ~20GB crossing network → crashes driver
    #
    # Production fix: replace collect() + pandas + CSV with:
    #   train_vectors_rdd.saveAsTextFile("s3://bucket/train_features/")
    # XGBoost reads directly from S3 — driver never sees the data
    # pipeline.py itself becomes unnecessary in true production architecture
    print("  Collecting feature vectors to driver...")
    train_collected = train_vectors_rdd.collect()
    test_collected  = test_vectors_rdd.collect()
    print(f"  Collected {len(train_collected)} train, "
          f"{len(test_collected)} test vectors.")

    # Production validation not applied here (time constraint):
    # 1. row count check — collected count should match input CSV row count
    #    if they differ, some pairs failed silently in build_feature_vector
    #    e.g. assert len(train_collected) == train_rdd.count()
    # 2. column count check — every vector should have exactly 25 features
    #    e.g. assert all(len(item[2]) == 25 for item in train_collected)
    #    with FeatureVector this is guaranteed by dataclass definition
    # 3. NaN/infinite check — any NaN in features silently poisons XGBoost
    #    e.g. assert not any(math.isnan(v) for item in train_collected
    #                        for v in vars(item[2]).values())
    # 4. cold start rate — log % of pairs that hit default values
    #    >10% cold start rate suggests upstream data pipeline issue

    # ----------------------------------------------------------------
    # LOCAL LAYER — everything below runs on driver machine only
    # ----------------------------------------------------------------

    # feature names in exact order matching FeatureVector field definition
    # competition: order was implicit in positional list — easy to break
    # production: order is explicit here AND enforced by FeatureVector
    # getattr(fv, f) guarantees we always get the right field by name
    # not by position — immune to future field reordering
    feature_names = [
        "usr_review_count", "usr_useful", "usr_funny", "usr_cool",
        "usr_fans", "usr_avg_stars", "num_elite", "num_friends",
        "usr_avg_compliment", "membership_years",
        "bus_avg_stars", "bus_review_count", "bus_is_open",
        "num_attrs", "num_categories", "price_range",
        "ub_review_avg_stars", "ub_useful_votes",
        "ub_funny_votes", "ub_cool_votes",
        "tip_total_likes", "tip_count",
        "photo_distinct_labels", "photo_total_count",
        "total_checkins",
    ]
    column_names = ["user_id", "business_id"] + feature_names + ["rating"]

    # convert FeatureVector dataclasses to flat rows for pandas
    # getattr(fv, f) pulls each field by name — not by index position
    # competition: was *i[2] unpacking a positional list
    # if list order changed, DataFrame columns silently got wrong values
    def to_row(item):
        uid, bid, fv, rating = item
        return (uid, bid, *[getattr(fv, f) for f in feature_names], rating)

    print("  Building DataFrames...")
    train_df = pd.DataFrame(
        [to_row(i) for i in train_collected],
        columns=column_names
    )
    test_df = pd.DataFrame(
        [to_row(i) for i in test_collected],
        columns=column_names
    )

    # Production DataFrame validation not applied here (time constraint):
    # 1. shape check — train_df should have exactly 27 columns
    #    (user_id, business_id, 25 features, rating)
    #    e.g. assert train_df.shape[1] == 27
    # 2. NaN check — fillna(0) silently hides upstream issues
    #    production: log which columns have NaN and how many
    #    e.g. nan_report = train_df.isna().sum()
    #    if nan_report.any(): log warning with column names and counts
    # 3. rating range check — all train ratings should be 1.0 to 5.0
    #    e.g. assert train_df["rating"].between(1.0, 5.0).all()
    # 4. test ratings should all be None — if not, data leakage
    #    e.g. assert test_df["rating"].isna().all()
    train_df.fillna(0, inplace=True)
    test_df.fillna(0, inplace=True)

    # save to CSV for trainer.py to read
    # competition: same intermediate CSV approach
    # production: write directly to S3/HDFS, skip local CSV entirely
    # trainer.py reads from S3 without driver ever holding full dataset
    print("  Saving processed DataFrames...")
    train_df.to_csv(Path.yelp_train_processed, index=False)
    test_df.to_csv(Path.yelp_test_processed, index=False)

    elapsed = __import__('time').time() - start_time
    print(f"Data processing complete: {elapsed:.2f}s\n")