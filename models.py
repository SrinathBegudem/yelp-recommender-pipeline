from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FeatureVector:
    """
    Named feature container for one (user, business) pair.

    Competition: features were a positional list — fast to write under time pressure
    but fragile. Adding a feature in the wrong index fails silently and breaks
    the entire model without any error.
    Production: named fields make the schema explicit and self-documenting.
    Any positional mistake becomes an immediate AttributeError.
    """
    # User features (10)
    usr_review_count: float
    usr_useful: float
    usr_funny: float
    usr_cool: float
    usr_fans: float
    usr_avg_stars: float
    num_elite: float
    num_friends: float
    usr_avg_compliment: float
    membership_years: float

    # Business features (6)
    bus_avg_stars: float
    bus_review_count: float
    bus_is_open: float
    num_attrs: float
    num_categories: float
    price_range: float

    # User-business review features (4)
    # Dropped before training — SHAP showed these caused overfitting
    ub_review_avg_stars: float
    ub_useful_votes: float
    ub_funny_votes: float
    ub_cool_votes: float

    # Tip features (2)
    tip_total_likes: float
    tip_count: float

    # Photo features (2)
    photo_distinct_labels: float
    photo_total_count: float

    # Checkin + price features (1)
    total_checkins: float


@dataclass(frozen=True)
class Prediction:
    """
    Typed output record for one (user, business) prediction.

    Competition: raw list of lists passed directly to csv.writer — works but
    has no type safety. A transposed column or missing field writes silently.
    Production: typed dataclass catches schema mismatches before they reach disk.
    """
    user_id: str
    business_id: str
    prediction: float


@dataclass(frozen=True)
class RatingRecord:
    """
    Represents one row from yelp_train.csv or yelp_val.csv.
    Rating is Optional because test rows have no ground truth label.
    """
    user_id: str
    business_id: str
    rating: Optional[float] = None
