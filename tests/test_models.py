import pytest
from dataclasses import FrozenInstanceError
from models import FeatureVector, Prediction, RatingRecord


def make_feature_vector(**overrides):
    """Helper — builds a valid FeatureVector with defaults."""
    defaults = dict(
        usr_review_count=150.0, usr_useful=45.0, usr_funny=12.0,
        usr_cool=8.0, usr_fans=3.0, usr_avg_stars=4.2,
        num_elite=2.0, num_friends=3.0, usr_avg_compliment=2.1,
        membership_years=8.0, bus_avg_stars=4.1, bus_review_count=500.0,
        bus_is_open=1.0, num_attrs=12.0, num_categories=3.0,
        price_range=2.0, ub_review_avg_stars=4.0, ub_useful_votes=2.0,
        ub_funny_votes=0.0, ub_cool_votes=1.0, tip_total_likes=5.0,
        tip_count=2.0, photo_distinct_labels=3.0, photo_total_count=3.0,
        total_checkins=17.0
    )
    defaults.update(overrides)
    return FeatureVector(**defaults)


def test_feature_vector_field_access():
    """Named fields are accessible by name — not by index position."""
    fv = make_feature_vector(usr_review_count=150.0, price_range=2.0)
    assert fv.usr_review_count == 150.0
    assert fv.price_range == 2.0
    # competition equivalent was fv[0] and fv[15]
    # if a field was inserted in wrong position those would
    # silently return wrong values with no error


def test_feature_vector_is_immutable():
    """
    frozen=True prevents accidental mutation during pipeline.
    competition used a plain list — any code could modify it
    mid-pipeline without detection.
    """
    fv = make_feature_vector()
    with pytest.raises(FrozenInstanceError):
        fv.usr_review_count = 999.0


def test_feature_vector_has_25_fields():
    """
    Exactly 25 feature fields — any addition or removal
    is caught immediately rather than silently shifting
    downstream column indices.
    """
    fv = make_feature_vector()
    # dataclasses.fields() returns all defined fields
    from dataclasses import fields
    assert len(fields(fv)) == 25


def test_feature_vector_equality():
    """Two vectors with same values are equal — useful for testing."""
    fv1 = make_feature_vector(usr_avg_stars=4.2)
    fv2 = make_feature_vector(usr_avg_stars=4.2)
    assert fv1 == fv2


def test_feature_vector_inequality():
    """Two vectors with different values are not equal."""
    fv1 = make_feature_vector(usr_avg_stars=4.2)
    fv2 = make_feature_vector(usr_avg_stars=3.8)
    assert fv1 != fv2


def test_prediction_fields():
    """Prediction holds user_id, business_id, prediction correctly."""
    p = Prediction(user_id="U1", business_id="B1", prediction=4.2)
    assert p.user_id == "U1"
    assert p.business_id == "B1"
    assert p.prediction == 4.2


def test_rating_record_optional_rating():
    """
    RatingRecord rating is Optional — val rows have no ground truth.
    competition handled this with None checks scattered everywhere.
    typed Optional makes it explicit at the schema level.
    """
    train_row = RatingRecord(user_id="U1", business_id="B1", rating=4.0)
    val_row   = RatingRecord(user_id="U1", business_id="B2")

    assert train_row.rating == 4.0
    assert val_row.rating is None