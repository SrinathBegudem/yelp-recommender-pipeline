import pytest
from data.features.user import UserData
from data.features.business import BusinessData


# ── UserData tests ────────────────────────────────────────────────────

def make_user_row(**overrides):
    """Helper — builds a valid raw user JSON dict with defaults."""
    defaults = {
        "user_id": "U1",
        "review_count": 150,
        "average_stars": 4.2,
        "useful": 45,
        "funny": 12,
        "cool": 8,
        "fans": 3,
        "elite": "2019,2020,2021",
        "friends": "U2,U3,U4",
        "yelping_since": "2018-03-15",
        "compliment_hot": 5, "compliment_more": 2,
        "compliment_profile": 1, "compliment_cute": 0,
        "compliment_list": 0, "compliment_note": 3,
        "compliment_plain": 8, "compliment_cool": 4,
        "compliment_funny": 2, "compliment_writer": 1,
        "compliment_photos": 0,
    }
    defaults.update(overrides)
    return defaults


def test_user_parse_row_elite_count():
    """
    Elite years string correctly parsed to count.
    "2019,2020,2021" → 3 elite years.
    """
    row = make_user_row(elite="2019,2020,2021")
    result = UserData.parse_row(row)
    assert result["num_elite"] == 3


def test_user_parse_row_no_elite():
    """User with no elite years returns 0 not crash."""
    row = make_user_row(elite="None")
    result = UserData.parse_row(row)
    assert result["num_elite"] == 0


def test_user_parse_row_friends_count():
    """"U2,U3,U4" → 3 friends."""
    row = make_user_row(friends="U2,U3,U4")
    result = UserData.parse_row(row)
    assert result["num_friends"] == 3


def test_user_parse_row_no_friends():
    """User with no friends returns 0 not crash."""
    row = make_user_row(friends="None")
    result = UserData.parse_row(row)
    assert result["num_friends"] == 0


def test_user_parse_row_avg_compliment():
    """
    Average compliment computed correctly across 11 compliment types.
    sum of all compliments / 11 = avg_compliment.
    """
    # set all compliments to 11 → sum=11, avg=1.0
    row = make_user_row(
        compliment_hot=1, compliment_more=1, compliment_profile=1,
        compliment_cute=1, compliment_list=1, compliment_note=1,
        compliment_plain=1, compliment_cool=1, compliment_funny=1,
        compliment_writer=1, compliment_photos=1
    )
    result = UserData.parse_row(row)
    assert result["avg_compliment"] == pytest.approx(1.0)


def test_user_parse_row_membership_years():
    """membership_years is positive for a past yelping_since date."""
    row = make_user_row(yelping_since="2018-03-15")
    result = UserData.parse_row(row)
    # joined in 2018, current year 2026 → at least 7 years
    assert result["membership_years"] >= 7.0


def test_user_parse_row_missing_fields_use_defaults():
    """
    Completely empty user dict returns safe defaults not crash.
    cold start — user exists in val but has no profile data.
    """
    result = UserData.parse_row({})
    assert result["review_count"] == 0
    assert result["average_stars"] == 3.5
    assert result["num_elite"] == 0
    assert result["num_friends"] == 0


# ── BusinessData tests ────────────────────────────────────────────────

def make_business_row(**overrides):
    """Helper — builds a valid raw business JSON dict with defaults."""
    defaults = {
        "business_id": "B1",
        "stars": 4.1,
        "review_count": 500,
        "is_open": 1,
        "categories": "Pizza,Italian,Restaurants",
        "attributes": {"RestaurantsPriceRange2": "2", "WiFi": "free"},
    }
    defaults.update(overrides)
    return defaults


def test_business_parse_row_price_range():
    """
    price_range correctly extracted from nested attributes dict.
    identified as high importance feature via SHAP analysis —
    added after initial submission, improved RMSE from 0.98 to 0.974.
    """
    row = make_business_row(
        attributes={"RestaurantsPriceRange2": "3"}
    )
    result = BusinessData.parse_row(row)
    assert result["price_range"] == 3


def test_business_parse_row_no_price_range():
    """Missing price range attribute returns 0 not crash."""
    row = make_business_row(attributes={})
    result = BusinessData.parse_row(row)
    assert result["price_range"] == 0


def test_business_parse_row_num_categories():
    """"Pizza,Italian,Restaurants" → 3 categories."""
    row = make_business_row(categories="Pizza,Italian,Restaurants")
    result = BusinessData.parse_row(row)
    assert result["num_categories"] == 3


def test_business_parse_row_num_attrs():
    """Attribute dict with 2 keys → num_attrs = 2."""
    row = make_business_row(
        attributes={"RestaurantsPriceRange2": "2", "WiFi": "free"}
    )
    result = BusinessData.parse_row(row)
    assert result["num_attrs"] == 2


def test_business_parse_row_no_attributes():
    """None attributes returns 0 not crash."""
    row = make_business_row(attributes=None)
    result = BusinessData.parse_row(row)
    assert result["num_attrs"] == 0
    assert result["price_range"] == 0


def test_business_parse_row_missing_fields_use_defaults():
    """Empty business dict returns safe defaults not crash."""
    result = BusinessData.parse_row({})
    assert result["stars"] == 3.5
    assert result["review_count"] == 0
    assert result["is_open"] == 0
    assert result["price_range"] == 0