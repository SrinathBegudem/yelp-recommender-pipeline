# yelp-recommender-pipeline

Distributed Yelp rating prediction — Spark RDD feature engineering pipeline with XGBoost.
Refactored from competition submission to production-ready architecture.

> **Competition result: RMSE 0.974887 — 2nd place out of 200+ students**
> TA benchmark to beat: 0.9800

---

## What this system does

Predicts the star rating a user will give a business given their interaction history.
For each (user, business) pair, the system assembles 25 features from 6 data sources,
trains an XGBoost model, and predicts ratings clipped to the 1.0–5.0 Yelp scale.

---

## Architecture — two execution layers

This is the most important design decision in the codebase.

```
SPARK LAYER (distributed across cluster)
─────────────────────────────────────────────────────────────
data/reader.py          reads 6 raw Yelp files as Spark RDDs
data/features/          6 extractor classes, one per data source
                        each processes its RDD and returns a dict

pipeline.py             assembles 25-feature vectors per pair
                        ↓ collect() ← THE BOUNDARY ↓

LOCAL ML LAYER (driver machine only)
─────────────────────────────────────────────────────────────
modeling/trainer.py     XGBoost training on processed features
modeling/evaluator.py   RMSE + error distribution calculation
utils.py                saves predictions to CSV
```

The boundary between layers is explicit by design.
`collect()` in `pipeline.py` is where distributed data becomes local.
At competition scale (140K pairs) this is fine.
At production scale (100M pairs) this is the bottleneck —
replace with `saveAsTextFile("s3://bucket/")` and read directly into XGBoost.

---

## Why this structure

**Competition constraint**: Vocareum required a single `competition.py` file.
All feature engineering, model training, and orchestration lived in 838 lines.

**What a real engineer does**: restructure to reflect how the system actually works.

Three specific improvements made in restructuring:

**1. FeatureVector dataclass (`models.py`)**
Competition assembled features as a positional list — inserting a feature
in the wrong index corrupts the model silently with no error.
Named dataclass fields make that impossible — wrong position = immediate AttributeError.

**2. data/ vs modeling/ separation**
These two layers run on different machines in a real deployment.
Mixing them in one file hides the boundary. Separating them makes it visible.

**3. collect() documentation (`pipeline.py`)**
The single scalability bottleneck in the entire system is now explicitly documented
with exact numbers — what it costs at competition scale vs production scale,
and exactly what you would replace it with.

---

## Project structure

```
yelp-recommender-pipeline/
├── models.py              ← FeatureVector, Prediction, RatingRecord dataclasses
├── config.py              ← Path constants, XGBoost params (from 500+ Optuna trials)
├── pipeline.py            ← Spark→pandas boundary, feature assembly
├── utils.py               ← save predictions to CSV
├── main.py                ← SparkContext lifecycle + orchestration only
├── requirements.txt       ← pinned to Vocareum environment
├── README.md
├── Documentation.md       ← design decisions, trade-offs, AI usage
├── data/
│   ├── reader.py          ← DataReader — centralized CSV + JSON reading
│   └── features/
│       ├── user.py        ← 10 user features
│       ├── business.py    ← 6 business features
│       ├── review.py      ← 4 user-business review features (dropped before training)
│       ├── tips.py        ← 2 tip features
│       ├── photos.py      ← 2 photo features
│       └── checkins.py    ← 1 checkin feature
├── modeling/
│   ├── trainer.py         ← MinMaxScaler + XGBoost training + prediction
│   └── evaluator.py       ← RMSE + error distribution
├── sample_data/           ← schema examples (not real Yelp data)
│   ├── yelp_train.csv
│   ├── user.json
│   ├── business.json
│   ├── review_train.json
│   ├── tip.json
│   ├── photo.json
│   └── checkin.json
└── tests/
    ├── test_models.py     ← FeatureVector dataclass behavior
    ├── test_features.py   ← UserData, BusinessData parse_row logic
    └── test_evaluator.py  ← RMSE calculation on known values
```

---

## Features — 25 total, 21 used for training

| Source | Features | Count |
|--------|----------|-------|
| user.json | review_count, useful, funny, cool, fans, avg_stars, num_elite, num_friends, avg_compliment, membership_years | 10 |
| business.json | avg_stars, review_count, is_open, num_attrs, num_categories, price_range | 6 |
| review_train.json | ub_avg_stars, ub_useful, ub_funny, ub_cool *(DROPPED — caused overfitting)* | 4 |
| tip.json | tip_total_likes, tip_count | 2 |
| photo.json | distinct_labels, total_photos | 2 |
| checkin.json | total_checkins | 1 |
| **Total** | | **25** |
| **After dropping 4 review features** | | **21** |

**Why 4 review features were dropped:**
SHAP analysis showed these user-business specific features caused overfitting.
They encode training-specific interactions that don't generalize to unseen pairs.

---

## Competition results

```
RMSE:              0.974887  (beat TA benchmark of 0.9800)
Placement:         2nd out of 200+ students
Execution time:    600 seconds (under 25-minute limit)

Error distribution:
  >=0 and <1:  102,701  (74%)
  >=1 and <2:   32,454
  >=2 and <3:    6,076
  >=3 and <4:      809
  >=4:               4
```

---

## How to run

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Run tests:**
```bash
pytest tests/ -v
```

**Run pipeline** (requires real Yelp data and Spark):
```bash
spark-submit main.py <folder_path> <test_file_name> <output_file_name>
```

Example:
```bash
spark-submit main.py ./data yelp_val.csv predictions.csv
```

`sample_data/` shows the expected schema for each input file.
Real Yelp dataset available at the DSCI 553 course Google Drive.

---

## Production improvements — what would change at scale

| Component | Competition | Production |
|-----------|-------------|------------|
| `collect()` in pipeline.py | pulls vectors to driver | `saveAsTextFile` to S3/HDFS |
| Dict loading | all users loaded | filter to active users first |
| Dict loading order | sequential | parallel with `concurrent.futures` |
| Model params | hardcoded | versioned in MLflow model registry |
| Scaler | not saved | saved alongside model artifact |
| Predictions output | local CSV | S3 batch / database / Kafka stream |
| Feature importance | not tracked | monitored post-retrain for drift |
| Bad records | silently dropped | written to dead letter queue on S3 |
| SparkContext | created in main() | managed by YARN / Kubernetes |

---

## Key model decisions

**XGBoost over ensemble methods:**
Ensemble approaches (stacking, blending) were tested locally but exceeded
the 25-minute Vocareum execution limit. Single optimized XGBoost was the
best model that fit within the constraint.

**500+ Optuna trials:**
High regularization was the key finding — `lambda=68.7` and
`min_child_weight=112` prevent overfitting on sparse user-business features.
These were non-obvious values that grid search would not have found.

**MinMaxScaler before XGBoost:**
`usr_review_count` ranges 0–10,000. `price_range` ranges 0–4.
Without scaling, tree splits are biased toward high-magnitude features.
Scaler fit on train only — fitting on test would be data leakage.

---

## Connection to Intuit / Credit Karma

Credit Karma solves the same core problem:
given a user and a financial product, predict fit score.

Same architecture applies:
- user features (credit history, income signals) → `data/features/user.py`
- product features (APR, requirements) → `data/features/business.py`
- interaction history (past applications) → `data/features/review.py`
- cold start handling for new users → default values in `pipeline.py`
- distributed feature engineering → Spark layer
- model training → local ML layer