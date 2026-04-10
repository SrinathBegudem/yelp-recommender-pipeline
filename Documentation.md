# Documentation — yelp-recommender-pipeline

## Overview

This repository is a restructured version of a competition submission for
DSCI 553: Foundations and Applications of Data Mining (Spring 2025) at USC.

The competition required submitting a single `competition.py` file to Vocareum.
That constraint forced all feature engineering, model training, evaluation,
and orchestration into 838 lines of a single file.

This repository shows what the same system looks like when built as a real
software engineer would build it — with proper separation of concerns,
explicit architectural boundaries, named schemas, tests, and documented trade-offs.

**The core logic is identical. The RMSE is identical. The structure is not.**

---

## Design decisions

### 1. FeatureVector dataclass instead of positional list

**Competition approach:**

```python
feature_vector_values = [
    usr_review_count, usr_total_useful_votes, usr_total_funny_votes, ...
    # 25 values, order matters, no names after this point
]
```

Once this list left `create_dataset_vector`, it was an anonymous blob of floats.
Any code downstream accessed it by index: `i[2]`, `i[15]`.
Inserting a new feature in the wrong position shifted all downstream indices silently.
The model trained on wrong features with no error.

**Production approach:**

```python
fv = FeatureVector(
    usr_review_count=float(usr_review_count),
    usr_avg_stars=float(usr_avg_stars),
    price_range=float(price_range),
    ...
)
```

Named fields. Any positional mistake is an immediate `AttributeError`.
The schema is self-documenting. Adding a feature requires adding a named field —
you cannot accidentally put it in the wrong position.

**Trade-off:** Slightly more verbose construction.
**Why it's worth it:** Silent data corruption is the worst class of bug in ML systems.
You can have a model training successfully for weeks on subtly wrong features.

---

### 2. data/ vs modeling/ folder separation

**Competition approach:** Both layers in one file, boundary invisible.

**Production approach:** Explicit folders reflecting execution environment.

```
data/       → runs on Spark cluster (distributed)
modeling/   → runs on driver machine (local)
```

These are not arbitrary organizational choices. In a real deployment:
- `data/` code runs on a Spark cluster — potentially hundreds of machines
- `modeling/` code runs on a single driver node or a separate training server

Mixing them in one file hides a fundamental architectural fact.
Separating them makes the system legible to any engineer who reads it.

**What this reveals:** The boundary between the two layers — `collect()` in `pipeline.py` —
becomes immediately obvious once the folders are separate. It's the only place
where Spark-layer code and local-layer code touch.

---

### 3. The collect() bottleneck — documented explicitly

`pipeline.py` contains this comment at the exact line of the bottleneck:

```python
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
train_collected = train_vectors_rdd.collect()
```

Every engineer who reads this file knows exactly where the system breaks at scale
and exactly what they would change. No archaeology required.

---

### 4. Sequential dict loading — left as-is with explanation

The competition loaded all 6 feature dictionaries sequentially:

```python
usr_dict     = UserData.process(...)      # waits to finish
bus_dict     = BusinessData.process(...)  # then this
review_dict  = ReviewData.process(...)    # then this
...
```

This was not changed in restructuring. It works correctly and produces the
correct RMSE. The production improvement (parallel loading with `concurrent.futures`)
is documented in comments but not implemented — the restructuring goal was
clarity and correctness, not premature optimization.

**What parallel loading would give:**
6 sources loaded in parallel instead of series.
Estimated loading time reduction: ~6x.
Implementation cost: `concurrent.futures.ThreadPoolExecutor` wrapping each call.

---

### 5. Active users / active businesses filter — documented, not implemented

The competition loaded all 1.5M users into driver RAM regardless of whether
they appeared in train or val data.

```
user.json has 1.5M users
train + val combined use ~800K unique users
remaining ~700K loaded, processed, transferred — never used
```

The production fix — filter to `active_users` set before `collectAsMap()` — is
documented in `data/features/user.py` and `pipeline.py` with exact numbers:

```
Cluster processing: ~3GB → ~1.6GB
Network transfer:   ~120MB → ~64MB
Driver RAM:         ~120MB → ~64MB
```

Not implemented here to keep the working code identical to competition.
Implementing it would require changes to `pipeline.py` orchestration
that could introduce bugs if done carelessly.

---

### 6. Why 4 review features were dropped

`review_train.json` contains reviews for (user, business) pairs that appear
in the training data. This generates 4 features per pair:
`ub_review_avg_stars`, `ub_useful_votes`, `ub_funny_votes`, `ub_cool_votes`.

SHAP analysis showed these features caused overfitting. The reason is structural:
these features only exist for pairs in the training set. For any new pair
in validation, they default to zero. The model learns to treat non-zero values
as a strong signal — but that signal is not available at prediction time
for pairs it hasn't seen.

Dropping them improved validation RMSE consistently across cross-validation folds.

---

### 7. MinMaxScaler — fit on train only

```python
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)  # learn range from train
X_test_scaled  = scaler.transform(X_test)        # apply same range to test
```

Fitting the scaler on test data would be data leakage — the scaler would learn
the range of the test distribution and scale accordingly, giving the model
indirect information about the test set.

In production: the scaler must be saved alongside the model artifact.
A model loaded without its original scaler will produce incorrect predictions
because features will be scaled to different ranges than what the model
was trained on.

---

### 8. XGBoost hyperparameters — from 500+ Optuna trials

The parameters in `config.py` were not chosen by intuition or grid search.
They came from 500+ Optuna trials run locally before competition submission.

Key insight from tuning:
- `lambda=68.75` — very strong L2 regularization
- `min_child_weight=112` — requires many samples per leaf node

Both parameters aggressively prevent overfitting. The Yelp dataset has many
sparse user-business features — most users have reviewed very few businesses,
most businesses have been reviewed by a small subset of users. Strong
regularization prevents the model from memorizing these sparse interactions.

In production: these parameters belong in a versioned model registry (MLflow).
Every retrain should log params alongside metrics so you can compare
"what changed between the January model and the February model."

---

## Memory analysis

Full pipeline peak RAM estimate:

| Stage | Component | RAM |
|-------|-----------|-----|
| Feature dicts | usr_dict (1.5M × 10 × 8 bytes) | ~120MB |
| Feature dicts | bus_dict (200K × 6 × 8 bytes) | ~9.6MB |
| Feature dicts | review_dict (500K × 4 × 8 bytes) | ~16MB |
| Feature dicts | tip, photo, checkin dicts | ~9MB |
| Feature vectors | 1.1M train + 140K val × 25 × 8 bytes | ~248MB |
| XGBoost training | X_train + scaler copy + 1200 trees | ~800MB |
| Spark overhead | | ~500MB |
| Python/OS overhead | | ~200MB |
| **Total peak** | | **~1.9GB** |

Vocareum cap: 4GB. Headroom: ~2.1GB.
This is why the pipeline fits on Vocareum but would not scale to 10x the data.

---

## Testing strategy

Tests are organized around what can be tested without a running Spark cluster.

**What we test:**
- `test_models.py` — FeatureVector dataclass: immutability, field count, equality
- `test_features.py` — `parse_row` logic: pure Python dict in, dict out, no Spark
- `test_evaluator.py` — RMSE calculation: known inputs, known expected outputs

**What we do not test:**
- Spark RDD operations — require a running cluster
- End-to-end pipeline — requires real Yelp data files
- XGBoost training — slow, not appropriate for unit tests

**Why `parse_row` is the right thing to test:**
It is the core logic of each feature extractor — pure Python, no dependencies,
fast to run, easy to reason about. Spark just parallelizes it. If `parse_row`
is correct, the Spark layer is correct.

**Competition had no tests.** Vocareum ran the code once and scored it.
A production system needs tests to catch regressions when features are added,
data formats change, or dependencies are upgraded.

---

## AI usage disclosure

AI tools were used during both competition and restructuring phases.

**Competition phase:**
- Gemini Pro for reasoning through feature selection decisions
- Claude for scaffolding class skeletons and boilerplate structure
- ChatGPT for quick syntax questions (pandas groupby, XGBoost API)
- All Spark RDD operations, feature engineering logic, XGBoost tuning,
  and SHAP analysis were done manually

**Restructuring phase:**
- AI assisted with generating repetitive file skeletons (5 similar feature files)
- All architectural decisions (folder structure, FeatureVector design,
  boundary documentation) were made and reasoned through manually
- All scalability comments and production trade-off analysis were written manually

Comment style throughout codebase:
```python
# Competition: [what the original code did and why]
# Production: [what you would change and why]
```

This pattern makes AI's contribution — scaffolding — distinct from
engineering judgment — trade-off analysis and architectural decisions.

---

## What I would add with more time

**Active users filter implementation:**
Build `active_users` and `active_businesses` sets in `pipeline.py`,
pass to `UserData.process()` and `BusinessData.process()`.
Reduces driver RAM by ~47% with ~2 seconds of extra Spark work.

**Parallel dict loading:**
Wrap the 6 `process()` calls in `concurrent.futures.ThreadPoolExecutor`.
Loading is I/O-bound (reading from disk/HDFS) so threading helps.
Estimated ~6x speedup on the data loading stage.

**Saved model artifacts:**
`joblib.dump(scaler, "artifacts/scaler.pkl")` and
`model.save_model("artifacts/xgboost_model.json")`.
Without saved artifacts you cannot serve predictions without retraining.

**Feature importance logging:**
After every training run, log feature importances to a file.
Compare against previous run — flag if any feature shifts by more than 0.1.
Sudden importance shift = upstream data change worth investigating.

**Dead letter queue for bad records:**
In `reader.py`, write malformed JSON lines to a log file instead of
silently dropping them. In production this would be an S3 bad records bucket.
Enables data quality investigation without rerunning the full pipeline.

**Sentiment features from review text:**
`review_train.json` contains full review text which we currently discard.
A simple sentiment score (positive/negative/neutral) per review would
add a richer signal than the star rating alone.
Natural next feature to add — high expected RMSE improvement.