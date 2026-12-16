"""Part 1 baselines on BYU's games only (Hub Pro plays and staff labels).

Prior only vs. down + distance, trained on 2024 and scored on 2025, with the
down + distance table's top guesses and its confusion matrix.

Run `uv run python -m playcall.experiments.byu_baseline`.
"""

from playcall.data.clean import LABEL, load_plays, split
from playcall.evaluate import UNIFORM_LOG_LOSS, compare, confusion, score
from playcall.features.buckets import DISTANCE_BUCKETS
from playcall.models.baseline import DownDistanceBaseline, PriorBaseline

if __name__ == "__main__":
    parts = split(load_plays())
    train, val = parts["train"], parts["val"]

    prior = PriorBaseline().fit(train)
    dd = DownDistanceBaseline().fit(train)

    print(f"Trained on {len(train)} plays (2024), scored on {len(val)} plays (2025).")
    print(f"Guessing all 7 types equally scores a log loss of {UNIFORM_LOG_LOSS:.3f}.\n")
    print(compare({
        "prior only": score(val[LABEL], prior.predict_proba(val)),
        "down + distance": score(val[LABEL], dd.predict_proba(val)),
    }).to_string())

    print("\nDown + distance: top guess for each situation (and its probability)")
    top = dd.cpt.idxmax(axis=1).str.cat(dd.cpt.max(axis=1).map(" {:.0%}".format))
    print(top.unstack("distance_bucket")[DISTANCE_BUCKETS].to_string())

    print("\nDown + distance: real play type (rows) vs top guess (columns), 2025")
    print(confusion(val[LABEL], dd.predict_proba(val)).to_string())
