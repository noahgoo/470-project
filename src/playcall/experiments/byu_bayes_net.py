"""Bayes net structures on BYU's games only (Hub Pro plays and staff labels).

Every structure in bayes_net.STRUCTURES that Hub Pro plays can feed, trained
on 2024 and scored on 2025, against the down + distance baseline.

Run `uv run python -m playcall.experiments.byu_bayes_net`.
"""

from playcall.data.clean import LABEL, load_plays, split
from playcall.evaluate import compare, confusion, score
from playcall.models.baseline import DownDistanceBaseline
from playcall.models.bayes_net import STRUCTURES, BayesNet, needs_pff

if __name__ == "__main__":
    parts = split(load_plays())
    train, val = parts["train"], parts["val"]

    results = {"baseline: down + distance": score(val[LABEL], DownDistanceBaseline().fit(train).predict_proba(val))}
    models = {}
    for name, kwargs in STRUCTURES.items():
        if needs_pff(kwargs):
            continue  # Hub Pro plays don't have the PFF-only inputs; see p4_training.py
        models[name] = BayesNet(**kwargs).fit(train)
        results[name] = score(val[LABEL], models[name].predict_proba(val))

    print(f"Trained on {len(train)} plays (2024), scored on {len(val)} plays (2025).\n")
    print(compare(results).to_string())

    best = min(models, key=lambda n: results[n]["log_loss"])
    print(f"\nBest by log loss: {best}")
    print("Real play type (rows) vs top guess (columns), 2025")
    print(confusion(val[LABEL], models[best].predict_proba(val)).to_string())
