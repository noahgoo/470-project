"""Part 1 baselines: the bar the Bayes net and DBN have to beat.

- PriorBaseline: ignores the situation and always predicts the overall
  play-type mix from training (e.g. 33% dropback, 35% inside run, ...).
- DownDistanceBaseline: P(play type | down, distance bucket), counted from
  training. Its top guess is the most common play for that down and distance.

Run `uv run python -m playcall.baseline` to score both on 2025.
"""

import pandas as pd

from playcall.clean import LABEL, PLAY_TYPES, load_plays, split
from playcall.cpt import fit_cpt, lookup
from playcall.evaluate import UNIFORM_LOG_LOSS, compare, confusion, score
from playcall.features import DISTANCE_BUCKETS, distance_bucket


class PriorBaseline:
    def fit(self, train: pd.DataFrame, alpha: float = 1.0) -> "PriorBaseline":
        counts = train[LABEL].value_counts().reindex(PLAY_TYPES, fill_value=0) + alpha
        self.prior = counts / counts.sum()
        return self

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([self.prior.to_numpy()] * len(plays), index=plays.index, columns=PLAY_TYPES)


class DownDistanceBaseline:
    PARENTS = {"down": [1, 2, 3, 4], "distance_bucket": DISTANCE_BUCKETS}

    @staticmethod
    def _inputs(plays: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"down": plays["down"].astype(int), "distance_bucket": distance_bucket(plays["distance"])},
            index=plays.index,
        )

    def fit(self, train: pd.DataFrame, alpha: float = 1.0) -> "DownDistanceBaseline":
        rows = self._inputs(train).assign(**{LABEL: train[LABEL]})
        self.cpt = fit_cpt(rows, LABEL, PLAY_TYPES, self.PARENTS, alpha)
        return self

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        return lookup(self.cpt, self._inputs(plays))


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
