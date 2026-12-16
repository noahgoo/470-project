"""Part 1 baselines: the bar the Bayes net and DBN have to beat.

- PriorBaseline: ignores the situation and always predicts the overall
  play-type mix from training (e.g. 33% dropback, 35% inside run, ...).
- DownDistanceBaseline: P(play type | down, distance bucket), counted from
  training. Its top guess is the most common play for that down and distance.

Scored in experiments/byu_baseline.py and experiments/p4_training.py.
"""

import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.features.buckets import DISTANCE_BUCKETS, distance_bucket
from playcall.models.cpt import fit_cpt, lookup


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
