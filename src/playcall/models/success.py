"""Part 2: P(offense success | defensive call, play type, situation).

Counted from training plays with a hierarchical prior, like the offense node
(team.py): each level is pulled toward the one above, worth k plays.

    level 0  p0[s]       = (successes in s + K_SITUATION * overall rate) / (plays in s + K_SITUATION)
    level 1  p1[t, s]    = (successes of type t in s + K_TYPE * p0[s]) / (... + K_TYPE)
    level 2  r[c, t]     = how call c does against type t, adjusted for situation:
                           (successes + K_RATIO) / (expected successes + K_RATIO),
                           expected = sum of p1[t, s] over those plays (observed / expected)
    level 3  p[c, t, s]  = (successes of c vs. t in s + K_CALL * p1[t, s] * r[c, t]) / (... + K_CALL)

s = situation (down x distance x field zone by default), t = play type,
c = call (coverage family x blitz, data/pff.py CALLS).

Level 2 is what separates a call's effect from where it gets used: red zone
coverage faces a short field, Cover 2 man faces 3rd and long. Comparing its
successes with what the situation and play type predict takes that out.

use_type=False / use_call=False collapse that level to one value, for the
simpler models compared in experiments/part2_success.py.
"""

import itertools

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.features.buckets import bucket
from playcall.models.bayes_net import FIXED_VALUES

SITUATION = ["down", "distance_bucket", "field_zone"]
EPS = 1e-4  # keep probabilities off 0 and 1
# The picked settings (experiments/part2_success.py). Call strengths past 1000
# score the same: a call's effect on a play type doesn't depend on the situation.
MAIN = dict(situation=["down", "distance_6", "field_zone"], k_type=50.0, k_ratio=100.0, k_call=1000.0)


class SuccessModel:
    def __init__(
        self,
        situation: list[str] = SITUATION,
        use_type: bool = True,
        use_call: bool = True,
        k_situation: float = 50.0,
        k_type: float = 50.0,
        k_ratio: float = 50.0,
        k_call: float = 100.0,
    ):
        self.situation = situation
        self.use_type, self.use_call = use_type, use_call
        self.k_situation, self.k_type, self.k_ratio, self.k_call = k_situation, k_type, k_ratio, k_call
        self.types = PLAY_TYPES if use_type else ["any"]
        self.calls = CALLS if use_call else ["any"]
        grid = list(itertools.product(*(FIXED_VALUES[c] for c in situation)))
        self.situations = {"|".join(map(str, combo)): i for i, combo in enumerate(grid)}

    # ---- indexes --------------------------------------------------------

    def situation_index(self, plays: pd.DataFrame) -> np.ndarray:
        rows = bucket(plays)[self.situation].astype(str)
        key = rows[self.situation[0]]
        for col in self.situation[1:]:
            key = key + "|" + rows[col]
        return key.map(self.situations).to_numpy(dtype=int)

    def _type_index(self, types: pd.Series) -> np.ndarray:
        return types.map(PLAY_TYPES.index).to_numpy() if self.use_type else np.zeros(len(types), dtype=int)

    def _call_index(self, calls: pd.Series) -> np.ndarray:
        return calls.map(CALLS.index).to_numpy() if self.use_call else np.zeros(len(calls), dtype=int)

    # ---- fitting --------------------------------------------------------

    def fit(self, train: pd.DataFrame) -> "SuccessModel":
        train = train[train["call"].notna()]
        y = train["success"].astype(float).to_numpy()
        s, t, c = self.situation_index(train), self._type_index(train[LABEL]), self._call_index(train["call"])
        S, T, C = len(self.situations), len(self.types), len(self.calls)

        def counts(*idx, shape):
            n, k = np.zeros(shape), np.zeros(shape)
            np.add.at(n, idx, 1)
            np.add.at(k, idx, y)
            return n, k

        overall = y.mean()
        n0, k0 = counts(s, shape=S)
        self.p0 = (k0 + self.k_situation * overall) / (n0 + self.k_situation)
        n1, k1 = counts(t, s, shape=(T, S))
        self.p1 = (k1 + self.k_type * self.p0) / (n1 + self.k_type)

        expected = np.zeros((C, T))
        np.add.at(expected, (c, t), self.p1[t, s])
        _, observed = counts(c, t, shape=(C, T))
        self.ratio = (observed + self.k_ratio) / (expected + self.k_ratio)
        self.plays_ct, _ = counts(c, t, shape=(C, T))

        prior = np.clip(self.p1[None] * self.ratio[:, :, None], EPS, 1 - EPS)
        n3, k3 = counts(c, t, s, shape=(C, T, S))
        self.p = np.clip((k3 + self.k_call * prior) / (n3 + self.k_call), EPS, 1 - EPS)  # [call, type, situation]
        return self

    # ---- predicting -----------------------------------------------------

    def predict(self, plays: pd.DataFrame) -> np.ndarray:
        """P(success) for each play's own call and play type."""
        s, t, c = self.situation_index(plays), self._type_index(plays[LABEL]), self._call_index(plays["call"])
        return self.p[c, t, s]

    def table(self, plays: pd.DataFrame) -> np.ndarray:
        """P(success) for every call and play type: plays x calls x play types (step c uses this)."""
        return self.p[:, :, self.situation_index(plays)].transpose(2, 0, 1)
