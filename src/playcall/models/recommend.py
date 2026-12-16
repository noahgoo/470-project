"""Part 2: recommend a defensive call for each play.

For each call c, the expected offense success before the snap is

    E[success | c] = sum over play types t of P(t | pre-snap look) * P(success | c, t, situation)

with P(t | look) from a Part 1 model and P(success | ...) from the success
model (success.py). The recommendation is the call with the lowest expected
success, among the allowed calls:
- used at least MIN_PLAYS times in that situation in training (so red zone
  coverage isn't recommended at midfield, and every call is one defenses
  actually play there), and
- not in EXCLUDED ("Other" is bracket, prevent and miscellaneous, not a call family).

Other objectives: pass several (model, weight) terms and the recommender
minimizes the weighted sum of their expected values, e.g.
[(success, 1), (explosive, 3)], the main objective (main_objective()), or
[(epa, 1)] for expected points (experiments/part2_objectives.py).
"""

import numpy as np
import pandas as pd

from playcall.data.clean import PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.models.success import MAIN as SUCCESS_MAIN
from playcall.models.success import SuccessModel

MIN_PLAYS = 30
EXCLUDED = ["Other", "Other + blitz"]
# The main objective: P(success) + 3 x P(explosive play) (picked in experiments/part2_objectives.py).
# Success rate alone recommends almost only man coverage and goes with more explosive plays.
EXPLOSIVE_WEIGHT = 3.0


def main_objective(train: pd.DataFrame) -> list[tuple[SuccessModel, float]]:
    """The main objective's (model, weight) terms, fitted on `train` (plays with a call)."""
    success = SuccessModel(**SUCCESS_MAIN).fit(train)
    explosive = SuccessModel(**SUCCESS_MAIN, outcome="explosive").fit(train)
    return [(success, 1.0), (explosive, EXPLOSIVE_WEIGHT)]


class CallRecommender:
    def __init__(
        self,
        success: SuccessModel | list[tuple[SuccessModel, float]],
        min_plays: int = MIN_PLAYS,
        excluded: list[str] = EXCLUDED,
    ):
        # One fitted model, or (fitted model, weight) terms to add up.
        self.terms = [(success, 1.0)] if isinstance(success, SuccessModel) else success
        self.success = self.terms[0][0]  # for the allowed calls (all terms are fitted on the same plays)
        self.min_plays = min_plays
        self.excluded = excluded

    def allowed(self, plays: pd.DataFrame) -> np.ndarray:
        """plays x calls: which calls may be recommended on each play."""
        ok = self.success.plays_cs[:, self.success.situation_index(plays)].T >= self.min_plays
        ok[:, [CALLS.index(c) for c in self.excluded]] = False
        return ok

    def expected(self, plays: pd.DataFrame, type_probs: pd.DataFrame) -> np.ndarray:
        """plays x calls: the expected objective of each call, given P(play type) for each play."""
        p = type_probs.loc[plays.index, PLAY_TYPES].to_numpy()
        return sum(w * np.einsum("nt,nct->nc", p, model.table(plays)) for model, w in self.terms)

    def recommend(self, plays: pd.DataFrame, type_probs: pd.DataFrame) -> pd.Series:
        """The recommended call for each play."""
        expected = np.where(self.allowed(plays), self.expected(plays, type_probs), np.inf)
        return pd.Series(np.array(CALLS)[expected.argmin(axis=1)], index=plays.index)
