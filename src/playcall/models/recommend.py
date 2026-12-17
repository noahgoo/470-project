"""Part 2: recommend a defensive call for each play.

For each call c, the expected offense success before the snap is

    E[success | c] = sum over play types t of P(t | pre-snap look) * P(success | c, t, situation)

with P(t | look) from a Part 1 model and P(success | ...) from the success
model (success.py). The recommendation is the call with the lowest expected
success, among the allowed calls:
- used at least MIN_PLAYS times in that situation in training (so red zone
  coverage isn't recommended at midfield, and every call is one defenses
  actually play there; see allowed() for situations where no call is), and
- not in EXCLUDED ("Other" isn't a call family; plain Cover 0 didn't hold up).

Cap (max_share): no call may be recommended on more than that share of the
plays recommended together. A call over the cap keeps the plays where its edge
over the next best call is biggest; the rest go to their next best call. Only
pre-snap information is used.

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
# "Other" is bracket, prevent and miscellaneous, not a call family. Plain Cover 0
# (man coverage, no deep safety, no blitz) is rare and its 2024 estimate didn't
# hold up in 2025; leaving it out gives the best honest gain (experiments/part2_rare_calls.py).
EXCLUDED = ["Other", "Other + blitz", "Cover 0"]
# The main objective: P(success) + 3 x P(explosive play) (picked in experiments/part2_objectives.py).
# Success rate alone recommends almost only man coverage and goes with more explosive plays.
EXPLOSIVE_WEIGHT = 3.0
# No call may be recommended on more than this share of the plays recommended
# together (e.g. a season). Without a cap, Cover 0 + blitz was 50% of the picks;
# real defenses' most used call (Cover 3) is about 20% (experiments/part2_cap.py).
MAX_SHARE = 0.25


def main_objective(train: pd.DataFrame, **settings) -> list[tuple[SuccessModel, float]]:
    """The main objective's (model, weight) terms, fitted on `train` (plays with a call).
    `settings` override success.MAIN for both models (e.g. k_ratio)."""
    kw = {**SUCCESS_MAIN, **settings}
    success = SuccessModel(**kw).fit(train)
    explosive = SuccessModel(**kw, outcome="explosive").fit(train)
    return [(success, 1.0), (explosive, EXPLOSIVE_WEIGHT)]


class CallRecommender:
    def __init__(
        self,
        success: SuccessModel | list[tuple[SuccessModel, float]],
        min_plays: int = MIN_PLAYS,
        excluded: list[str] = EXCLUDED,
        max_share: float | None = None,
    ):
        # One fitted model, or (fitted model, weight) terms to add up.
        self.terms = [(success, 1.0)] if isinstance(success, SuccessModel) else success
        self.success = self.terms[0][0]  # for the allowed calls (all terms are fitted on the same plays)
        self.min_plays = min_plays
        self.excluded = excluded
        self.max_share = max_share  # None = no cap; the main setting is MAX_SHARE

    def allowed(self, plays: pd.DataFrame) -> np.ndarray:
        """plays x calls: which calls may be recommended on each play.

        A situation where no call reaches min_plays (rare spots like 4th & 11+ in
        the red zone) allows its most used calls instead: those used at least half
        as often as the top one. (Before this, no call was allowed there and the
        first call in CALLS, plain Cover 0, won by default.)
        """
        counts = self.success.plays_cs[:, self.success.situation_index(plays)].T.copy()
        counts[:, [CALLS.index(c) for c in self.excluded]] = -1
        ok = counts >= self.min_plays
        none = ~ok.any(axis=1)
        ok[none] = counts[none] >= 0.5 * counts[none].max(axis=1, keepdims=True)
        return ok

    def expected(self, plays: pd.DataFrame, type_probs: pd.DataFrame) -> np.ndarray:
        """plays x calls: the expected objective of each call, given P(play type) for each play."""
        p = type_probs.loc[plays.index, PLAY_TYPES].to_numpy()
        return sum(w * np.einsum("nt,nct->nc", p, model.table(plays)) for model, w in self.terms)

    def recommend(self, plays: pd.DataFrame, type_probs: pd.DataFrame) -> pd.Series:
        """The recommended call for each play (with the cap applied across `plays`)."""
        expected = np.where(self.allowed(plays), self.expected(plays, type_probs), np.inf)
        choice = expected.argmin(axis=1) if self.max_share is None else self._capped(expected)
        return pd.Series(np.array(CALLS)[choice], index=plays.index)

    def _capped(self, expected: np.ndarray) -> np.ndarray:
        """Best call per play, with no call on more than max_share of the plays.

        While some call is over the cap, it keeps the plays where it beats the next
        best open call by the most (where it matters most), and its other plays move
        to that next best call. A call that has been cut back is full: it takes no
        new plays. Each pass fills at least one call, so it ends within 18 passes.
        A play with no open alternative stays put.
        """
        n = len(expected)
        limit = int(np.floor(self.max_share * n))
        choice = expected.argmin(axis=1)
        full = np.zeros(expected.shape[1], dtype=bool)
        while True:
            counts = np.bincount(choice, minlength=len(full))
            over = np.flatnonzero((counts > limit) & ~full)
            if len(over) == 0:
                return choice
            c = over[np.argmax(counts[over])]
            rows = np.flatnonzero(choice == c)
            others = expected[rows].copy()
            others[:, full] = np.inf
            others[:, c] = np.inf
            alt = others.argmin(axis=1)
            regret = others[np.arange(len(rows)), alt] - expected[rows, c]  # cost of moving each play
            movable = np.isfinite(regret)
            keep = np.zeros(len(rows), dtype=bool)
            keep[~movable] = True  # nowhere else to go
            room = max(limit - (~movable).sum(), 0)
            order = np.argsort(-np.where(movable, regret, -np.inf), kind="stable")
            keep[order[:room]] = True
            choice[rows[~keep]] = alt[~keep]
            full[c] = True
