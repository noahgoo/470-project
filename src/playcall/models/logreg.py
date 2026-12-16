"""Part 1 reference model: multinomial logistic regression (scikit-learn).

The Bayes net is generative: it models how each input depends on the play
type and needs edges to stop overlapping inputs from counting twice. Logistic
regression is discriminative: it learns P(type | inputs) directly,

    score_k = b_k + sum over inputs of w[input value, k] + sum_j v[j, k] * team_j
    P(type = k | inputs) = exp(score_k) / sum over types of exp(score)

so overlapping inputs just share the weight during fitting. It shows how much
the Bayes net's independence assumptions cost.

- Inputs: one-hot of the same bucketed inputs as the Bayes net (rare values
  grouped into "other"), plus down x distance x field zone as one combined input.
  A value never seen in training gets no weight.
- Team tendencies (optional): the offense node's 7 log-factors (team.py) as
  numeric features, so the model learns how much to trust them.
- Game so far (optional): the offense's earlier plays this game (game.py).
- `classes` and `fit(train, y)` let it predict other labels, e.g. run vs. pass
  (two_step.py). Rows where y is missing still feed the team and game counts.
- Fit: minimize average cross-entropy + L2/2 * sum of squared weights (the
  intercepts b aren't penalized). scikit-learn's alpha is L2 * number of plays.

The first version was hand-coded in numpy (softmax, its gradient, Adam). It
was swapped for scikit-learn's solver, which fits the same objective to
convergence (see the project guide for the check).

Compared with the Bayes net in experiments/logreg_reference.py.
"""


import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.features.buckets import RareGrouper, bucket
from playcall.features.game import GAME_INPUTS, game_features
from playcall.models.bayes_net import PFF_INPUTS, RARE_COLUMNS
from playcall.models.team import TeamTendency

INTERACTIONS = [["down", "distance_bucket", "field_zone"]]


class LogReg:
    def __init__(
        self,
        inputs: list[str] = PFF_INPUTS,
        distance: str = "distance_bucket",
        interactions: list[list[str]] = INTERACTIONS,
        l2: float = 1e-4,
        team: dict | None = None,
        game: float | None = None,
        game_inputs: list[str] = GAME_INPUTS,
        classes: list[str] = PLAY_TYPES,
        max_iter: int = 2000,
    ):
        # Down and yards to go are always in, with distance as `distance_bucket` (3
        # buckets) or a finer scheme (features/buckets.DISTANCE_SCHEMES).
        self.inputs = ["down", distance, *[c for c in inputs if c not in ("down", "distance_bucket", distance)]]
        self.interactions = [[distance if c == "distance_bucket" else c for c in combo] for combo in interactions]
        self.l2 = l2
        self.team_kwargs = team  # TeamTendency settings, or None for no team features
        self.game = game  # game-so-far inputs (game.py) with this prior strength, or None
        self.game_inputs = game_inputs  # which of game.py's categorical inputs to use
        self.classes = classes
        self.max_iter = max_iter

    def _frame(self, plays: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Each play's categorical inputs (columns) and numeric inputs (array)."""
        rows = self.grouper.transform(bucket(plays)).astype(str)
        cols = rows[self.inputs].copy()
        for combo in self.interactions:
            key = rows[combo[0]]
            for c in combo[1:]:
                key = key + "|" + rows[c]
            cols["x".join(combo)] = key
        numeric = [np.zeros((len(plays), 0))]
        if self.team is not None:
            numeric.append(self.team.log_factor(plays))
        if self.game is not None:
            game_cat, game_num = game_features(plays, self.league_mix, self.game)
            cols = cols.join(game_cat[self.game_inputs])
            numeric.append(game_num)
        return cols, np.hstack(numeric)

    def _matrix(self, cols: pd.DataFrame, numeric: np.ndarray):
        return sparse.hstack([self.encoder.transform(cols.to_numpy()), sparse.csr_matrix(numeric)]).tocsr()

    def fit(self, train: pd.DataFrame, y: pd.Series | None = None) -> "LogReg":
        """Fit to `y` (default: the play type). Rows where `y` is missing are
        used for the inputs (team and game-so-far counts) but not fitted."""
        y = train[LABEL] if y is None else y
        counts = train[LABEL].value_counts().reindex(PLAY_TYPES, fill_value=0)
        self.league_mix = (counts / counts.sum()).to_numpy()
        self.grouper = RareGrouper(RARE_COLUMNS).fit(bucket(train))
        self.team = TeamTendency(**self.team_kwargs).fit(train) if self.team_kwargs is not None else None

        cols, numeric = self._frame(train)
        fitted = y.notna().to_numpy()
        cols, numeric, y = cols[fitted], numeric[fitted], y[fitted].to_numpy()
        self.encoder = OneHotEncoder(handle_unknown="ignore").fit(cols.to_numpy())
        self.model = LogisticRegression(alpha=self.l2 * len(y), max_iter=self.max_iter)
        self.model.fit(self._matrix(cols, numeric), y)
        self.train_log_loss = -np.mean(np.log(self.model.predict_proba(self._matrix(cols, numeric))[
            np.arange(len(y)), np.searchsorted(self.model.classes_, y)]))
        return self

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        """With team or game features, pass each offense's whole season so far (see team.py)."""
        cols, numeric = self._frame(plays)
        probs = pd.DataFrame(self.model.predict_proba(self._matrix(cols, numeric)), columns=self.model.classes_)
        return probs[self.classes].set_axis(plays.index)
