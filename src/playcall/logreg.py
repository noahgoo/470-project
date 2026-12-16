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
  intercepts b aren't penalized). scikit-learn's C is 1 / (L2 * number of plays).

The first version was hand-coded in numpy (softmax, its gradient, Adam). It
was swapped for scikit-learn's solver, which fits the same objective to
convergence (see the project guide for the check).

Run `uv run python -m playcall.logreg` (about a minute).
"""

import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from playcall.bayes_net import PFF_INPUTS, RARE_COLUMNS, STRUCTURES, BayesNet
from playcall.clean import LABEL, PLAY_TYPES, load_plays
from playcall.evaluate import compare, score
from playcall.features import RareGrouper, bucket
from playcall.game import GAME_INPUTS, game_features
from playcall.pff import load_pff_plays, with_staff_labels
from playcall.pff_download import P4_TEAMS
from playcall.team import MAIN, TeamTendency

INTERACTIONS = [["down", "distance_bucket", "field_zone"]]


class LogReg:
    def __init__(
        self,
        inputs: list[str] = PFF_INPUTS,
        interactions: list[list[str]] = INTERACTIONS,
        l2: float = 1e-4,
        team: dict | None = None,
        game: float | None = None,
        game_inputs: list[str] = GAME_INPUTS,
        classes: list[str] = PLAY_TYPES,
        max_iter: int = 2000,
    ):
        self.inputs = ["down", "distance_bucket", *[c for c in inputs if c not in ("down", "distance_bucket")]]
        self.interactions = interactions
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
        self.model = LogisticRegression(C=1 / (self.l2 * len(y)), max_iter=self.max_iter)
        self.model.fit(self._matrix(cols, numeric), y)
        self.train_log_loss = -np.mean(np.log(self.model.predict_proba(self._matrix(cols, numeric))[
            np.arange(len(y)), np.searchsorted(self.model.classes_, y)]))
        return self

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        """With team or game features, pass each offense's whole season so far (see team.py)."""
        cols, numeric = self._frame(plays)
        probs = pd.DataFrame(self.model.predict_proba(self._matrix(cols, numeric)), columns=self.model.classes_)
        return probs[self.classes].set_axis(plays.index)


if __name__ == "__main__":
    start = time.monotonic()
    pff = load_pff_plays(offenses=None)
    byu = with_staff_labels(pff, load_plays())
    train = pff[pff["offense"].isin(P4_TEAMS) & (pff["season"] == 2024)]
    opponents = set(byu.loc[byu["season"] == 2025, "offense"])
    season = pff[(pff["season"] == 2025) & pff["offense"].isin(P4_TEAMS | opponents)].set_index("play_id", drop=False)
    pick = season[season["offense"].isin(P4_TEAMS) & ~season["game_id"].isin(byu["game_id"])]
    val = byu[byu["season"] == 2025].set_index("play_id", drop=False)

    def pick_loss(probs: pd.DataFrame) -> float:
        return score(pick[LABEL], probs.loc[pick.index])["log_loss"]

    # 1. Pick the L2 strength, without and with team features.
    print("L2 strength vs pick-set log loss:")
    best = {}
    for label, team in [("no team features", None), ("with team features", MAIN)]:
        losses = {}
        for l2 in (1e-5, 1e-4, 1e-3, 1e-2):
            model = LogReg(l2=l2, team=team).fit(train)
            losses[l2] = pick_loss(model.predict_proba(season))
            print(f"  {label:20} L2 {l2:g}: {losses[l2]:.4f}  (training loss {model.train_log_loss:.4f})")
        best[label] = min(losses, key=losses.get)
    print(f"({time.monotonic() - start:.0f}s)\n")

    # 2. Compare with the Bayes net, same inputs and team tendencies.
    net = BayesNet(**STRUCTURES["picked on P4, more inputs (structure.py)"]).fit(train).predict_proba(season)
    team = TeamTendency(**MAIN).fit(train)
    lr_plain = LogReg(l2=best["no team features"]).fit(train).predict_proba(season)
    lr_team = LogReg(l2=best["with team features"], team=MAIN).fit(train).predict_proba(season)
    models = {
        "Bayes net": net,
        "logistic regression": lr_plain,
        "Bayes net + offense node by look": team.apply(net, season),
        "logistic regression + team features": lr_team,
    }
    for name, plays in [("P4 2025, BYU games left out (PFF-rule labels)", pick), ("BYU 2025 (staff labels)", val)]:
        print(f"Scored on {name}:")
        print(compare({m: score(plays[LABEL], p.loc[plays.index]) for m, p in models.items()}).to_string(), "\n")
    print(f"({time.monotonic() - start:.0f}s)")
