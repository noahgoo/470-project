"""Part 1 reference model: gradient-boosted trees (LightGBM).

Logistic regression adds up one weight per input value. Boosting adds up
hundreds of small trees, so its "weights" can depend on combinations of
inputs (pistol matters, but only on early downs) without us listing them.

    score_k = sum over trees of tree_k(inputs)          (one tree per type per round)
    P(type = k | inputs) = softmax(score)_k

Each round fits a new tree to the gradient of the log loss (predicted -
actual, as in logistic regression), shrunk by the learning rate.

- Inputs: the same bucketed categories as logistic regression, down and yards
  to go included (LightGBM splits categories natively), the offense node's 7 log-factors (team features) and
  the game-so-far inputs (game.py). Optionally the raw numbers behind the
  buckets (distance, yards to goal, score, clock, ...): trees can pick their
  own cut points.
- Number of trees: early stopping on 20% of the training games, then a refit
  on every training play with that many trees.
- Tree settings (leaves, minimum plays per leaf) are picked on the pick set,
  like logistic regression's L2.

Compared with logistic regression in experiments/gbt_reference.py.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.features.buckets import RareGrouper, bucket
from playcall.features.game import GAME_INPUTS, GAME_STRENGTH, game_features
from playcall.models.bayes_net import PFF_INPUTS, RARE_COLUMNS
from playcall.models.team import MAIN, TeamTendency

# Pre-snap numbers behind the buckets (and a few the buckets leave out).
RAW_NUMERIC = ["distance", "yards_to_goal", "score_diff", "quarter", "clock_seconds", "prev_gain", "off_timeouts"]

PARAMS = dict(
    objective="multiclass",
    num_class=len(PLAY_TYPES),
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    cat_smooth=10.0,
    verbose=-1,
)


class GBT:
    def __init__(
        self,
        inputs: list[str] = PFF_INPUTS,
        distance: str = "distance_bucket",
        raw_numeric: list[str] | None = None,
        team: dict | None = MAIN,
        game: float | None = GAME_STRENGTH,
        game_inputs: list[str] = GAME_INPUTS,
        params: dict | None = None,
        valid_share: float = 0.2,
        max_trees: int = 3000,
        seed: int = 0,
    ):
        # Down and yards to go are always in, as in logreg.py. (Before 2026-12-16
        # they were left out by mistake: PFF_INPUTS doesn't include them.)
        self.inputs = ["down", distance, *[c for c in inputs if c not in ("down", "distance_bucket", distance)]]
        self.raw_numeric = raw_numeric or []
        self.team_kwargs = team
        self.game = game
        self.game_inputs = game_inputs
        self.params = {**PARAMS, **(params or {}), "seed": seed}
        self.valid_share = valid_share
        self.max_trees = max_trees
        self.seed = seed

    def _frame(self, plays: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Categorical inputs (as text) and numeric inputs, one row per play."""
        cats = self.grouper.transform(bucket(plays))[self.inputs].astype(str)
        nums = [plays[self.raw_numeric].astype("float64").to_numpy()]
        if self.team is not None:
            nums.append(self.team.log_factor(plays))
        if self.game is not None:
            game_cat, game_num = game_features(plays, self.league_mix, self.game)
            cats = cats.join(game_cat[self.game_inputs])
            nums.append(game_num)
        return cats, np.hstack(nums)

    def _matrix(self, plays: pd.DataFrame) -> np.ndarray:
        """Categories become integer codes (unseen = -1, which LightGBM treats as missing)."""
        cats, nums = self._frame(plays)
        codes = np.column_stack(
            [cats[c].map(self.vocab[c]).fillna(-1).to_numpy(dtype=float) for c in cats.columns]
        )
        return np.hstack([codes, nums])

    def feature_names(self) -> list[str]:
        team = [f"team:{t}" for t in PLAY_TYPES] if self.team is not None else []
        game = [f"game:{t}" for t in PLAY_TYPES] if self.game is not None else []
        return [*self.cat_columns, *self.raw_numeric, *team, *game]

    def fit(self, train: pd.DataFrame) -> "GBT":
        counts = train[LABEL].value_counts().reindex(PLAY_TYPES, fill_value=0)
        self.league_mix = (counts / counts.sum()).to_numpy()
        self.grouper = RareGrouper(RARE_COLUMNS).fit(bucket(train))
        self.team = TeamTendency(**self.team_kwargs).fit(train) if self.team_kwargs is not None else None

        cats, _ = self._frame(train)
        self.cat_columns = list(cats.columns)
        self.vocab = {c: {v: i for i, v in enumerate(sorted(cats[c].unique()))} for c in self.cat_columns}
        X = self._matrix(train)
        y = train[LABEL].map(PLAY_TYPES.index).to_numpy()
        cat_idx = list(range(len(self.cat_columns)))

        # Early stopping on a random 20% of the training games.
        rng = np.random.default_rng(self.seed)
        games = train["game_id"].unique()
        held = train["game_id"].isin(rng.choice(games, int(len(games) * self.valid_share), replace=False)).to_numpy()
        fit_set = lgb.Dataset(X[~held], y[~held], categorical_feature=cat_idx, free_raw_data=False)
        stop_set = lgb.Dataset(X[held], y[held], categorical_feature=cat_idx, reference=fit_set)
        first = lgb.train(
            self.params, fit_set, num_boost_round=self.max_trees, valid_sets=[stop_set],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        # Refit on every training play; with 25% more plays, allow 25% more trees.
        self.n_trees = int(first.best_iteration / (1 - self.valid_share))
        full = lgb.Dataset(X, y, categorical_feature=cat_idx)
        self.booster = lgb.train(self.params, full, num_boost_round=self.n_trees)
        return self

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        """With team or game features, pass each offense's whole season so far (see team.py)."""
        probs = self.booster.predict(self._matrix(plays))
        return pd.DataFrame(probs, index=plays.index, columns=PLAY_TYPES)

    def importance(self) -> pd.Series:
        """Total log-loss reduction from each input's splits, as a share of the total."""
        gain = pd.Series(self.booster.feature_importance("gain"), index=self.feature_names())
        return (gain / gain.sum()).sort_values(ascending=False)
