"""Starting belief about the opponent: the offense as a child of play type.

Add one more node to the Bayes net (or each DBN slice): OFFENSE, a child of
play type. Its table P(offense | type) is learned online from that offense's
earlier games, so it encodes what we already believe about this opponent
before the game starts.

By Bayes' rule, P(offense | type) = P(type | offense) P(offense) / P(type),
and P(offense) is the same for all 7 types, so the node multiplies each play
type's score by

    theta_offense(type) / league_mix(type)

theta_offense is the offense's play mix, as a Dirichlet posterior:

    theta = (STRENGTH * league_mix  +  counts from the offense's earlier games this season
                                    +  LAST_SEASON * its counts from last season)
            / (total of the above)

- With no history, theta = league_mix and the node changes nothing.
- STRENGTH is how many plays of the league mix the prior is worth; the more
  games an offense has played, the more its own mix takes over.
- Only games played before this one count, so nothing leaks.

Because play type is observed after each snap, this node adds nothing to the
DBN's in-game update of the mode, so it combines with the DBN exactly: add its
log-factor to the DBN's prediction.

STRENGTH and LAST_SEASON were picked on P4 2025 with BYU's games left out
(see start_belief.py).
"""

import numpy as np
import pandas as pd

from playcall.bayes_net import normalize_log
from playcall.clean import LABEL, PLAY_TYPES

STRENGTH = 200.0
LAST_SEASON = 0.1


class TeamTendency:
    def __init__(self, strength: float = STRENGTH, last_season: float = LAST_SEASON):
        self.strength = strength
        self.last_season = last_season

    def fit(self, train: pd.DataFrame) -> "TeamTendency":
        counts = train[LABEL].value_counts().reindex(PLAY_TYPES, fill_value=0)
        self.league_mix = (counts / counts.sum()).to_numpy()
        # Each offense's counts by season, for next season's head start.
        self.season_counts = pd.crosstab([train["season"], train["offense"]], train[LABEL]).reindex(
            columns=PLAY_TYPES, fill_value=0
        )
        return self

    def log_factor(self, plays: pd.DataFrame) -> np.ndarray:
        """log(theta_offense(type) / league_mix(type)) for each play x type.

        `plays` must hold each offense's whole season up to the games being
        predicted: the earlier games are where the counts come from.
        """
        df = plays.reset_index(drop=True)
        onehot = pd.DataFrame(np.eye(len(PLAY_TYPES))[df[LABEL].map(PLAY_TYPES.index)], index=df.index)
        order = df.sort_values(["season", "offense", "game_date", "game_id"])
        keys = [order["season"], order["offense"], order["game_id"]]
        per_game = onehot.loc[order.index].groupby(keys, sort=False).sum()
        before = per_game.groupby(level=[0, 1], sort=False).cumsum() - per_game  # earlier games only
        counts = before.reindex(pd.MultiIndex.from_frame(df[["season", "offense", "game_id"]])).to_numpy()

        last = pd.MultiIndex.from_arrays([df["season"] - 1, df["offense"]])
        counts = counts + self.last_season * self.season_counts.reindex(last).fillna(0).to_numpy()

        theta = (counts + self.strength * self.league_mix) / (counts.sum(axis=1, keepdims=True) + self.strength)
        return np.log(theta / self.league_mix)

    def apply(self, probs: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
        """Add the offense node to a model's predictions for `plays`."""
        log_score = np.log(probs.loc[plays.index].to_numpy()) + self.log_factor(plays)
        return pd.DataFrame(normalize_log(log_score), index=plays.index, columns=PLAY_TYPES)
