"""Starting belief about the opponent: the offense as a child of play type.

Add one more node to the Bayes net (or each DBN slice): OFFENSE, a child of
play type (and, optionally, of a situation S such as down or formation group).
Its table is learned online from that offense's earlier games, so it encodes
what we already believe about this opponent before the game starts.

Overall version (situation=None)
--------------------------------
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

By situation (situation=[...])
------------------------------
Teams differ more in some spots than overall (one team throws on 3rd and
short, another runs). Now the node's parents are play type and S, so it
multiplies each type's score by

    theta_offense,S(type) / league_S(type)

where league_S is the league's mix in situation S. theta_offense,S comes from
a two-level (hierarchical) prior:

    level 1: theta_offense            (the overall version above)
    level 2: theta_offense,S = (SITUATION_STRENGTH * prior_S + the offense's earlier plays in S)
                               / (total)
             prior_S ∝ league_S * theta_offense / league_mix

prior_S is the league's mix in S, tilted by the team's overall tendency. So a
situation the team has rarely been in falls back to the overall version
exactly, and a situation it's been in a lot uses its own mix there.

Only games played before this one count, so nothing leaks. Because play type
is observed after each snap, this node adds nothing to the DBN's in-game update
of the mode, so it combines with the DBN exactly: add its log-factor to the
DBN's prediction.

Settings were picked on P4 2025 with BYU's games left out (see experiments/start_belief.py
and experiments/team_situation.py).
"""

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.features.buckets import RareGrouper, bucket
from playcall.models.bayes_net import FIXED_VALUES, RARE_COLUMNS, normalize_log

STRENGTH = 200.0
LAST_SEASON = 0.1
# The main offense node: team tendencies by look, nested (picked in experiments/team_situation.py).
MAIN = dict(situation=["backset", "off_formation"], nested=True, situation_strength=50.0)
N_TYPES = len(PLAY_TYPES)


def _before(df: pd.DataFrame, group: list[str]) -> np.ndarray:
    """For each play: play-type counts in that group's earlier games (same season,
    offense and `group` values, games before this one)."""
    onehot = pd.DataFrame(np.eye(N_TYPES)[df[LABEL].map(PLAY_TYPES.index)], index=df.index)
    order = df.sort_values(["season", "offense", "game_date", "game_id"])
    keys = ["season", "offense", *group]
    per_game = onehot.loc[order.index].groupby([order[k] for k in [*keys, "game_id"]], sort=False).sum()
    before = per_game.groupby(level=list(range(len(keys))), sort=False).cumsum() - per_game
    return before.reindex(pd.MultiIndex.from_frame(df[[*keys, "game_id"]])).to_numpy()


class TeamTendency:
    def __init__(
        self,
        strength: float = STRENGTH,
        last_season: float = LAST_SEASON,
        situation: list[str] | None = None,
        situation_strength: float = 50.0,
        nested: bool = False,
    ):
        self.strength = strength
        self.last_season = last_season
        self.situation = situation or []
        self.situation_strength = situation_strength
        # nested=True: one level per column, each pulled toward the one before
        # (team -> team x backset -> team x backset x formation). Otherwise one
        # level for all the columns together.
        self.nested = nested

    def _levels(self) -> list[list[str]]:
        if not self.situation:
            return []
        if self.nested:
            return [self.situation[: i + 1] for i in range(len(self.situation))]
        return [self.situation]

    def _with_key(self, plays: pd.DataFrame) -> pd.DataFrame:
        """plays, plus one key column per level: the situation as one string, e.g. "3|long"."""
        df = plays.reset_index(drop=True)
        if self.situation:
            rows = self.grouper.transform(bucket(df))
            for i, cols in enumerate(self._levels()):
                key = rows[cols[0]].astype(str)
                for col in cols[1:]:
                    key = key + "|" + rows[col].astype(str)
                df[f"_s{i}"] = key.to_numpy()
        return df

    def fit(self, train: pd.DataFrame) -> "TeamTendency":
        counts = train[LABEL].value_counts().reindex(PLAY_TYPES, fill_value=0)
        self.league_mix = (counts / counts.sum()).to_numpy()
        # Each offense's counts by season, for next season's head start.
        self.season_counts = pd.crosstab([train["season"], train["offense"]], train[LABEL]).reindex(
            columns=PLAY_TYPES, fill_value=0
        )
        if self.situation:
            unknown = [c for c in self.situation if c not in FIXED_VALUES and c not in RARE_COLUMNS]
            if unknown:
                raise ValueError(f"Not a Bayes net input: {unknown}")
            self.grouper = RareGrouper(RARE_COLUMNS).fit(bucket(train))
            df = self._with_key(train)
            self.league_by_situation, self.season_counts_s = [], []
            for i in range(len(self._levels())):
                key = f"_s{i}"
                # League mix in each situation, add-1 smoothed.
                league_s = pd.crosstab(df[key], df[LABEL]).reindex(columns=PLAY_TYPES, fill_value=0) + 1
                self.league_by_situation.append(league_s.div(league_s.sum(axis=1), axis=0))
                self.season_counts_s.append(
                    pd.crosstab([df["season"], df["offense"], df[key]], df[LABEL]).reindex(
                        columns=PLAY_TYPES, fill_value=0
                    )
                )
        return self

    def _theta(self, df: pd.DataFrame) -> np.ndarray:
        """Level 1: each offense's overall play mix from its earlier games."""
        counts = _before(df, [])
        last = pd.MultiIndex.from_arrays([df["season"] - 1, df["offense"]])
        counts = counts + self.last_season * self.season_counts.reindex(last).fillna(0).to_numpy()
        return (counts + self.strength * self.league_mix) / (counts.sum(axis=1, keepdims=True) + self.strength)

    def log_factor(self, plays: pd.DataFrame) -> np.ndarray:
        """log of the offense node's factor for each play x type.

        `plays` must hold each offense's whole season up to the games being
        predicted: the earlier games are where the counts come from.
        """
        df = self._with_key(plays)
        theta, league = self._theta(df), np.broadcast_to(self.league_mix, (len(df), N_TYPES))
        s2 = self.situation_strength
        for i in range(len(self._levels())):
            key = f"_s{i}"
            league_s = self.league_by_situation[i].reindex(df[key]).to_numpy()
            league_s = np.where(np.isnan(league_s), league, league_s)  # a situation never seen in training
            # Prior: the league's mix in this situation, tilted by the level above.
            prior = league_s * theta / league
            prior /= prior.sum(axis=1, keepdims=True)
            counts = _before(df, [key])
            last = pd.MultiIndex.from_arrays([df["season"] - 1, df["offense"], df[key]])
            counts = counts + self.last_season * self.season_counts_s[i].reindex(last).fillna(0).to_numpy()
            theta = (counts + s2 * prior) / (counts.sum(axis=1, keepdims=True) + s2)
            league = league_s
        return np.log(theta / league)

    def apply(self, probs: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
        """Add the offense node to a model's predictions for `plays`."""
        log_score = np.log(probs.loc[plays.index].to_numpy()) + self.log_factor(plays)
        return pd.DataFrame(normalize_log(log_score), index=plays.index, columns=PLAY_TYPES)
