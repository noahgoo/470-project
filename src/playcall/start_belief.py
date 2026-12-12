"""Starting belief about the opponent, from its earlier games. Two ways:

1. DBN mode carry-over (dbn.py, carry_over=True): each offense's season is one
   sequence, so a game starts from the mode belief at the end of its previous game.
2. Offense node (team.py): the offense as a child of play type, with its table
   learned online from the offense's earlier games (plus a little of last season).

All models are trained on every P4 offense's 2024 plays. Predictions run
forward through every 2025 game in date order, so a game's starting belief
only ever uses earlier games. Non-P4 offenses only have their games against P4
teams in the data, so their history is shorter.

Scored on:
- P4 2025 with BYU's games left out (PFF-rule labels): used for choices
- BYU 2025 (staff labels): the real target, reported

Run `uv run python -m playcall.start_belief` (a few minutes).
"""

import time

import numpy as np
import pandas as pd

from playcall.bayes_net import STRUCTURES, BayesNet
from playcall.clean import LABEL, PLAY_TYPES, load_plays
from playcall.dbn import DBN
from playcall.evaluate import MIN_PROB, compare, score
from playcall.pff import load_pff_plays, with_staff_labels
from playcall.pff_download import P4_TEAMS
from playcall.team import TeamTendency

NET = STRUCTURES["picked on P4, more inputs (structure.py)"]
N_MODES = 4  # best of 2, 3, 4, 6 on the pick set (1.296 / 1.297 / 1.296 / 1.296 fresh each game)
SEEDS = range(3)
RESTARTS = 5


def per_play_log_loss(labels: pd.Series, probs: pd.DataFrame) -> pd.Series:
    y = labels.map(PLAY_TYPES.index).to_numpy()
    p = probs.loc[labels.index].to_numpy()[np.arange(len(y)), y]
    return pd.Series(-np.log(np.clip(p, MIN_PROB, 1)), index=labels.index)


if __name__ == "__main__":
    start = time.monotonic()
    pff = load_pff_plays(offenses=None)
    byu = with_staff_labels(pff, load_plays())
    train = pff[pff["offense"].isin(P4_TEAMS) & (pff["season"] == 2024)]

    # Every 2025 play by a P4 offense or a BYU opponent: the full season, for the history.
    opponents = set(byu.loc[byu["season"] == 2025, "offense"])
    season = pff[(pff["season"] == 2025) & pff["offense"].isin(P4_TEAMS | opponents)]
    season = season.set_index("play_id", drop=False)

    pick = season[season["offense"].isin(P4_TEAMS) & ~season["game_id"].isin(byu["game_id"])]
    val = byu[byu["season"] == 2025].set_index("play_id", drop=False)
    print(f"Train: {len(train):,} P4 plays (2024). Pick set: {len(pick):,} plays. BYU 2025: {len(val)} plays.\n")

    # 1. Pick the offense node's prior strength and last-season weight.
    net_probs = BayesNet(**NET).fit(train).predict_proba(season)
    print("Offense node settings, Bayes net + offense node, log loss on the pick set:")
    sweep = {}
    for strength in (100, 200, 400):
        for last in (0.0, 0.1, 0.25, 0.5):
            team = TeamTendency(strength, last).fit(train)
            sweep[(strength, last)] = score(pick[LABEL], team.apply(net_probs, season).loc[pick.index])["log_loss"]
    print(pd.Series(sweep).unstack().rename_axis(index="strength", columns="last season").round(4).to_string())
    team = TeamTendency(*min(sweep, key=sweep.get)).fit(train)
    print(f"Using strength {team.strength:g}, last season x{team.last_season:g}\n")

    # 2. The models. Each -> list of probability tables over `season` (one per seed).
    probs: dict[str, list[pd.DataFrame]] = {
        "Bayes net": [net_probs],
        "Bayes net + offense node": [team.apply(net_probs, season)],
    }
    fitted = {}
    for carry in (False, True):
        name = f"DBN {N_MODES} modes, {'mode carry-over' if carry else 'fresh each game'}"
        fitted[name] = [
            DBN(n_modes=N_MODES, seed=s, n_restarts=RESTARTS, child_net=NET, carry_over=carry).fit(train)
            for s in SEEDS
        ]
        probs[name] = [m.predict_proba(season) for m in fitted[name]]
        probs[f"{name} + offense node"] = [team.apply(p, season) for p in probs[name]]
        print(f"  fitted {name} ({time.monotonic() - start:.0f}s)")

    def table(plays: pd.DataFrame) -> pd.DataFrame:
        rows = {}
        for name, runs in probs.items():
            scores = [score(plays[LABEL], p.loc[plays.index]) for p in runs]
            rows[name] = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
        return compare(rows)

    print("\nScored on P4 2025, BYU games left out (PFF-rule labels):")
    print(table(pick).to_string())
    print("\nScored on BYU 2025 (staff labels):")
    print(table(val).to_string())

    # 3. Where does it help? By how many games the offense had already played, and by play in game.
    games_before = (
        season.drop_duplicates(["offense", "game_id"])
        .sort_values(["offense", "game_date"])
        .assign(n=lambda d: d.groupby("offense").cumcount())
        .set_index(["offense", "game_id"])["n"]
    )
    n_before = pd.Series(
        games_before.reindex(pd.MultiIndex.from_frame(pick[["offense", "game_id"]])).to_numpy(), index=pick.index
    )
    by_game = pd.cut(n_before, [-1, 0, 2, 5, 99], labels=["1st game", "games 2-3", "games 4-6", "games 7+"])
    nth_play = pick.sort_values(["game_id", "offense", "sort_order"]).groupby(["game_id", "offense"]).cumcount()
    by_play = pd.cut(nth_play.reindex(pick.index), [-1, 9, 24, 44, 999], labels=["plays 1-10", "11-25", "26-45", "46+"])

    shown = ["Bayes net", "Bayes net + offense node", f"DBN {N_MODES} modes, mode carry-over",
             f"DBN {N_MODES} modes, fresh each game + offense node"]
    per_play = {"plays": pd.Series(1, index=pick.index)}
    for name in shown:
        per_play[name] = pd.concat([per_play_log_loss(pick[LABEL], p) for p in probs[name]], axis=1).mean(axis=1)
    per_play = pd.DataFrame(per_play)
    agg = {"plays": "sum", **{n: "mean" for n in shown}}
    print("\nLog loss on the pick set, by how many games the offense had already played this season:")
    print(per_play.groupby(by_game, observed=True).agg(agg).round(3).to_string())
    print("\n... and by how far into the game:")
    print(per_play.groupby(by_play, observed=True).agg(agg).round(3).to_string())

    m = fitted[f"DBN {N_MODES} modes, mode carry-over"][0]
    print(f"\nDBN {N_MODES} modes, mode carry-over (seed 0):")
    print(f"  share of passes in each mode                {np.round(m.mode_pass_share, 2).tolist()}")
    print(f"  P(same mode next play)                      {np.round(np.diag(m.trans), 3).tolist()}")
    print(f"  P(same mode at the start of the next game)  {np.round(np.diag(m.trans_game), 2).tolist()}")
    print(f"\n({time.monotonic() - start:.0f}s)")
