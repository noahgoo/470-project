"""Game-so-far inputs: what this offense has already done in this game.

The DBN tracks the game with a hidden mode. This is the simpler, direct
version for logistic regression: summarize the offense's earlier plays in
this game as inputs.

Categorical (one-hot in logistic regression):
- prev_type: the play type of the offense's previous play this game ("none" on its first).
- prev2_type: its last two play types, e.g. "dropback>inside_run". Not used by
  default (see GAME_INPUTS).
- prev_success: did the previous play succeed (yes / no / none)?
- drive_play: play number in the drive (1, 2, 3, 4+).
- opening: the offense's first 15 plays of the game (often scripted) vs. the rest.

Numeric:
- The game's play mix so far, as 7 log-factors like the offense node's:

      theta_game = (counts of earlier plays this game + GAME_STRENGTH * league_mix)
                   / (total of the above)
      feature(type) = log(theta_game(type) / league_mix(type))

  0 on the first play; grows as the offense shows its hand.

Only plays before this one count (play types are known once each play is
over), so nothing leaks. `plays` must hold every play of each game up to the
plays being predicted.
"""

import numpy as np
import pandas as pd

from playcall.clean import LABEL, PLAY_TYPES

GAME_STRENGTH = 100.0  # picked on the pick set; 25-100 all within 0.0006
OPENING_PLAYS = 15
CATEGORICAL = ["prev_type", "prev2_type", "prev_success", "drive_play", "opening"]
# The ones LogReg uses by default. prev2_type (about 50 values) overfits:
# dropping it improved the pick set from 1.2219 to 1.2208.
GAME_INPUTS = ["prev_type", "prev_success", "drive_play", "opening"]
N_TYPES = len(PLAY_TYPES)


def game_features(plays: pd.DataFrame, league_mix: np.ndarray, strength: float = GAME_STRENGTH):
    """(categorical DataFrame, numeric array plays x 7), both in the order of `plays`."""
    df = plays.sort_values(["game_id", "offense", "sort_order"])
    seq = df.groupby(["game_id", "offense"], sort=False)

    prev = seq[LABEL].shift(1)
    prev2 = seq[LABEL].shift(2)
    prev_success = seq["success"].shift(1)
    n_before = seq.cumcount()
    drive_play = pd.to_numeric(df["drive_play"], errors="coerce")

    cat = pd.DataFrame(
        {
            "prev_type": prev.fillna("none"),
            "prev2_type": (prev2.fillna("none") + ">" + prev.fillna("none")),
            "prev_success": prev_success.map({True: "yes", False: "no"}).fillna("none"),
            "drive_play": drive_play.clip(upper=4).astype("Int64").astype(str).replace({"4": "4+", "<NA>": "none"}),
            "opening": np.where(n_before < OPENING_PLAYS, "opening", "rest"),
        },
        index=df.index,
    )

    onehot = pd.DataFrame(np.eye(N_TYPES)[df[LABEL].map(PLAY_TYPES.index)], index=df.index)
    before = onehot.groupby([df["game_id"], df["offense"]], sort=False).cumsum() - onehot
    counts = before.to_numpy()
    theta = (counts + strength * league_mix) / (counts.sum(axis=1, keepdims=True) + strength)
    num = pd.DataFrame(np.log(theta / league_mix), index=df.index)

    return cat.loc[plays.index], num.loc[plays.index].to_numpy()


if __name__ == "__main__":
    import time

    from playcall.clean import load_plays
    from playcall.evaluate import compare, score
    from playcall.logreg import LogReg
    from playcall.pff import load_pff_plays, with_staff_labels
    from playcall.pff_download import P4_TEAMS
    from playcall.team import MAIN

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

    # 1. Prior strength, all 5 categorical game inputs on. (L2 1e-3 was worse than 1e-4 at every strength.)
    plain = LogReg(team=MAIN).fit(train).predict_proba(season)
    print(f"LR + team features (no game inputs): pick-set log loss {pick_loss(plain):.4f}")
    l2, losses = 1e-4, {}
    for strength in (10.0, 25.0, 50.0, 100.0):
        model = LogReg(team=MAIN, game=strength, l2=l2, game_inputs=CATEGORICAL)
        losses[strength, l2] = pick_loss(model.fit(train).predict_proba(season))
        print(f"  + game inputs, strength {strength:g}: {losses[strength, l2]:.4f}")
    strength, l2 = min(losses, key=losses.get)
    print(f"({time.monotonic() - start:.0f}s)\n")

    # 2. Which game inputs matter: drop one at a time.
    print("Dropping one game input (pick-set log loss; higher = it mattered):")
    print(f"  {'none dropped':14} {losses[strength, l2]:.4f}")
    for col in CATEGORICAL:
        keep = [c for c in CATEGORICAL if c != col]
        loss = pick_loss(LogReg(team=MAIN, game=strength, l2=l2, game_inputs=keep).fit(train).predict_proba(season))
        print(f"  {col:14} {loss:.4f}")
    only_mix = pick_loss(LogReg(team=MAIN, game=strength, l2=l2, game_inputs=[]).fit(train).predict_proba(season))
    print(f"  {'all 5 categorical (mix only)':14} {only_mix:.4f}")
    print(f"({time.monotonic() - start:.0f}s)\n")

    # 3. Score on both sets, with GAME_INPUTS (prev2_type dropped).
    with_game = LogReg(team=MAIN, game=strength, l2=l2, game_inputs=GAME_INPUTS).fit(train).predict_proba(season)
    models = {"LR + team features": plain, f"LR + team + game so far (strength {strength:g})": with_game}
    for name, plays in [("P4 2025, BYU games left out (PFF-rule labels)", pick), ("BYU 2025 (staff labels)", val)]:
        print(f"Scored on {name}:")
        print(compare({m: score(plays[LABEL], p.loc[plays.index]) for m, p in models.items()}).to_string(), "\n")
    print(f"({time.monotonic() - start:.0f}s)")
