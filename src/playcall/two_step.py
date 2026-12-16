"""Two-step prediction: first the group (run or pass), then the type within it.

    P(type) = P(group) * P(type | group)

Step 1 is a logistic regression over the groups, trained on every play.
Step 2 is one logistic regression per group, trained only on that group's
plays, so it spends all its weights telling apart types that look alike
(inside vs. outside run; dropback vs. play-action vs. screen).

A flat 7-way softmax and this two-step model are different model families,
so either can win. A group with one type (gadget) needs no step 2.

Groupings tried (which types go together):
- "run / pass": RPO with the runs, as in evaluate.RUN_PASS.
- "rpo as pass": RPO with the passes (the PFF rule labels an RPO only when the QB threw).
- "run action": plays that show a run fake (runs, RPO, play-action) vs. dropback and screen.

Run `uv run python -m playcall.two_step` (a few minutes).
"""

import numpy as np
import pandas as pd

from playcall.clean import LABEL, PLAY_TYPES
from playcall.logreg import LogReg

GROUPINGS = {
    "run / pass": {
        "run": ["inside_run", "outside_run", "rpo"],
        "pass": ["dropback", "play_action", "screen"],
        "gadget": ["gadget"],
    },
    "rpo as pass": {
        "run": ["inside_run", "outside_run"],
        "pass": ["dropback", "play_action", "screen", "rpo"],
        "gadget": ["gadget"],
    },
    "run action": {
        "run action": ["inside_run", "outside_run", "rpo", "play_action"],
        "no run action": ["dropback", "screen"],
        "gadget": ["gadget"],
    },
}


class TwoStep:
    def __init__(self, groups: dict[str, list[str]], **logreg_kwargs):
        if sorted(t for ts in groups.values() for t in ts) != sorted(PLAY_TYPES):
            raise ValueError("Each play type must be in exactly one group")
        self.groups = groups
        self.kwargs = logreg_kwargs

    def fit(self, train: pd.DataFrame) -> "TwoStep":
        group_of = {t: g for g, types in self.groups.items() for t in types}
        y = train[LABEL]
        self.step1 = LogReg(classes=list(self.groups), **self.kwargs).fit(train, y.map(group_of))
        # Step 2 fits on its group's plays only, but sees every play for the
        # team and game-so-far counts.
        self.step2 = {
            g: LogReg(classes=types, **self.kwargs).fit(train, y.where(y.isin(types)))
            for g, types in self.groups.items()
            if len(types) > 1
        }
        return self

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        p_group = self.step1.predict_proba(plays)
        out = pd.DataFrame(0.0, index=plays.index, columns=PLAY_TYPES)
        for g, types in self.groups.items():
            if len(types) == 1:
                out[types[0]] = p_group[g]
            else:
                out[types] = self.step2[g].predict_proba(plays)[types].to_numpy() * p_group[[g]].to_numpy()
        return out


if __name__ == "__main__":
    import time

    from playcall.clean import load_plays
    from playcall.evaluate import compare, score
    from playcall.pff import load_pff_plays, with_staff_labels
    from playcall.pff_download import P4_TEAMS
    from playcall.team import MAIN

    MODEL = dict(team=MAIN)  # same settings as the flat model it's compared with

    start = time.monotonic()
    pff = load_pff_plays(offenses=None)
    byu = with_staff_labels(pff, load_plays())
    train = pff[pff["offense"].isin(P4_TEAMS) & (pff["season"] == 2024)]
    opponents = set(byu.loc[byu["season"] == 2025, "offense"])
    season = pff[(pff["season"] == 2025) & pff["offense"].isin(P4_TEAMS | opponents)].set_index("play_id", drop=False)
    pick = season[season["offense"].isin(P4_TEAMS) & ~season["game_id"].isin(byu["game_id"])]
    val = byu[byu["season"] == 2025].set_index("play_id", drop=False)

    models = {"flat (7-way)": LogReg(**MODEL).fit(train).predict_proba(season)}
    for name, groups in GROUPINGS.items():
        models[f"two-step: {name}"] = TwoStep(groups, **MODEL).fit(train).predict_proba(season)
        print(f"{name}: done ({time.monotonic() - start:.0f}s)")
    print()

    for name, plays in [("P4 2025, BYU games left out (PFF-rule labels)", pick), ("BYU 2025 (staff labels)", val)]:
        print(f"Scored on {name}:")
        print(compare({m: score(plays[LABEL], p.loc[plays.index]) for m, p in models.items()}).to_string(), "\n")

    # Per-type log loss on the pick set: where does two-step gain or lose?
    y = pick[LABEL].map(PLAY_TYPES.index).to_numpy()
    rows = {}
    for m, p in models.items():
        p_true = np.clip(p.loc[pick.index].to_numpy()[np.arange(len(y)), y], 1e-15, 1)
        rows[m] = pd.Series(-np.log(p_true)).groupby(pick[LABEL].to_numpy()).mean()
    print("Pick-set log loss by real play type:")
    print(pd.DataFrame(rows).reindex(PLAY_TYPES).round(3).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
