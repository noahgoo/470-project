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

Compared with the flat model in experiments/two_step_vs_flat.py.
"""

import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.models.logreg import LogReg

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
