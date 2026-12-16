"""Logistic regression vs. the Bayes net, with the same inputs (models/logreg.py).

1. Pick the L2 strength on the pick set, without and with team features.
2. Compare with the main Bayes net, with and without the offense node by look.

Run `uv run python -m playcall.experiments.logreg_reference` (under a minute).
"""

import time

from playcall.data.splits import load_splits
from playcall.models.bayes_net import STRUCTURES, BayesNet
from playcall.models.logreg import LogReg
from playcall.models.team import MAIN, TeamTendency

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season = splits.train, splits.season

    # 1. Pick the L2 strength, without and with team features.
    print("L2 strength vs pick-set log loss:")
    best = {}
    for label, team in [("no team features", None), ("with team features", MAIN)]:
        losses = {}
        for l2 in (1e-5, 1e-4, 1e-3, 1e-2):
            model = LogReg(l2=l2, team=team).fit(train)
            losses[l2] = splits.pick_loss(model.predict_proba(season))
            print(f"  {label:20} L2 {l2:g}: {losses[l2]:.4f}  (training loss {model.train_log_loss:.4f})")
        best[label] = min(losses, key=losses.get)
    print(f"({time.monotonic() - start:.0f}s)\n")

    # 2. Compare with the Bayes net, same inputs and team tendencies.
    net = BayesNet(**STRUCTURES["picked on P4, more inputs (structure.py)"]).fit(train).predict_proba(season)
    team = TeamTendency(**MAIN).fit(train)
    lr_plain = LogReg(l2=best["no team features"]).fit(train).predict_proba(season)
    lr_team = LogReg(l2=best["with team features"], team=MAIN).fit(train).predict_proba(season)
    splits.report({
        "Bayes net": net,
        "logistic regression": lr_plain,
        "Bayes net + offense node by look": team.apply(net, season),
        "logistic regression + team features": lr_team,
    })
    print(f"({time.monotonic() - start:.0f}s)")
