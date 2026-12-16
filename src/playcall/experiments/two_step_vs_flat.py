"""Two-step prediction vs. the flat 7-way model (models/two_step.py).

Logistic regression with team features, flat vs. each grouping in
two_step.GROUPINGS, plus the pick-set log loss by real play type.

Run `uv run python -m playcall.experiments.two_step_vs_flat` (under a minute).
"""

import time

import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.splits import load_splits
from playcall.evaluate import per_play_log_loss
from playcall.models.logreg import LogReg
from playcall.models.team import MAIN
from playcall.models.two_step import GROUPINGS, TwoStep

MODEL = dict(team=MAIN)  # same settings as the flat model it's compared with

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season, pick = splits.train, splits.season, splits.pick

    models = {"flat (7-way)": LogReg(**MODEL).fit(train).predict_proba(season)}
    for name, groups in GROUPINGS.items():
        models[f"two-step: {name}"] = TwoStep(groups, **MODEL).fit(train).predict_proba(season)
        print(f"{name}: done ({time.monotonic() - start:.0f}s)")
    print()
    splits.report(models)

    # Per-type log loss on the pick set: where does two-step gain or lose?
    rows = {m: per_play_log_loss(pick[LABEL], p).groupby(pick[LABEL].to_numpy()).mean() for m, p in models.items()}
    print("Pick-set log loss by real play type:")
    print(pd.DataFrame(rows).reindex(PLAY_TYPES).round(3).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
