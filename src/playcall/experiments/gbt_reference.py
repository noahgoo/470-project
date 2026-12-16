"""Gradient-boosted trees vs. logistic regression (models/gbt.py).

1. Tree size (leaves, minimum plays per leaf) on the pick set.
2. GBT and LR with the same inputs, GBT with the raw numbers too, and
   averages of the two.
3. Paired differences on the pick set.
4. Which raw numbers matter: drop one at a time.
5. What the trees split on.

Run `uv run python -m playcall.experiments.gbt_reference` (about 5 min).
"""

import time

from playcall.data.clean import LABEL
from playcall.data.splits import load_splits
from playcall.evaluate import per_play_log_loss
from playcall.features.game import GAME_STRENGTH
from playcall.models.gbt import GBT, RAW_NUMERIC
from playcall.models.logreg import LogReg
from playcall.models.team import MAIN

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season, pick, pick_loss = splits.train, splits.season, splits.pick, splits.pick_loss

    # 1. Tree settings, with the same inputs as LR + team + game so far.
    print("Tree settings vs pick-set log loss (LR + team + game so far: see the table below):")
    losses = {}
    for leaves in (15, 31, 63):
        for min_leaf in (50, 200):
            model = GBT(params=dict(num_leaves=leaves, min_data_in_leaf=min_leaf)).fit(train)
            losses[leaves, min_leaf] = pick_loss(model.predict_proba(season))
            print(f"  {leaves:3} leaves, min {min_leaf:3} plays per leaf: {losses[leaves, min_leaf]:.4f}"
                  f"  ({model.n_trees} trees, {time.monotonic() - start:.0f}s)")
    leaves, min_leaf = min(losses, key=losses.get)
    best = dict(num_leaves=leaves, min_data_in_leaf=min_leaf)
    print()

    # 2. Variants with the best settings, and logistic regression to compare.
    lr_plain = LogReg().fit(train).predict_proba(season)
    lr_full = LogReg(team=MAIN, game=GAME_STRENGTH).fit(train).predict_proba(season)
    gbt_plain = GBT(team=None, game=None, params=best).fit(train).predict_proba(season)
    gbt_full = GBT(params=best).fit(train)
    gbt_raw = GBT(raw_numeric=RAW_NUMERIC, params=best).fit(train)
    full_probs, raw_probs = gbt_full.predict_proba(season), gbt_raw.predict_proba(season)
    models = {
        "LR": lr_plain,
        "GBT": gbt_plain,
        "LR + team + game so far": lr_full,
        "GBT + team + game so far": full_probs,
        "GBT + team + game so far + raw numbers": raw_probs,
        "average of LR and GBT (+ team + game)": (lr_full + full_probs) / 2,
        "average of LR and GBT (+ team + game + raw numbers)": (lr_full + raw_probs) / 2,
    }
    splits.report(models)

    # 3. Paired differences on the pick set (same plays, two models).
    base = per_play_log_loss(pick[LABEL], lr_full)
    print("Pick-set log loss minus LR + team + game so far (negative = better), ± paired standard error:")
    for m in list(models)[3:]:
        d = per_play_log_loss(pick[LABEL], models[m]) - base
        print(f"  {m:52} {d.mean():+.4f} ± {d.std(ddof=0) / len(d) ** 0.5:.4f}")

    # 4. Which raw numbers matter: drop one at a time.
    raw_loss = pick_loss(raw_probs)
    print(f"\nDropping one raw number (pick-set log loss; all of them: {raw_loss:.4f}, none: {pick_loss(full_probs):.4f}):")
    for col in RAW_NUMERIC:
        keep = [c for c in RAW_NUMERIC if c != col]
        loss = pick_loss(GBT(raw_numeric=keep, params=best).fit(train).predict_proba(season))
        print(f"  {col:15} {loss:.4f}  ({loss - raw_loss:+.4f})")

    print("\nWhat the trees split on (GBT + team + game so far + raw numbers), share of total gain:")
    print(gbt_raw.importance().head(15).round(3).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
