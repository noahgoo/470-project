"""Part 2, step b: the success model, P(offense success | call, play type, situation).

Trained on 2024 (every game with a P4 team). Choices are made on 2025 with
BYU's games left out; BYU's 2025 defense (staff play-type labels) is reported.
Scored by log loss on success (yes / no), lower is better.

1. Situation buckets, then the prior strengths (models/success.py).
2. Each level's worth: overall rate -> situation -> + play type -> + call.
   Logistic regression (scikit-learn) on the same information as a reference.
3. The call effects after adjusting for the situation: for each call and play
   type, how much more or less often the offense succeeds than expected.
4. Calibration of the full model.

Run `uv run python -m playcall.experiments.part2_success` (about a minute).
"""

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.data.splits import load_splits
from playcall.features.buckets import bucket
from playcall.models.success import SITUATION, SuccessModel

MIN_PLAYS = 200  # call x type cells with fewer training plays are left blank in table 3


def log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-play log loss for a yes/no outcome."""
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def lr_reference(train: pd.DataFrame, plays: pd.DataFrame, situation: list[str], l2: float = 1e-4) -> np.ndarray:
    """Logistic regression: situation, play type, call, call x type, type x situation (one-hot)."""
    def columns(df):
        b = bucket(df)[situation].astype(str)
        s = b[situation[0]] + "|" + b[situation[1]] + "|" + b[situation[2]]
        t, c = df[LABEL].astype(str), df["call"].astype(str)
        return pd.DataFrame({"s": s, "t": t, "c": c, "ct": c + "|" + t, "ts": t + "|" + s}).to_numpy()

    enc = OneHotEncoder(handle_unknown="ignore").fit(columns(train))
    y = train["success"].astype(int).to_numpy()
    model = LogisticRegression(alpha=l2 * len(y), max_iter=2000).fit(enc.transform(columns(train)), y)
    return model.predict_proba(enc.transform(columns(plays)))[:, 1]


if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    pff = splits.pff[splits.pff["call"].notna()]
    train = pff[pff["season"] == 2024]
    pick = pff[(pff["season"] == 2025) & ~pff["game_id"].isin(splits.byu["game_id"])]
    byu = splits.val[splits.val["call"].notna()]  # BYU on defense, staff play-type labels
    y_pick, y_byu = pick["success"].astype(float).to_numpy(), byu["success"].astype(float).to_numpy()
    print(f"Train: {len(train):,} plays (2024). Pick: {len(pick):,} plays (2025, BYU games left out). "
          f"BYU defense 2025: {len(byu)} plays.\n")

    def pick_loss(model: SuccessModel) -> float:
        return log_loss(y_pick, model.fit(train).predict(pick)).mean()

    # 1. Situation buckets, then prior strengths.
    print("1. Situation buckets (default prior strengths), pick-set log loss:")
    situations = {"down x 3 distance buckets x field zone": SITUATION,
                  "down x 6 distance buckets x field zone": ["down", "distance_6", "field_zone"]}
    by_sit = {name: pick_loss(SuccessModel(situation=sit)) for name, sit in situations.items()}
    for name, loss in by_sit.items():
        print(f"   {name:40} {loss:.4f}")
    situation = situations[min(by_sit, key=by_sit.get)]

    grid = {}
    for k_type, k_ratio, k_call in itertools.product((20, 50, 200), (20, 100, 500), (50, 200, 1000)):
        model = SuccessModel(situation=situation, k_type=k_type, k_ratio=k_ratio, k_call=k_call)
        grid[k_type, k_ratio, k_call] = pick_loss(model)
    k_type, k_ratio, k_call = min(grid, key=grid.get)
    best = dict(situation=situation, k_type=k_type, k_ratio=k_ratio, k_call=k_call)
    # (Call strengths past 1000 score the same: the call x type x situation cell adds nothing to level 2.)
    print(f"   prior strengths: type {k_type}, ratio {k_ratio}, call {k_call} -> {grid[k_type, k_ratio, k_call]:.4f}"
          f" (worst in grid {max(grid.values()):.4f})  ({time.monotonic() - start:.0f}s)\n")

    # 2. What each level adds.
    full = SuccessModel(**best).fit(train)
    models = {
        "overall success rate": (np.full(len(pick), rate := train["success"].mean()), np.full(len(byu), rate)),
    }
    simpler = [
        ("situation", dict(use_type=False, use_call=False)),
        ("situation + play type", dict(use_call=False)),
        ("situation + call (no play type)", dict(use_type=False)),
    ]
    for name, kw in simpler:
        m = SuccessModel(**best, **kw).fit(train)
        models[name] = (m.predict(pick), m.predict(byu))
    models["situation + play type + call (full)"] = (full.predict(pick), full.predict(byu))
    models["logistic regression (reference)"] = tuple(lr_reference(train, d, situation) for d in (pick, byu))

    base = log_loss(y_pick, models["situation + play type"][0])
    rows = {}
    for name, (p_pick, p_byu) in models.items():
        d = log_loss(y_pick, p_pick) - base
        rows[name] = {"pick log loss": log_loss(y_pick, p_pick).mean(), "vs + play type": d.mean(),
                      "±": d.std() / np.sqrt(len(d)), "BYU log loss": log_loss(y_byu, p_byu).mean()}
    print("2. Success model, log loss (lower is better); 'vs + play type' is paired, on the pick set:")
    print(pd.DataFrame(rows).T.round(4).to_string(), "\n")

    # 3. Call effects, adjusted for situation and play type.
    effect = pd.DataFrame((full.ratio - 1) * 100, index=CALLS, columns=PLAY_TYPES)
    effect = effect.where(full.plays_ct >= MIN_PLAYS).dropna(how="all")
    print("3. Offense success vs. expected for the situation and play type, in % (negative = the call works better);")
    print(f"   blank = under {MIN_PLAYS} training plays")
    print(effect.round(0).to_string(), "\n")

    # 4. Calibration.
    p = full.predict(pick)
    bins = pd.cut(p, [0, .3, .4, .45, .5, .55, .6, .7, 1])
    cal = pd.DataFrame({"plays": 1, "predicted": p, "actual": y_pick}).groupby(bins, observed=True).agg(
        {"plays": "sum", "predicted": "mean", "actual": "mean"})
    print("4. Calibration on the pick set (full model):")
    print(cal.round(3).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
