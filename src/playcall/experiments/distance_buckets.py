"""Finer distance buckets for the Bayes net.

Gradient-boosted trees gained 0.020 log loss from the raw numbers behind the
buckets, mostly from exact distance (see gbt_reference). The Bayes net has
yards to go as 3 buckets (1-3, 4-7, 8+), a parent of play type. Here it gets
the finer schemes in features/buckets.DISTANCE_SCHEMES instead.

1. Each scheme in the main net, with a smoothing sweep (more parent
   combinations means fewer plays per cell).
2. The best scheme with the offense node by look, against the current main model.
3. Logistic regression with the same scheme, as a reference.
4. Where the gain comes from, by down.

Run `uv run python -m playcall.experiments.distance_buckets` (about a minute).
"""

import time

import pandas as pd

from playcall.data.clean import LABEL
from playcall.data.splits import load_splits
from playcall.evaluate import per_play_log_loss
from playcall.features.buckets import DISTANCE_SCHEMES
from playcall.features.game import GAME_STRENGTH
from playcall.models.bayes_net import PFF_INPUTS, STRUCTURES, BayesNet
from playcall.models.logreg import LogReg
from playcall.models.team import MAIN, TeamTendency

MAIN_NET = STRUCTURES["picked on P4, more inputs (structure.py)"]
SCHEMES = ["distance_bucket", *DISTANCE_SCHEMES]
ALPHAS = [0.5, 1.0, 2.0, 5.0, 10.0]


def with_distance(structure: dict, scheme: str, alpha: float) -> dict:
    """The structure with `scheme` in place of distance_bucket wherever it's a parent."""
    swap = lambda cols: [scheme if c == "distance_bucket" else c for c in cols]  # noqa: E731
    return dict(
        structure,
        type_parents=swap(structure["type_parents"]),
        extra_parents={c: swap(ps) for c, ps in structure.get("extra_parents", {}).items()},
        alpha=alpha,
    )


if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season, pick = splits.train, splits.season, splits.pick

    # 1. Each scheme x smoothing, main net.
    table = {
        scheme: {a: splits.pick_loss(BayesNet(**with_distance(MAIN_NET, scheme, a)).fit(train).predict_proba(season))
                 for a in ALPHAS}
        for scheme in SCHEMES
    }
    table = pd.DataFrame(table).T.rename_axis(index="distance", columns="alpha")
    print("Main Bayes net, pick-set log loss by distance scheme and smoothing:")
    print(table.round(4).to_string())
    scheme, alpha = table.stack().idxmin()
    print(f"Best: {scheme}, alpha {alpha:g}  ({time.monotonic() - start:.0f}s)\n")

    # 2. With the offense node by look, against the current main model.
    team = TeamTendency(**MAIN).fit(train)
    old = BayesNet(**MAIN_NET).fit(train).predict_proba(season)
    new = BayesNet(**with_distance(MAIN_NET, scheme, alpha)).fit(train).predict_proba(season)

    # 3. Logistic regression (+ team + game so far) with the same scheme.
    lr_inputs = [c if c != "distance_bucket" else scheme for c in PFF_INPUTS]
    lr_old = LogReg(team=MAIN, game=GAME_STRENGTH).fit(train).predict_proba(season)
    lr_new = LogReg(
        inputs=[*lr_inputs, scheme], interactions=[["down", scheme, "field_zone"]], team=MAIN, game=GAME_STRENGTH
    ).fit(train).predict_proba(season)

    models = {
        "Bayes net (3 distance buckets)": old,
        f"Bayes net ({scheme})": new,
        "Bayes net + offense node by look (3 buckets): current main": team.apply(old, season),
        f"Bayes net + offense node by look ({scheme})": team.apply(new, season),
        "LR + team + game so far (3 buckets)": lr_old,
        f"LR + team + game so far ({scheme})": lr_new,
    }
    splits.report(models)

    # Paired differences on the pick set.
    print("Pick-set log loss, new minus old (negative = better), ± paired standard error:")
    pairs = list(models.items())
    for (old_name, old_p), (new_name, new_p) in zip(pairs[::2], pairs[1::2]):
        d = per_play_log_loss(pick[LABEL], new_p) - per_play_log_loss(pick[LABEL], old_p)
        print(f"  {new_name:52} {d.mean():+.4f} ± {d.std(ddof=0) / len(d) ** 0.5:.4f}")

    # 4. By down, main model.
    by_down = pd.DataFrame({
        "plays": 1,
        "3 buckets": per_play_log_loss(pick[LABEL], models["Bayes net + offense node by look (3 buckets): current main"]),
        scheme: per_play_log_loss(pick[LABEL], models[f"Bayes net + offense node by look ({scheme})"]),
    }).groupby(pick["down"].to_numpy()).agg({"plays": "sum", "3 buckets": "mean", scheme: "mean"})
    by_down["gain"] = by_down["3 buckets"] - by_down[scheme]
    print("\nBayes net + offense node by look, pick-set log loss by down:")
    print(by_down.rename_axis("down").round(4).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
