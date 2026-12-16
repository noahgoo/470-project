"""Every Part 1 model, side by side on the same data.

All trained on every P4 offense's 2024 plays and scored on the pick set (P4
2025, BYU's games left out, PFF-rule labels) and BYU 2025 (staff labels). The
settings are the ones picked in the other experiments; nothing is tuned here.
Logistic regression and the trees get the same information as the main Bayes
net: 9 distance buckets and quarter (SAME_INFO).
Models with random starts (the DBN) are averaged over 3 seeds.

Run `uv run python -m playcall.experiments.final_table` (a few minutes).
"""

import time

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL
from playcall.data.splits import load_splits
from playcall.evaluate import per_play_log_loss, score
from playcall.features.game import GAME_STRENGTH
from playcall.models.baseline import DownDistanceBaseline, PriorBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, PFF_INPUTS, STRUCTURES, BayesNet
from playcall.models.dbn import DBN
from playcall.models.gbt import GBT, RAW_NUMERIC
from playcall.models.logreg import LogReg
from playcall.models.team import MAIN, TeamTendency
from playcall.models.two_step import GROUPINGS, TwoStep

DBN_SEEDS = range(3)
N_MODES = 4
GBT_PARAMS = dict(num_leaves=15, min_data_in_leaf=200)  # picked in gbt_reference
# The inputs the main Bayes net can draw on, for the reference models.
SAME_INFO = dict(inputs=[*PFF_INPUTS, "quarter"], distance="distance_9")
REFERENCE = "Bayes net + offense node by look"  # the main Part 1 model; paired differences are against it

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season, pick, val = splits.train, splits.season, splits.pick, splits.val

    def net(structure: dict) -> pd.DataFrame:
        return BayesNet(**structure).fit(train).predict_proba(season)

    overall, by_look = TeamTendency().fit(train), TeamTendency(**MAIN).fit(train)
    main_net = net(MAIN_STRUCTURE)

    # (group, name) -> list of probability tables over `season` (several = seeds, scores averaged)
    models: dict[tuple[str, str], list[pd.DataFrame]] = {
        ("Baselines", "Prior only (league play mix)"): [PriorBaseline().fit(train).predict_proba(season)],
        ("Baselines", "Down + distance"): [DownDistanceBaseline().fit(train).predict_proba(season)],
        ("Bayes net", "First net (picked on BYU games)"): [net(STRUCTURES["+ formation, edge backset -> formation"])],
        ("Bayes net", "Picked on P4 data"): [net(STRUCTURES["picked on P4 (structure.py)"])],
        ("Bayes net", "+ jet motion, TE alignment"): [net(STRUCTURES["picked on P4, more inputs (structure.py)"])],
        ("Bayes net", "+ 9 distance buckets"): [net(STRUCTURES["more inputs, 9 distance buckets"])],
        ("Bayes net", "+ quarter (main net)"): [main_net],
        ("Bayes net", "Main net + offense node (overall)"): [overall.apply(main_net, season)],
        ("Bayes net", REFERENCE): [by_look.apply(main_net, season)],
    }
    print(f"Baselines and Bayes nets done ({time.monotonic() - start:.0f}s)")

    dbn = [DBN(n_modes=N_MODES, seed=s, n_restarts=5, child_net=MAIN_STRUCTURE).fit(train).predict_proba(season)
           for s in DBN_SEEDS]
    models[("DBN", f"DBN, {N_MODES} hidden modes (main net)")] = dbn
    models[("DBN", "DBN + offense node by look")] = [by_look.apply(p, season) for p in dbn]
    print(f"DBN done ({time.monotonic() - start:.0f}s)")

    lr_full = LogReg(**SAME_INFO, team=MAIN, game=GAME_STRENGTH).fit(train).predict_proba(season)
    gbt_raw = GBT(**SAME_INFO, raw_numeric=RAW_NUMERIC, params=GBT_PARAMS).fit(train).predict_proba(season)
    models.update({
        ("Logistic regression", "Logistic regression"): [LogReg(**SAME_INFO).fit(train).predict_proba(season)],
        ("Logistic regression", "+ team features"): [LogReg(**SAME_INFO, team=MAIN).fit(train).predict_proba(season)],
        ("Logistic regression", "+ team + game so far"): [lr_full],
        ("Logistic regression", "Two-step (run/pass, then type)"): [
            TwoStep(GROUPINGS["run / pass"], **SAME_INFO, team=MAIN).fit(train).predict_proba(season)
        ],
        ("Gradient-boosted trees", "GBT + team + game so far"): [
            GBT(**SAME_INFO, params=GBT_PARAMS).fit(train).predict_proba(season)
        ],
        ("Gradient-boosted trees", "+ raw numbers (exact distance, clock, ...)"): [gbt_raw],
        ("Gradient-boosted trees", "Average of LR and GBT"): [(lr_full + gbt_raw) / 2],
    })
    print(f"Reference models done ({time.monotonic() - start:.0f}s)\n")

    def scores(plays: pd.DataFrame) -> dict:
        out = {}
        for key, runs in models.items():
            s = [score(plays[LABEL], p.loc[plays.index]) for p in runs]
            out[key] = {k: float(np.mean([r[k] for r in s])) for k in ("accuracy", "log_loss", "rp_accuracy")}
        return out

    p, v = scores(pick), scores(val)
    ref = per_play_log_loss(pick[LABEL], models[("Bayes net", REFERENCE)][0])
    rows = []
    for key, runs in models.items():
        d = pd.concat([per_play_log_loss(pick[LABEL], r) for r in runs], axis=1).mean(axis=1) - ref
        rows.append({
            "group": key[0], "model": key[1],
            "pick acc": p[key]["accuracy"], "pick log loss": p[key]["log_loss"], "pick run/pass": p[key]["rp_accuracy"],
            "vs main": d.mean(), "± (paired)": d.std(ddof=0) / len(d) ** 0.5,
            "BYU acc": v[key]["accuracy"], "BYU log loss": v[key]["log_loss"], "BYU run/pass": v[key]["rp_accuracy"],
        })
    table = pd.DataFrame(rows).set_index(["group", "model"])
    print(f"Pick set: {len(pick):,} plays (P4 2025, BYU games left out). BYU 2025: {len(val)} plays (staff labels).")
    print(f"'vs main' = pick-set log loss minus '{REFERENCE}' (negative = better).\n")
    with pd.option_context("display.width", 250, "display.max_colwidth", 50):
        print(table.round({c: 3 for c in table.columns} | {"vs main": 4, "± (paired)": 4}).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
