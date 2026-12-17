"""Part 1 final test on 2026, run once.

The two main models, exactly as chosen on 2025 and trained on every P4
offense's 2024 plays (nothing refit or retuned here):
- Bayes net (MAIN_STRUCTURE) + offense node by look (team.MAIN)
- gradient-boosted trees + raw numbers, with team and game-so-far inputs
  (final_table's GBT_PARAMS and SAME_INFO)
The baselines are scored alongside for reference.

Scored on:
- P4 2026, BYU's games left out (PFF-rule labels)
- BYU 2026 (staff labels)
The offense node and game-so-far inputs count each offense's earlier 2026
plays, as they did for 2025.

Run `uv run python -m playcall.experiments.final_test` (about a minute).
"""

import time

import pandas as pd

from playcall.data.clean import LABEL
from playcall.data.pff_download import P4_TEAMS
from playcall.data.splits import load_splits
from playcall.evaluate import per_play_log_loss, score
from playcall.experiments.final_table import GBT_PARAMS, SAME_INFO
from playcall.models.baseline import DownDistanceBaseline, PriorBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, BayesNet
from playcall.models.gbt import GBT, RAW_NUMERIC
from playcall.models.team import MAIN, TeamTendency

TEST_SEASON = 2026

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    pff, byu, train = splits.pff, splits.byu, splits.train
    opponents = set(byu.loc[byu["season"] == TEST_SEASON, "offense"])
    season = pff[(pff["season"] == TEST_SEASON) & pff["offense"].isin(P4_TEAMS | opponents)]
    season = season.set_index("play_id", drop=False)
    test = season[season["offense"].isin(P4_TEAMS) & ~season["game_id"].isin(byu["game_id"])]
    byu_test = byu[byu["season"] == TEST_SEASON].set_index("play_id", drop=False)

    net = BayesNet(**MAIN_STRUCTURE).fit(train).predict_proba(season)
    models = {
        "League play mix": PriorBaseline().fit(train).predict_proba(season),
        "Down + distance": DownDistanceBaseline().fit(train).predict_proba(season),
        "Bayes net + offense node": TeamTendency(**MAIN).fit(train).apply(net, season),
        "Gradient-boosted trees": GBT(**SAME_INFO, raw_numeric=RAW_NUMERIC, params=GBT_PARAMS)
        .fit(train)
        .predict_proba(season),
    }
    print(f"fitted ({time.monotonic() - start:.0f}s)\n")

    rows = {}
    for name, probs in models.items():
        t, b = score(test[LABEL], probs.loc[test.index]), score(byu_test[LABEL], probs.loc[byu_test.index])
        rows[name] = {"P4 log loss": t["log_loss"], "P4 accuracy": t["accuracy"], "P4 run/pass": t["rp_accuracy"],
                      "BYU log loss": b["log_loss"], "BYU accuracy": b["accuracy"], "BYU run/pass": b["rp_accuracy"]}
    print(f"Test: P4 {TEST_SEASON}, BYU games left out ({len(test):,} plays, {test['game_id'].nunique()} games); "
          f"BYU {TEST_SEASON} ({len(byu_test)} plays, {byu_test['game_id'].nunique()} games, staff labels).")
    print(pd.DataFrame(rows).T.round(3).to_string())

    for plays, name in [(test, "P4"), (byu_test, "BYU")]:
        d = (per_play_log_loss(plays[LABEL], models["Gradient-boosted trees"])
             - per_play_log_loss(plays[LABEL], models["Bayes net + offense node"]))
        print(f"\nTrees minus Bayes net, {name} log loss: {d.mean():+.4f} ± {d.std(ddof=0) / len(d) ** 0.5:.4f} (paired)")
    print(f"\n({time.monotonic() - start:.0f}s)")
