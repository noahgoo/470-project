"""Part 2: stop rarely used calls from winning on lucky estimates.

Picking the call with the best estimate favors calls whose effect is
overestimated (the optimizer's curse), and rare calls have the noisiest
estimates: plain Cover 0 (2% of real calls) was 21% of the recommendations and
didn't hold up when scored independently (part2_evaluate). Two settings decide
how easily a rare call can win:

- min_plays: a call must have been used this many times in the situation in
  2024 to be recommended (models/recommend.py, was 30)
- k_ratio: how hard each call's effect is pulled toward average, in expected
  plays (models/success.py, was 100); bigger = rare calls need more evidence

Plus a targeted option: never recommend plain Cover 0 (man coverage with no
deep safety and no blitz). It won, and is now in recommend.EXCLUDED.

Each combination is scored honestly: the 2024-fit recommendations (Bayes net
P(play type), main objective) graded by outcome models fit on 2025 with the
default settings, the same grader for every combination. Choices are made on
the pick set (P4 2025, BYU games left out).

Run `uv run python -m playcall.experiments.part2_rare_calls` (about a minute).
"""

import time

import numpy as np
import pandas as pd

from playcall.data.splits import load_splits
from playcall.experiments.part2_evaluate import gap, man_or_zone
from playcall.models.baseline import DownDistanceBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, BayesNet
from playcall.models.recommend import CallRecommender, main_objective
from playcall.models.team import MAIN as TEAM_MAIN
from playcall.models.team import TeamTendency

MIN_PLAYS = [30, 100, 200, 400]
K_RATIOS = [100.0, 300.0, 1000.0, 3000.0]
BASE_EXCLUDED = ["Other", "Other + blitz"]  # before plain Cover 0 was dropped from recommend.EXCLUDED

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season = splits.train, splits.season
    tr = splits.pff[(splits.pff["season"] == 2024) & splits.pff["call"].notna()]
    pick = splits.pick[splits.pick["call"].notna()]
    grader = main_objective(splits.pff[(splits.pff["season"] == 2025) & splits.pff["call"].notna()
                                       & ~splits.pff["game_id"].isin(splits.byu["game_id"])])

    net = BayesNet(**MAIN_STRUCTURE).fit(train).predict_proba(season)
    probs = TeamTendency(**TEAM_MAIN).fit(train).apply(net, season)
    dd = DownDistanceBaseline().fit(train).predict_proba(season)

    rows = {}
    settings = [(k, m, "") for k in K_RATIOS for m in MIN_PLAYS] + [(100.0, 30, "no plain Cover 0")]
    for k_ratio, min_plays, note in settings:
        terms = main_objective(tr, k_ratio=k_ratio)
        excluded = BASE_EXCLUDED + (["Cover 0"] if note else [])
        recommender = CallRecommender(terms, min_plays=min_plays, excluded=excluded)
        rec = recommender.recommend(pick, probs)
        honest = gap(grader, pick, rec)
        part1 = honest - gap(grader, pick, recommender.recommend(pick, dd))
        rows[k_ratio, min_plays, note] = {
            "honest gain": honest.mean(),
            "±": honest.std() / np.sqrt(len(honest)),
            "self-graded gain": gap(terms, pick, rec).mean(),
            "Part 1 adds": part1.mean(),
            "plain Cover 0 %": (rec == "Cover 0").mean() * 100,
            "man coverage %": man_or_zone(rec).mean() * 100,
            "same call as real %": (rec == pick["call"]).mean() * 100,
        }
    print(f"fitted ({time.monotonic() - start:.0f}s)")

    table = pd.DataFrame(rows).T.rename_axis(["k_ratio", "min_plays", "exclude"])
    print("\nRecommendations on the pick set, by setting. Gains are objective points per play over the real calls")
    print("(success + 3 x explosive); 'honest' = graded by models fit on 2025, 'self-graded' = by the models that")
    print("chose.")
    print(table.round(2).to_string())
    best = table["honest gain"].idxmax()
    old = table.loc[(100.0, 30, ""), "honest gain"]
    print(f"\nBest honest gain: k_ratio {best[0]:g}, min_plays {best[1]}, {best[2] or 'nothing extra excluded'} "
          f"({table.loc[best, 'honest gain']:.2f} vs. {old:.2f} at the old settings)")
    print("'Part 1 adds' = honest gain with the Bayes net's P(play type) minus with down + distance's, same settings.")
    print(f"({time.monotonic() - start:.0f}s)")
