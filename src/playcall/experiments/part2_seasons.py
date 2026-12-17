"""Part 2 with more seasons: are call effects stable from year to year, and does
learning them from 2022-2024 instead of 2024 alone help?

Step d found that call effects learned from 2024 often didn't repeat in 2025
(Cover 1 + blitz, Cover 3), so the honest check couldn't show Part 1 helping.
PFF has 2022 and 2023 too (every game with a P4 team, same charting).

1. Stability: each call's effect against passes and runs (success vs. expected
   for the situation and play type, models/success.py level 2), estimated
   separately for 2022, 2023, 2024 and 2025 (BYU's games left out), and how
   well each season's effects line up with the next.
2. Recommendations from outcome models learned on 2024 vs. 2022-2024, graded
   honestly by outcome models fit on 2025: the gain over the real calls, and
   what Part 1 adds (Bayes net vs. down + distance vs. the actual play type).

Part 1 is unchanged (trained on 2024). Part 2 trains on older seasons only;
2025 is still the checking season and 2026 the one-time test.

Run `uv run python -m playcall.experiments.part2_seasons` (about a minute).
"""

import time

import numpy as np
import pandas as pd

from playcall.data.clean import PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.data.splits import load_splits
from playcall.experiments.part2_evaluate import gap
from playcall.models.baseline import DownDistanceBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, BayesNet
from playcall.models.recommend import EXCLUDED, CallRecommender, main_objective
from playcall.models.success import MAIN as SUCCESS_MAIN
from playcall.models.success import SuccessModel
from playcall.models.team import MAIN as TEAM_MAIN
from playcall.models.team import TeamTendency

SEASONS = [2022, 2023, 2024, 2025]
SHOWN = ["Cover 0 + blitz", "Cover 1", "Cover 1 + blitz", "Cover 2", "Cover 3", "Cover 3 + blitz", "Cover 4", "Cover 6"]
PASS, RUN = PLAY_TYPES.index("dropback"), PLAY_TYPES.index("inside_run")
MIN_CELL = 200  # call x play type cells with fewer plays in a season are left out of the comparison

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    pff = splits.pff[splits.pff["call"].notna()]
    by_season = {s: pff[pff["season"] == s] for s in SEASONS}
    by_season[2025] = by_season[2025][~by_season[2025]["game_id"].isin(splits.byu["game_id"])]
    print("Plays with a charted call: " + ", ".join(f"{s} {len(d):,}" for s, d in by_season.items()) + "\n")

    # 1. Season-by-season call effects.
    fits = {s: SuccessModel(**SUCCESS_MAIN).fit(d) for s, d in by_season.items()}
    rows = {}
    for call in SHOWN:
        i = CALLS.index(call)
        rows[call] = {("vs. dropback", s): (fits[s].ratio[i, PASS] - 1) * 100 for s in SEASONS}
        rows[call].update({("vs. inside run", s): (fits[s].ratio[i, RUN] - 1) * 100 for s in SEASONS})
    print("1. Offense success vs. expected for the situation and play type, % (negative = the call works better):")
    print(pd.DataFrame(rows).T.round(0).to_string(), "\n")

    def effects(s: int) -> pd.Series:
        m = fits[s]
        e = pd.Series(((m.ratio - 1) * 100).ravel(), index=pd.MultiIndex.from_product([CALLS, PLAY_TYPES]))
        return e[(m.plays_ct >= MIN_CELL).ravel()]

    print(f"   How well each season's call effects match another's (correlation over call x play type cells with "
          f"{MIN_CELL}+ plays in both):")
    for a, b in [(2022, 2023), (2023, 2024), (2024, 2025), (2022, 2025)]:
        ea, eb = effects(a), effects(b)
        common = ea.index.intersection(eb.index)
        print(f"     {a} vs. {b}: {np.corrcoef(ea[common], eb[common])[0, 1]:.2f} ({len(common)} cells)")
    print()

    # 2. Learn from 2024 vs. 2022-2024, grade honestly on 2025.
    train, season = splits.train, splits.season
    net = BayesNet(**MAIN_STRUCTURE).fit(train).predict_proba(season)
    sources = {
        "down + distance": DownDistanceBaseline().fit(train).predict_proba(season),
        "Bayes net (Part 1 main)": TeamTendency(**TEAM_MAIN).fit(train).apply(net, season),
    }
    pick = splits.pick[splits.pick["call"].notna()]
    t = pick["play_type"].map(PLAY_TYPES.index).to_numpy()
    sources["actual play type"] = pd.DataFrame(np.eye(len(PLAY_TYPES))[t], index=pick.index, columns=PLAY_TYPES)
    grader = main_objective(by_season[2025])

    rows = {}
    for name, seasons in [("2024 only", [2024]), ("2023-2024", [2023, 2024]), ("2022-2024", [2022, 2023, 2024])]:
        terms = main_objective(pd.concat([by_season[s] for s in seasons]))
        recommender = CallRecommender(terms, excluded=EXCLUDED)
        base = None
        for src, probs in sources.items():
            rec = recommender.recommend(pick, probs)
            honest = gap(grader, pick, rec)
            base = honest if base is None else base
            d = honest - base
            rows[name, src] = {"honest gain": honest.mean(), "vs. down + distance": d.mean(),
                               "±": d.std() / np.sqrt(len(d)), "self-graded gain": gap(terms, pick, rec).mean()}
        print(f"   fitted on {name} ({time.monotonic() - start:.0f}s)")
    print("\n2. Recommendations on the pick set (P4 2025, BYU games left out), graded by outcome models fit on 2025;")
    print("   objective points per play over the real calls (success + 3 x explosive):")
    print(pd.DataFrame(rows).T.rename_axis(["outcome models learned on", "P(play type)"]).round(3).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
