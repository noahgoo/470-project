"""Part 2: cap how often one call can be recommended.

Without a cap, the recommender (outcome models learned on 2022-2024) calls
Cover 0 + blitz on 50% of plays, where real defenses use it 5% of the time and
their most used call (Cover 3) is about 20%. A defense that predictable would
get exploited, which the models can't see. models/recommend.py's max_share
caps each call's share of the plays recommended together.

For each cap: the honest gain over the real calls (graded by outcome models
fit on 2025), what Part 1 adds over down + distance and what knowing the play
type would add (each with the same cap), and the most recommended calls.
Pick set: P4 2025, BYU games left out.

Run `uv run python -m playcall.experiments.part2_cap` (under a minute).
"""

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.splits import load_splits
from playcall.experiments.part2_evaluate import gap
from playcall.models.baseline import DownDistanceBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, BayesNet
from playcall.models.recommend import CallRecommender, main_objective
from playcall.models.team import MAIN as TEAM_MAIN
from playcall.models.team import TeamTendency

CAPS = [None, 0.4, 0.3, 0.25, 0.2]

if __name__ == "__main__":
    splits = load_splits()
    train, season = splits.train, splits.season
    pick = splits.pick[splits.pick["call"].notna()]
    terms, grader = main_objective(splits.part2_train), main_objective(splits.part2_check)
    net = BayesNet(**MAIN_STRUCTURE).fit(train).predict_proba(season)
    sources = {
        "Bayes net": TeamTendency(**TEAM_MAIN).fit(train).apply(net, season),
        "down + distance": DownDistanceBaseline().fit(train).predict_proba(season),
        "actual play type": pd.DataFrame(np.eye(len(PLAY_TYPES))[pick[LABEL].map(PLAY_TYPES.index)],
                                         index=pick.index, columns=PLAY_TYPES),
    }

    rows = {}
    for cap in CAPS:
        recommender = CallRecommender(terms, max_share=cap)
        recs = {name: recommender.recommend(pick, probs) for name, probs in sources.items()}
        honest = {name: gap(grader, pick, rec) for name, rec in recs.items()}
        part1 = honest["Bayes net"] - honest["down + distance"]
        mix = recs["Bayes net"].value_counts(normalize=True)
        rows["none" if cap is None else f"{cap:.0%}"] = {
            "honest gain": honest["Bayes net"].mean(),
            "self-graded gain": gap(terms, pick, recs["Bayes net"]).mean(),
            "Part 1 adds": part1.mean(),
            "±": part1.std() / np.sqrt(len(part1)),
            "knowing play type adds": (honest["actual play type"] - honest["down + distance"]).mean(),
            "top calls": ", ".join(f"{c} {v:.0%}" for c, v in mix.head(4).items()),
        }
    print("Recommendations on the pick set by cap (objective points per play over the real calls; 'honest' =")
    print("graded by outcome models fit on 2025):")
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(pd.DataFrame(rows).T.rename_axis("cap").round(3).to_string())
