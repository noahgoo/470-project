"""Part 2, step c: recommend a call for every 2025 play (models/recommend.py),
with the main objective: P(success) + 3 x P(explosive play). The outcome models
are learned from 2022-2024 (splits.part2_train); Part 1 trains on 2024. No call
is recommended on more than MAX_SHARE (25%) of the plays (see part2_cap).

Five ways to choose the call:
- one call everywhere: the common call with the best objective over 2022-2024
- down + distance: P(play type) from the Part 1 baseline (no Part 1 model)
- Bayes net: P(play type) from the Part 1 main model (+ offense node by look)
- trees: P(play type) from gradient-boosted trees (the best Part 1 reference)
- actual play type: as if the play type were known before the snap (an upper
  bound on what any Part 1 model could add)

Each choice is scored by the models' predicted success and explosive-play
rate against the play type the offense actually ran, next to the call the
defense actually made. That's model-based: it assumes the call effects are
real (see the caveat in part2_success). Also shown: how often the defense's
real call matched, and the observed success and explosive rates when it did
vs. didn't, compared within the same situation.

Run `uv run python -m playcall.experiments.part2_recommend` (about a minute).
"""

import time

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.data.splits import load_splits
from playcall.experiments.final_table import GBT_PARAMS, SAME_INFO
from playcall.features.game import GAME_STRENGTH
from playcall.models.baseline import DownDistanceBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, BayesNet
from playcall.models.gbt import GBT, RAW_NUMERIC
from playcall.models.recommend import MAX_SHARE, CallRecommender, main_objective
from playcall.models.team import MAIN as TEAM_MAIN
from playcall.models.team import TeamTendency

MAIN_SOURCE = "Bayes net (Part 1 main)"


def matched_vs_not(y: np.ndarray, matched: np.ndarray, situation: np.ndarray) -> tuple[float, float]:
    """Observed outcome y (e.g. success) when the real call matched minus when it didn't, compared
    within each situation and weighted by matched plays. Returns (difference, standard error)."""
    df = pd.DataFrame({"s": situation, "m": matched, "y": y}).dropna(subset=["y"])
    g = df.groupby(["s", "m"])["y"].agg(["mean", "var", "size"]).unstack("m")
    g = g.dropna(subset=[("mean", True), ("mean", False)])
    g = g[(g[("size", True)] > 1) & (g[("size", False)] > 1)]
    w = g[("size", True)] / g[("size", True)].sum()
    diff = (w * (g[("mean", True)] - g[("mean", False)])).sum()
    var = (w**2 * (g[("var", True)] / g[("size", True)] + g[("var", False)] / g[("size", False)])).sum()
    return float(diff), float(np.sqrt(var))


if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season = splits.train, splits.season
    tr = splits.part2_train  # 2022-2024
    terms = main_objective(tr)
    recommender = CallRecommender(terms, max_share=MAX_SHARE)
    (success, _), (explosive, weight) = terms

    # P(play type) for every 2025 play, from each Part 1 source.
    net = BayesNet(**MAIN_STRUCTURE).fit(train).predict_proba(season)
    gbt = GBT(**SAME_INFO, raw_numeric=RAW_NUMERIC, params=GBT_PARAMS, team=TEAM_MAIN, game=GAME_STRENGTH)
    sources = {
        "down + distance (no Part 1)": DownDistanceBaseline().fit(train).predict_proba(season),
        MAIN_SOURCE: TeamTendency(**TEAM_MAIN).fit(train).apply(net, season),
        "trees (best Part 1 reference)": gbt.fit(train).predict_proba(season),
    }
    print(f"Part 1 models fitted ({time.monotonic() - start:.0f}s)\n")

    # One call everywhere: the best objective over the training plays (their real play types and situations),
    # among common calls (allowed on 90%+ of plays under the recommender's rule: Cover 1, Cover 1 + blitz, Cover 3,
    # Cover 4; Cover 0 without a blitz is too rare).
    t_tr, s_tr = tr[LABEL].map(PLAY_TYPES.index).to_numpy(), success.situation_index(tr)
    common = recommender.allowed(tr).mean(axis=0) >= 0.9
    usable = [c for c, ok in zip(CALLS, common) if ok]
    one_call = min(usable, key=lambda c: (success.p[CALLS.index(c), t_tr, s_tr]
                                          + weight * explosive.p[CALLS.index(c), t_tr, s_tr]).mean())

    sets = [("P4 2025, BYU games left out", splits.pick), ("BYU's defense 2025 (staff play-type labels)", splits.val)]
    for set_name, plays in sets:
        plays = plays[plays["call"].notna()]
        s, t = success.situation_index(plays), plays[LABEL].map(PLAY_TYPES.index).to_numpy()
        actual_c = plays["call"].map(CALLS.index).to_numpy()

        oracle = pd.DataFrame(np.eye(len(PLAY_TYPES))[t], index=plays.index, columns=PLAY_TYPES)
        choices = {"one call everywhere: " + one_call: pd.Series(one_call, index=plays.index)}
        choices.update({name: recommender.recommend(plays, probs) for name, probs in sources.items()})
        choices["actual play type (upper bound)"] = recommender.recommend(plays, oracle)

        rows = {"the defense's real calls": {
            "success": success.p[actual_c, t, s].mean() * 100, "explosive": explosive.p[actual_c, t, s].mean() * 100}}
        for name, calls in choices.items():
            c = calls.map(CALLS.index).to_numpy()
            ds = (success.p[c, t, s] - success.p[actual_c, t, s]) * 100
            de = (explosive.p[c, t, s] - explosive.p[actual_c, t, s]) * 100
            matched = (calls == plays["call"]).to_numpy()
            row = {"success": success.p[c, t, s].mean() * 100, "explosive": explosive.p[c, t, s].mean() * 100,
                   "success vs real": ds.mean(), "explosive vs real": de.mean(),
                   "objective vs real": (ds + weight * de).mean(), "matches real": matched.mean() * 100}
            for col in ("success", "explosive"):
                y = plays[col].astype(float).to_numpy()
                diff, se = matched_vs_not(y, matched, s) if 0 < matched.sum() < len(matched) else (np.nan, np.nan)
                row[f"obs. {col}"], row[f"obs. {col} ±"] = diff * 100, se * 100
            rows[name] = row
        print(f"== {set_name}: {len(plays):,} plays. Observed: success {plays['success'].mean():.1%}, "
              f"explosive {plays['explosive'].mean():.1%}")
        print("   success / explosive = the models' predicted rate (%) for that call against the real play type;")
        print(f"   'objective' = success + {weight:g} x explosive (points); negative = better for the defense.")
        print("   'obs.' = real rate when the real call matched minus when it didn't, within the same situation.")
        print(pd.DataFrame(rows).T.round(2).to_string(), "\n")

        if set_name.startswith("P4"):
            main = choices[MAIN_SOURCE]
            agree = {name: (calls == main).mean() for name, calls in choices.items() if name != MAIN_SOURCE}
            print(f"   How often each other choice picks the same call as the {MAIN_SOURCE}:")
            for name, a in agree.items():
                print(f"     {name:45} {a:.1%}")
            mix = pd.DataFrame({
                "recommended (Bayes net)": main.value_counts(normalize=True),
                "real calls": plays["call"].value_counts(normalize=True),
            }).reindex(CALLS).fillna(0)
            print("\n   Call mix, % of plays:")
            print((mix[(mix > 0.005).any(axis=1)] * 100).round(1).to_string(), "\n")

    print(f"({time.monotonic() - start:.0f}s)")
