"""Part 2: what should the recommender minimize? Success rate, success with a
penalty for explosive plays, or expected points (EPA).

Three outcome models, all models/success.py fitted on 2024:
- success: P(success), as in part2_success
- explosive: P(explosive play), a pass of 16+ or another play of 12+ yards
- EPA: expected points added (an additive call adjustment, since EPA can be negative)

1. Does the call help predict each outcome? Situation -> + play type -> + call,
   on the pick set (log loss for yes / no outcomes, mean squared error for EPA).
2. Recommend calls under each objective, with P(play type) from down + distance,
   the Bayes net (Part 1 main) or the actual play type (upper bound). Every
   objective's picks are scored on all three outcomes: the model's prediction
   against the play type the offense actually ran, minus the real call's.
3. The observed outcomes when the real call matched the Bayes net's pick vs.
   when it didn't, within the same situation (an association, not proof).
4. Which calls each objective recommends.

Run `uv run python -m playcall.experiments.part2_objectives` (about a minute).
"""

import time

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.data.splits import load_splits
from playcall.experiments.part2_recommend import matched_vs_not
from playcall.models.baseline import DownDistanceBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, BayesNet
from playcall.models.recommend import CallRecommender
from playcall.models.success import MAIN as SUCCESS_MAIN
from playcall.models.success import SuccessModel
from playcall.models.team import MAIN as TEAM_MAIN
from playcall.models.team import TeamTendency

# EPA is very noisy, so its call shifts need much stronger shrinkage than success's (k_ratio 100):
# picked on the pick set in section 1.
EPA_K_RATIOS = [100.0, 1000.0, 3000.0, 10000.0]
OUTCOMES = {  # name -> (column, adjust, shown as)
    "success": ("success", "ratio", "pts"),
    "explosive": ("explosive", "ratio", "pts"),
    "EPA": ("epa", "difference", "EPA"),
}

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season = splits.train, splits.season
    tr = splits.pff[(splits.pff["season"] == 2024) & splits.pff["call"].notna()]
    pick = splits.pick[splits.pick["call"].notna()]
    byu = splits.val[splits.val["call"].notna()]

    # 1a. EPA's call shrinkage.
    y_epa = pick["epa"].astype(float).to_numpy()
    ok_epa = ~np.isnan(y_epa)
    no_call = SuccessModel(**SUCCESS_MAIN, outcome="epa", adjust="difference", use_call=False).fit(tr).predict(pick)
    print("1a. EPA model: call shrinkage (k_ratio) vs. pick-set mean squared error, paired vs. no call:")
    epa_mse = {}
    for k in EPA_K_RATIOS:
        p = SuccessModel(**{**SUCCESS_MAIN, "k_ratio": k}, outcome="epa", adjust="difference").fit(tr).predict(pick)
        d = ((y_epa - p) ** 2 - (y_epa - no_call) ** 2)[ok_epa]
        epa_mse[k] = d.mean()
        print(f"   k_ratio {k:7g}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}")
    epa_k = min(epa_mse, key=epa_mse.get)
    print(f"   using k_ratio {epa_k:g}\n")
    settings = {"success": SUCCESS_MAIN, "explosive": SUCCESS_MAIN, "EPA": {**SUCCESS_MAIN, "k_ratio": epa_k}}

    models = {name: SuccessModel(**settings[name], outcome=col, adjust=adj).fit(tr)
              for name, (col, adj, _) in OUTCOMES.items()}

    # 1b. Does the call help predict each outcome?
    rows = {}
    for name, (col, adj, _) in OUTCOMES.items():
        y = pick[col].astype(float).to_numpy()
        ok = ~np.isnan(y)
        row = {}
        for level, kw in [("situation", dict(use_type=False, use_call=False)), ("+ play type", dict(use_call=False)),
                          ("+ call", {})]:
            p = SuccessModel(**settings[name], outcome=col, adjust=adj, **kw).fit(tr).predict(pick)[ok]
            row[level] = ((y[ok] - p) ** 2).mean() if adj == "difference" else \
                -(y[ok] * np.log(p) + (1 - y[ok]) * np.log(1 - p)).mean()
        rows[f"{name} ({'mean squared error' if adj == 'difference' else 'log loss'})"] = row
    print("1b. Pick-set error of each outcome model as levels are added (lower is better):")
    print(pd.DataFrame(rows).T.round(5).to_string(), "\n")

    # 2. Recommend under each objective.
    net = BayesNet(**MAIN_STRUCTURE).fit(train).predict_proba(season)
    sources = {
        "down + distance": DownDistanceBaseline().fit(train).predict_proba(season),
        "Bayes net": TeamTendency(**TEAM_MAIN).fit(train).apply(net, season),
    }
    objectives = {
        "success rate": [(models["success"], 1.0)],
        "success + explosive x1": [(models["success"], 1.0), (models["explosive"], 1.0)],
        "success + explosive x3": [(models["success"], 1.0), (models["explosive"], 3.0)],
        "expected points": [(models["EPA"], 1.0)],
    }

    def score(plays: pd.DataFrame, calls: pd.Series) -> dict:
        """Each outcome model's prediction for `calls` against the real play type, minus the real call's."""
        s, t = models["success"].situation_index(plays), plays[LABEL].map(PLAY_TYPES.index).to_numpy()
        c, real = calls.map(CALLS.index).to_numpy(), plays["call"].map(CALLS.index).to_numpy()
        out = {}
        for name, (_, _, unit) in OUTCOMES.items():
            d = models[name].p[c, t, s] - models[name].p[real, t, s]
            scale = 100 if unit == "pts" else 1
            out[f"{name} vs real"] = d.mean() * scale
            out[f"{name} ±"] = d.std() / np.sqrt(len(d)) * scale
        return out

    recs = {}
    for set_name, plays in [("P4 2025, BYU games left out", pick), ("BYU's defense 2025", byu)]:
        t_actual = plays[LABEL].map(PLAY_TYPES.index).to_numpy()
        oracle = pd.DataFrame(np.eye(len(PLAY_TYPES))[t_actual], index=plays.index, columns=PLAY_TYPES)
        table = {}
        for obj, terms in objectives.items():
            recommender = CallRecommender(terms)
            for src, probs in {**sources, "actual play type": oracle}.items():
                if set_name.startswith("BYU") and src != "Bayes net":
                    continue
                calls = recommender.recommend(plays, probs)
                recs[set_name, obj, src] = calls
                table[obj, src] = score(plays, calls)
        real = {name: plays[col].astype(float).mean() * (100 if unit == "pts" else 1)
                for name, (col, _, unit) in OUTCOMES.items()}
        print(f"2. {set_name} ({len(plays):,} plays). Real calls, observed: success {real['success']:.1f}%, "
              f"explosive {real['explosive']:.1f}%, EPA {real['EPA']:+.3f}.")
        print("   Model-predicted change vs. the real calls (success and explosive in points, EPA per play; "
              "negative = better for the defense):")
        print(pd.DataFrame(table).T.rename_axis(["objective", "P(play type)"]).round(3).to_string(), "\n")

    # 3. Observed outcomes, matched vs. not.
    s_pick = models["success"].situation_index(pick)
    rows = {}
    for obj in objectives:
        matched = (recs["P4 2025, BYU games left out", obj, "Bayes net"] == pick["call"]).to_numpy()
        row = {"matched": matched.mean() * 100}
        for name, (col, _, unit) in OUTCOMES.items():
            diff, se = matched_vs_not(pick[col].astype(float).to_numpy(), matched, s_pick)
            scale = 100 if unit == "pts" else 1
            row[name], row[f"{name} ±"] = diff * scale, se * scale
        rows[obj] = row
    print("3. Observed, pick set, Bayes net's picks: real outcome when the real call matched minus when it didn't,")
    print("   within the same situation ('matched' = % of plays where it did):")
    print(pd.DataFrame(rows).T.round(3).to_string(), "\n")

    # 4. What each objective recommends (Bayes net, pick set).
    mix = pd.DataFrame({obj: recs["P4 2025, BYU games left out", obj, "Bayes net"].value_counts(normalize=True)
                        for obj in objectives})
    mix["real calls"] = pick["call"].value_counts(normalize=True)
    mix = mix.reindex(CALLS).fillna(0)
    print("4. Call mix, % of plays (Bayes net, pick set):")
    print((mix[(mix > 0.01).any(axis=1)] * 100).round(1).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
