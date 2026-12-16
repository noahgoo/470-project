"""Part 2, step d: check the recommender, then look at BYU's 2025 defense.

The recommender is the main one: Bayes net + offense node by look for P(play
type), and the main objective P(success) + 3 x P(explosive) (models/recommend.py).
"Gap" = the objective of the real call minus the recommended call's, predicted
against the play type the offense actually ran (points; positive = the
recommendation is predicted to do better).

1. Calibration of the explosive-play model (the success model's is in part2_success).
2. Stability: refit the outcome models on resampled 2024 games (bootstrap) and
   see how often the recommendation stays the same: the exact call, man vs.
   zone, and blitz or not. Then an honest gain: score the 2024 recommendations
   with outcome models fit on 2025 instead (picking the best estimate favors
   calls whose effect is overestimated, so scoring with the same models flatters).
3. Every defense's gap on 2025, and where BYU ranks. Other teams aren't named.
4. BYU 2025 by situation, and by how likely a pass is (Part 1).
5. BYU 2025: which swaps (real call -> recommended call) gain the most.

Calls are named by PFF charting only (Cover 3, blitz), never by BYU's call names.

Run `uv run python -m playcall.experiments.part2_evaluate` (about a minute).
"""

import time

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.data.splits import load_splits
from playcall.evaluate import RUN_PASS
from playcall.features.buckets import bucket
from playcall.models.baseline import DownDistanceBaseline
from playcall.models.bayes_net import MAIN_STRUCTURE, BayesNet
from playcall.models.recommend import CallRecommender, main_objective
from playcall.models.team import MAIN as TEAM_MAIN
from playcall.models.team import TeamTendency

N_BOOTSTRAP = 10
MIN_DEFENSE_PLAYS = 300
PASS_TYPES = [t for t, side in RUN_PASS.items() if side == "pass"]
MAN = ("Cover 0", "Cover 1", "Cover 2 man")


def man_or_zone(calls: pd.Series) -> pd.Series:
    return calls.str.replace(" + blitz", "", regex=False).isin(MAN)


def gap(terms, plays: pd.DataFrame, recommended: pd.Series) -> np.ndarray:
    """Per play: objective of the real call minus the recommended call's, against the real play type (points)."""
    s, t = terms[0][0].situation_index(plays), plays[LABEL].map(PLAY_TYPES.index).to_numpy()
    real, rec = plays["call"].map(CALLS.index).to_numpy(), recommended.map(CALLS.index).to_numpy()
    return sum(w * (m.p[real, t, s] - m.p[rec, t, s]) for m, w in terms) * 100


def situation_group(plays: pd.DataFrame) -> pd.Series:
    b = bucket(plays)
    down, dist = plays["down"].astype(int), plays["distance"].astype(int)
    late = down.isin([3, 4])
    group = np.select(
        [b["field_zone"] == "red_zone", (down == 1) & (dist == 10), down == 1,
         (down == 2) & (dist <= 3), (down == 2) & (dist <= 6), down == 2,
         late & (dist <= 3), late & (dist <= 6)],
        ["red zone", "1st & 10", "1st, other", "2nd & 1-3", "2nd & 4-6", "2nd & 7+", "3rd/4th & 1-3", "3rd/4th & 4-6"],
        default="3rd/4th & 7+",
    )
    return pd.Series(group, index=plays.index)


def top(calls: pd.Series) -> str:
    share = calls.value_counts(normalize=True)
    return f"{share.index[0]} ({share.iloc[0]:.0%})"


if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season = splits.train, splits.season
    tr = splits.pff[(splits.pff["season"] == 2024) & splits.pff["call"].notna()]
    terms = main_objective(tr)
    recommender = CallRecommender(terms)
    (success, _), (explosive, _) = terms

    net = BayesNet(**MAIN_STRUCTURE).fit(train).predict_proba(season)
    probs = TeamTendency(**TEAM_MAIN).fit(train).apply(net, season)
    pick = splits.pick[splits.pick["call"].notna()]
    byu = splits.val[splits.val["call"].notna()]
    rec_pick, rec_byu = recommender.recommend(pick, probs), recommender.recommend(byu, probs)

    # 1. Explosive-play model calibration.
    p = explosive.predict(pick)
    y = pick["explosive"].astype(float).to_numpy()
    cal = pd.DataFrame({"plays": 1, "predicted": p, "actual": y}).groupby(
        pd.cut(p, [0, .05, .08, .1, .12, .15, .2, 1]), observed=True).agg(
        {"plays": "sum", "predicted": "mean", "actual": "mean"})
    print("1. Explosive-play model, calibration on the pick set (P4 2025, BYU games left out):")
    print(cal.round(3).to_string(), "\n")

    # 2. Bootstrap stability.
    rng = np.random.default_rng(0)
    games = tr["game_id"].unique()
    agree, agree_man, agree_blitz, gains = [], [], [], []
    by_game = dict(tuple(tr.groupby("game_id")))
    for _ in range(N_BOOTSTRAP):
        boot = pd.concat([by_game[g] for g in rng.choice(games, len(games), replace=True)], ignore_index=True)
        boot_terms = main_objective(boot)
        rec = CallRecommender(boot_terms).recommend(pick, probs)
        agree.append((rec == rec_pick).mean())
        agree_man.append((man_or_zone(rec) == man_or_zone(rec_pick)).mean())
        agree_blitz.append((rec.str.endswith("blitz") == rec_pick.str.endswith("blitz")).mean())
        gains.append(gap(boot_terms, pick, rec).mean())
    print(f"2. Stability over {N_BOOTSTRAP} bootstrap refits of the outcome models (2024 games resampled),")
    print("   share of pick-set plays where the refit's recommendation agrees with the main fit's:")
    for name, a in [("exact call", agree), ("man vs. zone", agree_man), ("blitz or not", agree_blitz)]:
        print(f"   {name:13} {np.mean(a):.1%} (range {min(a):.1%} to {max(a):.1%})")
    print(f"   predicted gap vs. the real calls, scored with the same refit: {np.mean(gains):.2f} points "
          f"(range {min(gains):.2f} to {max(gains):.2f}); main fit {gap(terms, pick, rec_pick).mean():.2f}")
    # Honest gain: score the 2024-fit recommendations with outcome models fit on 2025 (all 2025 plays except BYU's
    # games), whose call effects were estimated independently of the ones used to choose.
    eval_terms = main_objective(splits.pff[(splits.pff["season"] == 2025) & splits.pff["call"].notna()
                                           & ~splits.pff["game_id"].isin(splits.byu["game_id"])])
    honest = gap(eval_terms, pick, rec_pick)
    print(f"   scored with outcome models fit on 2025 instead: {honest.mean():.2f} ± "
          f"{honest.std() / np.sqrt(len(honest)):.2f} points per play")
    oracle = pd.DataFrame(np.eye(len(PLAY_TYPES))[pick[LABEL].map(PLAY_TYPES.index)], index=pick.index,
                          columns=PLAY_TYPES)
    dd = DownDistanceBaseline().fit(train).predict_proba(season)
    base = gap(eval_terms, pick, recommender.recommend(pick, dd))
    print("   what Part 1 adds, scored with the 2025-fit models (gap per play; vs. down + distance, paired):")
    for name, src in [("down + distance", dd), ("Bayes net (main)", probs), ("actual play type", oracle)]:
        rec = recommender.recommend(pick, src)
        g = gap(eval_terms, pick, rec)
        d = g - base
        print(f"     {name:17} {g.mean():.2f}   {d.mean():+.2f} ± {d.std() / np.sqrt(len(d)):.2f}   "
              f"(scored with the 2024 models: {gap(terms, pick, rec).mean():.2f})")
    print("   by recommended call (2025-fit gap per play, share of plays):")
    by_rec = pd.DataFrame({"call": rec_pick, "gap24": gap(terms, pick, rec_pick), "gap25": honest}).groupby("call")
    table = by_rec.agg(share=("gap24", "size"), gap_2024_models=("gap24", "mean"), gap_2025_models=("gap25", "mean"))
    table["share"] = table["share"] / len(pick)
    print(table.sort_values("share", ascending=False).head(8).round(3).to_string(), "\n")

    # 3. Every defense's gap; BYU's rank.
    all25 = pd.concat([pick, byu])
    all_gap = pd.Series(np.concatenate([gap(terms, pick, rec_pick), gap(terms, byu, rec_byu)]), index=all25.index)
    matched = pd.Series(np.concatenate([(rec_pick == pick["call"]).to_numpy(), (rec_byu == byu["call"]).to_numpy()]),
                        index=all25.index)
    by_def = pd.DataFrame({"defense": all25["defense"], "gap": all_gap, "matched": matched}).groupby("defense").agg(
        plays=("gap", "size"), gap=("gap", "mean"), matched=("matched", "mean"))
    by_def = by_def[by_def["plays"] >= MIN_DEFENSE_PLAYS]
    byu_gap, byu_match = gap(terms, byu, rec_byu).mean(), (rec_byu == byu["call"]).mean()
    closer = (by_def["gap"] > byu_gap).mean()
    print(f"3. Every 2025 defense with {MIN_DEFENSE_PLAYS}+ plays ({len(by_def)}): average gap to the recommendation "
          "(points per play; smaller = closer)")
    print(f"   all defenses: median {by_def['gap'].median():.2f}, middle half {by_def['gap'].quantile(.25):.2f} "
          f"to {by_def['gap'].quantile(.75):.2f}, range {by_def['gap'].min():.2f} to {by_def['gap'].max():.2f}")
    print(f"   BYU: {byu_gap:.2f} ({len(byu)} plays), closer to the recommendation than {closer:.0%} of defenses; "
          f"same call as recommended on {byu_match:.1%} of plays (all defenses: median "
          f"{by_def['matched'].median():.1%})\n")

    # 4. BYU by situation and by how likely a pass is.
    byu_gap_s = pd.Series(gap(terms, byu, rec_byu), index=byu.index)
    p_pass = probs.loc[byu.index, PASS_TYPES].sum(axis=1)
    for label, group in [("situation", situation_group(byu)),
                         ("Part 1's P(pass)", pd.cut(p_pass, [0, .3, .5, .7, 1], labels=["< 30%", "30-50%", "50-70%",
                                                                                          "70%+"]))]:
        rows = {}
        for g, idx in byu.groupby(group, observed=True).groups.items():
            rows[g] = {"plays": len(idx), "BYU's top call": top(byu.loc[idx, "call"]),
                       "recommended top call": top(rec_byu.loc[idx]),
                       "same call": f"{(rec_byu.loc[idx] == byu.loc[idx, 'call']).mean():.0%}",
                       "gap / play": round(byu_gap_s.loc[idx].mean(), 2),
                       "gap total": round(byu_gap_s.loc[idx].sum(), 0)}
        print(f"4. BYU 2025 by {label} ('gap total' = summed over the plays: where the most is predicted"
              " to be gained):")
        print(pd.DataFrame(rows).T.to_string(), "\n")

    # 5. BYU's biggest swaps.
    swaps = pd.DataFrame({"from": byu["call"], "to": rec_byu, "gap": byu_gap_s})
    swaps = swaps[swaps["from"] != swaps["to"]].groupby(["from", "to"])["gap"].agg(plays="size", per_play="mean",
                                                                                  total="sum")
    print("5. BYU 2025: real call -> recommended call, ranked by total predicted gain (points summed over plays):")
    print(swaps.sort_values("total", ascending=False).head(10).round(2).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
