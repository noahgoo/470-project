"""Team tendencies by situation: which situation S, and how strong a prior?

The offense node (team.py) learned each team's overall play mix. Here it
learns the team's mix within a situation S (down, formation group, ...), with
a hierarchical prior that falls back to the team's overall tilt where the team
has few plays in S.

Model: the main Bayes net (picked on P4, more inputs) + the offense node,
trained on P4 2024. Choices are made on P4 2025 with BYU's games left out;
BYU 2025 (staff labels) is reported.

1. Each single situation S, with several prior strengths (s2 = how many plays
   the fallback is worth).
2. Greedily add a second situation column to the best one.
3. The best pair as a nested hierarchy instead (team -> team x first column ->
   team x both columns). A third column adds only ~0.001, so it stops at two.

Run `uv run python -m playcall.team_situation` (a few minutes).
"""

import itertools
import time

import numpy as np
import pandas as pd

from playcall.bayes_net import STRUCTURES, BayesNet
from playcall.clean import LABEL, load_plays
from playcall.evaluate import compare, score
from playcall.pff import load_pff_plays, with_staff_labels
from playcall.pff_download import P4_TEAMS
from playcall.team import TeamTendency

NET = STRUCTURES["picked on P4, more inputs (structure.py)"]
SITUATIONS = [
    "down", "distance_bucket", "field_zone", "score_state", "clock_state", "tempo", "hash", "prev_run_pass",
    "off_personnel", "off_formation_group", "off_formation", "backset", "rb_alignment", "jet_motion", "te_alignment",
]
STRENGTHS = [10, 25, 50, 100, 200]


if __name__ == "__main__":
    start = time.monotonic()
    pff = load_pff_plays(offenses=None)
    byu = with_staff_labels(pff, load_plays())
    train = pff[pff["offense"].isin(P4_TEAMS) & (pff["season"] == 2024)]
    opponents = set(byu.loc[byu["season"] == 2025, "offense"])
    season = pff[(pff["season"] == 2025) & pff["offense"].isin(P4_TEAMS | opponents)].set_index("play_id", drop=False)
    pick = season[season["offense"].isin(P4_TEAMS) & ~season["game_id"].isin(byu["game_id"])]
    val = byu[byu["season"] == 2025].set_index("play_id", drop=False)

    net_probs = BayesNet(**NET).fit(train).predict_proba(season)

    def loss(team: TeamTendency) -> float:
        return score(pick[LABEL], team.apply(net_probs, season).loc[pick.index])["log_loss"]

    overall = loss(TeamTendency().fit(train))
    print(f"Bayes net + overall offense node (no situation): pick-set log loss {overall:.4f}")
    huge = loss(TeamTendency(situation=["down"], situation_strength=1e9).fit(train))
    print(f"Check: with an enormous s2, the situation version falls back to that: {np.isclose(huge, overall)}\n")

    def sweep(situation: list[str]) -> dict[float, float]:
        team = TeamTendency(situation=situation).fit(train)
        out = {}
        for s2 in STRENGTHS:
            team.situation_strength = s2
            out[s2] = loss(team)
        return out

    # 1. Single situations.
    table = {s: sweep([s]) for s in SITUATIONS}
    table = pd.DataFrame(table).T.rename_axis(index="situation", columns="s2")
    table["best"] = table.min(axis=1)
    print("Pick-set log loss, Bayes net + offense node by situation (overall node: {:.4f}):".format(overall))
    print(table.sort_values("best").round(4).to_string())
    print(f"({time.monotonic() - start:.0f}s)\n")

    # 2. Add a second column to the best situation.
    first = table["best"].idxmin()
    pairs = {f"{first} + {s}": sweep([first, s]) for s in SITUATIONS if s != first}
    pairs = pd.DataFrame(pairs).T.rename_axis(index="situation", columns="s2")
    pairs["best"] = pairs.min(axis=1)
    print(f"Adding a second column to '{first}':")
    print(pairs.sort_values("best").head(6).round(4).to_string())

    candidates = {first: table.loc[first, "best"], **pairs["best"].to_dict()}
    best_name = min(candidates, key=candidates.get)
    best_situation = best_name.split(" + ")
    best_row = table.loc[first] if best_name == first else pairs.loc[best_name]
    flat_s2 = float(best_row[STRENGTHS].astype(float).idxmin())

    # 3. The same columns, nested.
    nested_team = TeamTendency(situation=best_situation, nested=True).fit(train)
    nested = {}
    for s2 in STRENGTHS:
        nested_team.situation_strength = s2
        nested[s2] = loss(nested_team)
    print(f"\nNested {' > '.join(best_situation)}: " + ", ".join(f"s2={k}: {v:.4f}" for k, v in nested.items()))
    nested_s2 = min(nested, key=nested.get)
    use_nested = nested[nested_s2] < candidates[best_name]
    print(f"Picked: {' > '.join(best_situation) if use_nested else ' + '.join(best_situation)}"
          f" ({'nested' if use_nested else 'flat'}), s2 = {nested_s2 if use_nested else flat_s2:g}\n")

    # 4. Score on both sets.
    flat = TeamTendency(situation=best_situation, situation_strength=flat_s2).fit(train)
    nested_team.situation_strength = nested_s2
    models = {
        "Bayes net": net_probs,
        "Bayes net + offense node (overall)": TeamTendency().fit(train).apply(net_probs, season),
        f"Bayes net + offense node by {' + '.join(best_situation)} (flat)": flat.apply(net_probs, season),
        f"Bayes net + offense node by {' > '.join(best_situation)} (nested)": nested_team.apply(net_probs, season),
    }
    for name, plays in [("P4 2025, BYU games left out (PFF-rule labels)", pick), ("BYU 2025 (staff labels)", val)]:
        print(f"Scored on {name}:")
        print(compare({m: score(plays[LABEL], p.loc[plays.index]) for m, p in models.items()}).to_string(), "\n")
    print(f"({time.monotonic() - start:.0f}s)")
