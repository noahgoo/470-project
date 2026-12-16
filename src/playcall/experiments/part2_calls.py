"""Part 2, step a: the defensive calls (PFF charting) and how the offense does against each.

A call is coverage family x blitz (data/pff.py: CALLS). Every play in a game
with a P4 team, 2024 (the training season). Success is the offense's
(clean.compute_success); lower is better for the defense.

1. How often each call is used, and the offense's success rate against it.
2. Success rate by call x play type: does the best call depend on the play
   type? If one call were best against every type, Part 1 wouldn't matter.
3. BYU's 2025 defense: its mix of calls next to everyone else's.

Run `uv run python -m playcall.experiments.part2_calls`.
"""

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.data.pff import CALLS
from playcall.data.splits import load_splits

MIN_PLAYS = 100  # cells with fewer plays are left blank in the by-type tables


def rate_table(plays: pd.DataFrame, rows: str, cols: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = plays.groupby([rows, cols])["success"]
    rate, n = g.mean().unstack(), g.size().unstack()
    return rate, n


if __name__ == "__main__":
    splits = load_splits()
    plays = splits.pff[(splits.pff["season"] == 2024) & splits.pff["call"].notna()].copy()
    plays["success"] = plays["success"].astype(float)
    print(f"{len(plays):,} plays with a charted call (2024, every game with a P4 team). "
          f"Offense success rate overall: {plays['success'].mean():.1%}\n")

    # 1. Usage and success by call.
    by_call = plays.groupby("call")["success"].agg(plays="size", success="mean").reindex(CALLS).dropna()
    by_call["share"] = by_call["plays"] / by_call["plays"].sum()
    by_call["± (s.e.)"] = np.sqrt(by_call["success"] * (1 - by_call["success"]) / by_call["plays"])
    print("1. Calls: share of plays and the offense's success rate against each")
    print(by_call[["plays", "share", "success", "± (s.e.)"]].round(3).to_string(), "\n")

    # 2. By play type.
    rate, n = rate_table(plays, "call", LABEL)
    rate = rate.where(n >= MIN_PLAYS).reindex(index=CALLS, columns=PLAY_TYPES)
    print(f"2. Offense success rate by call (rows) and play type (columns); blank = under {MIN_PLAYS} plays")
    print((rate * 100).round(1).dropna(how="all").to_string(), "\n")
    print("   Best call (lowest success) against each play type, and the spread between best and worst call:")
    for t in PLAY_TYPES:
        col = rate[t].dropna()
        if len(col):
            print(f"   {t:12} best {col.idxmin():18} {col.min():.1%}   worst {col.idxmax():18} {col.max():.1%}"
                  f"   spread {col.max() - col.min():.1%}")
    print()

    # Run vs pass, coverage only: the clearest view of the trade-off.
    plays["run_pass"] = np.where(plays[LABEL].isin(["inside_run", "outside_run"]), "run",
                                 np.where(plays[LABEL] == "gadget", "gadget", "pass (incl. RPO)"))
    rp_rate, rp_n = rate_table(plays[plays["run_pass"] != "gadget"], "call", "run_pass")
    print("   Run vs. pass (success rate, plays):")
    rp = pd.concat({"success": (rp_rate * 100).round(1), "plays": rp_n}, axis=1).reindex(CALLS)
    print(rp.dropna(how="all").to_string(), "\n")

    # 3. BYU's 2025 defense next to everyone else's 2025 plays.
    season = splits.pff[(splits.pff["season"] == 2025) & splits.pff["call"].notna()]
    byu = season[season["play_id"].isin(splits.val["play_id"])]  # BYU on defense (the Hub Pro defense exports)
    rest = season[~season["game_id"].isin(splits.byu["game_id"])]
    mix = pd.DataFrame({
        "BYU defense 2025": byu["call"].value_counts(normalize=True),
        "everyone else 2025": rest["call"].value_counts(normalize=True),
    }).reindex(CALLS).fillna(0)
    print(f"3. Call mix: BYU's defense ({len(byu)} plays) vs. every other 2025 game ({len(rest):,} plays)")
    print((mix * 100).round(1).to_string())
