"""Part 2: do the calls look as good on EPA and explosive plays as on success rate?

The recommender (part2_recommend) minimizes success rate, which only asks
whether the offense gained enough yards. A call can lower success and still
give up more big plays. For each call, run vs. pass: observed minus the
average for the same situation (down x 6 distance buckets x field zone) and
run/pass, on three measures:
- success rate (points)
- EPA, expected points added per play
- explosive plays: runs of 12+ or passes of 16+ yards (points)

Negative = better for the defense. 2024-25, every game with a P4 team.

Run `uv run python -m playcall.experiments.part2_metrics`.
"""

import numpy as np

from playcall.data.clean import LABEL
from playcall.data.splits import load_splits
from playcall.features.buckets import bucket

CALLS_SHOWN = ["Cover 0 + blitz", "Cover 1", "Cover 1 + blitz", "Cover 2", "Cover 3", "Cover 3 + blitz", "Cover 4",
               "Cover 6"]

if __name__ == "__main__":
    splits = load_splits()
    d = splits.pff[splits.pff["call"].notna() & splits.pff["season"].isin([2024, 2025]) & splits.pff["epa"].notna()]
    d = d.copy()
    b = bucket(d)
    d["situation"] = b["down"].astype(str) + "|" + b["distance_6"] + "|" + b["field_zone"]
    d["run_pass"] = np.where(d[LABEL].isin(["inside_run", "outside_run"]), "run", "pass")
    d["success_pts"] = d["success"].astype(float) * 100
    d["explosive_pts"] = (d["gain"] >= np.where(d["run_pass"] == "run", 12, 16)).astype(float) * 100
    measures = {"success (pts)": "success_pts", "EPA": "epa", "explosive (pts)": "explosive_pts"}
    for col in measures.values():
        d[col + "_vs"] = d[col] - d.groupby(["situation", "run_pass"])[col].transform("mean")

    out = d.groupby(["call", "run_pass"]).agg(plays=("epa", "size"), **{
        name: (col + "_vs", "mean") for name, col in measures.items()
    }).unstack("run_pass").loc[CALLS_SHOWN]
    print(f"{len(d):,} plays. Observed minus the average for the same situation and run/pass; negative = better "
          "for the defense.")
    print(out.round(3).to_string())
