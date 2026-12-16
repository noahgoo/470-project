"""Group raw columns into categories, since Bayes-net tables need categories.

Bucket edges are fixed by football sense, not tuned, so they can't overfit.
Rare values of the formation-type columns are grouped into "other" using
counts from the training season only (see `RareGrouper`).
"""

import pandas as pd

OTHER = "other"

DISTANCE_BUCKETS = ["short", "medium", "long"]
FIELD_ZONES = ["backed_up", "own_territory", "opp_territory", "red_zone"]
SCORE_STATES = ["trailing_big", "close", "leading_big"]
CLOCK_STATES = ["normal", "two_minute", "four_minute"]
QUARTERS = ["1", "2", "3", "4", "OT"]
GAME_TIMES = ["Q1", "Q2", "Q2 last 2:00", "Q3", "Q4", "Q4 last 5:00", "OT"]


def distance_bucket(distance: pd.Series) -> pd.Series:
    """Yards to go: short (1-3), medium (4-7), long (8+)."""
    return pd.cut(distance, bins=[0, 3, 7, float("inf")], labels=DISTANCE_BUCKETS).astype(str)


# Finer yards-to-go buckets, as separate inputs so the older nets keep
# distance_bucket. Each list is the top of every bucket but the last, which is
# open-ended. 10 always gets its own bucket: it's 1st and 10 on most 1st downs.
DISTANCE_SCHEMES = {
    "distance_6": [1, 3, 6, 9, 10],  # 1, 2-3, 4-6, 7-9, 10, 11+
    "distance_9": [1, 2, 3, 5, 7, 9, 10, 15],  # 1, 2, 3, 4-5, 6-7, 8-9, 10, 11-15, 16+
    "distance_12": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15],  # every yard to 10, 11-15, 16+
}


def distance_labels(tops: list[int]) -> list[str]:
    """Bucket names for one scheme, e.g. [1, 3] -> ["1", "2-3", "4+"]."""
    lows = [1] + [t + 1 for t in tops]
    labels = [str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in zip(lows, tops)]
    return labels + [f"{lows[-1]}+"]


def distance_bins(distance: pd.Series, tops: list[int]) -> pd.Series:
    return pd.cut(distance, bins=[0, *tops, float("inf")], labels=distance_labels(tops)).astype(str)


def field_zone(yards_to_goal: pd.Series) -> pd.Series:
    """Backed up (own 1-20), own territory (own 21-50), opponent territory (opp 49-21), red zone (opp 20-1)."""
    return pd.cut(yards_to_goal, bins=[0, 20, 49, 79, 100], labels=FIELD_ZONES[::-1]).astype(str)


def score_state(score_diff: pd.Series) -> pd.Series:
    """Offense's view: trailing by 9+, within one score (-8 to +8), leading by 9+."""
    return pd.cut(score_diff, bins=[-999, -9, 8, 999], labels=SCORE_STATES).astype(str)


def clock_state(two_minute: pd.Series) -> pd.Series:
    """PFF's flag: 2 = two-minute drill, 4 = four-minute offense (protecting a lead late)."""
    return two_minute.map({0: "normal", 2: "two_minute", 4: "four_minute"}).fillna("normal")


def quarter(q: pd.Series) -> pd.Series:
    """1-4, or OT for any overtime period."""
    return q.astype("Int64").clip(upper=5).map({1: "1", 2: "2", 3: "3", 4: "4", 5: "OT"}).fillna("1")


def game_time(q: pd.Series, clock_seconds: pd.Series) -> pd.Series:
    """Quarter, with the end of each half split out: the last 2:00 of the 2nd
    quarter and the last 5:00 of the 4th. clock_seconds = time left in the quarter."""
    out = quarter(q).map({"1": "Q1", "2": "Q2", "3": "Q3", "4": "Q4", "OT": "OT"})
    out = out.mask((out == "Q2") & (clock_seconds <= 120), "Q2 last 2:00")
    return out.mask((out == "Q4") & (clock_seconds <= 300), "Q4 last 5:00")


# Pre-snap inputs that only the PFF API loader has (pff.PFF_ONLY_FEATURES).
# Already categories; bucket() passes them through when present.
PFF_ONLY_INPUTS = ["jet_motion", "te_alignment", "ol_stance"]


def bucket(plays: pd.DataFrame) -> pd.DataFrame:
    """Every Part 1 input as a category. Uses only pre-snap columns."""
    out = pd.DataFrame(
        {
            "down": plays["down"].astype(int),
            "distance_bucket": distance_bucket(plays["distance"]),
            **{name: distance_bins(plays["distance"], tops) for name, tops in DISTANCE_SCHEMES.items()},
            "field_zone": field_zone(plays["yards_to_goal"]),
            "score_state": score_state(plays["score_diff"]),
            "clock_state": clock_state(plays["two_minute"]),
            "quarter": quarter(plays["quarter"]),
            "game_time": game_time(plays["quarter"], plays["clock_seconds"]),
            "tempo": plays["tempo"].map({1: "up_tempo"}).fillna("normal"),
            "hash": plays["hash"].replace("", OTHER),
            "prev_run_pass": plays["prev_run_pass"],
            "off_personnel": plays["off_personnel"],
            "off_formation_group": plays["off_formation_group"],
            "off_formation": plays["off_formation"],
            "backset": plays["backset"],
            "rb_alignment": plays["rb_alignment"],
        },
        index=plays.index,
    )
    for col in PFF_ONLY_INPUTS:
        if col in plays:
            out[col] = plays[col]
    return out


class RareGrouper:
    """Replace values seen fewer than `min_count` times in training with "other".

    Fit on training plays only. A value that first shows up in 2025 or 2026
    also becomes "other".
    """

    def __init__(self, columns: list[str], min_count: int = 15):
        self.columns = columns
        self.min_count = min_count

    def fit(self, buckets: pd.DataFrame) -> "RareGrouper":
        self.keep = {}
        for col in [c for c in self.columns if c in buckets]:
            counts = buckets[col].value_counts()
            self.keep[col] = sorted(counts[counts >= self.min_count].index)
        return self

    def transform(self, buckets: pd.DataFrame) -> pd.DataFrame:
        out = buckets.copy()
        for col in [c for c in self.columns if c in self.keep]:
            out[col] = out[col].where(out[col].isin(self.keep[col]), OTHER)
        return out

    def values(self, col: str) -> list[str]:
        return self.keep[col] + [OTHER]
