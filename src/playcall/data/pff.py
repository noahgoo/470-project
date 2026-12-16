"""PFF API plays: read the downloaded games, label each play's type, and clean
them into the same table as `clean.load_plays()`.

    from playcall.data.pff import load_pff_plays
    plays = load_pff_plays()    # every P4 offense's real plays, 2024-2026

Run `uv run python -m playcall.data.pff` to check the result against the Hub Pro
exports on the 39 BYU games.

The play-type label
-------------------
Hub Pro games have the staff's Play Code. PFF API games don't, so the play
type is built from PFF's own charting instead. These fields are filled in
after the snap. That's fine for the LABEL (it's what happened); they must
never be used as Part 1 inputs, so the loader drops them.

1. Not a run or pass (adj_run_pass not P or R)          -> no label
2. run_pass_option = 1 and the QB threw (run_pass = P)  -> rpo
   (Staff tag RPO only when the pass was thrown. A handed-off RPO is
   tagged as an inside or outside run, and so is it here.)
3. Run concept TRICK                                    -> gadget
4. Pass: screen = 1 -> screen, play_action = 1 -> play_action, else dropback
5. Run: run concept OUTSIDE ZONE or PULL LEAD -> outside_run, else inside_run
   (power, counter, inside zone, man, draw, sneak, or no concept)

The defensive call (Part 2)
---------------------------
call = coverage family (from pass_coverage_basic, see COVERAGE_FAMILIES) x
blitz (blitz_dog), e.g. "Cover 3 + blitz". Also post-snap charting: Part 2
only, never a Part 1 input.
"""

import gzip
import json

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, compute_explosive, compute_success, standardize
from playcall.data.pff_download import OUT_DIR, P4_TEAMS, SEASONS

OUTSIDE_CONCEPTS = {"OUTSIDE ZONE", "PULL LEAD"}

# Post-snap charting used only to build the label.
LABEL_FIELDS = ["adj_run_pass", "run_pass", "run_pass_option", "play_action", "screen", "primary_run_concept"]

# API field -> clean name, matching clean.COLUMNS.
API_COLUMNS = {
    # IDs and ordering
    "game_id": "game_id",
    "game_date": "game_date",
    "week": "week",  # "01".."16", or BG/CC/FC/PO for the postseason (becomes NA)
    "offense": "offense",
    "defense": "defense",
    "play_id": "play_id",
    "sort_order": "sort_order",
    "drive_id": "drive_id",
    "drive_play": "drive_play",  # 1 on a drive's first play
    # Situation (pre-snap)
    "down": "down",
    "distance": "distance",
    "yards_to_goal_line": "yards_to_goal",
    "quarter": "quarter",
    "clock": "clock",
    "score_differential": "score_diff",
    "hash": "hash",
    "two_minute": "two_minute",
    "goal_to_go": "goal_to_go",
    "off_timeouts_remaining": "off_timeouts",
    "def_timeouts_remaining": "def_timeouts",
    # Offensive look (pre-snap)
    "offensive_personnel_basic": "off_personnel",
    "offensive_formation_name": "off_formation",
    "offensive_formation_group": "off_formation_group",
    "backset": "backset",
    "running_back_alignment": "rb_alignment",
    "tempo": "tempo",
    "no_huddle": "no_huddle",
    # Offensive look, PFF API only (not in the Hub Pro exports we load)
    "jet_or_ghost_motion": "jet_motion",  # J = jet, G = ghost; starts before the snap
    "tight_end_alignment": "te_alignment",  # side of each TE, e.g. "L;R"; blank = no TE
    "offensive_linemen_stance": "ol_stance",  # 2- or 3-point stance per lineman
    # Previous play (known before this snap)
    "previous_run_pass": "prev_run_pass",
    "previous_gain_loss": "prev_gain",
    "previous_pass_result": "prev_pass_result",
    # Outcome (post-snap)
    "gain_loss_net": "gain",
    "expected_points_added": "epa",
    "turnover": "turnover",
    # Filters
    "no_play": "no_play",
    "garbage_time": "garbage_time",
}
TEXT_COLUMNS = [
    "game_id", "play_id", "drive_id", "game_date", "week", "offense", "defense", "clock", "hash", "off_personnel", "off_formation",
    "off_formation_group", "backset", "rb_alignment", "prev_run_pass", "prev_pass_result",
    "jet_motion", "te_alignment", "ol_stance",
]
# Pre-snap inputs only this loader has, on top of clean.PRESNAP_FEATURES.
PFF_ONLY_FEATURES = ["jet_motion", "te_alignment", "ol_stance"]

# Part 2 only: PFF's charting of what the defense played. Post-snap, so never a
# Part 1 input (features/buckets.py doesn't read them).
DEFENSE_COLUMNS = {
    "pass_coverage_basic": "coverage_charted",  # e.g. COVER 3 CLOUD
    "blitz_dog": "blitz",  # 1 = blitz or run blitz (dog)
    "passrush_players_count": "pass_rushers",  # 0 on runs
    "def_package": "def_package",  # BASE / NICKEL / DIME / HEAVY
    "defensive_personnel": "def_personnel",  # DL-LB-DB, e.g. 4-2-5
}
# Coverage families for the Part 2 call. Blank coverage (about 1% of plays) has no call.
COVERAGE_FAMILIES = {
    "COVER 0": "Cover 0",
    "COVER 1": "Cover 1", "COVER 1 DOUBLE": "Cover 1",
    "COVER 2": "Cover 2",
    "COVER 2 MAN": "Cover 2 man",
    "COVER 3": "Cover 3", "COVER 3 SEAM": "Cover 3",
    "COVER 3 CLOUD": "Cover 3", "COVER 3 DBL CLOUD": "Cover 3",
    "COVER 4": "Cover 4",
    "COVER 6": "Cover 6",
    "RED ZONE": "Red zone", "GOAL LINE": "Red zone",
    "BRACKET": "Other", "PREVENT": "Other", "MISCELLANEOUS": "Other",
}
COVERAGES = ["Cover 0", "Cover 1", "Cover 2", "Cover 2 man", "Cover 3", "Cover 4", "Cover 6", "Red zone", "Other"]
CALLS = [f"{c}{b}" for c in COVERAGES for b in ("", " + blitz")]


def read_plays(fields: list[str], seasons=SEASONS) -> pd.DataFrame:
    """Every saved PFF play, with game_id, play_id, season, offense, defense plus `fields`."""
    keep = list(dict.fromkeys(["game_id", "play_id", "season", "offense", "defense", *fields]))
    rows = []
    for season in seasons:
        for path in sorted((OUT_DIR / str(season)).glob("*.json.gz")):
            with gzip.open(path) as f:
                rows += [{k: p.get(k) for k in keep} for p in json.load(f)["plays"]]
    return pd.DataFrame(rows, columns=keep)


def play_type(plays: pd.DataFrame) -> pd.Series:
    """The 7-type play label from PFF's charting. NA for plays that aren't a run or pass."""
    adj = plays["adj_run_pass"]
    concept = plays["primary_run_concept"]

    def flag(col: str) -> pd.Series:
        return pd.to_numeric(plays[col], errors="coerce").fillna(0).astype(int) == 1

    is_pass, is_run = adj == "P", adj == "R"
    conditions = [
        ~(is_pass | is_run),
        flag("run_pass_option") & (plays["run_pass"] == "P"),
        concept == "TRICK",
        is_pass & flag("screen"),
        is_pass & flag("play_action"),
        is_pass,
        concept.isin(OUTSIDE_CONCEPTS),
    ]
    choices = [None, "rpo", "gadget", "screen", "play_action", "dropback", "outside_run"]
    labels = np.select(conditions, choices, default="inside_run")
    return pd.Series(labels, index=plays.index).replace({None: pd.NA})


def defensive_call(plays: pd.DataFrame) -> pd.DataFrame:
    """The Part 2 call: coverage family and coverage x blitz (see CALLS). NA when coverage is blank."""
    coverage = plays["coverage_charted"].map(COVERAGE_FAMILIES)
    blitz = pd.to_numeric(plays["blitz"], errors="coerce").fillna(0).astype(int) == 1
    call = coverage + np.where(blitz, " + blitz", "")
    return pd.DataFrame({"coverage": coverage, "blitz": blitz, "call": call}, index=plays.index)


def load_pff_plays(seasons=SEASONS, offenses=P4_TEAMS) -> pd.DataFrame:
    """Real scrimmage plays by `offenses` (None = every team), cleaned like Hub Pro plays.

    Same filters as clean.clean(): no penalties that wiped out the play,
    downs 1-4 only, no 2-point tries, kneels or spikes.
    """
    raw = read_plays([*API_COLUMNS, *DEFENSE_COLUMNS, *LABEL_FIELDS, "two_point_attempt", "pass_result"], seasons)
    raw[LABEL] = play_type(raw)  # NA for kneels (PFF's run/pass "X"), kicks, penalties

    num = lambda col: pd.to_numeric(raw[col], errors="coerce")  # noqa: E731
    keep = (
        (num("no_play") == 0)
        & num("down").between(1, 4)
        & (num("two_point_attempt").fillna(0) != 1)
        & (raw["pass_result"] != "SPIKE")
        & raw[LABEL].notna()
    )
    if offenses is not None:
        keep &= raw["offense"].isin(offenses)

    df = raw.loc[keep, ["season", *API_COLUMNS, *DEFENSE_COLUMNS, LABEL]]
    df = df.rename(columns={**API_COLUMNS, **DEFENSE_COLUMNS})
    df["tempo"] = df["tempo"].map({True: 1, False: 0})
    df[TEXT_COLUMNS] = df[TEXT_COLUMNS].fillna("").astype(str)
    df[["jet_motion", "te_alignment"]] = df[["jet_motion", "te_alignment"]].replace("", "none")
    df = standardize(df)
    df["success"] = compute_success(df)
    df["explosive"] = compute_explosive(df)
    df[["coverage_charted", "def_package", "def_personnel"]] = (
        df[["coverage_charted", "def_package", "def_personnel"]].fillna("").astype(str)
    )
    df["pass_rushers"] = pd.to_numeric(df["pass_rushers"], errors="coerce").astype("Int64")
    df[["coverage", "blitz", "call"]] = defensive_call(df)
    df = df.drop(columns=["clock", "no_play"])
    return df.sort_values(["season", "game_date", "game_id", "sort_order"]).reset_index(drop=True)


def with_staff_labels(pff_plays: pd.DataFrame, hub_plays: pd.DataFrame) -> pd.DataFrame:
    """The BYU games' plays: inputs from the PFF API, play type from the staff.

    Used to score models trained on PFF plays, so training and scoring read
    their inputs from the same source. (The 2024 Hub Pro exports name some
    backsets differently from the API, and flip strong/weak on about 1 play in 4.)
    The PFF-rule label is kept as `pff_play_type`.
    """
    staff = hub_plays[["play_id", LABEL]]
    out = pff_plays.rename(columns={LABEL: f"pff_{LABEL}"}).merge(staff, on="play_id")
    return out.sort_values(["season", "game_date", "game_id", "sort_order"]).reset_index(drop=True)


if __name__ == "__main__":
    from playcall.data.clean import PLAY_TYPES, PRESNAP_FEATURES, load_plays
    from playcall.evaluate import RUN_PASS

    hub = load_plays()
    pff = load_pff_plays(offenses=None)
    both = hub.merge(pff, on="play_id", suffixes=("", "_pff"))
    missing = hub[~hub["play_id"].isin(both["play_id"])]
    print(f"BYU plays (Hub Pro): {len(hub)}, same play kept by the PFF loader: {len(both)}")
    print(missing[["season", "week", "play_id", LABEL]].to_string(index=False), "\n")

    # 1. The Part 1 inputs. Models use the API's values everywhere (see with_staff_labels).
    print("Part 1 inputs: share of plays where Hub Pro and the PFF API agree")
    for col in PRESNAP_FEATURES:
        a, b = both[col], both[f"{col}_pff"]
        same = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
        print(f"  {col:20} {same.mean():7.2%}")
    by_season = (both["backset"] == both["backset_pff"]).groupby(both["season"]).mean()
    print("  backset by season:  ", {s: f"{a:.1%}" for s, a in by_season.items()})

    # 2. The label: PFF rule vs the staff.
    agree = both[LABEL] == both[f"{LABEL}_pff"]
    print(f"\nPlay type, PFF rule vs staff: {agree.mean():.1%}")
    print("  by season:", {s: f"{a:.1%}" for s, a in agree.groupby(both["season"]).mean().items()})
    rp_staff, rp_pff = both[LABEL].map(RUN_PASS), both[f"{LABEL}_pff"].map(RUN_PASS)
    has_rp = rp_staff.notna() & rp_pff.notna()
    print(f"Run/pass, PFF rule vs staff:  {(rp_staff[has_rp] == rp_pff[has_rp]).mean():.1%}\n")
    print("Staff label (rows) vs PFF-rule label (columns)")
    table = pd.crosstab(both[LABEL], both[f"{LABEL}_pff"]).reindex(index=PLAY_TYPES, columns=PLAY_TYPES, fill_value=0)
    table["agree"] = (np.diag(table) / table.sum(axis=1)).round(2)
    print(table.to_string())

    # 3. The P4 table.
    p4 = pff[pff["offense"].isin(P4_TEAMS)]
    print("\nP4 offenses' plays by season")
    print(p4.groupby("season").agg(games=("game_id", "nunique"), offenses=("offense", "nunique"), plays=("play_id", "size")).to_string())
    print("\nPFF-rule play types for P4 offenses (share of plays)")
    mix = pd.crosstab(p4[LABEL], p4["season"], normalize="columns").reindex(PLAY_TYPES)
    print((mix * 100).round(1).to_string())
