"""Step 4: turn the raw Hub Pro exports into one clean table of real plays.

Run `uv run python -m playcall.data.clean` to print a summary.

What cleaning does:
1. Keeps only the columns listed in COLUMNS. Everything else, including the
   coach and player evaluation columns, is dropped on load.
2. Drops plays that aren't real scrimmage snaps: penalties that wiped out the
   play, 2-point tries, kneels, spikes, and the few plays PFF never charted.
3. Folds BYU's `Play Code` into 7 play types (the Part 1 label).
4. Adds a standard `success` flag (used by Part 2).
"""

import pandas as pd

from playcall.data.hub import load_raw

# Raw column -> clean name. Grouped by what they're for.
COLUMNS = {
    # IDs and ordering
    "source_file": "source_file",
    "pff_GAMEID": "game_id",
    "pff_WEEK": "week",
    "pff_OFFTEAM": "offense",
    "pff_PLAYID": "play_id",
    "pff_SORTORDER": "sort_order",  # chronological within a game ('#' is not)
    # Situation (pre-snap)
    "Down": "down",
    "Distance": "distance",
    "pff_YARDSTOGOALLINE": "yards_to_goal",
    "Quarter": "quarter",
    "pff_CLOCK": "clock",
    "pff_SCOREDIFFERENTIAL": "score_diff",
    "pff_HASH": "hash",
    "pff_2MINUTE": "two_minute",
    "pff_GOALTOGO": "goal_to_go",
    "pff_OFFTIMEOUTSREMAINING": "off_timeouts",
    "pff_DEFTIMEOUTSREMAINING": "def_timeouts",
    # Offensive look (pre-snap)
    "pff_OFFPERSONNELBASIC": "off_personnel",
    "pff_OFFFORMATIONNAME": "off_formation",
    "pff_OFFFORMATIONGROUP": "off_formation_group",
    "pff_BACKSET": "backset",
    "pff_RBALIGNMENT": "rb_alignment",
    "pff_TEMPO": "tempo",
    "pff_NOHUDDLE": "no_huddle",
    # Previous play (known before this snap)
    "pff_PREVIOUSRUNPASS": "prev_run_pass",
    "pff_PREVIOUSGAINLOSS": "prev_gain",
    "pff_PREVIOUSPASSRESULT": "prev_pass_result",
    # Play type: BYU's label, plus PFF's charting (post-snap, never a feature)
    "Play Code": "play_code",
    "pff_ADJRUNPASS": "pff_run_pass",
    "pff_PLAYACTION": "pff_play_action",
    "pff_SCREEN": "pff_screen",
    "pff_RUNPASSOPTION": "pff_rpo",
    # BYU defense: staff tags (Part 2)
    "CALL": "call",
    "COVER": "cover",
    "DEF Personnel": "def_package",
    # BYU defense: PFF charting (Part 2)
    "pff_DEFPERSONNEL": "pff_def_personnel",
    "pff_PASSCOVERAGEBASIC": "pff_coverage",
    "pff_NUMRUSHERS": "pff_rushers",
    "pff_BLITZDOG": "pff_blitz",
    # Outcome (post-snap)
    "Play Result": "play_result",
    "Gain": "gain",
    "pff_EXPECTEDPOINTSADDED": "epa",
    "pff_TURNOVER": "turnover",
    # Filters
    "pff_NOPLAY": "no_play",
    "pff_GARBAGETIME": "garbage_time",
}

# The only columns Part 1 may use as inputs. Everything here is known before the snap.
PRESNAP_FEATURES = [
    "down",
    "distance",
    "yards_to_goal",
    "quarter",
    "clock_seconds",
    "score_diff",
    "hash",
    "two_minute",
    "goal_to_go",
    "off_timeouts",
    "def_timeouts",
    "off_personnel",
    "off_formation",
    "off_formation_group",
    "backset",
    "rb_alignment",
    "tempo",
    "no_huddle",
    "prev_run_pass",
    "prev_gain",
    "prev_pass_result",
]

LABEL = "play_type"

# BYU Play Code -> Part 1 play type. None = not a real offensive play, so it's dropped.
PLAY_CODE_MAP = {
    "DBP": "dropback",
    "QWK": "dropback",  # quick game, new in 2026
    "SPRINTOUT": "dropback",
    "PAP": "play_action",
    "INSIDE": "inside_run",
    "DRAW": "inside_run",
    "SNEAK": "inside_run",
    "OUTSIDE": "outside_run",
    "OPTION": "outside_run",
    "RPO": "rpo",
    "SCREEN": "screen",
    "GADGET": "gadget",
    "KNEEL": None,
    "VICTORY": None,
    "Q PUNT": None,
}

PLAY_TYPES = ["dropback", "play_action", "inside_run", "outside_run", "rpo", "screen", "gadget"]

SEASON_SPLITS = {"train": 2024, "val": 2025, "test": 2026}

INT_COLUMNS = [
    "week",
    "sort_order",
    "drive_play",
    "down",
    "distance",
    "yards_to_goal",
    "quarter",
    "score_diff",
    "two_minute",
    "goal_to_go",
    "off_timeouts",
    "def_timeouts",
    "tempo",
    "no_huddle",
    "prev_gain",
    "pff_play_action",
    "pff_screen",
    "pff_rpo",
    "pff_rushers",
    "pff_blitz",
    "gain",
    "turnover",
    "no_play",
    "garbage_time",
]


def _play_type(row: pd.Series) -> str | None:
    """Fold BYU's Play Code into the 7 play types.

    A few real plays have no Play Code (a sack, a scramble). If PFF charted
    them as passes, label them from PFF; otherwise leave them unlabeled.
    """
    code = row["play_code"]
    if code:
        return PLAY_CODE_MAP.get(code)
    if row["pff_run_pass"] == "P":
        if row["pff_screen"] == 1:
            return "screen"
        if row["pff_play_action"] == 1:
            return "play_action"
        return "dropback"
    return None


def compute_success(df: pd.DataFrame) -> pd.Series:
    """Standard success rate: gain at least 40% of the distance on 1st down,
    60% on 2nd, and 100% on 3rd or 4th. A turnover is never a success.

    PFF's own `pff_OFFSUCCESS` mixes two code systems (T/F and 1G/2A/3R),
    so it isn't used.
    """
    need = df["down"].map({1: 0.4, 2: 0.6, 3: 1.0, 4: 1.0}) * df["distance"]
    return (df["gain"] >= need) & (df["turnover"] != 1)


PASS_TYPES = ["dropback", "play_action", "rpo", "screen"]  # RPOs here are thrown (see pff.py)


def compute_explosive(df: pd.DataFrame) -> pd.Series:
    """Explosive play: a pass of 16+ yards, or any other play of 12+. Used in Part 2."""
    need = df[LABEL].isin(PASS_TYPES).map({True: 16, False: 12})
    return (df["gain"] >= need).fillna(False).astype(bool)


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Types and fixes shared by Hub Pro and PFF API plays (see pff.py).

    Expects clean column names, with text columns as strings ("" for blank).
    """
    df = df.copy()
    # "11 (+Q)", "12 (**)" -> "11", "12". The suffixes are PFF annotations.
    df["off_personnel"] = df["off_personnel"].str.replace(r"\s*\(.*\)", "", regex=True)
    # Blank on the first play of a drive.
    df["prev_run_pass"] = df["prev_run_pass"].replace("", "none")
    df["prev_pass_result"] = df["prev_pass_result"].replace("", "none")
    for col in INT_COLUMNS:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    if "epa" in df:
        df["epa"] = pd.to_numeric(df["epa"], errors="coerce")
    # PFF leaves prev_gain blank after an incomplete pass, throwaway or interception.
    # On a drive's first play it holds kick yardage (e.g. 75), which isn't a gain.
    had_prev = df["prev_run_pass"] != "none"
    df.loc[had_prev, "prev_gain"] = df.loc[had_prev, "prev_gain"].fillna(0)
    df.loc[~had_prev, "prev_gain"] = pd.NA
    clock = df["clock"].str.split(":", expand=True).astype(int)
    df["clock_seconds"] = clock[0] * 60 + clock[1]
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per real scrimmage play, with clean column names and types."""
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)

    # Plays PFF never charted have staff tags but no situation. Drop them first.
    df = df[df["game_id"] != ""].copy()

    # Season comes from the filename (24_01_... -> 2024).
    df.insert(1, "season", 2000 + df["source_file"].str[:2].astype(int))

    # The same play appears twice in 26_01 (identical rows).
    df = df.drop_duplicates(subset="play_id")

    df = standardize(df)

    # Keep only real scrimmage plays.
    df = df[(df["no_play"] == 0) & df["down"].between(1, 4)]
    df = df[~df["play_result"].isin(["KNEEL", "SPIKE"])]

    df[LABEL] = df.apply(_play_type, axis=1)
    df = df[df[LABEL].notna()].copy()

    df["success"] = compute_success(df)

    df = df.drop(columns=["clock", "no_play"])
    return df.sort_values(["season", "week", "sort_order"]).reset_index(drop=True)


def load_plays() -> pd.DataFrame:
    """Load and clean every BYU defense game."""
    return clean(load_raw())


def split(plays: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split by season: train 2024, validate 2025, test 2026."""
    return {name: plays[plays["season"] == season] for name, season in SEASON_SPLITS.items()}


if __name__ == "__main__":
    raw = load_raw()
    plays = clean(raw)
    print(f"{len(raw)} raw rows -> {len(plays)} clean plays ({len(raw) - len(plays)} dropped)\n")
    for name, part in split(plays).items():
        print(f"{name:5} {part['season'].iloc[0]}: {part['game_id'].nunique():2} games, {len(part)} plays")
    print("\nPlay types (share of plays):")
    shares = pd.crosstab(plays[LABEL], plays["season"], normalize="columns").reindex(PLAY_TYPES)
    print((shares * 100).round(1).to_string())
    print(f"\nSuccess rate by season: {plays.groupby('season')['success'].mean().round(3).to_dict()}")
