"""Read the raw Hub Pro CSV exports into one DataFrame.

This only reads and stacks the files. Cleaning (dropping comment columns,
penalties, post-snap fields) is step 4 and lives elsewhere.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# BYU defense games are named like 24_01_BYU_D_vs_Southern_Illinois.csv.
BYU_GAME_PATTERN = "2[0-9]_[0-9][0-9]_BYU_D_vs_*.csv"


def load_raw(raw_dir: Path = RAW_DIR, pattern: str = BYU_GAME_PATTERN) -> pd.DataFrame:
    """Stack every matching CSV export, one row per play.

    Values are kept as strings so nothing is silently converted.
    Adds `source_file` so each play can be traced back to its export.
    """
    files = sorted(raw_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} in {raw_dir}")

    frames = []
    for path in files:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        # Some Hub Pro headers have stray spaces, e.g. " pff_YARDSTOGOALLINE".
        df.columns = df.columns.str.strip()
        df["source_file"] = path.name
        frames.append(df)

    return pd.concat(frames, ignore_index=True)
