# 470 Project

Class project on BYU defense play-by-play data from Hub Pro (Catapult) CSV exports.

- **Part 1:** predict the opponent's play type from pre-snap info. Compare a baseline, a Bayes net and a DBN, built by hand with pandas.
- **Part 2:** suggest a defensive call, scored by success rate.

Start with [docs/project-guide.md](docs/project-guide.md) for the plan and status. [docs/data-sources.md](docs/data-sources.md) has the column inventory.

## Commands

- `uv sync`: install dependencies (Python 3.14, pandas)
- `uv run python -c "from playcall.data import load_raw; print(load_raw().shape)"`: load every BYU game

## Layout

- `src/playcall/`: the package. `data.py` reads and stacks the raw CSVs.
- `data/raw/`: Hub Pro exports, one CSV per game (`24_01_BYU_D_vs_<Opponent>.csv`). Gitignored.
- `docs/`: the plan and data notes.

## Rules

- **Never commit data.** `data/raw/`, `*.csv` and `*.xlsx` are gitignored. Keep it that way.
- **Never paste BYU call names, game plans, coach or player evaluations, or athlete names** into code, docs or commits.
- **Drop the coach and player evaluation columns on load** (`* Comments`, `* Note`, `* GD`, `* Assignment` and the per-position player columns).
- **Part 1 may use only pre-snap columns.** Anything known after the snap is leakage.
- **Split by season:** train on 2024, validate on 2025, and test on 2026 only once, at the end.
- Ask before adding a dependency.

## Data quirks

- Some headers have stray spaces (` pff_YARDSTOGOALLINE`). `load_raw` strips them.
- About 50 Hub Pro column names repeat (`Formation`, `Hash`, …). Pandas keeps them as `Formation.1` and so on. None of the columns we use repeat.
- 4 plays have staff tags but no PFF data (blank `pff_GAMEID`): 3 in 25_01 and 1 in 25_14.
- Use `pff_OFFFORMATIONNAME` (at snap), not `pff_STARTINGOFFFORMATIONNAME`, which is nearly empty in 26_01.
- BYU's `CALL` names changed in 2026, and most don't match 2024–25.
