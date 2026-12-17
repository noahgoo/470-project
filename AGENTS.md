# 470 Project

Class project on BYU defense play-by-play data from Hub Pro (Catapult) CSV exports.

- **Part 1:** predict the opponent's play type from pre-snap info. Compare a baseline, a Bayes net and a DBN, built by hand with pandas.
- **Part 2:** suggest a defensive call, scored by success rate.

Start with [docs/project-guide.md](docs/project-guide.md) for the plan and status. [docs/data-sources.md](docs/data-sources.md) has the column inventory.

## Commands

- `uv sync`: install dependencies (Python 3.14, pandas, scikit-learn, LightGBM). On macOS LightGBM also needs `brew install libomp`.
- `uv run python -m playcall.data.clean`: summary of the cleaned plays by season
- `uv run python -m playcall.experiments.<name>`: run one experiment (list in `experiments/__init__.py`)
- In code: `from playcall.data.clean import load_plays, split, PRESNAP_FEATURES, LABEL`; for P4 experiments, `from playcall.data.splits import load_splits`

## Layout

`src/playcall/`, the package:

- `data/`: loading and cleaning
    - `hub.py`: `load_raw()` reads and stacks the raw Hub Pro CSVs
    - `clean.py`: `load_plays()` returns one row per real scrimmage play, with clean column names. `split()` gives train/val/test by season. Also `LABEL`, `PLAY_TYPES`, `compute_success`.
    - `pff_download.py`: fetches PFF API play-by-play (see the data notes below)
    - `pff.py`: `load_pff_plays()` returns the same clean table as `load_plays()` for every P4 offense, with `play_type` built from PFF's post-snap charting (`play_type()`). Those charting fields are for the label only and are dropped on load. `with_staff_labels(pff_plays, hub_plays)`: BYU games with API inputs and staff labels. Use API inputs everywhere: the 2024 Hub Pro exports name backsets differently.
      Part 2's defensive calls come from PFF charting: `coverage`, `blitz`, `call` (coverage family × blitz, `pff.CALLS`), plus `def_package`, `def_personnel`, `pass_rushers`. They're post-snap: never Part 1 inputs.
    - `splits.py`: `load_splits()` gives `train` (P4 2024), `season` (2025 history for team and game features), `pick` (choices are made here) and `val` (BYU 2025, staff labels), plus `pick_loss()` and `report()`. Part 2: `part2_train` (plays with a call, 2022–2024) and `part2_check` (2025, BYU games left out, for honest grading).
- `features/`: model inputs
    - `buckets.py`: every pre-snap input as a category, and `RareGrouper`. Yards to go comes as `distance_bucket` (3 buckets) and finer `DISTANCE_SCHEMES` (`distance_9` is the main net's). Also `quarter` and `game_time`.
    - `game.py`: game-so-far inputs (the offense's earlier plays this game). `predict_proba` needs every earlier play of each game.
- `models/`: each has `fit(train)` and `predict_proba(plays)` (plays × 7 play types). No experiment code here.
    - Hand-built, compared in the project: `baseline.py`, `cpt.py`, `bayes_net.py` (`STRUCTURES`, `MAIN_STRUCTURE` = the main net, `needs_pff`), `structure.py` (greedy structure search), `dbn.py`, `team.py`
    - `team.py`: `TeamTendency`, the offense as a child of play type, learned from the offense's earlier games (the starting belief). `apply(probs, plays)` adds it to any model's predictions; `plays` must include each offense's season so far. `TeamTendency(**team.MAIN)` is the main setting (by backset > formation).
    - `dbn.py`: `DBN(carry_over=True)` chains each offense's season into one sequence, with `trans_game` between games. Its `predict_proba` also needs the whole season so far.
    - Part 2: `success.py`, `SuccessModel`: P(offense success | call, play type, situation), hand-built with a hierarchical prior. `success.MAIN` is the picked setting; `table(plays)` gives every call × play type. `outcome="explosive"` or `outcome="epa", adjust="difference"` models other outcomes (PFF plays have an `explosive` column).
    - Part 2: `recommend.py`, `CallRecommender(success)`: expected success of each call from Part 1's P(play type); recommends the lowest among calls used 30+ times in that situation. Pass `[(model, weight), ...]` to minimize a weighted sum. `CallRecommender(main_objective(splits.part2_train), max_share=MAX_SHARE)` is the main setting: success + 3 × explosive, learned on 2022–2024, no call on more than 25% of plays, plain Cover 0 excluded.
    - References, using libraries: `logreg.py` (scikit-learn), `gbt.py` (LightGBM's native API), `two_step.py` (built on logreg; lost to the flat model)
- `experiments/`: one script per question, each with a `__main__`. `byu_*` use BYU games only (Hub Pro); the rest use P4 data via `load_splits()`.
- `evaluate.py`: `score()`, `compare()`, `confusion()`, `per_play_log_loss()`

Notes:

- `data/raw/`: Hub Pro exports, one CSV per game (`24_01_BYU_D_vs_<Opponent>.csv`). Gitignored.
- `data/raw/pff/<season>/<game_id>.json.gz`: PFF API play-by-play for every game with a P4 team (today's 68 P4 programs), 2022–2026. `uv run python -m playcall.data.pff_download` fetches anything missing (`--seasons` to pick seasons). Gitignored. 2022–2023 are for Part 2 training only; Part 1 still trains on 2024.
    - PFF's limit is 100 reads/min per account, shared with everyone on it. The downloader paces itself to 1 request every 2 s and stops on a 429.
    - The API key comes from the `PFF_API_KEY` environment variable, or else Secret Manager (`PFF_API_KEY`, project `delivernil`), at run time. Never print it or write it to disk. In T3, get it with a `request_secret` file and pass `PFF_API_KEY="$(cat <file>)"` to the command.
    - No staff tags (`Play Code`, `CALL`, `COVER`) in PFF data; those exist only in the Hub Pro exports.
- 3 pre-snap inputs exist only in PFF API data: `jet_motion`, `te_alignment`, `ol_stance` (`pff.PFF_ONLY_FEATURES`). Hub Pro experiments skip structures that use them (`bayes_net.needs_pff`).
- Make model choices on P4 2025 (BYU games left out). BYU 2025 has only 898 plays (log loss ±0.036), too few to separate close models.
- In P4 data both offenses share a `game_id`; a game sequence is (`game_id`, `offense`).
- The baseline, Bayes net, DBN and offense node stay hand-built with pandas/numpy; only the reference models use libraries.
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
- Raw row order (`#`) isn't chronological. Sort by `pff_SORTORDER` (`sort_order`).
- `pff_OFFSUCCESS` mixes two code systems (T/F and 1G/2A/3R). Use the computed `success` column instead.
- `pff_PREVIOUSGAINLOSS` is blank after an incomplete pass (cleaned to 0) and holds kick yardage on a drive's first play (cleaned to NA).
- Play 7070839 appears twice in 26_01. `clean()` drops the copy.
