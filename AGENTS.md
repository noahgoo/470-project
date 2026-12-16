# 470 Project

Class project on BYU defense play-by-play data from Hub Pro (Catapult) CSV exports.

- **Part 1:** predict the opponent's play type from pre-snap info. Compare a baseline, a Bayes net and a DBN, built by hand with pandas.
- **Part 2:** suggest a defensive call, scored by success rate.

Start with [docs/project-guide.md](docs/project-guide.md) for the plan and status. [docs/data-sources.md](docs/data-sources.md) has the column inventory.

## Commands

- `uv sync`: install dependencies (Python 3.14, pandas, scikit-learn, LightGBM). On macOS LightGBM also needs `brew install libomp`.
- `uv run python -m playcall.clean`: summary of the cleaned plays by season
- In code: `from playcall.clean import load_plays, split, PRESNAP_FEATURES, LABEL`

## Layout

- `src/playcall/`: the package
    - `data.py`: `load_raw()` reads and stacks the raw CSVs
    - `clean.py`: `load_plays()` returns one row per real scrimmage play, with clean column names. `split()` gives train/val/test by season.
- `data/raw/`: Hub Pro exports, one CSV per game (`24_01_BYU_D_vs_<Opponent>.csv`). Gitignored.
- `data/raw/pff/<season>/<game_id>.json.gz`: PFF API play-by-play for every game with a P4 team, 2024–2026 (1,532 games). `uv run python -m playcall.pff_download` fetches anything missing. Gitignored.
    - PFF's limit is 100 reads/min per account, shared with everyone on it. The downloader paces itself to 1 request every 2 s and stops on a 429.
    - The API key comes from Secret Manager (`PFF_API_KEY`, project `delivernil`) at run time. Never print it or write it to disk.
    - No staff tags (`Play Code`, `CALL`, `COVER`) in PFF data; those exist only in the Hub Pro exports.
    - `pff.py`: `load_pff_plays()` returns the same clean table as `load_plays()` for every P4 offense, with `play_type` built from PFF's post-snap charting (`play_type()`). Those charting fields are for the label only and are dropped on load.
    - `with_staff_labels(pff_plays, hub_plays)`: BYU games with API inputs and staff labels. Use API inputs everywhere: the 2024 Hub Pro exports name backsets differently.
    - `p4.py`: trains on all P4 offenses' 2024 plays and scores on BYU 2025 (staff labels) and P4 2025 (PFF-rule labels).
    - `structure.py`: greedy Bayes net structure search. Picks on P4 2025 with BYU's games left out; the result is `STRUCTURES["picked on P4 (structure.py)"]` in `bayes_net.py`.
    - `team.py`: `TeamTendency`, the offense as a child of play type, learned from the offense's earlier games (the starting belief). `apply(probs, plays)` adds it to any model's predictions; `plays` must include each offense's season so far.
    - `dbn.py`: `DBN(carry_over=True)` chains each offense's season into one sequence, with `trans_game` between games. Its `predict_proba` also needs the whole season so far.
    - `start_belief.py`: compares the two starting beliefs.
    - `logreg.py`: multinomial logistic regression (scikit-learn), used as a reference for how close the Bayes net gets.
    - `gbt.py`: gradient-boosted trees (LightGBM's native API; its scikit-learn wrapper isn't used), the second reference model. `GBT(raw_numeric=RAW_NUMERIC)` adds the raw numbers behind the buckets.
    - The baseline, Bayes net, DBN and offense node stay hand-built with pandas/numpy; only the reference models use libraries.
    - `game.py`: game-so-far inputs for logistic regression (the offense's earlier plays this game). `LogReg(game=...)` uses them; `predict_proba` needs every earlier play of each game.
    - `two_step.py`: P(group) × P(type | group) with logistic regression. It lost to the flat 7-way model; kept as a reported result.
    - `team_situation.py`: picks the offense node's situation and prior strength. `TeamTendency(**team.MAIN)` is the main setting (team tendencies by backset > formation).
    - 3 pre-snap inputs exist only in PFF API data: `jet_motion`, `te_alignment`, `ol_stance` (`pff.PFF_ONLY_FEATURES`). Hub Pro scripts skip structures that use them (`bayes_net.needs_pff`).
    - Make model choices on P4 2025 (BYU games left out). BYU 2025 has only 898 plays (log loss ±0.036), too few to separate close models.
    - In P4 data both offenses share a `game_id`; a game sequence is (`game_id`, `offense`).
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
