# 470 Project: Simple Guide

Last updated 2026-12-02.

## What the project is

Two models built from BYU defense play-by-play data.

1. **Part 1: Play-type predictor.** Before the snap, guess what the opponent's offense will run: inside run, outside run, dropback pass, play-action, RPO, screen or gadget.
    - It may use only what's known before the snap: down, distance, field position, score, clock, personnel and formation.
2. **Part 2: Defensive-call agent.** Given the situation and the Part 1 guess, suggest a defensive call.
    - It's scored by **success rate**: how often the call kept the offense from a successful play.

## The data

All of it comes from Hub Pro CSV exports: 39 BYU defense games and 2,684 snaps. Each row is one play.

| Season | Games | Snaps | Used for |
|---|---|---|---|
| 2024 | 13 | 868 | Training |
| 2025 | 14 | 978 | Checking (validation) |
| 2026 | 12 | 838 | Final test, run once at the end |

- **Where it lives:** `data/raw/` in the project folder. Git ignores it, so it never gets committed.
- **PFF columns:** situation, personnel, formation and what happened on the play.
- **Staff columns:** `Play Code` (the Part 1 answer) plus `CALL`, `COVER` and `DEF Personnel` (BYU's defensive call).
- **PFF API (added 2026-12-11):** play-by-play for every game with a P4 team, 2024–2026. That's 1,532 games and about 172,000 snaps by P4 offenses (2024: 58,825, 2025: 58,337, 2026: 55,156). Saved in `data/raw/pff/`. Same PFF columns as Hub Pro, but no staff tags.
- **Not using:** 2023 games and the scouting-notes call library.

More detail: [data-sources.md](data-sources.md).

## The steps

Steps 1–4 are done. Step 5 is next.

- [x] **1. Export the games** from Hub Pro (All fields, hidden columns on)
- [x] **2. Check the data:** every game is there, with no duplicates and the tags filled in
- [x] **3. Set up the project:** Python 3.14 + pandas, managed with `uv`. `load_raw()` reads every game into one table.
- [x] **4. Load and clean:** `load_plays()` gives one table of 2,486 real plays (train 809 / val 898 / test 779). Run `uv run python -m playcall.clean` for a summary.
    - Keeps only listed columns, so coach and player comments never load
    - Drops penalties that wiped out the play, 2-point tries, kneels, spikes and 1 duplicate
    - `PRESNAP_FEATURES` lists the only columns Part 1 may use
- [ ] **5. Build Part 1:** predict the play type with 3 models, trained on 2024 and checked on 2025
    - [x] **Scoring:** `evaluate.py` gives accuracy and log loss for all 7 play types, and for run vs. pass (RPO counts as run, gadget is skipped). Guessing evenly scores a log loss of 1.946 for 7 types and 0.693 for run/pass.
    - [x] **Baseline:** guess the most common play for that down and distance. This is the bar to beat. On 2025 it scores **44.2% accuracy and 1.510 log loss**. Run `uv run python -m playcall.baseline`.
    - [x] **Bayes net:** down + distance → play type → backset, clock state (+ formation, with an edge backset → formation). The CPTs are counts with add-1 smoothing. Run `uv run python -m playcall.bayes_net`.
        - Best on 2025: **47.1% accuracy, 1.437 log loss** (backset + clock), or **50.9% / 1.444** with the formation edge
        - Run vs. pass on 2025: baseline 63.2%, Bayes net 69.8%, and **71.9%** with the formation edge
        - Using all 11 inputs as independent children is worse than the baseline (1.833). Personnel, formation and backset overlap, so the net counts the same evidence several times and gets overconfident.
        - The inputs were picked on 2025, so the 2025 score is a bit optimistic. 2026 is the honest check.
    - [x] **DBN:** the same net for each play, plus a hidden "mode" that carries from play to play. Filter it forward through each game. Learn it with EM. Run `uv run python -m playcall.dbn`.
        - 2 modes on 2025 (avg of 5 seeds): **51.0% accuracy, 1.440 log loss, 71.6% run/pass**. That's a tie with the Bayes net; 3 modes is slightly worse.
        - The modes it learns are game-level, not in-game: "pass-heavy game" (52% pass) vs. "run-heavy game" (39%), and the mode almost never switches mid-game.
        - It's worse over the first 25 plays (still figuring out the opponent) and better after play 45 (1.314 vs. 1.339 log loss).
    - Compare all 3 on accuracy and log loss
- [ ] **6. Build Part 2:** suggest a defensive call
    - For each situation, measure the success rate of each type of call
    - Recommend the best one and compare it to what BYU actually called
- [ ] **7. Final test on 2026,** run once at the end
- [ ] **8. Write up and present,** with opponent and call names anonymized

## Decisions made

- **Seasons:** 2024, 2025 and 2026. 2023 was dropped.
- **Split by season, not at random:** train on 2024, check on 2025, test on 2026. This tests the model on games it hasn't seen.
- **Part 1 uses pre-snap info only.** Anything known after the snap would be cheating.
- **Part 1 models:** a baseline, a Bayes net and a DBN, built by hand with pandas.
- **Rare play codes get folded in:** quick game and sprint-out count as dropback passes, draw and sneak as inside runs, and option as an outside run. Kneels and QB punts are dropped.
- **Success is computed by us:** at least 40% of the yards needed on 1st down, 60% on 2nd, and 100% on 3rd or 4th. A turnover is always a failure. PFF's own success column mixes two code systems, so it isn't used. About 44% of plays are successes.
- **No call library:** the scouting-notes call library isn't used for now.

## Still to decide

- [ ] **What counts as a "call" in Part 2?** BYU's call names changed in 2026, so most 2026 calls never appear in 2024–2025.
    - Option A (recommended): PFF's charting of the defense (coverage, rushers or blitz, personnel). It's charted the same way every year.
    - Option B: the staff's `COVER` × `DEF Personnel`.
- [ ] **Staff OK:** check that Hub Pro data can be used for a class project, and what can be shown.
- [ ] **2026 postseason:** add those games once they're played and tagged.
