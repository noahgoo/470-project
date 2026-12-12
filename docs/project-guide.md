# 470 Project: Simple Guide

Last updated 2026-12-11.

## What the project is

Two models built from BYU defense play-by-play data.

1. **Part 1: Play-type predictor.** Before the snap, guess what the opponent's offense will run: inside run, outside run, dropback pass, play-action, RPO, screen or gadget.
    - It may use only what's known before the snap: down, distance, field position, score, clock, personnel and formation.
2. **Part 2: Defensive-call agent.** Given the situation and the Part 1 guess, suggest a defensive call.
    - It's scored by **success rate**: how often the call kept the offense from a successful play.

## The data

Two sources. Each row is one play.

**1. Hub Pro CSV exports:** 39 BYU defense games, 2,684 snaps. These have the staff's tags.

| Season | Games | Snaps | Used for |
|---|---|---|---|
| 2024 | 13 | 868 | Training |
| 2025 | 14 | 978 | Checking (validation) |
| 2026 | 12 | 838 | Final test, run once at the end |

- **PFF columns:** situation, personnel, formation and what happened on the play.
- **Staff columns:** `Play Code` (the Part 1 answer) plus `CALL`, `COVER` and `DEF Personnel` (BYU's defensive call).

**2. PFF API (added 2026-12-11):** play-by-play for every game with a P4 team, 2024–2026. That's 1,532 games and about 172,000 real plays by P4 offenses (2024: 58,758, 2025: 58,277, 2026: 55,100). Same PFF columns as Hub Pro, but no staff tags.

- **Where it all lives:** `data/raw/` (Hub Pro) and `data/raw/pff/` (API). Git ignores both, so data never gets committed.
- **Not using:** 2023 games and the scouting-notes call library.

More detail: [data-sources.md](data-sources.md).

## The steps

Steps 1–4 are done. Step 5 is in progress.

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
    - [x] **Bayes net (first version, BYU games only):** down + distance → play type → backset, clock state (+ formation, with an edge backset → formation). The CPTs are counts with add-1 smoothing. Run `uv run python -m playcall.bayes_net`.
        - Best on 2025: **47.1% accuracy, 1.437 log loss** (backset + clock), or **50.9% / 1.444** with the formation edge
        - Run vs. pass on 2025: baseline 63.2%, Bayes net 69.8%, and **71.9%** with the formation edge
        - Using all 11 inputs as independent children is worse than the baseline (1.833). Personnel, formation and backset overlap, so the net counts the same evidence several times and gets overconfident.
    - [x] **DBN (first version, BYU games only):** the same net for each play, plus a hidden "mode" that carries from play to play. Filter it forward through each game. Learn it with EM. Run `uv run python -m playcall.dbn`.
        - 2 modes on 2025 (avg of 5 seeds): **51.0% accuracy, 1.440 log loss, 71.6% run/pass**. That's a tie with the Bayes net; 3 modes is slightly worse.
        - The modes it learns are game-level, not in-game: "pass-heavy game" (52% pass) vs. "run-heavy game" (39%), and the mode almost never switches mid-game.
        - It's worse over the first 25 plays (still figuring out the opponent) and better after play 45 (1.314 vs. 1.339 log loss).
    - [x] **Play type for PFF API games:** those games have no staff Play Code, so `pff.py` builds the label from PFF's charting (run/pass, RPO, play-action, screen flags and the run concept). Run `uv run python -m playcall.pff`.
        - Matches the staff's label on **88.4%** of BYU plays, and run vs. pass on **98.3%**
        - Staff call a play RPO only when the QB threw. A handed-off RPO counts as an inside or outside run.
        - Most misses are inside vs. outside runs (power and outside zone are judgment calls) and screen vs. dropback
    - [x] **Train on all P4 games:** `load_pff_plays()` gives the same clean table for every P4 offense (58,758 plays in 2024 vs. 808 from BYU games). Run `uv run python -m playcall.p4`.
        - Scored on BYU's 2025 opponents (staff labels), training on all P4 instead of BYU games only:
            - Bayes net (formation edge): log loss **1.437 → 1.332**, accuracy 51.4% → 51.2%, run/pass 71.7% → **72.5%**
            - DBN, 2 modes: log loss **1.435 → 1.329**, accuracy 51.6% → **52.6%**, run/pass 72.5% (same)
            - Down + distance baseline: 1.511 → 1.489
    - [x] **Re-pick the Bayes net inputs on P4 data:** greedy search in `structure.py`. Train on P4 2024, pick on P4 2025 with BYU's games left out. Run `uv run python -m playcall.structure` (under a minute).
        - Each round tries every one-step change (add an input, add an edge between inputs, add a parent of play type) and keeps the best. It stops when nothing helps by 0.001.
        - Picked, in order: backset (given down), formation (given backset), clock (given down), score, field zone as a parent of play type, tempo, and one more edge
        - Picked net: play type ← down, distance, field zone. Children: backset ← down, formation ← backset, clock ← down + previous play, score ← previous play, tempo ← score. Add-1 smoothing was best.
        - On P4 2025: **52.7% accuracy, 1.308 log loss, 73.3% run/pass**, vs. 52.2% / 1.323 / 72.8% for the old formation-edge net. That gain is real (about 14 standard errors).
        - On BYU 2025: 51.2% / 1.330, a tie with the old net (1.332). The difference is far smaller than the noise on 898 plays.
        - The same net trained on BYU games only does badly (1.558). A richer net needs the bigger data.
        - DBN on the picked net, P4 2025: 52.9% / 1.305 / 73.5%, only slightly better than the Bayes net alone
    - [x] **Starting belief from the opponent's earlier games:** two ways, compared in `start_belief.py`. Run `uv run python -m playcall.start_belief` (about 2.5 min).
        - **Way 1, DBN mode carry-over** (`DBN(carry_over=True)`): each offense's season is one long sequence. A second transition table, learned by EM, carries the mode from the end of one game into the next.
            - Barely helps: 1.296 → 1.295 on the pick set (4 modes; 2, 3 and 6 modes are no better)
            - The modes EM learns are mostly in-game situations (32% and 65% pass, which reset each game). The two that carry over have nearly the same pass share (47% and 48%). A few shared modes can't describe 68 different offenses.
        - **Way 2, offense node** (`team.py`): the offense as a child of play type. P(offense | type) ∝ the offense's play mix ÷ the league mix. The mix is a Dirichlet posterior: the league mix worth 200 plays, plus the offense's earlier games this season, plus 0.1 × its plays from last season. Both settings were picked on the pick set.
            - Bayes net + offense node: **1.287** on the pick set (from 1.304), the best so far. It helps in every game of the season and at every point in a game.
            - Last season's plays help most in the offense's 1st game (1.294 → 1.285)
            - BYU 2025: 51.6% / 1.321 / 72.3% run/pass (Bayes net alone 51.2% / 1.330)
        - **Both together don't add up.** DBN + offense node scores 1.289–1.290, a bit worse than the Bayes net + offense node. The DBN's modes already soak up some team tendency, so adding the offense node counts it twice. The DBN does still help late in games (plays 46+: 1.157 vs. 1.168).
    - [x] **More pre-snap inputs from the PFF API:** jet/ghost motion, TE alignment and OL stance, added to `load_pff_plays()`. They're PFF-only, so the Hub Pro scripts skip structures that use them. Reran `structure.py` with all 14 inputs.
        - The search picked jet motion 3rd (after backset and formation) and used TE alignment as context for jet motion and clock. It never picked OL stance; formation and backset already cover it.
        - New net (`STRUCTURES["picked on P4, more inputs (structure.py)"]`): play type ← down, distance, field zone. Children: backset ← jet motion + down, formation ← backset, jet motion ← TE alignment, clock ← TE alignment, score ← previous play, tempo ← score.
        - Pick set: Bayes net **53.7% / 1.278 / 74.1% run/pass** (was 52.8% / 1.304 / 73.5%)
        - **+ offense node: 53.8% / 1.263 / 74.2%**, the best so far. DBN versions land at 1.266–1.271; the offense node still beats the DBN.
        - BYU 2025 (staff labels): Bayes net + offense node **54.2% / 1.288 / 73.9%** (was 51.6% / 1.321 / 72.3%)
    - Compare all 3 on accuracy and log loss
- [ ] **6. Build Part 2:** suggest a defensive call
    - For each situation, measure the success rate of each type of call
    - Recommend the best one and compare it to what BYU actually called
- [ ] **7. Final test on 2026,** run once at the end
- [ ] **8. Write up and present,** with opponent and call names anonymized

## Key findings so far

- **More data mostly improved the probabilities, not the top guess.** Training on all P4 offenses dropped log loss from about 1.44 to 1.33 on BYU 2025, but accuracy stayed around 51–53%.
- **The inputs overlap a lot.** Personnel, formation group, formation, backset and RB alignment mostly say the same thing. Treating them as independent makes the net overconfident. The fix is edges between inputs (formation given backset), not more inputs. Personnel and formation group never got picked; backset and formation already cover them.
- **The search needed a "child plus edge" move.** Formation alone repeats backset, so adding it as a plain child never helps; formation given backset does. Without that move, the first search missed formation and picked a worse net (1.342 vs. 1.304).
- **898 BYU plays can't tell close models apart.** One model's log loss on BYU 2025 is ±0.036, and the difference between two models is about ±0.009. Differences smaller than that are noise.
- **The DBN's hidden mode adds little on its own.** With P4 data its modes are mostly in-game situations (run-heavy and pass-heavy stretches), not team styles. Carrying the mode from game to game barely helps.
- **Knowing the opponent helps more than tracking the game.** An offense node learned from the opponent's earlier games (1.304 → 1.287) beats every DBN version (best 1.295). Even a few earlier games are enough to shift the play mix toward that team's tendencies.
- **7-type accuracy is capped by how the plays are designed.** The top guess is almost always dropback or inside run. Play-action, RPO and screen are built to look like a base play before the snap, so they're rarely the single most likely type (each is the top guess on only 2–3% of its own plays). The probabilities still carry the signal. Bayes net + offense node, P4 2025: the real type is in the top 2 guesses 72.9% of the time and the top 3 85.0%. It's well calibrated: when it says 65%, it's right 61%, slightly overconfident.
- **The API has pre-snap fields we haven't used yet, and some add signal beyond backset** (checked 2026-12-11, down + distance + backset + field, P4 2024 → pick set). Jet/ghost motion: 1.386 → 1.358, as much as formation adds. TE alignment: 1.375. OL stance, i.e. how many linemen are in a 3-point stance: 1.370. Personnel detail, defensive front, play clock and previous play type add little. QB identity on its own hurts (too many values).
- **More inputs helped once they were wired in with edges.** Jet motion adds about as much as formation. TE alignment helps only as context for other inputs. OL stance repeats formation and backset.
- **Overall progress on the pick set (P4 2025, log loss):** down + distance 1.491 → Bayes net 1.304 → + offense node 1.287 → + jet motion and TE alignment 1.263. Accuracy: 45.7% → 52.8% → 53.1% → 53.8%. Run/pass: 74.2%. Most of the gain is in better probabilities, not a better top guess.
- **The 2024 Hub Pro backset names don't match the API.** Only 75% agree (2025: 98%, 2026: 100%), with strong and weak flipped on many plays.

## Decisions made

- **Seasons:** 2024, 2025 and 2026. 2023 was dropped.
- **Split by season, not at random:** train on 2024, check on 2025, test on 2026. This tests the model on games it hasn't seen.
- **Part 1 uses pre-snap info only.** Anything known after the snap would be cheating.
- **Part 1 models:** a baseline, a Bayes net and a DBN, built by hand with pandas.
- **Rare play codes get folded in:** quick game and sprint-out count as dropback passes, draw and sneak as inside runs, and option as an outside run. Kneels and QB punts are dropped.
- **Success is computed by us:** at least 40% of the yards needed on 1st down, 60% on 2nd, and 100% on 3rd or 4th. A turnover is always a failure. PFF's own success column mixes two code systems, so it isn't used. About 44% of plays are successes.
- **No call library:** the scouting-notes call library isn't used for now.
- **Train on every P4 offense, not just BYU's opponents** (2026-12-11). That's 70x more plays. The P4 plays use the PFF-rule label, since they have no staff tags.
- **Inputs always come from the PFF API, BYU games included** (2026-12-11). Hub Pro is used only for the staff's play-type label, because the 2024 Hub Pro backset names don't match the API.
- **Make model choices on P4 2025 with BYU's games left out** (2026-12-11). That's about 56,500 plays, precise enough to separate close models, and it keeps the BYU validation games from steering the choices. BYU 2025 (staff labels) is still reported as the real target.
- **Main Bayes net:** the one picked on P4 data with the extra PFF inputs (`STRUCTURES["picked on P4, more inputs (structure.py)"]`, 2026-12-11). It's better than the earlier P4 pick on both the pick set (1.278 vs. 1.304) and BYU 2025 (1.295 vs. 1.330). The earlier picks stay in `STRUCTURES` so their numbers can be reproduced.
- **Main Part 1 model so far: Bayes net + offense node** (2026-12-11). The DBN is kept as the compared model the project plan calls for.
- **Starting belief = the offense node** (2026-12-11). Settings: the league mix worth 200 plays, last season at 0.1. It's the best and simplest. The DBN's mode carry-over stays in the code as a compared alternative.

## Still to decide

- [ ] **What counts as a "call" in Part 2?** BYU's call names changed in 2026, so most 2026 calls never appear in 2024–2025.
    - Option A (recommended): PFF's charting of the defense (coverage, rushers or blitz, personnel). It's charted the same way every year.
    - Option B: the staff's `COVER` × `DEF Personnel`.
- [ ] **Staff OK:** check that Hub Pro data can be used for a class project, and what can be shown.
- [ ] **2026 postseason:** add those games once they're played and tagged.
