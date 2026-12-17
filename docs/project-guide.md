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

More detail: [data-sources.md](data-sources.md). What to learn to understand Part 1: [study-topics.md](study-topics.md).

## The steps

Steps 1–4 are done. Step 5 is in progress.

- [x] **1. Export the games** from Hub Pro (All fields, hidden columns on)
- [x] **2. Check the data:** every game is there, with no duplicates and the tags filled in
- [x] **3. Set up the project:** Python 3.14 + pandas, managed with `uv`. `load_raw()` reads every game into one table.
- [x] **4. Load and clean:** `load_plays()` gives one table of 2,486 real plays (train 809 / val 898 / test 779). Run `uv run python -m playcall.data.clean` for a summary.
    - Keeps only listed columns, so coach and player comments never load
    - Drops penalties that wiped out the play, 2-point tries, kneels, spikes and 1 duplicate
    - `PRESNAP_FEATURES` lists the only columns Part 1 may use
- [x] **5. Build Part 1:** predict the play type with 3 models, trained on 2024 and checked on 2025
    - [x] **Scoring:** `evaluate.py` gives accuracy and log loss for all 7 play types, and for run vs. pass (RPO counts as run, gadget is skipped). Guessing evenly scores a log loss of 1.946 for 7 types and 0.693 for run/pass.
    - [x] **Baseline:** guess the most common play for that down and distance. This is the bar to beat. On 2025 it scores **44.2% accuracy and 1.510 log loss**. Run `uv run python -m playcall.experiments.byu_baseline`.
    - [x] **Bayes net (first version, BYU games only):** down + distance → play type → backset, clock state (+ formation, with an edge backset → formation). The CPTs are counts with add-1 smoothing. Run `uv run python -m playcall.experiments.byu_bayes_net`.
        - Best on 2025: **47.1% accuracy, 1.437 log loss** (backset + clock), or **50.9% / 1.444** with the formation edge
        - Run vs. pass on 2025: baseline 63.2%, Bayes net 69.8%, and **71.9%** with the formation edge
        - Using all 11 inputs as independent children is worse than the baseline (1.833). Personnel, formation and backset overlap, so the net counts the same evidence several times and gets overconfident.
    - [x] **DBN (first version, BYU games only):** the same net for each play, plus a hidden "mode" that carries from play to play. Filter it forward through each game. Learn it with EM. Run `uv run python -m playcall.experiments.byu_dbn`.
        - 2 modes on 2025 (avg of 5 seeds): **51.0% accuracy, 1.440 log loss, 71.6% run/pass**. That's a tie with the Bayes net; 3 modes is slightly worse.
        - The modes it learns are game-level, not in-game: "pass-heavy game" (52% pass) vs. "run-heavy game" (39%), and the mode almost never switches mid-game.
        - It's worse over the first 25 plays (still figuring out the opponent) and better after play 45 (1.314 vs. 1.339 log loss).
    - [x] **Play type for PFF API games:** those games have no staff Play Code, so `pff.py` builds the label from PFF's charting (run/pass, RPO, play-action, screen flags and the run concept). Run `uv run python -m playcall.data.pff`.
        - Matches the staff's label on **88.4%** of BYU plays, and run vs. pass on **98.3%**
        - Staff call a play RPO only when the QB threw. A handed-off RPO counts as an inside or outside run.
        - Most misses are inside vs. outside runs (power and outside zone are judgment calls) and screen vs. dropback
    - [x] **Train on all P4 games:** `load_pff_plays()` gives the same clean table for every P4 offense (58,758 plays in 2024 vs. 808 from BYU games). Run `uv run python -m playcall.experiments.p4_training`.
        - Scored on BYU's 2025 opponents (staff labels), training on all P4 instead of BYU games only:
            - Bayes net (formation edge): log loss **1.437 → 1.332**, accuracy 51.4% → 51.2%, run/pass 71.7% → **72.5%**
            - DBN, 2 modes: log loss **1.435 → 1.329**, accuracy 51.6% → **52.6%**, run/pass 72.5% (same)
            - Down + distance baseline: 1.511 → 1.489
    - [x] **Re-pick the Bayes net inputs on P4 data:** greedy search in `structure.py`. Train on P4 2024, pick on P4 2025 with BYU's games left out. Run `uv run python -m playcall.experiments.structure_search` (under a minute).
        - Each round tries every one-step change (add an input, add an edge between inputs, add a parent of play type) and keeps the best. It stops when nothing helps by 0.001.
        - Picked, in order: backset (given down), formation (given backset), clock (given down), score, field zone as a parent of play type, tempo, and one more edge
        - Picked net: play type ← down, distance, field zone. Children: backset ← down, formation ← backset, clock ← down + previous play, score ← previous play, tempo ← score. Add-1 smoothing was best.
        - On P4 2025: **52.7% accuracy, 1.308 log loss, 73.3% run/pass**, vs. 52.2% / 1.323 / 72.8% for the old formation-edge net. That gain is real (about 14 standard errors).
        - On BYU 2025: 51.2% / 1.330, a tie with the old net (1.332). The difference is far smaller than the noise on 898 plays.
        - The same net trained on BYU games only does badly (1.558). A richer net needs the bigger data.
        - DBN on the picked net, P4 2025: 52.9% / 1.305 / 73.5%, only slightly better than the Bayes net alone
    - [x] **Starting belief from the opponent's earlier games:** two ways, compared in `start_belief.py`. Run `uv run python -m playcall.experiments.start_belief` (about 2.5 min).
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
    - [x] **Team tendencies by situation:** the offense node now learns each team's mix within a situation S, not just overall (`TeamTendency(situation=...)` in `team.py`). Run `uv run python -m playcall.experiments.team_situation` (under a minute).
        - The node's factor becomes the team's mix in S ÷ the league's mix in S
        - **Hierarchical prior:** each level is pulled toward the level above, worth s2 plays: team overall → team × backset → team × backset × formation. A look the team has rarely shown falls back to its overall tilt.
        - Which situation matters? **The offensive look, not down and distance.** Backset alone: 1.263 → 1.249. Backset + formation: 1.241. Down, distance, field zone and score each help by less than 0.002.
        - Nested (backset > formation, s2 = 50) is slightly better than flat (1.239 vs. 1.241). A third column (jet motion or personnel) adds only about 0.001.
        - Pick set: **54.7% / 1.239 / 74.7% run/pass** (overall offense node: 53.8% / 1.263 / 74.2%)
        - BYU 2025: **53.9% / 1.276 / 74.6%**. The flat version gets 55.1% / 1.277 / 74.1%; the accuracy gap is noise on 898 plays.
    - [x] **Logistic regression as a reference** (`logreg.py`). First hand-coded in numpy, now scikit-learn's `LogisticRegression` (2026-12-16): same objective, same results to 4 decimals (pick set 1.2735 / 1.2298 / 1.2208 for plain / + team / + team + game), and a fit takes 2–3 s instead of about 15. Run `uv run python -m playcall.experiments.logreg_reference` (under a minute).
        - Multinomial (softmax) regression on one-hots of the same 14 inputs, plus down × distance × field zone. Optionally, the offense node's 7 log-factors as numeric team features. L2 regularization (1e-4, picked on the pick set), fit with full-batch Adam.
        - It's *discriminative*: it learns P(type | inputs) directly, so overlapping inputs share weight in the fit instead of needing edges
        - Without team info: 53.5% / 1.274 / 74.1% on the pick set, vs. the Bayes net's 53.7% / 1.278 / 74.1%. **A tie.**
        - With team features: **54.8% / 1.230 / 74.9%** on the pick set, vs. 54.7% / 1.239 / 74.7% for Bayes net + offense node. BYU 2025: 54.2% / 1.272 / 75.0% vs. 53.9% / 1.276 / 74.6%.
        - Its small edge with team features comes from fitting per-type weights jointly (e.g. a team's inside-run tendency counts against outside run). It doesn't come from simply re-weighting the team factor: scaling the factor in the Bayes net changes log loss by under 0.001.
    - [x] **Game-so-far inputs for logistic regression** (`game.py`, `LogReg(game=...)`). Run `uv run python -m playcall.experiments.game_so_far` (about a minute).
        - From the offense's earlier plays in this game: previous play type, whether it succeeded, play number in the drive (1, 2, 3, 4+), the first 15 plays vs. the rest, and the game's play mix so far (7 log-factors shrunk toward the league mix, like the offense node's). The PFF loader now reads `drive_id` and `drive_play` for this.
        - **It helps.** Pick set: **55.0% / 1.221 / 75.1%** (LR + team features: 54.8% / 1.230 / 74.9%). The paired difference is −0.008 ± 0.0007, so it's real. BYU 2025: 54.1% / **1.261** / 76.2% (was 54.2% / 1.272 / 75.0%).
        - Almost all of the gain is the game's play mix. The 5 categorical inputs together add only 0.0004. The last two play types together (`prev2_type`, about 50 values) overfit, so they're left out (1.2219 → 1.2208 without them).
        - Prior strength: 25 to 100 plays all score within 0.0006; 100 is used. L2 1e-3 was worse than 1e-4 everywhere.
    - [x] **Two-step prediction** (`two_step.py`): P(type) = P(group) × P(type | group), with a logistic regression for each step (team features on). Run `uv run python -m playcall.experiments.two_step_vs_flat` (about 1 min).
        - Three groupings: run / pass (RPO with the runs), RPO with the passes, and "run action" (runs, RPO and play-action vs. dropback and screen). Gadget is its own group.
        - **It doesn't help.** Pick set: flat 54.8% / 1.230 / 74.9%; two-step 54.4–54.8% / 1.233–1.238 / 74.2–74.8%. Even run/pass accuracy is lower. BYU 2025 is a tie within noise (1.272 flat vs. 1.273–1.275).
        - By play type, two-step gains a little on outside run and screen and loses on dropback and inside run, the common types.
        - Why: the flat softmax already shares one set of inputs across all 7 types. Splitting it into 3 fits gives step 2 fewer plays to learn from and gains nothing the flat model couldn't already express.
    - [x] **Gradient-boosted trees as a second reference** (`gbt.py`, LightGBM). Run `uv run python -m playcall.experiments.gbt_reference` (about 5 min).
        - Sums hundreds of small trees, each fit to the current errors, so it finds combinations of inputs on its own. Same inputs as logistic regression (categories split natively), plus team and game-so-far features. The number of trees comes from early stopping on 20% of the 2024 games; tree size was picked on the pick set (15 leaves, at least 200 plays per leaf; bigger trees overfit).
        - **Bug fixed 2026-12-16:** the first runs left out down and yards to go. Logistic regression adds them itself; `GBT` took `PFF_INPUTS` as-is, which doesn't include them. The first results ("trees only tie logistic regression", "exact distance carries most of the raw-number gain") were wrong. Numbers below are after the fix (3 distance buckets, as logistic regression here).
        - **Same inputs: trees beat logistic regression.** No team info: 1.244 vs. 1.273. With team and game-so-far features: **55.7% / 1.201 / 76.0%** vs. 55.0% / 1.221 / 75.1%, −0.020 ± 0.0012. BYU 2025: 55.8% / 1.232 / 76.2%. Trees find combinations of inputs the linear models miss.
        - **The raw numbers behind the buckets add a bit more** (distance, yards to goal, score, quarter, clock, previous gain, timeouts): **56.2% / 1.188 / 76.4%**. BYU 2025: 55.6% / 1.217 / 76.8%. Exact distance is the biggest piece (dropping it costs 0.006), then quarter (0.003), yards to goal (0.003) and timeouts (0.002).
        - Averaging with logistic regression no longer helps (1.192 vs. 1.188 for the trees alone).
    - [x] **Finer distance buckets in the Bayes net** (`features/buckets.py` `DISTANCE_SCHEMES`). Run `uv run python -m playcall.experiments.distance_buckets` (under a minute).
        - Yards to go was 3 buckets (1–3, 4–7, 8+), a parent of play type. Tried 6, 9 and 12 buckets, each keeping 10 on its own (1st and 10). Finer buckets mean fewer plays per table cell, so smoothing was swept too.
        - **9 buckets (1, 2, 3, 4–5, 6–7, 8–9, 10, 11–15, 16+) with smoothing 2 is best:** Bayes net 1.278 → **1.272** on the pick set. 12 buckets ties it; 6 is close (1.273).
        - With the offense node by look: **55.0% / 1.233 / 75.2%** on the pick set (was 54.7% / 1.239 / 74.7%), −0.006 ± 0.0007. BYU 2025: **54.7% / 1.259 / 76.7%** (was 53.9% / 1.276 / 74.6%).
        - The gain is on 3rd down (−0.019) and 4th down (−0.068), where 3rd and 1 vs. 3rd and 3 matters. 1st down gets slightly worse (+0.002).
        - Logistic regression gains the same with the same buckets (1.221 → 1.215). Trees given the exact distance on top of buckets gain another 0.006, so the buckets still leave a little on the table.
    - [x] **Game time in the Bayes net** (`quarter` and `game_time` in `features/buckets.py`). Run `uv run python -m playcall.experiments.game_time` (under a minute).
        - New inputs: quarter (1–4, OT) and game time (Q1, Q2, last 2:00 of the half, Q3, Q4, last 5:00, OT). The net already had PFF's two-minute / four-minute flags (`clock_state`).
        - Greedy search from the 9-bucket net, with only moves that use a new input. It kept one: **quarter as a child of play type and score state**, so the net learns things like "trailing in the 4th → pass". Nothing else helped by 0.001.
        - Bayes net 1.272 → 1.269. With the offense node by look: **55.0% / 1.230 / 75.1%** on the pick set, −0.003 ± 0.0006. BYU 2025: 54.5% / **1.246** / 76.7%.
    - [x] **Compare every model** (`experiments/final_table.py`, about 1.5 min). Same splits for all: trained on P4 2024; pick set = P4 2025 with BYU's games left out (56,553 plays, PFF-rule labels); BYU 2025 = 898 plays, staff labels. "vs main" = pick-set log loss minus the main model's, ± paired standard error.

        | Group | Model | Pick acc | Pick log loss | Pick run/pass | vs main | BYU acc | BYU log loss | BYU run/pass |
        |---|---|---|---|---|---|---|---|---|
        | Baselines | Prior only (league mix) | 34.2% | 1.594 | 53.1% | +0.364 | 31.2% | 1.571 | 47.2% |
        | | Down + distance | 45.7% | 1.491 | 65.4% | +0.261 | 44.2% | 1.489 | 63.2% |
        | Bayes net | First net (picked on BYU games) | 52.4% | 1.319 | 73.0% | +0.089 | 51.2% | 1.332 | 72.5% |
        | | Picked on P4 data | 52.8% | 1.304 | 73.5% | +0.074 | 51.2% | 1.330 | 72.0% |
        | | + jet motion, TE alignment | 53.7% | 1.278 | 74.1% | +0.048 | 53.1% | 1.295 | 73.8% |
        | | + 9 distance buckets | 54.0% | 1.272 | 74.6% | +0.042 | 53.2% | 1.280 | 74.6% |
        | | + quarter (main net) | 53.9% | 1.269 | 74.7% | +0.039 | 54.0% | 1.268 | 75.7% |
        | | Main net + offense node (overall) | 54.2% | 1.253 | 74.8% | +0.023 | 54.6% | 1.260 | 75.3% |
        | | **Main net + offense node by look (main model)** | **55.0%** | **1.230** | **75.1%** | — | **54.5%** | **1.246** | **76.7%** |
        | DBN | DBN, 4 hidden modes (main net) | 54.3% | 1.267 | 74.7% | +0.037 | 53.4% | 1.275 | 73.8% |
        | | DBN + offense node by look | 54.8% | 1.240 | 75.1% | +0.010 | 54.7% | 1.261 | 76.0% |
        | Logistic regression | Logistic regression | 53.8% | 1.265 | 74.5% | +0.035 | 54.3% | 1.280 | 75.4% |
        | | + team features | 55.1% | 1.222 | 75.2% | −0.008 | 55.5% | 1.253 | 75.2% |
        | | + team + game so far | 55.4% | 1.213 | 75.5% | −0.017 | 54.8% | 1.246 | 75.9% |
        | | Two-step (run/pass, then type) | 54.8% | 1.230 | 74.6% | −0.000 | 55.9% | 1.257 | 75.4% |
        | Gradient-boosted trees | GBT + team + game so far | 56.0% | 1.193 | 76.3% | −0.037 | 55.8% | 1.226 | 77.0% |
        | | + raw numbers (exact distance, clock, ...) | 56.2% | 1.188 | 76.4% | −0.042 | 56.5% | 1.220 | 76.6% |
        | | Average of LR and GBT | 56.1% | 1.190 | 76.3% | −0.040 | 55.1% | 1.222 | 76.8% |

        - Paired standard errors on "vs main" are 0.001–0.004. Logistic regression and the trees get the same information as the main Bayes net (9 distance buckets, quarter); only they also get the game-so-far inputs.
        - **The project's three:** baseline 1.491 → DBN + offense node 1.240 → Bayes net + offense node 1.230. The hand-built Bayes net is the best of the three. Logistic regression with team features ties it (1.222 vs. 1.230); gradient-boosted trees beat it by 0.037.
- [ ] **6. Build Part 2:** suggest a defensive call, scored by the offense's success rate with a penalty for explosive plays (lower is better for the defense)
    - **What a call is** (Option A, decided 2026-12-16): PFF's charting of the defense, the same in every P4 game. A call = **coverage family × pressure**:
        - Coverage, from `pass_coverage_basic`: Cover 0, Cover 1, Cover 2, Cover 2 man, Cover 3 (with seam / cloud variants), Cover 4, Cover 6, red zone / goal line, other (bracket, prevent, ...)
        - Pressure, from `blitz_dog`: blitz (or run blitz) or not
        - That's about 18 calls. Charted on every play, runs included (2024: 100% filled).
        - Defensive package (base / nickel / dime / heavy, `def_package`) is part of the situation, not the call: it's set by substitution before the call, so a recommendation says "with nickel on the field, call Cover 3, no blitz".
        - These are post-snap charting fields. They're fine for Part 2 (the call is the defense's own choice), but never Part 1 inputs.
    - **Plan:**
        - [x] **a. Load the calls:** `load_pff_plays()` now has `coverage`, `blitz`, `call`, `def_package`, `def_personnel` and `pass_rushers` (Part 2 only; `pff.DEFENSE_COLUMNS`, `pff.CALLS`). Run `uv run python -m playcall.experiments.part2_calls`.
            - 2024, every game with a P4 team: 68,448 plays with a call. Offense success rate 46.9%. Most used: Cover 3 (19%), Cover 4 (19%), Cover 1 (12%), Cover 3 + blitz (11%), Cover 1 + blitz (9%). Blitz on about a third of plays.
            - **The best call does depend on the play type**, so Part 1 can matter. Against dropbacks the best common call is Cover 1 (37.7% success vs. 45–48% for Cover 3 / 4 / 6); against outside runs it's Cover 0 + blitz (41.4%); against inside runs, Cover 1 + blitz (47.3%). Between the best and worst call, the offense's success rate differs by 9–19 points for every type except gadget.
            - **These raw rates are mixed up with the situation.** Red zone coverage looks great against passes (33–36%) and awful against runs (56–57%), because a short field squeezes passes and runs need fewer yards. Cover 2 man is used on obvious passing downs. So the success model (step b) must condition on down, distance and field position.
            - BYU's 2025 defense uses more Cover 1 than everyone else (18% vs. 10%, 28% vs. 19% with blitz) and less Cover 2 (4% vs. 9%).
        - [x] **b. Success model** (`models/success.py`, `SuccessModel(**success.MAIN)`). Run `uv run python -m playcall.experiments.part2_success` (under a minute).
            - Hand-built by counting, each level shrunk toward the one above: situation → play type in that situation → call vs. play type, **adjusted for situation** (successes ÷ the successes the situation and play type predict) → call × type × situation.
            - Situation = down × 6 distance buckets × field zone (better than 3 buckets: 0.6579 vs. 0.6615). Prior strengths picked on 2025 with BYU's games left out.
            - Log loss on success (pick set; uniform guess 0.693): overall rate 0.6915 → situation 0.6607 → + play type 0.6586 → **+ call 0.6573** (−0.0013 ± 0.0002 over play type alone). BYU 2025: 0.6871 → 0.6479 → 0.6454 → 0.6422.
            - **Situation explains most of success; play type and call each add a little, and both are real.** The call's effect is small next to down and distance, as expected.
            - Logistic regression on the same information (scikit-learn) is slightly worse: 0.6578.
            - Well calibrated: predicted 22.5% → actual 21.1%, 47.6% → 48.1%, 76.9% → 76.4%.
            - The call × type × situation level adds nothing (any prior strength past 1000 scores the same): **a call's effect on a play type is about the same in every situation.**
            - Call effects after adjusting for situation (offense success vs. expected; negative = the call works better):
                - **Cover 1** is best against passes: −11% vs. dropback, −14% vs. play-action. With a blitz it's also good against runs (−7% inside, −4% outside).
                - **Cover 0 + blitz** is best against runs: −9% inside, −12% outside, and −9% vs. play-action.
                - **Cover 2** is the worst against almost everything: +10% vs. dropback, +11% vs. inside run. Only screens do worse against it.
                - Cover 3 / 4 / 6 are about average: a few % worse vs. passes, about even vs. runs. Red zone coverage and "other" (bracket, prevent) are −9% vs. dropback.
            - **Caveat:** these are associations. Defenses with better cornerbacks may play more Cover 1, and weaker offenses may draw more blitzes. The model adjusts for situation and play type, not for team quality.
        - [x] **c. Recommend** (`models/recommend.py`, `CallRecommender`). Run `uv run python -m playcall.experiments.part2_recommend` (under a minute).
            - For each call, the expected objective = Σ over play types of P(type | pre-snap) × (P(success | call, type, situation) + 3 × P(explosive | call, type, situation)). Recommend the lowest among allowed calls: used 30+ times in that situation in 2024 (so no red zone coverage at midfield), and not "other" (bracket, prevent).
            - **Main objective: success + 3 × explosive** (`recommend.main_objective()`, decided 2026-12-16; see "Other objectives" below for why). Explosive = a pass of 16+ or another play of 12+ yards.
            - **The outcome models learn from 2022–2024** (`splits.part2_train`, 210,809 plays; decided 2026-12-16, see "More seasons" below). Part 1 still trains on 2024.
            - **No call is recommended on more than 25% of plays** (`recommend.MAX_SHARE`; decided 2026-12-16, see "Cap" below). Without it, Cover 0 + blitz was 50% of the picks.
            - Scored by the models' predicted success and explosive rates for the recommended call against the play type the offense actually ran, next to the defense's real call. P4 2025, BYU games left out, 55,905 plays (points; negative = better for the defense). Plain Cover 0 is never recommended:

                | How the call is chosen | Success | Explosive | Objective (success + 3 × explosive) | Observed when matched: success / explosive |
                |---|---|---|---|---|
                | The defense's real calls (predicted 47.5% / 12.5%) | — | — | — | — |
                | One call everywhere (Cover 0 + blitz, no cap) | −4.7 | +0.5 | −3.1 | −6.2 ± 1.0 / +0.7 ± 0.5 |
                | Down + distance (no Part 1) | −1.8 | −0.6 | −3.5 | −0.9 ± 0.7 / −1.1 ± 0.5 |
                | **Bayes net (Part 1 main)** | **−2.5** | **−0.5** | **−4.1** | −2.4 ± 0.7 / **−1.1 ± 0.4** |
                | Trees (best Part 1 reference) | −2.5 | −0.5 | −4.1 | −2.4 ± 0.7 / −1.3 ± 0.4 |
                | Actual play type known (upper bound) | −3.8 | −0.9 | −6.4 | −4.3 ± 0.7 / −1.8 ± 0.4 |

            - **The observed data agree on both measures, as an association:** when the real call matched the Bayes net's pick, the offense's success rate was 2.4 ± 0.7 points lower and explosive plays 1.1 ± 0.4 points lower than in the same situations when it didn't. BYU 2025 (897 plays) is too small to tell.
            - The trees match the Bayes net (−4.1) and pick the same call 78% of the time; down + distance picks the same call 55% of the time.
            - **Recommended mix (Bayes net):** Cover 0 + blitz 25%, Cover 4 22%, Cover 6 + blitz 13%, Cover 1 12%, red zone 10%, Cover 4 + blitz 7%, Cover 1 + blitz 5%, Cover 2 man 4%. Real: Cover 3 20%, Cover 4 16%, Cover 3 + blitz 13%, Cover 1 10%, Cover 2 9%, Cover 1 + blitz 8%, Cover 0 + blitz 5%.
            - With success rate alone as the objective (2024 training), the picks were 97% man coverage, and in the real data those calls went with 1.2 ± 0.5 points more explosive plays.
            - **Not explained by team quality:** adjusting the call effects for each defense's overall success allowed barely changes them (Cover 1 vs. dropback −11% → −9%), and how much man coverage a defense plays isn't related to how good it is (correlation −0.01 across 70 defenses).
            - **But the metric matters** (`part2_metrics.py`). On EPA and explosive plays, blitzes look worse than on success rate: Cover 0 + blitz vs. passes is −2.4 points of success but even on EPA, with +1.3 points more explosive passes; Cover 1 + blitz gives up +1.9 points more explosive plays against runs and passes. **Cover 1 without a blitz is good on all three against passes** (−4.3 success, −0.055 EPA, no more explosives). Cover 2 is bad on all three.
            - Limits: always calling the "best" call would be predictable, and offenses would adjust; the model has no game theory. And it's a model's prediction, not an observed result.
            - **Other objectives** (`part2_objectives.py`, under a minute). Same model shape for two more outcomes: explosive plays (pass 16+, other 12+ yards; `explosive` column) and EPA (`SuccessModel(outcome="epa", adjust="difference")`, an additive call shift since EPA can be negative). The recommender minimizes a weighted sum: success + λ × explosive, or EPA alone.
                - Does the call help predict each outcome on 2025? Success: yes (log loss 0.6622 → 0.6606). Explosive: yes (0.3652 → 0.3647). EPA: barely, and only with 10x stronger shrinkage (squared error −0.0007 ± 0.0004); with the success model's shrinkage it made EPA predictions worse. EPA is too noisy per play to learn call effects well.
                - Model-predicted change vs. the real calls, Bayes net's P(play type), P4 2025 (success and explosive in points, EPA per play):

                    | Objective | Success | Explosive | EPA | Observed when matched: success / explosive / EPA |
                    |---|---|---|---|---|
                    | Success rate | −4.0 | +0.4 | −0.030 | −4.4 ± 0.8 / **+1.2 ± 0.5** / −0.03 ± 0.03 |
                    | Success + explosive × 1 | −3.9 | +0.3 | −0.028 | −4.4 ± 0.7 / +0.9 ± 0.5 / −0.01 ± 0.03 |
                    | **Success + explosive × 3** | −3.0 | **−0.2** | −0.021 | −2.4 ± 0.7 / +0.2 ± 0.4 / +0.02 ± 0.02 |
                    | Expected points | −3.4 | +0.4 | −0.038 | −3.2 ± 0.7 / **+1.7 ± 0.5** / +0.01 ± 0.02 |

                - **Lowering success costs explosive plays.** Success-only picks (mostly man and blitz) go with 1.2 points more explosive plays in the real data. Only the × 3 penalty brings explosives down, and it gives up 1 point of success to do it.
                - **No objective's picks go with lower EPA in the real data** (all within ±0.03 of zero). The EPA objective doesn't beat the others even on EPA. Fewer successes but more big plays roughly cancel out in expected points.
                - **Part 1 matters more with the explosive penalty** (by the models' own prediction, with plain Cover 0 still allowed; the honest check in step d doesn't confirm Part 1's part): with × 3, the Bayes net beats down + distance by 0.6 points of success and 0.009 EPA, vs. 0.3 points and 0.004 with success only. Balancing two outcomes depends more on whether a run or a pass is coming.
                - **The × 3 penalty spreads the calls out:** Cover 0 + blitz 25%, Cover 1 23%, Cover 0 21%, Cover 3 11%, Cover 1 + blitz 10%, red zone 6%. Success-only is 97% man coverage; EPA-only is 55% Cover 1 + blitz.
        - [x] **d. Evaluate on 2025** (`experiments/part2_evaluate.py`, under a minute). Success-model log loss and calibration are in step b; matched vs. not in step c. Main setting: outcome models learned from 2022–2024, plain Cover 0 never recommended, no call on more than 25% of plays.
            - **The explosive-play model is calibrated:** predicted 2.1% → actual 1.9%, 13.4% → 13.5%, 24.5% → 23.5%.
            - **The exact call is unstable; blitz vs. not is stable.** Refit the outcome models on resampled 2022–2024 games (10 bootstraps): the recommended call stays the same on 58% of plays (46–73%), man vs. zone on 74%, blitz vs. not on 86%.
            - **The predicted gains are inflated by picking the best estimate** (the optimizer's curse). Scored by the models that chose the calls, the Bayes net's picks gain 4.1 objective points per play over the real calls; scored by outcome models fit on 2025 (independent estimates), **2.1 ± 0.02**. The noisier bootstrap refits claim 4.8.
                - By recommended call, training-model vs. 2025-model gain: **Cover 0 + blitz 4.9 → 4.6 and Cover 1 3.6 → 3.9 hold up**, red zone 6.3 → 2.7 and Cover 1 + blitz 3.7 → 1.7 partly; **Cover 4 3.1 → 0.5, Cover 6 + blitz 3.7 → 0.4, Cover 4 + blitz 3.2 → 0.3 and Cover 2 man 3.8 → −1.2 don't.** With Cover 0 + blitz capped, the calls that fill the rest are about as good as what defenses already call.
            - **Part 1 clearly helps on the honest grade:** the Bayes net's picks gain 2.12, down + distance's 1.60 (**+0.53 ± 0.01**), and picks made knowing the actual play type 3.30 (+1.70). So the Bayes net gets about 31% of what a perfect Part 1 could add. With the cap, the strong calls are rationed, and Part 1 decides where to spend them: Cover 0 + blitz goes mostly to likely runs.
            - **BYU vs. other defenses** (training models, 69 defenses with 300+ plays in 2025): BYU's average gap to the recommendation is 3.88 points per play, closer than 64% of defenses (median 4.06, range 3.10–5.04). BYU's call matched the recommendation on 10.1% of plays (median 10.2%).
            - **Where BYU differs most** (PFF charting terms; summed predicted gap over BYU's 897 plays; the cap applies across BYU's plays):
                - Likely runs (Part 1's P(pass) under 30%, 298 plays, 4.8 per play): BYU's most common call is Cover 1 (23%), the recommendation Cover 0 + blitz (54%). Cover 0 + blitz held up on 2025.
                - Likely passes (P(pass) 70%+, 272 plays, 3.7 per play): BYU's most common call is Cover 4 (15%), the recommendation Cover 1 (41%). Cover 1 held up too.
                - Biggest swaps: Cover 3 → Cover 0 + blitz (53 plays, 6.2 per play), Cover 1 → Cover 0 + blitz (38, 6.5), Cover 4 → Cover 0 + blitz (36, 4.8). Swaps to Cover 4 or Cover 6 + blitz carry the caveat above.
            - Caveats: model-based, the call effects are associations (step b), and the BYU sample is small.
        - [x] **Rare calls** (`experiments/part2_rare_calls.py`, under a minute). Can rarely used calls like plain Cover 0 be stopped from winning on lucky estimates?
            - **Bug fixed:** in a situation where no call had been used 30+ times (1.7% of plays, e.g. 4th & long in the red zone), every call was ruled out and plain Cover 0, the first in the list, won by default. Now such situations allow their most used calls. That alone moves plain Cover 0 from 21% to 19% of the picks; honest gain 2.30 → 2.32.
            - **Making rare calls work harder doesn't help.** A higher use minimum (100–400) or stronger shrinkage of call effects (k_ratio 300–3000) all lower the honest gain (e.g. k_ratio 300: 2.13, −0.19 ± 0.01). Stronger shrinkage mostly swaps plain Cover 0 for Cover 1 + blitz, which is common, so shrinkage doesn't touch it, and it was the other call that didn't hold up in 2025.
            - **Not recommending plain Cover 0 at all helps:** honest gain 2.52 (+0.20 ± 0.008). Its 2024 estimate really was too rosy: −7% vs. dropbacks in 2024, −1% in 2025.
            - **But then Part 1's honest contribution flips:** +0.39 with plain Cover 0 allowed, −0.37 without. The cause is a near-tie: in 2024, Cover 0 + blitz and Cover 1 + blitz scored almost the same; in 2025 Cover 0 + blitz did better (vs. inside runs −11% vs. −4%). Without plain Cover 0, the Bayes net's probabilities tip about 7,500 plays toward Cover 1 + blitz where down + distance picks Cover 0 + blitz, and that swap decides the comparison.
            - **What that means:** the "±" on these gains only covers which plays we happened to see, not how much the call effects change from season to season, which is the bigger uncertainty. Part 1's contribution to Part 2 is small and can't be measured reliably with one season to check on; the model-predicted value (+0.5) is consistent, the honest check isn't.
            - **Decided (2026-12-16): plain Cover 0 is never recommended** (`recommend.EXCLUDED`). Best honest gain; and a call with no deep safety and no blitz is odd football anyway.
        - [x] **More seasons** (`experiments/part2_seasons.py`, under a minute). Downloaded PFF 2022 and 2023 (1,067 games, same charting; `pff_download --seasons 2022 2023`). Part 1 still trains on 2024 only and its results are unchanged.
            - **Call effects are fairly stable from year to year:** correlation between seasons' call × play type effects 0.65–0.80. Steady across all four seasons (2022–2025): Cover 0 + blitz good against both passes and runs (−3% to −13%); Cover 1 good against dropbacks (−7% to −11%) and neutral against runs; Cover 1 + blitz good against both on success (−4% to −8%); Cover 2 bad against both (+3% to +11%); Cover 3, 4 and 6 slightly worse than average.
            - **Learning the outcome models from 2022–2024 instead of 2024 alone helps** (graded by the 2025 models, objective points per play over the real calls):

                | Outcome models learned on | Bayes net's picks | Down + distance's picks | Part 1 adds | Knowing the play type adds |
                |---|---|---|---|---|
                | 2024 only | 2.52 | 2.90 | −0.37 | +0.03 |
                | 2023–2024 | 2.69 | 2.96 | −0.27 | +1.08 |
                | **2022–2024** | **2.90** | 2.79 | **+0.11 ± 0.01** | +0.92 |

            - **With three seasons, Part 1's contribution shows up on the honest grade** (+0.11), and knowing the play type is worth +0.9: the pass-vs-run call effects learned from several seasons carry over to 2025, where one season's didn't. The Bayes net captures about 12% of what a perfect Part 1 could add.
        - [x] **Cap** (`experiments/part2_cap.py`, under a minute). Uncapped, the recommender called Cover 0 + blitz on 50% of plays; real defenses use it 5% of the time, and their most used call (Cover 3) is about 20%. A defense that predictable would get exploited, which the models can't see. `CallRecommender(max_share=...)`: a call over the cap keeps the plays where it beats the next best call by the most; the rest move to their next best call.

            | Cap | Honest gain | Part 1 adds | Knowing the play type adds | Most recommended |
            |---|---|---|---|---|
            | None | 2.90 | +0.11 | +0.92 | Cover 0 + blitz 50%, Cover 4 16%, Cover 1 10% |
            | 30% | 2.29 | +0.55 | +1.84 | Cover 0 + blitz 30%, Cover 4 21%, Cover 1 11% |
            | **25%** | **2.12** | **+0.53** | +1.70 | Cover 0 + blitz 25%, Cover 4 22%, Cover 6 + blitz 13% |
            | 20% | 1.96 | +0.55 | +1.66 | Cover 0 + blitz 20%, Cover 4 20%, Cover 6 + blitz 15% |

            - **The cap costs honest gain** (2.90 → 2.12 at 25%): the calls that replace Cover 0 + blitz don't hold up as well. But the uncapped gain ignores that offenses would adjust to a defense that blitzes half the time.
            - **With a cap, Part 1 matters about five times as much** (+0.53 vs. +0.11): rationing the strong calls makes *where* to use them the key choice, and that depends on whether a run or a pass is coming.
            - **Decided (2026-12-16): cap at 25%**, just above real defenses' most used call.
        - [ ] **e. Write it up** with calls named only by PFF charting (Cover 3, blitz), never BYU's call names.
- [ ] **7. Final test on 2026,** run once at the end
    - [x] **Part 1, run 2026-12-16** (`experiments/final_test.py`): the two main models exactly as chosen, trained on P4 2024. P4 2026 with BYU's games left out (53,670 plays, 470 games) / BYU 2026 (779 plays, staff labels):
        - League play mix 1.602 / 33.2% · BYU 1.575 / 30.7%
        - Down + distance 1.505 / 43.9% · BYU 1.472 / 45.8%
        - Bayes net + offense node 1.265 / 53.9% · BYU 1.217 / 55.8%
        - Gradient-boosted trees (+ raw numbers) 1.217 / 55.1% · BYU 1.175 / 58.2%
        - Trees beat the net by 0.047 ± 0.002 (P4, paired) and 0.042 ± 0.017 (BYU), about the 2025 gap. Every model is a little worse than on 2025 (main models about +0.03, baselines about +0.01): 2026 is two seasons past the training data. Don't rerun or tune on 2026.
    - [ ] Part 2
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
- **Teams differ most in what they run from each look.** Knowing a team's mix by backset and formation helps 3x more than knowing its overall mix (1.263 → 1.239, vs. 1.278 → 1.263). Team tendencies by down and distance barely help; the league table already captures those.
- **The Bayes net is almost as good as a discriminative model with the same information.** Logistic regression on the same inputs ties it (1.274 vs. 1.278), and with team features it's only 0.009 better. The net's independence assumptions, with the picked edges, cost very little. **Corrected 2026-12-16:** gradient-boosted trees with the same information beat both by about 0.02–0.04 (see below), so the algorithm does matter: trees find combinations of inputs that a net with a few hand-picked edges, or a linear model, can't.
- **What the offense has done this game adds signal on top of its earlier games** (2026-12-16). In logistic regression, the game's play mix so far lowers log loss by 0.008 beyond team features. That's the same idea as the DBN's hidden mode, but as a direct input with a learned weight, and it works better: the DBN added little on top of the offense node. The Bayes net + offense node could take a similar "this game" node.
- **Splitting the prediction into run/pass first, then the type, doesn't help** (2026-12-16). Every grouping tried was slightly worse than the flat 7-way model.
- **The 3 distance buckets threw away information** (2026-12-16). 3rd and 1 isn't 3rd and 3. With 9 buckets the Bayes net and logistic regression each gain 0.006, all on 3rd and 4th down. Quarter adds 0.003 more to the net. Trees given the exact numbers gain a little beyond that.
- **Trees beat the Bayes net and logistic regression with the same information** (2026-12-16, after fixing a bug that left down and distance out of the trees). With 9 distance buckets, quarter, team and game-so-far inputs: trees 1.193, logistic regression 1.213, Bayes net + offense node by look 1.230 (no game-so-far input). The gap is interactions between inputs that the other two can't represent.
- **More inputs helped once they were wired in with edges.** Jet motion adds about as much as formation. TE alignment helps only as context for other inputs. OL stance repeats formation and backset.
- **Overall progress on the pick set (P4 2025, log loss):** down + distance 1.491 → Bayes net 1.304 → + offense node 1.287 → + jet motion and TE alignment 1.263 → offense node by look 1.239 → 9 distance buckets 1.233 → quarter 1.230. Accuracy: 45.7% → 52.8% → 53.1% → 53.8% → 54.7% → 55.0% → 55.0%. Run/pass: 75.1%. For reference, with the same information (9 buckets, quarter, team and game-so-far inputs): logistic regression 1.213, 55.4%, 75.5% run/pass; gradient-boosted trees 1.193, 56.0%, 76.3%; with raw numbers too 1.188, 56.2%, 76.4%. Most of the gain is in better probabilities, not a better top guess.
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
- **Main Bayes net:** the one picked on P4 data with the extra PFF inputs (`STRUCTURES["picked on P4, more inputs (structure.py)"]`, 2026-12-11). It's better than the earlier P4 pick on both the pick set (1.278 vs. 1.304) and BYU 2025 (1.295 vs. 1.330). The earlier picks stay in `STRUCTURES` so their numbers can be reproduced. **Updated 2026-12-16:** the main net is now the same structure with 9 distance buckets and smoothing 2 (1.272 vs. 1.278), plus quarter as a child of play type and score state (1.269). It's `bayes_net.MAIN_STRUCTURE`.
- **Logistic regression is a reference, not the main model** (2026-12-11). It's only slightly better, and the project is about Bayes nets and DBNs. It's reported to show how close the net gets.
- **Code layout** (2026-12-16): `src/playcall/` is split into `data/` (loading, cleaning, `splits.py`), `features/`, `models/` (fit/predict only) and `experiments/` (one script per question, run with `python -m playcall.experiments.<name>`). Model files no longer hold experiment code.
- **Libraries for the reference models, by hand for the compared ones** (2026-12-16). Logistic regression uses scikit-learn and gradient-boosted trees use LightGBM. The baseline, Bayes net, DBN and offense node stay hand-built: they're what the project compares, and scikit-learn has no general Bayes net or DBN.
- **No call is recommended on more than 25% of plays** (2026-12-16). Uncapped, the recommender blitzed with Cover 0 on half of all plays. The cap lowers the honest gain (2.9 → 2.1) but is realistic, and Part 1 then adds +0.53 instead of +0.11.
- **Part 2's outcome models learn from 2022–2024** (2026-12-16). Three seasons of call effects carry over to 2025 much better than one: honest gain 2.9 vs. 2.5, and Part 1's contribution turns positive. Part 1 still trains on 2024.
- **Part 2's main objective is success + 3 × explosive plays** (2026-12-16). Success rate alone recommends almost only man coverage and blitzes, which go with more explosive plays; expected points is too noisy per play to learn call effects from. With the × 3 penalty, the picks improve both success and explosive rates and the call mix is realistic. Plain Cover 0 is never recommended (its 2024 estimate didn't hold up). Success-only and expected-points results are reported next to it.
- **Part 2 calls come from PFF's charting** (Option A, 2026-12-16): coverage family × blitz, with the defensive package as part of the situation. PFF charts every P4 game the same way (about 170k plays), while BYU's own call tags cover about 2,500 plays and changed names in 2026.
- **Main Part 1 model so far: Bayes net (`MAIN_STRUCTURE`) + offense node by look** (2026-12-11; distance buckets and quarter added 2026-12-16). That's `team.MAIN`: backset > formation, nested, s2 = 50. The DBN is kept as the compared model the project plan calls for.
- **Starting belief = the offense node** (2026-12-11). Settings: the league mix worth 200 plays, last season at 0.1. It's the best and simplest. The DBN's mode carry-over stays in the code as a compared alternative.

## Still to decide

- [ ] **Staff OK:** check that Hub Pro data can be used for a class project, and what can be shown.
- [ ] **2026 postseason:** add those games once they're played and tagged.
