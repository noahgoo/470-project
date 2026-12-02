# Data Sources

Data inventory for the two parts of the project:
1. a **play-type predictor** (opponent offense, using pre-snap info)
2. a **defensive-call agent** (scored by success rate).

Last updated 2026-11-17. Systems were surveyed read-only.

> **Privacy:** this file is safe to commit. It says *where* the data lives, never the data itself.
> Never paste BYU call names, game plans, coach or player evaluations, athlete PII, or secret values here.
> Raw exports go in `data/raw/`, which is gitignored along with `*.csv`, `*.xlsx` and `.env`.

---

## Summary

| Need | Status | Source |
|---|---|---|
| Situation per play (down, distance, field position, quarter, clock, score, timeouts, hash) | ✅ Have | Hub Pro export (PFF columns) |
| Offensive personnel, formation, backfield, tempo | ✅ Have | Hub Pro export (PFF columns) |
| **Play-type label** | ✅ Have | BYU games: staff `Play Code`. All games: PFF run/pass + concept columns |
| **BYU defensive call** | ✅ Have (BYU games only) | Hub Pro staff columns `CALL`, `COVER`, `DEF Personnel` |
| Outcome / success rate | ✅ Have | Hub Pro: `Gain`, `pff_PERCENTDISTANCEGAINED`, `pff_EXPECTEDPOINTSADDED` |
| Opponent strength | ✅ Have | BigQuery `war` (SP+, PFF team-game grades) |
| **Game volume** | ✅ Have | 39 BYU games, 2,684 snaps (2024: 868, 2025: 978, 2026: 838). Postseason 2026 pending + scouting film (see [Export checklist](#export-checklist)) |
| PFF API / CFBD | Not needed | Hub Pro already includes PFF's play-by-play charting |

**Hub Pro (Catapult) is the only play-level source.** The delivernil database (Postgres, BigQuery and Firestore) holds rosters, recruiting, NIL,
wearables, and PFF *grades*. None of it has plays.

---

## Export checklist

### How to export (each game)

1. In Hub Pro, open the game → grid view → **Export to CSV**
2. **Heading Group:** `All fields`
3. **Include hidden columns:** ON
4. Keep Hub Pro's default filename and save to `~/Downloads/hub_pro/`. It gets copied into `data/raw/` later.
5. Do **not** use the Download button. That downloads video (~290 MB per game), which the model doesn't need.

Each CSV is ~200–250 KB and has 941 columns. The loader identifies games by `pff_GAMEID`, so filenames don't matter.

### Priority 1: BYU defense games, 2024–2026 (required for Parts 1 and 2)

These are the only games that have BYU's calls. Export every one.

| Season | Games | Opponents |
|---|---|---|
| 2024 ✅ | 13 | Southern Illinois, SMU, Wyoming, Kansas State, Baylor, Arizona, Oklahoma State, UCF, Utah, Kansas, Arizona State, Houston, Colorado (bowl) |
| 2025 ✅ | 14 | Portland State, Stanford, East Carolina, Colorado, West Virginia, Arizona, Utah, Iowa State, Texas Tech, TCU, Cincinnati, UCF, Texas Tech (Big 12 CG), Georgia Tech (bowl) |
| 2026 | 12 (regular season) | ✅ Utah Tech, Arizona, Colorado State, TCU, Iowa State, Notre Dame, UCF, Arizona State, Utah, Baylor, Kansas, Cincinnati. Add postseason games once played and tagged. BigQuery `war.scores_detailed` stops at 2025. |

**2023 dropped (decided 2026-12-01):** 2026 is used instead.

**Total: 27 games done (1,846 snaps) + 2026.** 2024–2025 schedule from BigQuery `war.scores_detailed`.

While exporting, check:
- [ ] whether `CALL`, `COVER` and `Play Code` are filled in **2026** games, including the latest weeks (tagging may lag)
- [x] whether call names changed between seasons. 2024 vs 2025: `Play Code` is consistent; `COVER`/`DEF Personnel` ~90% shared; only 60 `CALL`s are shared, covering ~75% of snaps.

### Priority 2: opponent scouting film, 2025 then 2024 (Part 1 volume and opponent tendencies)

For each opponent above, export that **opponent's offense in their other games that season**, whatever Hub Pro has.
Games *before* the BYU game matter most, because those are what the "opponent tendency" features can use.

| Season | Opponent-seasons | Rough volume |
|---|---|---|
| 2025 | 14 opponents | ~4–8 games each |
| 2024 | 13 opponents | ~4–8 games each |

Done so far: ✅ Colorado O @ Nebraska (2024).

**Approximate total: 100+ games, ~7,000+ offensive snaps.**

### Optional

- **2026 opponent film:** helps opponent-tendency features for the test season.

---

## Hub Pro export: what's in it

**App:** Hub Pro 2.16 (`com.catapult.voltron`, Catapult Pro Video). **API:** Catapult issues tokens through support only, and it's unclear
whether the Connect API exposes Hub tag data. The CSV export is enough.

| Export type | Example file | Plays | Non-empty cols |
|---|---|---|---|
| Scouting film (opponent O vs. another team) | `02_Colorado_O_@_Nebraska_090724.csv` | 65 | 298 / 941 |
| BYU game (opponent O vs. BYU D) | `25_04_BYU_D_vs_Colorado.csv` | 54 | 354 / 941 |

Both exports have the same 941 columns. BYU games also fill in the staff-tag columns.

### PFF columns (both export types)

| Group | Columns | When known |
|---|---|---|
| IDs | `pff_GAMEID`, `pff_PLAYID`, `pff_GAMESEASON`, `pff_WEEK`, `pff_GAMEDATE`, `Play Number`, `pff_OFFTEAM`, `pff_DEFTEAM` | — |
| Situation | `Down`, `Distance`, `pff_YARDSTOGOALLINE`, `Quarter`, `pff_CLOCK`, `pff_SCOREDIFFERENTIAL`, `pff_OFFSCORE`, `pff_DEFSCORE`, `pff_*TIMEOUTSREMAINING`, `pff_HASH`, `pff_2MINUTE`, `pff_GOALTOGO` | Pre-snap |
| Offensive look | `pff_OFFPERSONNELBASIC` (10/11/12/…, needs cleanup, e.g. `10 (*)`), `pff_STARTINGOFFFORMATIONNAME`, `pff_STARTINGOFFFORMATIONGROUP`, `pff_BACKSET`, `pff_RBALIGNMENT`, `pff_TEMPO`, `pff_NOHUDDLE` | Pre-snap |
| Previous play | `pff_PREVIOUSRUNPASS`, `pff_PREVIOUSGAINLOSS`, `pff_PREVIOUSPASSRESULT` | Pre-snap |
| Play type | `pff_ADJRUNPASS`, `pff_SCREEN`, `pff_RUNPASSOPTION`, `pff_PLAYACTION`, `pff_RUNCONCEPTPRIMARY`, `pff_PASSCONCEPT*` | **Label** |
| Defensive look | `pff_DEFPERSONNEL`, `pff_DEFPACKAGE`, `pff_FRONTTYPE`, `pff_PASSCOVERAGEBASIC`, `pff_MOFOCSHOWN`, `pff_MOFOCPLAYED`, `pff_BLITZDOG`, `pff_STUNT`, `pff_NUMRUSHERS` | Mixed |
| Outcome | `Gain`, `pff_PERCENTDISTANCEGAINED`, `pff_FIRSTDOWNGAINED`, `pff_EXPECTEDPOINTSADDED`, `pff_OFFSUCCESS`, `Pass Result`, `pff_TURNOVER` | Post-snap |
| Filters | `pff_NOPLAY` (penalty / no play), `pff_GARBAGETIME` | — |

### BYU staff columns (BYU games only)

| Column | Fill | Use |
|---|---|---|
| `Play Code` | 92–100% (blanks are penalties/kneels) | **Part 1 label.** 7 core codes (dropback pass, inside run, outside run, RPO, play-action pass, screen, gadget) plus rare ones (draw, sneak, option, sprint-out, kneel/victory, QB punt) to fold in or drop |
| `CALL` | 100% (~25 distinct per game) | **Part 2 action.** Group into call families |
| `COVER` | 100% | Coverage call. A coarser action |
| `DEF Personnel` | 100% | Defensive package |
| `FRONT`, `Line Stunt`, `Variation` | 15–30% | Call modifiers |
| `Play Result`, `DIR`, `STR`, `Shift Motion`, `Routes` | 50–100% | Context. Mostly post-snap |
| `* Comments`, `* Note`, `* GD`, `* Assignment`, `Back Cross`, per-position player numbers | varies | **Drop on load.** Coach and player evaluations with names |

### Modeling notes

- **Leakage:** about half the filled columns are only known after the snap. The play-type model may use only the *Pre-snap* groups above.
- **Label alignment:** scouting film has no `Play Code`. Map PFF columns to the 7 codes, and validate the mapping on BYU games, where both exist.
- **Sparse calls:** ~25 calls per game means few snaps per call. Use call families, or `COVER` × `DEF Personnel`, as the action.
- **Bias:** BYU's calls weren't randomized. Part 2 effects are adjusted estimates, not causal proof.
- **2026 call vocabulary changed:** only 3–28% of 2026 snaps use a `CALL` seen in 2024–25 (`COVER` 61–72%, `DEF Personnel` 100%). A Part 2 action built on raw calls won't carry over to the 2026 test set.
- **New `Play Code` in 2026:** `QWK` (quick game). PFF marks every one as a pass, so it folds into dropback pass.
- **Formation:** `pff_STARTINGOFFFORMATIONNAME` is 5% filled in 26_01 (Utah Tech). Use the at-snap `pff_OFFFORMATIONNAME`, which is filled in every game.
- **Headers:** some column names have a leading space (e.g. ` pff_YARDSTOGOALLINE`). Strip them on load.
- **Split:** by game and by time. Train 2024, validate on 2025, test on 2026, and run the test set once at the end. Retrain on 2024–2025 before the final 2026 test.

---

## Other systems (context only)

| System | What's there | Use for this project |
|---|---|---|
| BigQuery `delivernil.war` | `scores_detailed` (schedules/scores 2014–2025), `game_outcomes`, `sp_plus_2025`, `team_game_*` (PFF unit grades per team-game), `team_abbrev_to_id` | Opponent-strength features, schedule |
| BigQuery `delivernil.fdcdb_public` | Datastream mirror of Postgres `fdcdb`: rosters, recruiting, NIL, Catapult GPS, Polar, `game_stats` (per-player PFF grade/snaps) | Not needed |
| Cloud SQL `byufootballgm-fdc` (`fdcdb`) | Source DB behind Firebase Data Connect (~110 tables). Has no play-level tables. IAM user access; use the replica if needed. | Not needed |
| Firestore `scouting-notes` | `libraryRows` (defensive call library), `menuTables` (situational game-plan menus), weekly snapshots. Current season only. | Not using for now (decided 2026-11-25). Part 2 actions come from the Hub Pro `CALL` / `COVER` columns |
| GCS `delivernil-war-pipeline` | Raw PFF player/team CSVs 2014–2025 | Same as BQ `war` |
| Secret Manager | `CFBD_API_KEY`, `PFF_API_KEY`, `CATAPULT_TOKEN` (GPS) | Fallback only |
| Projects | `delivernil` (prod), `delivernil-dev`, `byugm-d86aa` (suspended) | — |

---

## Open questions for staff

1. Is it OK to use Hub Pro exports for a class project, and what can be shown? (opponent names, call names → anonymize)
2. Were defensive call names consistent across 2024–2026? If not, can you provide a mapping or call families?
3. Can you help group calls into families (e.g. pressure vs. zone vs. man) for Part 2?
