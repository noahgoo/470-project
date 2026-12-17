"""One script per question. Run each with `uv run python -m playcall.experiments.<name>`.

BYU games only (Hub Pro plays and staff labels), the first models:
- byu_baseline: prior vs. down + distance.
- byu_bayes_net: the Bayes net structures.
- byu_dbn: the DBN with 1-3 hidden modes.

All P4 offenses (PFF API plays). Choices are made on the pick set, BYU 2025 is
reported (see data/splits.py):
- p4_training: BYU-only vs. all-P4 training data, every model.
- structure_search: greedy search for the Bayes net structure.
- start_belief: DBN mode carry-over vs. the offense node.
- team_situation: the offense node by situation (team.MAIN).
- logreg_reference: logistic regression vs. the Bayes net.
- game_so_far: game-so-far inputs for logistic regression.
- two_step_vs_flat: two-step vs. flat prediction.
- gbt_reference: gradient-boosted trees vs. logistic regression.
- distance_buckets: finer yards-to-go buckets in the Bayes net.
- game_time: quarter and game time in the Bayes net (gives MAIN_STRUCTURE).
- final_table: every model side by side on the same splits.
- final_test: the one-time 2026 test of the two main Part 1 models.

Part 2 (defensive calls, from PFF charting):
- part2_calls: how often each call is used and the offense's success against it, by play type.
- part2_success: the success model, P(success | call, play type, situation).
- part2_recommend: recommend a call for every 2025 play, with and without Part 1.
- part2_metrics: each call on success rate, EPA and explosive plays.
- part2_objectives: recommend by success rate, success + an explosive-play penalty, or expected points.
- part2_evaluate: calibration, stability, an honest (2025-fit) gain, and BYU's 2025 defense.
- part2_rare_calls: can rarely used calls be stopped from winning on lucky estimates?
- part2_seasons: call effects season by season (2022-2025), and learning them from 2022-2024.
- part2_cap: cap how often one call can be recommended (MAX_SHARE).
"""
