"""Game-so-far inputs for logistic regression (features/game.py).

1. The game mix's prior strength, with all 5 categorical game inputs on.
2. Which game inputs matter: drop one at a time.
3. Score LR + team features with and without them, using GAME_INPUTS.

Run `uv run python -m playcall.experiments.game_so_far` (about a minute).
"""

import time

from playcall.data.splits import load_splits
from playcall.features.game import CATEGORICAL, GAME_INPUTS
from playcall.models.logreg import LogReg
from playcall.models.team import MAIN

if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season, pick_loss = splits.train, splits.season, splits.pick_loss

    # 1. Prior strength, all 5 categorical game inputs on. (L2 1e-3 was worse than 1e-4 at every strength.)
    plain = LogReg(team=MAIN).fit(train).predict_proba(season)
    print(f"LR + team features (no game inputs): pick-set log loss {pick_loss(plain):.4f}")
    l2, losses = 1e-4, {}
    for strength in (10.0, 25.0, 50.0, 100.0):
        model = LogReg(team=MAIN, game=strength, l2=l2, game_inputs=CATEGORICAL)
        losses[strength, l2] = pick_loss(model.fit(train).predict_proba(season))
        print(f"  + game inputs, strength {strength:g}: {losses[strength, l2]:.4f}")
    strength, l2 = min(losses, key=losses.get)
    print(f"({time.monotonic() - start:.0f}s)\n")

    # 2. Which game inputs matter: drop one at a time.
    print("Dropping one game input (pick-set log loss; higher = it mattered):")
    print(f"  {'none dropped':14} {losses[strength, l2]:.4f}")
    for col in CATEGORICAL:
        keep = [c for c in CATEGORICAL if c != col]
        loss = pick_loss(LogReg(team=MAIN, game=strength, l2=l2, game_inputs=keep).fit(train).predict_proba(season))
        print(f"  {col:14} {loss:.4f}")
    only_mix = pick_loss(LogReg(team=MAIN, game=strength, l2=l2, game_inputs=[]).fit(train).predict_proba(season))
    print(f"  {'all 5 categorical (mix only)':14} {only_mix:.4f}")
    print(f"({time.monotonic() - start:.0f}s)\n")

    # 3. Score on both sets, with GAME_INPUTS (prev2_type dropped).
    with_game = LogReg(team=MAIN, game=strength, l2=l2, game_inputs=GAME_INPUTS).fit(train).predict_proba(season)
    splits.report({"LR + team features": plain, f"LR + team + game so far (strength {strength:g})": with_game})
    print(f"({time.monotonic() - start:.0f}s)")
