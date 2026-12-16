"""The DBN on BYU's games only (Hub Pro plays and staff labels).

Checks that a 1-mode DBN equals the Bayes net, then compares 2 and 3 hidden
modes (averaged over 5 EM seeds), trained on 2024 and scored on 2025.

Run `uv run python -m playcall.experiments.byu_dbn`.
"""

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES, load_plays, split
from playcall.evaluate import compare, score
from playcall.models.bayes_net import BayesNet
from playcall.models.dbn import CHILD_NET, DBN

if __name__ == "__main__":
    parts = split(load_plays())
    train, val = parts["train"], parts["val"]

    SEEDS = range(5)  # EM depends on its random start, so DBN scores are averaged over 5 seeds.

    net = BayesNet(**CHILD_NET).fit(train)
    check = DBN(n_modes=1, alpha=CHILD_NET.get("alpha", 1.0)).fit(train)
    same = np.allclose(check.predict_proba(val).to_numpy(), net.predict_proba(val).to_numpy())
    print(f"Check: a 1-mode DBN with the same smoothing matches the Bayes net exactly: {same}\n")

    results = {"Bayes net (formation edge)": score(val[LABEL], net.predict_proba(val))}
    one = DBN(n_modes=1).fit(train)
    results["DBN, 1 mode (= Bayes net, smoothing 1)"] = score(val[LABEL], one.predict_proba(val))
    dbns = {}
    for k in (2, 3):
        dbns[k] = [DBN(n_modes=k, seed=s).fit(train) for s in SEEDS]
        runs = [score(val[LABEL], m.predict_proba(val)) for m in dbns[k]]
        results[f"DBN, {k} modes (avg of {len(runs)} seeds)"] = {key: np.mean([r[key] for r in runs]) for key in runs[0]}

    print(f"Trained on {len(train)} plays (2024), scored on {len(val)} plays (2025).\n")
    print(compare(results).to_string())

    for k, models in dbns.items():
        m = models[0]
        print(f"\n{k} modes (seed 0): share of passes in each mode {np.round(m.mode_pass_share, 2).tolist()}")
        print(f"  P(stay in the same mode next play) {np.round(np.diag(m.trans), 2).tolist()}")

    # Does tracking the game help more once the belief has had time to settle?
    order = val.sort_values(["game_id", "sort_order"])
    nth = order.groupby("game_id").cumcount().reindex(val.index)
    when = pd.cut(nth, [-1, 9, 24, 44, 999], labels=["plays 1-10", "11-25", "26-45", "46+"])
    actual = val[LABEL].map(PLAY_TYPES.index).to_numpy()

    def penalty(probs: pd.DataFrame) -> np.ndarray:
        return -np.log(np.clip(probs.to_numpy()[np.arange(len(actual)), actual], 1e-15, 1))

    by_time = pd.DataFrame(
        {
            "plays": 1,
            "1 mode": penalty(one.predict_proba(val)),
            "2 modes": np.mean([penalty(m.predict_proba(val)) for m in dbns[2]], axis=0),
        },
        index=val.index,
    ).groupby(when, observed=True).agg({"plays": "sum", "1 mode": "mean", "2 modes": "mean"})
    print("\nLog loss by how far into the game (7 types, lower is better):")
    print(by_time.round(3).to_string())
