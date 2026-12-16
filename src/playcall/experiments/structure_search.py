"""Pick the Bayes net's structure greedily on P4 data (see models/structure.py).

Trains on every P4 offense's 2024 plays and picks on the pick set, then tunes
the smoothing, rebuilds the result as a BayesNet (it must score the same) and
compares it with the old BYU-picked net.

Run `uv run python -m playcall.experiments.structure_search` (under a minute).
"""

import numpy as np

from playcall.data.clean import LABEL
from playcall.data.splits import load_splits
from playcall.evaluate import MIN_PROB, compare, score
from playcall.models.bayes_net import BayesNet
from playcall.models.structure import ALPHAS, Search, greedy

if __name__ == "__main__":
    splits = load_splits()
    train, pick, byu = splits.train, splits.pick, splits.byu
    print(f"Train: {len(train):,} P4 plays (2024). Pick on: {len(pick):,} P4 plays (2025, BYU games left out).\n")

    type_parents, children, path = greedy(Search(train, pick))

    print("\nSmoothing (alpha) for the picked structure, log loss on the pick set:")
    by_alpha = {a: Search(train, pick, a).log_loss(type_parents, children)[0] for a in ALPHAS}
    print("  " + ", ".join(f"{a:g}: {loss:.4f}" for a, loss in by_alpha.items()))
    alpha = min(by_alpha, key=by_alpha.get)

    structure = dict(
        children=list(children),
        extra_parents={c: list(e) for c, e in children.items() if e},
        type_parents=list(type_parents),
        alpha=alpha,
    )
    print(f"\nPicked structure:\n  {structure}")

    # Rebuild it as a real BayesNet: it must match the search's score exactly.
    net = BayesNet(**structure).fit(train)
    check = Search(train, pick, alpha)
    probs = net.predict_proba(pick).to_numpy()
    p_true = np.clip(probs[np.arange(len(check.y)), check.y], MIN_PROB, 1)
    print(f"BayesNet rebuild matches the search: {np.isclose(-np.log(p_true).mean(), by_alpha[alpha])}")

    val = byu[byu["season"] == 2025]
    print(f"\nScored on BYU 2025 ({len(val)} plays, staff labels), trained on all P4 2024:")
    old = BayesNet(**{"alpha": 3.0, "children": ["backset", "clock_state", "off_formation"],
                      "extra_parents": {"off_formation": ["backset"]}}).fit(train)
    print(compare({
        "old pick (formation edge, picked on BYU)": score(val[LABEL], old.predict_proba(val)),
        "new pick (picked on P4)": score(val[LABEL], net.predict_proba(val)),
    }).to_string())
    print("\nSame two, on the P4 pick set (PFF-rule labels):")
    print(compare({
        "old pick (formation edge, picked on BYU)": score(pick[LABEL], old.predict_proba(pick)),
        "new pick (picked on P4)": score(pick[LABEL], net.predict_proba(pick)),
    }).to_string())
