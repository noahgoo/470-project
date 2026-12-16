"""Part 1 with all P4 plays: does 70x more training data help?

Two training sets, both 2024:
- BYU games only: the 808 plays from BYU's 2024 opponents (staff labels)
- All P4 offenses: about 58,800 plays from every P4 offense (PFF-rule labels, see pff.py)

Scored two ways, both 2025:
- BYU's 2025 opponents, against the staff's labels (the real target, 898 plays)
- Every P4 offense's 2025 plays, against the PFF-rule labels (about 58,300 plays;
  far less noisy, but a slightly different label)

Inputs always come from the PFF API (see pff.with_staff_labels).

Run `uv run python -m playcall.experiments.p4_training`.
"""

import time

import numpy as np

from playcall.data.clean import LABEL, load_plays
from playcall.data.pff import load_pff_plays, with_staff_labels
from playcall.data.pff_download import P4_TEAMS
from playcall.evaluate import compare, score
from playcall.models.baseline import DownDistanceBaseline, PriorBaseline
from playcall.models.bayes_net import STRUCTURES, BayesNet
from playcall.models.dbn import DBN

DBN_SEEDS = range(3)


def models():
    """Name -> a function that returns a new, unfitted model (or a list of them, averaged)."""
    out = {
        "prior": lambda: PriorBaseline(),
        "down + distance": lambda: DownDistanceBaseline(),
    }
    for name, kwargs in STRUCTURES.items():
        out[f"Bayes net: {name}"] = lambda kwargs=kwargs: BayesNet(**kwargs)
    out["DBN, 2 modes (formation edge net)"] = lambda: [DBN(n_modes=2, seed=s) for s in DBN_SEEDS]
    out["DBN, 2 modes (P4-picked net)"] = lambda: [
        DBN(n_modes=2, seed=s, child_net=STRUCTURES["picked on P4 (structure.py)"]) for s in DBN_SEEDS
    ]
    return out


def fit_and_score(make, train, val_sets) -> dict[str, dict]:
    built = make()
    group = built if isinstance(built, list) else [built]
    fitted = [m.fit(train) for m in group]
    results = {}
    for name, val in val_sets.items():
        runs = [score(val[LABEL], m.predict_proba(val)) for m in fitted]
        results[name] = {key: float(np.mean([r[key] for r in runs])) for key in runs[0]}
    return results


if __name__ == "__main__":
    start = time.monotonic()
    pff = load_pff_plays(offenses=None)
    byu = with_staff_labels(pff, load_plays())
    p4 = pff[pff["offense"].isin(P4_TEAMS)]

    train_sets = {
        "BYU games only": byu[byu["season"] == 2024],
        "All P4 offenses": p4[p4["season"] == 2024],
    }
    val_sets = {
        "BYU 2025 (staff labels)": byu[byu["season"] == 2025],
        "P4 2025 (PFF-rule labels)": p4[p4["season"] == 2025],
    }
    for name, df in {**train_sets, **val_sets}.items():
        print(f"{name:27} {len(df):6,} plays, {df['game_id'].nunique():4} games")

    results = {val: {} for val in val_sets}
    for model_name, make in models().items():
        for train_name, train in train_sets.items():
            for val_name, r in fit_and_score(make, train, val_sets).items():
                results[val_name][f"{model_name} | {train_name}"] = r

    for val_name, table in results.items():
        print(f"\nScored on {val_name}:")
        print(compare(table).to_string())
    print(f"\n({time.monotonic() - start:.0f}s)")
