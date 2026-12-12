"""Pick the Bayes net's structure greedily, using the P4 data.

The first nets were picked on 800 BYU plays, where adding inputs quickly made
the net overconfident. With 58k training plays the net can afford more, so
the structure is picked again:

- Train: every P4 offense's 2024 plays.
- Pick by: 7-type log loss on every P4 offense's 2025 plays, leaving out BYU's
  2025 games (so the BYU validation plays never steer the choice). 2026 is untouched.

Start from the baseline (play type | down, distance). Each round, try every
single change and keep the one that lowers log loss the most:
- add an input as a child of play type:     P(input | play type)
- the same, with an edge from another input: P(input | play type, other input)
- add an edge to a child already in the net: P(child | play type, other input)
- add an input as a parent of play type:    P(play type | down, distance, input)
The second move matters: formation alone mostly repeats backset, so adding it
as a plain child never helps; formation given backset does. A first version
without that move missed it and picked a worse net.
Stop when the best change helps by less than MIN_GAIN. Changes that would make
a cycle are skipped.

Run `uv run python -m playcall.structure` (under a minute).
"""

import time

import numpy as np
import pandas as pd

from playcall.bayes_net import ALL_INPUTS, PLAY_TYPE_PARENTS, BayesNet, child_factor, normalize_log
from playcall.clean import LABEL, PLAY_TYPES, load_plays
from playcall.cpt import fit_cpt, lookup
from playcall.evaluate import MIN_PROB
from playcall.pff import load_pff_plays, with_staff_labels
from playcall.pff_download import P4_TEAMS

MIN_GAIN = 0.001
ALPHA = 1.0  # smoothing during the search; tuned on the final structure (ALPHAS)
ALPHAS = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
MAX_ROUNDS = 25


class Search:
    def __init__(self, train: pd.DataFrame, pick: pd.DataFrame, alpha: float = ALPHA):
        self.alpha = alpha
        # A net with no children just to fit the rare-value grouping on training.
        self.net = BayesNet(children=[], alpha=alpha).fit(train)
        self.train = self.net.rows(train).assign(**{LABEL: train[LABEL].to_numpy()})
        self.pick = self.net.rows(pick)
        self.y = pick[LABEL].map(PLAY_TYPES.index).to_numpy()
        self.cache: dict[tuple, np.ndarray] = {}

    def factor(self, child: str, parents: tuple[str, ...]) -> np.ndarray:
        """log-probability table (pick plays x play types) for one CPT, cached."""
        key = (child, parents)
        if key not in self.cache:
            if child == LABEL:
                cpt = fit_cpt(self.train, LABEL, PLAY_TYPES, {p: self.net._values(p) for p in parents}, self.alpha)
                self.cache[key] = np.log(lookup(cpt, self.pick).to_numpy())
            else:
                all_parents = {LABEL: PLAY_TYPES, **{p: self.net._values(p) for p in parents}}
                cpt = fit_cpt(self.train, child, self.net._values(child), all_parents, self.alpha)
                self.cache[key] = child_factor(cpt, child, self.pick)
        return self.cache[key]

    def log_loss(self, type_parents: tuple, children: dict[str, tuple]) -> tuple[float, float]:
        total = self.factor(LABEL, type_parents).copy()
        for child, extra in children.items():
            total += self.factor(child, extra)
        probs = normalize_log(total)
        p_true = np.clip(probs[np.arange(len(self.y)), self.y], MIN_PROB, 1)
        return float(-np.log(p_true).mean()), float((probs.argmax(axis=1) == self.y).mean())


def _ancestors(node: str, parents_of: dict[str, tuple]) -> set[str]:
    seen, todo = set(), [node]
    while todo:
        for p in parents_of.get(todo.pop(), ()):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


def candidates(type_parents: tuple, children: dict[str, tuple]):
    """Every structure one change away. Yields (description, type_parents, children)."""
    unused = [x for x in ALL_INPUTS if x not in children and x not in type_parents]
    parents_of = {LABEL: type_parents, **{c: (LABEL, *extra) for c, extra in children.items()}}
    for x in unused:
        yield f"add child {x}", type_parents, {**children, x: ()}
        yield f"add parent of play type {x}", (*type_parents, x), children
        for p in ALL_INPUTS + PLAY_TYPE_PARENTS:
            if p != x:  # x is new, so it can't be an ancestor of p: no cycle possible
                yield f"add child {x}, with edge {p} -> {x}", type_parents, {**children, x: (p,)}
    for child, extra in children.items():
        for p in ALL_INPUTS + PLAY_TYPE_PARENTS:
            if p == child or p in extra or child in _ancestors(p, parents_of):
                continue
            yield f"add edge {p} -> {child}", type_parents, {**children, child: (*extra, p)}


def greedy(search: Search) -> tuple[tuple, dict, list]:
    type_parents, children = tuple(PLAY_TYPE_PARENTS), {}
    best, acc = search.log_loss(type_parents, children)
    path = [("down + distance (baseline)", best, acc)]
    print(f"  start: log loss {best:.4f}, accuracy {acc:.1%}")
    for _ in range(MAX_ROUNDS):
        start = time.monotonic()
        tried = [(search.log_loss(tp, ch), desc, tp, ch) for desc, tp, ch in candidates(type_parents, children)]
        (loss, acc), desc, tp, ch = min(tried, key=lambda t: t[0][0])
        if best - loss < MIN_GAIN:
            print(f"  stop: best change ({desc}) helps by only {best - loss:.4f}")
            break
        best, type_parents, children = loss, tp, ch
        path.append((desc, loss, acc))
        print(f"  {desc:45} log loss {loss:.4f}, accuracy {acc:.1%}  ({len(tried)} tried, {time.monotonic() - start:.0f}s)")
    return type_parents, children, path


if __name__ == "__main__":
    from playcall.evaluate import compare, score

    pff = load_pff_plays(offenses=None)
    byu = with_staff_labels(pff, load_plays())
    p4 = pff[pff["offense"].isin(P4_TEAMS)]
    train = p4[p4["season"] == 2024]
    pick = p4[(p4["season"] == 2025) & ~p4["game_id"].isin(byu["game_id"])]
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
