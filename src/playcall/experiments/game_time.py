"""Game time in the Bayes net.

Gradient-boosted trees got about 0.005 log loss from quarter and clock (see
gbt_reference). The net only had clock_state (PFF's two-minute / four-minute
flags). Two new inputs (features/buckets.py):
- quarter: 1-4, OT
- game_time: Q1, Q2, Q2 last 2:00, Q3, Q4, Q4 last 5:00, OT

Greedy search from the net with 9 distance buckets (BASE), with only the moves that
use a new input: add it as a child of play type (optionally with an edge from
another input), as a parent of play type, or as an extra parent of a child
already in the net. Keep the best move while it helps by at least MIN_GAIN.

Run `uv run python -m playcall.experiments.game_time` (about a minute).
"""

import time

from playcall.data.clean import LABEL
from playcall.data.splits import load_splits
from playcall.evaluate import per_play_log_loss
from playcall.models.bayes_net import PFF_INPUTS, STRUCTURES, BayesNet
from playcall.models.structure import MIN_GAIN, Search, _ancestors
from playcall.models.team import MAIN, TeamTendency

NEW = ["quarter", "game_time"]
# The starting net (the main net before this). The result is bayes_net.MAIN_STRUCTURE.
BASE = STRUCTURES["more inputs, 9 distance buckets"]


def moves(type_parents: tuple, children: dict[str, tuple]):
    """Every structure one change away that uses a new input."""
    inputs = [*PFF_INPUTS, *type_parents]
    parents_of = {LABEL: type_parents, **{c: (LABEL, *extra) for c, extra in children.items()}}
    for x in NEW:
        if x not in children and x not in type_parents:
            yield f"add child {x}", type_parents, {**children, x: ()}
            yield f"add parent of play type {x}", (*type_parents, x), children
            for p in inputs:
                if p not in NEW:
                    yield f"add child {x}, with edge {p} -> {x}", type_parents, {**children, x: (p,)}
        for child, extra in children.items():
            if x != child and x not in extra and child not in _ancestors(x, parents_of):
                yield f"add edge {x} -> {child}", type_parents, {**children, child: (*extra, x)}


if __name__ == "__main__":
    start = time.monotonic()
    splits = load_splits()
    train, season, pick = splits.train, splits.season, splits.pick

    search = Search(train, pick, BASE["alpha"])
    type_parents = tuple(BASE["type_parents"])
    children = {c: tuple(BASE["extra_parents"].get(c, ())) for c in BASE["children"]}
    best, acc = search.log_loss(type_parents, children)
    print(f"Starting net (9 distance buckets): pick-set log loss {best:.4f}, accuracy {acc:.1%}")
    while True:
        tried = sorted((search.log_loss(tp, ch), desc, tp, ch) for desc, tp, ch in moves(type_parents, children))
        print("  best 5 moves this round:")
        for (loss, _), desc, _, _ in tried[:5]:
            print(f"    {desc:50} {loss:.4f} ({loss - best:+.4f})")
        (loss, acc), desc, tp, ch = tried[0]
        if best - loss < MIN_GAIN:
            print(f"  stop: the best move helps by only {best - loss:.4f}\n")
            break
        best, type_parents, children = loss, tp, ch
        print(f"  kept: {desc} -> {loss:.4f}, accuracy {acc:.1%}  ({time.monotonic() - start:.0f}s)")

    structure = dict(
        type_parents=list(type_parents),
        children=list(children),
        extra_parents={c: list(e) for c, e in children.items() if e},
        alpha=BASE["alpha"],
    )
    print(f"Picked structure:\n  {structure}\n")

    team = TeamTendency(**MAIN).fit(train)
    old = BayesNet(**BASE).fit(train).predict_proba(season)
    new = BayesNet(**structure).fit(train).predict_proba(season)
    models = {
        "Bayes net (9 distance buckets)": old,
        "Bayes net + game time": new,
        "Bayes net + offense node by look (9 distance buckets)": team.apply(old, season),
        "Bayes net + game time + offense node by look": team.apply(new, season),
    }
    splits.report(models)
    d = per_play_log_loss(pick[LABEL], models["Bayes net + game time + offense node by look"]) - per_play_log_loss(
        pick[LABEL], models["Bayes net + offense node by look (9 distance buckets)"]
    )
    print(f"With the offense node, pick set: {d.mean():+.4f} ± {d.std(ddof=0) / len(d) ** 0.5:.4f} (paired)")
    print(f"({time.monotonic() - start:.0f}s)")
