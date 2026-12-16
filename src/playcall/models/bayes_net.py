"""Part 1: Bayes net for one play.

Structure:

    down   distance_bucket
        \\     /
       PLAY TYPE
      /   |   ... \\
  child child ... child          (personnel, formation group, backset, field zone, ...)

- Play type's parents are down and distance (the baseline's table), plus any
  `type_parents` given (e.g. field zone).
- Every other input is a child of play type: P(child | play type).
- `extra_parents` adds edges between inputs, e.g. personnel -> formation group
  makes that table P(formation group | play type, personnel).

Every input is observed before the snap, so inference is exact by enumeration:
for each of the 7 play types t,

    score(t) = P(t | down, distance) * product over children of P(child | t, ...)

then divide by the sum of the 7 scores. That's Bayes' rule.

Structures are compared in experiments/byu_bayes_net.py (BYU games only) and
experiments/p4_training.py (all P4 offenses).
"""

import numpy as np
import pandas as pd

from playcall.data.clean import LABEL, PLAY_TYPES
from playcall.features.buckets import (
    CLOCK_STATES,
    DISTANCE_BUCKETS,
    DISTANCE_SCHEMES,
    FIELD_ZONES,
    GAME_TIMES,
    OTHER,
    PFF_ONLY_INPUTS,
    QUARTERS,
    SCORE_STATES,
    RareGrouper,
    bucket,
    distance_labels,
)
from playcall.models.cpt import fit_cpt, lookup

# Columns with many raw values: rare ones are grouped into "other".
RARE_COLUMNS = [
    "off_personnel", "off_formation_group", "off_formation", "backset", "rb_alignment",
    "te_alignment", "ol_stance",  # PFF API only
]

# Columns with a fixed set of buckets.
FIXED_VALUES = {
    "down": [1, 2, 3, 4],
    "distance_bucket": DISTANCE_BUCKETS,
    **{name: distance_labels(tops) for name, tops in DISTANCE_SCHEMES.items()},
    "field_zone": FIELD_ZONES,
    "score_state": SCORE_STATES,
    "clock_state": CLOCK_STATES,
    "quarter": QUARTERS,
    "game_time": GAME_TIMES,
    "tempo": ["normal", "up_tempo"],
    "hash": ["L", "C", "R", OTHER],
    "prev_run_pass": ["P", "R", "none"],
    "jet_motion": ["none", "J", "G"],  # PFF API only: jet or ghost motion
}

PLAY_TYPE_PARENTS = ["down", "distance_bucket"]


class BayesNet:
    def __init__(
        self,
        children: list[str],
        extra_parents: dict[str, list[str]] | None = None,
        alpha: float = 1.0,
        min_count: int = 15,
        type_parents: list[str] | None = None,
    ):
        self.children = children
        self.extra_parents = extra_parents or {}
        self.type_parents = type_parents or PLAY_TYPE_PARENTS
        self.alpha = alpha
        self.grouper = RareGrouper(RARE_COLUMNS, min_count)

    def _values(self, col: str) -> list:
        return FIXED_VALUES[col] if col in FIXED_VALUES else self.grouper.values(col)

    def _parents_of(self, child: str) -> dict[str, list]:
        parents = {LABEL: PLAY_TYPES}
        for p in self.extra_parents.get(child, []):
            parents[p] = self._values(p)
        return parents

    def fit(self, train: pd.DataFrame) -> "BayesNet":
        rows = bucket(train)
        self.grouper.fit(rows)
        rows = self.grouper.transform(rows).assign(**{LABEL: train[LABEL]})

        self.play_type_cpt = fit_cpt(
            rows, LABEL, PLAY_TYPES, {p: self._values(p) for p in self.type_parents}, self.alpha
        )
        self.child_cpts = {
            child: fit_cpt(rows, child, self._values(child), self._parents_of(child), self.alpha)
            for child in self.children
        }
        return self

    def rows(self, plays: pd.DataFrame) -> pd.DataFrame:
        """The plays' inputs, bucketed and with rare values grouped."""
        return self.grouper.transform(bucket(plays))

    def child_log_likelihood(self, rows: pd.DataFrame) -> np.ndarray:
        """log of product over children of P(child | play type, ...), for each play x play type.

        Work in log space: multiplying many small probabilities underflows.
        """
        log_lik = np.zeros((len(rows), len(PLAY_TYPES)))
        for child, cpt in self.child_cpts.items():
            log_lik += child_factor(cpt, child, rows)
        return log_lik

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        rows = self.rows(plays)
        log_score = np.log(lookup(self.play_type_cpt, rows).to_numpy()) + self.child_log_likelihood(rows)
        return pd.DataFrame(normalize_log(log_score), index=plays.index, columns=PLAY_TYPES)


def child_factor(cpt: pd.DataFrame, child: str, rows: pd.DataFrame) -> np.ndarray:
    """log P(child's value | play type t, other parents) for each play x play type t."""
    col = rows[child].map(list(cpt.columns).index).to_numpy()
    out = np.empty((len(rows), len(PLAY_TYPES)))
    for j, t in enumerate(PLAY_TYPES):
        table = lookup(cpt, rows.assign(**{LABEL: t})).to_numpy()
        out[:, j] = np.log(table[np.arange(len(rows)), col])
    return out


def normalize_log(log_score: np.ndarray) -> np.ndarray:
    """Turn each row of log scores into probabilities that sum to 1."""
    log_score = log_score - log_score.max(axis=1, keepdims=True)
    probs = np.exp(log_score)
    return probs / probs.sum(axis=1, keepdims=True)


# Structures compared on 2025.
#
# Adding every input as an independent child makes the net overconfident:
# personnel, formation group, backset and RB alignment mostly carry the same
# information, and the net counts it once per child. Inputs were therefore
# picked greedily, one at a time, keeping each only if it lowered 2025 log
# loss. Because they were picked on 2025, the 2025 score is a bit optimistic;
# the 2026 test is the honest check.
ALL_INPUTS = [
    "field_zone", "score_state", "clock_state", "tempo", "hash", "prev_run_pass",
    "off_personnel", "off_formation_group", "off_formation", "backset", "rb_alignment",
]
# Every input the PFF API loader has: ALL_INPUTS plus 3 more pre-snap fields.
PFF_INPUTS = ALL_INPUTS + PFF_ONLY_INPUTS
STRUCTURES = {
    "all 11 inputs, independent": dict(children=ALL_INPUTS),
    "backset + clock (picked on 2025)": dict(children=["backset", "clock_state"]),
    "+ formation, edge backset -> formation": dict(
        children=["backset", "clock_state", "off_formation"],
        extra_parents={"off_formation": ["backset"]},
        alpha=3.0,
    ),
    # Picked greedily on all P4 data (structure.py): trained on 2024, picked on
    # P4 2025 with BYU's games left out. The edges between inputs let the net
    # model how they overlap instead of counting the same evidence twice.
    "picked on P4 (structure.py)": dict(
        type_parents=["down", "distance_bucket", "field_zone"],
        children=["backset", "off_formation", "clock_state", "score_state", "tempo"],
        extra_parents={
            "backset": ["down"],
            "off_formation": ["backset"],
            "clock_state": ["down", "prev_run_pass"],
            "score_state": ["prev_run_pass"],
            "tempo": ["score_state"],
        },
        alpha=1.0,
    ),
    # Same search, with 3 more PFF-only inputs available (jet motion, TE
    # alignment, OL stance). Needs load_pff_plays() data. OL stance wasn't picked.
    "picked on P4, more inputs (structure.py)": dict(
        type_parents=["down", "distance_bucket", "field_zone"],
        children=["backset", "off_formation", "jet_motion", "clock_state", "score_state", "tempo"],
        extra_parents={
            "backset": ["jet_motion", "down"],
            "off_formation": ["backset"],
            "jet_motion": ["te_alignment"],
            "clock_state": ["te_alignment"],
            "score_state": ["prev_run_pass"],
            "tempo": ["score_state"],
        },
        alpha=1.0,
    ),
    # The one above with yards to go in 9 buckets instead of 3, and smoothing 2
    # (experiments/distance_buckets.py).
    "more inputs, 9 distance buckets": dict(
        type_parents=["down", "distance_9", "field_zone"],
        children=["backset", "off_formation", "jet_motion", "clock_state", "score_state", "tempo"],
        extra_parents={
            "backset": ["jet_motion", "down"],
            "off_formation": ["backset"],
            "jet_motion": ["te_alignment"],
            "clock_state": ["te_alignment"],
            "score_state": ["prev_run_pass"],
            "tempo": ["score_state"],
        },
        alpha=2.0,
    ),
    # The main net: + quarter, as a child of play type and score state
    # (experiments/game_time.py).
    "main: more inputs, 9 distance buckets, quarter": dict(
        type_parents=["down", "distance_9", "field_zone"],
        children=["backset", "off_formation", "jet_motion", "clock_state", "score_state", "tempo", "quarter"],
        extra_parents={
            "backset": ["jet_motion", "down"],
            "off_formation": ["backset"],
            "jet_motion": ["te_alignment"],
            "clock_state": ["te_alignment"],
            "score_state": ["prev_run_pass"],
            "tempo": ["score_state"],
            "quarter": ["score_state"],
        },
        alpha=2.0,
    ),
}
MAIN_STRUCTURE = STRUCTURES["main: more inputs, 9 distance buckets, quarter"]


def needs_pff(structure: dict) -> bool:
    """Whether a structure uses inputs only the PFF API loader has."""
    used = set(structure.get("children", [])) | set(structure.get("type_parents", []))
    used |= {p for ps in structure.get("extra_parents", {}).values() for p in ps}
    return bool(used & set(PFF_ONLY_INPUTS))
