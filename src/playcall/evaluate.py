"""Score Part 1 models the same way.

Every model hands back the same thing: one row per play and one column per
play type (PLAY_TYPES), holding the probability the model gives that type.
Each row must sum to 1.

    probs = model.predict_proba(val)  # DataFrame: plays x PLAY_TYPES
    print(score(val[LABEL], probs))

Two numbers come back, at two levels:
- accuracy: how often the model's top guess was the real play type.
- log_loss: how much probability the model gave the real play type, on
  average. Lower is better. Unlike accuracy, it rewards a model for being
  confident when it's right and punishes it for being confident when it's wrong.

Levels:
- All 7 play types (`accuracy`, `log_loss`).
- Run vs. pass (`rp_accuracy`, `rp_log_loss`): the model's 7 probabilities are
  added up into P(run) and P(pass) (see RUN_PASS). Published play prediction is
  mostly run vs. pass, so this is the number to compare against.
"""

import math

import numpy as np
import pandas as pd

from playcall.data.clean import PLAY_TYPES

# A model that gives the real play type 0% would score an infinite log loss.
# Clip to this floor so one bad prediction can't blow up the average.
MIN_PROB = 1e-15

# Log loss of guessing all 7 play types equally (1/7 each).
# A model must beat this to have learned anything.
UNIFORM_LOG_LOSS = math.log(len(PLAY_TYPES))

# Play type -> run or pass. RPO counts as a run: PFF charts 96% of them as runs.
# Gadget plays (trick plays, under 1%) are neither, so run/pass scoring skips them.
RUN_PASS = {
    "dropback": "pass",
    "play_action": "pass",
    "screen": "pass",
    "inside_run": "run",
    "outside_run": "run",
    "rpo": "run",
    "gadget": None,
}
RUN_PASS_LABELS = ["run", "pass"]


def check_probs(probs: pd.DataFrame) -> None:
    """Fail loudly if a model's output has the wrong shape."""
    if list(probs.columns) != PLAY_TYPES:
        raise ValueError(f"Columns must be {PLAY_TYPES}, got {list(probs.columns)}")
    if probs.isna().any().any() or (probs < 0).any().any():
        raise ValueError("Probabilities must be filled in and non-negative")
    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError(f"Each row must sum to 1 (got {row_sums.min():.4f} to {row_sums.max():.4f})")


def _accuracy_and_log_loss(y: np.ndarray, p: np.ndarray, labels: list[str]) -> tuple[float, float]:
    true_col = np.array([labels.index(label) for label in y])
    top_guess = p.argmax(axis=1)
    p_true = np.clip(p[np.arange(len(y)), true_col], MIN_PROB, 1.0)
    return float((top_guess == true_col).mean()), float(-np.log(p_true).mean())


def run_pass(y_true: pd.Series, probs: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Collapse to run vs. pass: P(run) and P(pass), dropping gadget plays.

    The gadget probability is set aside and the rest rescaled to sum to 1.
    """
    keep = y_true.map(RUN_PASS).notna()
    labels = y_true[keep].map(RUN_PASS)
    kept = probs[keep]
    rp = pd.DataFrame(
        {side: kept[[t for t, s in RUN_PASS.items() if s == side]].sum(axis=1) for side in RUN_PASS_LABELS}
    )
    return labels, rp.div(rp.sum(axis=1), axis=0)


def score(y_true: pd.Series, probs: pd.DataFrame) -> dict[str, float]:
    """Accuracy and log loss, for all 7 play types and for run vs. pass."""
    check_probs(probs)
    if len(y_true) != len(probs):
        raise ValueError(f"{len(y_true)} labels but {len(probs)} rows of probabilities")

    accuracy, log_loss = _accuracy_and_log_loss(y_true.to_numpy(), probs.to_numpy(), PLAY_TYPES)
    rp_labels, rp_probs = run_pass(y_true, probs)
    rp_accuracy, rp_log_loss = _accuracy_and_log_loss(rp_labels.to_numpy(), rp_probs.to_numpy(), RUN_PASS_LABELS)

    return {
        "plays": len(y_true),
        "accuracy": accuracy,
        "log_loss": log_loss,
        "rp_accuracy": rp_accuracy,
        "rp_log_loss": rp_log_loss,
    }


def per_play_log_loss(labels: pd.Series, probs: pd.DataFrame) -> pd.Series:
    """Each play's log loss (7 types), for paired comparisons and breakdowns.
    `probs` must cover `labels`' index."""
    y = labels.map(PLAY_TYPES.index).to_numpy()
    p = probs.loc[labels.index].to_numpy()[np.arange(len(y)), y]
    return pd.Series(-np.log(np.clip(p, MIN_PROB, 1)), index=labels.index)


def confusion(y_true: pd.Series, probs: pd.DataFrame) -> pd.DataFrame:
    """Rows = real play type, columns = the model's top guess, cells = play counts."""
    check_probs(probs)
    guess = probs.idxmax(axis=1).to_numpy()
    table = pd.crosstab(
        pd.Categorical(y_true.to_numpy(), categories=PLAY_TYPES),
        pd.Categorical(guess, categories=PLAY_TYPES),
        rownames=["real"],
        colnames=["guess"],
        dropna=False,
    )
    return table


def compare(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Side-by-side table of score() results, keyed by model name."""
    table = pd.DataFrame(results).T[["plays", "accuracy", "log_loss", "rp_accuracy", "rp_log_loss"]]
    table["plays"] = table["plays"].astype(int)
    table.columns = pd.MultiIndex.from_tuples(
        [("", "plays"), ("7 types", "accuracy"), ("7 types", "log_loss"), ("run/pass", "accuracy"), ("run/pass", "log_loss")]
    )
    return table.round(3)
