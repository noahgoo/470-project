"""Score Part 1 models the same way.

Every model hands back the same thing: one row per play and one column per
play type (PLAY_TYPES), holding the probability the model gives that type.
Each row must sum to 1.

    probs = model.predict_proba(val)  # DataFrame: plays x PLAY_TYPES
    print(score(val[LABEL], probs))

Two numbers come back:
- accuracy: how often the model's top guess was the real play type.
- log_loss: how much probability the model gave the real play type, on
  average. Lower is better. Unlike accuracy, it rewards a model for being
  confident when it's right and punishes it for being confident when it's wrong.
"""

import math

import numpy as np
import pandas as pd

from playcall.clean import PLAY_TYPES

# A model that gives the real play type 0% would score an infinite log loss.
# Clip to this floor so one bad prediction can't blow up the average.
MIN_PROB = 1e-15

# Log loss of guessing all 7 play types equally (1/7 each).
# A model must beat this to have learned anything.
UNIFORM_LOG_LOSS = math.log(len(PLAY_TYPES))


def check_probs(probs: pd.DataFrame) -> None:
    """Fail loudly if a model's output has the wrong shape."""
    if list(probs.columns) != PLAY_TYPES:
        raise ValueError(f"Columns must be {PLAY_TYPES}, got {list(probs.columns)}")
    if probs.isna().any().any() or (probs < 0).any().any():
        raise ValueError("Probabilities must be filled in and non-negative")
    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError(f"Each row must sum to 1 (got {row_sums.min():.4f} to {row_sums.max():.4f})")


def score(y_true: pd.Series, probs: pd.DataFrame) -> dict[str, float]:
    """Accuracy and log loss of a model's probabilities against the real play types."""
    check_probs(probs)
    if len(y_true) != len(probs):
        raise ValueError(f"{len(y_true)} labels but {len(probs)} rows of probabilities")

    y = y_true.to_numpy()
    p = probs.to_numpy()
    true_col = np.array([PLAY_TYPES.index(label) for label in y])

    top_guess = p.argmax(axis=1)
    p_true = np.clip(p[np.arange(len(y)), true_col], MIN_PROB, 1.0)

    return {
        "plays": len(y),
        "accuracy": float((top_guess == true_col).mean()),
        "log_loss": float(-np.log(p_true).mean()),
    }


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
    table = pd.DataFrame(results).T[["plays", "accuracy", "log_loss"]]
    table["plays"] = table["plays"].astype(int)
    return table.round(3)
