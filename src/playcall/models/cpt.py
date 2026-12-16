"""Conditional probability tables (CPTs) learned by counting.

A CPT answers: given these parent values, how likely is each child value?
P(child | parents) = (count of child with those parents + alpha)
                     / (count of those parents + alpha * number of child values)

alpha is add-1 (Laplace) smoothing. It keeps a combination we never saw in
training from getting probability 0, and pulls rare combinations toward even.
"""

import itertools

import pandas as pd


def fit_cpt(
    df: pd.DataFrame,
    child: str,
    child_values: list,
    parents: dict[str, list],
    alpha: float = 1.0,
) -> pd.DataFrame:
    """Count P(child | parents) from training rows.

    `parents` maps each parent column to every value it can take, so the table
    has a row for every combination, even ones missing from training (those
    rows come out uniform). Returns rows = parent combinations,
    columns = child values, and each row sums to 1.
    """
    names = list(parents)
    index = pd.MultiIndex.from_tuples(itertools.product(*parents.values()), names=names)
    counts = (
        df.groupby(names + [child], observed=True)
        .size()
        .unstack(child, fill_value=0)
        .reindex(index=index, columns=child_values, fill_value=0)
    )
    smoothed = counts + alpha
    return smoothed.div(smoothed.sum(axis=1), axis=0)


def lookup(cpt: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """For each row of df, the CPT row matching its parent values."""
    keys = pd.MultiIndex.from_frame(df[list(cpt.index.names)])
    rows = cpt.reindex(keys)
    if rows.isna().any().any():
        missing = keys[rows.isna().any(axis=1)].unique()[:5].tolist()
        raise KeyError(f"Parent values not in the CPT: {missing}")
    rows.index = df.index
    return rows
