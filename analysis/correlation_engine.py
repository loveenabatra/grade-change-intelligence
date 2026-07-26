"""
correlation_engine.py
----------------------
Finds correlations between process variables during grade-change transitions
and labels each one as:
    - "known"  : matches one of the four documented control loops in the brief
    - "new"    : a correlation strong enough to matter, but NOT part of the
                 documented loops -- i.e. exactly what the hackathon brief
                 asks for ("find new correlations not defined in the system
                 but may have impacted the process").

Two views are provided:
    1. correlation_matrix(df)  -> full Pearson correlation matrix for the heatmap
    2. discover_new_correlations(df, threshold) -> ranked table of new/hidden pairs
"""

import itertools

import pandas as pd

KNOWN_LOOPS = {
    frozenset({"stock_flow", "basis_weight"}),
    frozenset({"filler_flow", "ash"}),
    frozenset({"steam_pressure", "moisture"}),
    frozenset({"machine_speed", "basis_weight"}),
}

CANDIDATE_VARS = [
    "basis_weight", "stock_flow", "filler_flow", "steam_pressure",
    "machine_speed", "moisture", "ash", "caliper", "furnish_consistency",
]


def correlation_matrix(df: pd.DataFrame, event_id: int = None) -> pd.DataFrame:
    data = df if event_id is None else df[df["event_id"] == event_id]
    return data[CANDIDATE_VARS].corr(numeric_only=True)


def discover_new_correlations(df: pd.DataFrame, threshold: float = 0.55) -> pd.DataFrame:
    """
    Computes correlation per grade-change event (so we're looking at
    within-transition dynamics, not just steady-state), then aggregates the
    average absolute correlation per variable pair across all events and
    flags pairs above `threshold` that are not part of KNOWN_LOOPS.
    """
    records = []
    for event_id, group in df.groupby("event_id"):
        corr = group[CANDIDATE_VARS].corr(numeric_only=True)
        for a, b in itertools.combinations(CANDIDATE_VARS, 2):
            records.append({"event_id": event_id, "var_a": a, "var_b": b, "corr": corr.loc[a, b]})

    corr_df = pd.DataFrame(records).dropna()
    summary = (
        corr_df.groupby(["var_a", "var_b"])["corr"]
        .agg(mean_corr="mean", abs_mean_corr=lambda s: s.abs().mean(), events="count")
        .reset_index()
    )
    summary["is_known_loop"] = summary.apply(
        lambda r: frozenset({r["var_a"], r["var_b"]}) in KNOWN_LOOPS, axis=1
    )
    summary["category"] = summary["is_known_loop"].map({True: "known", False: "new / hidden"})
    summary = summary.sort_values("abs_mean_corr", ascending=False)

    flagged = summary[summary["abs_mean_corr"] >= threshold].reset_index(drop=True)
    return flagged
