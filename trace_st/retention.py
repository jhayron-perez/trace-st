"""Retention (quality control) rule used for every case in the paper.

A configuration is kept if at least 2/3 of its requested ensemble members produced a trajectory and the median
trajectory length is at least 80 % of the configured number of steps. Both thresholds are arguments.
"""

from __future__ import annotations

import pandas as pd


def retained(n_success, n_requested, median_len, n_full, *, min_member_frac: float = 2 / 3,
             min_len_frac: float = 0.8) -> pd.Series:
    """Boolean Series: members succeeded >= `min_member_frac` of requested and median length >= `min_len_frac` * n_full.

    Inputs are aligned array-likes / Series (median length in steps, start point excluded). The 2/3 default is
    tested exactly (3 * n_success >= 2 * n_requested).
    """
    ns = pd.Series(n_success, dtype=float).reset_index(drop=True)
    nr = pd.Series(n_requested, dtype=float).reset_index(drop=True)
    ml = pd.Series(median_len, dtype=float).reset_index(drop=True)
    if abs(min_member_frac - 2 / 3) < 1e-12:
        ok_m = 3 * ns >= 2 * nr
    else:
        ok_m = ns >= min_member_frac * nr - 1e-9
    ok_l = ml >= min_len_frac * float(n_full) - 1e-9
    return (ok_m & ok_l).fillna(False).astype(bool)


def retained_case(case: str, table: pd.DataFrame, **kw) -> pd.Series:
    """`retained` applied to the run table of a case.

    debby / pinatubo: results_jobs (n_members_success, n_members_requested, median_traj_length, n_steps_time);
    pnw: hyperparam_search_summary (n_success, n_requested; median_steps counts the start point, so the length is
    median_steps - 1; 30 steps).
    """
    if case in ("debby", "pinatubo"):
        n_full = {"debby": 360, "pinatubo": 16}[case]
        if "n_steps_time" in table:
            n_full = float(table["n_steps_time"].iloc[0])
        r = retained(table["n_members_success"], table["n_members_requested"],
                     table["median_traj_length"], n_full, **kw)
    elif case == "pnw":
        r = retained(table["n_success"], table["n_requested"], table["median_steps"] - 1, 30, **kw)
    else:
        raise ValueError(case)
    r.index = table.index
    return r
