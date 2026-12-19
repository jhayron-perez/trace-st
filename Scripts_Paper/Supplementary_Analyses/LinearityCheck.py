"""Local linearity check of the lag-1 regression at sampled tracing steps (Supplementary Fig. S14).

For each case (three-variable synthetic case, Tropical Storm Debby, Mount Pinatubo, Pacific Northwest heatwave) 100 tracing
steps are sampled at random (seed 0): a configuration with the linear selection rule that passes the retention rule (synthetic
case: every configuration with at least one successful member), then a successful ensemble member, then one of the executed
steps of its stored trajectory. At that step the regression seen by the engine is rebuilt:

  window   = full_data.sel(time=slice(date_end_k - W + dt, date_end_k)), date_end_k = date_end - k * dt
  box      = trace_st.data_io.get_data_mcastle(centre_k, box_size, data_list)
  design   = trace_st.castle_core.get_MV_reduced_space(box, ...): the child at the centre node at t against the
             lag-1 values of the parents selected by the engine (get_mcastle_box), over all cells and times of the box
  groups   = (parent variable, sign, direction cluster) groups of pick_direction_then_weighted_delta (the groups that
             move the trajectory; the clustering does not depend on the random generator)

and trace_st.linearity.group_linearity_gain compares, for the |coefficient|-weighted group means, the linear model with the
same model plus cubic B-splines of every group mean and all pairwise products. The adjusted R^2 gain (column d_adjr2_group)
is the measure of non-linearity at that step. Output: steps_<case>.csv per case.

Usage: python LinearityCheck.py --outdir <dir> [--cases synthetic debby pinatubo pnw] [--n-steps 100] [--nproc 32]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import pickle
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS.parent))

from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from trace_st import retention  # noqa: E402
from trace_st.castle_core import get_MV_reduced_space  # noqa: E402
from trace_st.data_io import get_data_mcastle  # noqa: E402
from trace_st.linearity import group_linearity_gain  # noqa: E402
from trace_st.movement import pick_direction_then_weighted_delta  # noqa: E402
from trace_st.trajectory import get_mcastle_box  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = Path("/glade/derecho/scratch/jhayron/DataCaStLeBTs/ResultsRevision1")  # CHANGE if needed
RUNS = RESULTS / "linearity_runs"  # stored ensembles of each case (bundles of members: centres and child variables)
DEBBY_VORTICITY = (str(RESULTS / "debby_vorticity_rebuilt.nc"), "vo")  # (file, variable) of the Debby vorticity input
CASES = ["synthetic", "debby", "pinatubo", "pnw"]
RUN_DIRS = dict(synthetic=[RUNS / "synthetic"], debby=[RUNS / "debby_part0", RUNS / "debby_part1"],
                pinatubo=[RUNS / "pinatubo"], pnw=[RUNS / "pnw"])


def load_script(name):
    spec = importlib.util.spec_from_file_location("case_script", SCRIPTS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_case(case):
    """Returns ({alpha_mix or None: full_data}, date_end)."""
    if case == "synthetic":
        mod = load_script("3_SyntheticRuns_Multivariate.py")
        data = {}
        for a in mod.ALPHA_MIX_GRID:
            c = mod.build_multivariate_case(alpha_mix=float(a), T=40, N_inject=8, seed=mod.GLOBAL_SEED)
            data[float(a)] = c["full_data_run"]
        return data, c["date_end"]
    if case == "debby":
        c = load_script("5_DebbyRuns.py").build_case_debby(vo_input=DEBBY_VORTICITY)
    elif case == "pinatubo":
        c = load_script("6_PinatuboRuns.py").build_case_pinatubo()
    else:
        c = load_script("8_HW_PNW21_Runs_v2.py").build_case_pnw()
    return {None: c["full_data"].load()}, c["date_end"]


# -----------------------------------------------------------------------------
# Sampling of tracing steps
# -----------------------------------------------------------------------------
def members_from_npz(npz):
    z = np.load(npz)
    out = []
    for m in range(z["centers"].shape[0]):
        n = int(z["lengths"][m])
        if int(z["ok"][m]) == 1 and n >= 2:
            out.append((m, z["centers"][m, :n].astype(float), z["parents"][m, :n].astype(int)))
    return out


def csv_final_or_snapshot(folder, stem):
    f = folder / f"{stem}_final.csv"
    return pd.read_csv(f if f.exists() else folder / f"{stem}_snapshot.csv")


def config_pool(case):
    """List of (config id, alpha_mix or None, run directory) with the linear rule that pass the retention rule."""
    dirs = RUN_DIRS[case]
    if case == "synthetic":
        df = csv_final_or_snapshot(dirs[0], "results_alphas")
        df = df[(df.n_ok > 0) & (df.prob_rule == "linear")]
        return [(int(t), float(a), dirs[0]) for t, a in zip(df.trial_id, df.alpha_mix)]
    if case in ("debby", "pinatubo"):
        parts = []
        for d in dirs:
            j = csv_final_or_snapshot(d, "results_jobs")
            j["_dir"] = str(d)
            parts.append(j)
        j = pd.concat(parts, ignore_index=True).drop_duplicates("trial_id")
        sel = j[(j["prob_rule"] == "linear") & retention.retained_case(case, j)]
        return [(int(t), None, Path(d)) for t, d in zip(sel.trial_id, sel["_dir"])]
    d = dirs[0]
    p = pd.read_csv(d / "hyperparam_search_summary.csv")
    p["prob_rule"] = [json.load(open(d / f"run_{int(i):04d}" / "params.json"))["prob_rule"] for i in p.run_id]
    sel = p[(p["prob_rule"] == "linear") & retention.retained_case("pnw", p)]
    return [(int(t), None, d) for t in sel.run_id]


def load_members(case, tid, alpha, d):
    """(params, [(member, centres, child variables)]) of one configuration."""
    if case == "synthetic":
        stem = f"trial_{tid:05d}_alpha_{str(alpha).replace('.', 'p')}"
        return json.load(open(d / "bundles" / f"{stem}.json"))["params"], members_from_npz(d / "bundles" / f"{stem}.npz")
    if case == "debby":
        stem = d / "bundles" / f"debby_trial_{tid:05d}"
        return json.load(open(stem.with_suffix(".json")))["params"], members_from_npz(stem.with_suffix(".npz"))
    if case == "pinatubo":
        b = sorted((d / "bundles").glob(f"*trial_{tid:05d}.json"))[0]
        return json.load(open(b))["params"], members_from_npz(b.with_suffix(".npz"))
    rd = d / f"run_{tid:04d}"
    res = pickle.load(open(rd / "ensemble_results.pkl", "rb"))
    members = [(int(r["member_id"]), np.asarray(r["centers"], float), np.asarray(r["parents"], int))
               for r in res if r["success"] and r["centers"] is not None and len(r["centers"]) >= 2]
    return json.load(open(rd / "params.json")), members


def sample_steps(case, n, rng):
    """n steps: random configuration, random successful member, random executed step k (0 .. length - 2)."""
    pool = config_pool(case)
    rows, cache = [], {}
    while len(rows) < n:
        tid, alpha, d = pool[int(rng.integers(len(pool)))]
        if (tid, alpha) not in cache:
            cache[(tid, alpha)] = load_members(case, tid, alpha, d)
        params, members = cache[(tid, alpha)]
        if not members:
            continue
        m, centers, parents = members[int(rng.integers(len(members)))]
        k = int(rng.integers(len(parents) - 1))
        rows.append(dict(case=case, config=tid, alpha_mix=alpha, member=m, k=k, lat=float(centers[k, 0]),
                         lon=float(centers[k, 1]), child=int(parents[k]), params=params))
    return rows, len(pool)


# -----------------------------------------------------------------------------
# One step: rebuild the regression and compute the gain
# -----------------------------------------------------------------------------
def step_design(job, full_data, date_end):
    """Rebuild what the engine saw at a sampled step.

    Returns (X, y, coef, labels, n_parents): lag-1 values of the selected parents (n, n_parents), child at t (n,),
    link strengths, direction-group id of each parent (-1 = none). X is None when the engine selected no parent."""
    params = job["params"]
    dt = pd.to_timedelta(params["timeres"])
    de = pd.to_datetime(date_end) - job["k"] * dt
    win = full_data.sel(time=slice(de - pd.to_timedelta(params["timewindow"]) + dt, de))
    var_list = list(full_data["var"].values)
    try:
        data_list = [win.sel(var=v).drop_vars("var") for v in var_list]
    except Exception:
        data_list = [win.sel(var=v) for v in var_list]
    r = int(params["radius"])
    center = [job["lat"], job["lon"] % 360.0]
    child = int(job["child"])
    out = get_mcastle_box(center, float(params["box_size"]), data_list, radius=r, child_variable=child,
                          cd_method=str(params.get("cd_method", "pcmci")).lower(), cd_kwargs=params.get("cd_kwargs"),
                          strength_mode=str(params.get("strength_mode", "native")))
    stencil = (2 * r + 1) ** 2
    rows, columns = [], []
    for p in range(1, len(data_list) + 1):
        g, vals = out[f"p{p}_c{child}"]
        for a, b, c in zip(*np.where(g == "-->")):
            rows.append((f"p{p}_c{child}", float(vals[a, b, c]), (int(a), int(b), int(c))))
            columns.append((p - 1) * stencil + int(a))
    if not rows:
        return None, None, None, None, 0

    # lag-1 design over all cells and times of the box (pairs within each cell)
    box = get_data_mcastle(center, float(params["box_size"]), data_list)
    RS = get_MV_reduced_space(box, dependencies_wrap=False, y_ascending=True, radius=r).astype(float)
    T = int(box.shape[-1])
    cells = RS.shape[0] // T
    idx = np.arange(cells * T).reshape(cells, T)
    src, dst = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    y = RS[dst, (child - 1) * stencil + stencil // 2]
    X = RS[src][:, columns]

    # direction groups of the selected parents
    cand = pd.DataFrame(rows, columns=["vars", "causal_value", "position"])
    cand["causal_value_abs"] = cand["causal_value"].abs()
    *_, df_groups = pick_direction_then_weighted_delta(
        cand, radius=r, spaceres=float(params["spaceres"]), eps=float(params.get("eps_dbscan", 0.5)),
        min_samples=int(params.get("min_samples_dbscan", 3)), montecarlo=False,
        prefer_sign=str(params.get("prefer_sign", "auto")), alpha=float(params.get("alpha", 2.0)),
        score_mode=str(params.get("score_mode", "sum_over_n")), gamma=float(params.get("gamma", 0.5)),
        winner_summary=str(params.get("winner_summary", "mean")))
    labels = df_groups["cluster_global"].reindex(cand.index).fillna(-1).astype(int).values
    return X, y, cand["causal_value"].to_numpy(float), labels, len(rows)


WG = {}  # worker globals: data of the case


def analyse_step(job):
    t0 = time.time()
    base = dict(case=job["case"], config=job["config"], alpha_mix=job["alpha_mix"], member=job["member"], k=job["k"],
                lat=job["lat"], lon=job["lon"], child=job["child"])
    try:
        X, y, coef, labels, n_parents = step_design(job, WG["full_data"][job["alpha_mix"]], WG["date_end"])
        base["n_parents"] = n_parents
        if X is None:
            return dict(base, status="no_parents", sec=time.time() - t0)
        base["n_obs"] = len(y)
        if np.std(y) < 1e-12:
            return dict(base, status="const_child", sec=time.time() - t0)
        res = group_linearity_gain(X, y, coef, labels)
        if res is None:
            return dict(base, status="too_few_observations", d_adjr2_group=np.nan, sec=time.time() - t0)
        return dict(base, status="ok", groups_used_g=res["groups_used"], adjr2_glin=res["adjr2_linear"],
                    adjr2_gspl=res["adjr2_spline"], d_adjr2_group=res["gain"], dbic_group=res["dbic"], sec=time.time() - t0)
    except Exception as e:
        return dict(base, status="error", error=repr(e) + traceback.format_exc()[-800:], sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--cases", nargs="+", default=CASES, choices=CASES)
    ap.add_argument("--n-steps", type=int, default=100)
    ap.add_argument("--nproc", type=int, default=32)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        t0 = time.time()
        jobs, n_pool = sample_steps(case, args.n_steps, np.random.default_rng(0))
        print(f"[{case}] {len(jobs)} steps sampled from {n_pool} configurations", flush=True)
        WG["full_data"], WG["date_end"] = load_case(case)
        with mp.get_context("fork").Pool(args.nproc) as pool:
            res = pool.map(analyse_step, jobs, chunksize=1)
        df = pd.DataFrame(res)
        df.to_csv(outdir / f"steps_{case}.csv", index=False)
        g = df["d_adjr2_group"].dropna()
        print(f"[{case}] done in {time.time() - t0:.0f} s; status {df.status.value_counts().to_dict()}; adjusted R2 gain: "
              f"median {g.median():.4f}, IQR {g.quantile(.25):.4f} to {g.quantile(.75):.4f} (n = {len(g)})", flush=True)


if __name__ == "__main__":
    main()
