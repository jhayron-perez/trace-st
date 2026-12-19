# Supplementary analysis: effect of the Elastic-Net penalty on the local causal graph (Mount Pinatubo).
#
# The stored Pinatubo ensembles keep only the centres and the parent variable of each tracing step, not the
# regression coefficients. Five configurations of the final ensembles are therefore chosen at random (seed 0,
# configurations whose member 0 has at least four stored centres), and member 0 of each is re-run for three steps with its
# stored parameters and random seed (the centres and parents must reproduce the stored bundle). At each of the three
# steps the same region, time window and child variable are refit with three penalties: the configuration's own
# (paper) penalty and two weak penalties (regularization strength 10^-2.5, l1 ratio 0.1 and 0.01); every other
# hyperparameter is unchanged. No ensembles are run. Output: fits.csv (one row per fit) and coefs.npz (coefficients,
# variable x stencil cell), read by S10_PinatuboPenalty.ipynb.

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import copy
import json
import time
import argparse
import importlib.util
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Project import
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trace_st import castle_core as cc, decoy, retention, trajectory  # noqa: E402
from trace_st.data_io import get_data_mcastle  # noqa: E402

# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
N_CONFIGS = 5
N_STEPS = 3
EXTRA_VARS = "TMSO203,BURDENSO403,T050"
SETTINGS = {"paper": None, "weak_a": (10 ** -2.5, 0.1), "weak_b": (10 ** -2.5, 1e-2)}   # (lambda_a, l1_ratio)


def load_case(typical_field_pool):
    """Case definition of 6_PinatuboRuns.py with the extra variables and the random typical field of the final runs."""
    os.environ["TST_PINATUBO_EXTRA"] = EXTRA_VARS
    os.environ["TST_PINATUBO_DECOY"] = str(typical_field_pool)
    spec = importlib.util.spec_from_file_location("pinatubo_runs", Path(__file__).resolve().parent.parent / "6_PinatuboRuns.py")
    runs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runs)
    return runs, runs.build_case_pinatubo()


def choose_configs(trial_dir, seed=0):
    """N_CONFIGS configurations, random among the retained final runs whose member 0 has a stored track of >= N_STEPS + 1 centres."""
    jobs = pd.read_csv(trial_dir / "results_jobs_final.csv")
    ids = sorted(jobs.loc[retention.retained_case("pinatubo", jobs), "trial_id"].astype(int))
    chosen = []
    for i in [int(i) for i in np.random.default_rng(seed).permutation(ids)]:
        z = np.load(trial_dir / "bundles" / f"pinatubo_trial_{i:05d}.npz", allow_pickle=True)
        if int(z["lengths"][0]) >= N_STEPS + 1 and bool(z["ok"][0]):
            chosen.append(i)
        if len(chosen) == N_CONFIGS:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial-dir", type=Path, required=True, help="Final Pinatubo ensembles (results_jobs_final.csv, bundles/)")
    ap.add_argument("--typical-field-pool", type=Path, required=True, help="Pool of random typical fields used in the final runs")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--n-workers", type=int, default=14)
    ap.add_argument("--cap-seconds", type=float, default=600.0, help="Cap on the wallclock of one fit")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    runs, case = load_case(args.typical_field_pool)
    full_data = decoy.with_decoy(case["full_data"], case["decoy_pool"], 0)
    var_names = list(case["var_names"])
    chosen = choose_configs(args.trial_dir)
    print("configurations:", chosen, flush=True)

    ctx = {}
    for cid in chosen:
        bundle = json.load(open(args.trial_dir / "bundles" / f"pinatubo_trial_{cid:05d}.json"))
        z = np.load(args.trial_dir / "bundles" / f"pinatubo_trial_{cid:05d}.npz", allow_pickle=True)
        seed0 = int(np.random.default_rng(int(runs.SEARCH_SEED + 1000 * cid)).integers(0, 2_000_000_000))   # seed of member 0
        ctx[cid] = dict(params=bundle["params"], seed=seed0, centers=np.asarray(z["centers"][0], float),
                        parents=np.asarray(z["parents"][0], int))

    # Regression check: the first N_STEPS steps of member 0 reproduce the stored centres and parents.
    for cid in chosen:
        c = ctx[cid]
        p = copy.deepcopy(c["params"])
        p["starting_lat"], p["starting_lon"] = float(case["event_lat"]), float(case["event_lon_0360"])
        p["seed"], p["n_steps_time"] = c["seed"], N_STEPS
        np.random.seed(c["seed"])
        out = trajectory.run_track(full_data, p, date_end=case["date_end"], return_debug=False, return_cluster_summaries=False)
        ce, pa = np.asarray(out["centers"], float), np.asarray(out["parents"], int)
        same = (len(ce) >= N_STEPS + 1 and np.allclose(ce[:N_STEPS + 1], c["centers"][:N_STEPS + 1], atol=1e-3)
                and np.array_equal(pa[:N_STEPS + 1], c["parents"][:N_STEPS + 1]))
        print("regression", cid, "identical" if same else "DIFFERENT", flush=True)
        if not same:
            sys.exit("re-run does not reproduce the stored bundle")

    def one_fit(cid, step, setting):
        c = ctx[cid]
        p = c["params"]
        kw = dict(p["cd_kwargs"])
        if SETTINGS[setting] is not None:
            kw["lambda_a"], kw["l1_ratio"] = SETTINGS[setting]
        r = int(p["radius"])
        dt = pd.to_timedelta(p["timeres"])
        date_end = pd.Timestamp(case["date_end"]) - step * dt
        window = full_data.sel(time=slice(date_end - pd.to_timedelta(p["timewindow"]) + dt, date_end))
        data_list = [window.sel(var=v).drop_vars("var") for v in var_names]
        box = get_data_mcastle([float(c["centers"][step][0]), float(c["centers"][step][1])], float(p["box_size"]), data_list)
        child = int(c["parents"][step])
        t0 = time.perf_counter()
        res = cc.mv_CaStLe_GRANGER(box, min_tau=1, y_ascending=True, radius=r, dependencies_wrap=False,
                                   child_variable=child, verbose=0, **kw)
        wall = time.perf_counter() - t0
        graph, val = res["graph"], res["val_matrix"]
        cells = (2 * r + 1) ** 2
        centre = res["center_nodes"][0]
        coef = np.zeros((len(var_names), cells))
        for v in range(len(var_names)):
            sl = slice(v * cells, (v + 1) * cells)
            coef[v] = np.where(graph[sl, centre, 1] == "-->", val[sl, centre, 1], 0.0)
        return coef, wall, child, kw["lambda_a"], kw["l1_ratio"]

    def worker(conn, job):
        try:
            conn.send(("ok",) + one_fit(*job))
        except Exception as e:  # noqa: BLE001
            conn.send(("error", repr(e)))
        conn.close()

    # Fits run in parallel, one process per fit, with a cap on the wallclock of each fit.
    jobs = [(cid, st, s) for cid in chosen for st in range(N_STEPS) for s in SETTINGS]
    mp_ctx = mp.get_context("fork")
    queue, running, results = list(jobs), [], {}
    while queue or running:
        while queue and len(running) < args.n_workers:
            j = queue.pop(0)
            recv, send = mp_ctx.Pipe(duplex=False)
            pr = mp_ctx.Process(target=worker, args=(send, j))
            pr.start()
            send.close()
            running.append((j, pr, recv, time.time()))
        for it in list(running):
            j, pr, recv, t0 = it
            if recv.poll(0.2):
                results[j] = recv.recv()
                pr.join()
                running.remove(it)
            elif time.time() - t0 > args.cap_seconds:
                pr.terminate()
                pr.join()
                results[j] = ("timeout", args.cap_seconds)
                running.remove(it)
            elif not pr.is_alive():
                results[j] = ("error", "process died")
                running.remove(it)

    rows, coefs = [], {}
    for (cid, st, s), res in sorted(results.items()):
        p = ctx[cid]["params"]
        row = dict(config=cid, step=st, setting=s, radius=int(p["radius"]), box=int(p["box_size"]), child=int(ctx[cid]["parents"][st]),
                   child_name=var_names[int(ctx[cid]["parents"][st]) - 1])
        if res[0] != "ok":
            rows.append(dict(row, status=res[0]))
            continue
        _, coef, wall, child, lam, l1 = res
        rows.append(dict(row, status="ok", lambda_a=lam, l1_ratio=l1, wall_s=wall, n_nonzero=int((coef != 0).sum()), n_cells=coef.shape[1]))
        coefs[f"{cid}_{st}_{s}"] = coef
    pd.DataFrame(rows).to_csv(args.outdir / "fits.csv", index=False)
    np.savez_compressed(args.outdir / "coefs.npz", **coefs)
    print("fits written:", len(rows), flush=True)


if __name__ == "__main__":
    main()
