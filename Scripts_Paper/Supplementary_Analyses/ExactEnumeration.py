"""Exact enumeration of the TraCE-ST selection tree compared with Monte Carlo ensembles (Supplementary Fig. S13).

Three-variable synthetic case (alpha_mix = 0.6), the first configurations drawn by 3_SyntheticRuns_Multivariate.py
(seed 11), linear selection rule (probability proportional to the group score) and n_steps_time = N.

1. Exact tree. Starting from the event, every node is expanded with the body of trace_st.trajectory.run_track for one
   step (same window, same get_mcastle_box call, same candidate table, same pick_direction_then_weighted_delta call).
   The only difference is the random generator: a stand-in records the clusters and probabilities passed to
   rng.choice in the selection and then forces each candidate cluster in turn. A child state has probability
   prob(parent) * S_c / sum(S). Children of all nodes at the same depth with the same (lat, lon, child variable,
   terminal flag) are merged (exact: the process is Markov in that state, the date being fixed by the depth).
2. Monte Carlo. A member with seed s is a walk on the stored tree with np.random.default_rng(s).choice(clusters, p=probs)
   at every node (the only random draw in run_track). This is asserted against real run_track calls for a few
   members per configuration before any Monte Carlo number is produced.
3. For every lag k = 1..N: the share of each variable (with an "absent" category for tracks that stopped earlier) and
   the box density of 3_SyntheticRuns_Multivariate.py (_accumulate_density_box, per variable, normalised jointly).
   Errors are total-variation distances, TV = 0.5 * L1, between each Monte Carlo ensemble and the exact distribution.

Outputs (in --outdir): configs.csv, tree_sizes.csv, mc_errors.csv, summary.csv.

Usage: python ExactEnumeration.py --outdir <dir> [--nproc 64] [--n-steps 4] [--configs 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS.parent))

from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from trace_st.movement import pick_direction_then_weighted_delta, snap_delta_to_stencil  # noqa: E402
from trace_st.trajectory import get_mcastle_box, run_track  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_script(name):
    spec = importlib.util.spec_from_file_location("synthetic_runs", SCRIPTS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SR = load_script("3_SyntheticRuns_Multivariate.py")

ALPHA_MIX = 0.6
ALPHA_J = SR.ALPHA_MIX_GRID.index(ALPHA_MIX)
M_LIST = [10, 30, 100, 300]
CONFIG_KEYS = ["timewindow", "box_size", "radius", "eps_dbscan", "score_mode", "alpha", "beta_softmax", "lambda_a", "l1_ratio"]


class ForcedRng:
    """Stand-in for np.random.Generator (only .choice is used): records (clusters, p) and returns the forced cluster."""

    def __init__(self, forced=None):
        self.forced = forced
        self.calls = []

    def choice(self, clusters, p=None):
        clusters = np.asarray(clusters)
        self.calls.append((clusters.copy(), np.asarray(p, dtype=float).copy()))
        return clusters[0] if self.forced is None else self.forced


# -----------------------------------------------------------------------------
# One run_track step with branching
# -----------------------------------------------------------------------------
G = {}  # worker globals: data and unpacked parameters per configuration


def _unpack(params):
    return dict(
        timeres=params["timeres"], spaceres=float(params["spaceres"]), box_size=float(params["box_size"]),
        r=int(params["radius"]), timewindow=params["timewindow"],
        montecarlo=bool(params.get("montecarlo", False)),
        beta_softmax=100.0 if params.get("beta_softmax", 100.0) is None else float(params.get("beta_softmax", 100.0)),
        prob_rule=str(params.get("prob_rule", "linear")), strength_mode=str(params.get("strength_mode", "native")),
        eps=float(params.get("eps_dbscan", 0.5)), min_samples=int(params.get("min_samples_dbscan", 3)),
        snap_to_grid=bool(params.get("snap_to_grid", True)),
        score_mode=str(params.get("score_mode", "sum_over_n")), gamma=float(params.get("gamma", 0.5)),
        alpha=float(params.get("alpha", 2.0)), prefer_sign=str(params.get("prefer_sign", "auto")),
        winner_summary=str(params.get("winner_summary", "mean")),
        cd_method=str(params.get("cd_method", "pcmci")).lower(), cd_kwargs=params.get("cd_kwargs", None),
    )


def _child_from_choice(list_candidates, chosen_sign, chosen_cluster, df_debug):
    """Child variable after the choice, as in run_track (averaging of winners)."""
    strongest = lambda: int(str(list_candidates.sort_values("causal_value_abs", ascending=False).iloc[0].vars)
                            .split("_")[0].replace("p", ""))
    if df_debug is None or len(df_debug) == 0 or chosen_cluster is None:
        return strongest()
    cluster_col = "cluster_global" if "cluster_global" in df_debug.columns else "cluster"
    df_ch = df_debug.copy()
    if chosen_sign == "pos":
        df_ch = df_ch[df_ch["sign"] == 1.0]
    elif chosen_sign == "neg":
        df_ch = df_ch[df_ch["sign"] == -1.0]
    df_ch = df_ch[df_ch[cluster_col] == chosen_cluster]
    if len(df_ch) == 0:
        return strongest()
    parents = df_ch["vars"].apply(lambda s: int(str(s).split("_")[0].replace("p", ""))).unique()
    if len(parents) != 1:
        raise ValueError(f"chosen cluster not unique in parent: {parents}")
    return int(parents[0])


def expand_state(args):
    """Expand one tree node, state = (lat, lon, child, date_end).

    Returns dict(status, clusters, probs, children=[(cluster, prob, lat, lon, child, out_of_domain)]);
    status is "ok", "stop_time", "stop_noparents" or "stop_cd".
    """
    cfg, lat, lon, child, date_end = args
    full_data = G["full_data"]
    P = G["unpacked"][cfg]
    dt_step = pd.to_timedelta(P["timeres"])
    expected_len = int(np.round(pd.to_timedelta(P["timewindow"]) / dt_step))
    date_end = pd.to_datetime(date_end)
    r = P["r"]
    current_center = [float(lat), float(lon)]
    current_child = int(child)

    date_start = date_end - pd.to_timedelta(P["timewindow"]) + dt_step
    full_data_win = full_data.sel(time=slice(date_start, date_end))
    if full_data_win.sizes.get("time", 0) < expected_len:
        return dict(status="stop_time", clusters=None, probs=None, children=[])
    var_list = list(full_data["var"].values)
    try:
        data_list = [full_data_win.sel(var=v).drop_vars("var") for v in var_list]
    except Exception:
        data_list = [full_data_win.sel(var=v) for v in var_list]
    try:
        output_mcastle = get_mcastle_box(current_center, P["box_size"], data_list, radius=r,
                                         child_variable=current_child, cd_method=P["cd_method"],
                                         cd_kwargs=P["cd_kwargs"], strength_mode=P["strength_mode"])
    except ValueError as e:
        if "No valid reference point" in str(e):
            return dict(status="stop_cd", clusters=None, probs=None, children=[])
        raise
    rows = []
    for p in range(1, len(data_list) + 1):
        g, vals = output_mcastle[f"p{p}_c{current_child}"]
        ii, jj, kk = np.where(g == "-->")
        for a, b, c in zip(ii, jj, kk):
            rows.append((f"p{p}_c{current_child}", float(vals[a, b, c]), (int(a), int(b), int(c))))
    if len(rows) == 0:
        return dict(status="stop_noparents", clusters=None, probs=None, children=[])
    list_candidates = pd.DataFrame(rows, columns=["vars", "causal_value", "position"])
    list_candidates["causal_value_abs"] = np.abs(list_candidates["causal_value"].to_numpy(dtype=float))

    kw = dict(radius=r, spaceres=P["spaceres"], eps=P["eps"], min_samples=P["min_samples"],
              montecarlo=P["montecarlo"], beta_softmax=P["beta_softmax"], prob_rule=P["prob_rule"],
              prefer_sign=P["prefer_sign"], alpha=P["alpha"], score_mode=P["score_mode"], gamma=P["gamma"],
              winner_summary=P["winner_summary"])

    recorder = ForcedRng(None)
    pick_direction_then_weighted_delta(list_candidates, rng=recorder, **kw)
    lat_coord = data_list[0].lat
    latmax, latmin = float(lat_coord.max()), float(lat_coord.min())

    def child_state(forced):
        rng = ForcedRng(forced)
        dlat, dlon, csign, ccl, dfd = pick_direction_then_weighted_delta(list_candidates, rng=rng, **kw)
        new_child = _child_from_choice(list_candidates, csign, ccl, dfd)
        if P["snap_to_grid"]:
            dlat, dlon = snap_delta_to_stencil(dlat, dlon, spaceres=P["spaceres"], radius=r)
        new_lat = float(current_center[0]) + float(dlat)
        new_lon = (float(current_center[1]) + float(dlon)) % 360.0
        out_of_domain = (new_lat + P["box_size"] / 2 > latmax) or (new_lat - P["box_size"] / 2 < latmin)
        return new_lat, new_lon, new_child, bool(out_of_domain)

    if len(recorder.calls) == 0:  # deterministic selection (no random draw)
        nl, nlo, nc, ood = child_state(None)
        return dict(status="ok", clusters=None, probs=None, children=[(None, 1.0, nl, nlo, nc, ood)])
    assert len(recorder.calls) == 1
    clusters, probs = recorder.calls[0]
    children = []
    for c, pc in zip(clusters, probs):
        if pc <= 0:
            continue
        nl, nlo, nc, ood = child_state(c)
        children.append((int(c), float(pc), nl, nlo, nc, ood))
    return dict(status="ok", clusters=clusters, probs=probs, children=children)


def _init_worker(full_data, unpacked, params_full):
    G["full_data"] = full_data
    G["unpacked"] = unpacked
    G["params_full"] = params_full


def state_key(lat, lon, child, terminal):
    return (round(float(lat), 9), round(float(lon), 9), int(child), bool(terminal))


# -----------------------------------------------------------------------------
# Tree construction
# -----------------------------------------------------------------------------
def build_tree(cfg, params, date_end0, n_steps, pool):
    """Returns (levels, expansions): levels[d] maps state key -> dict(prob, lat, lon, child, term, n_paths);
    expansions[d] maps the keys of the expanded states of depth d -> dict(status, clusters, probs, child_keys)."""
    dt_step = pd.to_timedelta(params["timeres"])
    lat0, lon0 = float(params["starting_lat"]), float(params["starting_lon"]) % 360.0
    k0 = state_key(lat0, lon0, params["child_of_interest"], False)
    levels = [{k0: dict(prob=1.0, lat=lat0, lon=lon0, child=int(params["child_of_interest"]), term=False, n_paths=1)}]
    expansions = []
    for d in range(n_steps):
        date_end = str(pd.to_datetime(date_end0) - d * dt_step)
        cur = levels[-1]
        to_expand = [k for k, v in cur.items() if not v["term"]]
        t0 = time.time()
        res = pool.map(expand_state, [(cfg, cur[k]["lat"], cur[k]["lon"], cur[k]["child"], date_end) for k in to_expand],
                       chunksize=1)
        exp_d, nxt = {}, {}
        for k, rr in zip(to_expand, res):
            node = cur[k]
            child_keys = []
            for (c, pc, nl, nlo, nc, ood) in rr["children"]:
                kk = state_key(nl, nlo, nc, ood)
                child_keys.append((c, kk))
                if kk not in nxt:
                    nxt[kk] = dict(prob=0.0, lat=nl, lon=nlo, child=nc, term=ood, n_paths=0)
                nxt[kk]["prob"] += node["prob"] * pc
                nxt[kk]["n_paths"] += node["n_paths"]
            exp_d[k] = dict(status=rr["status"], clusters=rr["clusters"], probs=rr["probs"], child_keys=child_keys)
        expansions.append(exp_d)
        levels.append(nxt)
        print(f"[configuration {cfg}] depth {d} -> {d + 1}: {len(to_expand)} states expanded in {time.time() - t0:.1f} s, "
              f"{len(nxt)} merged states, probability mass {sum(v['prob'] for v in nxt.values()):.6f}", flush=True)
    return levels, expansions


def walk(levels, expansions, seed, n_steps):
    """Path of a Monte Carlo member with the given seed (equivalent to run_track with params['seed'] = seed)."""
    rng = np.random.default_rng(int(seed))
    k = next(iter(levels[0]))
    path = [k]
    for d in range(n_steps):
        if k[3]:  # left the domain: run_track stops after appending this centre
            break
        e = expansions[d][k]
        if e["status"] != "ok":
            break
        if e["clusters"] is None:
            k = e["child_keys"][0][1]
        else:
            k = dict(e["child_keys"])[int(rng.choice(e["clusters"], p=e["probs"]))]
        path.append(k)
    return path


def _verify_member(args):
    """Real run_track call with params['seed'] = seed (as run_ensemble of the synthetic-run script)."""
    cfg, seed, date_end = args
    p = copy.deepcopy(G["params_full"][cfg])
    p["seed"] = int(seed)
    out = run_track(G["full_data"], p, date_end=date_end, return_debug=False, return_cluster_summaries=False)
    return np.asarray(out["centers"], dtype=float), np.asarray(out["parents"], dtype=int)


# -----------------------------------------------------------------------------
# Distributions and distances
# -----------------------------------------------------------------------------
def exact_distributions(levels, n_steps, nvar):
    """Per lag: share of each variable (index 0 = absent) and the distribution over (lat, lon, child) states."""
    out = []
    for k in range(n_steps + 1):
        joint, var = {}, np.zeros(nvar + 1)
        for kk, v in levels[k].items():
            key = (kk[0], kk[1], kk[2])
            joint[key] = joint.get(key, 0.0) + v["prob"]
            var[v["child"]] += v["prob"]
        var[0] = max(0.0, 1.0 - var[1:].sum())
        out.append(dict(var=var, joint=joint))
    return out


def mc_distributions(paths, n_steps, nvar):
    """Same quantities for an ensemble of paths (each member has weight 1/M)."""
    out, w = [], 1.0 / len(paths)
    for k in range(n_steps + 1):
        joint, var = {}, np.zeros(nvar + 1)
        for path in paths:
            if len(path) > k:
                kk = path[k]
                joint[(kk[0], kk[1], kk[2])] = joint.get((kk[0], kk[1], kk[2]), 0.0) + w
                var[kk[2]] += w
            else:
                var[0] += w
        out.append(dict(var=var, joint=joint))
    return out


class DensityCache:
    """Box density exactly as SR._accumulate_density_box, stored as index ranges (the masks are contiguous
    because xs and ys are sorted)."""

    def __init__(self, case, box_size, nvar):
        self.xs, self.ys = np.asarray(case["xs"]), np.asarray(case["ys"])
        self.half = box_size / 2.0
        self.nvar = nvar
        self.cache = {}
        for (yc, xc) in [(100.0, 100.0), (3.3, 197.1), (150.25, 12.7)]:  # check against the original function
            ref = np.zeros((len(self.ys), len(self.xs)))
            SR._accumulate_density_box(ref, self.xs, self.ys, np.array([[yc, xc]]), box_size)
            test = np.zeros_like(ref)
            y0, y1, x0, x1 = self.index_range(yc, xc)
            test[y0:y1, x0:x1] += 1.0
            assert np.array_equal(ref, test)

    def index_range(self, lat, lon):
        key = (lat, lon)
        if key not in self.cache:
            xm = np.where((self.xs >= lon - self.half) & (self.xs <= lon + self.half))[0]
            ym = np.where((self.ys >= lat - self.half) & (self.ys <= lat + self.half))[0]
            self.cache[key] = (0, 0, 0, 0) if len(xm) == 0 or len(ym) == 0 else (ym[0], ym[-1] + 1, xm[0], xm[-1] + 1)
        return self.cache[key]

    def density(self, joint):
        dens = np.zeros((self.nvar, len(self.ys), len(self.xs)))
        for (lat, lon, child), p in joint.items():
            y0, y1, x0, x1 = self.index_range(lat, lon)
            dens[child - 1, y0:y1, x0:x1] += p
        total = dens.sum()
        return dens / total if total > 0 else dens


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--nproc", type=int, default=64)
    ap.add_argument("--n-steps", type=int, default=4)
    ap.add_argument("--configs", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-replicates", type=int, default=10, help="independent Monte Carlo ensembles per configuration and size")
    ap.add_argument("--n-verify", type=int, default=8, help="run_track members per configuration for the equivalence check")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    N = int(args.n_steps)
    case = SR.build_multivariate_case(alpha_mix=ALPHA_MIX, T=40, N_inject=8, seed=SR.GLOBAL_SEED)
    full_data = case["full_data_run"]
    nvar = int(full_data.sizes["var"])
    jobs = dict(SR.build_multivar_jobs(n_trials=300, seed=SR.SEARCH_SEED))

    params_by_cfg, unpacked, cfg_rows = {}, {}, []
    for cfg in args.configs:
        trial = jobs[cfg]
        p = SR.build_params_from_trial_multivar(trial)
        drawn_rule = p["prob_rule"]
        p["prob_rule"] = "linear"
        p["n_steps_time"] = N
        p["starting_lat"] = float(case["event"][0])
        p["starting_lon"] = float(case["event"][1])
        params_by_cfg[cfg] = p
        unpacked[cfg] = _unpack(p)
        cfg_rows.append(dict(trial_id=cfg, original_prob_rule=drawn_rule, used_prob_rule="linear",
                             **{k: trial[k] for k in CONFIG_KEYS}))
    pd.DataFrame(cfg_rows).to_csv(outdir / "configs.csv", index=False)
    print(pd.DataFrame(cfg_rows).to_string(index=False), flush=True)

    pool = mp.get_context("fork").Pool(args.nproc, initializer=_init_worker, initargs=(full_data, unpacked, params_by_cfg))
    _init_worker(full_data, unpacked, params_by_cfg)

    rows_err, rows_tree = [], []
    for cfg in args.configs:
        p = params_by_cfg[cfg]
        t0 = time.time()
        levels, expansions = build_tree(cfg, p, case["date_end"], N, pool)
        t_tree = time.time() - t0

        # equivalence of the walk on the tree and run_track
        seeds = [int(x) for x in np.random.default_rng(999 + cfg).integers(0, 2_000_000_000, args.n_verify)]
        for s, (centers, parents) in zip(seeds, pool.map(_verify_member, [(cfg, s, case["date_end"]) for s in seeds], chunksize=1)):
            path = walk(levels, expansions, s, N)
            assert len(path) == len(centers), (cfg, s, len(path), len(centers))
            assert np.allclose(np.array([[k[0], k[1]] for k in path]), np.round(centers, 9), atol=1e-8), (cfg, s)
            assert np.array_equal(np.array([k[2] for k in path]), parents), (cfg, s)
        print(f"[configuration {cfg}] walk on the tree equals run_track for {len(seeds)} seeded members", flush=True)

        exact = exact_distributions(levels, N, nvar)
        dc = DensityCache(case, float(p["box_size"]), nvar)
        exact_dens = [dc.density(exact[k]["joint"]) for k in range(N + 1)]
        for k in range(N + 1):
            rows_tree.append(dict(trial_id=cfg, lag=k, n_states=len(levels[k]),
                                  n_unmerged_paths=int(sum(v["n_paths"] for v in levels[k].values())),
                                  mass=float(sum(v["prob"] for v in levels[k].values())), tree_seconds=t_tree))

        for M in M_LIST:
            for rep in range(args.n_replicates):
                rng_local = np.random.default_rng(int(SR.SEARCH_SEED + 1000 * cfg + ALPHA_J) * 1000 + 10 * M + rep)
                member_seeds = [int(rng_local.integers(0, 2_000_000_000)) for _ in range(M)]
                paths = [walk(levels, expansions, s, N) for s in member_seeds]
                mc = mc_distributions(paths, N, nvar)
                for k in range(1, N + 1):
                    rows_err.append(dict(
                        trial_id=cfg, M=M, rep=rep, lag=k,
                        tv_var=0.5 * float(np.abs(exact[k]["var"] - mc[k]["var"]).sum()),
                        tv_density=0.5 * float(np.abs(exact_dens[k] - dc.density(mc[k]["joint"])).sum())))
        print(f"[configuration {cfg}] done in {time.time() - t0:.1f} s", flush=True)
        pd.DataFrame(rows_err).to_csv(outdir / "mc_errors.csv", index=False)
        pd.DataFrame(rows_tree).to_csv(outdir / "tree_sizes.csv", index=False)
    pool.close()

    # error per configuration: mean over replicates, then mean over lags 1..N; summary over configurations
    err = pd.DataFrame(rows_err)
    per_cfg = err.groupby(["trial_id", "M", "lag"])[["tv_var", "tv_density"]].mean().groupby(["trial_id", "M"]).mean().reset_index()
    summary = []
    for metric in ["tv_var", "tv_density"]:
        med = per_cfg.groupby("M")[metric].median()
        lo, hi = per_cfg.groupby("M")[metric].min(), per_cfg.groupby("M")[metric].max()
        slope = np.polyfit(np.log(med.index.values), np.log(med.values), 1)[0]
        slopes_cfg = [np.polyfit(np.log(g.M.values), np.log(g[metric].values), 1)[0] for _, g in per_cfg.groupby("trial_id")]
        for M in med.index:
            summary.append(dict(metric=metric, M=int(M), median=float(med[M]), min=float(lo[M]), max=float(hi[M]),
                                slope_median=float(slope), slope_cfg_min=float(np.min(slopes_cfg)),
                                slope_cfg_max=float(np.max(slopes_cfg))))
    summary = pd.DataFrame(summary)
    summary.to_csv(outdir / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
