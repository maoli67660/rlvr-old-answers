"""Does the original answer survive RLVR better than other *consistent* wrong answers?

Proxy for a consistent error (as opposed to a slip): a wrong answer the base model gives in at least K of its 8
selection samples (samples 1-8). The rows are those of freq_regression.py (every candidate wrong answer of every
perturbed item, outcome counted on samples 9-16), restricted to candidates with c1 >= K, so the original answer is
compared only with other answers the base model gives as consistently. The model is the conditional Poisson of
freq_regression.py with x = is_orig (the sibling answer, when it qualifies, counts as a control). Six public pairs,
equal-weight mean of log coefficients under one joint problem bootstrap. Exploratory (added 2026-11-25).

    EXTRACT=<rule> uv run python bench/consistent_control.py   -> results/consistent_control[_<rule>].json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_regression as F  # noqa: E402
import selection as S  # noqa: E402
from robust_stats import PUBLIC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / ("consistent_control.json" if S.EXTRACT == "srl" else f"consistent_control_{S.EXTRACT}.json")
KS = (3, 4, 5)  # of 8 selection samples


def design(rows, k):
    rows = [r for r in rows if r[1] >= k and r[4] + r[6] > 0]
    items = sorted({r[0] for r in rows})
    ix = {it: n for n, it in enumerate(items)}
    return {"items": items, "item": np.array([ix[r[0]] for r in rows]),
            "X": np.array([[float(r[2])] for r in rows]),
            "T": np.array([r[4] + r[6] for r in rows], float), "y": np.array([r[6] for r in rows], float),
            "off": np.log(np.array([r[7] / r[5] for r in rows])),
            "n_orig": sum(r[2] for r in rows), "n_ctrl": sum(not r[2] for r in rows)}


def coef(d, w=None):
    if d["n_orig"] == 0 or d["n_ctrl"] == 0:
        return np.nan
    rw = None if w is None else w[d["item"]]
    return F.fit(d["X"], d["y"], d["T"], d["off"], w=rw)[1]


def main(n_boot=1000):
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    nums = sorted({k[1].split("-", 1)[1] for k in probs if k[0] in S.SETS})
    rng = np.random.default_rng(0)
    draws = [rng.choice(nums, len(nums)) for _ in range(n_boot)]
    pub = {p[0] for p in PUBLIC}
    res, boots, all_rows = {}, {}, {}
    for name, bstem, rstem in S.PAIRS:
        if name not in pub:
            continue
        B, R = S.load(bstem), S.load(rstem)
        rows = all_rows[name] = F.rows_for(B, R, S.targets(probs, B), probs)
        res[name] = {}
        for k in KS:
            d = design(rows, k)
            est = coef(d)
            bs = np.array([coef(d, F.item_weights(d["items"], dr)) for dr in draws])
            boots[(name, k)] = bs
            ci = np.exp(np.nanquantile(bs, [.025, .975])).tolist() if np.isfinite(bs).any() else [np.nan, np.nan]
            res[name][k] = {"est": float(np.exp(est)), "ci": ci, "est_log": float(est),
                            "n_orig": int(d["n_orig"]), "n_ctrl": int(d["n_ctrl"])}
            print(f"{name:28s} K>={k}: orig {d['n_orig']:3d} ctrl {d['n_ctrl']:4d}  x{np.exp(est):.2f} "
                  f"[{ci[0]:.2f},{ci[1]:.2f}]", flush=True)
    pooled = {}
    for k in KS:
        names = [n for n in res if np.isfinite(res[n][k]["est_log"])]
        est = np.mean([res[n][k]["est_log"] for n in names])
        bs = np.nanmean([boots[(n, k)] for n in names], axis=0)
        pooled[k] = {"est": float(np.exp(est)), "ci": np.exp(np.nanquantile(bs, [.025, .975])).tolist(),
                     "n_orig": sum(res[n][k]["n_orig"] for n in names),
                     "n_ctrl": sum(res[n][k]["n_ctrl"] for n in names), "pairs": names}
        print(f"POOLED K>={k}: x{pooled[k]['est']:.2f} {np.round(pooled[k]['ci'], 2).tolist()} "
              f"(orig rows {pooled[k]['n_orig']}, control rows {pooled[k]['n_ctrl']}, {len(names)} pairs)", flush=True)
    # one regression over the rows of all six pairs, with a separate intercept per pair (rows pooled, so pairs with
    # few consistent original answers carry little weight instead of an unstable log coefficient)
    stacked = {}
    for k in KS:
        ds = [(n, design(all_rows[n], k)) for n in res]
        X = np.vstack([np.column_stack([np.tile(np.eye(len(ds))[i, 1:], (len(d["y"]), 1)), d["X"]]) for i, (n, d) in enumerate(ds)])
        cat = lambda key: np.concatenate([d[key] for _, d in ds])
        items = [it for _, d in ds for it in (d["items"][j] for j in d["item"])]
        y, T, off = cat("y"), cat("T"), cat("off")
        num = np.array([it[1].split("-", 1)[1] for it in items])
        fitc = lambda w=None: F.fit(X, y, T, off, w=w)[-1]
        est = fitc()
        bs = []
        for dr in draws:
            cnt = dict(zip(*np.unique(dr, return_counts=True)))
            bs.append(fitc(np.array([cnt.get(x, 0) for x in num], float)))
        stacked[k] = {"est": float(np.exp(est)), "ci": np.exp(np.nanquantile(bs, [.025, .975])).tolist(),
                      "ci_bonf3": np.exp(np.nanquantile(bs, [.025 / 3, 1 - .025 / 3])).tolist(),
                      "n_orig": int(X[:, -1].sum()), "n_ctrl": int(len(y) - X[:, -1].sum()),
                      "n_orig_items": len({items[j] for j in np.flatnonzero(X[:, -1])})}
        print(f"STACKED K>={k}: x{stacked[k]['est']:.2f} {np.round(stacked[k]['ci'], 2).tolist()} "
              f"(orig rows {stacked[k]['n_orig']}, control rows {stacked[k]['n_ctrl']})", flush=True)
    OUT.write_text(json.dumps({"pairs": res, "pooled_public": pooled, "stacked": stacked}, indent=1, default=float))


def stacked_est(rows_by_pair, k):
    ds = [design(r, k) for r in rows_by_pair]
    ds = [d for d in ds if len(d["y"])]
    X = np.vstack([np.column_stack([np.tile(np.eye(len(ds))[i, 1:], (len(d["y"]), 1)), d["X"]]) for i, d in enumerate(ds)])
    cat = lambda key: np.concatenate([d[key] for d in ds])
    return F.fit(X, cat("y"), cat("T"), cat("off"))[-1] if X[:, -1].sum() else np.nan


def null(n_split=50):
    """base-vs-base splits of robust_stats.split (6 selection samples, so K of 8 becomes round(K * 6 / 8)); true ratio 1"""
    from robust_stats import split, split_rng
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    Bs = [S.load(bstem) for _, bstem, _ in PUBLIC]
    est = {k: [] for k in KS}
    for j in range(n_split):
        rows = []
        for B in Bs:
            pb, pr = split(B, split_rng(j))
            rows.append(F.rows_for(pb, pr, S.targets(probs, pb), probs))
        for k in KS:
            est[k].append(stacked_est(rows, round(k * 6 / 8)))
        print(j, {k: round(float(np.exp(v[-1])), 2) for k, v in est.items()}, flush=True)
    res = {k: {"mean_ratio": float(np.exp(np.nanmean(v))), "sd_log": float(np.nanstd(v)), "n": len(v)} for k, v in est.items()}
    print("NULL", res, flush=True)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["null"] = res
    OUT.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    null() if sys.argv[1:] == ["null"] else main()
