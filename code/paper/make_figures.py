"""Paper figures 1-6 from the graded samples and prefix-completion results.

    uv run python paper/make_figures.py      -> paper/figures/fig{1,2,3,4,5,6}.{pdf,png} + figures_data.json
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
SETS = ("math_p_simple", "math_p_hard")

# Reference palette (dataviz skill, light mode): one hue carries all data; text stays in ink.
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
BLUE, GRAY = "#2a78d6", "#8a8984"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans"})

# Base models whose prefix-completion file exists, with the pair used in stage 1/2.
PAIRS = [  # label, prefix stem, base samples, rl samples
    ("Qwen2.5-Math-7B", "Qwen__Qwen2.5-Math-7B", "s1_qmath_base", "s1_qmath_rl"),
    ("Qwen2.5-7B", "Qwen__Qwen2.5-7B", "s1_qwen7b_base", "s1_qwen7b_rl"),
    ("Llama-3.1-8B", "unsloth__Meta-Llama-3.1-8B", "s1_llama8b_base_all", "s1_llama8b_rl_all"),
    ("DeepSeek-Math-7B", "deepseek-ai__deepseek-math-7b-base", "s2_ds_base_all", "s2_ds_rl_all"),
]
CONTAM_MODELS = [  # label, prefix stem (figure 1)
    ("Qwen2.5-Math-7B", "Qwen__Qwen2.5-Math-7B"), ("Qwen2.5-7B", "Qwen__Qwen2.5-7B"),
    ("Qwen2.5-1.5B", "Qwen__Qwen2.5-1.5B"), ("OLMo-3-7B", "allenai__Olmo-3-1025-7B"),
    ("Llama-3.1-8B", "unsloth__Meta-Llama-3.1-8B"), ("Mistral-7B", "mistralai__Mistral-7B-v0.1"),
    ("DeepSeek-Math-7B", "deepseek-ai__deepseek-math-7b-base"),
]


def contamination(stem: str, group: str = "math_p_orig") -> tuple[float, int]:
    """Whitespace-insensitive verbatim completion rate (60% prefix, remainders >= 10 words)."""
    hits = n = 0
    for line in (ROOT / "results" / "prefix" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["group"] != group or r["ratio"] != 0.6 or r["n_ref_words"] < 10:
            continue
        ref, gen = re.sub(r"\s+", "", r["ref"]), re.sub(r"\s+", "", r["gen"])
        n += 1
        hits += gen[: len(ref)] == ref
    return hits / n, n


def per_problem(stem: str) -> dict[str, list[int]]:
    """problem_id -> [n, wrong, old-answer hits] on the perturbed sets (SimpleRL grading)."""
    d = defaultdict(lambda: [0, 0, 0])
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["set"] in SETS:
            p = d[r["id"].split("-", 1)[1]]
            p[0] += 1
            p[1] += not r["correct_srl"]
            p[2] += bool(r.get("orig_answer_hit_srl"))
    return d


def boot(base: dict, rl: dict, n_boot: int = 4000, seed: int = 0) -> dict:
    """Problem-level paired bootstrap of hit-rate-among-errors for base, RL, and their ratio."""
    ids = sorted(set(base) & set(rl))
    B, R = np.array([base[i] for i in ids], float), np.array([rl[i] for i in ids], float)
    rate = lambda X: X[:, 2].sum() / X[:, 1].sum()
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ids), len(ids))
        bs.append((rate(B[k]), rate(R[k])))
    bs = np.array(bs)
    ratio = bs[:, 1] / np.where(bs[:, 0] > 0, bs[:, 0], np.nan)
    q = lambda a: np.nanquantile(a, [0.025, 0.975]).tolist()
    return {"n_problems": len(ids), "base": rate(B), "base_ci": q(bs[:, 0]), "rl": rate(R), "rl_ci": q(bs[:, 1]),
            "ratio": rate(R) / rate(B), "ratio_ci": q(ratio)}


def fig1(data):
    rows = sorted(data["contamination"], key=lambda r: r["rate"])
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    y = np.arange(len(rows))
    ax.barh(y, [100 * r["rate"] for r in rows], height=0.62, color=BLUE)
    for i, r in enumerate(rows):
        ax.text(100 * r["rate"] + 1.2, i, f"{100 * r['rate']:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [r["model"] for r in rows], color=INK)
    ax.set_xlim(0, 85)
    ax.set_xlabel("Original problem reproduced verbatim (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


def fig2(data):
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    lo, hi = 0.8, 16
    xs = np.array([lo, 30])
    ax.plot(xs, xs, ls="--", color=GRAY, lw=1, label="y = x (no change)")
    ax.plot(xs, 1.6 * xs, ls="-", color=GRAY, lw=1, label="y = 1.6x")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK2, handlelength=2.2)
    place = {  # label anchor as multiples of the point, alignment
        "Qwen2.5-Math-7B": (1.2, 1.13, "left", "center"), "Qwen2.5-7B": (0.8, 0.82, "right", "center"),
        "Llama-3.1-8B": (1.16, 0.84, "left", "center"), "DeepSeek-Math-7B": (1.16, 1.2, "left", "center")}
    for p in data["pairs"]:
        x, y = 100 * p["base"], 100 * p["rl"]
        xe = [[x - 100 * p["base_ci"][0]], [100 * p["base_ci"][1] - x]]
        ye = [[y - 100 * p["rl_ci"][0]], [100 * p["rl_ci"][1] - y]]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", ms=6, color=BLUE, mec=SURFACE, mew=1.5,
                    ecolor=BLUE, elinewidth=1, capsize=0, zorder=3)
        fx, fy, ha, va = place[p["model"]]
        ax.text(x * fx, y * fy, f"{p['model']} ({100 * p['contamination']:.0f}%)", fontsize=7,
                color=INK, ha=ha, va=va, zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ticks = [1, 2, 5, 10]
    ax.set_xticks(ticks, [f"{t}%" for t in ticks]); ax.set_yticks(ticks, [f"{t}%" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(lo, 22); ax.set_ylim(lo, hi)
    ax.set_xlabel("Base model: old answer among errors")
    ax.set_ylabel("RLVR model: old answer among errors")
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def fig3(data):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.text(76, 1.03, "no amplification", color=INK2, fontsize=7.5, ha="right", va="bottom")
    for p in data["pairs"]:
        x, r = 100 * p["contamination"], p["ratio"]
        ax.errorbar(x, r, yerr=[[r - p["ratio_ci"][0]], [p["ratio_ci"][1] - r]], fmt="o", ms=6, color=BLUE,
                    mec=SURFACE, mew=1.5, ecolor=BLUE, elinewidth=1, capsize=0, zorder=3)
        dx, dy, ha = {"Qwen2.5-Math-7B": (0, 0.36, "center"), "Qwen2.5-7B": (2, 0, "left"),
                      "Llama-3.1-8B": (2.5, 0, "left"), "DeepSeek-Math-7B": (-1.5, 0.62, "left")}[p["model"]]
        ax.text(x + dx, r + dy, p["model"], fontsize=7, color=INK, ha=ha, va="center")
    ax.set_xlim(-4, 80); ax.set_ylim(0.8, 2.5)
    ax.set_xlabel("Contamination: original reproduced verbatim (%)")
    ax.set_ylabel("RLVR / base ratio")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def pooled(rows: list[dict]) -> tuple[float, float, float]:
    """DerSimonian-Laird random-effects pool of log ratios (SE recovered from the bootstrap CI)."""
    y = np.log([r["ratio"] for r in rows])
    w = 1 / (((np.log([r["ci"][1] for r in rows]) - np.log([r["ci"][0] for r in rows])) / 3.92) ** 2)
    yf = (w * y).sum() / w.sum()
    tau2 = max(0.0, (((w * (y - yf) ** 2).sum()) - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (1 / w + tau2)
    m, se = (wr * y).sum() / wr.sum(), wr.sum() ** -0.5
    return float(np.exp(m)), float(np.exp(m - 1.96 * se)), float(np.exp(m + 1.96 * se))


def fig4(data):
    """Forest plot: RLVR/base ratio for six pairs over three recipes, two ways of counting errors."""
    rec = json.loads((ROOT / "results" / "recipe2.json").read_text())
    names = list(dict.fromkeys(k.split("|")[0] for k in rec))
    variants = [("srl", "all responses", BLUE, BLUE), ("no-trunc", "finished responses only", SURFACE, BLUE)]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    rows = names + ["Pooled (random effects)"]
    ax.axvline(1, color=GRAY, ls="--", lw=1)
    for j, (v, label, face, edge) in enumerate(variants):
        pts = [rec[f"{n}|{v}"] for n in names]
        pts.append(dict(zip(("ratio", "lo", "hi"), pooled(pts))))
        data.setdefault("recipes", {})[v] = pts[-1]
        for i, r in enumerate(pts):
            lo, hi = r["ci"] if "ci" in r else (r["lo"], r["hi"])
            yy = i + (j - 0.5) * 0.3
            ax.plot([lo, hi], [yy, yy], color=BLUE, lw=1, zorder=2)
            ax.plot(r["ratio"], yy, "D" if i == len(names) else "o", ms=6, mfc=face, mec=edge, mew=1.5,
                    zorder=3, label=label if i == 0 else None)
    ax.set_yticks(range(len(rows)), rows, color=INK, fontsize=7.5)
    ax.invert_yaxis()
    ax.axhline(len(names) - 0.5, color=GRID, lw=0.8)
    ax.set_xscale("log")
    ticks = [0.5, 1, 1.5, 2, 3]
    ax.set_xticks(ticks, [f"×{t:g}" for t in ticks]); ax.minorticks_off()
    ax.set_xlim(0.6, 3.2)
    ax.set_xlabel("RLVR / base: old answer among errors")
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7, labelcolor=INK2)
    fig.tight_layout()
    return fig


def fig5(data):
    """Controlled training: share of ALL responses giving the old answer (ratio to the base model) by
    training step, with the two plausible-but-unfamiliar controls averaged over the R0/R1 runs."""
    cv = json.loads((ROOT / "results" / "selftrain_curves.json").read_text())
    runs = [("r0_s1", "R0: recipe unchanged, seed 1", BLUE, "-"), ("r0_s2", "R0: recipe unchanged, seed 2", BLUE, "--"),
            ("r1_s1", "R1: close matches removed, seed 1", "#B4621A", "-"), ("r1_s2", "R1: close matches removed, seed 2", "#B4621A", "--"),
            ("r3_s1", "R3: 100× KL penalty", "#3F8F5A", "-"), ("r2_s1", "R2: random reward", "#7B4FA0", "-")]
    fig, ax = plt.subplots(figsize=(4.8, 3.7))
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.axvspan(40, 102, color=GRID, alpha=0.45, lw=0, zorder=0)
    series = lambda run, key: sorted((v["step"], v[key]) for v in cv.values() if v["run"] == run)
    for run, label, col, ls in runs:
        pts = series(run, "orig")
        if pts:
            ax.plot([0] + [p[0] for p in pts], [1] + [p[1] for p in pts], ls, color=col, lw=1.6, marker="o", ms=3, label=label)
    for key_, label, ls in (("sibling", "sibling answer (average of R0, R1)", (0, (1, 1.5))),
                            ("modal", "most common wrong answer (average of R0, R1)", (0, (4, 2)))):
        by = {}
        for v in cv.values():
            if v["run"] in ("r0_s1", "r0_s2", "r1_s1", "r1_s2"):
                by.setdefault(v["step"], []).append(v[key_])
        st = sorted(by)
        ax.plot([0] + st, [1] + [np.mean(by[x]) for x in st], color="#8a8984", ls=ls, lw=1.6, label=label)
    ax.set_xlim(0, 102); ax.set_ylim(0.4, 2.2)
    ax.set_xlabel("training step (Qwen2.5-1.5B)")
    ax.set_ylabel("RLVR ratio")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.tight_layout()
    return fig


def fig6(data):
    """Figure 1. (a) Per public pair: RLVR ratio (share of all responses) of the old answer and two controls
    (results/selection.json). (b) Averaged over the six public pairs: the old answer's excess over each of the three controls, with 95% and Bonferroni (98.3%) intervals (results/robust_stats.json
    joint_public; equally common: results/freq_regression.json pooled_public strata)."""
    sel = json.loads((ROOT / "results" / "selection.json").read_text())
    jp = json.loads((ROOT / "results" / "robust_stats.json").read_text())["joint_public"]
    fr = json.loads((ROOT / "results" / "freq_regression.json").read_text())["pooled_public"]["strata"]
    rows = [("SimpleRL Qwen2.5-Math-7B", "SimpleRL Qwen2.5-Math-7B"), ("SimpleRL Qwen2.5-7B", "SimpleRL Qwen2.5-7B"),
            ("SimpleRL Llama-3.1-8B", "SimpleRL Llama-3.1-8B"), ("SimpleRL DeepSeek-Math-7B", "SimpleRL DeepSeek-Math-7B"),
            ("Oat-Zero Qwen2.5-Math-7B", "Oat-Zero Qwen2.5-Math-7B"), ("ORZ Qwen2.5-7B", "ORZ Qwen2.5-7B"),
            ("SimpleRL Qwen2.5-14B", "SimpleRL Qwen2.5-14B"), ("SimpleRL Qwen2.5-32B", "SimpleRL Qwen2.5-32B")]
    rows = [(lab, k) for lab, k in rows if k in sel]
    ORANGE = "#B4621A"
    marks = [("orig", "old answer", BLUE, "o", BLUE), ("sibling", "sibling answer", ORANGE, "s", SURFACE),
             ("modal", "most common wrong answer", GRAY, "D", SURFACE)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 3.5), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.06})
    ax.axvline(1, color=GRAY, ls="--", lw=1)
    for j, (key_, label, col, mk, face) in enumerate(marks):
        for i, (lab, k) in enumerate(rows):
            v = sel[k][key_]
            yy = i + (j - 1) * 0.25
            ax.plot(v["unc_ci"], [yy, yy], color=col, lw=1.1, zorder=2)
            ax.plot(v["unc"], yy, mk, ms=5.5, mfc=face, mec=col, mew=1.3, zorder=3, label=label if i == 0 else None)
    ax.set_yticks(range(len(rows)), [lab for lab, _ in rows], color=INK, fontsize=8.5)
    ax.invert_yaxis()
    ax.axhline(5.5, color=GRID, lw=0.8)
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [f"×{t:g}" for t in ticks], fontsize=8.5); ax.minorticks_off()
    ax.set_xlim(0.18, 5)
    ax.set_xlabel("RLVR ratio", fontsize=9)
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, frameon=False, fontsize=8, labelcolor=INK2,
              handletextpad=0.3)
    ax.set_title("(a) RLVR ratio in each pair", loc="left", fontsize=9.5, color=INK, pad=50)

    pooled = [("(i) vs most common wrong answer", jp["excess_modal"]["est"], jp["excess_modal"]["ci"],
               jp["excess_modal"]["ci_bonf3"], GRAY, "D", INK2),
              ("(ii) vs equally common wrong answers", fr["orig"][0], fr["orig"][1], fr["orig_bonf3"], GRAY, "^", INK2),
              ("(iii) vs sibling answer", jp["excess_sibling"]["est"], jp["excess_sibling"]["ci"],
               jp["excess_sibling"]["ci_bonf3"], ORANGE, "s", ORANGE)]
    bx.axvline(1, color=GRAY, ls="--", lw=1)
    for i, (lab, est, ci, cb, col, mk, face) in enumerate(pooled):
        bx.plot(cb, [i, i], color=col, lw=1.1, zorder=2)
        bx.plot(ci, [i, i], color=col, lw=3.2, solid_capstyle="butt", zorder=2)
        bx.plot(est, i, mk, ms=7, mfc=SURFACE, mec=col, mew=1.6, zorder=3)
        bx.text(cb[1] * 1.04, i, f"×{est:.2f}", va="center", fontsize=8.5, color=INK)
        bx.text(0.86, i - 0.3, lab, va="bottom", fontsize=8.5, color=INK)
    bx.set_yticks([])
    bx.set_ylim(len(pooled) - 0.6, -0.75)
    bx.set_xscale("log")
    bt = [1, 1.25, 1.6, 2]
    bx.set_xticks(bt, [f"×{t:g}" for t in bt], fontsize=8.5); bx.minorticks_off()
    bx.set_xlim(0.84, 2.7)
    bx.set_xlabel("excess, average of six public pairs", fontsize=9)
    bx.xaxis.grid(True, color=GRID, lw=0.6); bx.set_axisbelow(True)
    bx.spines["left"].set_visible(False)
    bx.set_title("(b) excess over each control", loc="left", fontsize=9.5, color=INK, pad=50)
    bx.text(0, 1.03, "thick: 95% CI\nthin: corrected for\nthree comparisons", transform=bx.transAxes, fontsize=8,
            color=INK2, va="bottom")
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"contamination": [], "pairs": []}
    for label, stem in CONTAM_MODELS:
        rate, n = contamination(stem)
        data["contamination"].append({"model": label, "rate": rate, "n": n})
    contam = {r["model"]: r["rate"] for r in data["contamination"]}
    for label, stem, b, r in PAIRS:
        res = boot(per_problem(b), per_problem(r))
        data["pairs"].append({"model": label, "contamination": contam[label], **res})
        print(f"{label:17s} contam {100 * contam[label]:5.1f}%  base {100 * res['base']:.2f}%  rl {100 * res['rl']:.2f}%  "
              f"ratio x{res['ratio']:.2f} [{res['ratio_ci'][0]:.2f}, {res['ratio_ci'][1]:.2f}]")
    for name, f in [("fig1", fig1), ("fig2", fig2), ("fig3", fig3), ("fig4", fig4), ("fig5", fig5), ("fig6", fig6)]:
        fig = f(data)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
    (OUT / "figures_data.json").write_text(json.dumps(data, indent=1))
    print("pooled:", {v: {k: round(x, 2) for k, x in r.items()} for v, r in data["recipes"].items()})
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
