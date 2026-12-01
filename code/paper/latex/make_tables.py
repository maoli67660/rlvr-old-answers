"""Generate LaTeX tables from result files, so the paper never carries hand-copied numbers.

    uv run python paper/latex/make_tables.py   -> paper/latex/sections/tab_causal_ci.tex
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = [("r0_s1", "R0, seed 1"), ("r0_s2", "R0, seed 2"), ("r1_s1", "R1, seed 1"), ("r1_s2", "R1, seed 2"),
        ("r2_s1", "R2 (random reward)"), ("r3_s1", "R3 (KL $\\times$100)")]


def _rows(text: str) -> str:
    """end every table row with \\\\ (the string building above leaves a single backslash)"""
    return "\n".join(l[:-2] + " \\\\" if l.endswith(" \\") else l for l in text.split("\n"))


def extract_table():
    """Familiar-answer ratio (share of all responses) and excess vs the modal control under both extraction
    protocols, with problem concentration (results/selection.json, results/selection_strict.json)."""
    a = json.loads((ROOT / "results" / "selection.json").read_text())
    b = json.loads((ROOT / "results" / "selection_strict.json").read_text())
    import math
    f = lambda v, c: f"{v:.2f} [{c[0]:.2f}, {c[1]:.2f}]"
    e = lambda x: f"{math.exp(x[0]):.2f} [{math.exp(x[1][0]):.2f}, {math.exp(x[1][1]):.2f}]"
    out = ["\\begin{table}[h]", "\\caption{Robustness of the old-answer effect to answer extraction and to problem concentration. Old: the old answer's RLVR ratio; Excess: old-answer excess against the base model's held-out most common wrong answer, as a ratio; Excess vs sibling: against the sibling answer (SimpleRL). SimpleRL: last box, else ``the answer is'', else last number; strict: no last-number fallback. Problems: number with at least one old-answer response (base, RL); w/o top 10: SimpleRL ratio without the ten problems contributing most hits.}",
           "\\label{tab:extract}", "\\centering", "\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{llllllll}", "\\toprule",
           "Pair & Old (SimpleRL) & Old (strict) & Excess (SimpleRL) & Excess (strict) & Excess vs sibling & Problems & w/o top 10 \\\\", "\\midrule"]
    no_box = ("Llama", "DeepSeek", "ORZ")  # bases that rarely box: the strict rule reads almost no base answers
    for k, v in a.items():
        w = None if any(n in k for n in no_box) else b.get(k)
        c = v["concentration"]
        name = k.replace("Self-trained ", "").replace("(public)", "(released)")
        out.append(f"{name} & {f(v['orig']['unc'], v['orig']['unc_ci'])} & {f(w['orig']['unc'], w['orig']['unc_ci']) if w else '--'} & "
                   f"{e(v['excess_modal'])} & {e(w['excess_modal']) if w else '--'} & {e(v['excess_sibling'])} & {c['problems_with_hits'][0]}$\\to${c['problems_with_hits'][1]} & {c['unc_without_top10']:.2f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_extract.tex").write_text(_rows("\n".join(out).replace(" \\\\", " \\\\") + "\n"))


def trunc_table():
    t = json.loads((ROOT / "results" / "gcp" / "trunc" / "trunc_outcomes.json").read_text())
    out = ["\\begin{table}[h]", "\\caption{Stopping the reasoning early, eight responses per problem: mean log-likelihood margin of the old answer over the new answer after 25/50/75\\% of each response, by final outcome (number of responses), and the RLVR$-$base difference at 25\\% for responses ending on the old answer (problem bootstrap 95\\% CI). Late reversal: share of responses ending on the old answer that favoured the new answer at 50\\%. Qwen2.5-1.5B: the released SimpleRL checkpoint.}",
           "\\label{tab:trunc}", "\\centering", "\\tiny", "\\begin{tabular}{llllll}", "\\toprule",
           "Pair & Model & Ends on old answer & Ends on other wrong & Ends correct & Late reversal \\\\", "\\midrule"]
    fm = lambda d: "/".join(f"{x:+.1f}" for x in d["traj"]) + f" ({d['n']})"
    for pair, v in t.items():
        for side in ("base", "RL"):
            r = v[side]
            out.append(f"{pair if side == 'base' else ''} & {"RLVR" if side == "RL" else side} & {fm(r['orig'])} & {fm(r['other'])} & {fm(r['correct'])} & {100 * r['reverted'][0]:.0f}\\% \\\\")
        d = v["diff_orig_025"]
        out.append(f" & RLVR$-$base at 25\\% & {d[0]:+.2f} [{d[1][0]:+.2f}, {d[1][1]:+.2f}] & & & \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out += ["\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_trunc.tex").write_text(_rows("\n".join(out).replace(" \\\\", " \\\\") + "\n"))


PREFIX = {"Qwen2.5-Math-7B": "results/prefix/Qwen__Qwen2.5-Math-7B.jsonl", "Qwen2.5-7B": "results/prefix/Qwen__Qwen2.5-7B.jsonl",
          "Llama-3.1-8B": "results/prefix/unsloth__Meta-Llama-3.1-8B.jsonl", "DeepSeek-Math-7B": "results/prefix/deepseek-ai__deepseek-math-7b-base.jsonl",
          "Qwen2.5-14B": "results/gcp/scale/sc_q14_prefix.jsonl", "Qwen2.5-32B": "results/gcp/scale/sc_q32_prefix.jsonl",
          "Qwen2.5-1.5B": "results/prefix/Qwen__Qwen2.5-1.5B.jsonl", "Mistral-Small-24B": "results/gcp/scale/sc_m24_prefix.jsonl"}


def contamination(base: str):
    """share of audited originals (60% prefix, remainder >= 10 words) reproduced exactly, whitespace removed"""
    import re
    f = ROOT / PREFIX.get(base, "-")
    if not f.is_file():
        return None
    n = k = 0
    for line in f.open():
        r = json.loads(line)
        if r["group"] != "math_p_orig" or r["ratio"] != 0.6 or r["n_ref_words"] < 10:
            continue
        ref, gen = re.sub(r"\s+", "", r["ref"]), re.sub(r"\s+", "", r["gen"])
        n += 1
        k += gen[: len(ref)] == ref
    return k / n


PUBLIC = [("SimpleRL Qwen2.5-Math-7B", "SimpleRL, Qwen2.5-Math-7B", "Qwen2.5-Math-7B"),
          ("Oat-Zero Qwen2.5-Math-7B", "Oat-Zero, Qwen2.5-Math-7B", "Qwen2.5-Math-7B"),
          ("SimpleRL Qwen2.5-7B", "SimpleRL, Qwen2.5-7B", "Qwen2.5-7B"),
          ("ORZ Qwen2.5-7B", "ORZ, Qwen2.5-7B", "Qwen2.5-7B"),
          ("SimpleRL Llama-3.1-8B", "SimpleRL, Llama-3.1-8B", "Llama-3.1-8B"),
          ("SimpleRL DeepSeek-Math-7B", "SimpleRL, DeepSeek-Math-7B", "DeepSeek-Math-7B")]
LARGER = [("SimpleRL Qwen2.5-14B", "SimpleRL, Qwen2.5-14B", "Qwen2.5-14B"),
          ("SimpleRL Qwen2.5-32B", "SimpleRL, Qwen2.5-32B$^\\dagger$", "Qwen2.5-32B")]


def public_table():
    """Table 1: unconditional ratios, plausible controls and the three familiarity excesses (results/selection.json,
    results/pool.json, contamination audits)."""
    import math
    s = json.loads((ROOT / "results" / "selection.json").read_text())
    pool = json.loads((ROOT / "results" / "pool.json").read_text())
    f = lambda v, c: f"{v:.2f} [{c[0]:.2f}, {c[1]:.2f}]"
    e = lambda x: f"{math.exp(x[0]):.2f} [{math.exp(x[1][0]):.2f}, {math.exp(x[1][1]):.2f}]"
    pe = lambda k: f"{math.exp(pool[k]['est']):.2f} [{math.exp(pool[k]['hksj'][0]):.2f}, {math.exp(pool[k]['hksj'][1]):.2f}]"
    pi = lambda k: f"({math.exp(pool[k]['pi'][0]):.2f}, {math.exp(pool[k]['pi'][1]):.2f})"
    fr = json.loads((ROOT / "results" / "freq_regression.json").read_text())
    fq = lambda v: f"{v[0]:.2f} [{v[1][0]:.2f}, {v[1][1]:.2f}]"
    jp = json.loads((ROOT / "results" / "robust_stats.json").read_text())["joint_public"]
    jq = lambda k: f"{jp[k]['est']:.2f} [{jp[k]['ci'][0]:.2f}, {jp[k]['ci'][1]:.2f}]"

    def row(key, label, base):
        v = s.get(key)
        if v is None:
            return f"{label} & " + " & ".join(["\\pending{--}"] * 8) + " \\\\"
        c = contamination(base)
        a = v["acc"]
        return (f"{label} & {'--' if c is None else f'{100 * c:.1f}\\%'} & {100 * a[0]:.1f}$\\to${100 * a[1]:.1f} & "
                f"{f(v['orig']['unc'], v['orig']['unc_ci'])} & {v['sibling']['unc']:.2f} & {v['modal']['unc']:.2f} & "
                f"{e(v['excess_modal'])} & {fq(fr['pairs'][key]['strata']['orig'])} & {e(v['excess_sibling'])} \\\\")
    out = ["\\begin{table}[t]",
           "\\caption{RLVR ratios and excesses in each public pair, on both modified versions. Reproduced: share of the 170 tested original problems that the base model continues word for word (Section~\\ref{sec:setup}). Accuracy: share of responses to the modified versions that are correct, base model $\\to$ RLVR model. Old answer, sibling answer: RLVR ratios in all 16 responses. Most common wrong answer: RLVR ratio in responses 9--16. Excesses (i)--(iii): the old answer's RLVR ratio divided by the control's RLVR ratio, each counted in the same responses as in Table~\\ref{tab:main}. Average: the six public pairs, not including the two larger pairs below. Brackets: 95\\% intervals.}",
           "\\label{tab:public}", "\\centering", "\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrrrr}", "\\toprule",
           "Recipe, base & Reproduced & Accuracy & Old answer & Sibling answer & Most common wrong answer (9--16) & Excess (i) most common & Excess (ii) equally common & Excess (iii) sibling \\\\", "\\midrule"]
    out += [row(*r) for r in PUBLIC]
    out += ["\\midrule",
            f"Average, six public pairs & & & {jq('orig')} & & & {jq('excess_modal')} & {fq(fr['contrasts']['loro']['all six']['orig'])} & {jq('excess_sibling')} \\\\",
            "\\midrule"]
    out += [row(*r) for r in LARGER]
    out += ["\\bottomrule", "\\end{tabular}}", "\\\\[2pt]{\\footnotesize $^\\dagger$FP8 weights and KV cache for both checkpoints. The SimpleRL-Zoo Mistral-Small-24B pair is omitted: 69\\% of its RL responses exceed 8{,}192 tokens without an answer.}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_public.tex").write_text("\n".join(out) + "\n")


def main_table():
    """Table 3 (Section 3): for each control, the old answer's RLVR ratio counted in the same responses as the control, the
    control's RLVR ratio and the excess, averaged over the six public pairs (results/own_ratios.json, robust_stats.json
    joint_public, freq_regression.json)."""
    own = json.loads((ROOT / "results" / "own_ratios.json").read_text())
    pub, eq = own["public"], own["equally_common"]
    jp = json.loads((ROOT / "results" / "robust_stats.json").read_text())["joint_public"]
    fr = json.loads((ROOT / "results" / "freq_regression.json").read_text())["contrasts"]["loro"]["all six"]["orig"]
    d = lambda v: f"{v['est']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"
    out = ["\\begin{table}[t]",
           "\\caption{The old answer compared with each control, averaged over the six public pairs. In each row, the old answer and the control are counted in the same responses. Excess: the old answer's RLVR ratio divided by the control's RLVR ratio. Brackets: 95\\% intervals.}",
           "\\label{tab:main}", "\\centering", "\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{llrrr}", "\\toprule",
           "Control & Responses counted & Old answer's RLVR ratio & Control's RLVR ratio & Excess \\\\", "\\midrule",
           f"(i) Most common wrong answer & 9--16, modified versions with a most common wrong answer & {d(pub['orig_h'])} & {d(pub['modal'])} & {d(jp['excess_modal'])} \\\\",
           f"(ii) Equally common wrong answers & 9--16, regression (Appendix~\\ref{{app:freqreg}}) & {d(eq['orig_matched'])} & {d(eq['equally_common'])} & {fr[0]:.2f} [{fr[1][0]:.2f}, {fr[1][1]:.2f}] \\\\",
           f"(iii) Sibling answer & 1--16, all modified versions & {d(pub['orig'])} & {d(pub['sibling'])} & {d(jp['excess_sibling'])} \\\\",
           "\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_main.tex").write_text("\n".join(out) + "\n")


GAP = [("Oat-Zero Qwen2.5-Math-7B", "Oat-Zero, Qwen2.5-Math-7B"), ("ORZ Qwen2.5-7B", "ORZ, Qwen2.5-7B"),
       ("SimpleRL Qwen2.5-Math-7B", "SimpleRL, Qwen2.5-Math-7B"), ("SimpleRL Qwen2.5-7B", "SimpleRL, Qwen2.5-7B"),
       ("SimpleRL DeepSeek-Math-7B", "SimpleRL, DeepSeek-Math-7B"), ("SimpleRL Llama-3.1-8B", "SimpleRL, Llama-3.1-8B"), None,
       ("SimpleRL Qwen2.5-14B", "SimpleRL, Qwen2.5-14B"), ("SimpleRL Qwen2.5-32B", "SimpleRL, Qwen2.5-32B"),
       ("SimpleRL Qwen2.5-1.5B (public)", "SimpleRL, Qwen2.5-1.5B (released)"), None,
       ("Retrained R0 s1 step100", "Retrained R0, seed 1, step 100"), ("Retrained R0 s2 step60", "Retrained R0, seed 2, step 60"),
       ("Retrained R1 s1 step100", "Retrained R1 (originals removed), seed 1, step 100"),
       ("Retrained R1 s2 step60", "Retrained R1 (originals removed), seed 2, step 60"),
       ("Retrained R2 step60", "Retrained R2 (random reward), step 60"), ("Retrained R3 step60", "Retrained R3 (KL $\\times$100), step 60")]


def gap_table():
    """RL gain on originals minus gain on perturbations, difficulty-matched on held-out base samples
    (results/gain_gap_split.json)."""
    g = json.loads((ROOT / "results" / "gain_gap_split.json").read_text())
    pt = lambda x: f"{100 * x:+.1f}".replace("-", "$-$")
    ci = lambda v: f"{pt(v['gap'])} [{pt(v['ci'][0])}, {pt(v['ci'][1])}]"
    out = ["\\begin{table}[h]",
           "\\caption{RL accuracy gain on the originals minus the gain on hard and simple perturbations (points; problem-bootstrap 95\\% CI), matched on base-model accuracy estimated from held-out base samples; the gain columns are unmatched means. Retrained runs are compared with the Qwen2.5-1.5B base. Base models are prompted with their RLVR model's template (Appendix~\\ref{app:template} gives Qwen2.5-Math-7B with the bare question).}",
           "\\label{tab:gap}", "\\centering", "\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrr}", "\\toprule",
           "Run & Gain, originals & Gain, P-Hard & Gap vs P-Hard & Gap vs P-Simple \\\\", "\\midrule"]
    for r in GAP:
        if r is None:
            out.append("\\midrule")
            continue
        h, si = g.get(r[0] + "|hard"), g.get(r[0] + "|simple")
        if h:
            out.append(f"{r[1]} & {pt(h['gain_orig'])} & {pt(h['gain_pert'])} & {ci(h)} & {ci(si)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_gap.tex").write_text("\n".join(out) + "\n")


def causal_table():
    """Unconditional old-answer ratio and modal excess for every controlled-training checkpoint
    (results/selftrain_curves.json)."""
    import math
    c = json.loads((ROOT / "results" / "selftrain_curves.json").read_text())
    # checkpoints also in the extraction table: use the same estimates (results/selection.json), not a second bootstrap
    sel = json.loads((ROOT / "results" / "selection.json").read_text())
    same = {"Self-trained R0 s1 step100": "st_r0_s1_step100", "Self-trained R0 s2 step60": "st_r0_s2_step60",
            "Self-trained R1 s1 step100": "st_r1_s1_step100", "Self-trained R1 s2 step60": "st_r1_s2_step60",
            "Self-trained R2 step60": "st_r2_s1_step60"}
    for k, stem in same.items():
        if k in sel and stem in c:
            v = sel[k]
            c[stem].update(orig=v["orig"]["unc"], orig_ci=v["orig"]["unc_ci"], excess_modal=v["excess_modal"][0], excess_modal_ci=v["excess_modal"][1])
    steps = list(range(10, 101, 10))
    out = ["\\begin{table}[h]",
           "\\caption{Our own RLVR training: the old answer's RLVR ratio on MATH-Perturb (both modified versions, SimpleRL grading; problem-bootstrap 95\\% CI), and below it the old-answer excess against the held-out most common wrong answer, as a ratio, for each checkpoint. Checkpoints that also appear in Table~\\ref{tab:extract} show the same estimates.}",
           "\\label{tab:causal-ci}", "\\centering", "\\tiny", "\\begin{tabular}{l" + "c" * 5 + "}", "\\toprule"]
    for half in (steps[:5], steps[5:]):
        out += ["Run & " + " & ".join(f"Step {s}" for s in half) + " \\\\", "\\midrule"]
        for run, label in RUNS:
            rs = [c.get(f"st_{run}_step{s}") for s in half]
            if not any(rs):
                continue
            out.append(label + " & " + " & ".join(f"{r['orig']:.2f} [{r['orig_ci'][0]:.2f}, {r['orig_ci'][1]:.2f}]" if r else "--" for r in rs) + " \\\\")
            out.append("\\quad excess & " + " & ".join(f"{math.exp(r['excess_modal']):.2f} [{math.exp(r['excess_modal_ci'][0]):.2f}, {math.exp(r['excess_modal_ci'][1]):.2f}]" if r else "--" for r in rs) + " \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out += ["\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_causal_ci.tex").write_text("\n".join(out) + "\n")


FRESH = [("Qwen2.5-1.5B: retrained R0 s1", "Qwen2.5-1.5B, retrained R0"), ("Qwen2.5-1.5B: retrained R1 s1", "\\quad retrained R1 (close matches removed)$^*$"),
         ("Qwen2.5-1.5B: public SimpleRL", "\\quad released SimpleRL checkpoint$^*$"), ("SimpleRL Qwen2.5-7B", "SimpleRL, Qwen2.5-7B"),
         ("ORZ Qwen2.5-7B", "ORZ, Qwen2.5-7B"), ("SimpleRL Qwen2.5-Math-7B", "SimpleRL, Qwen2.5-Math-7B"), ("Oat-Zero Qwen2.5-Math-7B", "Oat-Zero, Qwen2.5-Math-7B"),
         ("SimpleRL DeepSeek-Math-7B", "SimpleRL, DeepSeek-Math-7B"), ("SimpleRL Llama-3.1-8B", "SimpleRL, Llama-3.1-8B")]


def fresh_table():
    """Old-answer share on fresh problems vs MATH-P-Simple, and their ratio (results/fresh.json)."""
    import math
    f = json.loads((ROOT / "results" / "fresh.json").read_text())
    c = lambda v, ci: f"{v:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    out = ["\\begin{table}[t]",
           "\\caption{The old answer on the 260 newly written problems and on the simple versions of MATH-Perturb, for the same pairs. Accuracy: share of the 260 newly written original problems answered correctly, base model $\\to$ RLVR model. Old answer: RLVR ratio in all 16 responses; new / simple: the RLVR ratio on the 260 newly written problems divided by that on the simple versions. Excess (i): the old answer's excess over the most common wrong answer, both counted in responses 9--16 (as in Table~\\ref{tab:main}). Our own pair is R0, seed 1, at training step 100. $^*$Same base model and recipe as R0; not included in the average. Average: the seven pairs. Brackets: 95\\% intervals.}",
           "\\label{tab:fresh}", "\\centering", "\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrr}", "\\toprule",
           " & & \\multicolumn{3}{c}{Old answer's RLVR ratio} & \\multicolumn{2}{c}{Excess (i) over most common} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
           "Pair & Accuracy, new & Simple & New & New / simple & Simple & New \\\\", "\\midrule"]
    fc = json.loads((ROOT / "results" / "fresh_controls.json").read_text())
    ex = lambda k, l: c(math.exp(fc[k][l]["all"]["excess"]), [math.exp(x) for x in fc[k][l]["all"]["ci"]["excess"]]) if k in fc else "--"
    for k, label in FRESH:
        v = f.get(k)
        if v is None:
            out.append(f"{label} & -- & -- & -- & -- & -- & -- \\\\")
            continue
        a = v["fresh_acc_orig"]
        out.append(f"{label} & {100 * a[0]:.1f}$\\to${100 * a[1]:.1f} & {c(v['math_ratio'], v['math_ci'])} & {c(v['fresh_ratio'], v['fresh_ci'])} & {c(v['fresh_over_math'], v['fresh_over_math_ci'])} & {ex(k, 'MATH-P-Simple')} & {ex(k, 'fresh')} \\\\")
    p = f["_pooled"]
    import sys
    sys.path.insert(0, str(ROOT / "bench"))
    from pool import pool
    keys = p["diff"]["pairs"]
    dl = {q: [math.exp(x) for x in pool([f[k]["log"][q] for k in keys], [f[k]["se"][q] for k in keys])["dl"]] for q in ("math", "fresh", "diff")}
    out += ["\\midrule",
            (lambda j: f"Average, seven pairs & & {c(j['orig_math']['est'], j['orig_math']['ci'])} & {c(j['orig_fresh']['est'], j['orig_fresh']['ci'])} & {c(j['orig_fresh_over_math']['est'], j['orig_fresh_over_math']['ci'])} & {c(j['excess_modal_math']['est'], j['excess_modal_math']['ci'])} & {c(j['excess_modal_fresh']['est'], j['excess_modal_fresh']['ci'])} \\\\")(json.loads((ROOT / "results" / "robust_stats.json").read_text())["joint_fresh"]),
            "\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_fresh.tex").write_text("\n".join(out) + "\n")


def gap_fresh_table():
    """Gain gap (originals minus perturbations, split-half difficulty matching) on fresh problems and on
    MATH-P-Simple for the same checkpoints (results/gain_gap_fresh.json), with random-effects pooling."""
    import sys
    sys.path.insert(0, str(ROOT / "bench"))
    from pool import pool
    d = json.loads((ROOT / "results" / "gain_gap_fresh.json").read_text())
    c = lambda v, ci: f"{100 * v:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]".replace("-", "$-$")
    g = lambda x: x.get("gap", x.get("est"))
    out = ["\\begin{table}[h]",
           "\\caption{RLVR accuracy gain on original problems minus the gain on their perturbations (percentage points), with base accuracy matched on held-out samples, on fresh problems and on MATH-P-Simple for the same checkpoints, and the difference (problem-bootstrap 95\\% CIs). Pooled: random effects with Hartung--Knapp intervals over the seven pairs without $^*$. $^*$Shares the base and recipe with R0; not pooled. Base models are prompted with their RLVR model's template (Section~\\ref{sec:consequence} gives Qwen2.5-Math-7B without a template).}",
           "\\label{tab:gap-fresh}", "\\centering", "\\tiny", "\\begin{tabular}{llll}", "\\toprule",
           "Pair & Fresh & MATH-P-Simple & Fresh $-$ MATH \\\\", "\\midrule"]
    for k, label in FRESH:
        if k in d:
            v = d[k]
            out.append(f"{label} & {c(g(v['fresh']), v['fresh']['ci'])} & {c(g(v['math']), v['math']['ci'])} & {c(g(v['diff']), v['diff']['ci'])} \\\\")
    keys = [k for k, label in FRESH if k in d and "$^*$" not in label]
    cells = []
    for q in ("fresh", "math", "diff"):
        r = pool([g(d[k][q]) for k in keys], [(d[k][q]["ci"][1] - d[k][q]["ci"][0]) / 3.92 for k in keys])
        cells.append(c(float(r["est"]), [float(x) for x in r["hksj"]]))
    out += ["\\midrule", f"Pooled, {len(keys)} pairs (HKSJ) & " + " & ".join(cells) + " \\\\", "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_gap_fresh.tex").write_text("\n".join(out) + "\n")


FAM_BASES = [("q15", "Qwen2.5-1.5B"), ("q7", "Qwen2.5-7B"), ("qmath7", "Qwen2.5-Math-7B"), ("llama8", "Llama-3.1-8B"), ("dsmath7", "DeepSeek-Math-7B")]


def familiarity_table():
    """Min-K% familiarity of the originals under each base (results/familiarity/*.json) and the RLVR effect by
    within-base Min-K% tercile of MATH-Perturb originals (results/familiarity_dose.json)."""
    out = ["\\begin{table}[h]",
           "\\caption{Familiarity of the original problems under each base model: mean Min-K\\% score ($k=20\\%$; higher is more familiar) on the original problems of MATH-Perturb and on the 260 newly written problems (number of problems). Below: the old answer's RLVR/base ratio and its excess over the most common wrong answer, pooled over the six public pairs and the R0 and R1 runs (joint problem bootstrap, 95\\% CIs), by within-base Min-K\\% tercile of the original problems of MATH-Perturb, and the ratio of the top to the bottom tercile.}",
           "\\label{tab:familiarity}", "\\centering", "\\tiny", "\\begin{tabular}{lll}", "\\toprule",
           "Base & MATH-Perturb & Newly written \\\\", "\\midrule"]
    for short, name in FAM_BASES:
        f = ROOT / "results" / "familiarity" / f"{short}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        m = [v["mink"] for k, v in d.items() if k.startswith("porig")]
        r = [v["mink"] for k, v in d.items() if k.startswith("forig")]
        out.append(f"{name} & {sum(m) / len(m):.2f} ({len(m)}) & {sum(r) / len(r):.2f} ({len(r)}) \\\\")
    p = json.loads((ROOT / "results" / "familiarity_dose.json").read_text())["pooled"]
    c = lambda x: f"{x['est']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"
    out += ["\\midrule", "Min-K\\% tercile & Old answer, absolute & Excess vs most common \\\\", "\\midrule"]
    for t, lab in (("tlow", "Low"), ("tmid", "Middle"), ("thigh", "High")):
        out.append(f"{lab} & {c(p['orig_' + t])} & {c(p['excess_modal_' + t])} \\\\")
    out.append(f"High / low & {c(p['orig_high_over_low'])} & {c(p['excess_high_over_low'])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_familiarity.tex").write_text("\n".join(out) + "\n")


def cond_table():
    """RLVR/base ratio of the old answer's share of wrong answers, all and finished responses
    (results/selection.json, results/selection_finished.json); public pairs only."""
    a = json.loads((ROOT / "results" / "selection.json").read_text())
    b = json.loads((ROOT / "results" / "selection_finished.json").read_text())
    f = lambda o: f"{o['cond']:.2f} [{o['cond_ci'][0]:.2f}, {o['cond_ci'][1]:.2f}]"
    out = ["\\begin{table}[h]", "\\caption{RLVR/base ratio of the old answer's share of wrong answers (SimpleRL grading); all responses and excluding truncated responses.}",
           "\\label{tab:cond}", "\\centering", "\\tiny", "\\begin{tabular}{lrr}", "\\toprule",
           "Pair & All responses & Finished responses \\\\", "\\midrule"]
    for k, v in a.items():
        if k.startswith("Self-trained") or "1.5B" in k:
            continue
        name = k.replace(" ", ", ", 1)
        out.append(f"{name} & {f(v['orig'])} & {f(b[k]['orig']) if k in b else '--'} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_cond.tex").write_text("\n".join(out) + "\n")


def c2_table():
    """Familiarity injection (C2): injected half A vs held-out half B, before and after RLVR, against the
    uninjected R0 runs (results/c2.json, contam/c2_stats.py)."""
    d = json.loads((ROOT / "results" / "c2.json").read_text())
    c = lambda k, f="{:.2f}": f"{f.format(d[k]['est'])} [{f.format(d[k]['ci'][0])}, {f.format(d[k]['ci'][1])}]"
    pct = lambda k: f"{100 * d[k]['est']:.1f}"
    out = ["\\begin{table}[h]",
           "\\caption{Direct test of familiarity. Qwen2.5-1.5B continued-pretrained on the problems of half A of the 260 newly written problems (B never shown), then trained with the R0 recipe (3 seeds), against the uninjected base and R0 (2 seeds, step 60). Top: accuracy on the original problems and the modified versions and the old answer's share of all responses to the modified versions (\\%), half A / half B, and the A/B ratio of that share. Bottom: RLVR/base ratios on held-out base samples for halves A and B, their A/B ratio, and the difference-in-differences against R0 (problem bootstrap within halves, 95\\% CIs). Third block: accuracy gains (points), their A$-$B difference (without an interval for the originals), with the difference-in-differences against R0 for the modified versions.}",
           "\\label{tab:c2}", "\\centering", "\\tiny", "\\begin{tabular}{lllll}", "\\toprule",
           "Checkpoint & Original acc.\\ A / B & Modified acc.\\ A / B & Old-answer share A / B & Share A/B \\\\", "\\midrule"]
    for g, label in (("base0", "Base"), ("R0", "Base $\\to$ R0, step 60"), ("baseC", "Injected base"),
                     ("C30", "Injected $\\to$ RLVR, step 30"), ("C60", "Injected $\\to$ RLVR, step 60")):
        out.append(f"{label} & {pct(g + '_A_orig_acc')} / {pct(g + '_B_orig_acc')} & {pct(g + '_A_pert_acc')} / {pct(g + '_B_pert_acc')}"
                   f" & {100 * d[g + '_A_share']['est']:.2f} / {100 * d[g + '_B_share']['est']:.2f} & {c(g + '_share_A_over_B')} \\\\")
    out += ["\\midrule", "RLVR/base & Half A & Half B & A/B & vs R0 (DiD) \\\\", "\\midrule"]
    for m, label in (("orig_ratio", "Old answer"), ("excess", "Excess vs most common")):
        out.append(f"R0, {label.lower()} & {c('R0_A_' + m)} & {c('R0_B_' + m)} & {c('R0_' + m + '_A_over_B')} & -- \\\\")
        for g, st in (("C30", "30"), ("C60", "60")):
            out.append(f"Injected step {st}, {label.lower()} & {c(g + '_A_' + m)} & {c(g + '_B_' + m)} & {c(g + '_' + m + '_A_over_B')} & {c('did_' + g + '_' + m)} \\\\")
    pp = lambda k: f"{100 * d[k]['est']:+.1f} [{100 * d[k]['ci'][0]:+.1f}, {100 * d[k]['ci'][1]:+.1f}]"
    out += ["\\midrule", "Gain (points) & Half A & Half B & A$-$B & vs R0 (DiD) \\\\", "\\midrule"]
    for g, label in (("R0", "R0"), ("C60", "Injected step 60")):
        for m, ml in (("orig_gain", "original problems"), ("pert_gain", "modified versions")):
            k = "pert_gain_A_minus_B" if m == "pert_gain" else None
            diff = pp(g + "_" + k) if k else f"{100 * (d[g + '_A_orig_gain']['est'] - d[g + '_B_orig_gain']['est']):+.1f}"
            did = (pp("did_C60_pert_gain") if m == "pert_gain" else "--") if g == "C60" else "--"
            out.append(f"{label}, {ml} & {pp(g + '_A_' + m)} & {pp(g + '_B_' + m)} & {diff} & {did} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_c2.tex").write_text("\n".join(out) + "\n")


def freqreg_table():
    """Appendix: null calibration, random-reward contrasts and leave-one-recipe-out of the frequency-matched
    regression (results/freq_regression.json, bench/freq_regression.py)"""
    fr = json.loads((ROOT / "results" / "freq_regression.json").read_text())
    fq = lambda v: f"{v[0]:.2f} [{v[1][0]:.2f}, {v[1][1]:.2f}]"
    nl = lambda v: f"{v['mean_ratio']:.2f} ({100 * v['coverage']:.0f}\\%)"
    out = ["\\begin{table}[h]",
           "\\caption{Regression for equally common wrong answers. Top: base-versus-base null (" + str(next(iter(fr["null"].values()))["strata_orig"]["n"]) + " random splits per base model, the splits of Section~\\ref{sec:setup}; the true ratio is 1): mean estimate and, in parentheses, the share of 95\\% intervals covering 1, for the old answer against equally common wrong answers (Old) and against the sibling answer at equal frequency (vs sibling), without and with problem fixed effects (FE). Middle: our own runs at step 60 against the random-reward run R2, paired by one problem resample. Bottom: the six public pairs pooled (equal-weight mean, joint problem bootstrap), leaving out one recipe at a time. Brackets: 95\\% intervals.}",
           "\\label{tab:freqreg}", "\\centering", "\\small", "\\begin{tabular}{lrrrr}", "\\toprule",
           "Null: base model (template) & Old & vs sibling & Old, FE & vs sibling, FE \\\\", "\\midrule"]
    for name, v in fr["null"].items():
        out.append(f"{name} & {nl(v['strata_orig'])} & {nl(v['strata_orig_vs_sib'])} & {nl(v['fe_orig'])} & {nl(v['fe_orig_vs_sib'])} \\\\")
    out += ["\\midrule", "Against R2 (random reward) & Old & vs sibling & & \\\\", "\\midrule"]
    lab = {"R0 s1": "R0, seed 1", "R0 s2": "R0, seed 2", "R1 s1": "R1, seed 1", "R1 s2": "R1, seed 2", "R3": "R3 (KL $\\times$100)",
           "R0+R1 mean": "Mean of R0 and R1"}
    for g, v in fr["contrasts"]["vs_R2"].items():
        out.append(f"{lab[g]} & {fq(v['orig'])} & {fq(v['orig_vs_sib'])} & & \\\\")
    out += ["\\midrule", "Six public pairs, pooled & Old & vs sibling & & \\\\", "\\midrule"]
    for g, v in fr["contrasts"]["loro"].items():
        out.append(f"{'All six' if g == 'all six' else g.replace('without', 'Without')} ({len(v['pairs'])}) & {fq(v['orig'])} & {fq(v['orig_vs_sib'])} & & \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_freqreg.tex").write_text("\n".join(out) + "\n")


def main():
    st = json.loads((ROOT / "results" / "selftrain.json").read_text())
    steps = list(range(10, 101, 10))
    rows = []
    for run, label in RUNS:
        cells = []
        for s in steps:
            r = st.get(f"st_{run}_step{s}|srl")
            cells.append(f"{r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if r else "--")
        if any(c != "--" for c in cells):
            rows.append((label, cells))
    out = ["\\begin{table}[h]", "\\caption{Old-answer rate among errors relative to the base model (ratio, bootstrap 95\\% CI) for each controlled-training checkpoint. Base rate 1.82\\%.}",
           "\\label{tab:causal-ci}", "\\centering", "\\tiny", "\\begin{tabular}{l" + "c" * 5 + "}", "\\toprule"]
    for half in (steps[:5], steps[5:]):
        out.append("Run & " + " & ".join(f"Step {s}" for s in half) + " \\\\")
        out.append("\\midrule")
        for label, cells in rows:
            sub = [cells[steps.index(s)] for s in half]
            if all(c == "--" for c in sub):
                continue
            out.append(label + " & " + " & ".join(sub) + " \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out += ["\\end{tabular}", "\\end{table}"]
    (ROOT / "paper" / "latex" / "sections" / "tab_causal_ci.tex").write_text("\n".join(out) + "\n")
    print("wrote tab_causal_ci.tex with", len(rows), "runs")
    extract_table(); trunc_table(); public_table(); main_table(); freqreg_table(); gap_table(); causal_table(); fresh_table(); cond_table(); gap_fresh_table(); familiarity_table(); c2_table()
    print("wrote tab_extract, tab_trunc, tab_public, tab_gap, tab_causal_ci")


if __name__ == "__main__":
    main()
