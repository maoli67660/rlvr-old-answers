"""Random-effects pooling of the six public 7-8B pairs (results/selection.json), with the Hartung-Knapp-
Sidik-Jonkman interval (more appropriate than DerSimonian-Laird for k = 6), heterogeneity (Q, I^2) and an
approximate 95% prediction interval. Effects are log ratios; SEs are recovered from the bootstrap CIs.

    uv run python bench/pool.py
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ["SimpleRL Qwen2.5-Math-7B", "SimpleRL Qwen2.5-7B", "SimpleRL Llama-3.1-8B", "SimpleRL DeepSeek-Math-7B",
          "Oat-Zero Qwen2.5-Math-7B", "ORZ Qwen2.5-7B"]


def pool(y, se):
    y, se = np.asarray(y), np.asarray(se)
    w = 1 / se ** 2
    k = len(y)
    yf = (w * y).sum() / w.sum()
    q = (w * (y - yf) ** 2).sum()
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (se ** 2 + tau2)
    m = (wr * y).sum() / wr.sum()
    se_dl = wr.sum() ** -0.5
    se_hk = np.sqrt((wr * (y - m) ** 2).sum() / ((k - 1) * wr.sum()))
    t = stats.t.ppf(0.975, k - 1)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    tp = stats.t.ppf(0.975, k - 2)
    pi = (m - tp * np.sqrt(tau2 + se_dl ** 2), m + tp * np.sqrt(tau2 + se_dl ** 2))
    return {"est": m, "dl": (m - 1.96 * se_dl, m + 1.96 * se_dl), "hksj": (m - t * se_hk, m + t * se_hk),
            "pi": pi, "Q": q, "p_Q": 1 - stats.chi2.cdf(q, k - 1), "I2": i2}


def main():
    d = json.loads((ROOT / "results" / "selection.json").read_text())
    out = {}
    for label, get, logged in [("conditional ratio", lambda v: (v["orig"]["cond"], v["orig"]["cond_ci"]), False),
                               ("unconditional ratio", lambda v: (v["orig"]["unc"], v["orig"]["unc_ci"]), False),
                               ("familiarity excess vs modal wrong answer", lambda v: (v["excess_modal"][0], v["excess_modal"][1]), True),
                               ("familiarity excess vs sibling answer", lambda v: (v["excess_sibling"][0], v["excess_sibling"][1]), True)]:
        ys, ses = [], []
        for name in PUBLIC:
            e, ci = get(d[name])
            if logged:
                ys.append(e); ses.append((ci[1] - ci[0]) / 3.92)
            else:
                ys.append(np.log(e)); ses.append((np.log(ci[1]) - np.log(ci[0])) / 3.92)
        r = pool(ys, ses)
        ex = np.exp
        print(f"{label:42s} x{ex(r['est']):.2f}  DL [{ex(r['dl'][0]):.2f}, {ex(r['dl'][1]):.2f}]  HKSJ [{ex(r['hksj'][0]):.2f}, {ex(r['hksj'][1]):.2f}]"
              f"  PI [{ex(r['pi'][0]):.2f}, {ex(r['pi'][1]):.2f}]  Q={r['Q']:.1f} (p={r['p_Q']:.2f}) I2={100 * r['I2']:.0f}%")
        out[label] = {k: (list(map(float, v)) if isinstance(v, tuple) else float(v)) for k, v in r.items()}
    (ROOT / "results" / "pool.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
