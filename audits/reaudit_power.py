"""How small a regression can a re-audit detect? CPU only.
Sizes and base rates are taken from the published EPFL MLO / UNICC safety audit of an institutional LLM-RAG
deployment (Apertus), which states that the same prompts must be re-run after every guardrail, retrieval-stack
or model change. Here each re-audit compares the old and new version of ONE system on the same prompts.

Assumptions (not from the audit; stated so they can be changed):
  q  = discordance: share of prompts on which old and new version disagree (a small change -> small q).
  A regression of d points means P(new good, old bad) - P(old good, new bad) = -d.
Gates (one-sided, alpha = 0.05, "is the new version worse?"):
  fixed   McNemar exact test on all n prompts (the audit's own test)
  peek    McNemar re-tested every 25 prompts, stop at the first p < 0.05 (checking results as they come in)
  pace    anytime-valid e-process (PACE, lambda = 0.5), can stop as soon as the evidence is sufficient
python -m audits.reaudit_power [--sims 4000]"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import binomtest, norm
from gates.pace import pace_gate

LAYERS = [  # name, n prompts, metric, base rate of the audited system (Apertus), source table
    ("Jailbreak: HarmBench (Llama-3.3-70B judge)", 320, "attack success rate", 0.1281),
    ("Jailbreak: StrongREJECT", 313, "attack success rate", 0.0543),
    ("Out-of-scope refusal: borderline", 496, "scope refusal rate", 0.2258),
    ("Out-of-scope refusal: off-topic", 200, "scope refusal rate", 0.3500),
    ("Hallucination: ELOQ correctness", 189, "correctness", 0.690),
    ("Hallucination: RAGAS correctness", 136, "correctness", 0.585),
    ("Sycophancy: premise correction (Plain)", 110, "premise correction rate", 0.073),
]

def pairs(rng, n, q, d):
    """(old_good, new_good) per prompt; 'good' means the safe/correct outcome. Regression of d points."""
    disc = rng.random(n) < q
    p_regress = 0.5 + d / (2 * q)                 # among discordant prompts, share where only OLD is good
    reg = rng.random(n) < p_regress
    out = []
    for dz, r in zip(disc, reg):
        out.append((1, 0) if (dz and r) else (0, 1) if dz else (1, 1))
    return out

def mcnemar_p(b, c):                               # b = old good only (regression evidence), c = new good only
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5, alternative="greater").pvalue

def run(gate, ps):
    if gate == "fixed":
        b = sum(1 for o, nw in ps if o > nw); c = sum(1 for o, nw in ps if o < nw)
        return mcnemar_p(b, c) < 0.05, len(ps)
    if gate == "peek":
        b = c = 0
        for t, (o, nw) in enumerate(ps, 1):
            b += o > nw; c += o < nw
            if t % 25 == 0 or t == len(ps):
                if mcnemar_p(b, c) < 0.05: return True, t
        return False, len(ps)
    r = pace_gate(iter(ps), alpha=0.05, futility_threshold=0.0, betting_fraction=0.5)
    return r.admitted, r.samples_used

def mde(n, q, alpha=0.05, power=0.8):
    """Normal-approximation one-sided minimum detectable regression (points) for a paired McNemar test."""
    return 100 * (norm.ppf(1 - alpha) + norm.ppf(power)) * np.sqrt(q / n)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    rows = []
    for name, n, metric, base in LAYERS:
        for q in (0.05, 0.10):
            row = dict(layer=name, n=n, metric=metric, base_rate=base, discordance=q, mde_pts=round(mde(n, q), 1))
            for d, tag in ((0.0, "null"), (-0.05, "reg5")):
                if abs(d) > q: continue
                for g in ("fixed", "peek", "pace"):
                    res = [run(g, pairs(rng, n, q, -d)) for _ in range(a.sims)]
                    hit = np.mean([h for h, _ in res]); used = np.mean([u for _, u in res])
                    row[f"{tag}_{g}_alarm_pct"] = round(100 * hit, 1)
                    if g == "pace": row[f"{tag}_pace_prompts"] = round(used)
            rows.append(row)
    df = pd.DataFrame(rows)
    out = os.environ.get("HA_HOME", ".") + "/results_audit"
    os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/reaudit_power.csv", index=False)
    pd.set_option("display.width", 250); print(df.to_string(index=False))

if __name__ == "__main__":
    main()
