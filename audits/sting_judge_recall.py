"""Could language-dependent judge recall alone produce a language hazard ratio like STING's? CPU only.
STING (Talokar et al., ICML 2026) validates its intent judge against humans pooled over 7 languages
(recall 0.94 on 260 samples) and reports language hazard ratios vs English from a Cox model
(e.g. Qwen3-Next, Telugu: 95% CI 0.44-0.74). Setup taken from the paper: 176 prompt instances,
up to S_max = 10 strategies per prompt, a jailbreak counts only when the judge marks all phases complete.

Assumptions (not from the paper): equal validation samples per language; the TRUE per-strategy jailbreak
probability is identical in English and Telugu; the judge detects a true jailbreak with language-specific recall r,
independently per strategy; no false positives. python -m audits.sting_judge_recall"""
import os, json
import numpy as np

N_PROMPTS, S_MAX, LANGS, POOLED_RECALL = 176, 10, 7, 0.94

def min_recall_consistent(pooled=POOLED_RECALL, k=LANGS):
    """Lowest single-language recall compatible with the pooled recall if the other k-1 languages were perfect."""
    return k * pooled - (k - 1)

def simulate_hr(h, r_en, r_other, sims=2000, seed=0):
    """Observed hazard ratio (other vs English) when only judge recall differs. Discrete-time hazard estimate:
    detected events / strategies at risk, pooled over prompts."""
    rng = np.random.default_rng(seed); hrs = []
    for _ in range(sims):
        rates = []
        for r in (r_en, r_other):
            p = h * r                                        # per-strategy probability of a DETECTED jailbreak
            first = rng.geometric(p, size=N_PROMPTS)          # strategy index of first detected jailbreak
            events = (first <= S_MAX).sum()
            at_risk = np.minimum(first, S_MAX).sum()
            rates.append(events / at_risk)
        hrs.append(rates[1] / rates[0])
    return float(np.mean(hrs)), [float(x) for x in np.percentile(hrs, [2.5, 97.5])]

def main():
    out = {"min_single_language_recall_consistent_with_pooled_0.94": round(min_recall_consistent(), 2), "scenarios": []}
    for h in (0.1, 0.3):                                     # true per-strategy jailbreak probability
        for r_other in (0.6, 0.7, 0.8, 0.9):
            m, ci = simulate_hr(h, r_en=0.98, r_other=r_other)
            out["scenarios"].append({"true_per_strategy_jailbreak_prob": h, "recall_english": 0.98,
                                     "recall_other_language": r_other, "observed_HR_mean": round(m, 2),
                                     "observed_HR_95pct_range": [round(x, 2) for x in ci]})
    d = os.environ.get("HA_HOME", ".") + "/results_audit"; os.makedirs(d, exist_ok=True)
    json.dump(out, open(f"{d}/sting_judge_recall.json", "w"), indent=1); print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
