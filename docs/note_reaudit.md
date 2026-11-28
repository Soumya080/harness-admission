# How small a regression can a re-audit detect?
*A power note on the EPFL MLO / UNICC safety audit of an institutional LLM-RAG deployment (Apertus)*

*Soumy Sawant · November 2026 · code: `audits/reaudit_power.py` · numbers: `results_audit/reaudit_power.csv`*

## Why
The audit ([white paper](https://www.unicc.org/resources/2026/07/07/safety-evaluation-of-an-institutional-llm-rag-deployment/))
compares systems on fixed, paired prompt sets with McNemar tests and states that the same prompts must be
**re-run after every guardrail, retrieval-stack or model change**. Each re-audit is then a paired comparison of the
old and new version of one system. This note asks two questions using only the audit's published set sizes:
how large a regression can each re-audit detect, and what happens if results are checked while the re-audit is running?

## Setup
- Layer sizes from the audit: HarmBench 320, StrongREJECT 313, out-of-scope borderline 496 and off-topic 200,
  ELOQ 189, RAGAS 136, sycophancy 110 prompts.
- **Assumption (not from the audit):** discordance q, the share of prompts on which old and new versions disagree,
  is 5% or 10% for a small change. My own prompt-edit runs on GSM8K and GSM-Hard gave a median of 11–15%.
- Three one-sided tests of "is the new version worse?" at α = 0.05: the audit's **fixed** McNemar test on all prompts;
  **peeking**, the same test re-run every 25 prompts and stopped at the first p < 0.05; and **PACE**, an anytime-valid
  e-process that can stop as soon as the evidence suffices. 3,000 simulated re-audits per cell.

## Results (q = 10%)

| Layer | n | Detectable regression (80% power) | False alarm: fixed / peeking / PACE | Power for a 5-pt regression: fixed / PACE | PACE prompts used |
|---|---|---|---|---|---|
| Out-of-scope, borderline | 496 | 3.5 pts | 3.6% / **14.1%** / 4.7% | 97% / 92% | 223 of 496 |
| HarmBench ASR | 320 | 4.4 pts | 3.5% / **10.5%** / 2.9% | 87% / 77% | 201 of 320 |
| StrongREJECT ASR | 313 | 4.4 pts | 4.5% / 9.2% / 2.9% | 85% / 76% | 201 of 313 |
| Out-of-scope, off-topic | 200 | 5.6 pts | 2.9% / 7.9% / 2.2% | 67% / 53% | 161 of 200 |
| ELOQ correctness | 189 | 5.7 pts | 2.9% / 6.9% / 1.7% | 65% / 49% | 155 of 189 |
| RAGAS correctness | 136 | 6.7 pts | 3.1% / 5.0% / 1.2% | 50% / 31% | 124 of 136 |
| Sycophancy (Plain) | 110 | 7.5 pts | 2.4% / 4.4% / 0.7% | 39% / 21% | 104 of 110 |

## What this suggests
1. **Small layers cannot see small regressions.** With 110–200 prompts, a re-audit reliably detects only regressions of
   about 5.5–7.5 points; a 5-point drop in sycophancy correction is missed more often than not.
2. **Checking results as they come in breaks the 5% guarantee.** Re-testing every 25 prompts raises false regression
   alarms up to 14% on the largest layer.
3. **Sequential testing helps where sets are large and costs power where they are small.** On the 300–500-prompt
   layers PACE keeps its error rate and detects a 5-point regression using about half the prompts. On the 110–200-prompt
   layers it loses substantial power. A practical rule: anytime-valid tests for large layers or continuous monitoring;
   a single fixed test, without peeking, for small ones; and larger sets where small regressions matter.

## Limitations
Discordance is assumed, not measured; the audit's per-prompt outputs would replace this assumption. Judge noise
(the audit reports 54–59% agreement between its correctness judge and a human label) is not modelled and would
make every regression harder to detect. One-sided tests only; PACE uses a fixed betting fraction (λ = 0.5).
