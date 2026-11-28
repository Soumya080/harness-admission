# harness-admission
> **In short.** On GSM-Hard, starting from a normal prompt, none of 30 proposed prompt edits beat the base beyond audit
> noise, yet greedy keep-if-better acceptance committed 11 per run and its log claimed +66 points of improvement (real: +1);
> an anytime-valid gate (PACE) made 0.1 commits. On GSM8K, with one large real gain available, greedy claimed +112 points
> where a 400-item audit confirmed +69. A 100-question validation set picks the worse of two good prompts 36% of the time.


**When should an automated edit to an LLM's prompt or harness be accepted?**
Self-improving LLM systems keep an edit when it scores higher on a development set. With small,
noisy evaluations, many of those "improvements" are not real. This repo reproduces **PACE**, an
anytime-valid paired commit gate, against greedy and McNemar acceptance, with real model outputs.

## Result

Qwen2.5-3B-Instruct (executor, fp16, Tesla T4) on GSM8K; Qwen2.5-7B-Instruct-AWQ proposes 30 system-prompt
edits from the base harness's failures. A known-real edit (removing a "no working" handicap) raises
audit accuracy from **16.8% to 87.5%**. Each edit is labelled on a held-out 400-item audit set by its paired
95% interval: *helpful* (interval above 0), *harmful* (below 0) or *null* (contains 0).
1,000 simulated self-improvement runs, dev set n = 40, stochastic regime (temperature 0.7, a fresh sample per evaluation):

| Gate | Commits per run | Helpful | Null | Harmful | Final audit gain |
|---|---|---|---|---|---|
| Greedy | 9.8 | 19.1% | 73.3% | 7.6% | +69.2 pts |
| McNemar (α = 0.05) | 1.5 | 76.7% | 21.5% | 1.8% | +69.1 pts |
| **PACE** (α = 0.05, λ = 0.5) | **1.1** | **95.9%** | 3.8% | **0.3%** | +68.9 pts |

Replicated with a second simulation seed: greedy 10.1 commits / 19.0% helpful; PACE 1.1 / 96.2%
(`results/table1_s1.csv`; same model outputs, different simulated runs).

**Claimed vs real improvement** (`results/claimed_vs_real.csv`, `python -m scripts.claimed_vs_real`).
"Claimed" is what each commit showed on the dev items the gate examined, i.e. what a commit log would report;
"real" is the same commit's gain on the 400-item audit set. Stochastic regime, dev n = 40, 1,000 runs:

| Gate | Claimed total gain | Real total gain | Claimed after the first commit | Real after the first commit |
|---|---|---|---|---|
| Greedy | +112.2 pts | +69.2 pts | +55.0 pts | +6.2 pts |
| McNemar | +69.0 pts | +69.1 pts | +7.7 pts | +1.1 pts |
| **PACE** | **+67.6 pts** | **+68.9 pts** | **+2.5 pts** | **+0.7 pts** |

Greedy's log reports 1.6× the real improvement; after the first real fix it reports +55 points of further gains,
of which about 6 are real. PACE's claimed gain matches the audited gain. Replicated with a second seed
(greedy +112.9 claimed vs +69.1 real; PACE +67.1 vs +68.7).


![commits not verified helpful vs dev size](results/fig_stochastic.png)

What the ablations (`results/ablations.csv`) show:
- **Final accuracy is the same for every gate.** 27 of 30 proposed edits reach the planted edit's level, so every gate
  ends in the same place. Here a valid gate buys a *truthful commit log* (each accepted "improvement" is real), not a
  higher final score.
- **Dev-set reuse is not the cause.** Greedy with a fresh dev subset per candidate is no better
  (11.8 commits, 17.9% helpful). Its false commits come from evaluation noise between near-equal edits.
- **A fixed margin is a blunt fix.** Greedy with a 10-point margin (Ladder-style): 64% helpful; a 2-point margin is identical to greedy at n = 40.
- **Futility stopping saves ~20% of evaluation** at identical decisions (1,135 vs 1,413 items per run).
- **Prompt sensitivity.** Five meaning-preserving rewordings of the base prompt change audit accuracy by
  −5.8 to +11.7 points at temperature 0.
- **Stage 0 (simulation):** under the null, a t-test checked after every item falsely accepts 26.6% of edits;
  the PACE e-process 3.55% (`results/stage0.txt`).

Limitations: one model, one task, one obvious handicap, one proposer run. At n = 100 PACE's helpful share drops to
77% because it separates near-equal edits that a 400-item audit cannot resolve; that is a limit of the audit, not of the gate.


## GSM-Hard, clean start (no handicap)

Same pipeline on GSM-Hard (TRPrompt's benchmark), starting from the normal prompt with no planted handicap
(`results_gsmhard/`, notebook `colab_gsmhard.ipynb`, Tesla T4). Base audit accuracy 51.2%. None of the 30 proposed
edits beat the base beyond audit noise: audit gains range from −3.0 to +3.3 points (median −0.1; audit 95% CI ≈ ±4).
1,000 replayed runs, stochastic regime, dev n = 40:

| Gate | Commits per run | Claimed gain | Real gain | Harmful commits |
|---|---|---|---|---|
| Greedy | 11.2 | +65.6 pts | +1.1 pts | 7.3% |
| McNemar | 0.4 | +6.6 pts | +0.4 pts | 1.5% |
| **PACE** | **0.1** | **+1.9 pts** | **+0.1 pts** | **0%** |

- With no real improvement available, greedy still commits 11 edits per run and its log claims +66 points.
- A fresh dev set per candidate does not help greedy (13.3 commits): the errors are evaluation noise, not reuse.
- Validation resolution (`results_gsmhard/selection_resolution.json`): good prompts differ by a median 1.7 points;
  a 100-question validation set (TRPrompt's size on GSM-Hard) detects only ~11-point differences at 80% power and picks
  the worse of two prompts 36% of the time.
- "Helpful %" is uninformative here because almost no edit is truly helpful; read claimed vs real and harmful commits.

Together the two settings cover both ends: one large real gain (GSM8K, handicap) and none (GSM-Hard, clean start).
In both, greedy's log claims far more improvement than an audit confirms, and the valid gate's claims match it.

## Next
A proposed follow-up on selection in iterative prompt optimizers: [docs/proposal_dlab.md](docs/proposal_dlab.md).

## Reproduce
- **Colab (T4):** open `colab_run.ipynb` and run cells 1–7 in order (~4 h).
- **GSM-Hard, clean start (no handicap):** open `colab_gsmhard.ipynb` (sets `HA_DATASET=gsmhard`, `HA_REGIME=clean`; results in `ha_home_gsmhard`).
- **Linux GPU:** `bash scripts/setup.sh && source .venv/bin/activate && bash scripts/run_all.sh`
- **CPU dry run, fake model:** `HA_FAKE=1 HA_HOME=$(mktemp -d) bash scripts/run_all.sh`
- Tests: `pytest -q` (20 tests). Claimed-vs-real analysis: `python -m scripts.claimed_vs_real`. Validation-set resolution: `python -m scripts.selection_resolution`.

Env vars: `HA_HOME` (where cache/configs/results go), `HA_DATASET` (`gsm8k` or `gsmhard`), `HA_REGIME` (`handicap` or `clean`), `HA_DTYPE` (`half` on T4), `HA_GPU_UTIL`, `HA_FAKE=1`.

## Layout
`data/` pools · `harness/` harness + store · `runner/` executor, cache, answer extraction · `proposer/` LLM and manual edits ·
`gates/` greedy, McNemar, PACE · `sim/` run simulator · `analysis/` labels, tables · `sims/` stage-0 simulations ·
`scripts/` grid, stop check, diagnostics, report · `tests/`

## References
PACE (arXiv 2606.08106) · SEA: Self-Evolving Agents with Anytime-Valid Certificates (arXiv 2607.00871) ·
Dwork et al., *Generalization in Adaptive Data Analysis and Holdout Reuse* (2015) · Blum & Hardt, *The Ladder* (2015) ·
Bertran, Roth & Wu, *What Fits (Into Few Tokens) Doesn't Overfit* (arXiv 2606.11045)

## Related notes
[Could judge recall alone explain a language hazard ratio in STING?](docs/note_sting_judge.md): language-dependent judge recall vs language differences in multi-turn agent red-teaming (`audits/sting_judge_recall.py`).

[How small a regression can a re-audit detect?](docs/note_reaudit.md): a power analysis of re-running a published LLM-RAG safety audit after each system change (`audits/reaudit_power.py`).

## License
MIT (see `LICENSE`).
