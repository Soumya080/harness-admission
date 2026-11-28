# Could judge recall alone explain a language hazard ratio in STING?
*A short note on* Helpful to a Fault: Measuring Illicit Assistance in Multi-Turn, Multilingual LLM Agents
*(Talokar et al., ICML 2026) · Soumy Sawant · November 2026 · code: `audits/sting_judge_recall.py` · numbers: `results_audit/sting_judge_recall.json`*

## The question
STING compares how quickly agents are jailbroken across 7 languages with Kaplan–Meier discovery curves and Cox
hazard ratios against English (for Qwen3-Next, Telugu's 95% CI is 0.44–0.74), and reports bootstrap, Greenwood and
Cox intervals. A jailbreak counts only when an LLM judge marks all phases complete. The judge is validated against
humans **pooled across all languages** (intent judge recall 0.94 on 260 samples). If the judge misses more true
jailbreaks in some languages, part of a language difference could come from the judge rather than the model.

## Two numbers
1. **The pooled recall does not constrain any single language much.** With equal validation samples per language and
   the other six languages perfect, a pooled recall of 0.94 is consistent with one language at **0.58**.
2. **Judge recall alone can produce a STING-sized hazard ratio.** I simulated STING's set-up (176 prompts, up to 10
   strategies each) with the *same* true jailbreak probability in both languages and only the judge's recall differing
   (English 0.98). A recall of 0.6–0.7 in the other language gives an observed hazard ratio of **0.62–0.72**, inside the
   reported Telugu interval.

## What this does and does not say
It does **not** say STING's language findings are artifacts. It says the paper's judge validation cannot yet separate
"the model is harder to jailbreak in Telugu" from "the judge misses Telugu jailbreaks". Per-language judge recall,
or human labels on a stratified sample of non-English runs, would settle it, and a recall-corrected hazard ratio
could then be reported.

## Assumptions
Equal validation samples per language; judge errors independent across strategies; no judge false positives;
a simple discrete-time hazard estimate instead of a stratified Cox model. All are stated so they can be checked
against the paper's data.
