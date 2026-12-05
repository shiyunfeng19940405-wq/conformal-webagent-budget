# Conformal Candidate-Budget Allocation for Web Agents

Research code for a thesis project (in submission, 2026): **candidate-budget allocation for LLM web agents, with conformal coverage guarantees that keep the full denominator honest**.

LLM web-agent systems cap how many candidate actions are considered per step.
Most coverage claims quietly drop steps and sites from the denominator; this
project keeps every dropped unit in the denominator and calibrates the
candidate budget with conformal prediction.

## What's in the box

- **`cpu/` — full analysis chain (pure CPU, runs in minutes).** Quality gates,
  conformal set construction, oracle comparisons, decomposition and
  reconciliation audits, 1,000-run resampling experiments, and protocol
  ablations (E0–E28 series), plus a lemma self-test and an official audit
  script.
- **`gpu/` — cloud training/scoring pipeline.** Env verify → data download →
  dataset build → QLoRA fine-tuning → binary scoring/eval, driven by a frozen
  config (`gpu/freeze.json`).
- **`data_pipeline/` — dataset preparation:** evidence fetching, deterministic
  replay, and human-coder agreement checks.

## Method highlights

- **Full-denominator conformal budgeting.** Conformal calibration of the
  keep/drop threshold such that coverage guarantees hold over *all* steps —
  dropped steps stay in the denominator instead of vanishing from the claim.
- **Budget-allocation rules under matched budget.** Fixed-K baselines and an
  adaptive two-point mixture, evaluated on a K grid of
  {1, 2, 3, 5, 10, 20, 50} with K=50 as the primary operating point.
- **Audit experiments.** Strict-quantile route with an event-equivalence
  lemma, IPW/AIPW reconciliation, rank-tie scans, size-matched adjacent
  baselines, macro-average protocols, and cost accounting.

## Reproducibility

- Scorer: **Qwen3.5-9B** (pinned revision `c2022362…`), binary keep/drop head,
  QLoRA (r=16, 4-bit nf4), seed **20260901** — all frozen in `gpu/freeze.json`.
- Data: built from **WebLINX** (McGill-NLP), train/valid splits only;
  evaluation on a held-out set of **20 sites**.
- Data and model weights are **not** redistributed.

## Status

Thesis in submission. Code shared as a research artifact.

## License

[MIT](LICENSE)
