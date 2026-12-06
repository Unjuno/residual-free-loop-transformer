# Limitations — 2026-12-07
- Validation-only exploratory results; same 3 seeds at both budgets, not independent repetitions. Test not generated. Budget choice after baseline calibration.
- Synthetic tasks, small width32 untied model; not the original loop routes or LLM evidence. C/D have matched distances/count but different source/receiver distribution and op parity. 150-step failure cannot refute learning at longer budgets.
- Rank/gradient correlations and frozen ablation are diagnostic, not causal evidence of necessity during learning. Only one validation example per model for query-logit Jacobian; no full Jacobian/information retention.
- No measured FLOPs, memory peaks, inference latency or accuracy-matched wall-time benchmarks; no claim of efficiency superiority. CPU times under concurrent workers and uncontrolled frequency.
- Only exact/gain2/mean tested in neural training; full nonlinear iterative adjoints, learned transformations, filters, merges, scheduling, backward-only skips and joint search unfinished. No SOTA reproduction. Literature first-pass, not complete appendix/code audit.
- Full raw JSON, logs, weights and diagnostics delivered as separate checksum-verified ZIP, not committed to repo. GitHub contains exact per-run validation counts/losses/time/clipping export, code, audit summary, docs.
- Historical original 19,714-route search remains incomplete. Do not overwrite earlier evidence.
