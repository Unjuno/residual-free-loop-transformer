# Residual-Free Loop Transformer (RFLT)

Public research: residual-free forward computation routes and backward-only gradient transformations. 日本語の研究報告と再現コードを公開する。

## Current findings (2026-12-05 JST)
- Earlier fixed-budget route search: 19,714 enumerated, 28 fully trained (58 runs including controls). A residual-free parallel model attained 100% on synthetic tasks. Long-branch necessity not established.
- New **370** completed runs (336 exhaustive 150-step pilot; 28 full-width 1,500-step followups; 6 independent seed checks). In a new seed, residual-free serial ABAB remained at 6.01% memory accuracy for all six transforms, while A / BAB reached >=99.85%; shallow A alone achieved 100%.
- Addition OOD: gain2 improved seed6102 from 63.15% to 95.70%; independently 2 seeds improved and 1 worsened. The prespecified descriptive support criterion failed. No general claim of gradient amplification, recurrence necessity, compression or LLM superiority.
- 39,372 candidate runs and four controls remain in the original 3,000-step route protocol. No ongoing background job.

## Evidence and reproduction
- [Latest report (Japanese)](results/2026-12-05-gaf/REPORT_JA.md)
- [All 370 new runs](results/2026-12-05-gaf/all_runs.csv), [audit](results/2026-12-05-gaf/audit_summary.json)
- [Original 28-route results](history/2026-12-05-routes/RESULTS_2026-12-05.md), [all original 58 runs](history/2026-12-05-routes/summary_n2.csv)
- [December 2 gradient study](history/loop_gradient_report_2026-12-02.md), [November 24 study](history/loop_residual_experiment_report_2026-11-24.md), [November 21 historical literature review](history/looped_transformer_causal_review_2026-11-21.md)
- [Research roadmap](docs/ROADMAP.md), [claim ledger](docs/CLAIMS.md), [reproduction](docs/REPRODUCIBILITY.md).

Forward candidates use no residual or input reinjection; all parallel branches are transformed before arithmetic-mean merge. The finite stagewise enumeration is not an enumeration of arbitrary graphs. Gradient transforms are custom adjoints, not necessarily exact gradients. CPU branches are executed sequentially. The large binary checkpoint archives are retained separately, not committed to Git. Historic 11/24 raw checkpoints were not recovered in this revision. Original route JSONL can be regenerated from the exact enumerator and verified against the locked SHA256. Historical references have not been reverified in this revision.
