# Claim ledger
| ID | Claim | Status and evidence |
|---|---|---|
| RFLT-001 | Residual-free models can learn the two synthetic tasks | Observed, 28-route study seed6100 and followup seed6102; limited scope |
| RFLT-002 | Longer serial looping amplifies useful gradient and guarantees learning | Rejected as a general claim; chain-rule counterexample and observed failures |
| RFLT-003 | Parallel paths allow residual-free learning | Observed under limited conditions; short-only control also succeeds |
| RFLT-004 | Deep loop is necessary to achieve success | Not established; long-branch ablation and shallow control undermine necessity for memory |
| RFLT-005 | Gain2 improves OOD addition reliably | Exploratory positive seed6102; independent 3-seed descriptive criterion FAIL (2 improved, 1 worsened) |
| RFLT-006 | Gradient magnitude alone ensures trainability | Not supported; serial gain4/sqrt increased query norm but Test remained 6.01% |
| RFLT-007 | Compression and speedup relative to residual baseline | Untested |
| RFLT-008 | Entire 19,714-route 3,000-step search complete | False: 28 complete, 19,686 structures pending |
