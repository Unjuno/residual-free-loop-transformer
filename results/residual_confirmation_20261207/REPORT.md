# Independent confirmation and actual truncated-adjoint training (2026-12-07 JST)

## Scope and reproducibility
Base commit b0a0b6ad5ed53add89a3608d7c7ab211da383a0e. 100 fixed confirmation runs, 150,000 updates; 18 separate exploratory runs, 27,000 updates. All completed; no nonfinite failures. CPU AMD EPYC 9V74, four-core quota, 4 GiB, four workers each one thread, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, FP32 batch16 width32, 51,424 parameters in confirmation, AdamW, 1,500 updates, LR warmup30, wd .01. Clock not fixed/measured. No GPU or paid compute. No actual GPU parallelization, measured FLOP equivalence, peak memory, or inference speed claim.

Copy the five exact source files from [confirmation](../../experiments/residual_topology/confirmation/) to a NEW working directory. Run:
```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python confirm.py --workers 4
python analyze.py
python truncated.py
```
The protocol is locked before training; analyze requires all 100 complete models and verifies streams and hashes before generating Test. The truncated panel has separate seeds and Validation only. Its source was fixed before the confirmation Test; the truncated job lock is written just before that separate training. Training outputs and evaluation directories should not be overwritten.

## Confirmation
Seeds 2026120730..39, train RNG 700000+seed; validation 2026120741, OOD validation 2026120744, Test 2026120742, OOD Test 2026120743. 512 validation and 2048 test examples per split. Fixed eval steps every100; 95% first hit restricted at 1500 if not reached. LR/clip controls secondary. Confirmation source and four primary contrasts fixed locally before training (not externally timestamped preregistration). Simultaneous two-sided 98.75% paired t CIs (Bonferroni four); n=10, normality assumption weak especially ceiling effects; exact sign-flip sensitivity also not significant after correction. No Test-adaptive selection.

| Task | Cell | Mean ID Test % | Mean OOD Test % | Restricted steps to 95% | Median update time s |
|---|---|---:|---:|---:|---:|
| Memory | A | 83.228 | - | 1150 | 10.887 |
| Memory | F | 83.257 | - | 1180 | 10.813 |
| Memory | G | 91.621 | - | 1150 | 10.702 |
| Memory | B | 91.733 | - | 1150 | 10.925 |
| Memory | A_lr2 | 83.647 | - | 930 | 10.551 |
| Memory | A_clip2 | 81.377 | - | 1220 | 10.623 |
| Mod4 | A0 | 80.396 | 51.924 | 1320 | 10.879 |
| Mod4 | e6_8_off | 92.568 | 65.024 | 1130 | 11.170 |
| Mod4 | e6_8_on | 98.545 | 57.837 | 930 | 11.296 |
| Mod4 | e2_8_on | 99.033 | 59.673 | 870 | 11.227 |

Memory G vs A +8.3936 pp, CI [-17.1285,33.9156], two positive, seven tied, one negative. Restricted steps A-G mean 0, CI [-113.5953,113.5953]. Mod4 e6_8_off vs e6_8_on OOD +7.1875 pp, CI [-13.1013,27.4763]; vs e2_8_on +5.3516 pp, CI [-16.3475,27.0507]. All four adjusted sign-flip p=1. No superiority threshold passed. This is insufficient evidence, not proof of no effect. Seed 2026120738 rescued by G (17.8711% -> 100%); F does not rescue. All ten G trained weights load into ordinary A and torch.equal logits on Test. F loads into B likewise. torch.equal is exact elementwise equality, not a byte-level signed-zero test. No latency claim. Sampled actual AdamW displacement diagnostics at updates1/300/750/1500: G loss increases 0/40, median true descent cosine 0.331727; A 0/40 and 0.306169. Addition across conditions 26/160 same-batch loss increases. No unconditional descent guarantee. FP32 gradient cosine can round slightly above 1; it is a numeric artifact.

## Actual truncated-adjoint training
Separate seeds 2026120750..52; fixed B single edge and D many-to-one; local residual off, train RNG 700000+seed, validation 2026120753 and OOD validation 2026120754, 512 each; no Test. Source fixed based on previous diagnostics, not this confirmation Test. 36 preflight cases, k9 exact relative error 0.0 on six initial states. k2 performs one input VJP pass plus parameter VJP pass, k4 three input passes plus parameter pass; native fuses input and parameter reverse. No matched FLOP claim.

| Top | Method | ID Val % | OOD Val % | Median update time (range) s |
|---|---|---:|---:|---|
| B | native | 94.141 | 69.596 | 11.019 (10.823-11.276) |
| B | k2 | 77.865 | 28.255 | 15.608 (15.099-15.828) |
| B | k4 | 83.073 | 38.021 | 23.459 (22.907-24.057) |
| D | native | 98.763 | 69.661 | 11.098 (10.456-11.252) |
| D | k2 | 84.049 | 35.482 | 15.757 (14.577-15.793) |
| D | k4 | 95.768 | 64.323 | 23.136 (22.393-23.472) |

Truncated methods are worse in mean validation performance and slower at equal updates on this CPU. Diagnostic alignment at frozen weights did not ensure a useful training trajectory. Actual GPU parallelization remains untested. No novelty or general LLM superiority claim. Historical original 19,714 topology search unchanged; multi-edge grid pending; no background jobs.

## Audit and full archive
Exact per-seed counts: [confirmation](counts.tsv), [truncated](truncated_counts.tsv), [audit](audit.json). Source blobs and the three tables/audit have been checked against the local Git object IDs. Confirmation: 100 hashes, 20 recomputed streams, paired params and initial hashes matched, 400 sampled actual updates, 20 deployment equality cases, test predictions recomputed. No exact ordered visible-input overlap with current training or evaluation splits, not a guarantee against semantic duplicates. Truncated: 18 hashes, paired init/stream/params matched, 36 preflight cases, 72 sampled updates. No Test. Protocol SHA256 caee19014bf411a76ffa25b602474849dae504ddc3031dc16af2d8e39d25cdb5; truncated protocol SHA256 1b22ff5be77d33f29040036d2744920011dab17a3cfdd69225e0e002e48399bc.

Full raw archive supplied separately to the user: residual_confirmation_20261207_full.zip, 23,514,185 bytes, 262 files, SHA256 37e9868d4ae90c1388ffb084aaddb4d86104890e9fe9aac84182a110264e539f. All members verified against manifest (except manifest itself; archive CRC checked). Full checkpoints, predictions, all run JSONL, per-step curves and diagnostics, exact environment locks and logs are in the archive, NOT committed to Git. This repository contains the exact runnable source, counts and audit.

## Next protocol
Do not scale k2/k4 unchanged. Prioritize adaptive backward-only bypass with matched LR/clip controls and a predeclared compute budget. Before new Test, use independent discovery validation seeds to compare constant gains, norm control, and guarded descent using actual AdamW displacement. Measure guard overhead; true-gradient oracle may negate speed benefit. Then freeze selected candidate and independently power/confirm; original multi-edge enumeration, local-off memory 1->7/2->8 confirmation, k1/k3/k8 neural training, true GPU parallel timing and strong literature comparators remain pending. Avoid reusing these Test seeds for selection.
