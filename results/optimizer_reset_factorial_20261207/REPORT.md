# AdamW state reset factorial and independent confirmation
2026-12-07 JST; base 166c7453e9fc09da9ea5bf993d59ffebf7669bfe.

## Protocol
Full 2^3 mask factorial (exp_avg, exp_avg_sq, step; 1 means zero), 2 tasks x 2 local residual flags x 3 fresh seeds =96 cells. Add 7 independent seed pairs for prespecified Mod4 local-off full reset vs no reset; 110 logical cells, 1800 updates each. Model A: 8 alternating attention/MLP sublayers, no long edges, 51,424 parameters, width32, heads4, batch16, sequence17. CPU FP32 deterministic SDPA, PyTorch2.10.0+cpu, Python3.13.5, NumPy2.3.5, SciPy1.17.0, AMD EPYC 9V74, CPU quota4, RAM4GiB, 4 single-thread workers, nonfixed clock. AdamW lr.001 warmup30, betas .9/.999, eps1e-8, wd.01, clip1, foreach=False/fused=False. All interventions preserve weights and train RNG, global LR schedule unchanged. Stop checks every 300 updates from 600 through 1500 when relative monitor CE improvement <5% and accuracy<95%. All policies share the deterministic prefix until first trigger, then each runs independently; no early performance pruning. Identical no-trigger paths reuse computed result. Logical 198000 updates, physically executed111600, six preflight updates separate. Training wall225.633s. Not an algorithm speedup claim; shared prefix saves experimental cost. Fresh seeds 2026120900..09, monitor/val/OOD-val/test/OOD-test seeds 2026120911..15; monitor128, val512, Test2048. Primary comparison fixed locally before training; not external preregistration. Test used only for all 20 prespecified full-reset vs baseline models after all110 complete. Other combinations use Validation only.

## Full factorial (three seeds, validation %)
| Mask | Memory local-off | Memory local-on | Mod4 off ID | Mod4 off OOD | Mod4 on ID | Mod4 on OOD |
|---|---:|---:|---:|---:|---:|---:|
| 000 | 5.79 | 100.00 | 69.21 | 50.52 | 99.61 | 57.81 |
| 001 | 5.92 | 100.00 | 68.49 | 45.64 | 99.61 | 58.85 |
| 010 | 5.86 | 68.10 | 44.14 | 41.02 | 84.70 | 49.54 |
| 011 | 5.79 | 100.00 | 71.16 | 41.86 | 87.04 | 50.13 |
| 100 | 5.79 | 100.00 | 49.74 | 42.77 | 99.35 | 58.59 |
| 101 | 5.92 | 100.00 | 76.37 | 44.27 | 99.41 | 57.68 |
| 110 | 6.58 | 100.00 | 44.14 | 41.02 | 99.61 | 60.29 |
| 111 | 5.79 | 100.00 | 89.26 | 66.93 | 98.24 | 59.18 |

In this finite grid, only 111 improves mean OOD vs 000 in local-off Mod4. No local-off memory cell reaches 95%. 010 damages local-on memory and Mod4. Local-on Mod4 110 is the exploratory mean OOD leader, but 2/3 seeds never trigger. Main effects across other bit settings in local-off Mod4: m +3.99 pp, v +1.90 pp, counter +5.84 pp. Two-factor interaction contrasts (standard orthogonal +/- coding, averaged over seeds and remaining factor): m*v +8.54 pp, m*step +7.86 pp, v*step +7.54 pp; three-way +4.67 pp. These are descriptive policy effects, not independent biological/mechanistic variables; trigger schedules differ after branching. No statistical claim from n=3.

## Prespecified 10-seed independent confirmation
| Mask | ID test mean | OOD test mean | Median processing seconds [range] |
|---|---:|---:|---:|
| 000 | 66.54785% | 47.30469% | 13.613 [12.896, 14.997] |
| 111 | 82.74414% | 57.53418% | 13.236 [12.896, 14.936] |

Processing time reconstructed per logical trajectory from shared prefix and own branch; excludes routine validation and model cloning/IO, concurrent worker scheduling and uncontrolled frequency, not a strict efficiency benchmark. No paid GPU.

| Metric | Paired mean gain (pp) | Bonferroni simultaneous 97.5% interval | Wins/ties/losses | Sign-flip p (unadjusted) |
|---|---:|---:|---:|---:|
| test | 16.19629 | [-2.97776, 35.37034] | 5/5/0 | 0.06250 |
| ood_test | 10.22949 | [-10.06424, 30.52323] | 4/5/1 | 0.31250 |

Prespecified PASS: OOD mean >2 pp and adjusted CI lower>0, ID adjusted lower>-2 pp. Neither met. FAIL to meet protocol criteria; evidence remains UNCERTAIN, not a proof of equivalence. Four primary panels never trigger, six trigger; 111 triggers twice in each of six. ID improves five and ties five; OOD improves four, ties five and declines one. One triggered tie remains. No new candidate chosen from Test. Paired t interval assumptions limited at n=10, sign-flip sensitivity also not significant.

## Mechanism and next finite search
AdamW uses first moment, squared-gradient second moment, and bias-correction counter jointly. Resetting only the counter while keeping moments changes the effective scale of the update, not the actual gradient. Resetting v while leaving m can create a small denominator and a large effective parameter displacement. Full reset restores coherent zero-state bias correction; the implementation is not proven optimal. Partial reset actions interact, so compare against LR pulses and bias-correction-matched controls. Related: Kingma & Ba Adam arXiv:1412.6980; Asadi et al. Resetting the Optimizer in Deep RL, NeurIPS 2023 DOI 10.52202/075280-3164; RL objective changes differ from fixed supervised loss. No novelty claim.
Next (not executed): finite reset strength grid (retain fraction 0,.25,.5,.75,1 for m and v x counter keep/reset =50 policies), compare 000/111 previously established as controls; add matched residual topology, LR pulse and data reseed in separate stages. Avoid repeating algebraically or operationally identical no-trigger paths. Fix new seeds and test only selected protocols independently.

## H/T/D/C/U
H: full reset at stagnation improves Mod4 OOD by >2 pp without ID loss >2 pp. T: paired ten fresh seeds, fixed 1800 updates, locked Test ID/OOD2048; all110 cells executed/evaluated, no early stopping based on results. D: prespecified pass false, no confirmatory superiority. C: effective LR/bias correction, adaptive schedule and stochastic trajectory, residual topology, rank collapse. U: small seed count, multiple exploratory comparisons, synthetic data, gate calibration, no matched FLOP/peak memory/GPU or LM evidence; exact-input overlap check does not exclude semantically equivalent examples. Fixed trigger thresholds and reset strengths only. No LR-pulse or separate bias correction ablation yet.

## Audit and reproduction
All 110 checkpoint SHA256 and train-stream hashes independently verified, 172 validation metric recomputations, 40 Test correct-count recomputations, 8 preflights for mask isolation and full reset equivalent to fresh optimizer first step, no nonfinite failures; 19 task/local/seed panels and 30 logical cells share exact final weights because no trigger. 86 distinct final parameter digests. Zero exact ordered visible-input overlaps for current primary Mod4 train/monitor/val/OOD-val/Test splits; semantic duplicates not excluded. 171 reset events across all cells. Protocol and code SHA256 stored; all logs, raw data and 110 checkpoints in separately delivered ZIP; GitHub contains code, exact counts and report. No original 19,714-route enumeration changes. No running jobs.
Reproduce from a fresh directory with pilot.py, factorial.py, analyze.py: export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u factorial.py; python -u analyze.py. Analysis requires all110 completed, evaluation lock is written before generating Test.
