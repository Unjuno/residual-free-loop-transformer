# Adaptive virtual backward seed search and checkpoint branching
2026-12-07 JST. Base 7bedc028e05cf78afe29b9e141f5891bd660fd7a. Exploratory, no independent Test.
## Reproduce
Copy four files from ../../experiments/residual_topology/adaptive_virtual into a new working directory. Python3.13.5, torch2.10.0+cpu, numpy2.3.5, scipy1.17.0; Linux AMD EPYC 9V74 four-core CPU quota, 4 GiB, four single-thread workers, FP32 deterministic SDPA, frequency not fixed/measured. Run:
```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u adaptive.py
python analyze.py
python -u horizon.py
```
Do not overwrite existing directories. Lock files written before each respective panel. Source blobs and three public data exports verified against local Git object hashes. Full 115-member archive separately delivered: adaptive_virtual_residual_20261207_full.zip, 9,568,726 bytes, SHA256 e930144c9e42dd5ad5fce67a059a012f644629e27592d19d139220901dde1eb0, manifest and CRC checked. Includes original per-run JSON, optimizer-step simulation records, branch trajectories, checkpoint weights, full report, protocols/logs. Branch checkpoints themselves not saved; reproducible by replay. Not uploaded to GitHub.
## Panel 1 — 40 full trainings
Seeds 2026120810–13, train RNG 700000+seed, validation seeds 2026120820/21, ID/OOD512 each. Local residual ON memory, OFF Mod4; confounded across tasks. 8 alternating sublayers, width32, heads4, batch16, 51424 parameters, AdamW lr.001 warmup30 wd.01 clip1, foreach=False. All forward graphs equal. At steps1,51,...1451, six candidates (ordinary, fixed1->8 gain.5, two random identity edges and two random signed-diagonal transforms, gain .25/.5/1) generated from seed and step. Clone real weights and AdamW moments, clip candidate gradients and execute actual shadow optimizer step. Minimum calibration loss on fresh32 examples; separate diagnostic holdout32. Hold chosen candidate for50 updates. Random matched performs same scoring but uses predetermined random choice, cheap random skips scoring. Base extended to2100; compare all modes at1500. No weight reinitialization. Extra zero-forward edges use modified adjoints, not exact original gradients.
|Mode|Memory ID %|Mod4 ID %|Mod4 OOD %|Memory median update time s|Mod4 median update time s|
|---|---:|---:|---:|---:|---:|
|base|79.20|91.50|47.02|10.56|10.35|
|fixed|81.69|84.72|43.16|9.85|10.08|
|random|79.69|91.55|47.02|10.50|10.52|
|random_matched|79.69|91.55|47.02|12.76|13.13|
|select|79.10|83.84|45.36|12.89|12.97|

n=4, exact counts and time ranges in counts.tsv. Select minus base memory -0.10 pp (unadjusted paired t95 [-0.41,0.21]); Mod4 OOD -1.66 pp [-27.21,23.89]. Select vs random matched memory -0.59 pp; Mod4 OOD -1.66 pp [-8.23,4.91]. All memory modes solve3/4. On holdout immediately after shadow step, Select improvement 70/120 memory,66/120 Mod4 vs random matched 50/120,41/120, ties11/22 vs31/29; median select holdout loss change -1.07e-7/-8.17e-6. These events are not independent. Calibration improvements109/120 and98/120. At equal updates Select takes +22.08%/+25.30% median processing time vs base. Each seed's last base 100-update checkpoint at/below Select1500 measured time gives 1700–1900 steps, mean81.69%/52.29%; Select79.10%/45.36%. Approximate time comparison, not exact FLOP match, excludes routine validation and generation, uncontrolled clocks. At2100 base85.30%/57.47%. Periodic one-step selection descriptively fails efficiency/accuracy; short-term improvement not sufficient for 50-step policy.
All 40 runs, 64800 committed updates, 48 hashes, paired init/data/parameter counts, 480 simulated commits (weights and moments exactly equal), 8 cheap/matched random final parameter digests identical, 40 deployment comparisons exact logits on 32 diagnostic examples, 8 preflights passed, 0 nonfinite failures. 2880 shadow updates and 3840 scoring forward calls excluding preflight; 67200 gradient calls. Search-mode per run 1650 gradient calls, 180 shadow steps, 240 extra scoring forwards. Training wall140.57s, excludes preflight.
## Panel 2 — 128 short branches
After panel1, separate follow-up locked before branch execution. Replay eight base runs to1500, recover exact optimizer state and RNG at600 and1200. Each of16 states branched into8 alternatives: ordinary, five gradient candidates (same train stream), two fresh train-data RNGs with ordinary gradient. Online synthetic data generation changes sampled examples, not simply permutation. Joint family chooses one alternative rather than simultaneously changing both. All100 branch updates, interim horizons1/10/25/50 used for retrospective selection by ID calibration64 loss; final100 evaluated on separate ID256/OOD256. No actual adaptive deployment. Parent remains unchanged. Exact eight base replays, 128 branches complete; 12000 replay updates,12800 branch updates, wall53.57s. All seed/checkpoint effects repeated within four seeds. Exact selected indices and delta per state in horizon_counts.tsv, checkpoint-major then ascending seeds, index0=ordinary,1–5=gradient,6–7=data reseed.
|Pool|Horizon|Memory ID pp|Mod4 OOD pp|
|---|---:|---:|---:|
|gradient|1|-0.24|-0.10|
|gradient|10|+0.68|-4.20|
|gradient|25|-0.83|+3.27|
|gradient|50|+0.68|+1.07|
|data reseed|1|-1.32|+0.83|
|data reseed|10|-0.29|+3.17|
|data reseed|25|-0.44|+2.59|
|data reseed|50|-0.20|+3.71|
|joint|1|-1.56|+1.95|
|joint|10|-0.63|-0.68|
|joint|25|-0.54|+4.54|
|joint|50|+0.44|+4.83|

Joint50 Mod4 OOD 5 wins/1 tie/2 losses; ID -0.29 pp. No monotonic horizon benefit. Longer horizon may be useful; chosen descriptively, not independent confirmation. Failed memory seed ending13 at1200+100: ordinary45/256, reseeds42/256 and35/256, no rescue. Joint8 candidates x50 then chosen50 costs450 updates for100 progress, before validation/copy cost. Actual diagnostic used8x100. No efficiency claim.
## Limits and followup
Total 89600 actual updates includes speculative branches and repeated baseline replay; 2880 shadow updates separate; not all retained model updates. No Test generated. Different RNG streams but exact and semantic overlap not checked. Four seeds, repeated events/states, multiplicity, short-horizon proxy, confounding local residual/task, CPU-only and uncontrolled clocks, no GPU/FLOP/memory benchmarks. Related PBT arXiv:1711.09846, perturbed GD https://proceedings.mlr.press/v70/jin17a.html, online hypergradient adaptation arXiv:1703.04782 and https://proceedings.mlr.press/v267/chu25a.html; no novelty or saddle-point mechanism claim.
H: targeted multi-step virtual search during stagnation may improve quality at matched compute. T: new seeds, predeclared triggers and budgets, ordinary extended, random and resampling controls. D: current periodic one-step fails descriptively; longer-horizon result UNCERTAIN, independent confirmation required. C: stochastic minibatch variance, overfitting calibration, extra compute, seed/phase dependence. U: small n, repeated states, CPU timing and multiple comparisons. Next test 1->10->50 successive halving, preserve no-change option, trigger only on predeclared stagnation, random same-budget controls and equal-update/actual compute/time comparisons. No background jobs; no new paid GPU; historical 19,714 route search unchanged.
