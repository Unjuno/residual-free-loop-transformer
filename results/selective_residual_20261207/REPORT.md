# Selective residual improvement (2026-12-07 JST)
Base: 403212734b9194e7f5e34a3adb2804a8f5a76965. Separate residual-improvement study; user approved relaxing the previous no-identity-shortcut restriction for this direction. Original 19,714-route study unchanged. No new input reinjection or long edges. No paid GPU or ongoing jobs.

## Protocol
Primary 10 methods x 2 tasks x 3 fresh seeds =60, plus 6 orthogonal-only controls added after primary lock based on literature, not independent confirmation. 66 completed, 118800 actual optimizer steps, 1800 per run, no failures, no Test. Seeds2026121600..02, train RNG700000+seed, ID val2026121610 and OOD val2026121611 (512 examples each). CPU AMD EPYC9V74, quota4 cores, Python3.13.5, torch2.10.0+cpu, NumPy2.3.5, deterministic FP32 SDPA, width32, 4 heads, 8 alternating pre-norm attention/MLP sublayers, batch16, 51424 trainable parameters, AdamW lr.001 wd.01 clip1 warmup30 foreach=False. Primary 4 single-thread workers, extra control 1 single-thread worker concurrently. No fixed/measured clock. Plain/standard forward and gradient equality to prior pilot verified at preflight; finite gradients for all primary methods; no preflight optimizer steps. No modified adjoints.

## Methods
Plain u; standard x+u; attention/MLP-only skip at corresponding sublayers; half_fixed u+Px where P keeps first16 channels; half_rotate alternates P and I-P; fixed025 u+.25x; fade025 decreases skip1 to .25 over1200 updates; normcap x+u*min(1,sqrt((||x||²+eps)/(||u||²+eps))); orthcap first removes parallel component v=u-x*(x·u)/(||x||²+eps), then caps v; orth_only x+v, eps=1e-8. All exact autograd. Ideal orthcap eps=0 for nonzero x bounds state norm between ||x|| and sqrt(2)||x|| via orthogonality, not gradient/Jacobian bounds. Real epsilon makes approximate. Pure skip product is P for fixed projector and zero for alternating complementary projectors; nonlinear routes remain. No claim that orthogonality itself guarantees novel information or trainability.

## Outcomes
Three-seed means in %, exact per-seed counts in counts.tsv.
|Mode|Memory ID|Mod4 ID|Mod4 OOD|
|---|---:|---:|---:|
|plain|7.49|75.85|56.64|
|standard|81.58|99.61|65.56|
|attention|38.54|99.35|73.11|
|mlp|7.49|97.53|72.72|
|half_fixed|100|98.76|54.49|
|half_rotate|7.49|99.22|56.38|
|fixed025|7.49|86.13|64.13|
|fade025|7.49|98.70|64.26|
|normcap|77.86|97.72|61.07|
|orthcap|100|98.89|68.55|
|orth_only|100|99.09|57.75|

Memory half_fixed, orthcap, orth_only each rescue the same seed; +18.4245pp vs standard, unadjusted paired t95 [-60.8497,97.6986], n=3. Half_fixed vs half_rotate all three improve, orientation remains untested. Orthcap Mod4 OOD +2.9948pp, one win two losses, unadjusted t95 [-66.5276,72.5172]. MLP-only OOD +7.16pp all 3 positive but memory collapses. First observed Memory >=95% at [1200,None,1200] standard, [1200,1200,1200] half_fixed, [1500,1500,1200] orthcap, [1200,1500,1200] orth_only (eval interval300). No acceleration claim. Timing median(range) seconds Memory standard22.835(20.403–22.928), half_fixed18.546(16.808–24.725), orthcap27.272(22.520–30.597), orth_only28.378(27.851–30.930); Mod4 standard23.467(16.236–24.884), half_fixed24.046(19.526–24.371), orthcap25.179(24.310–30.658), orth_only27.997(27.756–28.008). Concurrent CPU, varying contention, no controlled FLOPs/time benchmark. All sublayers still executed. No parameter reduction.

## Counterfactual probe
33 final Memory models, 512 fresh examples seed2026121612. Swap relevant destination with next row destination (different answer) or swap two non-query row destinations (same answer). Swap preserves destination permutation but may violate original single-cycle condition. Means original accuracy/relevant pair both correct/irrelevant pair both correct: standard81.05/72.53/79.36%; plain6.38/0/6.38%; half_fixed,orthcap,orth_only all100/100/100%. Descriptive, not confirmatory Test or causal mediation. Full prediction arrays in separate archive.

## Literature and decisions
Orthogonal Residual Update is existing work (Oh et al., NeurIPS2025, DOI10.52202/085713-2409, https://proceedings.neurips.cc/paper_files/paper/2025/hash/67c15da4a9340140c60783d9a175fd3f-Abstract-Conference.html); orthcap adds norm limit, not claimed novel. ReZero arXiv:2003.04887, DeepNorm arXiv:2203.00555, BranchNorm arXiv:2305.02790 scales non-residual branch, DCA https://proceedings.mlr.press/v267/heddes25a.html, Review Residuals arXiv:2606.31859. Abstract-level check, not full reproduction.
H: persistent partial skip and orthogonal bounded updates may improve trainability and OOD. T: fixed finite grid, paired initialization/data, 33 counterfactual probes. D: exploratory promising, no independent PASS. Next freeze >=10 fresh seeds and new Test comparing standard/half_fixed/orthcap/orth_only, mask orientations/ranks and depths, require targeted mean >2pp and corrected CI lower>0, noninferiority 2pp on other task, matched compute separately. C: one rescued seed, basis interaction, norm scaling/clipping, task specificity. U: n3, unadjusted wide CIs, shared validation, no Test or historical duplicate audit, CPU timing only. No general or LLM-scale superiority. 

## Audit and reproducibility
66 weights SHA256 checked, 6 shared train streams recomputed and checked across66 runs, 99 final metrics recomputed exactly, all initial/data/parameter matching, no nonfinite failures. Primary wall356.690s and orth-only183.327s overlap. Local locks before panels, not externally registered. Copy four sources in experiments/residual_topology/selective_residual to fresh directory; set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; run python -u selective.py, python -u orth_control.py, python analyze.py. Sequential replay changes timing contention. Full 147-member separately delivered ZIP selective_residual_20261207_full.zip, 12951124 bytes, SHA256 f94ea7ef99b03b2cf673dafd767aa34e9280e0f4fae895f63808c70b0180403c, all entries verified against manifest, CRC verified. Git contains exact source and counts, report and audit, full raw data/weights/archive not uploaded.
