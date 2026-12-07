# Stagnation-triggered virtual residual search and cheap interventions
2026-12-07 JST, base 03b439ee686830fc5450015e340542cd7f97cf13. Exploratory validation-only results. Historical 19,714-route enumeration unchanged.

## Environment and protocol
Four fresh discovery seeds 2026120830..33. Synthetic memory (local residual on) and Mod4 (local residual off); no causal cross-task comparison. 8 alternating sublayers, width32, heads4, batch16, 51,424 parameters, AdamW lr.001 (LR2=.002), warmup30, wd.01, clip1, defaults for betas/eps, deterministic CPU FP32 SDPA. Python3.13.5, torch2.10.0+cpu, numpy2.3.5, AMD EPYC 9V74, four-core quota, 4GiB, four single-thread workers, uncontrolled clock. No paid compute/GPU. Train RNG 700000+seed; monitor128 seed2026120842; ID512 validation seed2026120840, OOD512 seed2026120841. No Test. Protocol locked locally before each respective panel; panel2 chosen after panel1 on same discovery seeds and validation. No exact/semantic duplicate check in this experiment.
Monitor every300 retained steps; after600, trigger if relative monitor ID CE reduction <5% and monitor accuracy <95%. Periodic ignores gate. Six candidates: ordinary, fixed1->8 backward-only gain.5, random identity, random signed diagonal, two data RNG changes. Data-only pool ordinary plus five RNG changes. Clone weights, AdamW moments and RNG, train six candidates to1, three to10, two to50, always keep ordinary until final selection. Each event 113 actual gradient/update calls, 50 retained,63 discarded; fresh ID64 calibration at each stage, 11 calibration forwards plus separate ID/OOD128 diagnostics not used for selection. Commit winner weights, optimizer and RNG; revert edge to ordinary after event. Matched random uses same per-event costs and randomly prunes/selects; realized event counts may differ. All 56 cells use equal 1800 actual update calls including discarded candidates, not strict FLOP/time parity. 
Panel2 24 further runs: cheap_data randomly changes data generator RNG to one of five possibilities; cheap_joint randomly selects same six mixed options, with edge50 updates and new RNG persisting; moment_reset recreates AdamW (both moment buffers and bias correction step counter reset), retains weights, original data RNG and global LR schedule. No speculative updates. All use same 1800 updates, same trigger. No independent confirmation.

## Retrospective pruning (prior 128 branch trajectories, 16 states; no new updates)
8 candidates, choose by prior calibration at specified horizons and measure same branch at100 on old separate holdout. Ordinary always survives until final.
|Schedule|Selection calls|Memory ID delta pp|Mod4 OOD delta pp|Matches full50 choice (16)|
|---|---:|---:|---:|---:|
|1/10/50 8->4->2|124|-.439|+2.441|3|
|10/25/50 8->4->2|190|+.098|-.146|5|
|25/50 8->2|250|+.098|+4.443|8|
|full50|400|+.439|+4.834|16|
Hypothetical costs exclude continuing to100, evaluation and copying. Posthoc; no claim of deployment benefit.

## Actual training (80/80)
|Method|Memory ID %|Mod4 ID %|Mod4 OOD %|Memory median processing s|Mod4 median processing s|
|---|---:|---:|---:|---:|---:|
|base|81.98|91.06|54.39|13.093|13.085|
|fixed|79.49|87.70|45.80|13.320|12.665|
|lr2|81.05|30.76|24.66|12.523|12.964|
|periodic|81.25|78.47|63.18|13.152|13.423|
|trigger|81.30|79.64|59.38|13.190|12.858|
|trigger_random|81.45|90.48|62.79|13.008|13.301|
|trigger_data|80.52|94.73|61.87|13.145|12.884|
|cheap_data|81.20|94.53|66.36|13.152|13.298|
|cheap_joint|83.11|93.12|64.01|13.047|13.109|
|moment_reset|80.57|96.34|73.83|13.162|12.738|
Four paired seeds per cell. Exact counts and time ranges in counts.tsv and cheap_counts.tsv. Processing includes monitoring, branch cloning, candidate evaluation and discarded updates; routine validation/weight IO excluded. Concurrent timing, not strict speed benchmark. Wall panel1 189.065s and panel2 81.904s excluding preflight.
Mod4 periodic vs base +8.79 pp (unadjusted paired t95 [-21.06,38.63]); trigger +4.98 pp [-24.33,34.29]; trigger_data +7.47 pp [-15.61,30.55]. Trigger vs trigger_random -3.42 pp [-8.25,1.41], zero wins, one tie, three losses. Both same total update budget; per-event trigger counts differ. Cheap_data +11.96 pp [-17.77,41.70], cheap_joint +9.62 pp [-14.57,33.81]. Moment reset +19.43 pp [-10.04,48.91], three wins and one tie. OOD per-seed counts reset [390,297,430,395]/512 versus base [390,146,225,353]/512. Reset times none,1500,600,1500 respectively; non-triggered model exact weights to base. ID also +5.27 pp. Same train RNG/stream; effect not necessarily due to stale moments alone: both moments and bias-correction counters reset simultaneously. All memory conditions solve3/4; no failed seed rescue. No confirmatory superiority or speed claim, n4, multiple comparisons, followup uses same discovery seeds. No evidence sophisticated candidate scoring beats cheap intervention. 

## Audit
56 primary jobs: 100800 actual calls, 97650 retained, 3150 discarded, 50 search events. 24 followup jobs: 43200 actual=retained, 28 cheap interventions. Combined 144000 calls excluding 26 preflight calls. 80/80 completed, 80 hashes and retained streams independently recomputed, 120 final validation metrics exactly recomputed, 80 deployment equality checks, six no-event weight comparisons exact, zero nonfinite failures. Two clone/replay preflights. Source and count TSVs checked against local Git blob IDs. Full archive delivered separately: stagnation_halving_20261207_full.zip, 15,762,771 bytes, 183 files, SHA256 0db626fadc6c0ac9b6462e6904b2c99e2593cfe0714f50ad3524e2785e91f10b. Manifest and CRC verified. Full per-run JSON, checkpoints, logs, exact protocols, analysis and detailed report in archive, not uploaded to GitHub; discarded weights/optimizer checkpoints not retained. All jobs ended.

## Related work and followup
Successive Halving (Jamieson & Talwalkar, AISTATS 2016, https://proceedings.mlr.press/v51/jamieson16.html), Hyperband (Li et al., JMLR 2018, https://jmlr.org/papers/v18/16-558.html). Asadi et al., Resetting the Optimizer in Deep RL, NeurIPS 2023, DOI 10.52202/075280-3164 (https://papers.nips.cc/paper_files/paper/2023/hash/e4bf5c3245fd92a4554a16af9803b757-Abstract-Conference.html). Optimizer reset itself not novel; changing RL objectives differ from supervised synthetic tasks. No full reproduction of prior work.
H: optimizer history influences OOD under stagnation gate. T: next independently fixed >=10 seeds, fresh Test, first/second moment and counter controls, LR pulse, reseed, residual-on matched models. D: require mean OOD +2 pp and corrected CI lower >0, ID noninferiority margin -2 pp, cost bound fixed before training. Current exploratory effects UNCERTAIN. C: effective LR, moment/bias correction, stochastic regularization, trigger noise, seed selection. U: n4, unadjusted CIs, posthoc selection, CPU-only, task/local confound, no FLOP/peak memory/LLM benchmarks. Do not scale costly search until beating cheap controls.
Reproduce: copy the seven sources under experiments/residual_topology/stagnation_halving to a new workdir; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; python -u halving.py; python analyze.py; python -u cheap.py; python analyze_cheap.py. Retrospective: python replay_analysis.py --prior /path/to/previous/adaptive_virtual_residual_20261207/horizon_runs. Fresh output directories only. See archive for exact locks and raw data.
