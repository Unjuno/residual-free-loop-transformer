# Global feedback training and guarded allocation — 2026-12-08
Base 80c80cd25c4848ee52af22701eb86ad540ff8e3e. Completed prior 28 primary +20 residual-path trainings, then 20 new-seed guarded trainings. Total 68/68, 122400 main updates (86400 previous, 36000 current), no failures, no Test. Separate from original 19,714-route enumeration. All standard forward residual, width32, 8 alternating sublayers, 4 heads, batch16, 51424 params; synthetic one-hop Memory and Mod4 ID/OOD. Intel Xeon Platinum 8573C, CPU quota4, Python3.13.5, torch2.10.0+cpu, numpy2.3.5, FP32 math SDPA, FP64 Gram/solve, 4 single-thread workers; clock uncontrolled, concurrent timing. Equal updates not equal FLOPs/time.
## Prior panels
Paired seeds2026121800,01; train RNG700000+seed; Validation512 seeds2026121810/11. 28 primary modes: AdamW (.001, wd.01, clip1, warmup30), BP norm and local fixed random feedback modes with direct radius.1 updates (warmup30, no wd); exact local output head, 10 parameter blocks, joint/diag/first/strength with analytic JVPs. Rank1 training; rank2 preflight only. Max analytic JVP relative error3.01e-7, derivative abs3.31e-7 vs references. Full BP absent from candidate construction/selection, local VJPs remain. 20 residual followup on same seeds and Validation: broadcast output adjoint through identity paths, add k0/1/2 nonlinear local VJP rounds (10/18/26 local VJPs per update), all AdamW; first/joint every10 on one-hop AdamW actual displacement. Preflight k8 matches full BP within tolerance. Not an independent confirmation.
|Mode|Memory ID %|Mod4 ID %|Mod4 OOD %|
|---|---:|---:|---:|
|AdamW|100|99.80|82.32|
|BP norm|3.91|93.65|59.57|
|DFA|7.32|0|0|
|Strength|3.81|41.21|25.98|
|First|3.91|43.85|26.17|
|Diagonal|3.91|50.88|26.76|
|Joint|3.91|53.61|26.66|
|Skip AdamW|99.90|74.22|29.98|
|One AdamW|100|81.25|39.26|
|Two AdamW|100|99.32|69.04|
|One First10|100|86.23|38.48|
|One Joint10|100|89.94|47.95|
48 checkpoint hashes,4 shared streams,72 final metrics recomputed; 302400 JVP directions,1008000 local VJP calls. Timing exact per-seed and range in counts.tsv, uncontrolled concurrency. No advantage over ordinary AdamW. BP norm also fails Memory, not a pure comparison of feedback direction. Frozen path diagnostic: 12 states, 552 raw directions (46/state), 648 local VJPs,672 JVP directions,240 virtual updates, maximum derivative discrepancy5.4641e-6, no actual updates. Preserve separate paths and SVD per parameter block; trained-state gradient projection norm fraction median ~37.0% for summed10 directions vs59.1% all46, 55.4% with 18. Not training success. First diagnostic attempt interrupted at11/12, saved log/protocol; complete rerun audited, no count duplication. Diagnostic and audit scripts and data in separate full archive.
## Current guarded panel
New seeds2026121900,01; Validation512 seeds2026121910/11. Locally fixed protocol before execution. 20 trainings; 5 modes x2 tasks x2 seeds. Every20 updates, split actual AdamW proposal into 10 disjoint block directions, solve a diagonal or full Gauss–Newton quadratic by16 projected iterations initialized at proposal, radius its norm. Compare actual training-batch CE of original proposal and filtered proposal; accept if lower by >1e-7. Keep AdamW moments/counter even if filtered; no additional examples. 90 events/run, 10 JVP directions and two extra scoring forwards/event; diag and full use same JVP implementation. BP joint is full BP control. 
|Mode|Memory ID %|Mod4 ID %|Mod4 OOD %|Memory median s|Mod4 median s|
|---|---:|---:|---:|---:|---:|
|BP|100|97.07|50.78|16.86|22.65|
|Two|100|97.56|47.27|37.36|30.49|
|Two diag|100|97.85|51.66|34.61|55.76|
|Two joint|100|98.44|51.56|49.47|40.74|
|BP joint|100|98.93|51.66|29.13|26.98|
Paired OOD two_joint-two [+7.8125,+0.78125]pp mean+4.296875; two_diag-two [+12.6953125,-3.90625] mean+4.39453125; two_joint-two_diag [-4.8828125,+4.6875] mean-.09765625; two_joint-bp [-12.890625,+14.453125] mean+.78125. No full Gram superiority, n2. All Memory first observed >=95% at1200 on eval grid. 1022/1080 proposals accepted (Memory540/540; Mod4 diag168/180,joint161/180,bp_joint153/180); dependent same-training-batch events, not holdout evidence. 36000 actual main updates,561600 local VJPs,14400 full BP,10800 JVP directions,2160 extra scoring forwards, 20 hashes,4 streams,30 final metrics,1080 logged decisions audited. Wall191.094s. No controlled FLOP/time/peak memory benchmarks. 
Preflight4 updates; separate606-update guard replay (36 accepted decisions, observed loss exact to recorded); forced rejection6 paired cases12 updates, losses exact to original, parameter restoration max abs error3.64e-12, not bitwise equal. Need save exact proposed weights instead of reconstructing old+delta. 622 extra diagnostic/preflight updates not in main122400. No running jobs, no paid GPU. 
H: better path-derived candidates and joint allocation may help under matched compute. D: no confirmed PASS; tested full Gram no advantage over diagonal; cheap improvements and adaptive truncation need new controlled study. C/U: small paired n, optimizer mismatch, path quality, training-batch selection bias, two synthetic tasks, CPU contention. No independent Test or novelty/LLM-speed claim. 
Reproduce core trainings using 5 exact Python files in experiments/residual_topology/global_feedback_training: set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; run python -u train_feedback.py --out primary; python -u residual_feedback.py --out residual; python -u guarded.py --out guarded. Fresh directories only. Extra audit/diagnostic sources, protocols, logs, full checkpoints, Japanese report, SHA256 manifest in separately delivered verified archive global_feedback_train_20261208_full.zip (20622644 bytes,177 files, SHA256 1606f17a8c2712a383cb2d173cc542b85a63707d8e981ee704be8f0e3a321d31). Raw weights not uploaded. Core code and count TSV blobs verified against local Git hashes.
