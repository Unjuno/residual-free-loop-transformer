# Roadmap
1. Completed: historical residual placement and fixed loop studies; two-block exhaustive standard-backward 3,000-step search; six-transform × 28-route pilot and targeted followup.
2. Pending: complete 617 three-block routes and 19,069 four-block routes under the frozen 3,000-step protocol. GPU/device change is a new protocol; record kernel, precision, clocks, seeds, compute.
3. Factorial gradient research: select finite gain grids, componentwise and tokenwise RMS transforms, true vs modified adjoints, clipping and optimizer controls, forward sensitivity and intervention. Test >10 independent seeds; no test reuse for selection.
4. Causal ablations: short-only, long-only, long branch removed before retraining, equal total work and equal active parameters. Tasks requiring depth and independent positive controls.
5. Compression: compare shared to untied models at matched accuracy/work, then language modeling. Report failures, time, memory and FLOPs, never infer compression from removing parameter-free residual adds.

Extension (2026-12-05): all 617 three-block routes screened at 50 updates; fixed tokenwise/forward-bias comparison and branch retraining completed. Next: continue frozen 3,000-step enumeration without eliminating low early performers, run >10 independent seeds, isolate token preservation and optimizer/clip effects, compare shared BAB with untied three-visit controls and active-compute budgets. No LLM or speed claim.


## 2026-12-07: residual-edge and adjoint branch (separate from original route enumeration)
Completed: 168 trainings, 138600 updates, 48 frozen-model diagnostics, 240 linear numerical cases. Next: all single long edges, distance/parity controls, adaptive edge adjoints, matched compute and independent confirmation. Full protocol: [RESEARCH_PLAN.md](RESEARCH_PLAN.md). No paid GPU authorized/launched; no running jobs. Original enumeration progress unchanged.

## 2026-12-07 — single-edge extension
All 21 single long edges completed at 1500 updates across 3 paired seeds (240 new+12 reused single-edge runs); 24 extra factor and 12 schedule runs; 264 frozen probes and 576 nonlinear adjoint cases. Next: predeclare independent seeds >=10 for memory backward-only 1->8 local-on and 1->7/2->8 local-off; Mod4 6->8 local-off vs same-edge local-on, A and strongest local-on 2->8. Include learning-rate/clipping controls, remove zero-only inference edge and verify logits; compare residual-aware truncated neural training (k1,2,3,4,8,9; k9 exact audit) vs ordinary BP at matched update, VJP, FLOP, time budgets. Then select multiple-edge grid with parity/placement controls and learned DWA/DCA baselines. Original 19,714-route enumeration untouched. No ongoing jobs.

## 2026-12-07 — independent confirmation and truncated training
100 confirmation +18 exploratory trainings, 177,000 updates; completed. Primary superiority criteria not met. Do not scale unchanged truncated adjoints; next compare adaptive train-only bypass, true descent guard and its cost, matched optimizer controls on new validation seeds. Lock independent confirmation after selection; Test reuse prohibited. Local-off memory edge 1->7/2->8 independent confirmation, k1/k3/k8 training, multiple-edge grid, GPU matched FLOPs/memory/time and strong literature baselines remain pending. [Report](../results/residual_confirmation_20261207/REPORT.md). No running jobs.

## Virtual residual direction
New fixed-weight exploratory diagnostics: 840 edge and 2760 artificial signal cases, no updates. Next implement periodic virtual screening and short unrolled optimizer simulations, compare fixed and random same-budget baselines, record actual learning cost; validate on fresh independent seeds and only then Test. No running jobs. [Report](../results/virtual_residual_20261207/REPORT.md).

## Adaptive virtual seed search followup
Completed40 full training runs,128 short branches,12000 exact replay updates,2880 shadow steps. Next test low-cost multi-horizon successive halving and stagnation trigger on fresh seeds, include random and ordinary continued training with same compute budget. Reinitialization, generated data reseeding, modified adjoint seeds are different interventions. No Test or ongoing job; original route search unchanged. [Report](../results/adaptive_virtual_residual_20261207/REPORT.md).

## Stagnation-triggered interventions followup
80 new runs complete. Next freeze independent confirmation of cheap optimizer reset and data reseed, first/second moment and step-counter ablation, LR pulse and residual-on matched controls; fresh Test, corrected paired confidence intervals, matched resource costs. Complex branch search deprioritized until it beats cheap controls. Original enumeration unchanged; no ongoing jobs. [Report](../results/stagnation_halving_20261207/REPORT.md).

## Optimizer state-reset factorial followup
Completed finite binary reset grid and 10-seed primary confirmation, 110 logical conditions. Next explore finite retention fractions (5 x 5 x 2 =50 masks), matched LR pulses and bias correction controls, then residual topology/data reseed with independent seeds. No test-driven candidate selection, no background jobs. Original enumeration unchanged. [Report](../results/optimizer_reset_factorial_20261207/REPORT.md).


## 2026-12-07 — retention grid completed
Completed all50 finite retention policies in600 discovery cells and20 independent confirmation cells. Full reset selected but fresh10-seed confirmation remains UNCERTAIN; no default adoption. Sources/protocol frozen before discovery and analysis frozen before selection; complete checkpoint archive separate from Git. No running experiment jobs. Original19,714-route enumeration unchanged.
Next priority: isolate gate quality and optimizer update scaling with fixed-time interventions and matched learning-rate/bias-correction controls. Residual-on m=.5,v=0,counter-reset is an exploratory candidate only; freeze any new independent evaluation before using Test. If testing seed restarts, count all rejected starts and compare under a fixed total resource budget. [Report](../results/retention_grid_20261207/REPORT_JA.md).


## 2026-12-07 — two additional mechanism searches completed
All108 new trainings complete;7candidate mechanisms fail fixed discovery eligibility, no Test generated and no candidate adopted. Local gradient orthogonalization does not rescue this setup. Query reconstruction can succeed almost perfectly while predictions ignore changing memory content; query retention alone is not sufficient for lookup.
Next falsifiable direction: supervise the actual main-path query-to-memory attention and test relevant-value versus irrelevant-value counterfactual interventions. Compare matched correspondence-shuffled supervision and equal total compute; prevent auxiliary heads alone from solving the added objective. This next direction is proposed, not implemented or running, and its novelty must be checked against attention supervision/counterfactual learning.
Preserve the no-forward-identity candidate constraint unless the research objective is explicitly revised. Conventional residuals remain controls; superiority over plain is not superiority over residual. Original19714-route search unchanged. [Integrated report](../experiments/residual_improvement_20261207/residual_improvement_report_20261207.md).


## Selective residual improvement (separate scope)
User approved forward residual candidates in separate improvement study; historical no-identity route constraint remains for original residual-free experiments. 66 new runs complete, 118800 updates. Next independent fixed >=10 seeds for standard/half_fixed/orthcap/orth_only, then fixed mask orientation/rank, norm cap and layer/depth interactions, corrected CI and matched compute. No Test used or ongoing jobs. [Report](../results/selective_residual_20261207/REPORT.md).

## Global feedback allocation
Frozen diagnostic completed; next compare per-layer/per-edge basis generation, rank and feedback seed, full vs diagonal Gram and first-order, optimize filters in common output space, test actual training against BP and DFA with equal resource budget. Local VJPs remain in current candidate, no full reverse-mode-free claim. No ongoing jobs. [Report](../results/global_feedback_20261207/REPORT.md).

## Global feedback training followup
68 actual trainings complete,122400 main updates. Prior path diagnostics complete, first interrupted attempt preserved. Next prioritize cheap diagonal/learned blockwise scaling and adaptive residual-path truncation/rank, exact proposal restoration, matched compute and fresh >=10 seed confirmation with locked Test after selection. Full Gram not prioritized absent superiority over diagonal; no jobs ongoing. [Report](../results/global_feedback_train_20261208/REPORT.md).

## Feedback reuse followup
36 new runs complete;64800 updates. Mean/EMA reuse not sufficient; next state-conditioned gain predictor from causal loss/block proposal/adjoint features, shuffled target and phase-only controls, same teacher budget and actual resource accounting. Expand candidate quality and adaptive truncation; independent locked Test after selection. No ongoing jobs. [Report](../results/feedback_reuse_20261208/REPORT.md).


## 2026-12-08 — state-conditioned allocation
Completed 8 teacher collection and 120 fixed evaluation runs, 230400 main updates plus 16 preflight. Primary criterion FAIL; no candidate adopted. State Mod4 OOD 56.367% vs Two 49.766% and BP 63.516%, n10; all Memory arms 100% and accuracy comparison reaches a ceiling. Frozen teacher-trajectory coefficient prediction improves on Phase in all 10 held-out seeds per task, but this descriptive diagnostic does not establish closed-loop or final-Test superiority.
Next prioritize teacher objective and direction basis before increasing predictor size: (1) if same-batch teacher gains do not transfer, use independent training-batch or short-horizon targets with fully counted cost; (2) if teacher transfers but prediction fails, test directional/sensitivity features or sparse teacher refresh; (3) if teacher trails BP, test multiple within-block directions or adaptive local propagation depth against same-resource controls. These are conditional unimplemented hypotheses. Select/freeze a candidate before new independent seeds and locked Test; do not reuse current evaluation to claim confirmation.
All128 checkpoints and 180 final validation metrics audited; full raw archive retained separately. No ongoing training, no paid GPU or speed/novelty claim. Original 19714-route enumeration unchanged. [Report](../results/state_gain_20261208/REPORT_JA.md).

## Path-direction expansion followup
56 new trainings completed. No adoption. Prioritize actual base direction quality, depth grid and adaptive path-order truncation/error control with BP fallback; compare cheap extra-batch gradient averaging and matched compute, then independent Test after freezing selection. Do not prioritize expensive coefficient searches without cheap-control advantage. All forward graphs retain standard residuals; original 19714-route enumeration unchanged. No ongoing jobs. [Report](../results/path_direction_20261209/REPORT.md).

## 2026-12-09 — adaptive depth followup
112 runs / 201600 updates completed and audited; no adoption under the combined quality/efficiency rule. Hybrid Mod4 OOD +3.418pp vs BP,6W0L, adjusted interval[-0.734,7.570]; -2pp quality gate passes but frozen CPU gradient cost2.903–3.464xBP fails speed gate. All approximate hybrid updates occur at steps21–278 in these6Mod4seeds (posthoc); Memory has later approximate updates, so that boundary is task-specific.
Next unimplemented hypothesis: approximate selected gradients only during an initial phase, then switch directly to ordinary BP to remove repeated failed stopping probes. Compare an initial adaptive phase, fixed early k4, the same number of randomized approximate updates, original hybrid, and BP on fresh seeds and matched measured training budgets. Do not reuse the observed278boundary or current validation outcomes as independent confirmation. Lock schedule/candidate before final Test. This study does not change the original19714-route enumeration. All jobs ended; no paidGPU. [Report](../results/adaptive_depth_20261209/REPORT_JA.md).



## 2026-12-09 — early-only follow-up
60 conditions and independent Test complete; neither early adaptive nor fixed k4 adopted. Prioritize fixed inexpensive one-pass nonlinear branch-input gradient gain during initial phase; compare ordinary BP, initial fixed k4, layer-norm matched and magnitude/noise controls with fresh seeds and fixed measured budget. Frozen 12-state diagnostic is not training evidence. Do not use current Test for selection; freeze independent confirmation. Original 19,714-route enumeration unchanged. [Report](../results/early_gradient_20261209/REPORT.md). No running jobs.


## 2026-12-09 — residual-filter search completed
32conditions x4seed discovery and frozen3arm x10seed confirmation completed,302400 learning updates,8 preflight updates. Both candidates fail adoption. cap_early has higher mean OOD but lower ID and higher observed CPU cost; superiority interval includes zero. All seeds retained. [Report](../results/residual_filter_20261209/REPORT_JA.md).
Next priority: public-text benchmark with per-method LR tuning, strong residual baselines, fixed tokens/compute, parameter-count controls and fresh independent evaluation. [The WikiText-103 small-LM plan](../results/residual_filter_20261209/notes/LITERATURE_2026.md) is proposed, not implemented or executed; its custom tokenizer would not directly establish a published perplexity SOTA. Separate stability, known/unseen value patterns and parameter-space update direction. Do not retune on the current Test. No running training; original19714-route protocol unchanged.

