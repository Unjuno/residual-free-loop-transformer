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
| RFLT-009 | Query gradient decreases with shortest route depth while whole-input gradient remains comparable | Observed descriptively in all 617 three-block routes, seed6110; not causal or seed-general |
| RFLT-010 | Token-wise gradient restoration alone solves deep serial memory | Not supported in fixed seed6111, 1,500 updates; all tested six-visit variants remained at 6.54% |
| RFLT-011 | Long branch can perform Mod4 inference and learn independently | Observed frozen ablations and two archived-seed retrainings; no matched-work necessity claim |
| RFLT-012 | Three-block original 3,000-step search completed | False: 617 routes completed only at 50 steps; fixed followups 1,500 steps |

## Matched comparator correction (2026-12-06)
- RFLT-003: residual-free parallel learning remains supported on memory, but matched residual parallel models also reached 100%. Parallelization benefits are not residual-removal benefits.
- RFLT-005: BAB alone with no residual and Gain2 improved OOD in all three new seeds; still not established for all routes or as superiority over matched residual models.
- RFLT-007: reference single-thread CPU latency improved modestly on tested equal-work shapes; compression, GPU speed and accuracy-matched deployment superiority remain unestablished.
- RFLT-009: matched residual-free accuracy superiority: not supported by the 48-run primary panel. Standard parallel Mod4 lost OOD in all three seeds (mean -12.50 pp). See additional 24-run comparison and limitations in [report](../results/2026-12-06-matched/REPORT_JA.md).


## 2026-12-07: separate residual-edge pilot
- VERIFIED within this experiment: long edge 1->8 with local residual off solves memory in 2/3 seeds vs 0/3 for no residual; same 2/3 for C/D. B/C/D are not residual-free.
- VERIFIED: 8-node finite DAG exact iteration equals standard BP by proof and FP64 audit. Mean/gain2 are modified adjoints; no consistent neural advantage across seeds. Equal receiver edge adjoints for D follow directly from equal additive weights.
- Exploratory: memory rank rescue and frozen dependence on 1->8; D0-C0 Mod4 OOD +10.68 pp; no independent test or causal attribution.
- UNESTABLISHED: general superiority, acceleration, SOTA competitiveness, novelty, necessity of early edges. [Report](../results/residual_branch_20261207/REPORT.md).

## 2026-12-07 — single-edge extension
- Observed: local-off memory 7/12 successes for shortcut paths containing one attention; 0/51 for >=2 attention; no local-off edge succeeds all 3 seeds. Finite-grid association, not theorem of universal trainability.
- Observed: local-on backward-only 1->8 rescues one seed (100/100/100 vs 100/100/38.48); local-off backward-only does not rescue despite initial query norm ratio of medians ~1265. No independent confirmation.
- Observed: 6->8 local-off highest exploratory Mod4 OOD mean79.43%; same-edge local-on67.12%; not established statistical superiority. Scheduled edge activation depends on task and seed.
- VERIFIED: residual-aware exact closure + 9 iterations reproduces parameter gradient on 96 states (max relative error2.04e-7); truncated alignment structure dependent. No approximate training speed claim.
- Report: [single-edge extension](../results/residual_single_edge_20261207/REPORT.md).

## 2026-12-07 — independent confirmation
- Memory G backward-only: rescue observed independently (one additional seed, +8.39 pp average; CI [-17.13,33.92]); FAIL prespecified superiority, not equivalence. Restricted steps unchanged. G deployment in A exact elementwise logits on all 10 Test sets.
- Mod4 6->8 local-off OOD 65.02%, same-edge local-on 57.84%, prior strongest local-on 59.67%; FAIL both-contrast superiority criterion, ID favors local-on.
- Actual truncated k2/k4 training: CPU equal-update time increased, mean OOD Validation decreased in both B/D; no actual parallel GPU evidence. k9 initial-state gradient equivalence verified in six additional cases.
- Evidence: [report](../results/residual_confirmation_20261207/REPORT.md). No general speed/compression or LLM advantage established.

## Virtual residual diagnostics (2026-12-07)
- VERIFIED within fixed single-edge graphs: analytical backward-only surrogate matches explicit implementation in 840 cases (max relative error 6.79e-7). Small scalar gate ranking agreement high on same calibration batch; does not establish long-horizon benefit.
- Observed: synthetic constant and SVD rank1 signals improve separate diagnostic batch loss at all ten initial states per task, but not all trained states. No new training, Test, inference efficiency or novelty claim. [Report](../results/virtual_residual_20261207/REPORT.md).

## 2026-12-07 — adaptive virtual seed search
- VERIFIED: exact cloned AdamW virtual commit (weights/moments) agrees in480 scored real commits; cheap/matched random exact final weights in8 pairs. Inference graph unchanged for40 model comparisons.
- Observed: selected one-step holdout improvements70/120 and66/120 vs matched random50/120 and41/120; not independent events. No advantage in end accuracy/time, descriptive FAIL for tested periodic policy.
- Observed: joint50 branch selection Mod4 OOD +4.83 pp across8 repeated states, ID -0.29 pp, no compute-matched or independent confirmation. Data RNG change does not rescue failed memory seed in tested branches. No novelty or general speed claim. [Report](../results/adaptive_virtual_residual_20261207/REPORT.md).

## 2026-12-07 — stagnation-triggered search and cheap interventions
- Exploratory: fixed 1800 update calls incl. discarded branches; periodic Mod4 OOD63.18%, trigger data61.87%, random trigger62.79%, base54.39%; trigger selection did not beat matched random. No independent superiority.
- Exploratory followup same seeds: no extra speculative updates, cheap data66.36%, AdamW full state reset73.83% vs base54.39%; all 3 triggered Mod4 seeds improve, no-event seed exactly same weights. Unadjusted paired t95 [-10.04,48.91] pp. Both moment buffers and step count reset; mechanism unisolated; prior optimizer-reset research exists. All memory methods still solve3/4. No Test, no speed or LLM claim.
- Audit 80 checkpoints, streams, 120 final metrics; 144000 actual update calls. [Report](../results/stagnation_halving_20261207/REPORT.md).

## 2026-12-07 — optimizer state-reset factorial
- All eight masks of first moment, second moment, counter reset tested across both tasks/local flags and three new seeds (96 cells). Only full reset improves mean OOD for local-off Mod4; no local-off memory rescue; second-moment-only reset damages local-on memory. Local-on Mod4 exploratory 110 leader, only one seed triggered. No individual mechanism isolated.
- Prespecified 10 new seeds, 20 Test models: full reset vs base ID +16.20 pp, simultaneous CI [-2.98,35.37]; OOD +10.23 pp, CI [-10.06,30.52]. Neither preregistered local protocol criterion met; UNCERTAIN, no established superiority. All 110 records and 40 Test counts audited. [Report](../results/optimizer_reset_factorial_20261207/REPORT.md).


## 2026-12-07 — finite retention-strength exhaustive grid
- Complete: 50 moment-retention/counter policies × 2 tasks × 2 local residual flags × 3 new seeds = 600 discovery cells, all1800 updates, no failures. Retention scales exp_avg_sq directly; not its square root. Four no-trigger panels give200 identical logical outcomes, not200 independent repetitions.
- Validation-only selection for Mod4 local-off chooses full reset. Independent ten-seed confirmation (20 cells) gives ID +3.94531 pp, simultaneous97.5% CI [−17.97004,+25.86066]; OOD +2.65625 pp, CI [−6.86888,+12.18138]. OOD3wins/2ties/5losses, median paired gain−0.14648pp; one+33.34961pp seed drives the small positive mean. UNCERTAIN; both prespecified conditions unmet, no superiority claim and no seed removal.
- Exploratory only: residual-on Mod4 best OOD validation mean69.921875% at m retention.5,v retention0,counter reset; only1/3 seeds triggers, no independent Test for that candidate. Residual-off memory policy means5.73–7.36%; no rescue. Some partial resets damage residual-on memory from100% to68.75%.
- Audit: 620 logical cells,1,116,000 logical updates,517,800 physical training updates,86 preflight updates separate;620 checkpoint-hash comparisons,940 validation-metric comparisons,40 saved-prediction Test recounts. Source/selection/evaluation locks preserved. Exact ordered input overlap0; semantic novelty not established. [Report](../results/retention_grid_20261207/REPORT_JA.md).


## 2026-12-07 — backward transport and query-information preservation
- Two registered finite studies completed: 10 arms x 2 tasks x 3 seeds (60 runs) and 8 arms x 2 tasks x 3 fresh seeds (48 runs), all 1800 updates. All 7 proposed candidates failed their respective preregistered discovery eligibility rules. No candidate adopted; no independent confirmation or Test generation/evaluation was performed. No claim of residual improvement or universal impossibility.
- Local norm/orthogonal surrogate-adjoint candidates preserve plain forward values but fail the Mod4 ID guard. Local activation-space angle/norm bounds are not parameter-descent guarantees. All 4 candidate ID means53.32–66.02% versus eligibility94.68%.
- Train-only query reconstruction at lambda.03/.1/1 also fails Memory rescue: candidate means4.56–5.79% versus native5.73%. Exact gradients are of the augmented objective, not the main task alone. Additional4864 allocated auxiliary parameters are unused by inference; active auxiliary gradients enter shared global clipping.
- Posthoc fixed-world probes separate retention from retrieval: strongest auxiliary heads decode start ID99.61–100%, while main Memory accuracy2.73–7.42%; across changing memory worlds, per-query modal-prediction agreement97.66–100%. These are descriptive observations, not causal identification or confirmatory Test. One ordinary-residual seed also fails (15.43% validation); it is retained.
- Integrity audit verifies108 checkpoints, paired initial/data streams and stage2 permutation streams;194400 training updates +4 preflight updates. No ongoing jobs. Deep supervision, reconstruction heads and backward-only gradient changes have prior art; no novelty claim. [Integrated report](../experiments/residual_improvement_20261207/residual_improvement_report_20261207.md).


## 2026-12-07 — separate selective residual improvement
- Exploratory: fixed half-channel residual vs alternating complementary halves, Memory100% vs7.49%; pure skip product preserved vs zero; nonlinear paths still present. Orthcap and orth-only Memory100% vs standard81.58% (one rescued seed, +18.42pp, unadjusted CI [-60.85,97.70]). Mod4 orthcap OOD68.55% vs standard65.56%, wide CI; fixed half and orth-only lower OOD. 33 counterfactual models, three successful arms correctly respond to the two specified interventions. No Test, no confirmed superiority, no speed claim. Orthogonal Residual Update is prior art (NeurIPS2025). [Report](../results/selective_residual_20261207/REPORT.md).

## Global feedback allocation diagnostic
- VERIFIED: local-feedback directions scored by forward-mode JVP agree with projected BP derivatives (max absolute error2.31e-7). Joint allocation in 8-direction parameter subspace, not all residual edges. At radius .01 initial-state holdout improvement23/24 vs norm-only11/24; trained-state12/24. Joint not clearly better than first-order; no training or efficiency advantage. No Test or novelty claim. [Report](../results/global_feedback_20261207/REPORT.md).

## 2026-12-08 — global feedback actual training
- Observed: random local feedback with joint allocation fails ordinary AdamW; two-hop residual-aware local VJP AdamW solves Memory in2/2, Mod4 OOD69.04% vs82.32% ordinary in prior panel. Frozen path subspace improves gradient projection norm, not proof of training benefit.
- New paired discovery20 runs: guarded two-hop joint Mod4 OOD51.56% vs47.27% two-hop and51.66% diagonal; both seeds improve over two-hop but no full Gram advantage. Memory all100%. 1022/1080 same-batch guard accepts, not independent evidence. Rejection restoration loss equal in6 forced checks but nonzero FP32 weight difference. No Test, no general speed/novelty claim. [Report](../results/global_feedback_train_20261208/REPORT.md).

## 2026-12-08 — feedback reuse
- Exploratory paired36 runs: historical phase mean and online EMA filters, Memory gain limited to difficult seed, no successful rescue; Mod4 OOD reuse -7.03pp vs BP. Cached gain trial acceptance41.20% vs fresh teacher94.91% on respective repeated training batches, not independent evidence. Offline vs reversed schedule inconclusive. Exact rejection restoration verified8 cases; 36 weight hashes,54 metrics. No Test or superiority. [Report](../results/feedback_reuse_20261208/REPORT.md).


## 2026-12-08 — state-conditioned allocation
- Completed 128 runs / 230400 main updates plus 16 preflight updates; 128 checkpoint hashes, 28 training and 28 monitor streams, 14 initializations, 180 final metrics verified. Standard residual forward in all arms; candidates retain local VJPs, not fully backprop-free.
- Prespecified exploratory validation decision FAIL. Mod4 OOD State 56.367%, Two 49.766%, BP 63.516%; ten paired seeds. Four primary Bonferroni 98.75% intervals: state-phase +5.098 pp [-2.278, 12.474], state-shuffled +1.953 pp [-3.751, 7.657], state-BP -7.148 pp [-14.844, 0.547], Memory state-BP 0 [0, 0]. All six Memory arms 100% in all ten seeds; zero observed variance at the validation ceiling does not prove general noninferiority. FAIL denotes the fixed adoption rule, not universal impossibility or significant inferiority in every contrast.
- Posthoc frozen prediction on 20 fresh evaluation teacher trajectories: mean coefficient errors State vs Phase lower 57.78% Memory and 34.61% Mod4, 10/10 seeds each. No refit or model selection; teacher states differ from State deployment states, not an on-policy or independent final-Test guarantee. Coefficient prediction and final task accuracy are distinct.
- Same-batch loss guard does not ensure independent-batch improvement; local block rescaling cannot introduce new within-block directions. No speed, GPU, LLM, novelty or independent Test claim. Full raw results/checkpoints archived separately; public summaries explicitly document omissions and original SHA256. [Report](../results/state_gain_20261208/REPORT_JA.md).

## 2026-12-09 — path-direction expansion
- Completed 48 factorial/control and8 raw-direction followup runs, 100800 main updates; all memory main arms100%, no approximate Mod4 arm beats BP in any of4 new seeds. Two_mix +6.01pp vs Two (unadjusted CI includes zero); expensive same/cal x rank1/2 search does not beat it. Raw-direction filter +5.22pp vs Two, same discovery seeds, no independent confirmation.
- Frozen rank-matched basis screen raw gradient increases projection fraction median .40865 to .68390 initially and .23816 to .29272 trained; fresh first-step AdamW, not historical state, no training implication. First derivative audit failed absolute threshold; all-state rerun records max abs1.97e-4 and scale-relative1.59e-5. No numerical certification for all states. 56 weights and96 final metrics audited. No Test, speed or novelty claim. [Report](../results/path_direction_20261209/REPORT.md).

## 2026-12-09 — adaptive residual-path depth
- Completed 112 trainings / 201600 main updates; 14 conditions on 6 new Mod4 and 2 new Memory seeds. Standard residual forward throughout. Fixed path orders0–8, adaptive .10/.03, hybrid max4 then exact prefix reverse propagation, whole-graph BP and local exact BP controls. Local VJPs remain; hybrid fallback is mathematically exact backpropagation.
- Mod4 OOD: BP70.1823%, fixed k4 74.3815% exploratory4W2L, adapt01070.3776%, adapt00371.1589%, hybrid73.6003%. Three prespecified Bonferroni intervals versus BP: +0.1953pp [-9.7916,10.1822], +0.9766pp [-3.7924,5.7455], +3.4180pp [-0.7341,7.5700]. Hybrid6W0L meets the -2pp quality gate, but superiority is unconfirmed. All adaptive efficiency/adoption gates FAIL: hybrid frozen-gradient wall time2.903–3.464xBP over4states. One process/thread CPU FP32 math SDPA, batch16, 7paired repeats of5calls, clock uncontrolled; not end-to-end/GPU throughput.
- Posthoc: all840 hybrid Mod4 approximate updates occur at steps21–278, allk4. The remaining exact completion includes all9132 updates at steps279–1800. An early-only approximate schedule is an untested hypothesis, not an independently selected success. All36 hybrid Mod4 gradient diagnostics sampled exact-completion steps; they do not validate the840 approximate updates.
- 112 final checkpoint hashes,196 final metrics,8 regenerated train streams,6initializations and201600 stop/count records verified. Exact k8/local-exact controls match BP final state bitwise in16/16pairs. Main6292831localVJPs,14400BP plus672diagnosticBP;16preflight optimizerupdates separate. A report-key exception before training is preserved; corrected preflights pass. Explicit linear counterexample: hidden-only adjacent-change ratio8.165e-7 with99.995%input-gradient error. Threshold is a heuristic, not a certified error bound.
- No final Test, matched-time training comparison, LLM extrapolation, algorithm novelty or general impossibility claim. [Report and complete proof](../results/adaptive_depth_20261209/REPORT_JA.md). Raw checkpoints and all timing/step traces are separately archived; public timing JSON is explicitly compacted.



## 2026-12-09 — early-only gradient approximation
- 60 conditions completed, 126000 logical updates, 123000 physical updates including18000 BP extension and3000 exact shared prefix. Locked Test on ten fresh Mod4 seeds. Full hybrid exploratory mean -4.873pp vs BP; early adaptive -5.337pp (adjusted CI[-23.829,13.155]), early fixed +2.695pp [-3.672,9.063]. Both FAIL prespecified adoption, not proof of universal inferiority. Early adaptive vs random early -5.542pp and random early vs random late +4.219pp, both adjusted intervals include zero. Five of ten hybrid seeds use late approximation; the other five exactly match early adaptive final parameter bytes. No seed deletion.
- One-pass nonlinear branch-input gain equals k0/BP at gains0/1 on all24 prior-state batches. Per-state calibrated gains improve holdout k4 matching in5/12, tie6, lose1; no optimizer update, accuracy or speed claim. [Report](../results/early_gradient_20261209/REPORT.md). All logs/weights retained separately, no running jobs.


## 2026-12-09 — residual-filter search
- Completed128 discovery runs (32conditions x4seeds) and30 confirmation runs (3arms x10newseeds),302400 optimizer updates including18000 BP extension;8 preflight updates separate, training failures0. Source/protocol, selection and Test/CPU-budget locks retained.
- cap_early vs tuned BP: OOD +3.4619pp [-10.2671,17.1909], ID -6.5771pp [-23.5737,10.4194], conservative ceiling-BP OOD +2.5977pp [-10.9213,16.1166]; CPU ratio median1.2935. No adoption. Seed2026122806 ID1005/2048 vs BP2044/2048 retained.
- forward050: OOD -0.9961pp [-15.0915,13.0993], ID -0.4590pp [-1.5775,0.6595], ceiling-BP OOD -0.9766pp [-13.9215,11.9684]; CPU ratio1.1903. No adoption. All20 budget pairs matched; six Bonferroni intervals use ten seed pairs.
- BP LR=.0005, candidates=.001; confirmation cannot isolate filter causality from LR. Candidate-side LR interaction and equal per-family search budgets are not exhausted. This is a finite grid, not all residual mechanisms.
- Ordered input overlaps zero. Training contains35 value-multiset patterns; ignoring hops, these cover all ID and965/2048 OOD Test examples. Posthoc cap unseen-multiset OOD44.958% vs BP36.113%, known-multiset82.155% vs84.736%: descriptive, no adoption override.
- Geometric counterexamples (explanation, not novelty): nonnegative local input-adjoint alignment under a branch norm cap does not guarantee parameter-space descent; denominator epsilon can also break local alignment. Four frozen autograd calls, zero optimizer updates, no change to the experiment.
- All158 records,468 checkpoints,61 Test models/122 metrics and14 regenerated streams independently checked. [Report and proofs](../results/residual_filter_20261209/REPORT_JA.md). No SOTA, GPU speed or general impossibility claim. Original19714-route enumeration unchanged.

