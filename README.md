# Residual-Free Loop Transformer (RFLT)

Public research: residual-free forward computation routes and backward-only gradient transformations. 日本語の研究報告と再現コードを公開する。

## L1での残差係数の追試（2026-12-12〜13 JST）

残差係数 α は、この実験では `非線形分岐の出力 + α × スキップ入力` のスキップ側に掛ける値です。結果は、各課題・学習予算を固定した合成実験に限ります。比較単位はseedであり、同じseedの課題・条件を独立な反復として数えていません。

| 事前登録した比較 | 結果 |
| --- | --- |
| [入力スケール変動：検証で選んだ α と固定 α=2](results/lx_residual_scale_shift_20261212/fixed2_independent_evaluation.json) | 8 seed中7件で同じ値を選択。異なる1件では固定値が良く、この条件では選び分けの利点は未判定。 |
| [等分散の合成2課題：検証選択と固定 α=1／2](results/lx_residual_scale_shift_20261212/matched_pool_skip_cues_independent.json) | 新規8件全てで、2課題平均のテストMSEは検証選択が両固定値より低下。平均差は −0.167677／−0.254859。全件で平均予測は α=0、差の予測は α=2 を選んだ。 |
| [softsignへの移植：課題別の固定ルールと選び直し](results/lx_residual_scale_shift_20261212/softsign_transfer_independent.json) | 別の新規8件で、移植した (0, 2) が選び直しと全件一致。観測した損失差は0。同等性の証明でも、異なるseed群を用いたtanhとsoftsignの性能比較でもない。 |
| [中間条件：端点0・2だけの選択と、全4候補からの選択](results/lx_residual_scale_shift_20261212/intermediate_cues_independent.json) | 新規4件で3改善・1同値、平均テストMSEは全候補側が0.052359低く、事前登録基準を満たした。端点のみの場合と選択が異なる箇所では全て α=1。両課題の学習可能性は4/4、シャッフル対照で基準以上の改善は0/4。 |

[中間条件の事前登録](docs/experiments/lx-softsign-intermediate-cues-registration-20261213.json)・[独立に再計算した監査](docs/experiments/lx-intermediate-cues-audit-20261213.md)。ここで示したのは、特定の合成課題と固定計算予算で中間の候補が有用だったことまでです。一般のアーキテクチャでの最適係数や、実テキストでの性能は未確認です。

## Matched residual controls (2026-12-06 JST)
- 72 new trainings, 108,000 updates, three new paired seeds; residual on/off × identical routes × identity/Gain2. All 72 independent Test evaluations completed.
- Memory: A / BCABC reached 100% with and without residuals. Mod4 AB / BC / CA standard backward OOD: residual-free 64.56%, residual 77.06%; residual-free lost in all three seeds. No established accuracy superiority from residual removal.
- BAB alone, residual-free Gain2 OOD 71.79% vs identity 65.39%; improvement in all three seeds. Same Gain2 residual comparator 66.34%, but one seed reverses the advantage. Not stable superiority.
- CPU reference forward latency is lower without residuals under measured conditions; same parameter count, no demonstrated compression or GPU/LLM speedup.
- [Matched report](results/2026-12-06-matched/REPORT_JA.md), [all 72 runs](results/2026-12-06-matched/all_72_runs.csv), [audit](results/2026-12-06-matched/audit_all.json).

## Earlier extension (2026-12-05 JST)
- **1,270 new trainings / 115,700 updates**: all 617 three-block routes × two tasks at 50 updates, 28 fixed 1,500-step comparisons, and eight branch retrainings. 36 independent Test models; 12 archived model ablations.
- At initialization, median memory query-adjoint norm decreases by ~852,628x from shortest depth one to six, while whole-input norm remains similar. A per-token restore amplified the initial six-visit query adjoint by ~2.07M without rescuing memory accuracy (6.54%).
- Three-block A / BCABC reached memory Test 100%; AB / BC / CA reached Mod4 Test 100% and OOD 80.79% at one seed. The latter has no branch-local recurrence.
- BAB alone retrained to >=97% ID addition accuracy in two previously studied seeds; branch ablations support long-path inference in some addition models. Extra computation and weight reuse are not separated.
- [Extension report](results/2026-12-05-n3-token/REPORT_JA.md), [audit](results/2026-12-05-n3-token/audit.json), [reproduction](results/2026-12-05-n3-token/REPRODUCTION.md). The 50-update screen does **not** complete the original 3,000-update search.

## Earlier findings (2026-12-05 JST)
- Earlier fixed-budget route search: 19,714 enumerated, 28 fully trained (58 runs including controls). A residual-free parallel model attained 100% on synthetic tasks. Long-branch necessity not established.
- New **370** completed runs (336 exhaustive 150-step pilot; 28 full-width 1,500-step followups; 6 independent seed checks). In a new seed, residual-free serial ABAB remained at 6.01% memory accuracy for all six transforms, while A / BAB reached >=99.85%; shallow A alone achieved 100%.
- Addition OOD: gain2 improved seed6102 from 63.15% to 95.70%; independently 2 seeds improved and 1 worsened. The prespecified descriptive support criterion failed. No general claim of gradient amplification, recurrence necessity, compression or LLM superiority.
- 39,372 candidate runs and four controls remain in the original 3,000-step route protocol. No ongoing background job.

## Evidence and reproduction
- [Previous gradient-transform report (Japanese)](results/2026-12-05-gaf/REPORT_JA.md)
- [All 370 new runs](results/2026-12-05-gaf/all_runs.csv), [audit](results/2026-12-05-gaf/audit_summary.json)
- [Original 28-route results](history/2026-12-05-routes/RESULTS_2026-12-05.md), [all original 58 runs](history/2026-12-05-routes/summary_n2.csv)
- [December 2 gradient study](history/loop_gradient_report_2026-12-02.md), [November 24 study](history/loop_residual_experiment_report_2026-11-24.md), [November 21 historical literature review](history/looped_transformer_causal_review_2026-11-21.md)
- [Research roadmap](docs/ROADMAP.md), [claim ledger](docs/CLAIMS.md), [reproduction](docs/REPRODUCIBILITY.md).

Forward candidates use no residual or input reinjection; all parallel branches are transformed before arithmetic-mean merge. The finite stagewise enumeration is not an enumeration of arbitrary graphs. Gradient transforms are custom adjoints, not necessarily exact gradients. CPU branches are executed sequentially. The large binary checkpoint archives are retained separately, not committed to Git. Historic 11/24 raw checkpoints were not recovered in this revision. Original route JSONL can be regenerated from the exact enumerator and verified against the locked SHA256. Historical references have not been reverified in this revision.


### 2026-12-07 — separate residual topology / branch-adjoint study
168 completed exploratory trainings (84 cells at each of 150 and 1500 steps), 138600 updates, 48 frozen-model interventions, 240 linear-DAG numerical cases. [Report](results/residual_branch_20261207/REPORT.md) · [Code](experiments/residual_topology/) · [Next protocol](docs/RESEARCH_PLAN.md). Validation only; no efficiency or general superiority claim. The historical route enumeration is unchanged.

### 2026-12-07 — exhaustive single-edge and function-separation extension
276 new trainings / 414,000 updates; all 21 single long edges across 3 paired seeds, plus 1->8 forward-only/backward-only and 750-step switching. 264 frozen-model probes and 576 nonlinear residual-aware adjoint cases. [Report](results/residual_single_edge_20261207/REPORT.md) · [Code](experiments/residual_topology/single_edge/) · [Exact single-edge counts](results/residual_single_edge_20261207/single_counts.tsv). Validation-only; no independent Test or efficiency claim. Historical route enumeration unchanged.

### 2026-12-07 — independent confirmation and truncated neural training
118 new trainings / 177,000 updates. Fixed 100-run, 10-seed confirmation with locked Test plus 18 new exploratory actual truncated-adjoint trainings. Memory backward-only improves mean by 8.39 pp but simultaneous CI includes zero and restricted convergence steps unchanged. Mod4 OOD selective edge also fails prespecified superiority; k2/k4 slower and lower mean validation accuracy on tested CPU. [Report](results/residual_confirmation_20261207/REPORT.md) · [Code](experiments/residual_topology/confirmation/) · [Exact counts](results/residual_confirmation_20261207/counts.tsv) · [Truncation counts](results/residual_confirmation_20261207/truncated_counts.tsv). Original enumeration unchanged; full archive retained separately.

### 2026-12-07 — virtual residual and artificial signal diagnostics
40 fixed states, 840 virtual edge cases and 2,760 synthetic-signal cases; no new training or Test. Small-gate local forward rankings nearly exact on calibration; synthetic signals reduce initial loss but not reliably after training. [Report](results/virtual_residual_20261207/REPORT.md) · [Code](experiments/residual_topology/virtual_residual/) · [Summary](results/virtual_residual_20261207/summary.tsv). No efficiency or novelty claim.

### 2026-12-07 — adaptive virtual seed search and branching
40 new full trainings (64,800 committed updates), 128 short branches (12,800 updates), 12,000 replay updates and 2,880 shadow AdamW steps. One-step periodic selection fails to improve mean accuracy or time vs ordinary; longer-horizon joint pool selected branch improves Mod4 OOD by 4.83 pp descriptively, before branch cost. No Test. [Report](results/adaptive_virtual_residual_20261207/REPORT.md) · [Code](experiments/residual_topology/adaptive_virtual/) · [Counts](results/adaptive_virtual_residual_20261207/counts.tsv) · [Branch outcomes](results/adaptive_virtual_residual_20261207/horizon_counts.tsv).

### 2026-12-07 — stagnation-triggered search and cheap interventions
80 new trainings, 144,000 actual update calls including 3,150 discarded branch updates. Equal-update search did not beat cheap controls consistently. Mod4 moment reset OOD73.83% vs base54.39% (+19.43 pp, CI includes zero); posthoc same 4 discovery seeds, no Test. [Report](results/stagnation_halving_20261207/REPORT.md) · [Code](experiments/residual_topology/stagnation_halving/) · [Counts](results/stagnation_halving_20261207/counts.tsv) · [Cheap counts](results/stagnation_halving_20261207/cheap_counts.tsv). Full archive separately retained.

### 2026-12-07 — AdamW state-reset full factorial and independent confirmation
All 110 logical cells complete, including 96 full-factorial cells and 14 additional confirmation cells. 198,000 logical updates; 111,600 physical updates through deterministic prefix reuse. Prespecified 10-seed Mod4 local-off full reset increases ID Test +16.20 pp and OOD Test +10.23 pp, but simultaneous intervals include zero and criteria not met. No universal superiority. [Report](results/optimizer_reset_factorial_20261207/REPORT.md) · [Code](experiments/residual_topology/optimizer_reset_factorial/) · [Factorial counts](results/optimizer_reset_factorial_20261207/counts.tsv) · [Primary counts](results/optimizer_reset_factorial_20261207/primary.tsv).


### 2026-12-07 — exhaustive 50-policy state-retention grid
All 600 discovery cells plus 20 independent confirmation cells complete. First/second-moment retention {0,.25,.5,.75,1} × counter keep/reset, two tasks, local residual on/off, three new discovery seeds. Full reset selected for Mod4 local-off; fresh ten-seed Test gain ID +3.95 pp (adjusted CI −17.97 to +25.86), OOD +2.66 pp (−6.87 to +12.18), OOD 3 wins / 2 ties / 5 losses. UNCERTAIN; adoption criteria not met. 1,116,000 logical updates, 517,800 physical updates through exact prefix reuse; 86 preflight updates separate. [Japanese report](results/retention_grid_20261207/REPORT_JA.md) · [Code](experiments/residual_topology/retention_grid/) · [All 600 cells](results/retention_grid_20261207/summary/discovery/all_cells.tsv) · [Independent Test counts](results/retention_grid_20261207/summary/confirmation/primary.tsv). Full checkpoints retained in a separate verified archive.


### 2026-12-07 — 108-run backward-transport and information-preservation search
Two finite, preregistered studies completed:60 local-adjoint-transport runs and48 train-only query-reconstruction runs, with all seven proposed candidates failing discovery eligibility.194400 actual training updates plus4preflightupdates; no candidate adoption, independent confirmation, or Test evaluation. Query reconstruction reaches99.61–100% start-ID decoding on a descriptive fixed-world probe while main lookup remains2.73–7.42%, distinguishing preserved query identity from use of the stored values. No claim of a better residual mechanism or novel deep supervision. [Integrated Japanese report](experiments/residual_improvement_20261207/residual_improvement_report_20261207.md) · [Transport study](experiments/residual_transport_20261207/REPORT_JA.md) · [Information study](experiments/information_preservation_20261207/REPORT_JA.md) · [Reproduction](experiments/residual_improvement_20261207/README_REPRO.md). Full checkpoints and probe arrays are retained in a separately verified archive; no running experiment jobs.


### 2026-12-07 — selective residual improvement (separate from residual-free study)
66 completed trainings /118,800 updates, same parameter count and exact autograd. Fixed half skip and orthogonal update with/without cap solve Memory in all three new seeds vs standard two of three; orthcap Mod4 OOD +2.99pp mean, wide intervals, no independent Test. [Report](results/selective_residual_20261207/REPORT.md) · [Code](experiments/residual_topology/selective_residual/) · [Counts](results/selective_residual_20261207/counts.tsv). No confirmed superiority or speed claim.

### 2026-12-07 — global feedback allocation diagnostic
12 states, 48 feedback contexts, 384 JVPs and 96 radius cases. Local VJP candidates plus forward-mode global directional scoring; small-step holdout improved 35/48 vs strength-only24/48, not superior to BP. No training or Test. [Report](results/global_feedback_20261207/REPORT.md) · [Code](experiments/residual_topology/global_feedback/).

### 2026-12-08 — global feedback actual training and guarded allocation
68 completed trainings,122400 updates across prior and current panels. New20-run guard panel: two-hop joint vs two-hop ordinary OOD+4.30pp, vs diagonal -0.10pp, n2; no independent Test or superiority. [Report](results/global_feedback_train_20261208/REPORT.md) · [Core code](experiments/residual_topology/global_feedback_training/) · [Counts](results/global_feedback_train_20261208/counts.tsv) · [Guarded counts](results/global_feedback_train_20261208/guarded_counts.tsv).

### 2026-12-08 — feedback reuse and adaptive layer filtering
36 completed new trainings /64,800 updates. Online EMA reuse Memory82.49% vs two-hop76.69% and BP80.99%; Mod4 OOD55.86% vs two-hop58.40% and BP62.89%, n3. 80% fewer JVP directions per run relative to prior every20 teacher; no matched speed or superiority. [Report](results/feedback_reuse_20261208/REPORT.md) · [Code](experiments/residual_topology/feedback_reuse/) · [Counts](results/feedback_reuse_20261208/counts.tsv).


### 2026-12-08 — state-conditioned allocation
128 completed runs: eight teacher-collection plus 120 fixed evaluation runs, 230400 main updates plus 16 preflight updates; all 128 checkpoints and 180 final validation metrics audited. State Mod4 OOD 56.367% vs Two 49.766% and BP 63.516%, ten paired fresh seeds. Prespecified primary decision FAIL: state-phase +5.098 pp (corrected 98.75% CI [-2.278, 12.474]), state-shuffled +1.953 pp [-3.751, 7.657], state-BP -7.148 pp [-14.844, 0.547]. All 60 Memory models 100%, a ceiling rather than general noninferiority evidence. Frozen held-out teacher-trajectory coefficient errors are 57.78%/34.61% lower than Phase (Memory/Mod4; 10/10 seeds each), posthoc descriptive, not final Test. No speed or novelty claim. [Japanese report](results/state_gain_20261208/REPORT_JA.md) · [Code/methods](experiments/residual_topology/state_gain/) · [Exact counts](results/state_gain_20261208/counts.tsv) · [Public summary](results/state_gain_20261208/summary_public.json). Full unabridged logs/checkpoints are separately archived; public JSON derivations retain source hashes. No ongoing training; original route search unchanged.

### 2026-12-09 — path-direction expansion and independent calibration
56 new trainings,100800 main updates. Mod4 OOD BP66.21%, Two47.61%, cheap two_mix53.61%, best raw-direction filter52.83%; all approximate arms lose to BP in every one of4 seeds. No Test or confirmed superiority. [Report](results/path_direction_20261209/REPORT.md) · [Code](experiments/residual_topology/path_direction/) · [Counts](results/path_direction_20261209/counts.tsv) · [Raw followup](results/path_direction_20261209/raw_counts.tsv).

### 2026-12-09 — adaptive residual-path depth and exact completion
112 completed trainings / 201,600 main updates, 14 fixed/adaptive/control conditions. Mod4 OOD: BP 70.182%, fixed k4 74.382% (exploratory), adaptive .10 70.378%, adaptive .03 71.159%, hybrid with exact prefix completion 73.600%. Hybrid beats BP on all 6 seeds, +3.418 pp with Bonferroni interval [-0.734, 7.570]: the prespecified -2 pp quality gate passes, superiority remains unconfirmed. Frozen CPU gradient timing is 2.903–3.464 times BP for hybrid; efficiency/adoption fail. Hybrid's 840 approximate updates all occur at steps 21–278; later steps use exact completion (posthoc mechanism finding). [Full report and proof](results/adaptive_depth_20261209/REPORT_JA.md) · [Code](experiments/residual_topology/adaptive_depth/) · [Counts](results/adaptive_depth_20261209/counts.tsv) · [Plot](results/adaptive_depth_20261209/results.png). 112 final weights, 196 final metrics and 201,600 stop records audited; exact controls match BP bitwise in all 16 final comparisons. No Test, GPU speed or novelty claim; no ongoing training.



### 2026-12-09 — early-only residual-path approximation
60 logical trials, 123,000 actual updates including extension, 10 fresh Mod4 seeds, locked Test. Early adaptive OOD 56.81% vs BP62.14%, early fixed k4 64.84% (+2.70pp, adjusted CI includes zero); both fail adoption. Matched CPU-time subset early adaptive -6.65pp, early fixed +2.27pp; not controlled speedup. Separate 12-state one-pass gain diagnostic improves k4-matching error in5/12, ties6, loses1, no training. [Report](results/early_gradient_20261209/REPORT.md) · [Code](experiments/residual_topology/early_gradient/) · [Counts](results/early_gradient_20261209/counts_public.tsv). No GPU/LLM/novelty claim.


### 2026-12-09 — 32-condition residual-filter search and independent confirmation
158 completed trainings /302400 updates, plus8 preflight updates. All32 configurations screened on4seeds, then tuned BP and two frozen candidates confirmed on10newseeds with locked Test. Early token-local branch-adjoint norm cap: OOD62.485% vs BP59.023%, +3.462pp (adjusted CI[-10.267,17.191]), ID92.661% vs99.238%, CPU ratio median1.294. Forward scale0.5: OOD58.027%, -0.996pp [-15.091,13.099]. Neither adopted; superiority UNCERTAIN, no seed deletion. Posthoc value-multiset diagnostics and exact gradient counterexamples are separately labeled. [Full report](results/residual_filter_20261209/REPORT_JA.md) · [Code](experiments/residual_topology/residual_filter/) · [Exploration counts](results/residual_filter_20261209/screen_counts.tsv) · [Test counts](results/residual_filter_20261209/counts.tsv) · [Figure](results/residual_filter_20261209/confirmation.png). All468 checkpoint hashes and691200 ordered draws audited, plus independent aggregation. Raw archive retained separately. No SOTA, GPU/LLM speed, novelty or ongoing training claim; original route enumeration unchanged.

### 2026-12-11 — L1 CPU replay and residual-cap boundary
The pinned public linear-DAG audit ran all 240 rows on L1; the exact k=8 maximum relative error was 8.54e−16. A separate 891-case frozen FP64 diagnostic maps the denominator-clamp sign reversal region and distinguishes it from a parameter-space sign flip. No training, unpublished JRGO, speed claim, or Test evaluation. [Report and reproducibility](results/l1_cpu_evaluation_20261211/REPORT_JA.md).

### 2026-12-12 — Residual-rate optimization and L1 validation

A conditional method for choosing residual rates across architectures, not a single universal rate. The experiments distinguish the frozen local objective, nonlinear re-evaluation, task loss, and transfer to new structures. All are bounded CPU studies on the existing L1; none use unpublished JRGO or reproduce the original PyTorch training.

- [Optimization rule and fixed-linearization experiment](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_THEORY_JA.md)
- [Nonlinear counterexample and true rate-gradient check](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_NONLINEAR_JA.md)
- [Matched learning task](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_TRAINING_JA.md) and [new-seed calibration / shrinkage](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_CALIBRATION_JA.md)
- [Leave-one-topology-out transfer with public addition data](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_PILOT_TRANSFER_JA.md) and [scale-normalized follow-up](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_PILOT_SCALE_JA.md)
- [Trained branches on the same public addition generator](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_PILOT_TRAIN_JA.md) and [worst-calibration residual-rate objective](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_MINIMAX_JA.md)
- [Learnable positive control for the public addition generator](results/l1_cpu_evaluation_20261211/RESIDUAL_RATE_POSITIVE_CONTROL_JA.md) (residual rate was not varied)
