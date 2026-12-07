# Residual connections and controlled backward transport: literature notes

Research date: 2026-12-07 (Asia/Tokyo). Primary-source search; this is a scoped comparison, not a proof of novelty or an exhaustive systematic review. Recent arXiv papers are identified as preprints unless a venue was verified. All performance statements below are authors' reported results, not reproductions by this project.

## 1. Research decision

**Inference from the sources:** Learned residual weights, input-dependent depth attention, multiple residual streams, small/zero-initialized gates, backward-only surrogate gradients, and gradient normalization each have substantial prior art. Merely combining the words “normalized,” “backward-only,” and “shortcut” is not a defensible novelty claim.

The locally relevant distinction is narrower: keep the serial forward model unchanged, retain its native local adjoint, and add a **bounded, direction-controlled, optionally token-selective long-range activation adjoint** during parameter training. Whether that specific combination improves training or held-out seed robustness remains an experimental hypothesis. The search did not establish that it is unprecedented.

The repository's current `AGENTS.md` prohibits forward identity shortcuts and input reinjection as *candidate* experiments. Forward methods below therefore inform explicit residual controls and the comparison of mechanisms; they are not silently interchangeable with the present candidate family.

## 2. Eight closest method families

| Family / primary papers | Verified mechanism | Relationship to present backward-transport experiments |
|---|---|---|
| **1. ReZero / LayerScale / DeepNorm.** ReZero, arXiv:2003.04887; Going deeper with Image Transformers, arXiv:2103.17239; DeepNet, arXiv:2203.00555. | ReZero zero-initializes a learned scalar gate on each residual branch. LayerScale uses small, learned per-channel residual scales; its original work retains layer normalization and warmup. DeepNorm modifies residual scaling together with a theoretically derived initialization to stabilize very deep Transformers. | Scalar/per-channel amplitude control and near-identity initialization are established. These methods modify the forward architecture and usually use its ordinary derivatives; they do not establish the benefit of adding a backward-only long-range edge. |
| **2. DenseFormer / LAuReL.** DenseFormer, arXiv:2402.02622, NeurIPS2024; LAuReL, arXiv:2411.07501, ICML2025. | DenseFormer learns a weighted average of current and earlier block representations. LAuReL studies learned residual weights, a low-rank modification of the identity map, and use of previous activations. | Static depth weighting, low-rank residual transformations, and learned selection of historical activations already exist. A new project must identify more than an additional learned scalar or edge. |
| **3. DeepCrossAttention (DCA).** arXiv:2502.06785, ICML2025 / PMLR267:22881–22903. | Input-dependent learned weights dynamically combine earlier layer outputs; depth-wise cross-attention adds interactions across depths. | Content-dependent routing over depth is established. DCA changes forward information flow, unlike the current candidates. Its reported speedups are conditional on its language-model experiments. |
| **4. Attention Residuals and Delta Attention Residuals.** arXiv:2603.15031 and arXiv:2605.18855, 2026 preprints. | AttnRes replaces uniform accumulation with softmax attention over preceding layer outputs; Block AttnRes reduces memory/communication via block-level sources. Delta AttnRes routes layer changes rather than cumulative states to reduce redundancy. | Dynamic depth routing, block granularity, and delta-based sources already have close forward precedents. Transferring the intuition to adjoint signals would need a separate derivation and empirical validation. |
| **5. Hyper-Connections / mHC.** arXiv:2409.19606 and arXiv:2512.24880. | HC expands the residual stream and learns interactions across streams/depth. mHC constrains the residual mixing matrix to be approximately doubly stochastic via finite Sinkhorn-Knopp iterations, together with nonnegative read/write gates and specialized kernels. | Multiple transport streams and constrained mixing are established. Their stability motivation is relevant, but constraints on one mixing matrix do not by themselves bound the entire dynamic network Jacobian. |
| **6. SGM / LinBP.** SGM: arXiv:2002.05990, ICLR2020. LinBP: arXiv:2012.03528, NeurIPS2020. | SGM attenuates gradients through residual modules relative to skip routes. LinBP keeps forward predictions unchanged while bypassing some nonlinear derivatives; its ResNet treatment renormalizes the main-branch backward signal. | Particularly close precedents for backward-only routing and normalization. Their target is transferability of adversarial *input* gradients, not improved parameter training. Their existence rules out a broad novelty claim but does not establish training efficacy. |
| **7. Direct Feedback Alignment / synthetic gradients.** DFA: arXiv:1609.01596, NeurIPS2016. Decoupled Neural Interfaces: arXiv:1608.05343, ICML2017. | DFA sends output error to hidden layers through fixed random feedback matrices. Synthetic-gradient models predict local adjoints from local information to decouple updates. | Long-range backward learning signals and learned approximate adjoints are established. Preserving native local derivatives while adding a controlled auxiliary adjoint is a narrower design choice, not the invention of backward-only learning. |
| **8. StableGrad / PCGrad.** StableGrad: arXiv:2605.19856, 2026 preprint. PCGrad: arXiv:2001.06782, NeurIPS2020. | StableGrad rescales layer-wise *weight* gradients after ordinary backprop, using the output-adjoint standard deviation as reference. PCGrad removes conflicting components between task gradients by projection. | StableGrad is a necessary amplitude-only comparator; PCGrad is prior art for conflict projection. Neither is identical to an added activation-adjoint shortcut. Parameter-gradient geometry must not be conflated with activation-adjoint geometry. |

## 3. Important 2026 extensions

These broaden the comparison set; their abstract-level claims were checked against arXiv or a primary arXiv search result, not independently reproduced.

- **SimpleHC**, *On the Design of Hyper-Connections: Simplification, Stability, and Scalability*, arXiv:2611.05984 (2026-11-04). Removes residual mixing and retains learned read/write gating. Shared group-entry gate inputs permit batched reads and deferred writes with scalar corrections. The abstract reports performance comparable to mHC at tested 15B–30B MoE scales. This argues for ablation of mixing versus gating rather than assuming more connectivity is always better.
- **cmHC**, *Balancing Stream Mixing in Hyper-Connections via Geometric Contraction*, arXiv:2611.27193 (2026-11-20). Studies the tradeoff between under-mixing near permutation vertices and over-mixing near uniform mixing. Uses contraction toward the interior with depth-dependent moderation. A doubly stochastic constraint alone does not prevent streams from becoming indistinguishable.
- **xHC**, *Expanded Hyper-Connections*, arXiv:2607.14530 (2026-07-16). Expands stream count using sparse writes and dense reads. This is relevant to communication/memory costs, not directly evidence for backward-only model training.
- **Multi-Stream Attention Residuals**, arXiv:2610.13630 (2026-10-09). Multi-head depth attention draws contextual views from multi-scale causal convolutions; single-stream sources are expanded on demand. Search returned a primary arXiv abstract; direct abstract opening returned an access error, so mechanisms here are abstract-level only.
- **Conditioned Direct Feedback Alignment via Activity and Error Geometry**, arXiv:2607.18574 (2026-07-20). Distinguishes activity-side and error-side conditioning in the local outer-product update. The authors report norm-matched controls and fresh-seed confirmations, while emphasizing limited convolutional evidence. Close to the motivation for separating transport direction, anisotropy, and scale; only the primary search abstract was read.
- **Nonlinear Direct Feedback Alignment for Scalable Backpropagation-Free Training**, arXiv:2610.36718 (2026-10-27). Learns lightweight nonlinear surrogate subnetworks for feedback. This also narrows possible claims about learned/simulated backward paths; only the primary search abstract was read.

## 4. Corrections that matter to the experiment

**Fact from mechanisms:** SGM and LinBP preserve forward inference for their backward intervention, but their main evidence concerns adversarial-example generation. A favorable adversarial transfer result is not evidence that the same surrogate adjoint improves ordinary supervised parameter training.

**Mathematical reasoning:** “The auxiliary adjoint has a nonnegative dot product with the native activation adjoint” only constrains that activation space. Pulling both vectors back through another Jacobian changes the metric. It does not generally preserve their Euclidean angle. Consequently, even SGD parameter descent is not guaranteed by local activation-space acute-angle tests, and AdamW additionally changes the update using moment history and coordinate scaling. The design agent received an explicit two-dimensional counterexample; any theorem in the main report should state the metric and assumptions precisely.

**Mathematical reasoning:** Doubly stochastic stream mixing is non-expansive in Euclidean norm, but it can erase differences between streams. Also, the norm of the stream-mixing matrix is not automatically a bound on the full Jacobian when the mixing coefficients depend on the input and a learned branch contributes additional derivatives. Avoid treating mHC's “identity mapping” motivation as a literal all-directions isometry guarantee.

**Fact about implementation category:** StableGrad changes weight-gradient blocks only after backpropagation, so intermediate activation adjoints remain those of the original forward model. The present proposal changes activation adjoints and can therefore change directions of multiple upstream parameter gradients. This is the clearest distinction to preserve in code and reporting.

**Search-quality caution:** A 2024 preprint, arXiv:2410.21564, describes residual gradient summation as possible “overestimation.” That language should not be imported uncritically: ordinary summation of branch adjoints is precisely the chain rule for the stated forward graph. Oversized optimizer steps are a separate issue from an incorrect derivative. The preprint is evidence that normalization has been explored, not proof that exact residual gradients are systematically wrong.

## 5. Three actionable hypotheses, without novelty claims

### A. Bounded local-plus-long-range adjoint, with direction and scale separated

**Hypothesis:** Retaining the native local adjoint while limiting the added long-range component improves seed robustness more reliably than unrestricted amplification or complete local-gradient replacement.

**Minimal comparison:** Native serial training; unnormalized additive adjoint; norm-matched additive adjoint; conflict-filtered or orthogonal component; floor-norm variant when the native adjoint is near zero; ordinary residual as explicitly labeled external control. Keep initialized weights, data order, optimizer, and total search budget matched. Query-token-only routing needs its own ablation against all-token routing.

**Measurements:** Locked validation/task accuracy and independent-seed confirmation, actual parameter-update norm and angle relative to the reference update, per-token adjoint magnitudes, layer representation rank/similarity, and wall time. Positive gradient amplitude alone does not pass.

**Failure interpretation:** The synthetic signal may have the wrong direction, the useful forward information may already be absent, or conditioning may merely change the effective learning rate. The amplitude-only and equal-update-norm controls separate these explanations.

### B. Trust budget defined in optimizer-update space

**Hypothesis:** Restricting auxiliary transport by its effect on the actual AdamW update is more reliable than constraining only raw activation-gradient norms.

**Minimal comparison:** Compare raw-adjoint normalization against a bounded actual-update displacement with the same candidate directions. Any look-ahead probe must use training-only probes and include its compute in the budget. Confirmation uses new seeds and a previously locked held-out set. Do not tune on the final test.

**Failure interpretation:** Momentum and adaptive second moments can nullify, amplify, or rotate the practical effect of an otherwise innocuous gradient modification. The additional controller may cost more than it saves; a simpler scalar rescaling may explain all gains. This remains an untested combination in this project, not an established method.

### C. Transport triggered by geometry, not seed labels

**Hypothesis:** A small diagnostic of adjoint attenuation, directional agreement, and representational collapse can identify *states* where a short auxiliary intervention helps; a seed number alone contains no architecture-independent performance information.

**Minimal comparison:** Always-on fixed transport; time-limited early transport; diagnostic-triggered transport; random-trigger control with matched intervention frequency. Learn thresholds only on development seeds, then freeze them. Evaluate the prediction task separately: forecast benefit of intervention rather than merely forecasting final loss.

**Failure interpretation:** Diagnostics may overfit a specific task or track easy/hard training examples instead of causal intervention utility. A model can predict poor runs while still being unable to rescue them. Success requires better out-of-sample intervention decisions at equal compute, not just correlation.

## 6. Cross-disciplinary uses

1. **Numerical optimization and control:** Treat auxiliary adjoints as bounded interventions with a measurable effect on the optimizer update; distinguish local trust regions from global convergence.
2. **Information theory and signal processing:** Measure loss of distinguishable features separately from adjoint amplitude. Normalization cannot by itself certify that useful directions survive.
3. **Experimental design and causal inference:** Paired initialization/data seeds, equal-compute controls, preregistered candidate selection, and untouched confirmation distinguish a useful mechanism from seed selection and multiple comparisons.
4. **Scientific machine learning:** StableGrad's PINN setting shows why preserving forward input derivatives can be essential. A surrogate backward rule must not silently contaminate the physical derivatives used inside a PINN loss.

## 7. Primary reference registry

Tool reference IDs are included for the parent agent's convenience; the parent must open any source before citing it in the final user response. arXiv IDs also provide persistent primary links and DOI identifiers of the form `10.48550/arXiv.ID`.

| Paper | Primary URL | Retrieved reference / evidence depth |
|---|---|---|
| ReZero | https://arxiv.org/abs/2003.04887 | `turn878232816view0`; abstract |
| LayerScale / CaiT | https://arxiv.org/html/2103.17239v2 | `turn240950214view1`; method and ablations |
| DeepNet / DeepNorm | https://arxiv.org/abs/2203.00555 | `turn878232816view1`; abstract |
| DenseFormer | https://arxiv.org/abs/2402.02622 | `turn841926116view2`; abstract |
| LAuReL | https://proceedings.mlr.press/v267/menghani25a.html | `turn577728741search6`; venue/abstract |
| LAuReL method | https://openreview.net/pdf?id=rUDRWP9WvZ | `turn577728741search10`; method excerpt |
| DCA | https://arxiv.org/abs/2502.06785 | `turn980418336view0`; abstract |
| DCA venue | https://proceedings.mlr.press/v267/heddes25a.html | `turn558482642search0`; official proceedings |
| AttnRes | https://arxiv.org/abs/2603.15031 | `turn455365335view1`; abstract |
| Delta AttnRes | https://arxiv.org/abs/2605.18855 | `turn455365335view2`; abstract |
| Hyper-Connections | https://arxiv.org/abs/2409.19606 | `turn473281580view2`; abstract |
| mHC | https://arxiv.org/html/2512.24880v2 | `turn232367693view2`, `turn232367693view3`; method/full-text finds |
| SimpleHC | https://arxiv.org/abs/2611.05984 | `turn473281580view1`; abstract |
| cmHC | https://arxiv.org/abs/2611.27193 | `turn160831563view3`; abstract |
| xHC | https://arxiv.org/abs/2607.14530 | `turn558482642academia9`; primary search abstract |
| Multi-Stream AttnRes | https://arxiv.org/abs/2610.13630 | `turn577728741academia9`; primary search abstract, direct open failed |
| SGM | https://arxiv.org/abs/2002.05990 | `turn430894459academia10`; primary search abstract |
| LinBP | https://proceedings.neurips.cc/paper/2020/file/00e26af6ac3b1c1c49d7c3d79c60d000-Paper.pdf | `turn160831563view2`; §4.1–4.2 read; arXiv:2012.03528 |
| Direct Feedback Alignment | https://arxiv.org/abs/1609.01596 | `turn980418336view2`; abstract, latest v5 corrections noted |
| Synthetic gradients | https://proceedings.mlr.press/v70/jaderberg17a.html | `turn980418336view3`; official proceedings/abstract; arXiv:1608.05343 |
| StableGrad | https://arxiv.org/html/2605.19856v1 | `turn455365335view0`; §3–4 read |
| PCGrad | https://arxiv.org/abs/2001.06782 | `turn841926116view1`; abstract |
| Conditioned DFA | https://arxiv.org/abs/2607.18574 | `turn794424364academia8`; primary search abstract |
| Nonlinear DFA | https://arxiv.org/abs/2610.36718 | `turn794424364academia6`; primary search abstract |
| Gradient-overlap/ZNorm preprint | https://arxiv.org/abs/2410.21564 | `turn878232816view3`; abstract, conceptual caution above |

## ERROR CHECK

- No claim of first-ever backward-only learning, normalized transport, conflict projection, depth attention, or residual gating.
- No reported paper speedup treated as a prediction for this hardware or project.
- Abstract-only evidence and unread/failed direct accesses explicitly labeled.
- No mathematical equation or full algorithm is presented here; any derivation in the main report must supply its own variable table, assumptions, and unit/shape check.
- No new experiment was run by this literature agent; proposals remain hypotheses until the parent team's measured results are available.
