# Training-only auxiliary information preservation: literature and evaluation notes

Date: 2026-12-07 (Asia/Tokyo). Follow-up to the unsuccessful normalized/orthogonal backward-transport discovery stage. This agent performed literature research only; no training or repository mutation.

## 1. Assessment

**Fact:** Intermediate auxiliary objectives and reconstruction decoders are well-established. Adding linear heads that recover query start identity and hop bits is a concrete application of deep supervision / auxiliary reconstruction, not a new general principle.

**Hypothesis for this project:** Applying these objectives at intermediate activations could preserve input distinctions that otherwise disappear through the serial attention stack. This is plausible because the objective directly rewards retaining those distinctions, but only main-task evaluation can establish usefulness.

**Important distinction:** This proposal uses ordinary automatic differentiation of an explicitly augmented objective. Its derivatives can be exact for that augmented objective, while still conflicting with the main task. This is different from the previous modified-adjoint experiments. Auxiliary heads are additional branches in the training graph; deleting them at inference leaves the backbone inference path unchanged. It would be inaccurate to say the entire training graph is unchanged.

## 2. Four closest primary references

| Prior | Verified mechanism and evidence | Overlap and limitation |
|---|---|---|
| **Deeply-Supervised Nets**, Chen-Yu Lee et al., AISTATS2015, PMLR38:562–570; arXiv:1409.5185. | Adds hidden-layer companion objectives alongside the final classification objective to make intermediate features discriminative and facilitate training. Primary proceedings and abstract read. | Direct prior for hidden-layer auxiliary prediction. Their targets and CNN experiments differ from input identity / hop reconstruction in a serial attention memory task. |
| **DeepMIM: Deep Supervision for Masked Image Modeling**, Sucheng Ren et al., arXiv:2303.08817 (2023); WACV2025, pp.879–888. | Attaches independent reconstruction decoders to intermediate ViT blocks as well as the final block. Uses a sum of reconstruction objectives; intermediate targets may be raw input targets or optional hybrid targets. Decoders are dropped when transferring the encoder. Method and negative ablation read. | The closest modern prior for intermediate reconstruction heads. Original decoders are small Transformers rather than linear heads, and original task is masked-image pretraining. Crucially, its Table1 reports that auxiliary supervision helped MAE pretraining but hurt supervised ViT classification in the tested setting, including tuned hyperparameters. It does not justify a universal benefit from deep supervision. |
| **Stacked What-Where Auto-encoders**, Junbo Zhao et al., arXiv:1506.02351; ICLR2016 workshop track. | Combines a discriminative encoder with a generative decoder and reconstruction objectives, including matching encoder/decoder hidden states. Pooling stores both content and location information. Primary abstract read. | Prior for retaining reconstructible information while optimizing a discriminative task. Its decoder uses architectural side information; this should not be copied as an input reinjection path into the present backbone. Evidence is mechanism-level, not support for the proposed linear-head implementation. |
| **Be Your Own Teacher: Improve the Performance of Convolutional Neural Networks via Self Distillation**, Linfeng Zhang et al., ICCV2019, pp.3713–3722; arXiv:1905.08094. | Distills knowledge from deeper sections into shallower sections of the same network. Primary CVF search abstract read; direct opening of that page failed. | Prior for training intermediate features with additional supervision from a deeper branch. It is less appropriate as the first rescue experiment when the deep representation is already collapsed: a collapsed teacher may lack the input distinctions that need preserving. This last statement is an inference, not a measured result of that paper. |

No claim that these four references exhaust the literature. They establish strong prior overlap sufficient to avoid claiming “new deep supervision” or “new auxiliary reconstruction.”

## 3. Related attention-collapse result and its limits

**Primary reference:** Yihe Dong, Jean-Baptiste Cordonnier, Andreas Loukas, *Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth*, arXiv:2103.03404; full text at https://arxiv.org/html/2103.03404v2.

The work derives a rapid tendency toward token uniformity in pure self-attention stacks, analyzes how skip connections change the paths, and extends a bound to MLP variants using their Lipschitz constants. The bound depends on attention/weight factors and the initial deviation from token uniformity. The presence of an MLP does not automatically invalidate every result, but the quantitative contraction assumptions have not been verified for this project's trained model. The paper itself cautions that removing skips from an already trained Transformer changes the distribution seen by MLPs and is not equivalent to retraining the architecture.

**Do not equate two diagnostic axes:** The paper's rank-collapse object is the matrix of different token representations *within an example*. The design agent's recent diagnostic compares a fixed query token *across different start-ID inputs with the same memory*. Both concern distinguishability but are different measurements. The observed counterfactual collapse is related descriptive evidence, not a direct theorem instantiation.

**Safe claim:** Attention-induced homogenization is a credible mechanism to investigate. The observation motivates an intervention that rewards preserving query information; only an intervention study establishes whether this is the binding cause of task failure.

## 4. Metrics that can distinguish preservation from task learning

| Metric | Why it is useful | What it does not establish |
|---|---|---|
| Main-task ID and locked OOD accuracy / loss, with auxiliary heads removed | Tests whether the actual inference model solves the task under the existing gates | A discovery improvement is not independent confirmation |
| Start-ID decoding accuracy at each layer, on held-out examples | Tests whether a known input distinction remains accessible | Good input decoding does not prove memory lookup, variable binding, or multi-hop computation |
| Per-bit hop accuracy and joint hop-code accuracy | Detects trivial class-prior solutions and partial-code preservation | Do not assume bit balance or independence without checking the generator |
| Fixed-memory counterfactual start-ID sweep | Directly tests sensitivity to the input field that previously vanished | More distinct predicted labels alone is not success; labels may change incorrectly |
| Fraction of correct counterfactual answers and paired change in logits when the correct answer changes | Couples sensitivity to task correctness | This remains descriptive unless paired with controlled training interventions |
| Layerwise normalized between-start activation spread, alongside absolute spread and activation norm | Separates loss of distinctions from a global scale change | A ratio near floating-point precision is numerically fragile; report dtype and normalization denominator |
| Memory token source/destination decoding, if those heads are included | Tests whether memory fields remain locally readable | Reading each memory token separately is easier than routing the correct token to the query |
| Frozen linear probes trained independently of the auxiliary heads on a separate split | Reduces confounding from head-specific training and tests reusable decodability | Linear decodability is not all retained information; failure of a linear probe is not proof of zero mutual information |
| Main and auxiliary gradient norms and their parameter-space alignment | Quantifies optimization competition and total intervention magnitude | Positive local activation-gradient alignment is not a guarantee of main-task descent |
| Measured wall time, training-only parameter count, and inference cost | Allows a fair comparison with the existing residual control | Equal inference cost does not mean equal training budget |

### Target-specific cautions

- Recovering start-ID and hop bits can preserve the query but leave the memory-to-query binding circuit broken. If decoding improves while final accuracy remains at chance, the conclusion is “retention improved without solving computation,” not “the method nearly works.”
- Recovering every input field may preserve nuisance information and compete with the final task. A strong auxiliary objective can select an easy identity-code representation that is unhelpful to the answer.
- Do not compare a sum over many heads with one final auxiliary head without accounting for total loss scale. Average over supervised layers/fields or otherwise explicitly keep the total auxiliary weight fixed when testing placement. Report both the weight and the number of losses.
- A 16-way start-ID task has a 6.25% uniform-guess baseline only when the evaluation distribution is uniform. Use the observed class-prior baseline if it is not. Do not infer a joint hop-code chance rate from a bit count alone.
- If auxiliary targets are deterministic functions of the input, this is additional training supervision extracted from inputs, not leakage of a held-out answer. The decoder must receive only the chosen hidden representation, with no raw-input side channel.

## 5. Minimal design recommendations

1. Keep the serial backbone and initial backbone weights matched to the plain baseline; side-head initialization must not accidentally consume the backbone RNG and change those weights.
2. Use exact main-plus-auxiliary gradients and explicitly document which heads and layers contribute to the objective. Save the chosen loss weights before evaluating confirmation seeds.
3. Include the no-auxiliary baseline and an explicitly labeled ordinary residual control. If comparing intermediate placement to final-only placement, keep the total auxiliary-loss weight comparable.
4. Use query-information decoding and counterfactual sensitivity as mechanistic diagnostics. Select candidates by the predeclared main-task validation gates, not by auxiliary accuracy alone.
5. Respect the existing stage gates: a candidate that fails the ID guard is ineligible regardless of a favorable diagnostic. No final-test selection or retroactive gate adjustment.

These recommendations are limited to risks introduced by the new objective; they do not require repeating the failed stage1 transport grid.

## 6. Primary URL and tool-reference registry

The parent must open any paper before using its tool citation in the final response.

| Source | URL | Reference / reading depth |
|---|---|---|
| DSN official proceedings | https://proceedings.mlr.press/v38/lee15a.html | `turn366679754view0`; proceedings/abstract |
| DSN arXiv | https://arxiv.org/abs/1409.5185 | `turn670137061academia5`; primary search abstract |
| DeepMIM full text | https://arxiv.org/html/2303.08817v2 | `turn647394947view3`, `turn985292862view2`; §1, Table1, §3 read |
| DeepMIM WACV2025 proceedings | https://openaccess.thecvf.com/content/WACV2025/html/Ren_DeepMIM_Deep_Supervision_for_Masked_Image_Modeling_WACV_2025_paper.html | `turn670137061search1`; official venue/abstract |
| DeepMIM CVF method excerpt | https://openaccess.thecvf.com/content/WACV2025/papers/Ren_DeepMIM_Deep_Supervision_for_Masked_Image_Modeling_WACV_2025_paper.pdf | `turn670137061search9`; primary PDF search excerpt; direct PDF open later failed |
| SWWAE | https://arxiv.org/abs/1506.02351 | `turn647394947view1`; primary abstract |
| BYOT | https://openaccess.thecvf.com/content_ICCV_2019/html/Zhang_Be_Your_Own_Teacher_Improve_the_Performance_of_Convolutional_Neural_ICCV_2019_paper.html | `turn670137061search3`; primary proceedings search result; direct open failed |
| BYOT arXiv | https://arxiv.org/abs/1905.08094 | `turn670137061academia8`; primary search abstract |
| Attention rank collapse | https://arxiv.org/html/2103.03404v2 | `turn647394947view0`, `turn985292862view0`, `turn985292862view1`; assumptions/MLP analysis/experimental caveat read |

## ERROR CHECK

- No novelty claim for auxiliary prediction, deep supervision, reconstruction, or self-distillation.
- Exact augmented-objective derivatives are not equated with derivatives of the original main objective.
- Main accuracy, input decodability, and causal attribution are kept distinct.
- No transplant of pure-attention convergence rates onto the current architecture or a different variance axis.
- No new numerical benchmark, training result, or hardware speedup was produced by this literature agent.
