# Token-majority residual-rate comparison
Protocol announced before execution. A binary token sequence is classified by whether A or B is the majority. Lengths 3 and 5 supply 24 training, 8 validation and 8 test examples per seed. Lengths 7 and 9 supply 128 OOD test examples per seed. Complement pairing balances labels; splits within each seed have no identical sequence. Seeds 17 and 29 were fixed beforehand and all arms of each seed use the same examples and initial weights.

The two models apply three width-four tanh residual blocks either after mean pooling (POOL_FIRST) or to each token before pooling (TOKEN_FIRST). Trainable branch weights and the final classifier use full-batch Adam-style updates for 72 steps in every arm. The mode-specific parameters are:

- fixed: skip 0.5 and branch 0.5;
- shared: one learned r across layers, skip 1-r and branch r;
- layer: one r per layer, skip 1-r and branch r;
- gain: one branch gain per layer, skip fixed at 0.5. This matches layerwise in number of added scalars but not in parameterization.

Learned rates and gains are clipped to [0.1,0.9]. One branch-weight coordinate and one rate coordinate per fit are verified by central differences. For each architecture/seed the fixed variant must reach 85% in-distribution validation accuracy before evaluating any test set. All four cells met the gate. No validation-based rate or baseline tuning was done.

| Architecture | Seed | OOD CE fixed | shared | layerwise | branch gain |
|---|---:|---:|---:|---:|---:|
| Pool first | 17 | .02335 | .00455 | .00458 | .00486 |
| Pool first | 29 | .02111 | .00637 | .00522 | .00355 |
| Token first | 17 | .25042 | .21224 | .21246 | .13945 |
| Token first | 29 | .23356 | .20773 | .20871 | .13474 |

All arms scored 128/128 on each OOD set. Cross-entropy (natural log) can still distinguish scores because it measures the probability given to the correct class, not just the class decision. Both learned-rate strategies lowered OOD CE against the fixed rate in 4/4 paired cells, but layerwise beat shared only in 1/4, and the gain control beat layerwise in 3/4. The advantage over fixed rates is thus not specific to layerwise residual rates. This does not show improved accuracy or calibrated confidence.

This task is composition-based and intentionally easy; neither model needs to learn sequence order or attention. Four paired conditions are not an independent population or evidence for a universal rate, nor is this a reproduction of the full RFLT Transformer. Site builds differ across architectures (L1 and L7 respectively), so the comparison of interest is within each site/architecture and seed. The exact scripts, collected outputs, build and source digests are attached; the same held-out metrics and coefficients agreed on local NumPy 2.3.5 at rtol 1e-10 / atol 1e-12. Neither WASI stream was truncated in the results used here.
