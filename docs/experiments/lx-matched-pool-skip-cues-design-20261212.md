# Matched cues for residual-rate selection: design, not results

This replaces the product-target idea following independent review of the [fixed-2 evaluation](https://github.com/Unjuno/residual-free-loop-transformer/commit/bd9e5e62eade28730197c5299a6fb5e8d40ad6d3). With six independent standard normal tokens, let (p) be the average first feature in the first five tokens, (l) the first feature in the last token, and (m=(5p+l)/6) the pooled feature. The existing pooled MLP sees (m), not (p). For a product target, (E[pl\mid m]=m^2-1/6). Thus pooled-only performance above the train-mean predictor does not establish skip-enabled interactions. An unrestricted additive predictor of (m) and (l) has zero mixed finite difference and cannot represent the product exactly; the product is not a primary benchmark.

## Matched additive signals

Compare (Y_P=\sqrt{6}m+0.1z) and (Y_C=(p-l)/\sqrt{6/5}+0.1z), with exactly the same independent standard normal label noise (z) for the same input and sample key. Both noiseless signals have variance 1. The contrast (p-l) and (m) are independent because they are jointly Gaussian with zero covariance. Its unscaled conditional variance given (m) is (6/5). On the unit signal scale, the population MSE floor, including 0.01 from label noise, is:

| Available cues | Pool task | Contrast task |
| --- | ---: | ---: |
| Pool first feature alone | 0.01 | 1.01 |
| Last first feature alone | 5/6 + 0.01 | 1/6 + 0.01 |
| Both first features | 0.01 | 0.01 |

The two-feature oracle is linear because (p-l=6(m-l)/5). Add a deterministic counterfactual: shift (l) by (\Delta) and every prefix first feature by (-\Delta/5). The whole pooled vector and pool target stay fixed, while the contrast signal changes by (-6\Delta/(5\sqrt{6/5})). For the pooled MLP with α=0 its predictions must stay fixed within 1e-10. Do not use this constructed pair as statistical evidence of a better rate.

## Planned experiment (new seeds not yet registered)

- Pooled MLP only, original 64/32/64 split, the four existing rates, same initialization and 40-step budget per rate, one serial L1 job per seed. Fit distinct models per task; pair features, noise and split across tasks and rates. Fit baselines using training only (mean; intercept-plus-pool; intercept-plus-last; joint); choose α using validation only. Compare test errors on unchanged inputs first.
- Measure test MSE on the fixed unit-variance signal scale; do not normalize by a value re-estimated on test. Report separate paired selected-minus-fixed1 and selected-minus-fixed2 on the two-task average, per-task fixed-rate differences and how many seeds actually selected different rates. Selection wins on this designed pair only if it beats both fixed baselines by at least 0.01 mean MSE and at least five of eight seeds favor it for each comparison, with at least three seeds choosing different rates across tasks. Ties within 1e-6. A credible opposing explanation is that one fixed rate suffices at this budget; another is that the trained model fails to learn even the available signal.
- If fewer than five of eight selected models beat the training-mean predictor by 0.05 MSE on either task, report the learnability limitation and no rate-choice conclusion. Report all matched baseline results regardless. No architecture-wide inference, causal dose claim, tuning on test, or unpublished JRGO result.
- Next: pin seeds after the disjointness check; packaging smoke only on an already-used seed. Collect every registered complete receipt or report the batch incomplete. Limit each to 325 million fuel and 3500 stdout bytes, with no ambiguous replay. No results have been generated for this design.
