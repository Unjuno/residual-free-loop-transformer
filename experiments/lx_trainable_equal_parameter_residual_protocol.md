# Trainable residual comparison after the skip-only control

**Status:** design only. No runs, no findings, no JRGO claims. The preceding [frozen-mixer controls](../results/lx_residual_skip_only_control_20261212/observations.json) gave joint fitting an extra scalar. This test instead fixes the residual coefficient externally, so it adds no trainable parameter.

## Hypothesis and conditions

A coefficient can improve held-out prediction when the skip carries useful target information, but a single numerically optimal value need not transfer between different mixers or target types. Compare three variants of the same small model. Use a fixed mean pool over all tokens, a fixed three-token causal convolution pool, and causal attention with frozen Q and K transforms. Each yields one vector (m) for the final prediction, with width 8. Train the same (W) (8×8), bias (b) (8), and linear head (v,c) (8+1) in each model: **81 trained scalars**. Frozen Q/K are not counted as trainable; report this extra fixed structure rather than claim the models are identical.

For each mixer compute (h=\tanh(mW+b)/r+\alpha x_{last}), then predict (h v+c). Choose (r) once from the initial training-only branch RMS, with lower bound (10^{-6}); never recompute using validation or test. Use the same initial W/b/v/c draws and sample order across coefficient conditions within seed. Coefficients ({0,0.25,1,2}) are fixed, not trained. Include a separate trained skip-only linear head as a diagnostic, **not** a parameter-matched comparator.

## Proposed first batch

- NumPy only on L1; 4 seeds (191, 193, 197, 199), 6 tokens × 8 features, noise SD 0.1. Samples independent. Split 64 training / 32 validation / 64 held out. Per-seed sampler shared across mixers and coefficient arms. Fixed full-batch SGD, 40 steps, learning rate 0.03, squared error. No selection or tuning on held-out values. If runtime limit is reached, report it; do not silently drop arms or alter any model.
- Two target tasks are the mean first feature of the first five tokens and the first feature of the last token. A third mixture target uses both equally. An independent within-split shuffle of the mixture is a negative control. Cohorts split before transformations; only training data set scale.
- Compare each arm against 0 and 1, then compare held-out performance for rates selected by the validation split within each mixer against rates transplanted from a different mixer. Report paired per-seed and per-task errors; rows sharing samples are not independent. Skip-only diagnostic separates ability to use the last token from actual evidence of a useful mixer. If sample size is insufficient for intervals, present individual seeds, not a pseudo-replicated significance test.

## Gates before main run

1. Register a separate implementation task. Check equal trainable parameter counts and fix deterministic receipt/source identifiers.
2. On fixed small fixtures compare analytic backprop to central differences, check that (alpha=0) eliminates the direct skip, and check seed-repeat identity locally without adding an external execution target.
3. Benchmark a single predeclared smoke job on L1. If budget is insufficient for all seeds in one request, partition only by fixed seed lists, keep the same total batch and preserve each result. Use the strict text-completeness checker or a proven small serialization.
4. Commit frozen code before the main runs. Publish all arms and failures to this repo. Keep any future adaptive ratio, depth variation and out-of-distribution augmentation separate.
