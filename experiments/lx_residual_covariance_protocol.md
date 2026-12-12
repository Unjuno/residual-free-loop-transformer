# Residual coefficient selection across frozen mixers: protocol

This follow-up does not implement or disclose JRGO. It tests a shared **selection rule**, rather than asserting a shared optimal coefficient. No new results at preregistration.

## Restricted model and prediction

Let (y_i,b_i,s_i) denote a scalar target, a frozen mixer readout, and a frozen last-token readout in normalized target units. Subtract training-set means and scale by the training RMS for each coordinate. Hold these transforms fixed. With (\hat y_i=b_i+\alpha s_i), the only fitted degree of freedom is (\alpha\in[0,2]).

For an index set (I) let (J(\alpha)=|I|^{-1}\sum_{i\in I}(y_i-b_i-\alpha s_i)^2). Expanding the square gives (J(\alpha)=A\alpha^2-2B\alpha+C), with (A=\operatorname{mean}(s_i^2)\) and (B=\operatorname{mean}(s_i(y_i-b_i))\). If (A>0), the shared rule is (\alpha^*=\operatorname{clip}(B/A,0,2)\); if (A=0), the objective is constant and choose 0. This statement applies to the specified scalar, squared-error, fixed-readout model only. Changing branch gain changes (B); it is not interchangeable with a change in architecture unless fixed or calibrated.

## Fixed design

- Use NumPy on L1, seeds 101, 103 and 107. Per seed generate 128 length-6 sequences of 8 IID standard-normal features. Use indices 0–63 for fitting and scaling, 64–95 for a one-time validation-grid comparison, 96–127 untouched for evaluation.
- Readout: first component after each frozen mixer. Mixers: tanh MLP on uniformly pooled tokens; causal dot-product attention at the last position with independently sampled Q/K matrices (values are the input vectors); width-3 causal convolution with equal-weight kernel on the final three tokens. Standardize the scalar branch and last-token coordinate by training data; no learned projection or new optimizer.
- Targets: preceding-five first-coordinate mean, last first coordinate, and half of each; add independent Gaussian noise with standard deviation 0.08. Also permute the mixed-target labels independently inside each split as a negative control. Freeze examples, RNG order and tie-breaking in code before measuring.
- Fit for gains 0.5, 1 and 2. Compare analytic training coefficient, validation-minimizing coefficient in grid {0,0.25,0.5,1,2} with smaller coefficient winning ties, fixed 0 and 1. Report held-out MSE and the MSE with the coefficient transferred from each other mixer under the same target/seed/gain. Report all observations, not only favorable rows.
- Verify analytic training MSE is no greater than all grid candidates at tolerance (10^{-10}), and handle the zero-(A) test. A held-out advantage is a separate empirical question. In shuffled labels, report false apparent gain rather than dropping the control.

## Delivery gate

1. Add `experiments/lx_residual_covariance.py`; declare the fixed design at the top. Validate invariants before starting L1. On L1 run one bounded fresh job; no alternate Site if constrained. Keep detailed rows recoverable within output limits, without truncation.
2. Add `results/lx_residual_covariance_20261212/observations.json` with exact code commit, runtime build, fuel, seeds, errors and stops. Verify numerical outputs and archive the unresolved outcomes without inferring significance from three seeds. This is a frozen toy problem; no claim about deep training, language modeling, or all architectures.
