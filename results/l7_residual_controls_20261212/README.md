# Residual-rate positive control and misspecification check

Private L7 Site, CPython 3.15.2 / WASI, NumPy, fixed runtime build recorded in `results.json`. Both jobs exited 0 with stop observed. The two Python files are the exact submitted UTF-8 bytes, with SHA-256 in the results. This diagnostic does not run the original RFLT model or contain unpublished JRGO.

## Design

Three width-five, depth-three frozen blocks: ordinary serial residual mixing (0), a 0.35 input shortcut into the **skip side of the final block only** (1), and a serial block with the same weight matrix at each depth (2). For main branch (F_i(h)=\tanh(hW_i)), the mix is (h'=(1-r_i)S_i(h,x)+r_iF_i(h)). The code's shortcut comment does not mean that the shortcut enters the final nonlinear projection.

Each topology uses seeds 2033, 2039, 2053; 32 independent training examples, 24 validation examples for the five-point fixed-rate grid, and 48 independent shifted test inputs per seed. The shared, layerwise and output-gain methods use the same 120-step optimizer settings, but their parameter counts differ. Output gain is one scalar applied **after** the model with the internal rates fixed at .5; it is not a fit of gains in each branch. The nine gradient checks in the pilot compare analytical forward sensitivities to central differences at tolerance 1e-7.

The teachers are (i) the same model with three distinct rates (.22, .63, .84), (ii) the same model with a single shared rate .63, and (iii) the shared teacher plus a cyclic quadratic term (0.45x_jx_{j-1}) outside the candidate family. These are paired evaluations on repeated topologies/seeds, not 27 independent architectures.

## Shifted test MSE (mean across nine matched conditions)

| Teacher | Fixed grid | Output gain | Shared | Layerwise |
| --- | ---: | ---: | ---: | ---: |
| Layerwise | .082324 | .084965 | .078331 | 1.86e-7 |
| Shared | .000888 | .026539 | 4.59e-8 | 4.29e-8 |
| Outside the family | .333332 | .345768 | .334491 | .341015 |

For the layerwise teacher, layerwise beats all comparators on all nine cases. For the shared teacher, both trainable rate variants approach zero; layerwise beats shared in only 3/9 cases. For the outside-family teacher, layerwise beats shared in 1/9 and fixed grid in 2/9.

This is a positive control for fitting a target already in the layerwise family and a counterexample to treating extra rate parameters as an automatic OOD improvement. It does not establish uniqueness, generalization to learned Transformer weights, or an optimal universal rate. The next comparison should reuse a learnable token task and predefine a branch-level gain control with matching budgets.

Reproduce: `python pilot.py` and `python controls.py` with NumPy, or submit each file through an owner-authorized LX Site MCP and collect the same job IDs. Different NumPy builds need not reproduce the last printed digit.
