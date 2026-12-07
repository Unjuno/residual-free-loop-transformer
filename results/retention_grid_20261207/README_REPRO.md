# Exhaustive optimizer-state retention study

The search tests **50 finite policies**: independently retain 0, 0.25, 0.5, 0.75,
or 1 of AdamW's `exp_avg` and `exp_avg_sq`, and keep or zero the optimizer step
counter. The retained fraction applies directly to the squared-gradient moment,
not to its square root. Model parameters, training data stream, and global
learning-rate schedule remain fixed at intervention.

## Design

- Discovery: 50 policies × 2 tasks × 2 local-residual flags × 3 new seeds = 600 logical cells.
- Each policy has a fixed budget of 1,800 updates. Monitoring and intervention use the frozen rule in `protocol.json`.
- No policy is pruned for poor performance. Failures are explicit records.
- An exactly common deterministic prefix is computed once per task/residual/seed panel, then cloned into each branch.
- No-trigger paths share an identical final state. Checkpoints are stored by parameter-content digest, so equal states occupy one file.
- The selected Mod4/local-off policy is chosen using validation only. Eligibility and tie-breaking are frozen in the protocol.
- Confirmation uses 10 separate seeds and unique selected, baseline and full-reset arms. A fresh ID Test and OOD Test are generated only after all confirmation training and the evaluation lock.
- Confidence intervals use paired training seeds, with Bonferroni correction for 4 endpoints, or 2 if the selection is full reset. Test examples and cloned policies are not additional seed replications.

The protocol and training source were committed before discovery at
`41a928a7cbad88738e249baf008a8a887e5bcdeb` in
`Unjuno/residual-free-loop-transformer`.

## Runtime assumptions

Measured environment: Python 3.12.16, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy
1.17.0, CPU FP32 SDPA, AMD EPYC 9V74, 9 visible cores, four single-thread
workers. Frequency is not fixed or measured. AdamW uses `foreach=False`,
`fused=False`, betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01,
learning rate 0.001 with 30-update warmup, and gradient norm clipping at 1.
There is no quantization and no zero-point parameter. The installed CPython
3.12 / Linux x86-64 CPU wheel and build details are recorded in
`environment_full.json`. Exact bitwise reproducibility across other hardware,
versions or attention backends is not claimed.

## Reproduce in a fresh directory

Copy `pilot.py`, `factorial.py`, `retention.py`, and `analyze_retention.py` into
a fresh directory. `factorial.py` is imported for the previously used AdamW
update and state-summary functions; do not execute its old main program.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0+cpu numpy==2.3.5 scipy==1.17.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u retention.py discovery
python -u analyze_retention.py --stage discovery
python -u retention.py confirmation
python -u analyze_retention.py --stage confirmation
```

If no discovery candidate passes the eligibility filter, the two confirmation
commands report that it is skipped. Do not replace the selected candidate or
extend seeds based on Test results. Do not overwrite selection/evaluation locks.

`retention.py discovery --resume` reuses complete panel-prefix checkpoints and
completed logical rows after source-hash verification. It does not recover a
partially trained branch: a hard interruption can repeat that branch's work,
so interrupted invocation compute is additional to the final successful-path
counts. No such interruption is assumed without an explicit record.

## Files

`runs/` contains every logical result and gate/event trace. `prefixes/` contains
shared model/optimizer/RNG state and panel accounting. `weights/` contains
content-addressed final model checkpoints. `summary/discovery/` contains all
600 cell counts and 200 group summaries. `selection.json` freezes the chosen
policy and discovery record hashes. `summary/confirmation/` contains the fresh
Test predictions, exact counts, paired contrasts and evaluation lock when
confirmation is run. `MANIFEST.sha256` covers the delivered files.

Logical updates describe per-policy training horizons. Physical updates count
executed shared-prefix plus branch updates. Timing reconstructed for a logical
path excludes routine validation, cloning and file I/O; it is not an end-to-end
algorithm efficiency benchmark. The 86 preflight updates are counted separately.

This is exhaustive only over the declared 50-policy grid, tasks, residual flags
and seeds. Continuous retention strengths, other gates, residual topologies and
the older 19,714-route enumeration are outside this completed grid.
