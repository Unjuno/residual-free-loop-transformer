# State-conditioned allocation: reproduction

This is a separate residual-improvement study. It does not advance the original residual-free route enumeration. The forward model uses ordinary local residual connections in every arm.

## Environment

Recorded training environment: Python 3.12.16, PyTorch 2.10.0+cpu, NumPy 2.3.5, Intel Xeon Platinum 8573C; 9 visible logical CPUs, CPU quota not exposed. Four worker processes with one intra-op thread each; deterministic algorithms, CPU FP32 math SDPA. GGN and regression arithmetic use FP64. CPU clock was not controlled. No GPU or paid compute.

Install PyTorch 2.10.0 from its official CPU wheel index and NumPy 2.3.5. SciPy is needed for the paired confidence intervals; Matplotlib is needed only for plots. Exact versions used by the audit and plotting script are in the final report. Numerical results can change on a different numerical backend or platform. Inference has the same 51,424 backbone parameters in every arm; the fitted controller is used only during training.

## Fresh execution

Create a **new, empty directory** and copy all ten Python source files, `METHODS_JA.md`, `README_REPRO.md`, and `requirements.txt` into it. Do not copy `REPORT_JA.md` or the saved output directories into that new directory. From the new directory:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -u state_gain.py prepare
python -u state_gain.py collect --limit 8
python -u state_gain.py fit
python -u state_gain.py evaluate --limit 120
python -u audit_state.py
python -u diagnose_state.py
python -u heldout_prediction.py
python -u plot_results.py
python -u make_report.py
```

The environment variable `PYTHONPATH` in the original execution only located the installed CPU PyTorch wheel; it is not required if PyTorch is installed into the active Python environment.

## Fixed design and preservation

`prepare` writes a local protocol/source lock and runs the documented derivative and exact-rejection preflight (16 optimizer updates, separately counted). `collect` performs eight complete teacher trainings with no validation evaluation. `fit` uses only their 720 teacher events and four whole-seed cross-validation folds. It freezes the model file before any of the 120 evaluation jobs. Both state and shuffled regressors choose their ridge strength from the same fixed grid using the same folds and unshuffled true holdout coefficient targets.

Each run writes its full loss trace, scoring events, final checkpoint, initial-weight hash, data-stream hash, and counts. Jobs refuse to overwrite an existing run result. The `--limit` argument can execute a bounded number of pending jobs, but the locked experiment still contains all 128 jobs. No seed is removed because of a poor result. Recorded numerical failures are preserved; the strict completion audit refuses to call such a panel complete.

If a process is interrupted before it writes a run result, preserve its log and partial work before restarting; there is no mid-run optimizer-state resume in this code. Never represent an interrupted attempt as a completed run.

`audit_state.py` re-creates the fitted controller, 28 training streams, 28 monitoring streams and 14 initializations, checks all 128 checkpoint hashes, re-evaluates all 180 final validation metrics, and checks saved event invariants. It does not reconstruct every intermediate training state. `diagnose_state.py` describes feature drift and monitor transfer without treating repeated events as independent seed samples. The scripts refuse to overwrite their completed report files.

`heldout_prediction.py` is an additional descriptive diagnostic added after the training protocol was frozen. It scores the already frozen predictors on all 20 new-seed teacher trajectories; it does not fit a new predictor or affect the main decision. Its seed-level results are distinct from coefficient prediction on the State method's own trajectories. The original run additionally cross-checked its 60 scores with `state_gain.score_fit`; that read-only check is retained in `heldout_verification.json`.

## Data and timing scope

Main batch size is 16. Memory is one-step lookup on a generated 16-node cycle. Mod4 is a synthetic sum modulo four: training uses 1–4 active slots, OOD validation uses 5–7. Both tasks use 512-example fixed ID validation; Mod4 additionally uses 512-example fixed OOD validation. No independent final Test set is generated.

Monitoring batches are separately generated training-distribution examples. They never change the optimizer decisions, fitting, early stopping or candidate selection. Each scored event uses two guard forwards and two diagnostic forwards; these costs are recorded separately. Reported step time includes the guards and monitor unless explicitly labeled otherwise, but excludes sampling, routine validation and checkpoint I/O. Worker wall time includes those operations. Diagnostic-subtracted time is an accounting estimate from the same run, not an independently timed experiment. Teacher data collection and fitting are additional costs, not free data.

See `METHODS_JA.md` for variable definitions, the exact real-arithmetic norm proof, limitations, and primary references. See the report and `counts.tsv` for results; the latter is the 120-row per-seed record.
