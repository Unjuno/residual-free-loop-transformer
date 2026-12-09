# Reproduction — residual_filter_20261209

## What this package contains

This is the separate, authorized residual-improvement study. It does not advance
the historical residual-free 19,714-route enumeration. Backward filters retain
the standard forward function; the four forward controls alter it explicitly.
No SOTA or backpropagation-free claim is made.

The archive contains the exact source, local protocol and selection locks,
128 discovery and 30 confirmation run records, per-update ordered-batch hashes,
final weights, selected and unselected BP extension checkpoints, final optimizer
states, Test results, audit, plots, theory, and literature notes. Checkpoints are
not committed to the public Git repository; the complete archive retains them.

## Environment used

- Linux host (the environment recorder reads `/proc/cpuinfo`), Python 3.12.16,
  PyTorch 2.10.0+cpu, NumPy 2.3.5.
- Intel Xeon Platinum 8573C, nine visible CPUs; CPU and memory cgroup quotas are
  not exposed. Clock frequency was neither fixed nor measured.
- Four worker processes, one PyTorch thread each; OMP/MKL/OpenBLAS threads one.
- CPU FP32, explicitly selected math SDPA, deterministic algorithms.
- SciPy supplies Student t quantiles; exact environment versions are additionally
  recorded in `environment_extra.json`. Matplotlib only renders figures.
- No CUDA, GPU allocation, external paid training, or network training data.
- Synthetic batch size 16; 17 tokens, width 32, eight untied pre-LN sublayers,
  four attention heads; 51,424 base parameters. Learned scalar and diagonal
  forward gates add eight and 256 parameters respectively.

Library/backend/clock differences can change floating-point trajectories and
timing. A changed environment is a new experiment protocol, not an exact replay
of the archived result.

## Fresh execution

Use a **new directory**. Copy `engine.py`, `preflight.py`, `prior/*.py`, and
`analysis/evaluate.py`. `analysis/report.py` and `notes/` are optional for the
learning protocol but needed for the full report. Do not copy `protocol.json`,
`preflight.json`, locks, result folders, or previous completion files into this
fresh run directory. Never overwrite the archived result.

Make PyTorch available using the interpreter/environment appropriate to your
machine. The original runtime used a task-local installation:

```bash
export PYTHONPATH=/workspace/scratch/f4ef2671bd8f/torch_runtime
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python3 preflight.py
python3 engine.py lock
python3 -u engine.py screen > screen_train.log 2>&1
python3 -u analysis/evaluate.py select > selection.log 2>&1
python3 -u engine.py confirm > confirm_train.log 2>&1
python3 -u analysis/evaluate.py test > test_audit.log 2>&1
python3 analysis/report.py
```

Run each command only after the preceding one exits successfully. The supplied
commands are not a claim that a new machine has completed the experiment.

The current frozen source hashes cover the training engine, preflight, selection
and Test analysis, and all six dependency Python files. Report rendering is a
presentation-only derivation and cannot change candidate selection or metrics.
The exact source list is recorded in `protocol.json`. Preflight binds its PASS
to the same source hashes; training and analysis reject a mismatch.

## Selection and independent Test

Discovery uses four new seeds, 32 fixed configurations, and 1,800 updates per run.
The three BP learning rates are tuned under an ID constraint. One backward and
one forward candidate are selected using final Validation only. `early_k4` is a
reference and is never eligible for selection. `selection_lock.json` fixes the
three confirmation arms before ten other seeds train.

Confirmation does not inspect Validation during training. BP continues with the
same optimizer and data RNG to update 3,600. Its checkpoints are retained every
100 steps from 500 onward. The Test lock records candidate finals and both the
floor and ceiling BP checkpoints around each candidate's recorded CPU time.
The primary budget comparator is the **ceiling**, giving BP at least the
candidate's measured CPU budget. Test examples are generated only after this
lock is written and all training records are present.

The six primary paired t intervals use Bonferroni familywise 95% coverage. These
are seed-level intervals conditional on the shared Test sets. Missing budget
pairs make the full adoption rule fail. The floor comparison is descriptive.
CPU timing is observational and does not establish isolated hardware speedup.

## Checkpoint format and audit scope

Each checkpoint has `model`, `optimizer`, `data_rng`, `step`, `controller_ema`,
`controller_gains`, and `config` fields. The optimizer is retained at step 1,800
and 3,600; at other BP checkpoints its field is `None`. Arrays in controller
state are saved as ordinary Python lists, permitting `torch.load(...,
weights_only=True)` in this environment.

The audit verifies checkpoint SHA-256, final parameter-byte digests, all final
discovery metrics, exact ordered training streams, full per-step record counts,
Test metrics, and exact input-overlap counts. It additionally reports overlap
of task-relevant value multisets, with and without the hops bits. This exposes
the limited semantic variety of the synthetic task; ordered uniqueness alone
is not a mathematical generalization guarantee. The audit does not replay all
optimizer trajectories from scratch.

The first preflight passed four optimizer updates before source-hash binding was
added. It is preserved in `preflight_attempts/v1/`. The final source-bound
preflight passed four further optimizer updates, eight total. An independent
review performed two frozen gradient evaluations and zero optimizer updates.

No exception-triggered retry is silently permitted. The training loop preserves
its failure trace and lets queued jobs finish before failing the stage. Setup
outside that loop and external process termination are not covered by that
exception handler; if either occurs, preserve the original job ledger and logs
and mark incomplete jobs explicitly. The `updates` field in stage completion
files is the planned total; use actual per-run completed counts in `audit.json`
to verify the actual total. In a fully successful stage those counts agree.

## Integrity checks

`SHA256SUMS` lists every archived file except itself. The archive is CRC-tested
and every member digest is verified before delivery. The outer ZIP SHA-256,
byte count, member count, and delivery receipt are retained separately.

Protocol, selection, and Test locking are local evidence with source hashes;
they are not an external preregistration service. Public Git publication occurs
after completing and auditing the result.
