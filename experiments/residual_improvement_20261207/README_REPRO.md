# Reproduction and artifact guide

## Completed work

- `../residual_transport_20261207`:60complete trainings,108000updates,2preflightupdates,noeligiblecandidate,noconfirmation/Test.
- `../information_preservation_20261207`:48complete trainings,86400updates,2preflightupdates,noeligiblecandidate,noconfirmation/Test.
- Complete checkpoints and raw probe arrays are in the full archive. Git contains scripts, locks, reports and compact outcomes, not checkpoint binaries.
- The current work does not complete the older19714-route search and makes no LLM-scale or speed claim.

## Environment

Python3.12.16; Torch2.10.0+cpu; NumPy2.3.5; SciPy1.17.0; Matplotlib3.10.8. CPUFP32 SDPA, deterministic algorithms, single Torch thread per process,4trainingworkers. AMD EPYC9V74; host CPU clock notfixed/measured. NoCUDA,customcompiledkernels,quantization,or mixedprecision were used. Different backends/library builds/hardware may change floating-point trajectories even with identical seeds.

Install the pinned dependencies from requirements.txt in an isolated Python3.12 environment. Torch CPU wheels use the official extra index named there.

## Replay without overwriting original evidence

Use a new empty directory for each study. Copy that study's Python files plus its registered protocol.json, original preflight.json and analysis_source_lock.json into the replay directory. Preserve the originals as provenance; output writers intentionally reject overwrites. Do not copy runs/,weights/,summary/,selection.json or completion files into the replay directory. The code checks source hashes against the registered protocol.

Set the following for both studies:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```

Transport discovery:

```bash
python transport.py discovery
python analyze_transport.py discovery
python audit_results.py
python plot_results.py
```

Information-preservation discovery:

```bash
python info.py discovery
python auxanalyze.py discovery
python auxaudit.py
python plot_results.py
```

Inspect selection.json. In the delivered runs eligible=false forbothstudies; no confirmation commands were executed. Only when a newly reproduced run satisfies its registered eligibility rule may its separately registered confirmation be scheduled. Both runners refuse confirmation after a nativefallback. Do not change hyperparameters after reading reserved Test.

The standalone preflight scripts perform2AdamWcalls each. If rerunning them on another environment, use a separate clean test directory and preserve the newly timestamped preflight output separately from the historicalprotocol. They verify implementation contracts, not performance.

`probe_queries.py` and `info_query_probe.py` performdescriptive fixed-world checks only afterselection and any scheduledconfirmation finish. The delivered probes used0optimizer/backwardcalls. Additional memory-sensitivity summaries use savedNPZ only. They are not the confirmatory Test sets.

`benchmark.py` in the first study was prepared but NOT executed; no microbenchmark result is claimed. Training timers are recorded perrun and include data/hash/forward/backward/clipping/AdamW; they are concurrent measurements, not a controlled FLOP comparison.

## Verification

Read each protocol.json, selection.json, source locks and independent_audit*.json. Every run records initial hashes, complete per-update batch hashes, trainingcurve, final weightSHA256 andparameterdigest. Stage2 also locks the separate permutationstream. Final source copies preserve the exactbaselinepilot.

The archive contains SHA256SUMS.json with one hash per file. Its own hash is excluded toavoidself-reference. Validate ZIP CRC and every listed SHA256 beforeuse. The separate archive integrity receipt reports archiveSHA256,membercount,andmanifestvalidation.

## Documents

- residual_improvement_report_20261207.md:integrated Japanese result and next falsifiablehypothesis.
- Each study REPORT_JA.md:all arms,median/ranges,protocol,limitations.
- design_review.md / DESIGN_JA.md:complete variabletables,proofs,units,ERROR CHECK.
- literature_notes.md / aux_literature_notes.md:primary literature andnoveltylimits.
- query_probe/:full rawarrays,definitions,sources,checkpointlocks.

All candidate and failed-hypothesis outcomes are retained. No ongoing/background training remains.
