# Residual topology / independent branch adjoints (2026-12-07 JST)
Separate exploratory experiment; not the original 19,714-route enumeration.
Linux, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5; CPU FP32 SDPA, deterministic algorithms, four single-thread workers. No paid GPU. Fresh empty directory; run these scripts in order:
```sh
python pilot.py --out pilot150 --steps 150 --workers 4 --joint
python baseline.py
python topology1500.py
python joint1500.py
python dag_iterations.py
python inspect_checkpoints.py
python export_metrics.py
```
Each run produces JSON and weights. Scripts refuse existing output directories. The 1500-step runs are fresh starts, not continuation of 150-step runs. See ../../results/residual_branch_20261207/REPORT.md for protocol/results/limitations. See ../../docs/RESEARCH_PLAN.md for follow-up. All source blobs and the two TSVs were checked against local Git blob hashes. No test was generated.
