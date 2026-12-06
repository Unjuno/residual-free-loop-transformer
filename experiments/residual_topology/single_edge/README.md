# Single-edge residual and forward/adjoint separation — 2026-12-07 JST
276 new 1500-update trainings; prior A/B controls reused. Source files and three exact count exports checked against local Git blob hashes. CPU FP32, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, Linux, four CPU quota, 4 GiB. Use new directory and previous archive's baseline1500 and topology1500 folders under prior/ (48 models). Run:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python single_edge.py --seed-count 3 --workers 4
python factor.py --workers 1
python schedule.py --prior prior --workers 1
python diagnostics.py --prior prior
python highway_diag.py --prior prior
python analyze.py --prior prior
```
The single-edge runner supports resume; all 240 complete in this run. Diagnostics resume at per-model boundaries. Current training streams and initial weights matched to the earlier study. Single-edge workers ran concurrently with factor/schedule workers; timings are not an efficiency benchmark. No Test generated. Full raw logs, weights, per-model diagnostic files, source and manifest in separately delivered ZIP, not GitHub. No paid compute. See ../../../../results/residual_single_edge_20261207/REPORT.md (repository path: results/residual_single_edge_20261207/REPORT.md).
