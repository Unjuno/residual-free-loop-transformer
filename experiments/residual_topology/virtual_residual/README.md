# Reproduce virtual residual diagnostics
Use the earlier confirmation ZIP (SHA256 37e9868d4ae90c1388ffb084aaddb4d86104890e9fe9aac84182a110264e539f), extract as prior, with pilot.py, runs/ and 20 relevant A/A0 weights and metadata. Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy, deterministic CPU FP32. Run from this directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python virtual_scan.py --prior /path/to/residual_confirmation_20261207 --out fresh_scan
python synthetic_scan.py --prior /path/to/residual_confirmation_20261207 --out fresh_synthetic
```
Both can resume with the same protocol and source hashes; use fresh output folders for changed settings. Raw result records and protocol locks are in separately provided 90-member ZIP virtual_residual_20261207_diagnostics.zip (291485 bytes, SHA256 a9f59a3fded994b4da4de976fc434a1b2fbce2108756bb7eb6b3fea3c5996bc0); manifest and CRC checked. GitHub contains the exact runnable sources, summary and report, not the full ZIP. [Report](../../../results/virtual_residual_20261207/REPORT.md). No actual training or Test.
