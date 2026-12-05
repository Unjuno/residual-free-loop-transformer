# Reproducibility
Run from `route_search/`. The original pinned requirements describe the historical 3,000-update environment; the new run used Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5. Do not conflate the two backend versions. For the new experiments install those versions and execute:

```sh
python enumerate_residual_free_routes.py
python build_jobs.py
python gaf_pilot.py --audit-only
python gaf_pilot.py --output gaf/pilot --steps 150 --workers 4
python gaf_evaluate.py gaf/pilot
python gaf_followup.py --output gaf/followup --steps 1500 --seed 6102 --workers 4
python gaf_evaluate.py gaf/followup --all
python gaf_confirm.py --output gaf/confirm --workers 4
```
The generated route JSONL SHA256 must match `protocol_lock.json`. A historical run can be launched with `python run_single_queue.py --blocks 3 --limit 1`; do not count an incomplete run. Old result/checkpoint archives are separate from Git. The pilot runner writes a JSON result and weights for each job; use a new output path if changing a protocol. Pilot Train probe uses the first 8 actual batches (128 examples); other new studies use 256 examples. Raw test metrics are absent for nonselected pilot models. Results report the hardware metadata caveat (helper batch field inherited from old protocol). Repeatability beyond the CPU/backend is not guaranteed.
