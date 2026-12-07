"""Single-worker microbenchmark after all training; zero optimizer updates.

Measures forward/backward kernels, not convergence or full AdamW update cost.
All three methods share the same initial parameter bytes and fixed batch.
"""
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import pilot
import transport as tr


def main():
    pilot.worker()
    selection = json.loads(Path('selection.json').read_text())
    methods = ('native', 'residual', selection['selected_method']) if selection['eligible'] else ('native', 'residual')
    methods = tuple(dict.fromkeys(methods))
    models = {}
    for method in methods:
        torch.manual_seed(2026121400)
        models[method] = tr.Model(method)
    assert len({pilot.digest(m.parameters()) for m in models.values()}) == 1
    batch = pilot.sample(np.random.default_rng(2026121401), 16, 'addition')
    totals = dict(training_forward_backward_passes=0, inference_forward_passes=0, optimizer_updates=0)

    def training(model):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(batch), batch[-1]).backward()
        totals['training_forward_backward_passes'] += 1

    def inference(model):
        with torch.no_grad():
            model(batch)
        totals['inference_forward_passes'] += 1

    for m in models.values():
        for _ in range(10):
            training(m)
            inference(m)
    records = []
    rng = np.random.default_rng(2026121402)
    for block in range(5):
        for method in rng.permutation(methods):
            for kind, operation, reps in (('forward_backward', training, 50),
                                          ('inference_forward', inference, 200)):
                start = time.perf_counter()
                for _ in range(reps):
                    operation(models[method])
                records.append(dict(block=block, method=str(method), operation=kind,
                                    repetitions=reps, milliseconds_per_call=1000*(time.perf_counter()-start)/reps))
    summary = []
    for method in methods:
        for kind in ('forward_backward', 'inference_forward'):
            values = [r['milliseconds_per_call'] for r in records if r['method']==method and r['operation']==kind]
            summary.append(dict(method=method, operation=kind, median_ms=float(np.median(values)),
                                min_ms=min(values), max_ms=max(values), blocks=len(values)))
    environment = tr.environment()
    environment.update(workers=1, threads_per_worker=1, clock='not fixed or measured',
                       hardware_exclusive=False, batch=16, tokens=17, width=32, sublayers=8)
    result = dict(records=records, summary=summary, environment=environment,
                  totals=totals, batch_sha256=pilot.digest(batch), initial_param_digest=pilot.digest(next(iter(models.values())).parameters()),
                  source_hashes=tr.sources(), benchmark_source_sha256=tr.sha(__file__),
                  caveat='Five blocks on shared CPU; no clock control. These are kernel microbenchmarks, not matched-time quality comparisons. No AdamW step in this script.')
    tr.write_json('benchmark.json', result)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
