# Order-sensitive paired marker pilot

The label is whether A precedes B. Every pair has the same multiset and filler positions, but swaps A and B and flips the label. A deterministic order-invariant classifier must predict the same label for the two members, hence its exact paired accuracy ceiling is 50%. The BAG model checks that the pooled inputs are identical within pairs before training. ORDER adds a nonlearned position × signed-marker feature. Its mean is proportional to the signed distance between the markers, so the benchmark tests use of explicitly supplied order information, not whether a Transformer discovers positional structure.

Protocol fixed before execution: seeds 31 and 47; lengths 4/6 in distribution and 8/10 OOD. Each seed has 48 distinct training, 16 validation, 16 test and 128 OOD sequences in disjoint balanced splits. OOD contains equal counts of adjacent/nonadjacent pairs. ORDER uses three width-four residual blocks after mean pooling. The fixed-rate ID validation gate is 85%; both seeds achieved 16/16. Same initial weights, full batches and 72 updates per mode. Fixed and shared/layer rate choices and the branch-gain control match the previous majority experiment. Finite differences verify one learned-weight and rate coordinate per fit.

| Seed | ORDER OOD correct (all arms) | fixed CE | shared CE | layerwise CE | branch gain CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31 | 128/128 | .04491 | .01153 | .01519 | .01056 |
| 47 | 128/128 | .06405 | .01492 | .01285 | .01187 |

BAG reached precisely 50% on validation, ID test and OOD for both seeds. ORDER reached 100% on OOD with all rates, so the change in cross-entropy (natural log) does not indicate increased accuracy. The gain control has as many trainable scalars as the layerwise-rate model and scored lower CE on both seeds. Layerwise beat shared on one seed and lost on the other. This is a small paired pilot using a constructed order feature, not a claim about a universal rate, attention mechanism, or calibration. A harder follow-up would remove the signed-distance feature and learn order using a relation-dependent architecture.

All conditions ran in one native L7 WASI job, below the fuel limit, with a confirmed stop and exit 0. `run.py` is the exact executed Python, `results.json` includes the complete parsed output and job digest. Independent local execution matches held-out scores and coefficients at rtol 1e-10 / atol 1e-12. No runtime changes were needed.
