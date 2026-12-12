# Intermediate-cue audit: one bounded result

[Raw receipts](https://github.com/Unjuno/residual-free-loop-transformer/commit/aa6f9fc5a015844b3c35615add61267892b19491) were recalculated from validation argmin and held-out MSE without assuming the stored summaries. Endpoint-only validation minus full-grid validation, averaged across the two angles within each seed:

| Seed | Held-out MSE difference |
| --- | ---: |
| 31121 | 0 |
| 31123 | +0.070906 |
| 31139 | +0.037772 |
| 31147 | +0.100758 |
| Mean | +0.052359 |

There were four independent seed pairs, not eight independent angle trials. Both learnability gates passed 4/4. The shuffled-label null improved over its train-mean baseline by at least 0.05 in 0/4. All four runs met the execution gates. Thus the prespecified finite-batch criterion was met. The endpoint comparator also selected on validation, so this does not just beat a fixed task map.

All changes from endpoint-only selection in these receipts were to alpha=1. The trial supports considering an interior option here, not that every grid point is necessary, that alpha=1 is the continuous optimum, or that the result holds on real language modeling. More seeds on the same synthetic tasks do not resolve external applicability. A next study would need one actual research task with frozen training/validation/test splits (disjoint documents, not random chunks of the same document), identical model and compute budget across rates, and a validation-only policy compared on held-out task loss. That is a prospective design, not yet budgeted, registered, or run.
