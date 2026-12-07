# Independent implementation and protocol review

Reviewed on 2026-12-07. This initial review covers code and the locked protocol;
the completed-run/prediction audit is a separate, machine-readable artifact.
No experiment outcomes were used to write the selection/evaluation analyzer.

## Scope and findings

- Read the repository `AGENTS.md`, original `pilot.py`, `transport.py`,
  `preflight.py`, its recorded result, and `protocol.json`.
- **Implementation review passed.** `Attach` returns only the ordinary operator
  output. Its deliberate extra adjoint is combined with the local operator VJP
  at `Fork`; candidate forward values contain no added identity or input
  reinjection. These are adjacent local bypasses at each sublayer, not a single
  nonlocal depth edge.
- The native wrapper discards the extra adjoint and must match exact
  differentiation. The root preflight checks bitwise forward equality, exact
  native parameter gradients, and one complete clipped AdamW update on each of
  the original/wrapped models (two optimizer calls total).
- An independently constructed small nonlinear Fork/Attach prototype produced
  bitwise-equal forward values and local weight gradients. Its native and raw
  added input adjoints exactly matched their specified values in FP64. This
  used **three forward/backward passes and zero optimizer steps**; it was a
  mechanism check, not another training run.
- Per-token norm operations do not mix samples or let memory tokens supply the
  query's norm budget. Query-only variants preserve all other token adjoints.
- `once_differentiable` makes the first-order scope explicit. An ordinary
  finite-difference gradient check would be inappropriate as a correctness
  criterion for deliberately surrogate backward rules. It remains appropriate
  for the native composite mapping.

## Issues caught and resolved before the training-source lock

The initial and final gradient diagnostics originally sat outside the
failure-recording blocks. The runner now catches failures in both locations,
preserves the checkpoint, and records the failed run. The source hash in the
protocol matches this corrected implementation. No completed result was
overwritten to apply the change.

## Numerical and causal limitations

1. The helper's unit direction is zero below its explicit absolute threshold.
   Consequently, exact norm-preservation statements require a nonzero vector
   outside that threshold domain. A normalized-add intermediate can itself
   fall below the threshold; the implementation then returns zero.
2. An amplitude-only control cannot create a direction from an exactly zero
   native adjoint, even when a norm-floor candidate can. It is norm matched
   only where the native direction exists. This exception is explicit in code
   and protocol.
3. The local VJP uses the current upstream adjoint, which may already be
   surrogate because of a later layer. Calling it the full-network exact
   gradient would be wrong.
4. A positive activation-space angle does not guarantee a parameter-space
   descent direction. Upstream Jacobians, AdamW moments, and clipping can alter
   the practical update. The design review and preflight include a concrete
   counterexample. No global convergence claim follows from local bounds.
5. Training-update counts are equal, but custom backward work is additional.
   Parallel wall times are useful resource records, not a controlled proof of
   speedup. Hardware clocks are not fixed or measured.

## Selection and inference review

- The four candidate methods and ID eligibility guard are fixed before the
  discovery comparison. Three discovery seeds are used only for selection.
  Ties resolve by higher ID accuracy, then fixed candidate order.
- One selected method is reused unchanged for both confirmation tasks. Memory
  validation does not pick a different winner. If no candidate is eligible,
  the protocol declares no innovation and skips redundant confirmation.
- Ten new confirmation seeds pair initialized weights and training batches
  across candidate/native/residual methods. Final Test data are generated
  only after all completed checkpoint hashes are locked.
- The six paired confidence intervals cover three endpoints against two
  controls. Each marginal interval has 99.1666667% nominal confidence; the
  intended family confidence is 95%, conditional on the paired-t assumptions.
  The degrees of freedom are nine and the multiplier is 3.36420343244.
- The unit of variation is the seed pair, not each of the 2,048 examples.
  Common finite Test data are held fixed, so these intervals do not include
  uncertainty from drawing another Test set. Initial-weight and data-stream
  seeds are coupled; their separate contributions are not identified.
- The fixed decision rules distinguish improvement over the no-residual
  baseline from improvement over ordinary residual connections. A pass for
  the first comparison does not establish a residual replacement.

## Analyzer and audit provenance

This review agent authored `analyze_transport.py` to implement the already
locked selection/inference protocol. Its six boundary checks cover zero
variance, positive and negative effects, the strict two-percentage-point
threshold, the Memory guard, and a high-variance uncertain result. These checks
perform no model passes or optimizer updates. Because the review agent also
authored that analyzer, its self-tests should not be presented as a separate
person's verification; the design agent was asked to review the decision code.

`audit_results.py` independently recounts saved predictions, validates cached
task labels, verifies source/data/checkpoint locks, and recomputes statistics
through a separate calculation path. It does **not** instantiate a model,
regenerate Test data, repeat Test inference, or train. Its final JSON result is
authoritative for whether the completed artifacts pass these checks. It cannot
verify unrecorded machine failures or establish that the paired-t sampling
assumptions are exactly true.

## Completed discovery audit

`independent_audit.json` reports **PASS** for artifact integrity and protocol
compliance: all 60 discovery runs and checkpoint hashes were verified,
initialization/data pairing matched, and the selection was independently
recomputed. The study performed 108,000 training optimizer calls, plus the
two previously declared preflight calls. The audit itself performed no model
passes or optimizer steps.

No candidate met the discovery ID guard. Native Mod4 ID validation averaged
96.6796875%, making the eligibility threshold 94.6796875%; the four candidates
averaged 53.3203125%, 56.8359375%, 57.3567708333%, and 66.015625%, respectively.
The protocol therefore selected the native fallback, declared no eligible
innovation, and scheduled no confirmation or Test evaluation. The audit's
PASS is **not** a scientific success verdict for the proposed methods.

One nonselection diagnostic has a small FP32 rounding excursion: the native
mean parameter-gradient cosine is 1.00000965595. Preserve that raw record,
but interpret it as approximately one; a cosine mathematically exceeding one
is not a new phenomenon. Any subsequent diagnostic requiring tight geometric
bounds should accumulate dot products and norms in higher precision.
