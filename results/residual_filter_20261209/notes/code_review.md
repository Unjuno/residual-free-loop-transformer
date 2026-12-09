# Independent implementation review — 2026-12-09 JST

Reviewer: separate agent, read-only on implementation and experiment outputs.
No training runs or optimizer updates were executed by this review.

## Reviewed versions

| File | SHA-256 at review |
|---|---|
| `engine.py` | `7121dec682218e07e0851b2acf355547134172c6abbfea5e80b05a06bdc51fd8` |
| `preflight.py` | `abf3ad379769f0996e3059303b96d6710b12945d92f07068617225af26a4bdb6` |
| `analysis/evaluate.py` | `2e031f6243997144f9b84d4031633ff128c0740a7ab6b011fbfa4bdcf66980d0` |

Protocol was not yet locked when these hashes were recorded. A preflight result
already existed. If any reviewed source changes, this note applies to the above
versions, and the final preflight should bind to the final source hashes.

## Conclusion

No blocking numerical, autograd, random-stream, selection or inference bug was
found in the reviewed source. Two integrity hardening items remain below.
The conclusions are source review plus one frozen-batch check, not full execution
of the preflight, experiment, or evaluation pipeline.

**Follow-up:** the root agent implemented both hardening items and the reviewer
checked the changes before the final preflight/protocol lock. See the final
section for exact follow-up hashes. The two items below describe the original
reviewed version, not unresolved blockers in the follow-up version.

## Findings

| Component | Review finding |
|---|---|
| Branch-input scalar gain | The custom identity wraps the nonlinear branch input. It modifies propagation to earlier activations while leaving that branch's local parameter derivative directly unscaled. It is a modified adjoint, not generally the true gradient of the unchanged forward. |
| Two-output fork | The output order is skip then branch, and backward combines the identity-path signal with the filtered nonlinear-path signal in that order. This provides both signals required by conflict/cap/alignment filters. |
| Initial global controller | All eight gains start at one. All current gradients are computed before the controller update; the measured layer strengths affect only the next update. There is no within-backward gain update. |
| Forward modifications | Four forward candidates intentionally differ from the baseline forward. Base initial parameter bytes are still shared. Learned gates add eight or 256 parameters. Keeping pre-LN makes them inspired controls, not full reproductions of ReZero or LayerScale. |
| k4 reference | This wrapper has no additional parameters, so the parameter tuple agrees with the core model's group indices. The reference uses k4 only through update 300. |
| RNG pairing | Model construction resets Torch with the same seed. Masks use independent NumPy generators indexed by seed and layer. Training uses a separate generator, so mask creation and model-specific computation do not consume training data RNG. |
| Mask semantics | Fixed masks retain exactly 16 of 32 channels per layer. The square-root-of-two factor is a nominal squared-norm correction under an independent mask model, not an exact measured norm match after learning. |
| Selection | Final screen Validation selects tuned BP with an ID guard and separate backward/forward finalists. k4 is descriptive only. Confirmation uses different model/data seeds. |
| Test lock | All candidate and baseline checkpoint choices are stored before Test generation. Checkpoint choice uses recorded CPU time, never Test accuracy. |
| CPU budget comparator | The primary comparison uses the smallest available BP checkpoint whose recorded cumulative CPU time is at least the candidate's. The floor is descriptive. Unmatched budgets fail the adoption gate. This remains an observational CPU comparison. |
| Inference | Six primary intervals use the correct two-sided Bonferroni tail for family coverage 95%. Candidate selection on screening data is separated from the fresh ten-seed confirmation. Intervals are conditional on common fixed Test sets. |
| Data audit | Ordered full-example bytes and task-invariant value multisets are separated. The latter measures structural support overlap rather than claiming unseen mathematical tasks. |

## Integrity hardening recommended before source lock

1. **Preserve outcomes of all jobs when a worker fails.** In the reviewed source,
   the first exception propagated by `imap_unordered` exits the pool context and
   terminates other in-progress workers. Their local partial traces have not yet
   been saved. The failing worker preserves its own trace, and `jobs.json` keeps
   the schedule, but that does not preserve all interrupted job states. A safe
   approach is to return a recorded failure result, let other scheduled jobs
   finish, and fail the stage after collecting all statuses. Alternatively mark
   every interrupted/unstarted job explicitly and limit claims accordingly.

2. **Bind preflight PASS to the source being executed.** The reviewed
   `preflight.json` records the preflight script's own hash, while `locked()`
   accepts its boolean PASS without checking the engine/prior hashes that were
   actually tested. Record the tested source hashes and require equality at
   execution. At minimum, preserve any earlier preflight record and execute the
   final preflight after all implementation edits before locking the protocol.

These items concern reproducibility and failed-job accounting. They did not
demonstrate an incorrect gradient or incorrect selection result in a completed
experiment, because the main experiment had not yet been run during review.

## Independent frozen-batch diagnostic

Environment: existing CPU runtime, Torch 2.10.0+cpu, FP32 math SDPA,
deterministic algorithms, one Torch thread. Seed `2026122795`, batch 16.
Exactly two gradient evaluations, zero optimizer updates.

- The ordinary BP forward and initial `global_all` forward were bitwise equal.
- Every parameter gradient was bitwise equal for these two models/batch.
- All eight controller gains remained exactly one during backward.
- All eight layer-strength observations were populated.
- Parameter counts: BP 51,424; learned scalar 51,432; learned diagonal 51,680;
  k4 reference 51,424.

This is one endpoint check. It does not prove equivalence at arbitrary states,
training quality, numerical stability throughout training, or performance gains.

## Reporting limits

- No guaranteed descent follows from removing opposing components; the included
  one-dimensional counterexample correctly demonstrates the opposite.
- A gain of zero does not skip computing the nonlinear branch's local backward
  operations in this implementation.
- Four screening seeds are exploratory. The ten confirmation seeds are still a
  small sample, so threshold-crossing intervals should be reported UNCERTAIN.
- The 32-configuration search is bounded, not exhaustive over all residual
  algorithms. It does not establish a public benchmark SOTA.
- An adoption gate failure means the declared rule was not met, not that the
  whole research direction is impossible.

## Follow-up review of the corrections

| File | SHA-256 at follow-up |
|---|---|
| `engine.py` | `da111bd1c20666e4f68710984e8eb48ece23dc806622e14233fdc3777ac8f4c9` |
| `preflight.py` | `867e7d1f8db820bf2244c15f909888017ada7dec8c318292bb6ef4a19bfffd15` |
| `analysis/evaluate.py` | `9e09753c90072efc35bb44f6bf859b7143500fbc4fcc99dd49e7b96a6c8a8c3a` |

- Training-loop exceptions now save a failure record and return a failure
  status. The stage collects remaining job outcomes, saves the failures, and
  then fails, preventing selection past a recorded failed run.
- Preflight now records all implementation/dependency source hashes.
  `locked()` requires them to match the current sources.
- The original four-update preflight was preserved as an earlier attempt.
  Final analysis reads the total preflight update count across attempts.
- The evaluator's finalist selection, Test-generation order, checkpoint lock,
  and conservative CPU-budget primary comparisons were independently reviewed
  with no blocking issue found.

Follow-up status: **PASS for source review before final preflight**. This does
not certify completion or success of any training run.

Minor accounting caveats communicated to root: in this version, completion's
`updates` field is the planned total even if failures occur; it should be
labelled requested updates or accompanied by actual completed updates. Model
and data setup happen before the worker's `try` block, so setup exceptions are
not yet covered by the recorded training-loop failure path. These caveats do
not affect a fully successful run, but limit claims about all possible failures.
