# Information-preservation experiment: implementation/protocol review

Research date: 2026-12-07. This is a second, separately locked hypothesis after
the first transport study rejected all four candidates. It does not replace
or relabel those failed discovery outcomes.

## Implementation review

`info.py` retains the original serial task forward computation. Eight
training-only linear heads read intermediate query states; no auxiliary head
output feeds a later task layer or the final task head. Candidates therefore
add no forward identity shortcut or input reinjection. The ordinary residual
arm remains an explicitly different forward control.

The added objective is fully differentiated by ordinary autograd. This differs
from the first study's surrogate-adjoint intervention: the gradients are exact
for the stated task-plus-reconstruction objective, although they need not be
descent directions for task loss alone.

The auxiliary targets are the query start identity and hop bits already
provided as inputs. Query states are read through affine-free LayerNorm before
the 16-class start decoder and three-bit decoder. The start cross entropy and
mean bit BCE are added, then averaged across eight layers; their relative
weight is fixed by this definition rather than equalized by gradient norm.

All eight arms allocate the same 56,288 parameters and share both original
model initialization and auxiliary-head initialization. The task inference
graph uses 51,424 parameters; 4,864 auxiliary parameters participate in active
auxiliary training. The native/residual arms leave those heads unused. They
remain physically present in the checkpoint/model object unless stripped,
even though task inference does not call them.

Main minibatch sampling and the auxiliary batch-permutation generator use
separate fixed streams. All arms advance and record both streams, preventing
a shuffled-control RNG operation from changing the task minibatches.

## Controls and their limits

- Each true-label weight has a matched shuffled-target arm with the same
  architecture and auxiliary-loss structure. The selected weight's shuffled
  arm is also carried into independent confirmation.
- A batch permutation can retain fixed points and repeated labels. Memory hop
  bits are constant, and the Mod4 query start is constant. Shuffling preserves
  those constants. This is a batch-permutation control, not a guarantee of
  completely unrelated labels or zero retained information.
- Clipping applies jointly to all parameters that receive gradients. Active
  auxiliary heads therefore affect the clipping factor as well as the task
  parameters' gradient. A true-versus-shuffled comparison is not a
  gradient-norm-matched experiment.
- Training-update budgets are equal; training FLOPs/wall time are not. Extra
  training work must be reported. Removal of auxiliary heads at deployment
  does not retroactively remove their training cost.
- A small reconstruction loss on the first training minibatch is descriptive.
  It neither proves general information preservation nor establishes a
  mutual-information bound. Held-out task accuracy determines acceptance.

## Selection and confirmation review

The predeclared candidate weights are 0.03, 0.1, and 1.0. Eligibility requires
strictly more than a ten-percentage-point gain in mean Memory ID validation
accuracy over native training. Eligible candidates are ranked by Memory ID,
then Mod4 OOD, then Mod4 ID, then smaller weight. Mod4 has no discovery hard
filter in this new hypothesis; independent confirmation guards are mandatory.

Confirmation uses the same single chosen candidate on both tasks, ten new
paired seeds, and native, ordinary-residual, and matched-shuffle comparators.
Nine two-sided paired-t intervals use 99.4444444% marginal nominal confidence,
with nine degrees of freedom and multiplier 3.62186822779. The intended
family confidence is 95% under the paired-t model assumptions.

The native/shuffle decisions require the large Memory gain and noninferiority
on both Mod4 endpoints. The ordinary-residual decision instead requires
noninferiority on both ID endpoints plus an OOD improvement. These are
different claims and cannot be substituted for one another.

The finite common Test sets are held fixed. Seed-pair uncertainty does not
cover drawing different Test examples, changing the task family, changing
hardware/backend, or independently varying initialization and data seeds.
Only ten seed pairs are available; nominal t coverage is a modeling assumption,
not an exact distribution-free guarantee.

## Analysis and final audit

`auxanalyze.py` was written before it read second-stage outcomes. Its twelve
decision-boundary checks and three candidate/shuffle mapping checks passed
without model passes, training, or Test-data generation. The code audits main
and auxiliary stream hashes, paired initial states, allocated/inference/active
parameter counts, checkpoint hashes, and the frozen candidate selection.

It writes a complete checkpoint lock before constructing Test data, evaluates
each locked model once, and saves individual and aggregate predictions. The
separate `auxaudit.py` does not import that analyzer: it recounts saved
predictions, validates cached task labels, reconstructs selection, and
independently recomputes all confidence intervals and decisions. It performs
no new inference, Test generation, or optimizer updates. Its final JSON report
will distinguish artifact-integrity PASS from the scientific PASS/FAIL/
UNCERTAIN decisions.

## Completed discovery and final integrity audit

All 48 discovery runs completed. The independently recomputed Memory means
were 5.7291666667% for native training, 5.7942708333% for weight 0.03,
4.5572916667% for weight 0.1, and 4.6875% for weight 1.0. All candidates
failed the strictly-greater-than-15.7291666667% eligibility threshold.
Consequently, no confirmation jobs or Test evaluations were scheduled.

The original `independent_audit.json` passed all source/checkpoint/data/
permutation/selection checks. `independent_audit_final.json` additionally
records all 48 verified checkpoints, zero confirmation/Test evaluations, the
two preflight optimizer calls, and the audit source hash. The training count
is 86,400 optimizer calls. Both audits performed zero inference or updates.

The audit code's unused confirmation branch initially expected the first
study's flat preflight-counter field. The actual second-study preflight keeps
that counter inside `counts`. This metadata-path issue did not affect the
discovery-only audit or any experiment result. The executed earlier source is
preserved in `auxaudit_before_metadata_fix.py`; the final audit script reads
the actual nested metadata schema. No training, selection, or statistical
analysis source was changed to make this correction.

The integrity PASS certifies these recorded checks. It does not turn a failed
eligibility gate into evidence that the method improves residual connections.
