# Residual-Free Loop Transformer (RFLT)

Public research project / 残差接続なしの計算経路と勾配伝播の研究.

## Objective
Study when Transformers can learn without identity residual connections. Separate (A) finite exhaustive search over serial, parallel and recurrent computation routes and (B) backward-only gradient transport transforms, then test their interaction. Weight sharing and compression are separate endpoints. No input reinjection or identity bypass in candidate forward graphs; residual controls are explicitly labeled.

## Evidence before this revision
- A finite stagewise grammar yielded 19,714 routes (28 with two physical blocks, 617 with three, 19,069 with four; each block used twice).
- The complete two-block route set was trained for 3,000 updates on two synthetic tasks, plus two residual controls: 58 runs, one seed (6100). Selected residual-free models achieved 100% held-out accuracy on both tasks; the plain serial ABAB memory baseline scored 6.08%.
- Removing the long recurrent branch of one successful memory model preserved 100% accuracy on 64 diagnostic examples. This does not establish that recurrence improved training. OOD Mod4 accuracy of the selected model was 56.77%.
- Results are limited to synthetic tasks and one training seed. The larger route families and language-model compression remain unverified.

## New research track
A backward-only transform changes the input adjoint of each block visit, without changing its forward computation. Such a transformed adjoint need not be the exact gradient of the original scalar objective. Compare standard backward, constant gains, sign-preserving nonlinear transforms and bounded adaptive RMS restoration under paired initialization/data streams. Separate gradient magnitude from direction, and log actual loss, held-out accuracy and clipping.

## Scope
A finite enumeration is not a proof about arbitrary graphs. Parallel graph branches are executed serially in the CPU reference implementation. No claim of speedup, universal removal of residuals, or language-model compression is established. Full source, raw evidence, audit and new experiments are being organized as versioned research snapshots; only recorded completed runs count as evidence.

研究の成功条件・反証条件・失敗例を保存し、未実施の試験を完了扱いしない。
