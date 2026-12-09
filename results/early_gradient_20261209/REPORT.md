# Early-only residual-path approximation (2026-12-09 JST)

## Design and execution
60 logical conditions: ten new Mod4 seeds 2026122600..2609, 1,800 updates, ordinary residual forward, 51,424 parameters, width32, eight untied sublayers, batch16, 4 heads, math SDPA FP32. AdamW lr .001, wd .01, clip1, warmup30, foreach=False. Compare BP, full max4 hybrid, first300 hybrid then BP, first300 fixed k4 then BP, matched-count randomized early and late k4. Hybrid and early-adapt share exact first300 weights, optimizer and RNG state. BP extends to3600. Total 126,000 logical and 123,000 actual main+extension updates (108,000/105,000 main; 18,000 extension; 3,000 prefix reuse), six preflight updates separately. No failures. Protocol hash locally locked before training; not external preregistration. Independent Test ID/OOD 2048 each, seeds 2026122612/13, generated after all training and time-match lock; no Test selection.

| arm | ID Test % | OOD Test % | median paired CPU ratio |
|---|---:|---:|---:|
| BP |99.4238|62.1436|1|
| hybrid |96.7188|57.2705|2.6212|
| early_adapt |96.8408|56.8066|1.3102|
| early_fixed |99.6533|64.8389|1.2067|
| random_early |99.3750|62.3486|1.1281|
| random_late |97.5146|58.1299|1.0296|

Primary paired comparisons, familywise 95% (six two-sided Bonferroni t intervals; n=10, df9, multiplier3.36420):
- early_adapt minus BP OOD -5.3369 pp [-23.8289,+13.1551], ID -2.5830 [-10.9744,+5.8084].
- early_fixed minus BP OOD +2.6953 [-3.6724,+9.0631], ID +0.2295 [-0.3505,+0.8095].
- early_adapt minus random_early OOD -5.5420 [-22.5026,+11.4186].
- random_early minus random_late OOD +4.2188 [-5.4304,+13.8679].
Both early candidates FAIL the prespecified adoption conjunction: OOD mean >2pp, adjusted lower>0, ID lower>-2pp, median CPU ratio<=1.10. Failure to meet adoption is not proof of general inferiority. Full hybrid previous positive finding does not replicate in mean (exploratory -4.8730 pp, unadjusted95% [-17.3661,+7.6201]).
Exact per-seed counts in counts_public.tsv, 2048 denominator, seed order ascending.

## Mechanism and cost
Hybrid uses 756 approximate updates, 726 early and 30 late; 13 k3 and 743 k4. Five seeds with no post300 approximate updates have identical final parameter bytes between full and early adaptive; five seeds with late approximation differ. Early adaptive 12 sampled approximate-gradient diagnostics have median relative error1.5725%, max4.9604%, max block error20.8256%; fixed k4 60 sampled diagnostics median3.1509%, max19.3692%. These are repeated trajectory diagnostics, not independent observations. Low approximation error did not ensure better learning. Random controls match count but not the 13 k3 rounds; their count is derived from the paired hybrid prefix, not a standalone cheap scheduling method.

Intel Xeon Platinum 8370C, 4 workers x 1 thread, CPU quota4 cores, Python3.13.5, torch2.10.0+cpu, numpy2.3.5, uncontrolled clock, fixed within-seed order. Process CPU time includes data generation/hash, forward, VJP, stopping, clipping, optimizer; excludes zero_grad, diagnostic BP, validation, initialization, clone and checkpoint IO. Logical prefix cost attributed to both arms. CPU seconds median [range]: BP22.677[20.555,35.131], hybrid69.729[52.946,87.898], early_adapt32.298[27.394,45.366], early_fixed29.165[25.172,38.270]. No controlled speedup. Prelocked CPU-time matching uses largest BP checkpoint <= candidate budget within 1800..3600 every100, no extrapolation. OOD paired descriptive differences: early_adapt -6.6461pp (9/10), early_fixed +2.2705pp (8/10), random_early +.4883pp (7/10), random_late -5.1921pp (6/10), hybrid +5.4688pp (1/10; 9 above maximum). Incomplete matched samples and time variation prevent superiority claims.

## Separate frozen diagnostic
One-pass backward-only gain on nonlinear branch input, forward identical; parameter-side local derivative unscaled. Gains0/1 exactly match k0/native BP at all24 prior-state batches. On 12 archived BP states (3 old seeds x 4 phases), 13 gains fit to k4 on calibration batch16; independent batch16 error relative to k4 beats BP in5/12, ties6, loses1; medians .2688056 vs .3670706. 384 gradient calls, 312 candidates; zero training. All three initial states select1. Fitting to k4 is not fitting true gradient or OOD improvement; selection costs and actual speed untested. Prior-art context: Fagnou et al. ICLR2025 arXiv:2501.17086; Achille et al. ICLR2019 arXiv:1711.08856. No novelty claim.

## Audit and reproducibility
60 final weight hashes, 120 validation metrics, 126000 stop/count records, 10 data streams, 576000 regenerated ordered example draws; exact train/validation/Test overlaps0, evaluation cross-overlap0 (not semantic novelty). 84 Test checkpoints including 24 extended BP checkpoints, 168 Test metrics; 186 physical diagnostic BP calls. Physical main+extension counts: input VJP652663, parameter VJP202068, head VJP22452, full BP100548, prefix VJP68976 subset of input count. Full optimizer-trajectory replay not performed. Full archive separately stored, 342 members, 65,057,890 bytes, SHA256 99f586bd5488829059439b078cc6d2ddf3d39e01b5c3156cf852ddbd69be976d; ZIP CRC and every member manifest checked. Public compact results are derived, not the entire raw log; full archive contains raw per-step records, all final and extension weights, Test lock, analysis, diagnostics, source hashes and Japanese report. Full protocol SHA256 f3f80f0b464c547452839c457bb5a2662d50b32243e0ce548b1a51a37449174f. Full Test lock SHA256 af63c94d4a5c653dd68667f5c3e64a328facd2dcf084cd6817ae6182623c235a. Raw summary SHA256 5bf444af584147ccf60f44e128f4656efcb8afcd59458dfbd4dc728de0eb82c7. Raw audit SHA256 5d4641c6af472202a05a5d60e6eb428294abcb4e5099f77acbab30d32b4f4884.

In a new working copy use PYTHONPATH="$PWD/prior:$PWD", OMP/MKL/OPENBLAS_NUM_THREADS=1, then python early.py --lock, python early.py > train.log 2>&1; echo $? > train.exit, python analysis/audit.py. Runner references prior ZIP at original absolute path; put exact ZIP there or change path in a new copy and lock a new protocol. Different host has a new environment lock. No active training jobs, no paid GPU. Original route search unchanged. Next: low-cost one-pass branch-input gain schedule vs BP, fixed k4 and magnitude/noise-matched controls on new seeds; do not reuse this Test for selection.
