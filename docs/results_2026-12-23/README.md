# Results snapshot, 2026-12-23 — the permutation control

The three summary tables from the permutation control, committed so they can be
read without rerunning anything. `data/results/` is gitignored and machine-local;
this folder is the tracked copy. The narrative and the conclusion are in
`docs/call_quality_plan.md`, section "Plan for 2026-12-22", step 4.

Six runs on the seeded 10% subset (12,436 assemblies,
`scripts/make_subset.py --fraction 0.10 --seed 20251215`), profile `standard_95`:
segments NS and MP, seeds 20251215/16/17, the 7 segment pairs containing the
permuted segment, about 87,000 screening observations per run. Roughly 55 minutes
per run, 6h47m in total on four cores.

| File | What it is |
| :--- | :--- |
| `permutation_fpr.tsv` | Call rate per segment, seed and UFBoot threshold (70-100), over 12,436 assemblies. Named `fpr` by the CLI; see the caveat below — it is not a false-positive rate. |
| `permutation_null_quantiles.tsv` | Quantiles of `knn_overlap`, `spearman_rho` (lower tail) and `patristic_divergence` (upper tail) under the shuffle. This is the useful output, and `knn_overlap` p95 is now the production screening cut. |
| `permutation_diagnostics.tsv` | Per run: strata, movable strata, assemblies displaced, screening observations, candidates, conflicts, and whether the tip multiset survived. |
| `commands/permutation_control.sh` | The invocation, as run. Absolute paths; prefer `scripts/regenerate_results.sh --permutation`. |

The six per-assembly null tables (`permutation_null_<SEG>_seed<SEED>.tsv`, about
6.9 MB each) are deliberately not committed. Regenerate them with
`scripts/regenerate_results.sh --permutation`.

## Headline

**The permutation control does not measure a false-positive rate, and the
`fpr` column should not be read as one.** A within-stratum shuffle hands an
assembly another strain's NS or MP tip while leaving its other six segments
alone, which under the project's own definition (plan §2) *is* the discordance
the pipeline detects. The permuted assembly is a chimera by construction, so a
conflict reported on it is a correct call. The table measures sensitivity to one
fully swapped segment: 93.4% (NS) and 83.4% (MP) at UFBoot 70, falling to 76.5%
and 71.5% at full support. Read the other way, the pipeline misses roughly a
quarter of assemblies whose segment was swapped outright.

This retires the plan's expectation that the permutation would be the binding
null. The self-against-self control (2026-12-16, FPR 0 at every threshold) is the
only statistical null the project has, and §3's conclusion stands as the whole
answer: the false positives this project set out to remove are definitional, not
statistical.

What the runs do deliver is the scrambled-pairing reference distribution for the
screening metrics — the *alternative*, not the null. Against the real 10% run on
the same pairs, `knn_overlap` separates real from scrambled by five- to ninefold
at the median (real 0.302 vs scrambled 0.034 on NS pairs), while `spearman_rho`
overlaps heavily. The operating point discards that separation: `standard_95`
admitted **100.00% of scrambled observations in all six runs**, against 91.67%
(NS) and 90.07% (MP) of real ones. Screening as configured is very nearly a
pass-through, and the call rate is set by split confirmation alone.

The shuffle moved 71.0-79.1% of assemblies across 86 strata, 75 of them movable;
the 11 immovable strata hold one assembly each. Per-seed spread in the call rate
is under 2.3 points everywhere.

## What was decided from this, 2026-12-24

The screening cut now comes from this reference: `knn_overlap_threshold` is
**0.37**, the 95th percentile of the scrambled `knn_overlap` (NS 0.317, MP
0.369, taking the larger), and `spearman_rho` no longer gates candidates
(`candidate_rule: "knn_only"`). Real admission on the measured pairs falls from
~91% to ~56%, scrambled from 100% to ~95%. The plan's section 4 steps 2b and 2c
hold the measurements and the caveats.

`permutation_null_quantiles.tsv` was recomputed on 2026-12-24 from the six
per-assembly tables, because the committed version stopped at the median for
`knn_overlap` and so did not contain the percentile the cut is now set from.
The run was not repeated: the quantiles the old table did hold came back
identical in all 108 rows, and 72 upper-tail rows were added.
