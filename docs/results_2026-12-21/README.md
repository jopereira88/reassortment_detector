# Results snapshot, 2026-12-21

Compact result tables from the call-quality work, committed so they can be read
without rerunning anything. `data/results/` is gitignored and machine-local; this
folder is the tracked copy. The narrative, caveats and the plan for the next
session are in `docs/call_quality_plan.md` (sections "Year windows, density, and
rarefaction" and "Plan for 2026-12-22").

All runs use the seeded 10% subset (12,436 assemblies,
`scripts/make_subset.py --fraction 0.10 --seed 20251215`) and profile
`standard_95`. Tables were produced on the corrected baseline, i.e. a pipeline
run made after the mixed-subtype commit `7d06c4a`; an earlier run predated it and
is not included.

| File | What it is |
| :--- | :--- |
| `out_allyears_reassortment_calls.tsv` | Per-assembly calls, all years, eight segments. 9,908 Reassortant, 1,948 Candidate, 580 Non-Reassortant. |
| `stratum_floor.tsv` | Per-stratum pre-2009 floor, post-2009 rate and excess with Wilson and Newcombe intervals, on `patristic_divergence`. Downgraded: see the plan. |
| `stratum_floor_mrca.tsv` | The same on the topological depth axis, at quantile-matched cuts. |
| `year_window_screen.tsv` | Call rate by HA subtype over six five-year windows, absolute cut (breadth <=5, depth >=0.5). |
| `year_window_screen_relative.tsv` | The same on density-relative cuts (relative breadth <=0.1932, relative depth >=7.7622). |
| `rarefaction/rarefaction_summary.tsv` | Call rate per window at matched n = 240, all subtypes, mean and range over 3 seeds. |
| `rarefaction/rarefaction_by_draw.tsv` | The same per draw, with the density signature (median breadth and depth). |
| `rarefaction/manifest.tsv` | The 15 draws. |
| `commands/` | The exact invocations, with absolute paths for the machine that ran them. |

## Headline

At matched sample size the recent decline in call rate is mostly sampling
density, not clonality: 2020-2024 recovers from 9.5% to 33.9% under the absolute
cut, and is flat with 2015-2019 (about 32-33%) under the relative cuts. A
2010-2014 peak persists under both cuts. No recall or false-positive measurement
exists yet.

## Not included

- The H3-only rarefaction (n = 110 per draw) was still running when this was
  committed. Its results will appear in `data/results/rarefaction_H3/`.
- Large per-run tables: `pairwise_metrics.tsv` per run (about 35 MB each),
  `relative_metrics.tsv` (10 MB) and `depth_cmp_full.tsv` (9 MB). Each
  regenerates from `commands/`.
