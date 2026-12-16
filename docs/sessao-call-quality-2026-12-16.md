# Session: call-quality implementation — 2026-12-16

Working branch `stats/call-quality-impl`, clean, pushed. The call-quality plan's
defect fixes are implemented and measured; the work has moved on to *what counts
as a reassortant*, where the finding is that the detection baseline is a property
of the subtype-and-host stratum rather than of the calendar.

## State

- [x] Baseline frozen for rollback: tag and branch `stats/call-quality` on `main`
- [x] Seeded 10% subset sampler, 12,436 assemblies / 99,488 rows / 8 segments
- [x] Defect "segment bridging" fixed — unanalysed segments no longer join the axes
- [x] Defect "tie rule" measured — `support_mass` cannot break a two-group tie; `ambiguous` kept as default
- [x] Defect "connected-component absorption" identified, **not fixed** — 22.7% of calls report a conflict yet list every segment as backbone
- [x] Collection-date imputation from sibling segments (8 blank rows, 2 assemblies)
- [x] Target-window vs reference-window separation (`--since` / `--until`)
- [x] Self-against-self null control + positive control
- [x] Window sweep, loosened stratification
- [x] Pairwise metrics table and per-pair summary
- [x] Depth-by-breadth threshold exploration
- [x] Topological node depth (`core/depth.py`), compared against patristic divergence
- [x] Mixed-subtype samples called reassortant with reason `mixed_subtype_annotation`
- [x] Chronological floor tested and reinterpreted as a per-stratum blank
- [ ] Permutation control — the binding null for the screening metrics
- [ ] Per-stratum floor calibration (designed, not implemented)
- [ ] Clade assignment and constellation building for the chronology-first baseline
- [ ] Left-edge policy: too small a prior population must be unclassifiable, not non-reassortant
- [ ] Force-include the 225 mixed and 7 RefSeq genomes in subsets

Tests: **89 passing**. No ruff or mypy in the venv.

## Decisions

- **Reassortment is judged against a baseline, not in the absolute** (user) — every
  influenza A lineage reassorted somewhere in its history, so a raw incongruence
  call is uninformative. Chronology weighs most, because evolution moves forward.
- **Stratify by subtype × host × time window, emphasising time** (user), later
  **loosened** for the window sweep (user) — tight stratification was narrowing the
  definition needlessly.
- **RefSeq genomes are a validation panel, measured not assigned** (Claude, accepted
  implicitly) — two of the seven are documented reassortants (2009 pdmH1N1,
  2013 H7N9), so labelling them non-reassortant would assert something false.
- **Mixed-subtype samples are called reassortant with their own reason** (user chose
  "reassortant with reason" over a distinct status) — a phylogenetically confirmed
  conflict keeps `confirmed_ufboot_and_divergence` and takes precedence, so an
  annotation-derived call never passes as a measured one.
- **`ambiguous` stays the default backbone tie rule** — `support_mass` resolved 1,105
  of 3,117 ties and every resolution awarded a single-segment backbone in a
  three-way mutual conflict, which is not a backbone in any useful sense.
- **The chronological floor is a blank, not a label set** (user) — "the floor should
  be considered our 0". Claude's first framing as a false-positive rate was wrong.

## Formulations to preserve

> Every influenza lineage was reassortant somewhere in their evolutionary history,
> therefore it's of no surprise the high number of calls. We need to set a baseline
> of what we consider reassortant in regards to classification.

> The floor should be considered our 0, because the further back you look the more
> topological inconsistencies you will find.

On the mixed-subtype annotation: the marker sits on all six internal segments while
HA and NA carry the typed subtype, because the subtype *is* HA and NA whereas the
internal segments could not be attributed to either virus present. That is a
co-infection — the precondition for reassortment, not the event. A deposited
8-segment genome from a mixed sample may combine segments of two co-infecting
viruses at the record level, which is why the reason field must stay separable.

## Key measurements

| finding | number |
| :--- | :--- |
| Segment-bridging defect | 100% of 6,149 baseline calls had an empty discordant set; after fix 4,753 name segments, **0 assemblies changed status** |
| Call rate scales with pairs tested | same 11,431 assemblies: 47.0% at 3 segments (3 pairs), **78.1%** at 8 segments (28 pairs) |
| Self-against-self null | **0 conflicts** at every threshold, MP and NS; positive control passes |
| Depth vs breadth | Spearman **−0.562**; median depth 1.518 (breadth 1) → 0.027 (breadth 100–499) |
| Narrow+deep filter | reassortant calls 8,923 (78.1%) → **2,775 (24.3%)** |
| Node depth vs patristic | agreement **0.398**; vs breadth **−0.389** against **−0.562**; surface–polymerase enrichment **1.33× vs 1.31×** (a tie) |
| Mixed-subtype rule | 8,923 → 8,924 reassortant, one assembly moved; of 18 in window, 17 already confirmed, 1 on annotation |
| Mixed vs background | conflict set 8 vs 38; patristic 0.259 vs 0.081; mrca fraction 0.102 vs 0.027; narrow+deep 31.5% vs 19.2% |

### The floor result, which redirected the work

Taking pre-2009 as negatives gives a 97.4% apparent false-positive rate (979 of
1,005 called reassortant, **none** called non-reassortant). That is not a method
failure — the floor is not a label set. But the gradient is **not chronological
either**: it is population composition. Pre-2009 is rich in diverse avian subtypes
(H3N8, H4N6, H6N2, H10N7, H11N9); post-2009 is H3N2-human heavy, and cross-lineage
distance is what drives the signal.

Holding subtype and host constant, at breadth ≤5 and depth ≥0.5:

| stratum | n pre | n post | floor % | post % | excess |
| :--- | ---: | ---: | ---: | ---: | ---: |
| H3N2 / human | 274 | 4,550 | **0.4%** | 0.4% | −0.0 pp |
| H1N1 / human | 111 | 3,072 | 7.2% | 6.2% | −1.0 pp |
| H1N1 / swine | 63 | 327 | 57.1% | 66.4% | **+9.2 pp** |
| H3N2 / swine | 33 | 264 | 75.8% | 66.7% | −9.1 pp |

The floor reads ~zero in human H3N2 and 57–76% in swine — biologically right, since
swine are the mixing vessel. Three of four strata show ~zero excess; **swine H1N1
stands out at +9.2 pp**, which is where post-2009 reassortment is documented
(pdmH1N1 descendants, continuing triple-reassortants). Limits: only 4 strata have
≥30 assemblies either side of 2009 in the 10% subset, floors rest on 33–274
genomes, and this is a single threshold.

## Open

- Per-stratum floor calibration: how to treat a stratum with too few pre-2009
  genomes to estimate a blank at all [?? user]
- Whether intra-subtype reassortment, which is shallow and narrow, needs a
  different threshold from cross-lineage reassortment — the global narrow+deep
  filter discards exactly that quadrant [?? user]
- Whether the connected-component absorption defect is worth fixing before the
  baseline work lands [?? user]
- Depth measure to adopt: node depth is the better-behaved axis but showed no
  accuracy gain [?? user]

## Artefacts and files

Committed, on `stats/call-quality-impl`:

- `docs/call_quality_plan.md` — the running plan, with decisions and null-control results
- `src/reassortment_detector/core/depth.py` — Euler tour + sparse-table LCA, node depth
- `src/reassortment_detector/core/controls.py` — self-against-self null
- `src/reassortment_detector/core/windows.py` — target vs reference windows
- `scripts/make_subset.py`, `compare_calls.py`, `window_sweep.py`, `pair_summary.py`,
  `threshold_grid.py`, `compare_depth_measures.py`

Not committed — scratchpad, lost on cleanup
(`/tmp/claude-1000/s/981182687788/scratchpad/`): `out_baseline/`, `out_fixed/`,
`out_support_mass/`, `out_control/`, `out_control_ns/`, `out_all8/`, `out_mixed/`,
`out_allyears/`, `sweep/`, `depth_cmp_full.tsv`. All are regenerable from the
commands in the README.

## Next step

1. Implement per-stratum floor calibration: estimate each subtype × host stratum's
   pre-2009 blank, then report calls as excess over that floor rather than as raw
   incongruence.
2. Build the permutation control (shuffle assembly→tip mapping within a segment),
   the only null that can constrain the screening metrics.

## How to resume

> Continuing the reassortment_detector call-quality work on branch
> `stats/call-quality-impl` — read `docs/sessao-call-quality-2026-12-16.md` and
> `docs/call_quality_plan.md`. Next up is per-stratum floor calibration.
