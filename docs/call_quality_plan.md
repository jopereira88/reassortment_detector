# Call-quality plan — `stats/call-quality`

Working plan for evaluating and replacing the statistics behind reassortment
calls. Branched from `main` at the performance commit, so every number in this
document is measured against a pipeline whose results are unchanged from the
original implementation.

**Scope boundary.** `main` holds performance work that is result-preserving by
construction. This branch deliberately *changes results*. Nothing here merges to
`main` without a side-by-side comparison on the same input and an explicit
decision recorded in §7.

---

## 0. Why this branch exists

On a 10% assembly subset (12,435 assemblies, segments MP/NS/NP, `standard_95`):

| Outcome | Count | Share |
| :--- | ---: | ---: |
| Reassortant (High Confidence) | 6,310 | 50.7% |
| Candidate / Inconclusive | 4,658 | 37.5% |
| Non-Reassortant | 1,467 | 11.8% |

Dual-metric screening flagged **12,431 of 12,435** assemblies (99.97%), so the
screening stage currently excludes nothing and the pipeline is effectively
bootstrap-conflict-only.

The cause is reproducible with no biology in it. Two segments with **identical
topology and zero reassortment**, differing only in that segment J's assemblies
were clustered onto shared centroids:

| centroid block size | mean k-NN overlap | mean Spearman rho | flagged |
| ---: | ---: | ---: | ---: |
| 1 | 1.000 | 1.000 | 0% |
| 10 | 0.351 | 0.999 | 97% |
| 50 | 0.192 | 0.986 | 100% |
| 100 | 0.098 | 0.949 | 100% |

`compute_knn_overlap` builds tie-inclusive neighbourhoods in **assembly** space.
When *b* assemblies share a centroid, each neighbourhood swells to at least
*b* − 1 members at distance 0; the two segments' tie groups hold different
assemblies, so the Jaccard index tends to *k*/*b*. The largest tip-profile in
this dataset holds **5,443 assemblies**, giving overlaps near 0.002 for
perfectly congruent input. The metric measures co-clustering, not clade shift,
and it is applied to data that `GEMINI.md` defines as pre-clustered at >99%
identity.

---

## 1. Ground rules

1. **Every statistic change is opt-in behind config**, defaulting to current
   behaviour, until §7 decides otherwise. A run must be reproducible from its
   config alone.
2. **No change lands without a control run** (§2) showing its effect on the
   false-positive rate, not only on the call counts.
3. **Reference implementations stay.** `tests/test_equivalence.py` pins the
   performance work to per-assembly references; new statistics get their own
   tests rather than edits to those.
4. **Experiments run on the 10% assembly subset** unless a step states
   otherwise. Full-dataset runs need explicit approval and a stated cost.
5. Each step below lands as its own commit, with its measured effect in the
   commit message.

---

## 2. Step 1 — Null control (do this first)

Nothing else can be judged without an error rate. No new statistics yet.

**Self-against-self control.** Split one segment's 1,000 bootstrap replicates
into two halves and run the existing pipeline treating those halves as two
segments. Both halves describe the same evolutionary history on the same
alignment, so **every conflict reported is a false positive by construction**.

- Implement as a `--control-segment SEGMENT` CLI mode that synthesises two
  pseudo-segments from one `.ufboot` file and reuses the normal code path, so
  the control exercises the production statistics, not a reimplementation.
- Report: false-positive rate per assembly and per segment pair, the
  distribution of `ufboot_support` among false positives, and the
  `conflict_set_size` distribution.
- Deliverable: the UFBoot support threshold at which the empirical FPR drops
  below 1% and below 0.1%, per stringency profile.

**Permutation control (secondary).** Shuffle the assembly→tip mapping within one
segment, keeping the tip multiset fixed, and rerun. This breaks the true
pairing while preserving tree shape and cluster-size structure, giving a null
for the screening metrics specifically.

**Exit criterion.** A table of empirical FPR versus threshold for both controls.
Everything after this step is measured against it.

---

## 3. Step 2 — Screening metrics

The screening stage is meant to be a cheap filter that precedes bootstrap
confirmation. Today it admits 99.97% of assemblies.

**2a. Neighbourhoods over distinct tips.** Take the *k* nearest distinct
centroids per segment and compare those sets through the assembly→tip map.
Co-clustered assemblies at distance 0 contribute once, not *b* times. This
matches the stated intent ("local clade shifts") and is the change most likely
to fix call quality on its own.

**2b. Re-evaluate the combination rule.** `is_candidate = knn_flagged OR
spearman_flagged` is maximally permissive. With 2a in place, measure the
flag rate and FPR for OR, AND, and a combined score, and pick on evidence.

**2c. Calibrate thresholds from the data** rather than fixed 0.50/0.80 — e.g.
a quantile of the permutation null from §2.

**Measurements.** For each variant: flag rate, FPR from both controls, and
agreement with the final bootstrap-confirmed call set (a good filter should
retain confirmed calls while shedding the rest).

---

## 4. Step 3 — The support statistic

`evaluate_segment_pair_splits` reports `min(freq_i, freq_j)` — the minimum of
two *marginal* split frequencies — as `ufboot_support`. `GEMINI.md` §5.3
specifies "the fraction of bootstrap tree pairs exhibiting incompatible splits",
which is a different quantity. The minimum is an upper bound on the joint: 96%
and 98% yields 96 (passes at `standard_95`) where the independent-pairs estimate
is 0.96 × 0.98 = 94.1 (fails). The current statistic is therefore
anti-conservative at exactly the threshold margin.

Variants to implement and compare, all on the same encoded forests:

| Variant | Definition | Note |
| :--- | :--- | :--- |
| `min_marginal` | `min(freq_i, freq_j)` | current behaviour, the baseline |
| `product` | `freq_i x freq_j` | point estimate under independence |
| `paired` | fraction of replicate pairs *(r_i, r_j)* that actually conflict | matches the documented design; needs per-replicate split sets, which the postorder encoding already yields |
| `paired_matched` | as `paired`, pairing replicate *r* of each segment | only valid if IQ-TREE replicate *r* is comparable across segments; **verify before using** |

`paired` is the principled choice and is affordable: `iter_replicate_splits`
already produces per-replicate split sets, so the pair fraction can be
accumulated without materialising them all.

**Decide and record** which statistic the threshold profiles (99/95/90) refer
to, since their meaning changes with the statistic.

---

## 5. Step 4 — What a call is about

**4a. Conflict-set size must affect the status.** `conflict_set_size` is
computed and reported but unused in classification. A minimal conflict set
covering a 5,443-assembly tie group is clade-level incongruence, not evidence
that one assembly reassorted. Add a category (e.g. `Clade-level incongruence`)
and a size gate, chosen from the control distributions in §2.

**4b. Multiple testing.** 28 segment pairs × 124,355 assemblies is on the order
of 3.5 million tests. Convert the control-derived null into per-call q-values
and report an FDR-controlled call set alongside the raw one.

**4c. Graded confidence with provenance.** Replace the three-way label with a
score plus the evidence that produced it: which segment pair, which splits,
their frequencies, and the conflict set. A call should be auditable without
rerunning the pipeline.

**4d. Divergence floor.** `min_patristic_divergence = 0.015` is a single global
value compared against a median over tie-inflated neighbourhoods, in raw
substitutions per site, across segments with different evolutionary rates. The
observed median was 0.81 — 54x the floor — so it never binds. Normalise per
segment (tree diameter or median pairwise distance) or set it per segment pair
from that pair's empirical distribution.

**4e. Temporal plausibility.** `collection_date` is carried through to the report
but never used. A putative parent clade that postdates the reassortant is a
cheap and strong false-positive filter. Add it as an annotation first, a filter
only once §2 quantifies what it removes.

**4f. A concordant segment still bridges a conflict** *(found 2026-12-16, while
measuring 5a)*. Defect 5a was the *unanalysed* case of a general property: the
concordance partition takes **connected components**, so any segment concordant
with both parties to a conflict merges them into one group. Fixing 5a removes
the all-zeros bridge but not this one.

Measured on the 10% subset after 5a, among 6,149 high-confidence reassortants
with MP/NS/NP analysed:

| confirmed pairs | concordance groups | count | share | discordant set |
| ---: | :--- | ---: | ---: | :--- |
| 3 | `MP;NP;NS` | 2,527 | 41.1% | all three (ambiguous tie) |
| 2 | one segment isolated | 2,226 | 36.2% | the isolated segment |
| 1 | `MP,NP,NS` | 1,396 | 22.7% | **empty** |

The 1,396 are self-contradictory as reported: status `Reassortant (High
Confidence)`, one confirmed conflicting pair, and yet `backbone_segments` lists
every analysed segment while `discordant_segments` is empty. With three
segments and one conflicting pair, the third is concordant with both and joins
them, so a single component absorbs a confirmed conflict.

So only 36.2% of reassortant calls currently name a single implicated segment.
Connected components are the wrong primitive for "which segment moved": a
conflicting *pair* is the evidence, and the partition should not be able to
discard it. Options: report the conflicting pairs directly as the call's
evidence (§4c), or partition by something that cannot absorb an edge, such as
the components of the *conflict* graph rather than the concordance graph.
Decide alongside §4a, since both concern what a call is about; note that with
K = 3 analysed segments the three cases above exhaust the possibilities, so the
shares will differ once more segments carry trees.

---

## 6. Step 5 — Defects to fix regardless of methodology

These are bugs or omissions, not statistical choices, and are not gated on §7.

**5a. Unanalysed segments bridge the concordance graph.**
`build_assembly_conflict_matrix` keys the K×K matrix on `assembly_to_tips`, so a
segment present in metadata but lacking a tree enters as all-zeros, i.e.
concordant with everything, reconnecting genuinely conflicting segments into one
component. Observed directly: assemblies reported as `Reassortant (High
Confidence)` with an empty `discordant_segments` field and all eight segments in
a single concordance group. Restrict the matrix to analysed segments and report
the remainder as not analysed.

*Decided (2026-12-16):* matrix axes are restricted to segments with loaded
trees, passed in from the CLI. The calls table gains `analysed_segments` and
`unanalysed_segments` alongside the existing `mapped_segments`, which keeps its
meaning of every segment in the metadata.

A consequence needing its own label: once unanalysed segments are excluded, an
assembly may retain fewer than two analysed segments, leaving no pair to
compare. Reporting those as `Non-Reassortant` would assert an absence of
reassortment that was never measured, so they take a fourth status,
**`Not Analysed`**, with reason `insufficient_analysed_segments`. Consumers
counting three statuses must be updated.

**5b. Backbone tie rule.** When the two largest concordant groups tie, backbone
is empty and every conflicting segment is labelled discordant. On the subset this
fired for 2,323 assemblies. Decide whether to break the tie (by support mass, for
instance) or to report the partition as explicitly ambiguous.

*Decided (2026-12-16):* both, behind `phylogeny.backbone_tie_rule`, defaulting
to `ambiguous` per ground rule 1. The unresolved case is now marked by a
`partition_ambiguous` column rather than left implicit in an empty backbone.

A limit found while implementing `support_mass`: with exactly **two** groups the
rule cannot fire, because both groups share the same set of cross-group pairs
and so carry identical external conflict mass by construction. It can only
separate tied groups when there are three or more. A two-segment conflict, and
any clean 2-vs-2 split, therefore stays ambiguous under either rule — the
symmetry is in the data, not in the tie-breaker.

*Measured (2026-12-16, 10% subset, MP/NS/NP analysed).* `support_mass` against
the `ambiguous` default: no status moved; 1,105 of 3,117 ambiguous partitions
(35.4%) were resolved, leaving 2,012. Every resolution took the same shape —
a **three-way mutual conflict** awarded a *single-segment* backbone, with the
other two called discordant:

| backbone chosen | discordant | count |
| :--- | :--- | ---: |
| MP | NP,NS | 235 |
| NP | MP,NS | 278 |
| NS | MP,NP | 592 |

This argues against ever promoting `support_mass` to the default. Where all
three analysed segments mutually conflict, no segment is a backbone in any
meaningful sense; the rule manufactures one from a margin in bootstrap support
and thereby asserts that two of three segments reassorted. That is the kind of
unsupported confidence this branch exists to remove, so the rule stays opt-in
and is better read as a diagnostic than as a call. The 2,012 left unresolved
are two-group ties, which it cannot touch, plus three-group ties whose masses
are numerically equal.

**5c. Consensus/replicate mismatch.** Distances come from a `.contree` collapsed
at the profile threshold, while splits come from uncollapsed `.ufboot`
replicates. Defensible, but it should be a documented decision rather than an
accident.

---

## 7. Decision gate

Before anything merges to `main`:

1. Side-by-side run of `main` versus this branch on the same subset, with both
   call sets diffed, not just counted.
2. The control table from §2 for both.
3. A written statement of which statistic each stringency profile now denotes.
4. A migration note for anyone who has already produced results with `main`,
   since calls will move.

---

## 8. Running order

| # | Step | Gate |
| :--- | :--- | :--- |
| 1 | §6 defect fixes (5a, 5b) | none — merge to `main` |
| 2 | §2 null controls | none — measurement only |
| 3 | §3 screening metrics | needs §2 |
| 4 | §4 support statistic | needs §2 |
| 5 | §5 call semantics | needs §2, §4 |
| 6 | §7 decision gate | needs all |

§6 first because those are defects whose presence corrupts the control
measurements themselves.

---

## Appendix — reproducing the figures in §0

The 10% subset is an assembly-level sample (every sampled assembly keeps all of
its segments), seeded for reproducibility; the metadata must then be restricted
to the segments being analysed, or §6/5a corrupts the partition. The congruent
clustering demonstration builds two distance matrices of identical topology and
varies only the centroid block size, calling `compute_knn_overlap` and
`compute_spearman_correlations` directly.

Scripts for both belong in `scripts/` on this branch (step 1 of §8), so the
figures can be regenerated rather than trusted.

*Added (2026-12-16):*

- `scripts/make_subset.py` — seeded assembly-level subset. The §6 runs used
  `--fraction 0.10 --seed 20251215`, giving 12,436 assemblies over all eight
  segments. Segment restriction is now a separate `--segments` option rather
  than a requirement, since 5a no longer corrupts the partition.
- `scripts/compare_calls.py` — per-assembly diff of two `reassortment_calls.tsv`
  files, reporting status transitions rather than totals alone, as §7 requires.
