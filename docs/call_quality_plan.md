# Call-quality plan — `stats/call-quality`

Working plan for evaluating and replacing the statistics behind reassortment
calls. Branched from `main` at the performance commit, so every number in this
document is measured against a pipeline whose results are unchanged from the
original implementation.

**Scope boundary.** `main` holds performance work that is result-preserving by
construction. This branch deliberately *changes results*. Nothing here merges to
`main` without a side-by-side comparison on the same input and an explicit
decision recorded in §8.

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
   behaviour, until §8 decides otherwise. A run must be reproducible from its
   config alone.
2. **No change lands without a control run** (§3) showing its effect on the
   false-positive rate, not only on the call counts.
3. **Reference implementations stay.** `tests/test_equivalence.py` pins the
   performance work to per-assembly references; new statistics get their own
   tests rather than edits to those.
4. **Experiments run on the 10% assembly subset** unless a step states
   otherwise. Full-dataset runs need explicit approval and a stated cost.
5. Each step below lands as its own commit, with its measured effect in the
   commit message.

---

## 2. Step 0 — What counts as a reassortant

*Added 2026-12-16, and it precedes everything below.*

**Every influenza A lineage is reassortant somewhere in its history.** The
pandemic lineages of 1957, 1968 and 2009 are reassortment events, and every
descendant inherits that discordance. A method that asks "do this genome's
segment trees disagree anywhere in their shared history?" therefore answers
*yes* for almost every influenza A genome, and the observed call rate is not a
surprise — it is the correct answer to the wrong question.

### 2.1 Why no statistic in §4–§6 can fix this

Measured on the 10% subset, among the 6,149 high-confidence reassortants:

| statistic | median | p05 | p95 |
| :--- | ---: | ---: | ---: |
| `max_ufboot_support` | 100.0 | 97.9 | 100.0 |
| `max_patristic_divergence` | 0.169 | 0.032 | 1.295 |

89.7% of calls sit at exactly 100% bootstrap support, and 27.9% carry a
cross-segment divergence above 0.5 substitutions per site. The conflicts are
neither marginal nor noisy: they are real, deep, and the bootstrap is certain
about them. Raising the profile from `standard_95` to `strict_99` removes only
7.6% of calls.

So the support statistic is not the binding constraint. Bootstrap support
measures *how certain we are that two trees differ*, never *when they
diverged*; §5's variants (`min_marginal`, `product`, `paired`) recalibrate
confidence and will all pass a split that sits at 100%. **The missing axis is
depth, not confidence**, and no step in the original plan supplied it.

### 2.2 The classification baseline

*Decided 2026-12-16.* A call is about a **constellation that is new at the time
it appears**, judged against a reference population defined by **time**, with subtype and
host reported alongside rather than used to partition it (revised below).

Chronology is primary because reassortment is directional: a genome can only
draw segments from lineages that already exist. Novelty must therefore be
judged against the **past**, never against the whole dataset. This is the
difference between a causal comparison and a symmetric one, and it is what
makes the claim falsifiable.

Definitions, for an assembly *X* with collection date *t*:

1. **Clade assignment.** For each segment *s*, cut the segment tree at a stated
   support and divergence threshold and assign every tip to a clade
   *C_s*. The thresholds are configuration, recorded with every run.
2. **Constellation.** *K(X)* is the tuple of *C_s* over the analysed segments.
   This is the genotype the metadata lacks: its `genotype` column holds only
   the HA/NA subtype, which says nothing about the internal genes.
3. **Reference population.** *R(X)* = assemblies with `collection_date`
   **strictly before** *t*, optionally bounded to a lookback window *W*.
   Subtype and host are recorded and reported, **not** used to partition the
   reference population.

   *Revised 2026-12-16 (loosened).* The original definition made subtype and
   host hard keys. Measured against the data, that narrows the definition for
   no gain: in the 2009-onward window there are 1,667 distinct subtype x host
   strata and **1,373 of them (82%) hold fewer than 10 assemblies**, while
   H3N2/human and H1N1/human alone hold 67% of the data. Hard stratification
   would therefore leave most non-seasonal genomes with no usable reference
   population and render them unclassifiable — the very genomes most likely to
   carry a real reassortment.

   Worse, it builds in a contradiction: a reassortant frequently *changes* its
   subtype, since HA and NA are themselves segments. Keying the reference
   population on subtype asks whether a genome is novel among genomes that
   already share its defining trait, which suppresses exactly the events of
   interest. The same applies to host for any cross-species reassortment.

   Chronology stays primary and does the work on its own. Subtype and host
   become annotations on the call, and donor search runs across all subtypes
   and hosts.
4. **Call.** *X* is a reassortment **event** iff *K(X)* occurs in no member of
   *R(X)*. If *K(X)* has prior occurrence, *X* **inherited** it and is not an
   independent event. If *R(X)* is smaller than *n_min*, *X* is
   **unclassifiable** — it has no past to be new against.

Point 4 dissolves §6/4b's multiple-testing problem rather than correcting it:
the unit of inference becomes the dated event, not the assembly, and the
~3.5 million per-assembly tests were never independent to begin with.

### 2.3 Threats to validity, to be measured not assumed

- **Sampling bias becomes causal.** "Not seen before" conflates *did not exist*
  with *was not sequenced*. Early sampling is sparse (the table spans 1902 to
  2026), so a constellation can look new purely because its predecessor was
  never collected. This is the principal threat and §3's controls must
  quantify it before any novelty claim is published.
- **Host and subtype are annotations, not keys.** Restricting *R(X)* by host
  would make a swine-to-human reassortant look new in humans although its
  constellation already existed in swine, so every host jump would read as a
  reassortment. Restricting by subtype is worse still, since a reassortant
  often changes subtype. Both are reported, and donor search spans all hosts
  and subtypes.
- **The left edge must not default to non-reassortant.** The earliest genomes in
  any stratum have no prior population. They are unclassifiable, and recording
  them as `Non-Reassortant` would repeat the error of asserting an absence that
  was never measured.
- **Reservoirs versus window width.** Avian reservoirs reintroduce long-absent
  segments, so a short *W* will call re-emergence novel. Default to all prior
  history and treat a rolling window as a sensitivity analysis.

### 2.4 Validation panel

The dataset carries 7 RefSeq assemblies (`GCF_` prefix, `NC_` accessions,
complete 8-segment genomes), the only genomes here with external ground truth.
They are a **validation panel, not an assumption**: their status is measured
and compared against the literature, never assigned. Under §2.2, the 2009
pandemic H1N1 (`GCF_001343785.1`) and the 2013 H7N9 (`GCF_000928555.1`) should
appear as novel constellations at their collection dates, while A/PR/8/1934
(`GCF_000865725.1`) and the Gs/GD H5N1 progenitor (`GCF_000864105.1`) should
not. A run that disagrees is reporting an error, and that is the point of
keeping them measured.

Sampling drops them: none of the 7 fell into the 10% subset, so they must be
force-included.

### 2.5 Parameters still to calibrate

| parameter | meaning | default to start from |
| :--- | :--- | :--- |
| clade support cut | min support to define a clade boundary | profile threshold |
| clade radius | max patristic radius within a clade | from §3's null |
| *W* | lookback window | all prior history |
| *n_min* | smallest usable reference population | to be set from §3 |

None of these can be fixed by preference; each needs the §3 controls.

---

## 3. Step 1 — Null control (do this first)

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

### Result: the split statistic is specific (measured 2026-12-16)

`--control-segment SEGMENT --since 2009`, 10% subset, 1,000 replicates split
into two interleaved halves of 500, screening bypassed:

| segment | assemblies | unit classes | supported splits (A / B) | conflicts | FPR at every threshold 70–100 |
| :--- | ---: | ---: | :--- | ---: | ---: |
| MP | 11,431 | 34 (2024 window) | 39 / 39 | 0 | 0.0000% |
| NS | 11,431 | 1,373 | 1,293 / 1,291 | 0 | 0.0000% |

NS is the informative one: 1,373 unit classes and ~1,292 supported splits per
half. The two halves disagree on *how many* splits clear the threshold
(1,293 versus 1,291), which establishes that they are independent estimates
rather than identical copies — the control carries real variance — and yet not
one incompatible split pair arose.

**Bootstrap resampling alone does not fabricate conflicts.** The split
statistic is specific, and the observed call rate is therefore not a
statistical artefact: it is genuine topological incongruence, which agrees
with §2.1's finding that 89.7% of calls sit at exactly 100% support. The false
positives this project set out to remove are **definitional, not
statistical**.

This also retires §3's stated deliverable. The threshold at which the
empirical FPR falls below 1% and 0.1% is *every* threshold, so no UFBoot
cutoff can be calibrated from this control, and §5's choice of support
statistic cannot be decided by it either.

**Validate the control before trusting a zero.** A null returning zero is
indistinguishable from a control that measures nothing. Two checks are
therefore part of the control, not optional extras:

1. A **positive control** in `tests/test_controls.py` arranges the halves to
   hold incompatible topologies at full support and requires the control to
   report them.
2. The per-pair debug line records unit classes and supported-split counts, so
   an early exit on an empty split set is visible rather than silent.

**Limits.** Both halves share the source consensus tree and therefore an
identical tip-to-unit mapping, which collapses assemblies onto distinct
centroids (3,169 assemblies to 34 classes for MP in the 2024 window). This
control thus tests only whether bootstrap noise alone invents incompatible
splits; it does not test two segments with genuinely different tip structures,
which is the real case. It also cannot test screening at all — identical
consensus trees give identical distances, so screening would admit nothing.
The permutation control remains necessary and is now the binding one.

**Retracted 2026-12-23.** The permutation control was run (§10.5 step 4) and
is not a null for the false-positive rate: a within-stratum shuffle gives an
assembly another strain's tip, which under §2's definition *is* the
discordance being detected, so its 72-94% call rate measures sensitivity, not
specificity. No threshold repairs this, because the control constructs the
condition rather than withholding it. The self-against-self control above is
therefore the only statistical null this project has, and its zero stands as
the whole answer. What the permutation does give is the scrambled-pairing
reference distribution for the screening metrics, recorded in §10.5 step 4.

---

## 4. Step 2 — Screening metrics

The screening stage is meant to be a cheap filter that precedes bootstrap
confirmation. Today it admits 99.97% of assemblies.

**2a. Neighbourhoods over distinct tips.** Take the *k* nearest distinct
centroids per segment and compare those sets through the assembly→tip map.
Co-clustered assemblies at distance 0 contribute once, not *b* times. This
matches the stated intent ("local clade shifts") and is the change most likely
to fix call quality on its own.

**2b. Re-evaluate the combination rule — decided 2026-12-24.** `is_candidate =
knn_flagged OR spearman_flagged` was maximally permissive, and the measurement
this step asked for shows why: with the disjunction in place, lowering the k-NN
cut to the measured p95 moves real admission only from 91.67% to 85.61% (NS)
and 90.07% to 86.77% (MP), because `spearman_rho < 0.80` admits nearly every
observation on its own. The rule is now `knn_only` — `knn_overlap` alone
selects candidates. `spearman_rho` and `spearman_flagged` are still computed
and reported, but no longer gate anything: under the scrambled reference it
does not separate real from scrambled pairings (medians 0.686 vs 0.544). The
conjunction was measured and rejected: it costs sensitivity on the constructed
chimeras (88.53% on MP) for no reference gain.

**2c. Calibrate thresholds from the data — decided 2026-12-24.**
`knn_overlap_threshold` is now **0.37**, the 95th percentile of `knn_overlap`
under the within-stratum permutation control (§10.5 step 4), taken as the
larger of the two measured segments so that at least 95% of constructed
chimeras are admitted on both:

| | NS | MP |
| :--- | ---: | ---: |
| p95 per seed | 0.306 / 0.321 / 0.323 | 0.372 / 0.365 / 0.369 |
| mean | 0.317 | 0.369 |

The quantile is read from `docs/results_2026-12-23/permutation_null_quantiles.tsv`;
the upper quantiles of the lower-tail metrics were added to
`permutation_null_quantiles` on 2026-12-24 for exactly this reason, and the
table was recomputed from the six per-assembly tables (its 108 pre-existing
rows reproduced identically, which re-validates the run).

**Effect of 2b and 2c together**, on the 7 pairs of each measured segment:

| rule | real (NS / MP) | scrambled |
| :--- | ---: | ---: |
| `knn<0.50 OR rho<0.80` (until 2026-12-24) | 91.67% / 90.07% | 100.00% |
| `knn<0.37` (now) | ~57% / 56.38% | 95.25% / 94.79% |

**Agreement with the confirmed call set**, which this step's own measurements
clause asks for, replayed over the 10% run's 347,910 observations on all 21
pairs (the new rule is a strict subset of the old, so every new candidate was
already split-confirmed and the comparison is well defined):

| | old rule | new rule |
| :--- | ---: | ---: |
| candidates | 322,680 (92.75%) | 188,666 (54.23%) |
| supported conflicts retained | 155,645 | 115,167 (**73.99%**) |

So the cut sheds 38.5 points of screening volume and, with it, **26% of the
bootstrap-confirmed conflicts**. A good filter should shed the rest and retain
these, and this one does not fully: the measured reference buys a defensible
cut at the cost of a quarter of the confirmed calls. Whether those are the
definitional false positives of §3 or real events is not settled here, and
settling it is what step 2's remaining measurements are for.

Two caveats this does not settle. The reference comes from NS and MP only,
so a single cut on the other 19 pairs generalises by assumption. And the
scrambled distribution is the *alternative*: the cut controls a false-negative
rate on constructed chimeras, not a false-positive rate — there is still no
measured FPR to trade it against (§3).

Reproducibility: every result table committed before 2026-12-24 was generated
under the disjunction with 0.50, so regenerating one needs
`candidate_rule: "knn_or_spearman"` and `knn_overlap_threshold: 0.50`.

**Measurements.** For each variant: flag rate, FPR from both controls, and
agreement with the final bootstrap-confirmed call set (a good filter should
retain confirmed calls while shedding the rest).

---

## 5. Step 3 — The support statistic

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

## 6. Step 4 — What a call is about

**4a. Conflict-set size must affect the status.** `conflict_set_size` is
computed and reported but unused in classification. A minimal conflict set
covering a 5,443-assembly tie group is clade-level incongruence, not evidence
that one assembly reassorted. Add a category (e.g. `Clade-level incongruence`)
and a size gate, chosen from the control distributions in §3.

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
only once §3 quantifies what it removes.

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

## 7. Step 5 — Defects to fix regardless of methodology

These are bugs or omissions, not statistical choices, and are not gated on §8.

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

## 8. Decision gate

Before anything merges to `main`:

1. Side-by-side run of `main` versus this branch on the same subset, with both
   call sets diffed, not just counted.
2. The control table from §3 for both.
3. A written statement of which statistic each stringency profile now denotes.
4. A migration note for anyone who has already produced results with `main`,
   since calls will move.

---

## 9. Running order

| # | Step | Gate | Status |
| :--- | :--- | :--- | :--- |
| 1 | §7 defect fixes (5a, 5b) | none — merge to `main` | done 2026-12-16 |
| 2 | §2 classification baseline | none — definition only | decided 2026-12-16 |
| 3 | §3 null controls | needs §2 | **both done**: self-against-self 2026-12-16 (FPR 0 at every threshold); permutation 2026-12-23, and §10.5 step 4 records why it is not an FPR control |
| 4 | §2 clade assignment and constellations | needs §2, §3 | redirected — see §10 |
| 5 | §4 screening metrics | needs §3 | |
| 6 | §5 support statistic | needs §3 | |
| 7 | §6 call semantics | needs §3, §5 | |
| 8 | §8 decision gate | needs all | |

§7 first because those are defects whose presence corrupts the control
measurements themselves.

§2 now precedes the controls, because an error rate is only interpretable once
the target is defined: measuring the false-positive rate for "any discordance
anywhere" measures the wrong quantity, however carefully. Steps 5–7 are
retained but demoted — §2.1 shows they cannot fix the call rate on their own,
so they are calibration of a method whose target §2 supplies.

## 10. Forward plan (set 2026-12-16)

The baseline work was redirected by one measurement, recorded in §10.1. What
follows replaces the open half of §9's running order.

### 10.1 The detection floor is a stratum property, not a date

Treating every pre-2009 genome as a negative gives a 97.4% apparent
false-positive rate: 979 of 1,005 are called reassortant and none is called
non-reassortant. That does not measure the method, because the floor is a blank
rather than a label set — and the floor contains 41 mixed-subtype co-infection
assemblies and four reference genomes of pandemic reassortant lineages (1968
H2N2, 2004 H3N2), so asserting it clean would contradict both the literature and
this branch's own mixed-subtype rule.

The gradient is also not chronological. It is population composition: the
pre-2009 set is rich in diverse avian subtypes (H3N8, H4N6, H6N2, H10N7, H11N9)
while post-2009 is H3N2-human heavy, and cross-lineage distance is what drives
the signal. Holding subtype and host constant, at breadth <=5 and depth >=0.5:

| stratum | n pre | n post | floor % | post % | excess |
| :--- | ---: | ---: | ---: | ---: | ---: |
| H3N2 / human | 274 | 4,550 | 0.4% | 0.4% | -0.0 pp |
| H1N1 / human | 111 | 3,072 | 7.2% | 6.2% | -1.0 pp |
| H1N1 / swine | 63 | 327 | 57.1% | 66.4% | **+9.2 pp** |
| H3N2 / swine | 33 | 264 | 75.8% | 66.7% | -9.1 pp |

The floor reads about zero in human H3N2 and 57-76% in swine, which is
biologically right: swine are the mixing vessel, so a high baseline of genuine
incongruence belongs there. Three of four strata show about zero excess and
swine H1N1 stands out, which is where post-2009 reassortment is documented.

Tightening to breadth <=1 and depth >=5 sharpens the separation rather than
flattening it, which is what a working detector should do: human H3N2 +0.1 pp,
human H1N1 -1.5 pp, swine H3N2 -4.5 pp, and swine H1N1 **+17.6 pp** (12.7% floor
against 30.3%). The unstratified row shows why stratification is required at all,
reading -26 to -37 pp: without it the post-2009 era appears *less* reassortant
than the floor, because the earlier population is more diverse rather than older.

Full table in `data/results/stratum_floor.tsv`, which is gitignored and therefore
machine-local; it regenerates from `out_allyears/`.

Limits to carry forward: only four strata have >=30 assemblies either side of
2009 in the 10% subset, the floors rest on 33-274 genomes, and the swine strata
in particular are small.

### 10.2 Steps, in order

| # | Step | Gate | Why here |
| :--- | :--- | :--- | :--- |
| 1 | Per-stratum floor calibration | needs §10.1 | **measured 2026-12-21, see §10.3** |
| 2 | Permutation control | none | **measured 2026-12-23, see §10.5 step 4** — not an FPR null; it yields the scrambled-pairing reference for the screening metrics |
| 3 | Force-include the validation panel | none | 225 mixed + 7 RefSeq, currently lost to sampling |
| 4 | Left-edge policy | needs step 1 | too small a prior population must be unclassifiable |
| 5 | Shallow-and-narrow threshold | needs step 1 | intra-subtype reassortment sits in the discarded quadrant |
| 6 | Connected-component absorption fix | none | 22.7% of calls name a conflict yet no discordant segment |
| 7 | Clade assignment and constellations | needs steps 1-4 | the chronology-first novelty test proper |

**Per-stratum floor calibration.** Estimate each subtype-by-host stratum's
pre-2009 blank, then report a call as excess over that stratum's floor rather
than as raw incongruence. Open: what to do with a stratum holding too few
pre-2009 genomes to estimate a blank at all. The honest default is to leave it
unclassifiable rather than to borrow a neighbouring stratum's floor. *Measured;
see §10.3.*

**Permutation control.** Shuffle the assembly-to-tip mapping within a segment and
rerun. The self-against-self control cannot test the screening metrics, because
both halves share a consensus tree and the candidate gate must be bypassed for
it to admit anything at all; only a permutation breaks the association the
screening metrics depend on.

**Shallow-and-narrow threshold.** Human H3N2 reads 0.4% at breadth <=5, depth
>=0.5, yet intra-subtype reassortment is well documented there. It is shallow
because the parents are close relatives, which is exactly the quadrant the
global filter discards. A single global threshold therefore cannot serve both
cross-lineage and intra-subtype detection, and the per-stratum floor is what
makes a per-stratum threshold estimable.

**Depth measure.** Node depth is the better-behaved axis, being markedly less
confounded with breadth (-0.389 against -0.562), but it showed no accuracy gain
over patristic divergence on the one biological proxy available
(surface-polymerase enrichment 1.33x against 1.31x, a tie). Adopt it for axis
independence, and do not claim it improves detection: that is not established.
The two disagree on 24.8% of comparisons, so the choice does change which
genomes are called.

---

### 10.3 Result: one stratum clears its floor (measured 2026-12-21)

*Read this section with the reframe in the next one: the floor is a blank
measured across a pandemic year, so its excess is not a threshold-setting device.*

Step 1 is done as a measurement. `scripts/stratum_floor.py` estimates every
genotype-by-host stratum's pre-2009 blank, the post-2009 rate beside it, and the
excess of one over the other, each rate with a Wilson score interval and each
excess with a Newcombe hybrid-score interval. The intervals are the point: the
floors rest on 33-274 genomes, and §10.1's bare percentages could not say which
of its gradients survive that.

They mostly do not. At the working quadrant boundary (breadth <=5, depth >=0.5)
**no stratum differs from its own floor**: swine H1N1's +9.2 pp, which §10.1
singled out, carries an interval of -3.3 to +22.5 pp. Only under the tightened
threshold (breadth <=1, depth >=5) does one stratum clear its blank:

| stratum | n pre | n post | floor % (95% CI) | post % | excess pp (95% CI) | verdict |
| :--- | ---: | ---: | :--- | ---: | :--- | :--- |
| H1N1 / *Sus scrofa* | 63 | 325 | 12.7 (6.6–23.1) | 30.2 | **+17.5 (+6.0 to +25.5)** | excess |
| H3N2 / *Homo sapiens* | 274 | 4,545 | 0.0 (0.0–1.4) | 0.1 | +0.1 (-1.3 to +0.3) | indistinguishable |
| H3N2 / *Sus scrofa* | 33 | 261 | 15.2 (6.7–30.9) | 10.7 | -4.4 (-20.5 to +5.1) | indistinguishable |
| H1N1 / *Homo sapiens* | 111 | 3,072 | 1.8 (0.5–6.3) | 0.3 | -1.5 (-6.1 to -0.2) | deficit |

So the detector has exactly one stratum in which a call is demonstrably worth
more than that stratum's background, and it is the one where post-2009
reassortment is documented. That is a narrower claim than §10.1 made and it is
the one the data supports. Human H1N1 reads a *deficit*, which is not a null
result: the tight threshold calls fewer post-2009 human H1N1 genomes than it
calls pre-2009 ones.

**The gate reaches 70% of the data and cannot reach the rest.** Requiring 30
assemblies on each side of 2009 leaves 4 of 658 strata estimable, covering 8,684
of 12,436 assemblies. The shortfall is not sampling noise: **427 strata hold no
pre-2009 genome at all** (1,879 assemblies), led by H5N1 / *Bos taurus* at 427.
For those the floor does not exist rather than being imprecise, and no larger
subset fixes it — a stratum that did not exist before 2009 has no blank by
construction. The pre-2009 blank therefore cannot calibrate emerging host jumps,
which are the cases of most interest. Step 2's permutation control does not
share that limit, which raises its priority: it is the only null available to
the 30% the floor cannot reach.

**Strata assignment corrected.** An assembly whose segments disagree on genotype
or on HA/NA subtype has no single genotype. Taking the first segment's value, as
§10.1's ad-hoc table did, deals 34 such co-infections into clean strata by row
order — putting known co-infections into the blank they are supposed to
contaminate. They now go to a `MIXED / <host>` stratum, which is why the counts
here differ slightly from §10.1's (H3N2/human 4,545 against 4,550, swine H1N1 325
against 327); the rates agree to three decimals. No `MIXED` stratum is estimable.

**Both depth axes agree on the one finding.** Calibrating on the topological
measure instead, at quantile-matched cuts (`mrca_clade_fraction` >= 0.9687 is the
same top 5.3% of comparisons as patristic >= 5.0), swine H1N1 remains the only
excess and its floor falls from 12.7% to **0.0% (0.0–5.7)**, so the blank is
cleaner on that axis where the signal is real. The axis is not uniformly better:
it raises the human floors sharply (H3N2/human 0.0% to 11.3%, H1N1/human 1.8% to
9.0%) and turns both into deficits. The choice of axis moves the floors by more
than most of the excesses being measured, which is itself a reason to fix the
axis before calibrating anything on it.

**Regenerated on a corrected baseline (2026-12-21).** The pairwise table these
figures were first computed on predated the mixed-subtype commit and was stale:
rerunning on current code moved `conflict_set_size` by up to 1,712 and the calls
from 9,903/1,953/580 to 9,908/1,948/580. Regenerating the floor on the fresh
table changed no verdict, and no estimable stratum's excess moved by more than
0.3 pp, so the findings above stand. The stale run is kept as
`out_allyears_stale_pre7d06c4a`.

**Topological depth made deterministic (2026-12-22).** `depth_cmp_full.tsv` had
been built when the neighbour mapping took the first element of a set of
assemblies sharing a tip, so its MRCA columns changed with the process hash seed
(about 9% of rows) and the NS rows predated the NS tree rebuild of 2026-12-21.
The mapping now takes the first in sorted order and the table is byte-identical
across seeds. Rebuilt, `stratum_floor_mrca.tsv` changes no verdict and no
estimable stratum's excess by more than 1.6 pp; the one figure quoted above that
moves is the H1N1/human floor, 8.1% to 9.0%.

Tables in `data/results/stratum_floor.tsv` and `stratum_floor_mrca.tsv`, both
gitignored and machine-local; they regenerate from `out_allyears/` and
`depth_cmp_full.tsv` with the commands in `data/results/_commands/`.

---

### 10.4 Year windows, density, and rarefaction (2026-12-21)

**The reframe that redirected the day.** The floor calibration in the previous
section is a weaker instrument than it first looked, and the result should be read
that way. A pre/post-2009 split uses a pandemic year as its divider: pdm09 was
itself a quadruple reassortant and post-2009 swine H1N1 is largely its
reintroductions, so an excess measured across that line partly measures the
pandemic with the pandemic. The stratification finding survives (unstratified, the
comparison inverts) but the floor is not a threshold-setting device. The working
objective is a **simple, fast screen, to be validated against other methods**,
balancing workload against missed lineages: flagging every historical reassortant
is too expensive, and leaving relevant reassortant lineages unidentified is a
mistake. That makes the useful axes workload and recall, not excess over a blank.

**Workload at each cut** (fresh baseline, 12,436 assemblies in the subset, about
124,000 in the full data):

| cut | flagged | share | est. full data |
| :--- | ---: | ---: | ---: |
| support only | 10,641 | 85.6% | ~106,000 |
| breadth <=10, depth >=0.1 | 3,865 | 31.1% | ~39,000 |
| breadth <=5, depth >=0.5 | 2,773 | 22.3% | ~28,000 |
| breadth <=2, depth >=2.0 | 2,077 | 16.7% | ~21,000 |
| breadth <=1, depth >=5.0 | 1,316 | 10.6% | ~13,000 |

Support alone is no screen at all. The recall axis does not exist yet: the
validation panel is not in the subset, so none of these cuts can be said to keep or
lose the known pandemic reassortants. That is the first item for tomorrow.

**Year-window screen.** `scripts/year_window_screen.py` reports call rate per
HA subtype over six five-year windows from 1995 to 2024, stratified by HA subtype
alone (29 of 114 subtype-window cells reach n >= 30, against 4 of 658
genotype-by-host strata). Its first result was about the screen, not the biology:
call rate fell across nearly every subtype in recent windows (overall 55.1% in
2010-2014 against 9.5% in 2020-2024). The cause is that both screening axes move
with sampling density in the direction that suppresses calls:

| window | n assemblies | median breadth | median patristic depth |
| :--- | ---: | ---: | ---: |
| 1995-1999 | 75 | 6 | 0.120 |
| 2005-2009 | 1,020 | 4 | 0.888 |
| 2015-2019 | 3,215 | 43 | 0.054 |
| 2020-2024 | 4,704 | 81 | 0.040 |

Breadth rises because a conflicting split in a densely sampled clade implicates
more assemblies. The trees are over 8,604 cluster-representative tips and
`conflict_set_size` counts assemblies, so breadth grows with how many assemblies
were sequenced per cluster. Depth falls because dense sampling of a clonal
population shrinks neighbour distances. An absolute cut therefore under-calls
recent, densely sampled populations, which a screen most needs to flag.

**Density-relative cuts.** Two corrections, both implemented and tested:

- *Depth* in units of local diversity (`core/density.py`):
  `relative_depth = patristic_divergence / local_diversity`, the latter being the
  height of the smallest clade around the assembly holding ten tips. Normalising
  by tree size does not work, because the tree is the same in every window; the
  scale that moves is local.
- *Breadth* as a share of the clade it was carved from. A local neighbourhood was
  tried as the denominator first and failed, saturating at its cap from the first
  quartile up, because the conflict set is counted over the whole tree while a
  neighbourhood is not. The splits stage now emits `conflict_split_size`, the
  smaller of the two half-splits containing the conflict, taken from the same
  event that supplies the support. `relative_breadth` then has a median of 0.305
  and never reaches its clamp. The change is purely additive: a clean worktree at
  the prior commit reproduces every existing column byte for byte.

At cuts quantile-matched to the absolute pair (relative breadth <= 0.1932,
relative depth >= 7.7622), overall rates run 29.3, 38.7, 40.4, 48.3, 32.7 and
24.6% across the six windows, against 34.7, 39.9, 43.4, 55.1, 25.4 and 9.5%
absolute. H5 in 2020-2024, the panzootic, moves from 8.4% to 42.3%. Workload
rises from 2,773 to 3,612 assemblies. Quantile matching keeps the two screens at
the same stringency, but it is a comparison device and not a principled choice of
cut.

**A stale baseline, found and corrected.** The fidelity check on the splits change
failed, and the cause was not the change: the stored `out_allyears` run dated from
2026-12-16, before the mixed-subtype commit that altered metadata handling and so
moved every pairwise metric (`conflict_set_size` by up to 1,712; calls from
9,903 / 1,953 / 580 to 9,908 / 1,948 / 580). The stale run is kept as
`out_allyears_stale_pre7d06c4a` and `out_allyears` is now the fresh one. The floor
calibration was regenerated on it and no verdict changed; no estimable stratum's
excess moved by more than 0.3 pp. Lesson for the record: a baseline copied out of a
scratchpad needs its commit stated beside it.

**Rarefaction: the recent decline was mostly density.** Each of five windows
(2000-2004 to 2020-2024) was sampled down to 240 assemblies, three seeds each, and
the full pipeline rerun on every draw (`scripts/rarefy_windows.py`; density enters
through the assemblies analysed, so rarefying finished tables would move nothing).
Call rate at matched n, mean [min-max]:

| window | absolute cut | relative cuts | unrarefied (abs / rel) |
| :--- | :--- | :--- | :--- |
| 2000-2004 | 43.1 [42.9-43.3] | 28.2 [26.7-30.0] | 39.9 / 38.7 |
| 2005-2009 | 46.7 [43.8-50.0] | 32.6 [29.6-34.6] | 43.4 / 40.4 |
| 2010-2014 | 63.9 [63.3-64.6] | 43.3 [41.7-46.7] | 55.1 / 48.3 |
| 2015-2019 | 38.6 [35.0-40.8] | 31.7 [27.5-36.2] | 25.4 / 32.7 |
| 2020-2024 | 33.9 [31.7-35.8] | 33.3 [31.2-36.7] | 9.5 / 24.6 |

- The density signature disappears: median conflict breadth is 2-4 in every window
  at matched n, against 4 rising to 81 unrarefied.
- 2020-2024 recovers from 9.5% to 33.9% under the absolute cut, and under the
  relative cuts 2015-2019 and 2020-2024 are flat at about 32-33% with overlapping
  seed ranges. The collapse was density, not clonality.
- Median patristic depth still falls at matched n, from 1.56 in 2010-2014 to 0.22
  in 2020-2024: recent genomes sit closer together, which is not density. The
  relative-depth cut compensates for it, which is a reason to keep it.
- 2010-2014 is a real peak under both cuts, in the pandemic aftermath. Matched n
  does not explain it away, and whether it is reassortment or subtype composition is
  open.

Limits: absolute rates at n = 240 are not comparable with the full run, since a
few hundred assemblies carry fewer splits, so only the comparison across windows at
the same n means anything. The relative cuts were set against the full-data
distribution, not the rarefied one, so their level at n = 240 is uncalibrated even
though the pattern across windows is informative. Windows differ in HA mix and
matched n does not hold subtype fixed, which the H3-only run addresses. Three seeds
give a crude range. `relative_depth`'s denominator comes from the full centroid
tree, so rarefaction does not move it; only the numerator responds.

**What is established and what is not.** Established: stratification is mandatory;
absolute breadth and depth cuts drift with sampling density; relative cuts remove
most of that drift; the recent decline in call rate was mostly density. Not
established: that any cut keeps the known reassortants (no recall measurement),
the false-positive rate of the screening metrics (no permutation control), or any
choice of cut that is more than a matched-stringency comparison.

### 10.5 Plan for 2026-12-22

The H3-only rarefaction (n = 110 per draw, five windows, three seeds) finished
with exit 0 on the evening of 2026-12-21. It holds subtype fixed, which is the main
confound the first rarefaction leaves open. Results are in
`data/results/rarefaction_H3/` (gitignored, machine-local).

**Result of the H3-only rarefaction (read 2026-12-22).** Call rate at matched
n = 110, mean [min-max] over three seeds:

| window | absolute cut | relative cuts | unrarefied (abs / rel) |
| :--- | :--- | :--- | :--- |
| 2000-2004 | 5.8 [5.5-6.4] | 1.5 [0.9-1.8] | 7.8 / 7.8 |
| 2005-2009 | 44.5 [39.1-50.0] | 19.4 [16.4-20.9] | 42.4 / 37.2 |
| 2010-2014 | 32.7 [30.0-35.5] | 19.1 [15.5-24.5] | 26.3 / 28.0 |
| 2015-2019 | 6.4 [3.6-8.2] | 7.9 [6.4-10.0] | 7.6 / 22.7 |
| 2020-2024 | 5.8 [4.5-7.3] | 16.7 [12.7-21.8] | 3.8 / 14.6 |

- **The 2010-2014 peak is absent within H3.** With subtype fixed the maximum is
  2005-2009, and 2010-2014 sits below it under the absolute cut (seed ranges
  39.1-50.0 against 30.0-35.5, separated). That is consistent with the all-subtype
  peak being partly composition (the HA mix of that window), but it does not prove
  it: it shows only that H3 alone does not reproduce the peak.
- **The flat 2015-2024 profile does not survive either, and the recovery depends
  on the cut.** Under the absolute cut 2015-2019 and 2020-2024 are low (6.4 and
  5.8) and indistinguishable from each other, so the recovery of 2020-2024 seen
  across all subtypes (9.5% to 33.9%) is not reproduced within H3. Under the
  relative cuts 2020-2024 (16.7 [12.7-21.8]) is above 2015-2019 (7.9 [6.4-10.0]),
  seed ranges separated, and the end windows 2000-2004 against 2020-2024 are separated (1.5 to
  16.7). The two cuts disagree about 2015-2024, which is the same disagreement as
  before and not a new finding.
- **The density signature stays only partly removed.** Median conflict breadth at
  matched n runs 2-12 across windows, against 2-4 in the all-subtype run, so H3
  windows with few genomes still carry broad conflict sets (2000-2004 median 12).
- 2000-2004 is low (5.8 / 1.5) in H3 where it was 43 / 28 across subtypes, so the
  early-window calls came mostly from other subtypes, or from H3 at a different
  n; the two are not separated here.

Limits: n = 110 against 240, so absolute levels are not comparable with the
all-subtype table, and the relative cuts remain uncalibrated at this n. Three seeds
give a crude range, and the windows' seed ranges are the only uncertainty shown.
This weakens the case that 2010-2014 is a real peak and leaves open what drives
the 2005-2009 H3 peak, which step 5 now has to explain.

In order:

1. ~~Read the H3 rarefaction and record it here beside the all-subtype result.~~
   Done above.
2. **Force-include the validation panel** (225 mixed-subtype co-infections and 7
   RefSeq genomes; the 10% subset holds 21 of the first by chance and none of the
   second) and rerun. Tooling built 2026-12-22: `make_subset.py --include`,
   `config/validation_panel.tsv` (from `make_validation_panel.py`), and
   `panel_recall.py`. Only four RefSeq genomes have an expectation, so recall is a
   veto on two positives, not an estimate, and is reported with a Wilson interval.
   The mixed samples give a call rate, never a recall, and calls resting on the
   `mixed_subtype_annotation` rule alone are reported apart from measured ones. This is the recall instrument and the
   reason the cut cannot yet be chosen: every threshold decision is uninformed
   without it. A cut that loses the known pandemic reassortants is disqualified
   whatever its workload.
   **Panel readout (2026-12-22).** The 10% subset plus the 232 panel assemblies,
   through the full pipeline (`data/results/_panel_run/`, gitignored). The four
   scored RefSeq genomes:

   | genome | expected | pipeline | absolute | topological | relative |
   | :--- | :--- | :--- | :--- | :--- | :--- |
   | 2009 pandemic H1N1 | reassortant | called | missed | missed | missed |
   | 2013 H7N9 | reassortant | called | missed | missed | missed |
   | A/PR/8/1934 | not | called | not | not | **called** |
   | Gs/GD H5N1 progenitor | not | called | **called** | not | **called** |

   Every screening cut misses both expected positives, so under the veto rule above
   every cut is disqualified, and the pipeline's own status calls all four,
   including both expected negatives. With two genomes per side the intervals are
   wide (recall 0/2 is 0.0-65.8%), so this is a veto, not an estimate. A caution on
   the instrument: the expectations in section 2.2 concern a *novel constellation
   at the collection date*, a chronology test, while these cuts read discordance
   without dating anything, so early genomes such as 1934 and 1996 may sit
   discordant against later references for reasons unrelated to reassortment. That
   is a hypothesis, not a finding. Among the 225 mixed-subtype co-infections the
   measured call rate is 86.7% (81.6-90.5), plus 13.3% called on the annotation
   alone; by cut it is 65.8% absolute, 1.3% topological, 57.8% relative.

   **Why the four land where they do (2026-12-22, from the panel run's tables,
   supported conflicts only).** There is no single cause.

   | genome | supported conflicts | pass absolute / topological / relative | what decides it |
   | :--- | :--- | :--- | :--- |
   | 2009 pandemic H1N1 (expected reassortant) | 1 | 0 / 0 / 0 | one shallow, broad conflict: depth 0.11, 133 neighbours |
   | 2013 H7N9 (expected reassortant) | 18 | 0 / 0 / 0 | depth up to 1.9, but breadth 13-1,723, far over every gate |
   | A/PR/8/1934 (expected not) | 17 | 0 / 0 / 1 | NA-PA at depth 6.1, breadth 7; the relative cut passes it |
   | Gs/GD H5N1 1996 (expected not) | 25 | 7 / 0 / 5 | NA against PA, PB2, NS, NP at depth 4.3-6.2, small breadth |

   - The two expected negatives are old genomes from sparsely sampled eras, and their
     deepest conflicts are NA against PA at patristic depth about 6. That fits an
     isolated early lineage sitting far from everything sampled later, which is what
     the chronology reading predicts. It is not confirmed: the collection dates of
     their neighbours were not checked.
   - 2009 H1N1 is densely sampled and its reassortment predates 2009, so against
     contemporaries it looks concordant. That is the inherited-versus-new distinction
     of section 2.2, and a contemporaneous discordance screen cannot see it.
   - 2013 H7N9 has real discordance and is rejected on breadth alone.
   - PR8, H7N9 and 2009 H1N1 are called "Reassortant (High Confidence)" with no
     discordant segment and all eight segments in one concordance group. That is the
     connected-component absorption defect of section 10.2 step 6 (22.7% of calls
     name a conflict yet no discordant segment), so the pipeline's own "called" says
     little for them, and fixing the defect would change this readout.

   The panel is therefore a poor instrument for these cuts, not evidence that the
   cuts are wrong: two of the four genomes lie outside what a contemporaneous
   discordance screen can see, and a third fails on breadth alone.

3. **Choose the cut by recall against workload** is off the critical path. It has
   no instrument: the only labels to hand mark a sample as reassortant where a
   source assembly carried `mixed` as the genotype of at least one segment, which
   is the same annotation proxy as the panel's 225 co-infections, of unknown bias
   and low recall (0.0-1.3% of a stratum), and partly circular against the
   classifier's own `mixed_subtype_annotation` rule. Importing it would give a
   second call rate, not a recall. The step waits for a real positive set, and
   until then the quantile-matched cuts stay a comparison device. No split rule is
   written, because there is nothing yet to split.
4. **Permutation control** for the false-positive rate of the screening metrics,
   which also covers the roughly 30% of the data the pre-2009 floor cannot reach
   (427 strata have no pre-2009 genome at all).
   **Design settled 2026-12-23** (user decision on each point), implemented in
   `core/controls.py` behind `--permute-segment`:

   | decision | choice | why |
   | :--- | :--- | :--- |
   | shuffle scope | within stratum (collection window x HA subtype) | A global shuffle admits pairings no sampling could produce, such as a 1934 genome against a 2020 tip. The discordance that follows is an artefact of the sampling era, it inflates the null, and any threshold read off it is correspondingly lax. The within-stratum null is the conservative one. |
   | segments permuted | NS and MP | The two the self-against-self control already used, so the controls are comparable, and they bracket tip structure: NS resolves 1,373 unit classes where MP resolves 34 in the same window. |
   | seeds | 3 per segment | One permutation already yields about 87,000 screening observations, so the within-run distribution is dense; the seeds guard against one unlucky shuffle. Three matches the rarefaction convention in section 10.4. |
   | pairs evaluated | the 7 containing the permuted segment | The other 21 pairs are untouched real data. They are not null observations and counting them would dilute the rate. |

   Screening is **not** bypassed, unlike the self-against-self control: the two
   compared trees stay genuinely different, so the distances differ and the
   screening metrics finally have something to measure. Split confirmation is
   then restricted to what screening flagged, exactly as production restricts
   it, so the conflicts reported are the false positives of the pipeline as it
   actually runs, while the unfiltered screening observations are kept for the
   threshold calibration of section 4 step 2c.

   **The null is an order of magnitude more expensive than the real data**, which
   is a property of the design and not a defect. Unit-class collapsing is what
   makes the pipeline fast, and it works by grouping assemblies that share a tip
   in *both* compared segments; shuffling one segment's mapping destroys exactly
   that sharing, so the class count rises and every split mask widens. A
   permuted pair measured 35+ minutes of single-core CPU against about 1.3
   minutes for a real one. The control therefore dispatches one worker per pair
   rather than calling the stage functions pair by pair, which is what put the
   cores to work: a star of pairs around one segment gives each stage call a
   single task and leaves every worker but one idle.

   Validation, as section 3 requires of any null: `tests/test_controls.py` holds
   a positive control (a shuffle across two incompatible topologies must report
   conflict), pins the shuffle as seed-deterministic and confined to its
   stratum, and checks that the tip multiset survives it; the run refuses to
   proceed if it does not. `tests/test_equivalence.py` pins the worker count as
   result-neutral. The diagnostics table reports how many assemblies actually
   moved, because a stratum of one cannot move and a null that cannot move is
   indistinguishable from a null that moves and finds nothing.

   #### Result: the permutation does not measure a false-positive rate (measured 2026-12-23)

   Six runs, 10% subset, `standard_95`, 12,436 assemblies, 7 pairs each,
   about 87,000 screening observations per run, roughly 55 minutes per run and
   6h47m in total on four cores. The shuffle moved 71.0-79.1% of assemblies
   (75 of 86 strata movable; the other 11 hold a single assembly and cannot
   move), and the tip multiset survived every run.

   | segment | ufboot 70 | 95 | 100 | mean displaced |
   | :--- | ---: | ---: | ---: | ---: |
   | NS | 93.4% | 88.0% | 76.5% | 78.9% |
   | MP | 83.4% | 82.4% | 71.5% | 71.2% |

   Per-seed spread is under 2.3 points everywhere, so three seeds were enough.
   406,175 conflicts in total. Screening admitted **100.00% of observations in
   every one of the six runs**.

   **These are not false positives.** Section 2 defines a reassortant as an
   assembly whose segments carry discordant histories. A within-stratum
   permutation gives an assembly another strain's NS tip while leaving its
   other six segments alone, which *is* that discordance: the permuted
   assembly is a chimera by construction. The pipeline reporting it is
   therefore behaving correctly, and the table above measures **sensitivity to
   one fully swapped segment**, not specificity. Its complement is a false-
   negative rate: at full support the pipeline misses 23.5% (NS) and 28.5%
   (MP) of assemblies whose segment was swapped outright.

   This retires the claim at the end of section 3 that the permutation control
   "remains necessary and is now the binding one". It is not a null for the
   false-positive rate and cannot be made into one by any threshold, because
   the thing it constructs is the condition being detected. The only null that
   holds the detected quantity fixed is the self-against-self control, which
   measured zero at every threshold. Section 3's own conclusion stands
   unamended and is now the whole of it: **the false positives this project
   set out to remove are definitional, not statistical.** There is no
   statistical control left to run.

   **What the six runs do deliver** is the reference distribution section 4
   step 2c asked for — the scrambled-pairing distribution against which a
   screening cut is placed, which is the *alternative*, not the null. Against
   the real 10% run on the same 7 pairs:

   | metric | real p25 / p50 / p75 | scrambled p25 / p50 / p75 |
   | :--- | ---: | ---: |
   | `knn_overlap`, NS pairs | 0.090 / 0.302 / 0.612 | 0.003 / 0.034 / 0.115 |
   | `knn_overlap`, MP pairs | 0.081 / 0.273 / 0.611 | 0.004 / 0.042 / 0.130 |
   | `spearman_rho`, NS pairs | 0.322 / 0.686 / 0.819 | 0.158 / 0.544 / 0.686 |
   | `spearman_rho`, MP pairs | 0.428 / 0.710 / 0.858 | 0.254 / 0.600 / 0.722 |

   `knn_overlap` separates the two by five- to nine-fold at the median and is
   the discriminating metric; `spearman_rho` overlaps heavily and is not.
   **The operating point throws that separation away**: `standard_95` admits
   100.00% of the scrambled observations against 91.67% (NS) and 90.07% (MP)
   of the real ones, a nine-point margin on a metric whose quartiles are a
   factor of five apart. The screening stage as configured is very nearly a
   pass-through, which is why section 2.1's call rate is set by split
   confirmation alone. A cut drawn at the scrambled p95 of `knn_overlap`
   (0.31-0.37) would be the first screening cut in this project with a
   measured reference behind it. **Taken on 2026-12-24**: the cut is 0.37 and
   `spearman_rho` has left the candidate rule — section 4 steps 2b and 2c
   carry the decision, the measurements behind it and its caveats. Note that
   the p95 quoted here was not in any committed table when it was written;
   the quantile table was extended and recomputed on 2026-12-24 to hold it.

   The tables in `docs/results_2026-12-23/` are the three summaries. The six
   per-assembly null tables are about 6.9 MB each and stay machine-local;
   `scripts/regenerate_results.sh --permutation` is their record.
5. **Investigate the peaks**: the all-subtype 2010-2014 peak and the H3-only
   2005-2009 peak. Stratify by HA subtype and host to separate pandemic-aftermath
   reassortment from composition.
6. **Sensitivity of the relative metrics** to the neighbourhood size (ten tips) and
   to computing local diversity on the full centroid tree rather than the analysed
   set.

Not planned: further work on the per-stratum floor. It is recorded, regenerated on
the corrected baseline, and no longer a gate for anything.

---

## Appendix — reproducing the figures in §0

The 10% subset is an assembly-level sample (every sampled assembly keeps all of
its segments), seeded for reproducibility; the metadata must then be restricted
to the segments being analysed, or §7/5a corrupts the partition. The congruent
clustering demonstration builds two distance matrices of identical topology and
varies only the centroid block size, calling `compute_knn_overlap` and
`compute_spearman_correlations` directly.

Scripts for both belong in `scripts/` on this branch (step 1 of §9), so the
figures can be regenerated rather than trusted.

*Added (2026-12-16):*

- `scripts/make_subset.py` — seeded assembly-level subset. The §7 runs used
  `--fraction 0.10 --seed 20251215`, giving 12,436 assemblies over all eight
  segments. Segment restriction is now a separate `--segments` option rather
  than a requirement, since 5a no longer corrupts the partition.
- `scripts/compare_calls.py` — per-assembly diff of two `reassortment_calls.tsv`
  files, reporting status transitions rather than totals alone, as §8 requires.

*Added (2026-12-21):*

- `scripts/stratum_floor.py` — per-stratum floor with Wilson and Newcombe
  intervals and the n >= 30 gate; `scripts/_intervals.py` holds the estimators.
- `scripts/year_window_screen.py` — call rate by HA subtype over five-year windows,
  on absolute or density-relative cuts.
- `scripts/relative_metrics.py` — local diversity, `relative_depth` and
  `relative_breadth` per conflict; needs a pairwise table carrying
  `conflict_split_size`.
- `scripts/rarefy_windows.py` — matched-n draws per window (`make`) and the
  per-window tabulation (`collect`).
- Exact invocations are in `data/results/_commands/`, which is machine-local
  because `data/results/` is gitignored.
