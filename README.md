# reassortment-detector

A modular, taxon-agnostic Python pipeline for detecting inter-segmental reassortment in segmented RNA viruses from **IQ-TREE 3** phylogenetic outputs (`.contree` / `.treefile` and `.ufboot`) and sequence-to-assembly metadata.

## Overview

`reassortment-detector` operates directly on pre-clustered viral segment phylogenies (>99% sequence identity centroids) without duplicating tips in the trees. The pipeline combines fast patristic-distance screening with rigorous unrooted bootstrap split conflict analysis across all $\binom{K}{2}$ segment pairs:

1. **Metadata Indexing (`io/metadata.py`):** Parses semicolon-delimited metadata, resolves duplicate `(assembly, segment)` entries deterministically, and builds bidirectional `assembly_to_tips` and `tip_to_assemblies` indices.
2. **Tree Ingestion & Reconciliation (`io/trees.py`, `io/forest.py`):** Loads consensus/ML trees via `TreeSwift`, reconciles IQ-TREE sanitized tip names back to metadata centroids, and collapses weakly supported internal branches according to the active stringency profile. Bootstrap replicates are streamed one tree at a time and stored as a compact postorder encoding (`BootstrapForest`) rather than as parsed node graphs.
3. **Dual-Metric Screening (`core/distances.py`):** Computes unrooted patristic distance matrices and always evaluates **both** tie-inclusive **k-NN Jaccard overlap** (local clade shifts) and **Spearman rank correlation ($\rho$)** (global lineage shifts, invariant to segment evolutionary rate differences).
4. **Bootstrap Split Confirmation (`core/splits.py`):** Extracts induced unrooted bipartitions across all `.ufboot` replicates, tests pairwise incompatibility via the four-gamete condition, and resolves minimum conflict sets using greedy hitting-set attribution to eliminate single-split bystander artifacts.
5. **Matrix Aggregation & Classification (`core/matrix.py`, `core/classifier.py`):** Builds a symmetric $K \times K$ conflict matrix per assembly, partitions segments into **backbone** vs. **discordant** groups via concordance graph components, and classifies each assembly under configurable **99%**, **95%**, or **90%** UFBoot stringency profiles.
6. **Reporting (`reporting/tables.py`, `reporting/subtrees.py`):** Exports tabular reassortment calls, full pairwise metrics, and pruned Newick context subtrees ready for tanglegram visualization.

## Repository Structure

```text
reassortment_detector/
├── config/
│   └── default_config.yaml
├── data/
│   ├── raw/
│   └── results/
├── src/
│   └── reassortment_detector/
│       ├── cli.py
│       ├── config.py
│       ├── progress.py
│       ├── parallel.py
│       ├── io/
│       │   ├── metadata.py
│       │   ├── forest.py
│       │   └── trees.py
│       ├── core/
│       │   ├── distances.py
│       │   ├── splits.py
│       │   ├── matrix.py
│       │   ├── classifier.py
│       │   ├── controls.py      # self-against-self null control
│       │   ├── windows.py       # target vs reference time windows
│       │   └── depth.py         # topological node depth (Euler tour + sparse-table LCA)
│       └── reporting/
│           ├── tables.py
│           └── subtrees.py
├── scripts/                     # analysis drivers, not part of the package
│   ├── make_subset.py           # seeded assembly-level subset sampler
│   ├── compare_calls.py         # per-assembly diff of two call tables
│   ├── window_sweep.py          # sliding / expanding window runs
│   ├── pair_summary.py          # collapse pairwise metrics to one row per pair
│   ├── threshold_grid.py        # depth-by-breadth threshold exploration
│   └── compare_depth_measures.py
├── docs/
│   ├── call_quality_plan.md     # running plan, decisions and results
│   └── sessao-call-quality-2026-12-16.md
├── tests/
│   ├── test_metadata.py
│   ├── test_trees.py
│   ├── test_distances.py
│   ├── test_splits.py
│   ├── test_classifier.py
│   ├── test_reporting.py
│   ├── test_equivalence.py
│   ├── test_controls.py
│   ├── test_depth.py
│   ├── test_progress.py
│   └── test_cli.py
└── pyproject.toml
```

## Replicating this repository on another machine

Command by command. Steps 1-4 need no data; the pipeline cannot run without the
inputs listed under **Data you must supply** below, which are deliberately not in
git.

### 1. Clone

```bash
git clone git@github.com:jopereira88/reassortment_detector.git
cd reassortment_detector
```

Over HTTPS instead, if you have no SSH key on the machine:

```bash
git clone https://github.com/jopereira88/reassortment_detector.git
cd reassortment_detector
```

If port 22 is blocked for SSH, GitHub also serves SSH on 443:

```bash
git clone ssh://git@ssh.github.com:443/jopereira88/reassortment_detector.git
cd reassortment_detector
```

### 2. Check out the working branch

`main` and the tag `stats/call-quality` are the frozen pre-change baseline; the
current work is on `stats/call-quality-impl`.

```bash
git fetch --all --tags
git checkout stats/call-quality-impl
git log --oneline -5
```

### 3. Create the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e ".[dev]"
```

Developed and measured on **Python 3.12.4** with numpy 2.5.5, pandas 3.1.2,
scipy 1.18.1, treeswift 1.1.51, PyYAML 6.0.5, pytest 9.2.0. `pyproject.toml`
pins only lower bounds, so to reproduce exactly:

```bash
pip install "numpy==2.5.5" "pandas==3.1.2" "scipy==1.18.1" "treeswift==1.1.51" "pyyaml==6.0.5" "pytest==9.2.0"
```

### 4. Verify the install

```bash
reassortment-detector --help
pytest -q          # expect 116 passed
```

### 5. Put the data in place

```bash
mkdir -p data/raw/trees data/results data/subsets
# copy members.tsv to data/raw/ and the IQ-TREE outputs to data/raw/trees/
md5sum -c docs/data_manifest.md5
```

### 6. Rebuild the 10% subset

Seeded, so it reproduces byte for byte:

```bash
python scripts/make_subset.py \
  --metadata data/raw/members.tsv \
  --output data/subsets/members_10pct.tsv \
  --fraction 0.10 --seed 20251215
```

Expect **12,436 assemblies / 99,488 rows / 8 segments**.

### 7. Run the pipeline

The eight-segment run behind every number in `docs/call_quality_plan.md`. NS is
passed as its `.treefile`, as in every run to date, so the run uses explicit
`-s` segment arguments rather than `--trees-dir`. (An `NS.contree` was added on
2026-12-21 with the rebuilt NS trees; the depth scripts read `.contree` where it
exists, the pipeline runs above use the NS `.treefile`.)

```bash
python -m reassortment_detector.cli \
  -m data/subsets/members_10pct.tsv \
  -o data/results/out_allyears \
  -s HA=data/raw/trees/HA.contree,data/raw/trees/HA.ufboot \
  -s MP=data/raw/trees/MP.contree,data/raw/trees/MP.ufboot \
  -s NA=data/raw/trees/NA.contree,data/raw/trees/NA.ufboot \
  -s NP=data/raw/trees/NP.contree,data/raw/trees/NP.ufboot \
  -s NS=data/raw/trees/NS.treefile,data/raw/trees/NS.ufboot \
  -s PA=data/raw/trees/PA.contree,data/raw/trees/PA.ufboot \
  -s PB1=data/raw/trees/PB1.contree,data/raw/trees/PB1.ufboot \
  -s PB2=data/raw/trees/PB2.contree,data/raw/trees/PB2.ufboot \
  -c config/default_config.yaml -p standard_95 \
  --skip-subtrees -j 6 --no-progress
```

Expect `9908 Reassortant, 1948 Candidate, 580 Non-Reassortant, 0 Not Analysed`.
Add `--since 2009` to restrict the **target** window to 2009 onward, which gives
11,431 classified assemblies; the reference population stays whole either way.

### 8. The null control

```bash
python -m reassortment_detector.cli \
  -m data/subsets/members_10pct.tsv -o data/results/out_control \
  -s MP=data/raw/trees/MP.contree,data/raw/trees/MP.ufboot \
  --control-segment MP -c config/default_config.yaml -p standard_95 --no-progress
```

Expect **0 conflicts at every threshold**.

### 9. The permutation control

The only control that can exercise the screening metrics: one segment's
assembly-to-tip mapping is shuffled while every other segment keeps its true
mapping. The shuffle stays inside a stratum (collection window x HA subtype),
which keeps it to pairings the sampling could actually have produced;
`--permute-global` lifts that at the cost of a looser comparison.

**It is not a false-positive control, despite the output names.** Giving an
assembly another strain's tip while leaving its other six segments alone makes
it a chimera, which is the very thing the pipeline detects, so a conflict
reported on it is a correct call. The measured rates (72-94%, depending on
segment and support threshold) are sensitivity to one fully swapped segment.
What the run is actually for is the scrambled-pairing reference distribution of
the screening metrics. See `docs/results_2026-12-23/README.md` and
`docs/call_quality_plan.md` section 10.5, step 4.

```bash
python -m reassortment_detector.cli \
  -m data/subsets/members_10pct.tsv -o data/results/permutation_control \
  -s HA=data/raw/trees/HA.contree,data/raw/trees/HA.ufboot \
  -s MP=data/raw/trees/MP.contree,data/raw/trees/MP.ufboot \
  -s NA=data/raw/trees/NA.contree,data/raw/trees/NA.ufboot \
  -s NP=data/raw/trees/NP.contree,data/raw/trees/NP.ufboot \
  -s NS=data/raw/trees/NS.treefile,data/raw/trees/NS.ufboot \
  -s PA=data/raw/trees/PA.contree,data/raw/trees/PA.ufboot \
  -s PB1=data/raw/trees/PB1.contree,data/raw/trees/PB1.ufboot \
  -s PB2=data/raw/trees/PB2.contree,data/raw/trees/PB2.ufboot \
  -c config/default_config.yaml -p standard_95 -j 4 --no-progress \
  --permute-segment NS --permute-segment MP \
  --permute-seed 20251215 --permute-seed 20251216 --permute-seed 20251217
```

Equivalently, `scripts/regenerate_results.sh --permutation`. Only the pairs
containing a permuted segment are evaluated — the other 21 are untouched real
data, not null observations — and the trees are loaded once for every segment
and seed, which is why the segments and seeds are repeatable flags rather than
separate invocations.

**Budget hours, not minutes.** Shuffling destroys the tip sharing that
unit-class collapsing depends on, so a permuted pair costs roughly an order of
magnitude more than a real one (35+ minutes of single-core CPU against about
1.3); six runs took 6h47m on four cores. Four outputs:
`permutation_fpr.tsv` (call rate by support threshold — read the caveat above
before reading the column name), `permutation_null_quantiles.tsv` (the
screening metrics under the shuffle, the output to use),
`permutation_diagnostics.tsv` (how much the shuffle actually moved — a control
that cannot move proves nothing), and
one `permutation_null_<SEGMENT>_seed<SEED>.tsv` per run holding every
per-assembly observation, tens of megabytes each.

## Data you must supply

Not in git: `.gitignore` excludes `data/raw/*`, `data/results/*` and
`data/subsets/*`. Together these are about **860 MB**, which is why.

| File | Size | MD5 |
| :--- | ---: | :--- |
| `data/raw/members.tsv` | 124,278,940 | `b71aa663d0776a863a7a7b65a5a5d601` |
| `data/raw/trees/HA.contree` | 359,049 | `1995bf8cd59e9a982550d3437fe58918` |
| `data/raw/trees/MP.contree` | 191,438 | `5eabf4f58feb054eb4ada49d0e8e938e` |
| `data/raw/trees/NA.contree` | 331,987 | `d568f31aca7017c6ff9848e9d2fd344d` |
| `data/raw/trees/NP.contree` | 261,300 | `b56cca56d6a737d51d4786ce28cbc7da` |
| `data/raw/trees/PA.contree` | 277,880 | `d2ef0f558f0914c947b4a08aa941aa11` |
| `data/raw/trees/PB1.contree` | 301,977 | `1b51b4d7a14320facbb2485e63894317` |
| `data/raw/trees/PB2.contree` | 294,495 | `3959b1ebea7ba45c2484114b4477f836` |
| `data/raw/trees/HA.ufboot` | 111,854,000 | `be92ac2e00018488fa4c141b7332dc8b` |
| `data/raw/trees/MP.ufboot` | 60,088,000 | `fa479e58940b6f918ecf4f5c0f6f7d21` |
| `data/raw/trees/NA.ufboot` | 103,688,000 | `9f263a767f5793fc315d6057cc9bc2dd` |
| `data/raw/trees/NP.ufboot` | 82,264,000 | `cfb9ebf738f6a512758349c3fab67e8b` |
| `data/raw/trees/NS.ufboot` | 135,337,695 | `fbb68f5b52627f7b5961270a948251fd` |
| `data/raw/trees/PA.ufboot` | 86,827,000 | `ce403bc25480c4e50266e89de8d9a866` |
| `data/raw/trees/PB1.ufboot` | 94,745,000 | `cbfba57b8d7f603ae5a6d0d111762400` |
| `data/raw/trees/PB2.ufboot` | 92,224,000 | `069fcb67cf826f693c67a88846fc1ffd` |
| `data/raw/trees/NS.treefile` | 244,574 | `5c8a2e4f7e10938a880953680c1f8ed4` |
| `data/raw/trees/NS.contree` | 244,732 | `05eb68e5371adaec7e5b5341feca8e39` |

The NS trees (`NS.contree`, `NS.treefile`, `NS.ufboot`) were rebuilt on
2026-12-21, so older copies fail the checksum. The pipeline runs here pass NS as
`NS.treefile`, explicitly as in step 7.

The remaining `.treefile` outputs are present but unused by the runs above:
HA `5bdf5fef0586ce0807b2ed6d7ac73efe`, MP `299e37def461de2a13e5b343f13e4570`,
NA `9d6ea6325d07c85c5719378c27e27745`, NP `7d9fb2668e30c6cd4e4428c97f880fce`,
PA `cbfd4c82a2790bcd9634152195bc1fce`, PB1 `0d9f906ebca766215ec834f87eb340e2`,
PB2 `aabfa5e902111b4659840a91dea126c3`.

Everything under `data/subsets/` and `data/results/` is **regenerated** by steps 6
to 8 and never needs copying. To rebuild the heavy result tables in dependency
order, rebuilding only what is missing, run `scripts/regenerate_results.sh`
(`--dry-run` first; it stops and names any input above that is absent). The
validation panel is `config/validation_panel.tsv`, with `scripts/make_subset.py
--include` to force it into a subset and `scripts/panel_recall.py` to read it out.

## Installation

Requires **Python >= 3.10**.

### Using `venv`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e ".[dev]"
```

### Using Conda

```bash
conda create -n reassortment python=3.11
conda activate reassortment
pip install -e ".[dev]"
```

Verify the installation and CLI entry point:

```bash
reassortment-detector --help
pytest -v
```

## Input Requirements

### 1. Metadata Table
A delimited table containing the following required columns. The shipped
`config/default_config.yaml` sets `metadata.delimiter: "\t"`, so a **tab**-separated
table is the default; change that key for semicolon- or comma-separated input.

```text
organism;cluster_number;centroid;accession;assembly;segment;genotype;ha_subtype;na_subtype;host;country;collection_date;length;identity_to_centroid
```

* Sequences are assumed to be pre-clustered at `>99%` identity to their centroid; `identity_to_centroid` is retained as metadata (`exact_100` vs. `clustered_gt99`) and used for duplicate tie-breaking rather than identity filtering.
* Rows missing `assembly`, `segment`, or `centroid`, as well as assemblies with fewer than `min_segments_per_assembly` (default: `2`) mapped segments, are automatically excluded.

### 2. IQ-TREE 3 Phylogenetic Outputs
For each viral segment, generate a consensus/ML tree and ultrafast bootstrap replicates with branch lengths (`-wbtl`):

```bash
mkdir -p data/raw/trees
iqtree3 -s alignment_HA.fasta -B 1000 -wbtl -T AUTO --prefix data/raw/trees/HA
```

* When using `--trees-dir`, place `<SEGMENT>.contree` and `<SEGMENT>.ufboot` in the same directory matching the segment names in the metadata table.
* If only `.treefile` and `.ufboot` are available, pass them explicitly using `--segment-tree`.

## Configuration & Stringency Profiles

Default parameters are defined in `config/default_config.yaml` and can be overridden via `--config` and `--profile`:

| Profile | `contree_collapse_threshold` | `ufboot_split_threshold` | `reassortant_min_ufboot` |
| :--- | :---: | :---: | :---: |
| `strict_99` | 99.0% | 99.0% | 99.0% |
| `standard_95` *(default)* | 95.0% | 95.0% | 95.0% |
| `permissive_90` | 90.0% | 90.0% | 90.0% |

* **Screening thresholds (`screening`):** `knn_k` (default `10`), `knn_overlap_threshold` (default `0.37`), `spearman_threshold` (default `0.80`), and `candidate_rule` (default `"knn_only"`).

  Since 2026-12-24 an assembly pair becomes a candidate on `knn_overlap` alone, and the cut is the 95th percentile of `knn_overlap` under the permutation control of 2026-12-23 — the first screening threshold in this project with a measured reference behind it. Both metrics are still computed and reported; `spearman_rho` simply no longer gates anything, because it does not separate real from scrambled pairings and, in the previous disjunction, admitted nearly every observation on its own. Set `candidate_rule: "knn_or_spearman"` and `knn_overlap_threshold: 0.50` to restore the earlier behaviour, which is what every result table committed before 2026-12-24 was generated under. See `docs/call_quality_plan.md` section 4 steps 2b and 2c.
* **Noise floor (`phylogeny`):** `min_patristic_divergence` (default `0.015`) prevents high-support micro-clade swaps within the >99% clustering noise floor from being called as high-confidence reassortants.

## Performance

Large datasets (hundreds of thousands of metadata rows, thousands of tips per segment, 1,000 bootstrap replicates) are handled by three mechanisms, none of which changes the analysis:

**Parallel stages.** `--jobs/-j` distributes the independent units of work across processes: one task per segment for bootstrap-replicate parsing and patristic matrix construction, and one task per segment pair for dual-metric screening and bootstrap conflict evaluation. Workers are forked, so the large read-only inputs are shared copy-on-write instead of being copied; only small task descriptors and result records cross process boundaries. `-j 0` uses every detected CPU and `-j -1` leaves one core free.

**Streaming bootstrap encoding.** `.ufboot` files are parsed one replicate at a time and reduced to an `int32` postorder token array per replicate (leaf indices and internal-node arities). Replaying those tokens through a stack machine reproduces the exact node visit order, leaf sets, and root exclusion of a full tree traversal, so split frequencies are unchanged while memory drops from gigabytes to tens of megabytes per segment.

**Unit-class collapsing.** Assemblies that map to the same tip in *both* compared segments have identical patristic distance vectors and cannot be separated by any bipartition of either tree. Each such group is therefore represented once, carrying its assembly count as a weight:

* k-NN neighbourhood thresholds become weighted order statistics, Jaccard overlaps become weighted counts, and the cross-segment divergence becomes a weighted median — all exact integer/selection operations, so these values are **identical** to the per-assembly computation.
* Spearman $\rho$ uses weighted tie-averaged ranks and a weighted Pearson correlation. This sums the same terms in a different order, so results agree to floating-point associativity (~1e-12) rather than bit-for-bit.
* Split frequencies, four-gamete incompatibility, and minimum conflict-set cardinality are evaluated on class bitmasks with weighted popcounts, which is exactly equivalent to the per-assembly masks.

`tests/test_equivalence.py` pins each of these against the straightforward per-assembly reference implementations, and checks that running with several workers reproduces serial results exactly.

Progress for every stage is reported on `stderr`: a live bar with ETA when attached to a terminal, and periodic log records otherwise (useful under a cluster scheduler). Use `--progress` to force bars on, `--no-progress` to disable them, or set `REASSORTMENT_NO_PROGRESS=1`.

## Usage

### Standard Run (Auto-Discovery via `--trees-dir`)

```bash
reassortment-detector \
  --metadata data/raw/metadata.csv \
  --trees-dir data/raw/trees/ \
  --config config/default_config.yaml \
  --profile standard_95 \
  --jobs 0 \
  --output-dir data/results/run_95
```

### Explicit Segment Files (Supporting `.treefile` or Custom Paths)

```bash
reassortment-detector \
  --metadata data/raw/metadata.csv \
  --segment-tree PB2=data/raw/trees/PB2.treefile,data/raw/trees/PB2.ufboot \
  --segment-tree PB1=data/raw/trees/PB1.treefile,data/raw/trees/PB1.ufboot \
  --segment-tree HA=data/raw/trees/HA.treefile,data/raw/trees/HA.ufboot \
  --profile strict_99 \
  --include-candidates \
  --context-k 15 \
  --output-dir data/results/run_99
```

### CLI Options

| Flag | Description |
| :--- | :--- |
| `-m`, `--metadata` | Path to the semicolon-delimited metadata table *(required)*. |
| `-t`, `--trees-dir` | Directory containing `<SEGMENT>.contree` and `<SEGMENT>.ufboot`. |
| `-s`, `--segment-tree` | Explicit `SEGMENT=TREE,UFBOOT` pair (repeatable; overrides `--trees-dir`). |
| `-o`, `--output-dir` | Output directory for reports and subtrees *(required)*. |
| `-c`, `--config` | Path to custom YAML configuration file. |
| `-p`, `--profile` | Stringency profile override (`strict_99`, `standard_95`, `permissive_90`). |
| `--skip-subtrees` | Disable pruned Newick subtree export. |
| `--context-k` | Nearest context tips retained per segment in pruned subtrees (default: `10`). |
| `--include-candidates` | Also export pruned subtrees for `Candidate / Inconclusive` assemblies. |
| `--permute-segment` | Run the permutation null control on this segment instead of the pipeline: its assembly-to-tip mapping is shuffled within strata while every other segment keeps its true mapping (repeatable). |
| `--permute-seed` | Seed for `--permute-segment` (repeatable; default: `20251215`). |
| `--permute-global` | Shuffle across the whole set rather than within strata. Looser, and any threshold read off it is lax. |
| `-j`, `--jobs` | Worker processes for the parallel stages; `0` = all CPUs, negative = leave that many free (default: `1`). |
| `--progress` / `--no-progress` | Force progress bars on or off (default: on when `stderr` is a terminal). |
| `-v`, `--verbose` | Enable debug logging. |

## Outputs

Running the pipeline writes the following artifacts to `--output-dir`:

* **`reassortment_calls.tsv`**: Per-assembly summary containing `status` (`Reassortant (High Confidence)`, `Candidate / Inconclusive`, `Non-Reassortant`, or `Not Analysed` when fewer than two of the assembly's segments had a tree), `reason`, `mapped_segments`, `analysed_segments`, `unanalysed_segments`, `backbone_segments`, `discordant_segments`, `concordance_groups`, `partition_ambiguous`, `max_ufboot_support`, `max_patristic_divergence`, `min_knn_overlap`, `min_spearman_rho`, `mapping_resolution_flag`, closest backbone/discordant neighbor annotations, and metadata fields.
* **`pairwise_metrics.tsv`**: Detailed per-assembly, per-segment-pair metrics combining k-NN overlap, Spearman $\rho$, median cross-segment patristic divergence, and `.ufboot` split conflict frequencies.
* **`subtrees/subtree_manifest.tsv`** & **`subtrees/<ASSEMBLY>/*.nwk`**: Pruned Newick subtrees for flagged assemblies (each discordant segment plus a representative backbone segment) preserving local and cross-segment context tips for tanglegram inspection.

## Testing

Run the full unit and end-to-end integration test suite:

```bash
pytest -v
```