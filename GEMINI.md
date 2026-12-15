# Project Handover: `reassortment_detector`

## 1. Project Overview
A modular, taxon-agnostic Python pipeline to detect inter-segmental reassortment (recombination) in segmented viruses using **IQ-TREE 3** phylogenetic outputs (`.contree` and `.ufboot`) and sequence-to-assembly metadata.

## 2. Coding Standards & Environment
- **Language:** All code, variable names, function names, docstrings, and comments MUST be written in **English**.
- **Docstrings:** Use **NumPy docstring format** for all modules, classes, and functions.
- **Architecture:** Strict separation between CLI parsing/orchestration (`cli.py`) and core scientific logic (`core/`). Keep the core engine taxon-agnostic and memory-efficient.
- **Parallelism:** Stage-level work units (one per segment, or one per segment pair) are dispatched through `parallel.map_tasks`, which forks workers so large read-only inputs are shared copy-on-write. Functions dispatched to workers must live at module level and read their large inputs from `parallel.get_worker_state`; only small descriptors and result records may be pickled.
- **Progress:** Every long-running stage reports through `progress.ProgressBar` or `progress.iter_with_progress`, which draw to `stderr` on a terminal and log periodically otherwise. Stages pass `(stage_index, stage_count)` from `progress.PIPELINE_STAGES`.
- **Result fidelity:** Performance work must not change results. Collapsing indistinguishable assemblies onto weighted unit classes and replaying bootstrap replicates from the encoded forest are both exactness-preserving; anything comparable must be pinned in `tests/test_equivalence.py` against a per-assembly reference implementation.
- **Core Dependencies:** `treeswift`, `numpy`, `scipy`, `pandas`, `pyyaml`.

## 3. Repository Structure (Already Created)
```text
reassortment_detector/
├── config/
│   └── default_config.yaml
├── data/
│   ├── raw/
│   └── results/
├── src/
│   └── reassortment_detector/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── progress.py
│       ├── parallel.py
│       ├── io/
│       │   ├── __init__.py
│       │   ├── metadata.py
│       │   ├── forest.py
│       │   └── trees.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── distances.py
│       │   ├── splits.py
│       │   ├── matrix.py
│       │   └── classifier.py
│       └── reporting/
│           ├── __init__.py
│           ├── tables.py
│           └── subtrees.py
├── tests/
│   ├── fixtures/
│   ├── test_metadata.py
│   ├── test_distances.py
│   └── test_splits.py
├── pyproject.toml
├── .gitignore
└── README.md
```

## 4. Input Specifications
### Metadata Table
- **Delimiter:** Tab (`\t`).
- **Columns:** `organism; cluster_number; centroid; accession; assembly; segment; genotype; ha_subtype; na_subtype; host; country; collection_date; length; identity_to_centroid`
- **Critical Constraint:** All sequences are pre-clustered and already have `identity_to_centroid > 99%`. Do **not** filter by 95% or 90% identity during ingestion. Use `identity_to_centroid` purely as metadata (e.g., to flag `is_exact_match` when `accession == centroid` or `identity_to_centroid == 100.0`).
- **Edge Cases:**
  - Drop rows with missing/empty `assembly`.
  - For duplicate `(assembly, segment)` pairs, apply deterministic tie-breaking: (1) highest `identity_to_centroid`, (2) longest `length`, and flag `ambiguous_segment = True`.
  - Filter out assemblies with fewer than 2 mapped segments.

### Phylogenetic Trees (IQ-TREE 3)
- `.contree` (consensus tree) and `.ufboot` (ultrafast bootstrap replicates) per segment.
- Tips correspond to `centroid` IDs. Reconcile any IQ-TREE character sanitization (e.g., spaces/`:` replaced by `_`) against metadata `centroid` values.

## 5. Algorithmic Pipeline
1. **Mapping (`io/metadata.py` & `io/trees.py`):**
   - Do **not** physically duplicate tips in trees.
   - Build two in-memory indices:
     - `assembly_to_tips`: `dict[assembly_id, dict[segment, centroid_id]]`
     - `tip_to_assemblies`: `dict[segment, dict[centroid_id, set[assembly_id]]]`
   - Assemblies sharing the same `centroid` in a segment have effective patristic distance $d = 0$.

2. **Dual-Metric Screening (`core/distances.py`):**
   - Compute unrooted patristic distance matrices from `.contree` per segment.
   - **Mandatory:** Always evaluate **both** metrics together for every assembly across each segment pair $(S_i, S_j)$:
     - **k-NN overlap** (e.g., Jaccard index of $k$ nearest neighbors) to capture local clade shifts.
     - **Spearman rank correlation ($\rho$)** across the full distance vector to capture global lineage shifts and neutralize evolutionary rate differences / long-branch outliers.
   - Flag candidate assemblies where either k-NN overlap or Spearman $\rho$ falls below configured thresholds.

3. **Bootstrap Confirmation (`core/splits.py`, `io/forest.py`):**
   - For candidate assemblies, evaluate topological incongruence across `.ufboot` replicates.
   - `.ufboot` files are streamed one replicate at a time and encoded as postorder token arrays (`BootstrapForest`); the parsed trees are discarded. Replaying the tokens reproduces the original traversal exactly.
   - Extract supported bipartitions (splits) and project them from `centroid` space to **unit-class** space (assemblies sharing a tip in both compared segments, carrying their count as a weight), which is equivalent to `assembly` space for every split-based quantity.
   - Calculate the fraction of bootstrap tree pairs exhibiting incompatible splits for each assembly.

4. **Adjustable Thresholds (`config/default_config.yaml`):**
   - All phylogenetic support and conflict classification thresholds MUST be configurable, supporting tiered stringency profiles at **99%**, **95%**, and **90%** (e.g., UFBoot split support, branch collapse threshold, and conflict confidence tiers).

5. **Aggregation & Classification (`core/matrix.py` & `core/classifier.py`):**
   - Build a symmetric $K \times K$ conflict matrix per assembly across all segments.
   - Partition segments into **backbone** (mutually concordant) vs. **discordant segment(s)**.
   - Classify each assembly: `Reassortant (High Confidence)`, `Candidate / Inconclusive`, or `Non-Reassortant`.

6. **Reporting (`reporting/tables.py` & `reporting/subtrees.py`):**
   - Export `reassortment_calls.tsv` with status, discordant segments, UFBoot support, k-NN/Spearman scores, mapping resolution flags, and parent clade metadata (`host`, `country`, `collection_date`, `genotype`, `ha_subtype`, `na_subtype`).
   - Export pruned subtrees for flagged assemblies for tanglegram inspection.

## 6. Recommended Development Order
1. Populate `pyproject.toml`, `.gitignore`, and `config/default_config.yaml`.
2. Implement `config.py` (dataclass loader/validator).
3. Implement `io/metadata.py` and `tests/test_metadata.py`.
4. Implement `io/trees.py` (TreeSwift wrapper + tip name reconciliation).
5. Implement `core/distances.py` (patristic matrix + k-NN + Spearman) and `tests/test_distances.py`.
6. Implement `core/splits.py` (`.ufboot` split incompatibility) and `tests/test_splits.py`.
7. Implement `core/matrix.py`, `core/classifier.py`, `reporting/`, and `cli.py`.
