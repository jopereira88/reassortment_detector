#!/usr/bin/env bash
# Regenerate the heavy results behind docs/call_quality_plan.md, rebuilding only
# what is missing, in dependency order.
#
# Stages, in order (each rebuilds only if its outputs are missing or stale):
#
#   subset    data/subsets/members_10pct.tsv        from data/raw/members.tsv
#   pipeline  <results>/out_allyears/               full pipeline, all years
#   depth     <results>/depth_cmp_full.tsv          topological depth per conflict
#   relative  <results>/relative_metrics.tsv        density-relative breadth/depth
#   floor     <results>/stratum_floor{,_mrca}.tsv   per-stratum floor tables
#   screens   <results>/year_window_screen{,_relative}.tsv
#
# Optional, slow, never run unless asked:
#   --rarefaction      matched-n draws, all subtypes   -> <results>/rarefaction
#   --rarefaction-h3   the same, H3 only               -> <results>/rarefaction_H3
#   --permutation      step 4 null control, NS and MP  -> <results>/permutation_control
#
# The permutation control is the slowest thing here (hours, not an hour): the
# shuffle destroys the tip sharing that unit-class collapsing relies on, so a
# permuted pair costs an order of magnitude more than a real one. Its small
# tables are tracked under docs/; its per-assembly null tables are tens of
# megabytes per run and are not.
#
# A stage that rebuilds forces every later stage to rebuild too, because a
# downstream table built from a different upstream table is exactly how a stale
# baseline goes unnoticed. A stage that is present is checked against the commit
# recorded when it was built, and warned about if the code it depends on has
# changed since.
#
# Screening changed on 2026-12-24: candidate_rule is knn_only and the k-NN cut
# is 0.37, so tables built from here on will NOT match the snapshots under
# docs/results_2026-12-21/ or docs/results_2026-12-23/, which were built under
# the old disjunction at 0.50. To reproduce those, run with a config carrying
# candidate_rule: "knn_or_spearman" and knn_overlap_threshold: 0.50. The
# permutation control's own tables are unaffected: the shuffle and the metrics
# it quantiles do not depend on the candidate rule.
#
# The inputs this cannot regenerate are data/raw/members.tsv and the consensus
# and bootstrap trees in data/raw/trees; it stops and names any that are absent.
#
# Usage:
#   scripts/regenerate_results.sh [--dry-run] [--force STAGE]... [--jobs N]
#                                 [--results-dir DIR] [--subset FILE]
#                                 [--rarefaction] [--rarefaction-h3]
#                                 [--permutation]
#   STAGE is one of: subset pipeline depth relative floor screens all

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PY="${PY:-$REPO/.venv/bin/python}"
RESULTS="data/results"
SUBSET="data/subsets/members_10pct.tsv"
RAW_MEMBERS="data/raw/members.tsv"
TREES="data/raw/trees"
CONFIG="config/default_config.yaml"
PROFILE="standard_95"
JOBS=6
SEED=20251215
FRACTION=0.10
DRY=0
FORCE=" "
RARE=0
RARE_H3=0
PERM=0
BUILT=" "
STALE=0
MISSING_INPUTS=0
export PYTHONPATH="$REPO/src"

# Cuts the committed tables were produced with. The topological and relative
# cuts are quantile-matched to the absolute pair (breadth <=5, depth >=0.5); see
# the plan section "Year windows, density, and rarefaction".
MRCA_CUTS_BREADTH="500 5 1"
MRCA_CUTS_DEPTH="0.0 0.3197 0.9687"
REL_DEPTH=7.7622
REL_BREADTH=0.1932
RADIUS=0.02

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --force) FORCE+="${2:?--force needs a stage name} "; shift ;;
    --jobs) JOBS="${2:?--jobs needs a number}"; shift ;;
    --results-dir) RESULTS="${2:?--results-dir needs a path}"; shift ;;
    --subset) SUBSET="${2:?--subset needs a path}"; shift ;;
    --rarefaction) RARE=1 ;;
    --rarefaction-h3) RARE_H3=1 ;;
    --permutation) PERM=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

for s in $FORCE; do
  case "$s" in
    subset|pipeline|depth|relative|floor|screens|all) ;;
    *) echo "unknown stage for --force: $s" >&2; exit 2 ;;
  esac
done

forced() { [[ "$FORCE" == *" all "* || "$FORCE" == *" $1 "* ]]; }

# Print and (unless --dry-run) execute one command.
run() {
  echo "    \$ $*"
  [[ $DRY -eq 1 ]] && return 0
  "$@"
}

# must_build STAGE "DEPS" OUTPUT... -> 0 and sets WHY if the stage has to run.
# DEPS are the stages this one is built from; if any was rebuilt in this run the
# stage must be too. Floor and screens are siblings, so rebuilding one leaves the
# other alone.
must_build() {
  local stage=$1 deps=$2; shift 2
  if forced "$stage"; then WHY="forced"; return 0; fi
  local d
  for d in $deps; do
    if [[ "$BUILT" == *" $d "* ]]; then WHY="$d was rebuilt"; return 0; fi
  done
  local f
  for f in "$@"; do
    [[ -s "$f" ]] || { WHY="missing $f"; return 0; }
  done
  return 1
}

# require FILE... -> note an input this script cannot regenerate.
require() {
  local f
  for f in "$@"; do
    if [[ ! -e "$f" ]]; then
      echo "    MISSING INPUT: $f" >&2
      MISSING_INPUTS=$((MISSING_INPUTS + 1))
    fi
  done
  if [[ $MISSING_INPUTS -gt 0 && $DRY -eq 0 ]]; then
    echo "stopping: the inputs above are not in the repository and cannot be regenerated." >&2
    exit 2
  fi
}

require_trees() {
  local seg
  for seg in HA MP NA NP PA PB1 PB2; do
    require "$TREES/$seg.contree" "$TREES/$seg.ufboot"
  done
  require "$TREES/NS.treefile" "$TREES/NS.ufboot"
}

segment_args() {
  local seg args=()
  for seg in HA MP NA NP PA PB1 PB2; do
    args+=(-s "$seg=$TREES/$seg.contree,$TREES/$seg.ufboot")
  done
  # NS ships a .treefile rather than a .contree.
  args+=(-s "NS=$TREES/NS.treefile,$TREES/NS.ufboot")
  printf '%s\n' "${args[@]}"
}

PROV="$RESULTS/.provenance"

write_provenance() {
  local stage=$1; shift
  [[ $DRY -eq 1 ]] && return 0
  mkdir -p "$PROV"
  local dirty
  dirty=$(git status --porcelain -- "$@" | wc -l | tr -d ' ')
  printf 'commit=%s dirty=%s date=%s\n' \
    "$(git rev-parse HEAD)" "$([[ $dirty -gt 0 ]] && echo 1 || echo 0)" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$PROV/$stage"
}

# check_provenance STAGE PATH... -> warn if the stage's code moved since it ran.
check_provenance() {
  local stage=$1; shift
  local f="$PROV/$stage" commit
  if [[ ! -f "$f" ]]; then
    echo "    note: no provenance recorded (built before this script existed)"
    return 0
  fi
  commit=$(sed -n 's/^commit=\([^ ]*\).*/\1/p' "$f")
  if ! git cat-file -e "${commit}^{commit}" 2>/dev/null; then
    echo "    note: built at commit $commit, which this repository does not have"
    return 0
  fi
  # Against the working tree, not HEAD, so uncommitted edits count too.
  if ! git diff --quiet "$commit" -- "$@"; then
    echo "    WARNING: code this stage depends on changed since commit ${commit:0:8};"
    echo "             rebuild with --force $stage"
    STALE=1
  else
    echo "    built at ${commit:0:8}, code unchanged since"
  fi
}

SUMMARY=()
done_stage() { SUMMARY+=("$1: $2"); }

# --------------------------------------------------------------------------
echo "regenerate_results: results in $RESULTS, subset $SUBSET$([[ $DRY -eq 1 ]] && echo '  [dry run]')"
[[ -x "$PY" ]] || { echo "interpreter not found: $PY (set PY=...)" >&2; exit 2; }

# --- subset ---------------------------------------------------------------
echo "[subset]"
if must_build subset "" "$SUBSET"; then
  echo "  building: $WHY"
  require "$RAW_MEMBERS"
  [[ $DRY -eq 1 ]] || mkdir -p "$(dirname "$SUBSET")"
  run "$PY" scripts/make_subset.py --metadata "$RAW_MEMBERS" --output "$SUBSET" \
    --fraction "$FRACTION" --seed "$SEED"
  write_provenance subset scripts/make_subset.py
  BUILT+="subset "; done_stage subset "built ($WHY)"
else
  echo "  present"; check_provenance subset scripts/make_subset.py
  done_stage subset present
fi

# --- pipeline -------------------------------------------------------------
echo "[pipeline]"
OUT="$RESULTS/out_allyears"
PIPE_WATCH=(src config)
STALE_FORMAT=0
if [[ -s "$OUT/pairwise_metrics.tsv" ]] \
   && ! head -1 "$OUT/pairwise_metrics.tsv" | tr '\t' '\n' | grep -qx conflict_split_size; then
  STALE_FORMAT=1
fi
if [[ $STALE_FORMAT -eq 1 ]] && ! forced pipeline && ! forced all; then
  WHY="$OUT predates conflict_split_size and is stale"
  MUST=1
elif must_build pipeline "subset" "$OUT/pairwise_metrics.tsv" "$OUT/reassortment_calls.tsv"; then
  MUST=1
else
  MUST=0
fi
if [[ $MUST -eq 1 ]]; then
  echo "  building: $WHY"
  require_trees; require "$CONFIG"
  if [[ -d "$OUT" && $DRY -eq 0 ]]; then
    aside="${OUT}_replaced_$(date -u +%Y%m%dT%H%M%SZ)"
    echo "    moving existing $OUT aside to $aside"
    mv "$OUT" "$aside"
  elif [[ -d "$OUT" ]]; then
    echo "    (would move existing $OUT aside, not delete it)"
  fi
  mapfile -t SEGS < <(segment_args)
  run "$PY" -m reassortment_detector.cli -m "$SUBSET" -o "$OUT" "${SEGS[@]}" \
    -c "$CONFIG" -p "$PROFILE" --skip-subtrees -j "$JOBS" --no-progress
  write_provenance pipeline "${PIPE_WATCH[@]}"
  BUILT+="pipeline "; done_stage pipeline "built ($WHY)"
else
  echo "  present"; check_provenance pipeline "${PIPE_WATCH[@]}"
  done_stage pipeline present
fi

# --- depth ----------------------------------------------------------------
echo "[depth]"
DEPTH_WATCH=(src/reassortment_detector/core/depth.py scripts/compare_depth_measures.py)
if must_build depth "pipeline" "$RESULTS/depth_cmp_full.tsv"; then
  echo "  building: $WHY"
  require_trees
  run "$PY" scripts/compare_depth_measures.py \
    --pairwise "$OUT/pairwise_metrics.tsv" --metadata "$SUBSET" \
    --trees-dir "$TREES" --output "$RESULTS/depth_cmp_full.tsv"
  write_provenance depth "${DEPTH_WATCH[@]}"
  BUILT+="depth "; done_stage depth "built ($WHY)"
else
  echo "  present"; check_provenance depth "${DEPTH_WATCH[@]}"
  done_stage depth present
fi

# --- relative -------------------------------------------------------------
echo "[relative]"
REL_WATCH=(src/reassortment_detector/core/density.py src/reassortment_detector/core/depth.py scripts/relative_metrics.py)
if must_build relative "pipeline" "$RESULTS/relative_metrics.tsv"; then
  echo "  building: $WHY"
  require_trees
  run "$PY" scripts/relative_metrics.py \
    --pairwise "$OUT/pairwise_metrics.tsv" --metadata "$SUBSET" \
    --trees-dir "$TREES" --radius "$RADIUS" --output "$RESULTS/relative_metrics.tsv"
  write_provenance relative "${REL_WATCH[@]}"
  BUILT+="relative "; done_stage relative "built ($WHY)"
else
  echo "  present"; check_provenance relative "${REL_WATCH[@]}"
  done_stage relative present
fi

# --- floor ----------------------------------------------------------------
echo "[floor]"
FLOOR_WATCH=(scripts/stratum_floor.py scripts/_intervals.py)
if must_build floor "pipeline depth" "$RESULTS/stratum_floor.tsv" "$RESULTS/stratum_floor_mrca.tsv"; then
  echo "  building: $WHY"
  run "$PY" scripts/stratum_floor.py --pairwise "$OUT/pairwise_metrics.tsv" \
    --metadata "$SUBSET" --output "$RESULTS/stratum_floor.tsv"
  # shellcheck disable=SC2086
  run "$PY" scripts/stratum_floor.py --pairwise "$OUT/pairwise_metrics.tsv" \
    --metadata "$SUBSET" --depth-table "$RESULTS/depth_cmp_full.tsv" \
    --depth-column mrca_clade_fraction \
    --breadth $MRCA_CUTS_BREADTH --depth $MRCA_CUTS_DEPTH \
    --output "$RESULTS/stratum_floor_mrca.tsv"
  write_provenance floor "${FLOOR_WATCH[@]}"
  BUILT+="floor "; done_stage floor "built ($WHY)"
else
  echo "  present"; check_provenance floor "${FLOOR_WATCH[@]}"
  done_stage floor present
fi

# --- screens --------------------------------------------------------------
echo "[screens]"
SCREEN_WATCH=(scripts/year_window_screen.py scripts/_intervals.py)
if must_build screens "pipeline relative" "$RESULTS/year_window_screen.tsv" "$RESULTS/year_window_screen_relative.tsv"; then
  echo "  building: $WHY"
  run "$PY" scripts/year_window_screen.py --pairwise "$OUT/pairwise_metrics.tsv" \
    --metadata "$SUBSET" --output "$RESULTS/year_window_screen.tsv"
  run "$PY" scripts/year_window_screen.py --pairwise "$OUT/pairwise_metrics.tsv" \
    --metadata "$SUBSET" --depth-table "$RESULTS/relative_metrics.tsv" \
    --depth-column relative_depth --depth "$REL_DEPTH" \
    --breadth-column relative_breadth --breadth "$REL_BREADTH" \
    --output "$RESULTS/year_window_screen_relative.tsv"
  write_provenance screens "${SCREEN_WATCH[@]}"
  BUILT+="screens "; done_stage screens "built ($WHY)"
else
  echo "  present"; check_provenance screens "${SCREEN_WATCH[@]}"
  done_stage screens present
fi

# --- rarefaction (opt-in, slow) -------------------------------------------
rarefaction() {
  local name=$1; shift
  local dir="$RESULTS/$name"
  echo "[$name]  (slow: about an hour; finished draws are skipped, so it resumes)"
  require_trees; require "$CONFIG"
  run "$PY" scripts/rarefy_windows.py make --metadata "$SUBSET" --outdir "$dir" \
    --trees-dir "$TREES" --config "$CONFIG" --python "$PY" --jobs "$JOBS" "$@"
  if [[ $DRY -eq 1 ]]; then
    echo "    \$ bash $dir/run_all.sh"
  else
    bash "$dir/run_all.sh"
  fi
  run "$PY" scripts/rarefy_windows.py collect --outdir "$dir" --reference-dir "$RESULTS"
  echo "    to redo draws already finished, delete $dir/runs first"
  done_stage "$name" "ran"
}
[[ $RARE -eq 1 ]] && rarefaction rarefaction
[[ $RARE_H3 -eq 1 ]] && rarefaction rarefaction_H3 --ha H3

# --- permutation control (opt-in, very slow) ------------------------------
# Step 4 of the forward plan. One run per segment and seed; the trees are loaded
# once for all of them, which is why this is a single invocation rather than a
# loop. Within-stratum shuffle: see the plan section "Permutation control".
permutation() {
  local dir="$RESULTS/permutation_control"
  echo "[permutation]  (very slow: hours. Shuffling destroys unit-class collapsing)"
  require_trees; require "$CONFIG"
  mapfile -t SEGS < <(segment_args)
  run "$PY" -m reassortment_detector.cli -m "$SUBSET" -o "$dir" "${SEGS[@]}" \
    -c "$CONFIG" -p "$PROFILE" -j "$JOBS" --no-progress \
    --permute-segment NS --permute-segment MP \
    --permute-seed 20251215 --permute-seed 20251216 --permute-seed 20251217
  write_provenance permutation src/reassortment_detector/core/controls.py
  done_stage permutation "ran"
}
[[ $PERM -eq 1 ]] && permutation

# --- summary --------------------------------------------------------------
echo
echo "summary$([[ $DRY -eq 1 ]] && echo ' (dry run, nothing executed)')"
for line in "${SUMMARY[@]}"; do echo "  $line"; done
if [[ $STALE -eq 1 ]]; then
  echo "  at least one present table is older than the code it depends on (see WARNING)"
fi
if [[ $MISSING_INPUTS -gt 0 ]]; then
  echo "  $MISSING_INPUTS required input(s) missing (see MISSING INPUT)"
  exit 2
fi
exit 0
