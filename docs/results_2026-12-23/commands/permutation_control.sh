set -euo pipefail
cd /home/joao/reassortment_detector
PY=.venv/bin/python
TREES=data/raw/trees
SUBSET=data/subsets/members_10pct.tsv
OUT=data/results/permutation_control
export PYTHONPATH=/home/joao/reassortment_detector/src
SEGS=()
for seg in HA MP NA NP PA PB1 PB2; do SEGS+=(-s "$seg=$TREES/$seg.contree,$TREES/$seg.ufboot"); done
SEGS+=(-s "NS=$TREES/NS.treefile,$TREES/NS.ufboot")
$PY -m reassortment_detector.cli -m "$SUBSET" -o "$OUT" "${SEGS[@]}" \
  -c config/default_config.yaml -p standard_95 -j 4 --no-progress \
  --permute-segment NS --permute-segment MP \
  --permute-seed 20251215 --permute-seed 20251216 --permute-seed 20251217
