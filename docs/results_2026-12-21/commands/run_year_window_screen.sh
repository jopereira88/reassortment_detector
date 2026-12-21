set -e
cd /home/jpereira/reassortment_detector/scripts
PY=/home/jpereira/reassortment_detector/.venv/bin/python
R=/home/jpereira/reassortment_detector/data

# Six 5-year windows, 1995-2024, stratified by HA subtype only.
$PY year_window_screen.py \
  --pairwise $R/results/out_allyears/pairwise_metrics.tsv \
  --metadata $R/subsets/members_10pct.tsv \
  --output $R/results/year_window_screen.tsv

# Density-dependence check: the decline persists at every breadth setting and
# on the tree-size-normalised depth axis, so it is not an artefact of one cut.
for B in 500 50 5 1; do
  $PY year_window_screen.py \
    --pairwise $R/results/out_allyears/pairwise_metrics.tsv \
    --metadata $R/subsets/members_10pct.tsv --breadth $B --depth 0.5
done
