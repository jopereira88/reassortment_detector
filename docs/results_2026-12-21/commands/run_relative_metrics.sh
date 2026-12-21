set -e
cd /home/jpereira/reassortment_detector
PY=/home/jpereira/reassortment_detector/.venv/bin/python
export PYTHONPATH=/home/jpereira/reassortment_detector/src

# Needs a pairwise table carrying conflict_split_size, i.e. one written after
# the splits stage began emitting it. data/results/out_allyears was regenerated
# for exactly this reason; see the README.
$PY scripts/relative_metrics.py \
  --pairwise data/results/out_allyears/pairwise_metrics.tsv \
  --metadata data/subsets/members_10pct.tsv \
  --trees-dir data/raw/trees \
  --radius 0.02 \
  --output data/results/relative_metrics.tsv

cd scripts
# Cuts are quantile-matched to the absolute pair (breadth <= 5, depth >= 0.5):
# relative_breadth <= 0.1932 keeps the same narrowest 30.3% of conflicts, and
# relative_depth >= 7.7622 the same deepest 29.9%, so the screens read like for
# like rather than differing in stringency.
$PY year_window_screen.py \
  --pairwise ../data/results/out_allyears/pairwise_metrics.tsv \
  --metadata ../data/subsets/members_10pct.tsv \
  --depth-table ../data/results/relative_metrics.tsv \
  --depth-column relative_depth --depth 7.7622 \
  --breadth-column relative_breadth --breadth 0.1932 \
  --output ../data/results/year_window_screen_relative.tsv
