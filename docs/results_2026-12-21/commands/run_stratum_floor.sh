set -e
cd /home/jpereira/reassortment_detector
PY=/home/jpereira/reassortment_detector/.venv/bin/python

# Floor on the patristic axis (the one the pipeline reports).
$PY scripts/stratum_floor.py \
  --pairwise data/results/out_allyears/pairwise_metrics.tsv \
  --metadata data/subsets/members_10pct.tsv \
  --output data/results/stratum_floor.tsv

# Same, on the topological axis, at quantile-matched cuts: mrca_clade_fraction
# >= 0.3197 and >= 0.9687 are the same top 29.1% and 5.3% of comparisons as
# patristic >= 0.5 and >= 5.0, so the two tables are read like for like.
$PY scripts/stratum_floor.py \
  --pairwise data/results/out_allyears/pairwise_metrics.tsv \
  --metadata data/subsets/members_10pct.tsv \
  --depth-table data/results/depth_cmp_full.tsv \
  --depth-column mrca_clade_fraction \
  --breadth 500 5 1 --depth 0.0 0.3197 0.9687 \
  --output data/results/stratum_floor_mrca.tsv
