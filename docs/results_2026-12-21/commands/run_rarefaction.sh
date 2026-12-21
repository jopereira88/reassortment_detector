set -e
cd /home/jpereira/reassortment_detector
PY=/home/jpereira/reassortment_detector/.venv/bin/python

# Five windows (2000-2024) x three seeds, n = 240 per draw (the smallest window,
# 2000-2004, holds 243). 1995-1999 holds only 75 and is left out rather than
# forcing n down for every other window. ~4 min per draw, dominated by loading
# the bootstrap forests, so the full batch is about an hour.
$PY scripts/rarefy_windows.py make \
  --metadata data/subsets/members_10pct.tsv \
  --outdir data/results/rarefaction \
  --trees-dir data/raw/trees --config config/default_config.yaml \
  --python $PY

bash data/results/rarefaction/run_all.sh     # resumable
$PY scripts/rarefy_windows.py collect --outdir data/results/rarefaction

# Holding subtype fixed (n is that subtype's smallest window):
#   $PY scripts/rarefy_windows.py make ... --ha H3 --outdir data/results/rarefaction_H3
