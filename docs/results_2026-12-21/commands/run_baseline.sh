set -e
cd /tmp/claude-1000/s/981182687788/scratchpad/baseline
PYTHONPATH=/tmp/claude-1000/s/981182687788/scratchpad/baseline/src \
/home/jpereira/reassortment_detector/.venv/bin/python -m reassortment_detector.cli \
  -m /home/jpereira/reassortment_detector/data/subsets/members_10pct.tsv \
  -o /tmp/claude-1000/s/981182687788/scratchpad/out_baseline \
  -s MP=/home/jpereira/reassortment_detector/data/raw/trees/MP.contree,/home/jpereira/reassortment_detector/data/raw/trees/MP.ufboot \
  -s NS=/home/jpereira/reassortment_detector/data/raw/trees/NS.treefile,/home/jpereira/reassortment_detector/data/raw/trees/NS.ufboot \
  -s NP=/home/jpereira/reassortment_detector/data/raw/trees/NP.contree,/home/jpereira/reassortment_detector/data/raw/trees/NP.ufboot \
  -c /home/jpereira/reassortment_detector/config/default_config.yaml \
  -p standard_95 --skip-subtrees -j 7 --no-progress
