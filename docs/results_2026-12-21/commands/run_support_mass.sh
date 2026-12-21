set -e
cd /home/jpereira/reassortment_detector
PYTHONPATH=/home/jpereira/reassortment_detector/src \
/home/jpereira/reassortment_detector/.venv/bin/python -m reassortment_detector.cli \
  -m /home/jpereira/reassortment_detector/data/subsets/members_10pct.tsv \
  -o /tmp/claude-1000/s/981182687788/scratchpad/out_support_mass \
  -s MP=/home/jpereira/reassortment_detector/data/raw/trees/MP.contree,/home/jpereira/reassortment_detector/data/raw/trees/MP.ufboot \
  -s NS=/home/jpereira/reassortment_detector/data/raw/trees/NS.treefile,/home/jpereira/reassortment_detector/data/raw/trees/NS.ufboot \
  -s NP=/home/jpereira/reassortment_detector/data/raw/trees/NP.contree,/home/jpereira/reassortment_detector/data/raw/trees/NP.ufboot \
  -c /tmp/claude-1000/s/981182687788/scratchpad/config_support_mass.yaml \
  -p standard_95 --skip-subtrees -j 7 --no-progress
