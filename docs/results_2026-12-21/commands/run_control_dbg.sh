set -e
cd /home/jpereira/reassortment_detector
PYTHONPATH=/home/jpereira/reassortment_detector/src \
/home/jpereira/reassortment_detector/.venv/bin/python -m reassortment_detector.cli \
  -m /home/jpereira/reassortment_detector/data/subsets/members_10pct.tsv \
  -o /tmp/claude-1000/s/981182687788/scratchpad/out_control_dbg \
  -s MP=/home/jpereira/reassortment_detector/data/raw/trees/MP.contree,/home/jpereira/reassortment_detector/data/raw/trees/MP.ufboot \
  -s NS=/home/jpereira/reassortment_detector/data/raw/trees/NS.treefile,/home/jpereira/reassortment_detector/data/raw/trees/NS.ufboot \
  -c /home/jpereira/reassortment_detector/config/default_config.yaml \
  -p standard_95 --control-segment MP --since 2024 -j 7 --no-progress -v
