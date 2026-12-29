"""The data (unchanged since v2) and the name of this run: one name, one checkpoint folder and one W&B curve per algorithm."""
import os
SPLIT = 'baseline-mixed-v3'
DATA_TAG = 'data-v3'
ALGO = os.environ.get('RL_ALGO', '')  # set by run_rl.sh
if not ALGO:
    raise SystemExit('Set RL_ALGO (start with: bash run_rl.sh <algorithm>)')
RUN_TAG = 'baseline-mixed-' + ALGO.replace('_', '-') + os.getenv('RL_RUN_SUFFIX', '')
TRAIN_COUNT = 1643
VALIDATION_COUNT = 32
MANIFEST_SHA = 'a593e5f6e24ee01804bfb6a588370b42451dc85d63b8042317c09a5593f42be3'
