#!/usr/bin/env python3
"""rl_store.LocalStore: which checkpoints stay, and what a restart finds.
  python tests/test_store.py"""
import json, os, sys, tempfile, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'meeting'))
os.environ['RL_ALGO'] = 'gspo'
for name in ('botocore', 'botocore.exceptions'):  # not installed here, and not used by the local store
    sys.modules[name] = types.ModuleType(name)
for name in ('ClientError SSLError ConnectionClosedError ReadTimeoutError EndpointConnectionError ResponseStreamingError ConnectTimeoutError '
             'IncompleteReadError').split():
    setattr(sys.modules['botocore.exceptions'], name, type(name, (Exception,), {}))
from rl_store import LocalStore
import mixed_split

failures = 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


def write(root, step, validate):
    """What train_rl._write_checkpoint leaves behind."""
    p = root / f'step_{step}'
    p.mkdir()
    (p / 'trainer_state.pt').write_text('state')
    (p / 'b2-staged.json').write_text(json.dumps(dict(step=step, validation_skipped=not validate)))
    return p


check('the run is named after the algorithm', mixed_split.RUN_TAG == 'baseline-mixed-gspo', mixed_split.RUN_TAG)
with tempfile.TemporaryDirectory() as t:
    root = Path(t) / 'run'
    root.mkdir()
    s = LocalStore(root, Path(t) / 'archive')
    check('a new run starts from nothing', s.restore(root) is None and s.steps() == [])
    rewards = {20: 0.70, 40: 0.74, 60: 0.72, 80: 0.71}
    for step in range(5, 85, 5):  # as save_and_score and score_and_archive call it
        path = write(root, step, step in rewards)
        s.upload_step(path)
        if step in rewards:
            check(f'step {step} is not final before its score', not s.finalized(step))
            s.rank(step, rewards[step])
        else:
            s.prune()
        s.release(root, step)
    check('the best and the last two stay', s.steps() == [40, 75, 80], s.steps())
    check('the score of a removed checkpoint is still known', s.reward(20) == 0.70)
    check('a restart goes on from the last one', LocalStore(root, Path(t) / 'archive').restore(root) == 80)
    write(root, 85, False)  # the machine stopped before upload_step
    (root / '.step_90.partial-x').mkdir()
    s = LocalStore(root, Path(t) / 'archive')
    check('a checkpoint without a note is found, half-written ones are removed', s.restore(root) == 85 and not list(root.glob('.step_*')))
    check('it counts as not final, so the trainer validates it first', not s.finalized(85))
    s.prune()
    check('nothing is removed while a score is missing', s.steps() == [40, 75, 80, 85], s.steps())
    s.rank(85, 0.75)
    check('a new best one', s.steps() == [80, 85], s.steps())
    try:
        s.rank(85, float('nan'))
        check('a score that is no number is refused', False)
    except RuntimeError:
        check('a score that is no number is refused', s.reward(85) == 0.75)
    real, synced = os.fsync, []
    os.fsync = lambda n: (synced.append(json.loads((s.root / 'rewards.json').read_text()).get('90')), real(n))
    s.note(90, 0.5)
    os.fsync = real
    check('a score is on the disk before it replaces the old file', synced == [None] and s.reward(90) == 0.5, synced)
    digest, size, where = s.put('experiments/x/a.gz', b'abc')
    check('archive: written, found, read', size == 3 and s.head('experiments/x/a.gz') and s.read('experiments/x/a.gz') == b'abc' and list(s.keys('experiments/')) == ['experiments/x/a.gz'])
    s.put('experiments/x/a.gz', b'abc')
    try:
        s.put('experiments/x/a.gz', b'other')
        check('archive: never overwritten', False)
    except RuntimeError:
        check('archive: never overwritten', s.read('experiments/x/a.gz') == b'abc')

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
