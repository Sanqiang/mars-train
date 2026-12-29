"""Checkpoints without B2: the same calls as mixed_b2.Store, but everything stays in /storage.

v2r1 only validates and cleans up when it has a B2 store. A run without the B2 keys would never be validated and would keep every checkpoint
(about 8 GB each). With this store it behaves the same: the best checkpoint and the last two stay, the others go."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from mixed_b2 import DATA, keep_steps, require, verify_data


def write(path, blob):
    """On the disk before the rename: a machine that dies leaves the old file or the new one, never an empty one."""
    temp = path.with_name(path.name + '.part')
    with open(temp, 'wb') as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


class LocalStore:
    def __init__(self, root, archive=os.getenv('RL_STORAGE', '/storage') + '/archive'):
        self.root, self.archive = Path(root), Path(archive)
        self.file = self.root / 'rewards.json'  # step -> validation reward, or null for a checkpoint that was not validated

    def scores(self):
        try:
            return {int(k): v for k, v in json.loads(self.file.read_text()).items()}
        except FileNotFoundError:
            return {}

    def note(self, step, value):
        write(self.file, json.dumps({**self.scores(), step: value}, sort_keys=True).encode())

    def steps(self):
        return sorted(int(m[1]) for p in self.root.glob('step_*') if (m := re.fullmatch(r'step_([1-9][0-9]*)', p.name)) and (p / 'trainer_state.pt').is_file())

    def reward(self, step):
        return self.scores().get(step)

    def finalized(self, step):
        return step in self.scores()

    def upload_step(self, path):
        """Nothing to upload. A checkpoint that will not be validated is complete now; the others wait for rank()."""
        marker = json.loads((Path(path) / 'b2-staged.json').read_text())
        require(Path(path).name == f"step_{marker['step']}", 'Mismatched staging marker')
        if marker.get('validation_skipped') and not self.finalized(marker['step']):
            self.note(marker['step'], None)

    def rank(self, step, value):
        keep_steps({step: value})  # refuses a value that is no reward
        self.note(step, value)
        self.prune()

    def prune(self):
        have, scores = self.steps(), self.scores()
        if any(s not in scores for s in have):  # one is still being validated: decide when its score is known
            return
        for step in set(have) - keep_steps({s: scores[s] for s in have}):
            trash = self.root / f'.released-step_{step}'
            os.rename(self.root / f'step_{step}', trash)  # first the name: a delete that is cut short must not leave half a checkpoint
            shutil.rmtree(trash)

    def release(self, root, step):
        """The B2 store frees the disk here. This copy is the only one."""

    def restore(self, root):
        for p in Path(root).glob('.*'):  # left behind when the machine was stopped
            if re.fullmatch(r'[.](step_\d+[.]partial-.*|released-step_\d+)', p.name) and p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
        steps = self.steps()
        require(all(self.finalized(s) for s in steps[:-1]), 'An older validation is incomplete')
        return steps[-1] if steps else None

    def dataset(self, root):
        data = {name: (Path(root) / name).read_bytes() for name in DATA}
        verify_data(data)
        return data

    # ---- the archive of prompts, summaries and judgements (mixed_archive) and the key-fact lists (mixed_keyfacts)

    def put(self, key, blob):
        path = self.archive / key
        path.parent.mkdir(parents=True, exist_ok=True)
        require(not path.exists() or path.read_bytes() == blob, 'Archive file exists with other contents: ' + key)
        write(path, blob)
        return [hashlib.sha256(blob).hexdigest(), len(blob), 'local']

    def head(self, key):
        path = self.archive / key
        return {'ContentLength': path.stat().st_size} if path.is_file() else None

    def read(self, key, version=None):
        return (self.archive / key).read_bytes()

    def keys(self, sub=''):
        base = self.archive
        return iter(sorted(k for p in base.rglob('*') if p.is_file() and (k := p.relative_to(base).as_posix()).startswith(sub)) if base.exists() else ())
