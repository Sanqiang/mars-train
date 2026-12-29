"""train-data 能不能把 B2 里的东西原样拿回来。不联网：用一个假的 B2，先用训练程序自己的代码把编出来的数据存进去，再让 train-data 下载。
在镜像里运行：/opt/venvs/grpo/bin/python /tests/train_data_check.py [train-data 的位置]"""
import hashlib, io, json, os, runpy, sys, tempfile, types
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

PROGRAM = sys.argv[1] if len(sys.argv) > 1 else '/usr/local/bin/train-data'
sys.path.insert(0, os.environ.setdefault('RL_CODE', '/opt/code/rl/meeting'))


class Bucket:
    """假的 B2：只会训练程序用到的几个动作。"""
    def __init__(self): self.files, self.open, self.calls = {}, True, 0
    def get_bucket_acl(self, Bucket):
        assert self.open, 'train-data 用了只读的密钥没有的权限'
        return dict(Owner=dict(ID='me'), Grants=[dict(Grantee=dict(Type='CanonicalUser', ID='me'))])
    def get_paginator(self, name): return self
    def paginate(self, Bucket, Prefix): return [dict(Contents=[dict(Key=k) for k in sorted(self.files) if k.startswith(Prefix)])]
    def put_object(self, Bucket, Key, Body, Metadata, ContentMD5):
        assert self.open, 'train-data 往 B2 里写了东西'
        self.files[Key] = (bytes(Body), Metadata, len(self.files))
    def head_object(self, Bucket, Key):
        if Key not in self.files:
            raise ClientError(dict(Error=dict(Code='404')), 'HeadObject')
        body, meta, when = self.files[Key]
        return dict(VersionId='1', ContentLength=len(body), Metadata=meta, ETag=hashlib.md5(body).hexdigest(), LastModified=when)
    def delete_object(self, Bucket, Key, VersionId): assert self.open, 'train-data 删了 B2 里的东西'; del self.files[Key]
    def get_object(self, Bucket, Key, VersionId=None): self.calls += 1; return dict(Body=io.BytesIO(self.files[Key][0]))


def run(storage, *what, **env):
    """运行一次 train-data，像在新机器上那样从头加载。返回它的结束语，成功是 None。"""
    for name in ('mixed_b2', 'mixed_keyfacts'):
        sys.modules.pop(name, None)
    sys.argv = ['train-data', *what]
    settings = dict(B2_BUCKET='b', B2_ENDPOINT='s3.us-west-004.backblazeb2.com', B2_KEY_ID='made-up', B2_APPLICATION_KEY='made-up', RL_STORAGE=str(storage))
    os.environ.update({**settings, **env})
    try:
        runpy.run_path(PROGRAM, run_name='__main__')
    except SystemExit as end:
        return str(end)


with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    # 编出来的数据，条数和指纹换成它自己的
    os.environ.update(RL_ALGO='grpo', MIXED_KEYFACTS_DIR=str(t / 'made'))
    import mixed_split
    rows = {name: [dict(transcript=f'{name} 第 {i} 场会议，讨论预算和分工。') for i in range(n)] for name, n in (('train', 5), ('validation', 2))}
    files = {f'{name}.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in group).encode() for name, group in rows.items()}
    files['manifest.json'] = json.dumps(dict(files={name: dict(rows=len(group), sha256=hashlib.sha256(files[f'{name}.jsonl']).hexdigest())
                                                    for name, group in rows.items()})).encode()
    mixed_split.TRAIN_COUNT, mixed_split.VALIDATION_COUNT, mixed_split.MANIFEST_SHA = 5, 2, hashlib.sha256(files['manifest.json']).hexdigest()
    import mixed_b2, mixed_keyfacts
    (t / 'made').mkdir()
    for name, data in files.items():
        (t / 'made' / name).write_bytes(data)
    mixed_keyfacts.store_path().write_text(''.join(json.dumps(dict(id=mixed_keyfacts.meeting_id(r['transcript']), facts=[f'事实 {k}' for k in range(6)]), ensure_ascii=False) + '\n'
                                                   for group in rows.values() for r in group), encoding='utf-8')
    bucket = Bucket()
    boto3.client = lambda *a, **k: bucket
    store = mixed_b2.Store(bucket, 'b')
    mixed_b2.PART = 100  # 小块，好让每个文件都分成几块
    store.publish(mixed_split.DATA_TAG, [t / 'made' / name for name in files])
    mixed_keyfacts.backup(store)
    lists, os.environ['RL_KEYFACTS'] = mixed_keyfacts.store_path().read_bytes(), mixed_keyfacts.fingerprint()
    name = mixed_keyfacts.store_path().name
    mixed_keyfacts.store_path().write_bytes(lists.replace('事实 0'.encode(), '别的 0'.encode()))  # 后来又存了另一份清单：不能拿错
    mixed_keyfacts.lists(reload=True)
    mixed_keyfacts.backup(store)
    checkpoint = {'config.json': b'{}', 'model.safetensors': os.urandom(950), 'tokenizer.json': b'{"a": 1}', 'trainer_state.pt': os.urandom(400)}
    mixed_b2.CHECKPOINT_PREFIX = mixed_b2.PREFIX + 'checkpoints/baseline-mixed-v2r1/'
    for file, blob in checkpoint.items():
        (t / 'made' / file).write_bytes(blob)
    store.publish('step_420', [t / 'made' / file for file in checkpoint])
    # 一台机器传到一半就没了：另一台接着跑时，先清掉半份，再传自己的
    store.put('step_440/files/model.safetensors.00000', b'half sent')
    (t / 'run').mkdir()
    assert store.restore(t / 'run') == 420 and not any('step_440' in k for k in bucket.files), '传到一半的断点还留在 B2 里'
    store.put('step_440/files/model.safetensors.00000', b'other bytes')
    del bucket.files[mixed_b2.CHECKPOINT_PREFIX + 'step_440/files/model.safetensors.00000']
    mixed_b2.CHECKPOINT_PREFIX = mixed_b2.PREFIX + 'checkpoints/baseline-mixed-grpo/'
    for step, value in ((20, 0.8), (40, 0.7)):  # 另一个训练，第 20 步更好
        (t / 'made' / 'config.json').write_text(f'{{"step": {step}}}')
        store.publish(f'step_{step}', [t / 'made' / file for file in checkpoint])
        store.rank(step, value)
    bucket.open, bucket.calls = False, 0

    new = t / 'new'
    assert run(new) is None
    assert {p.name: p.read_bytes() for p in (new / 'datasets' / mixed_split.SPLIT).iterdir()} == files, '会议数据和原来的不一样'
    assert (new / 'keyfacts/baseline-mixed-v2r1' / name).read_bytes() == lists, '清单和原来的不一样'
    before = bucket.calls
    assert before and run(new) is None and bucket.calls == before, '已经有的又去下载了'
    assert run(new, 'model') is None
    got = {p.name: p.read_bytes() for p in (new / 'checkpoints/baseline-mixed-v2r1/step_420').iterdir()}
    assert got == {k: v for k, v in checkpoint.items() if k != 'trainer_state.pt'}, '模型和原来的不一样'
    assert run(new, 'model', 'baseline-mixed-grpo') is None
    folder, = (new / 'models').iterdir()
    assert folder.name == 'baseline-mixed-grpo-step_20' and (folder / 'config.json').read_text() == '{"step": 20}' and not (folder / 'trainer_state.pt').exists(), '拿错了一步'
    assert '没有' in str(run(new, 'model', 'baseline-mixed-nothing'))

    class Artifact:  # 假的 W&B
        def artifact(self, name): assert name == 'meeting-sum-grpo/baseline-mixed-v2r1-rollouts:v0', name; return self
        def download(self, root): (Path(root) / 'baseline-mixed-v2r1.jsonl').write_text('{}\n')
    sys.modules['wandb'] = types.SimpleNamespace(Api=Artifact, errors=types.SimpleNamespace(Error=ConnectionError))
    assert run(new, 'rollouts') is None and [p.name for p in (new / 'rollouts').iterdir()] == ['baseline-mixed-v2r1.jsonl']
    assert 'rollouts' in str(run(new, 'something')), '不认识的参数没有给出用法'

    piece = next(k for k in bucket.files if 'train.jsonl' in k)
    good, bucket.files[piece] = bucket.files[piece], (b'x' * len(bucket.files[piece][0]), *bucket.files[piece][1:])
    said = run(t / 'bad')
    assert 'Checksum' in str(said) and not (t / 'bad' / 'datasets' / mixed_split.SPLIT).exists(), said
    bucket.files[piece] = good
    assert run(t / 'bad') is None, '坏过一次以后就下载不了了'
    sys.stdin = io.StringIO()
    assert 'B2_KEY_ID' in str(run(t / 'none', B2_KEY_ID='')), '少一项设置时没有说清楚'
print('train-data：数据、清单、模型、旧摘要都原样拿回来了；已经有的不再下载；坏了的不会留下；只读不写')
