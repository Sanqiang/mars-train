#!/usr/bin/env bash
# 在做好的镜像里，用几十条编出来的数据走一遍裁判 SFT 不需要显卡的那几步：读数据、分词、排训练计划、算验证分数。
# 要联网下载 Qwen3.8-27B 的分词器（几十 MB，不下载模型）。打包时自动运行。
set -euo pipefail
source /tmp/judge-sft/bin/activate
hf download Qwen/Qwen3.8-27B tokenizer.json tokenizer_config.json config.json --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir /storage/judge_data/qwen38_tokenizer > /dev/null
python - <<'X'
import gzip, json, random
from collections import Counter
from pathlib import Path
rng, out = random.Random(1), Path('/storage/judge_data/sft_v1')
out.mkdir(parents=True)
CLAIMS, FACTS = ('supported', 'unsupported', 'contradicted'), ('covered', 'partial', 'contradicted', 'missing')

def row(part, meeting, k, task):
    names = CLAIMS if task == 'claims' else FACTS
    labels = [rng.choice(names) for _ in range(rng.randint(3, 6))]
    items = [dict(claim=f'第{i}条说法', label=l) for i, l in enumerate(labels, 1)] if task == 'claims' else [dict(id=i, label=l) for i, l in enumerate(labels, 1)]
    answer = json.dumps({'claims' if task == 'claims' else 'coverage': items}, ensure_ascii=False, separators=(',', ':'))
    user = '【会议原文】\n' + ''.join(rng.choice('会议决定预算增加人员培训计划时间地点') for _ in range(300)) + '\n\n【待评测摘要】\n' + '会议讨论了预算和培训。' * 5 + '\n\n请按要求输出'
    luna = dict(precision=rng.random(), recall=rng.random())
    return dict(id=f'{task}-v2r1-{part}-{meeting}-{k}', task=task, group=f'{part}{meeting}', meeting=f'{part}{meeting}', step=1, n_tokens=400, score=rng.random(), luna=luna,
                labels=dict(Counter(labels)), messages=[dict(role='system', content='你是会议摘要的裁判。'), dict(role='user', content=user), dict(role='assistant', content=answer)])
for part, file, meetings in (('train', 'train', 10), ('valid', 'validation', 4)):
    rows = [row(part, m, k, task) for m in range(meetings) for k in range(4) for task in ('claims', 'coverage')]
    with gzip.open(out / f'{file}.jsonl.gz', 'wt', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
X
cd /notebooks/judge_data
python train_judge_sft.py --check | cut -c1-240
[[ "$(python train_judge_sft.py --next)" == 'validate 0' ]] || { echo '没过  下一个任务应该是 validate 0'; exit 1; }
python exam_judge.py --teacher | cut -c1-240
echo '通过  裁判 SFT 读数据、分词、排计划、算验证分数'
