#!/usr/bin/env python3
"""The variants of OPD in the toy world, with a teacher that is nearly always right and with one that is often wrong.
  python3 toy/plot_opd_variants.py          reads toy/results_opd.jsonl, prints the numbers behind the figure, writes 图_OPD变种.png next to the folder toy
A line of that file is one training: python toy/train_opd.py <name> --seed .. --lr .. --teacher .. --answers .. (100 steps, or 200 with 32 answers). Names
with something behind them had other settings: opsd_paper {"words": 0.05}, lightning_paper {"correct": 0}, gold_merge {"split": "merge"}, gad_paper {"std_floor": 0}
and a student that never waits, kdrl_weak {"first": 5e-3, "fall": 5e-5, "least": 1e-3}, kdrl_0.05 and kdrl_0.3 that beta all the time, rlsd_strong {"first": 1,
"until": 1, "clip": 0.5}, gopd_1.5 {"scale": 1.5}, gopd_one {"one_token": true}. grpo: toy/train_online.py with one pass, for comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patheffects import withStroke

HERE = Path(__file__).resolve().parent
TEXT, SOFT, BACK = '#191919', '#666666', '#ffffff'
BETTER, WORSE, PLAIN, MARK = '#257de0', '#c0392b', '#a9a9a9', '#f47230'
FAMILIES = {
    '1 怎么比两张表': 'distillm distillm2 fdistill akl lsm veto eopd',
    '2 给写下的词打分': 'tml minillm gopd vopd aopd reopold tropd',
    '3 哪些词算数': 'tip taopd fireopd iwopd',
    '4 谁来写': 'skd prefixopd lightning',
    '5 自己教自己，或几位老师': 'opsd opcd purified mopd',
    '6 再加上裁判的分数': 'kdrl uniopd scope rlsd rlcsd srpo sdzero',
    '7 老师的词表不同，或只交文字': 'gold alm gad'}
# These take the small learning rate, as in the real runs: train_distill.py
SMALL = 'grpo kdrl uniopd scope rlsd rlcsd srpo sdzero gad alm crisp lightning'.split()
START, runs = 54.7, {}
for line in (HERE / 'results_opd.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    runs.setdefault((r['name'], r['lr'], r['teacher'], r['answers']), {})[r['seed']] = r['curve']


def solved(name, teacher='teacher', answers=256, lr=None):
    """[when sampling, always the likeliest character] in percent, the mean over the seeds after the last step, or None."""
    seeds = runs.get((name, lr or ('2e-4' if name in SMALL else '1e-3'), teacher, answers))
    return seeds and [100 * sum(c[-1][k] for c in seeds.values()) / len(seeds) for k in (1, 2)]


if __name__ == '__main__':
    font = '/System/Library/Fonts/Hiragino Sans GB.ttc'
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    bold = lambda width: [withStroke(linewidth=width, foreground=TEXT)]
    y, blocks = 0.0, []  # (family, place of its heading, [(place, name)])
    for family, names in FAMILIES.items():
        order = sorted(names.split(), key=lambda n: -solved(n)[0]) + ['grpo'] * family.startswith('6')
        blocks.append((family, y, [(y + 1 + i, name) for i, name in enumerate(order)]))
        y += len(order) + 1.7
    limits = ((50, 105), (50, 79))  # the same scale in both
    fig, axes = plt.subplots(1, 2, figsize=(9, 14.5), sharey=True, facecolor=BACK, gridspec_kw=dict(width_ratios=[b - a for a, b in limits]))
    fig.subplots_adjust(left=.15, right=.98, top=.888, bottom=.015, wspace=.05)
    for ax, teacher, title, (low, high) in zip(axes, ('teacher', 'noisy'), ('老师几乎全对（99.6%）', '老师常常出错（只对 67.7%）'), limits):
        plain = solved('opd', teacher)[0]
        print(f'{teacher}: opd {plain:.1f}, opd with the reverse KL {solved("opd_reverse", teacher)[0]:.1f}')
        for family, top, rows in blocks:
            if ax is axes[0]:
                ax.text(-.165, top, family, fontsize=11, color=TEXT, va='center', transform=ax.get_yaxis_transform(), path_effects=bold(.7))
            for y, name in rows:
                value = solved(name, teacher if name != 'grpo' else 'teacher')  # GRPO has no teacher, so it is the same in both
                print(f'  {name:10s}', 'not tried' if value is None else f'{value[0]:5.1f} {value[1]:5.1f}')
                ax.text(high - 1, y, f'{value[0]:.0f}' if value else '–', va='center', ha='right', fontsize=10.5, color=TEXT if value else SOFT)
                if value:
                    color = PLAIN if name == 'grpo' else BETTER if value[0] > START else WORSE
                    ax.barh(y, value[0] - START, left=START, height=.62, color=color, lw=0, zorder=2)
            for x, color, width in ((START, SOFT, 1), (plain, MARK, 1.4)) if any(solved(name, teacher) for _, name in rows) else ():
                ax.plot([x, x], [rows[0][0] - .55, rows[-1][0] + .55], color=color, lw=width, zorder=3, solid_capstyle='butt')
        ax.set_title(title, loc='left', fontsize=12, color=TEXT, pad=20)
        ax.text(plain, -.62, f'普通 OPD {plain:.0f}', ha='center', va='bottom', fontsize=9.5, color=TEXT)
        ax.text(START, -.62, '起点 55', ha='center', va='bottom', fontsize=9.5, color=SOFT)
        ax.set_xlim(low, high), ax.set_ylim(blocks[-1][2][-1][0] + .6, -.6)
        ax.set_xticks([]), ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    places = [row for _, _, rows in blocks for row in rows]
    axes[0].set_yticks([y for y, _ in places], [name.replace('grpo', '对照 GRPO') for _, name in places], fontsize=10.5, color=TEXT)
    fig.text(.025, .972, 'OPD 的变种：练 100 批以后答对百分之几', fontsize=15.5, color=TEXT, path_effects=bold(.8))
    fig.text(.025, .953, '玩具世界（小模型做多位数加法），按概率采样，3 次训练的平均。– 是没有试。crisp 练的是写短，不在图里', fontsize=10, color=SOFT)
    fig.savefig(HERE.parent / '图_OPD变种.png', dpi=140, facecolor=BACK)
