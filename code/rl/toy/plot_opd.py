#!/usr/bin/env python3
"""OPD against GRPO in the toy world, with the learning rate that suits GRPO and with five times as much.
  python3 toy/plot_opd.py          reads toy/results_lr.jsonl, writes 图_OPD和GRPO.png next to the folder toy"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
TEXT, SOFT, LINE, BACK = '#191919', '#666666', '#e4e4e4', '#ffffff'
COLOR = dict(opd='#257de0', grpo='#f47230')
font = '/System/Library/Fonts/Hiragino Sans GB.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()

runs = {}
for line in (HERE / 'results_lr.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    runs.setdefault((r['name'], r['lr'], r['passes']), {})[r['seed']] = r['curve']

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True, facecolor=BACK)
fig.subplots_adjust(left=.06, right=.905, top=.76, bottom=.13, wspace=.42)
for ax, lr, title in zip(axes, (2e-4, 1e-3), ('适合 GRPO 的学习率', '学习率大 5 倍')):
    for name, passes in (('opd', 1), ('grpo', 4)):
        curves = list(runs[name, lr, passes].values())
        steps = [p[0] for p in curves[0]]
        every = [[100 * c[i][1] for c in curves] for i in range(len(steps))]
        mean = [sum(v) / len(v) for v in every]
        ax.fill_between(steps, [min(v) for v in every], [max(v) for v in every], color=COLOR[name], alpha=.12, lw=0)
        ax.plot(steps, mean, color=COLOR[name], lw=2, solid_capstyle='round', solid_joinstyle='round')
        ax.plot(steps[-1], mean[-1], 'o', ms=9, color=COLOR[name], mec=BACK, mew=2, clip_on=False, zorder=5)
        near = lr == 2e-4  # the two ends almost touch: one label above, one below
        ax.annotate(f'{name.upper()} {mean[-1]:.0f}%', (steps[-1], mean[-1]), xytext=(9, (7 if name == 'grpo' else -7) if near else 0),
                    textcoords='offset points', va='center', fontsize=11, color=TEXT)
    ax.set_title(title, loc='left', fontsize=12, color=TEXT, pad=8)
    ax.set_xlim(0, 100), ax.set_ylim(30, 100)
    ax.set_xticks(range(0, 101, 20)), ax.set_yticks(range(40, 101, 20))
    ax.set_yticklabels([f'{v}%' for v in range(40, 101, 20)])
    ax.set_xlabel('训练批次（每批 256 份回答）', fontsize=10, color=SOFT)
    ax.tick_params(length=0, labelsize=10, labelcolor=SOFT, labelleft=True)
    ax.grid(axis='y', color=LINE, lw=1), ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
fig.text(.06, .94, 'OPD 可以放心用大学习率，GRPO 不行', fontsize=15, color=TEXT, fontweight='bold')
fig.text(.06, .875, '玩具世界（小模型做多位数加法），按概率采样时的答对比例。线是 3 次训练的平均，浅色带是最低到最高', fontsize=10.5, color=SOFT)
fig.savefig(HERE.parent / '图_OPD和GRPO.png', dpi=160, facecolor=BACK)
