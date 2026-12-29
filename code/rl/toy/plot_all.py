#!/usr/bin/env python3
"""Every algorithm of the handbook in the toy world: the share of exam questions it solves after 100 batches.
  python3 toy/plot_all.py          reads toy/results.jsonl, prints the numbers behind the figure, writes 图_全部算法.png next to the folder toy"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from matplotlib.patheffects import withStroke

HERE = Path(__file__).resolve().parent
TEXT, SOFT, LINE, BACK = '#191919', '#666666', '#e4e4e4', '#ffffff'
BETTER, WORSE = '#257de0', '#8c8c8c'
BOLD = [withStroke(linewidth=.9, foreground=TEXT)]  # of the bold face matplotlib finds nothing in this font file
font = '/System/Library/Fonts/Hiragino Sans GB.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()

# Name in results.jsonl -> name in the figure. A star: 100 updates or fewer, where the others make 400 (4 per batch).
# SDFT stands here twice, because its two forms end so far apart. Other variants and controls of results.jsonl are left out.
FAMILIES = {
    '在线：边写新答案边学': dict(
        reinforce='REINFORCE *', ppo='PPO', grpo='GRPO', rloo='RLOO *', reinforce_pp='REINFORCE++', reinforce_pp_baseline='REINFORCE++ 组内版',
        dr_grpo='Dr.GRPO', dapo='DAPO', cispo='CISPO', gspo='GSPO', sapo='SAPO', luspo='LUSPO', vespo='VESPO', clip_cov='Clip-Cov', kl_cov='KL-Cov',
        high_entropy='只练高熵词'),
    '偏好：从好坏比较里学': dict(rlhf='奖励模型 + 练习', dpo='DPO', ipo='IPO', simpo='SimPO', orpo='ORPO', kto='KTO'),
    '过程奖励：半路也给分': dict(math_shepherd='Math-Shepherd', prime='PRIME'),
    '蒸馏：老师逐词批注': dict(opd='OPD *', sdpo='SDPO *', sdft_reverse='SDFT 反向 KL *', sdft='SDFT 前向 KL *'),
    '数据与回训：换学习材料': dict(rejection='挑好的回训 *', star='STaR *', ttrl='TTRL *', luffy='LUFFY')}

runs = {}
for line in (HERE / 'results.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    runs.setdefault(r['name'], {})[r['seed']] = r['curve']
mean = lambda values: sum(values) / len(values)
solved = {name: [100 * curve[-1][1] for curve in seeds.values()] for name, seeds in runs.items()}  # in the last exam, with the answers sampled
start = mean([100 * curve[0][1] for seeds in runs.values() for curve in seeds.values()])
shown = [name for names in FAMILIES.values() for name in names]
missing = [name for name in shown if name not in runs]
assert all(curve[-1][0] == 100 for name in shown if name in runs for curve in runs[name].values()), 'a run without its 100 batches'


def bar(ax, y, value, color, half=.31, x=.75, edge=.12):
    """From 0 to value. x and edge: how far the round corners of its end reach, to the left and up or down."""
    line, curve = Outline.LINETO, Outline.CURVE3
    ax.add_patch(PathPatch(Outline(
        [(0, y - half), (value - x, y - half), (value, y - half), (value, y - half + edge), (value, y + half - edge), (value, y + half), (value - x, y + half),
         (0, y + half), (0, y - half)], [Outline.MOVETO, line, curve, curve, line, curve, curve, line, Outline.CLOSEPOLY]), facecolor=color, lw=0, zorder=2))


fig, ax = plt.subplots(figsize=(10, 15), facecolor=BACK)
fig.subplots_adjust(left=.3, right=.955, top=.872, bottom=.03)
y, better = 0, 0
print(f"{'name':22s} seeds  sampling  greedy       start {start:.1f}")
for family, names in FAMILIES.items():
    ax.text(-.427, y, family, transform=ax.get_yaxis_transform(), va='center_baseline', fontsize=17.5, color=TEXT, path_effects=BOLD)
    for name in sorted((n for n in names if n in runs), key=lambda n: -mean(solved[n])):
        y += 1
        value = mean(solved[name])
        better += value >= start
        bar(ax, y, value, BETTER if value >= start else WORSE)
        ax.plot(solved[name], [y] * len(solved[name]), 'o', ms=6.5, color=TEXT, mec=BACK, mew=1.3, zorder=5, clip_on=False)
        x = max(value, *solved[name]) + 1.6
        ax.text(start + 1.6 if x - 1 < start < x + 12 else x, y, f'{value:.1f}%', va='center_baseline', fontsize=17, color=TEXT)  # never across the dashed line
        ax.text(-.018, y, names[name], transform=ax.get_yaxis_transform(), ha='right', va='center_baseline', fontsize=17, color=TEXT)
        print(f'{name:22s} {len(solved[name])}      {value:5.1f}     {mean([100 * c[-1][2] for c in runs[name].values()]):5.1f}')
    y += 1.55
bottom = y - .8
ax.set_xlim(0, 100), ax.set_ylim(bottom, -.75)
ax.plot([start] * 2, [bottom, -.45], color=SOFT, lw=1.6, dashes=(5, 3.4), zorder=4)
ax.text(start, -.62, f'起点 {start:.1f}%', ha='center', va='bottom', fontsize=17, color=TEXT)
ax.set_xticks(range(0, 101, 20)), ax.set_yticks([])
ax.set_xticklabels([f'{v}%' for v in range(0, 101, 20)])
ax.tick_params(length=0, labelsize=15, labelcolor=SOFT)
ax.grid(axis='x', color=LINE, lw=1), ax.set_axisbelow(True)
for side in ax.spines.values():
    side.set_visible(False)
count = sum(name in runs for name in shown)
times = '、'.join(map(str, sorted({len(solved[name]) for name in shown if name in runs})))
fig.text(.02, .972, f'玩具世界：{count} 种做法，{better} 种变好，{count - better} 种变差', fontsize=24, color=TEXT, path_effects=BOLD)
fig.text(.02, .926, f'小模型做多位数加法，各练 100 批，每批 256 份回答。条长是按概率采样时\n答对的比例，取 {times} 次训练的平均，黑点是每一次。灰色：比起点差。\n'
         '带 * 的更新次数只有别人的四分之一或更少，不能直接和别人比。', fontsize=15.5, color=SOFT, linespacing=1.5, va='center')
fig.savefig(HERE.parent / '图_全部算法.png', dpi=120, facecolor=BACK)
print('not in results.jsonl:', ', '.join(missing) or 'nothing is missing')
