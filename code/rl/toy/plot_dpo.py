#!/usr/bin/env python3
"""DPO and its variants in two small worlds.
  python3 toy/plot_dpo.py          prints the numbers behind the figure and writes 图_DPO变种.png next to the folder toy
Left, sums: toy/results_dpo.jsonl, from python toy/train_dpo.py <name> --seed .. (100 steps). They learn from answers that their own starting model has written.
(--flip 0.3: three labels in ten are wrong. Printed, not drawn. A name with settings behind it: other constants than those of train_dpo.SETTINGS, not drawn.)
Right, answers of 600 tokens: toy/results_table.jsonl, from python toy/table_world.py --all --seed .. (400 steps). They learn from what a GRPO run has left, as
the real summaries are left by v2 and v2r1."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patheffects import withStroke

HERE = Path(__file__).resolve().parent
TEXT, SOFT, BACK = '#191919', '#666666', '#ffffff'
BETTER, WORSE, MARK = '#257de0', '#c0392b', '#f47230'
FAMILIES = {
    '1 领先多少才算够': 'ipo slic gpo fdpo cdpo robust_dpo udpo exo discopop aot beta_dpo group_dpo',
    '2 另外拉住好的那份': 'simpo orpo kto irpo dpop cpo mpo sppo nca bco apo npo',
    '3 长度，和单个的词': 'rdpo lndpo lddpo tdpo wpo',
    '4 用上分数，或一次比好几份': 'odpo rpo modpo sdpo_softmax rrhf pro lipo',
    '5 谁来写，跟谁比': 'spin rso trdpo step_dpo online_dpo'}
START, BEGIN, runs, table = 54.7, 0.538, {}, {}
for line in (HERE / 'results_dpo.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    runs.setdefault((r['name'], r['flip']), {})[r['seed']] = r['curve']
for line in (HERE / 'results_table.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    if not r['late']:
        table.setdefault((r['name'], 'own' if r.get('own') else r['source']), {})[r['seed']] = r['end'][0]


def solved(name, flip=0.0):
    """[when sampling, always the likeliest character] in percent, the mean over the seeds after the last step, or None."""
    seeds = runs.get((name, flip))
    return seeds and [100 * sum(c[-1][k] for c in seeds.values()) / len(seeds) for k in (1, 2)]


def scored(name, source='base'):
    """The score in the world with 600 tokens, the mean over the seeds, or None. source: base, grpo (starts from that run's last model) or own (the old answers are the base model's)."""
    seeds = table.get((name, source))
    return seeds and sum(seeds.values()) / len(seeds)


if __name__ == '__main__':
    font = '/System/Library/Fonts/Hiragino Sans GB.ttc'
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    bold = lambda width: [withStroke(linewidth=width, foreground=TEXT)]
    y, blocks = 0.0, []  # (family, place of its heading, [(place, name)])
    for family, names in FAMILIES.items():
        order = sorted(names.split(), key=lambda n: -(scored(n) or 0))
        blocks.append((family, y, [(y + 1 + i, name) for i, name in enumerate(order)]))
        y += len(order) + 1.7
    fig, axes = plt.subplots(1, 2, figsize=(9, 14.8), sharey=True, facecolor=BACK)
    fig.subplots_adjust(left=.155, right=.98, top=.893, bottom=.012, wspace=.06)
    sides = ((lambda n: (solved(n) or [None])[0], START, '做加法：答对百分之几', '旧答案是起点模型自己写的', (44, 99), '{:.0f}', '起点 55'),
             (scored, BEGIN, '600 词的回答：裁判打几分', '旧答案是一次 GRPO 训练留下的，和我们一样', (.49, .775), '{:.2f}', '起点 0.54'))
    for ax, (value_of, start, title, remark, (low, high), form, begin) in zip(axes, sides):
        plain = value_of('dpo')
        print(f'{title}: dpo {plain:.3f}')
        for family, top, rows in blocks:
            if ax is axes[0]:
                ax.text(-.18, top, family, fontsize=11, color=TEXT, va='center', transform=ax.get_yaxis_transform(), path_effects=bold(.7))
            for y, name in rows:
                value = value_of(name)
                print(f'  {name:13s}', 'not tried' if value is None else form.format(value), *(['three labels in ten wrong:', *(f'{x:.0f}' for x in solved(name, 0.3)[:1])] if ax is axes[0] and solved(name, 0.3) else []))
                ax.text(high, y, form.format(value) if value else '–', va='center', ha='right', fontsize=10.5, color=TEXT if value else SOFT)
                if value:
                    ax.barh(y, value - start, left=start, height=.62, color=BETTER if value > start else WORSE, lw=0, zorder=2)
            for x, color, width in ((start, SOFT, 1), (plain, MARK, 1.4)):
                ax.plot([x, x], [rows[0][0] - .55, rows[-1][0] + .55], color=color, lw=width, zorder=3, solid_capstyle='butt')
        ax.text(0, 1.032, title, transform=ax.transAxes, fontsize=12, color=TEXT, path_effects=bold(.4))
        ax.text(0, 1.018, remark, transform=ax.transAxes, fontsize=9.5, color=SOFT)
        ax.text(plain, -.62, 'DPO ' + form.format(plain), ha='left', va='bottom', fontsize=9.5, color=TEXT)
        ax.text(start, -.62, begin, ha='center', va='bottom', fontsize=9.5, color=SOFT)
        ax.set_xlim(low, high), ax.set_ylim(blocks[-1][2][-1][0] + .6, -.6)
        ax.set_xticks([]), ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    places = [row for _, _, rows in blocks for row in rows]
    axes[0].set_yticks([y for y, _ in places], [name for _, name in places], fontsize=10.5, color=TEXT)
    fig.text(.025, .972, 'DPO 和它的变种，在两个小世界里', fontsize=15.5, color=TEXT, path_effects=bold(.8))
    fig.text(.025, .953, '各训练 3 次的平均。橙线是 DPO。– 是没有试（它们不从打过分的旧答案学）', fontsize=10, color=SOFT)
    fig.savefig(HERE.parent / '图_DPO变种.png', dpi=140, facecolor=BACK)
