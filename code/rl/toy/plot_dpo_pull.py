#!/usr/bin/env python3
"""How hard DPO and nine variants pull at a pair, as the better answer gets ahead of the worse one: the slope of each loss, taken from the classes in rl_algos/dpo.py.
  python toy/plot_dpo_pull.py          writes 图_DPO拉力.png next to the folder toy. Needs torch and matplotlib. If they are in two different Pythons: --save FILE
                                       with the first writes the numbers, and FILE as the argument of the second draws them"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HERE = Path(__file__).resolve().parent
TEXT, SOFT, BACK, BLUE = '#191919', '#666666', '#ffffff', '#257de0'
PANELS = [('slic', dict(normed=True), 'slic（rso 也用它）', '到了目标，拉力马上停'),
          ('gpo', dict(kind='squared'), 'ipo', '过了目标往回拉'),
          ('gpo', dict(kind='truncated_quadratic'), 'gpo', '过了目标就不管'),
          ('gpo', dict(kind='savage'), 'gpo savage', '错得离谱的对子，放弃'),
          ('udpo', {}, 'udpo', '错得离谱的对子，放弃'),
          ('exo', dict(flipped=0.05), 'exo', '错得离谱的对子，放弃'),
          ('cdpo', dict(flipped=0.2), 'cdpo', '领先够了就停，再多往回拉'),
          ('robust_dpo', dict(flipped=0.2), 'robust_dpo', '永远不停'),
          ('discopop', dict(tau=0.05), 'discopop', '起点那里有个坑，方向是反的')]


def pulls(name, settings, xs):
    """The pull at every lead: how fast the loss falls when the better answer gets ahead by a little more."""
    import torch
    from rl_algos.dpo import DPO_VARIANTS, Answer, Curve, Group
    variant = (DPO_VARIANTS[name] if name else type('DPO', (Curve,), {}))(beta=1.0, **settings)
    lead = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
    nothing = torch.zeros(1, dtype=torch.float64)
    loss = sum(variant.loss([Group([Answer(x[None], nothing), Answer(nothing, nothing)], [(0, 1)])]) for x in lead)
    return (-torch.autograd.grad(loss, lead)[0]).tolist()


if __name__ == '__main__':
    xs, given = [k / 100 for k in range(-600, 601)], sys.argv[1:]
    if given and given[0] != '--save':
        plain, *curves = json.loads(Path(given[0]).read_text())
    else:
        plain, curves = pulls('', {}, xs), [pulls(name, settings, xs) for name, settings, _, _ in PANELS]
    at = [xs.index(x) for x in (-6.0, -3.0, 0.0, 1.0, 3.0, 6.0)]
    print('lead                 ' + ''.join(f'{xs[i]:8.0f}' for i in at))
    for label, curve in [('dpo', plain), *((f'{p[2]}', c) for p, c in zip(PANELS, curves))]:
        print(f'{label:20s} ' + ''.join(f'{curve[i]:8.3f}' for i in at))
    if given and given[0] == '--save':
        Path(given[1]).write_text(json.dumps([plain, *curves]))
        sys.exit()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patheffects import withStroke
    font = '/System/Library/Fonts/Hiragino Sans GB.ttc'
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    bold = lambda width: [withStroke(linewidth=width, foreground=TEXT)]
    fig, axes = plt.subplots(3, 3, figsize=(9, 8.6), sharex=True, sharey=True, facecolor=BACK)
    fig.subplots_adjust(left=.07, right=.98, top=.82, bottom=.075, hspace=.42, wspace=.08)
    for ax, (_, _, label, remark), curve in zip(axes.flat, PANELS, curves):
        ax.axhline(0, color='#c9c9c9', lw=.8, zorder=1)
        ax.axvline(0, color='#c9c9c9', lw=.8, zorder=1)
        ax.plot(xs, plain, color='#a9a9a9', lw=2, zorder=2)
        ax.plot(xs, curve, color=BLUE, lw=2, zorder=3)
        ax.set_title(label, loc='left', fontsize=11.5, color=TEXT, pad=17, path_effects=bold(.6))
        ax.text(0, 1.03, remark, transform=ax.transAxes, fontsize=9.5, color=SOFT, va='bottom')
        ax.set_xlim(-6, 6), ax.set_ylim(-1.05, 2.05)
        ax.set_xticks([-5, 0, 5]), ax.set_yticks([-1, 0, 1, 2])
        ax.tick_params(length=0, labelsize=9, labelcolor=SOFT)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.text(.02, .957, '好的那份领先越多，拉力怎么变', fontsize=15.5, color=TEXT, path_effects=bold(.8))
    fig.text(.02, .925, '蓝：变种。灰：DPO。横轴是 beta × 领先（负数是顺序还反着），纵轴是拉力，0 以下是往回拉', fontsize=10, color=SOFT)
    fig.text(.02, .898, '领先 = 好的那份比起点模型更容易写出多少，减去差的那份的同一个数', fontsize=10, color=SOFT)
    fig.savefig(HERE.parent / '图_DPO拉力.png', dpi=140, facecolor=BACK)
