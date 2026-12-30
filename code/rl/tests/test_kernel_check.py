#!/usr/bin/env python3
"""kernel_check.py without a card: does it notice wrong outputs, gradients and states, and numbers that change from run to run? In the Docker image also whether
it finds the functions that transformers really uses.
  python tests/test_kernel_check.py"""
import json, sys, tempfile
from importlib.util import find_spec
from pathlib import Path

import torch
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / 'meeting')]
import kernel_check as k

failures = 0


def test(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


def plain(q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
    """One token after the other: the state fades, a part of the error is written into it, then it is read."""
    q, k = (torch.nn.functional.normalize(x.float(), dim=-1).repeat_interleave(v.shape[2] // x.shape[2], 2) for x in (q, k))
    v, beta = v.float(), beta.float()
    state = torch.zeros(len(v), v.shape[2], k.shape[-1], v.shape[-1]) if initial_state is None else initial_state
    outs = []
    for t in range(v.shape[1]):
        state = state * g[:, t, :, None, None].exp()
        error = v[:, t] - torch.einsum('bhkv,bhk->bhv', state, k[:, t])
        state = state + k[:, t, :, :, None] * (error * beta[:, t, :, None])[:, :, None]
        outs.append(torch.einsum('bhkv,bhk->bhv', state, q[:, t]) / k.shape[-1] ** 0.5)
    return torch.stack(outs, 1).to(torch.bfloat16), state if output_final_state else None


def changed(out=lambda x: x, state=lambda x: x):
    """The plain version with something wrong in its output or its state."""
    def f(*args, **kw):
        a, b = plain(*args, **kw)
        return out(a), b if b is None else state(b)
    return f


calls = 0


def now_and_then(x):
    """One number in 2,000 a little off, but only every third time: like the race of Triton 3.6.0 on a B300."""
    global calls
    calls += 1
    if calls % 3:
        return x
    x = x.clone()
    x.view(-1)[::2000] += 0.01
    return x


def only_reading(*args, **kw):
    """Wrong only without a start state when the last state is not asked for either: the program a teacher uses."""
    a, b = plain(*args, **kw)
    return a if kw.get('initial_state') is not None or kw.get('output_final_state') else a * 2, b


def in_the_middle(*args, **kw):
    """Wrong at a few tokens in the middle of a text, with the right state at its end."""
    a, b = plain(*args, **kw)
    if a.shape[1] > 30:
        a = a.clone()
        a[:, 20:22] *= 1.5
    return a, b


def after_the_prompt(*args, **kw):
    """Only the state that the first part of a text leaves is wrong. The second part, which starts from it, soon forgets that."""
    a, b = plain(*args, **kw)
    return a, b if b is None or kw.get('initial_state') is not None else b * 1.04


def one_nan(x):
    x = x.clone()
    x[0, 0, 0, 0] = float('nan')
    return x


k.version = lambda name: 'of this test'
torch.manual_seed(0)
size = k.DIM
k.DIM, small = 8, ((1, 40), (3, 17))
look = lambda f, what, heads=(2, 6), blackwell=True, shapes=small: k.check(*heads, what, 'cpu', shapes, lambda name: (f, plain), blackwell)
both = ['training', 'writing']
for heads in (2, 2), (2, 6):
    test(f'{heads[0]}/{heads[1]} heads: the plain version agrees with itself', look(plain, both, heads))
test('an output that is 5% too large', not look(changed(lambda x: x * 1.05), ['training']))
test('... also in writing', not look(changed(lambda x: x * 1.05), ['writing']))
test('gradients that are 5% too large, with the right output', not look(changed(lambda x: x + (x - x.detach()) * 0.05), ['training']))
test('... which writing does not need', look(changed(lambda x: x + (x - x.detach()) * 0.05), ['writing']))
test('a wrong state', not look(changed(state=lambda x: x * 1.05), ['writing']))
test('... which training does not use', look(changed(state=lambda x: x * 1.05), ['training']))
test('a few numbers that change now and then: near enough to the plain version, but not the same every time', not look(changed(now_and_then), ['training']))
test('... also in the state', not look(changed(state=now_and_then), ['writing']))
test('... on an A100 only the difference from the plain version counts, as before', look(changed(now_and_then), both, blackwell=False)
     and not look(changed(lambda x: x * 1.05), ['training'], blackwell=False))
test('wrong only when a text is read without any state, as a teacher does it', not look(only_reading, ['writing']))
test('wrong in the middle of a long text, right at its end', not look(in_the_middle, ['writing']))
test('only the state after the first part is wrong', look(plain, ['writing'], shapes=((1, 600),)) and not look(after_the_prompt, ['writing'], shapes=((1, 600),)))
test('something that is not a number', not look(changed(one_nan), ['training']))

# ---- what main() keeps, and what it answers
with tempfile.TemporaryDirectory() as t:
    t, asked, answer = Path(t), [], True
    k.memory = lambda *heads: t / 'kept-{}-{}'.format(*heads)
    k.check = lambda a, b, what: asked.append((a, b, *what)) or answer

    def main(*args):
        asked.clear()
        sys.argv = ['kernel_check.py', *args]
        return k.main(), list(asked)

    test('the first time it is checked', main('16/16', 'training', 'writing', '--once') == (0, [(16, 16, 'training', 'writing')]))
    test('the second time it is not', main('16/16', 'training', 'writing', '--once') == (0, []) and main('16/16', 'writing', '--once') == (0, []))
    test('unless --once is left out', main('16/16', 'training') == (0, [(16, 16, 'training')]))
    test('other heads are another check', main('16/48', 'writing', '--once') == (0, [(16, 48, 'writing')]))
    test('writing was right, now training is asked for as well', main('16/48', 'training', '--once') == (0, [(16, 48, 'training')])
         and main('16/48', 'training', 'writing', '--once') == (0, []))
    answer = False
    test('wrong numbers: exit code 3', main('16/16', 'training')[0] == 3)
    answer = True
    test('... from then on, also when it looks right the next time', main('16/16', 'training') == (3, []) and main('16/16', 'writing', '--once') == (3, []))
    test('... and train-check and the judge training, which call right() themselves, hear the same', not k.right(16, 16, ['training']) and k.right(16, 48, ['training']))

# ---- the functions the training really uses. Without a card transformers takes the plain version, so nothing can differ
if sys.platform == 'linux' or find_spec('fla'):
    import importlib
    k = importlib.reload(k)
    test('in transformers it finds the compiled version and the plain one',
         k.check(16, 16, both, 'cpu', ((1, 100),), blackwell=True) and k.check(16, 48, both, 'cpu', ((2, 70),), blackwell=True))
    with tempfile.TemporaryDirectory() as t:
        for name, settings, wanted in (('the heads from the folder of a model', dict(model_type='qwen3_5', text_config=dict(linear_num_value_heads=48)), [16, 48]),
                                       ('... of a model for texts only', dict(model_type='qwen3_5_text', linear_num_value_heads=16), [16, 16]),
                                       ('... of a model without linear attention', dict(model_type='qwen3'), None)):
            Path(t, 'config.json').write_text(json.dumps(settings))
            test(name, k.heads(t) == wanted, k.heads(t))
    used, simple = k.both('torch_chunk_gated_delta_rule')
    q, key, v, g, beta = (torch.randn(1, 50, *shape) for shape in ((16, size), (16, size), (48, size), (48,), (48,)))
    mine, theirs = (f(q, key, v, g=-g.abs(), beta=beta.sigmoid(), output_final_state=True, use_qk_l2norm_in_kernel=True) for f in (plain, simple))
    test('... and the plain one computes what this test computes', k.gap([mine[0].float(), mine[1]], [theirs[0].float(), theirs[1]]) < 0.01)
else:
    print('left out here: the functions of transformers. They are only on a training machine and in the Docker image')

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
