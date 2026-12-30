#!/usr/bin/env python3
"""Does the compiled linear attention (flash-linear-attention, Triton) compute on this card what the plain PyTorch version in transformers computes?

  python kernel_check.py 16/16 training writing --once                Qwen3.5-2B: 16 key heads, 16 value heads
  python kernel_check.py /tmp/mixed-models/Qwen3.5-9B writing --once   the heads are looked up in the folder of a model

training     output and gradients of whole texts
writing      without gradients: whole texts, texts that are read in two parts, and single steps
--once       only once per card, driver and versions. The answer is kept in /tmp
Exit code    0: right. 3: wrong numbers. Anything else: the check did not finish, which says nothing about the numbers.

Triton compiles these programs on the machine, for its card. On Blackwell cards (RTX PRO 6000) older versions of Triton can compute something else from the
same input now and then, without an error (measured on a B300: https://github.com/triton-lang/triton/issues/10590). A single comparison can miss that. So
everything is computed several times: it has to agree with the plain version, and the repeats with each other. A few minutes the first time, while Triton
compiles and measures, and some seconds later on. No model, no network, no key.

This file lies in 裁判模型/ (judge_data) and in RL算法/meeting/. Docker镜像/组装.py refuses to go on when the two differ."""
import argparse, math, os, re, subprocess, sys, time
from importlib.metadata import version
from pathlib import Path

DIM = 128             # numbers per key head and per value head, in all these models
REPEATS = 5
LIMIT = 0.03          # largest relative difference from the plain version. The compiled one computes in BF16, the plain one in FP32: 0.006 is usual
LIMIT_REPEATS = 1e-6  # the same between two runs on the same input, only for Blackwell cards. 0 is usual: nothing in these programs is added up in a
                      # random order. The race in that issue changed 0.05% of the numbers each time, which makes some 1e-4
SHAPES = (1, 960), (3, 333)                  # texts and tokens. For numbers that 16 divides Triton makes a program of their own, so there are both kinds
LARGE_SHAPES = (8, 3200), (1, 25000)         # only on Blackwell cards: the race shows when there is more to do at once than the card has units (188), in a long loop


def both(name):
    """The function the model calls and the plain version it falls back to. The decorators in transformers keep that one, and the compiled one, in their closures."""
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    used, plain, compiled = getattr(m, name), None, False
    todo, seen = [used], set()
    while todo:
        x = todo.pop()
        if id(x) in seen or not callable(x):
            continue
        seen.add(id(x))
        code = getattr(x, '__code__', None)
        if code and code.co_name == name and code.co_filename == m.__file__:
            plain = x
        if str(getattr(x, '__module__', '')).startswith('fla.'):
            compiled = True
            continue
        for cell in getattr(x, '__closure__', None) or ():
            try:
                todo.append(cell.cell_contents)
            except ValueError:  # an empty cell
                pass
        todo += getattr(x, '__dict__', {}).values()
        if isinstance(x, torch.nn.Module):  # its forward may be the decorated function
            todo.append(type(x).forward)
    if not (plain and compiled):
        raise RuntimeError(f'{name}: the compiled version is not in use')
    return used, plain


def gap(results, wanted):
    """The largest relative difference between two lists of tensors."""
    each = [((a - b).norm() / b.norm().clamp_min(1e-12)).item() for a, b in zip(results, wanted, strict=True)]
    return max(x if x == x else math.inf for x in each)  # what is not a number is as wrong as can be


def check(key_heads, value_heads, what, device='cuda', shapes=None, versions=both, blackwell=None):
    """Prints a line for each case. True when all of them are right."""
    import torch
    answers = []
    if blackwell is None:
        blackwell = torch.cuda.get_device_capability()[0] >= 12
    if shapes is None:
        shapes = SHAPES + LARGE_SHAPES * blackwell

    def numbers(size, length):
        """Query, key, value, gate and beta, as the model makes them."""
        make = lambda *shape: torch.randn(size, length, *shape, device=device, dtype=torch.bfloat16)
        return [make(key_heads, DIM), make(key_heads, DIM), make(value_heads, DIM), -torch.nn.functional.softplus(make(value_heads).float()) * 0.05,
                make(value_heads).sigmoid()]

    def once(f, inputs, pull=None, state=None, keep=False):
        """As in training, with pull (a direction for the gradients): output and gradients. As in writing, without: the output, with keep also the last state.
        With and without a state are different programs for Triton: each is compiled and measured by itself."""
        xs = [x.detach().clone().requires_grad_(pull is not None) for x in inputs]
        with torch.set_grad_enabled(pull is not None):
            out, last = f(xs[0], xs[1], xs[2], g=xs[3], beta=xs[4], initial_state=state, output_final_state=keep, use_qk_l2norm_in_kernel=True)[:2]
            if pull is None:
                return [out.float(), last.float()] if keep else [out.float()]
            (out.float() * pull).sum().backward()
        return [out.detach().float(), *(x.grad.float() for x in xs)]

    def compare(case, f, wanted):
        began, first, off, apart = time.time(), None, 0.0, 0.0
        for _ in range(REPEATS):
            results = f()
            off = max(off, gap(results, wanted))
            if first is None:
                first = results
            else:
                apart = max(apart, gap(results, first))
        answers.append(off < LIMIT and (apart < LIMIT_REPEATS or not blackwell))
        verdict, took = 'right' if answers[-1] else 'WRONG', time.time() - began
        print(f'  {verdict}  {case}: off by {off:.4f}, {REPEATS} runs differ by {apart:.1g} ({took:.0f} s)', flush=True)

    torch.manual_seed(3)
    print(f'linear attention with {key_heads}/{value_heads} heads, triton {version("triton")}, fla {version("fla-core")}', flush=True)
    used, plain = versions('torch_chunk_gated_delta_rule')
    if 'training' in what:
        for size, length in shapes:
            inputs, pull = numbers(size, length), torch.randn(size, length, value_heads, DIM, device=device)
            compare(f'{size} x {length} tokens and the gradients', lambda: once(used, inputs, pull), once(plain, inputs, pull))
    if 'writing' in what:
        for size, length in shapes:
            inputs, cut = numbers(size, length), length * 9 // 10
            before, after = [x[:, :cut] for x in inputs], [x[:, cut:] for x in inputs]
            out, last = once(plain, inputs, keep=True)
            compare(f'{size} x {length} tokens, only read', lambda: once(used, inputs), [out])  # what a teacher does with a summary

            def parts():
                first, state = once(used, before, keep=True)
                return [first, state, *once(used, after, state=state, keep=True)]
            half = once(plain, before, keep=True)[1]  # compared by itself: the second part soon forgets what is wrong in it
            compare('... in two parts, the second from the state of the first', parts, [out[:, :cut], half, out[:, cut:], last])
        used, plain = versions('torch_recurrent_gated_delta_rule')
        inputs, start = numbers(64, 100), torch.randn(64, value_heads, DIM, DIM, device=device) * 0.1

        def steps(f):
            state, outs = start.clone(), []
            for t in range(100):
                out, state = once(f, [x[:, t:t + 1] for x in inputs], state=state, keep=True)
                outs.append(out)
            return [torch.cat(outs, 1), state]
        compare('100 single steps of 64 texts', lambda: steps(used), steps(plain))
    return all(answers)


def heads(model):
    """Key heads and value heads: given as 16/48, or looked up in the folder of a model. None if it has no linear attention."""
    if re.fullmatch(r'\d+/\d+', model):
        return [int(x) for x in model.split('/')]
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(model).get_text_config()  # not from the file itself: what is as usual may be left out there
    return [c.linear_num_key_heads, c.linear_num_value_heads] if hasattr(c, 'linear_num_key_heads') else None


def memory(key_heads, value_heads):
    """The file that keeps what is known about this card, with its driver and these versions."""
    ask = ['nvidia-smi', '-i', os.environ.get('CUDA_VISIBLE_DEVICES') or '0', '--query-gpu=uuid,driver_version', '--format=csv,noheader']
    card = subprocess.run(ask, stdout=subprocess.PIPE, text=True).stdout.strip()
    parts = [card, *map(version, ('torch', 'triton', 'fla-core')), str(key_heads), str(value_heads)]
    return Path('/tmp') / re.sub(r'[^\w.]+', '-', '.kernels ' + ' '.join(parts))


def right(key_heads, value_heads, what, once=False):
    """check(), with a memory: wrong once is wrong for good, because a race does not show every time."""
    kept = memory(key_heads, value_heads)
    known = set(kept.read_text().split()) if kept.exists() else set()
    if 'wrong' not in known and not (once and known >= {*what}):
        known = known | {*what} if check(key_heads, value_heads, what) else {'wrong'}
        kept.write_text(' '.join(sorted(known)))
    if 'wrong' in known:
        print(f'The linear attention computes wrong numbers on this card. Take another machine. (To check again: rm {kept})', file=sys.stderr, flush=True)
    return 'wrong' not in known


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('what', nargs='+', choices=('training', 'writing'))
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    found = heads(args.model)
    if not found:
        print(f'{args.model} has no linear attention')
        return 0
    if not right(*found, args.what, args.once):
        return 3
    print(f'linear attention with {found[0]}/{found[1]} heads: right on this card', flush=True)
    return 0


if __name__ == '__main__':
    os.environ.setdefault('USE_HUB_KERNELS', 'NO')  # as in the training: the flash-linear-attention that is installed
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')  # what it does anyway, but without the warning of Triton 3.9
    sys.exit(main())
