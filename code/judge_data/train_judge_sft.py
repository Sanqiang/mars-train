#!/usr/bin/env python3
"""LoRA SFT of Qwen3.8-27B as the meeting-summary judge, on one A100 80GB or RTX PRO 6000, over several sessions.

run_sft.sh calls this file and exam_judge.py in turn: validate, train to the next validation point, validate, ... to the end.

  python train_judge_sft.py --check        settings, plan and data only; no model, no GPU
  python train_judge_sft.py --kernels      the compiled linear-attention kernel against the plain version, on random numbers
  python train_judge_sft.py --probe        speed and memory: some forward and backward passes; no weight changes, nothing is saved
  python train_judge_sft.py --next         the next job of this run: "validate 0", "train 200", "validate 200", ... or "done 576"
  python train_judge_sft.py --train 200    trains up to step 200, from the last saved step
  python train_judge_sft.py --log          sends finished validations to W&B and notes the best step
  python train_judge_sft.py --rehearse D   a random adapter of the real shapes and its losses, to try exam_judge.py --step 1 on it
  python train_judge_sft.py --tiny D       a test of this file with a random toy model, everything written into folder D

Input:  /storage/judge_data/sft_v1 (build_sft_data.py). Base model: /tmp/models/Qwen3.8-27B (setup_sft.sh).
Output: /storage/judge_sft/<run>: last/ (adapter, optimizer, step), adapters/step_NNNN (one per validation point), validation/,
        best.json, config.json.
The adapter is made from a third-party judge's labels: private, never publish it.
"""
import argparse, gzip, json, math, os, random, re, secrets, shutil, sys, time
from collections import Counter
from pathlib import Path

CFG = dict(
    run='judge-sft-qwen38-27b-v1',
    base='/tmp/models/Qwen3.8-27B',
    data='/storage/judge_data/sft_v1',
    out='/storage/judge_sft',
    wandb_project='meeting-judge-sft',
    # LoRA: every large matrix of the language model. The vision part is not loaded, lm_head and embeddings stay as they are.
    lora_r=16, lora_alpha=32, lora_dropout=0.0,
    lora_targets=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj'],
    lr=1e-4, final_lr=1e-5, warmup_steps=30, weight_decay=0.01, betas=[0.9, 0.999], max_grad_norm=1.0,
    batch_size=16,        # samples per weight update. They go through the model one by one: measured on the A100, that is a third
                          # faster than padding several to one length (950 against 570 to 780 tokens a second)
    epochs=1,
    label_weight=5.0,     # the one token that decides a label counts this much, every other answer token 1, the prompt 0
    valid_every=100,      # validation points: step 0, every this many steps, and the last step
    save_every=20, seed=17)
PAD = 248044  # <|endoftext|>
CLAIMS = ('supported', 'unsupported', 'contradicted')
FACTS = ('covered', 'partial', 'contradicted', 'missing')


def run_dir(cfg):
    return Path(cfg['out']) / cfg['run']


def points(cfg, total):
    """The steps after which the run is validated: before, during and after the training."""
    return sorted({0, total, *range(cfg['valid_every'], total, cfg['valid_every'])})


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + '.new')
    new.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    new.rename(path)


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def render(messages):
    """The chat text of Qwen3.8 with thinking off, the same as in build_sft_data.py (checked there against the official template)."""
    system, user, answer = (m['content'].strip() for m in messages)
    return (f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n'
            f'<|im_start|>assistant\n<think>\n\n</think>\n\n', f'{answer}<|im_end|>')


class Encoder:
    def __init__(self, folder, label_weight):
        from tokenizers import Tokenizer
        self.t, self.label_weight = Tokenizer.from_file(str(Path(folder) / 'tokenizer.json')), label_weight
        first = lambda label: self.t.encode(label, add_special_tokens=False).ids[0]
        self.first = dict(claims=[first(l) for l in CLAIMS], coverage=[first(l) for l in FACTS])
        for ids in self.first.values():
            assert len(set(ids)) == len(ids), 'two labels start with the same token'

    def __call__(self, samples):
        out = []
        for i in range(0, len(samples), 1000):
            part = samples[i:i + 1000]
            texts = [render(s['messages']) for s in part]
            prompts = self.t.encode_batch([p for p, _ in texts], add_special_tokens=False)
            answers = self.t.encode_batch([a for _, a in texts], add_special_tokens=False)
            for s, (_, text), p, a in zip(part, texts, prompts, answers):
                names, ids = (CLAIMS if s['task'] == 'claims' else FACTS), self.first[s['task']]
                starts = {start: k for k, (start, _) in enumerate(a.offsets)}
                weights, labels = [1.0] * len(a.ids), []
                for m in re.finditer(r'"label":"([a-z]+)"', text):
                    k = starts[m.start(1)]  # a KeyError here means that a token crosses the start of a label
                    cls = names.index(m.group(1))
                    assert a.ids[k] == ids[cls]
                    weights[k] = self.label_weight
                    labels.append((k, cls))
                assert len(labels) == sum(s['labels'].values())
                out.append(dict(id=s['id'], task=s['task'], prompt=p.ids, answer=a.ids, weights=weights, labels=labels,
                                n=len(p.ids) + len(a.ids), score=s['score']))
        return out


def plan(data, cfg):
    """Every sample once per epoch. Each step has the two tasks in the proportion of the whole file."""
    steps, rng = [], random.Random(cfg['seed'])
    for _ in range(cfg['epochs']):
        keyed = []
        for task in ('claims', 'coverage'):
            mine = [i for i, d in enumerate(data) if d['task'] == task]
            rng.shuffle(mine)
            keyed += [((k + 0.5) / len(mine), i) for k, i in enumerate(mine)]
        order = [i for _, i in sorted(keyed)]
        steps += [order[k:k + cfg['batch_size']] for k in range(0, len(order), cfg['batch_size'])]
    return steps


def lr_at(step, total, cfg):
    if step <= cfg['warmup_steps']:
        return cfg['lr'] * step / cfg['warmup_steps']
    x = (step - cfg['warmup_steps']) / max(1, total - cfg['warmup_steps'])
    return cfg['final_lr'] + (cfg['lr'] - cfg['final_lr']) * 0.5 * (1 + math.cos(math.pi * min(1, x)))


def collate(items, torch, device):
    width = max(d['n'] for d in items)
    ids = torch.full((len(items), width), PAD)
    mask = torch.zeros((len(items), width), dtype=torch.long)
    row, col, target, weight = [], [], [], []
    for r, d in enumerate(items):
        ids[r, :d['n']] = torch.tensor(d['prompt'] + d['answer'])
        mask[r, :d['n']] = 1
        p = len(d['prompt'])
        row += [r] * len(d['answer']); col += range(p - 1, d['n'] - 1); target += d['answer']; weight += d['weights']
    move = lambda x: x.to(device, non_blocking=True)
    full = all(d['n'] == width for d in items)
    return dict(ids=move(ids), mask=None if full else move(mask), row=move(torch.tensor(row)), col=move(torch.tensor(col)),
                target=move(torch.tensor(target)), weight=move(torch.tensor(weight)))


class Judge:
    """The model with its adapter: the hidden states of the answer positions, and the loss on them in pieces."""

    def __init__(self, cfg, tiny=False):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
        self.torch, self.cfg, self.device = torch, cfg, 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(cfg['seed'])
        if tiny:
            c = AutoConfig.from_pretrained(cfg['base'])
            c = getattr(c, 'text_config', c)
            c.num_hidden_layers, c.layer_types = 4, ['linear_attention'] * 3 + ['full_attention']
            c.hidden_size, c.intermediate_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim = 128, 256, 4, 2, 32
            c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim = 4, 4, 32, 32
            c.rope_parameters = dict(c.rope_parameters, mrope_section=[2, 1, 1])
            model = AutoModelForCausalLM.from_config(c, dtype=torch.bfloat16, attn_implementation='sdpa').to(self.device)
        else:
            model = AutoModelForCausalLM.from_pretrained(cfg['base'], dtype=torch.bfloat16, attn_implementation='sdpa',
                                                         device_map={'': 0}, local_files_only=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable({'use_reentrant': False})
        self.model = get_peft_model(model, LoraConfig(
            r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'], lora_dropout=cfg['lora_dropout'], target_modules=cfg['lora_targets'],
            bias='none', task_type='CAUSAL_LM'))
        self.inner = self.model.get_base_model()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.model.train()

    def hidden(self, b):
        with self.torch.autocast(self.device, dtype=self.torch.bfloat16):
            out = self.inner.model(input_ids=b['ids'], attention_mask=b['mask'], use_cache=False)
        return out.last_hidden_state[b['row'], b['col']]

    def loss(self, b, chunk=1024):
        """(sum of weight x cross entropy, plain cross entropy of every answer token)"""
        torch, F = self.torch, self.torch.nn.functional
        from torch.utils.checkpoint import checkpoint
        head = self.inner.lm_head

        def piece(h, target):
            return F.cross_entropy(head(h.to(head.weight.dtype)).float(), target, reduction='none')
        h = self.hidden(b)
        parts = [checkpoint(piece, h[i:i + chunk], b['target'][i:i + chunk], use_reentrant=False) if torch.is_grad_enabled()
                 else piece(h[i:i + chunk], b['target'][i:i + chunk]) for i in range(0, len(h), chunk)]
        ce = torch.cat(parts)
        return (ce * b['weight']).sum(), ce.detach()

def valid_loss(judge, valid):
    """The loss of the paid judge's answers on the validation meetings, split like the training loss."""
    torch, labels, text, each = judge.torch, [], [], {}
    judge.model.eval()
    with torch.no_grad():
        for d in valid:
            b = collate([d], torch, judge.device)
            _, ce = judge.loss(b)
            labels.append(ce[b['weight'] > 1]); text.append(ce[b['weight'] <= 1])
            each[d['id']] = ce.mean().item()
    judge.model.train()
    return dict(loss_labels=torch.cat(labels).mean().item(), loss_text=torch.cat(text).mean().item(), per_sample=each)


def kernel_check(config):
    """The compiled linear-attention kernel against the plain PyTorch version in transformers: same output, same gradients?
    Old Triton versions crash on this model's head counts, so a silent error has to be ruled out as well."""
    import importlib.metadata as meta, torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    c = getattr(config, 'text_config', config)
    fast, plain, compiled, todo, seen = m.torch_chunk_gated_delta_rule, None, None, [m.torch_chunk_gated_delta_rule], set()
    while todo:  # the decorators keep both versions in their closures
        x = todo.pop()
        if id(x) in seen or not callable(x):
            continue
        seen.add(id(x))
        code = getattr(x, '__code__', None)
        if code and code.co_name == 'torch_chunk_gated_delta_rule' and code.co_filename == m.__file__:
            plain = x
        if str(getattr(x, '__module__', '')).startswith('fla.') and getattr(x, '__name__', '') == 'chunk_gated_delta_rule':
            compiled = x
            continue
        for cell in getattr(x, '__closure__', None) or ():
            try:
                todo.append(cell.cell_contents)
            except ValueError:
                pass
        todo += list(getattr(x, '__dict__', {}).values()) + ([type(x).forward] if isinstance(x, torch.nn.Module) else [])
    assert plain and compiled, 'the compiled kernel is not in use'
    torch.manual_seed(3)
    kh, vh, kd, vd, worst = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim, 0.0
    for size, length in ((1, 1000), (3, 333)):
        make = lambda *shape: torch.randn(size, length, *shape, device='cuda', dtype=torch.bfloat16)
        inputs = [make(kh, kd), make(kh, kd), make(vh, vd), -torch.nn.functional.softplus(make(vh).float()) * 0.05, make(vh).sigmoid()]
        pull = torch.randn(size, length, vh, vd, device='cuda')
        results = []
        for f in (fast, plain):
            xs = [x.detach().clone().requires_grad_() for x in inputs]
            out = f(xs[0], xs[1], xs[2], g=xs[3], beta=xs[4], initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)[0]
            (out.float() * pull).sum().backward()
            results.append([out.detach().float()] + [x.grad.float() for x in xs])
        off = [((a - b).norm() / b.norm()).item() for a, b in zip(*results)]
        worst = max(worst, *off)
        print(f'kernel check {size} x {length} tokens, {kh}/{vh} heads: relative difference of output, q, k, v, gate, beta ' + ' '.join(f'{x:.4f}' for x in off), flush=True)
    print(f'kernel check: triton {meta.version("triton")}, fla {meta.version("fla-core")}, largest difference {worst:.4f}', flush=True)
    if not worst < 0.03:
        sys.exit('the compiled kernel does not agree with the plain version: nothing done')


def probe(judge, data, valid, steps, cfg):
    torch, dev = judge.torch, judge.device
    gib = lambda: torch.cuda.max_memory_allocated() / 2 ** 30
    print(f'after loading: {torch.cuda.memory_allocated()/2**30:.1f} GiB; adapter {sum(p.numel() for p in judge.params)/1e6:.1f} M numbers', flush=True)
    before = [p.detach().clone() for p in judge.params[:4]]
    longest = max(data, key=lambda d: d['n'])
    typical = [data[i] for step in steps[:3] for i in step]
    rows = []
    for kind, d in [('warm-up', d) for d in typical[:16]] + [('longest', longest)] + [('typical', d) for d in typical]:
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
        loss, _ = judge.loss(collate([d], torch, dev))
        (loss / sum(d['weights'])).backward()
        torch.cuda.synchronize(); t = time.time() - t
        got = sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in judge.params)
        judge.model.zero_grad(set_to_none=True)
        rows.append((kind, d['task'], d['n'], t, gib(), loss.item() / sum(d['weights']), got))
        if kind == 'longest':
            print(f'longest sample: {d["n"]} tokens, {t:.1f} s, {d["n"]/t:.0f} tokens/s, peak {gib():.1f} GiB', flush=True)
    for kind in ('warm-up', 'typical'):
        mine = [r for r in rows if r[0] == kind]
        print(f'{kind}: {len(mine)} samples, {sum(r[2] for r in mine)} tokens, {sum(r[3] for r in mine):.0f} s, slowest pass {max(r[3] for r in mine):.1f} s, '
              f'peak {max(r[4] for r in mine):.1f} GiB, gradients in {min(r[6] for r in mine)}-{max(r[6] for r in mine)} of {len(judge.params)} adapter parts', flush=True)
    for low, high in ((0, 1500), (1500, 4000), (4000, 9000), (9000, 99999)):
        mine = [r for r in rows if r[0] == 'typical' and low <= r[2] < high]
        if mine:
            print(f'  {low}-{high} tokens: {len(mine)} samples, {sum(r[2] for r in mine)/sum(r[3] for r in mine):.0f} tokens/s', flush=True)
    speed = sum(r[2] for r in rows if r[0] == 'typical') / sum(r[3] for r in rows if r[0] == 'typical')
    whole = sum(d['n'] for d in data)
    print(f'speed {speed:.0f} tokens/s; {whole/1e6:.1f} M tokens in {len(steps)} steps: about {whole/speed/3600:.1f} h, {whole/speed/len(steps):.0f} s a step', flush=True)
    t, some = time.time(), valid[::len(valid) // 16][:16]
    m = valid_loss(judge, some)
    t = time.time() - t
    print(f'validation loss of the untrained model on {len(some)} samples: labels {m["loss_labels"]:.3f}, text {m["loss_text"]:.3f}; {sum(d["n"] for d in some)/t:.0f} tokens/s, '
          f'so about {sum(d["n"] for d in valid)/(sum(d["n"] for d in some)/t)/60:.1f} min for all {len(valid)}', flush=True)
    assert all(torch.equal(a, b) for a, b in zip(before, judge.params)), 'a weight changed'
    print('no weight was changed and nothing was saved', flush=True)


def rehearse(judge, valid, folder):
    """What the first validation of a trained model needs, made without training: an adapter of the real shapes with random numbers, and
    the losses of the short samples with and without it. Then: JUDGE_RUN=<folder> python exam_judge.py --step 1 --limit 4"""
    torch, out, some = judge.torch, Path(folder), [d for d in valid if d['n'] < 1500]
    for step in (0, 1):
        if step:
            with torch.no_grad():
                for name, p in judge.model.named_parameters():
                    if 'lora_B' in name:
                        p.normal_(0, 0.01)
            judge.model.save_pretrained(str(out / 'adapters' / 'step_0001'))
        m = valid_loss(judge, some)
        write_json(out / 'validation' / f'loss_{step:04d}.json', dict(m, step=step))
        print(f'[rehearsal] {"random adapter" if step else "no adapter"}: loss of {len(some)} short samples: labels {m["loss_labels"]:.4f}, text {m["loss_text"]:.4f}', flush=True)


def optimizer(judge, cfg):
    return judge.torch.optim.AdamW(judge.params, lr=cfg['lr'], betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'],
                                   fused=judge.device == 'cuda')


def newest(out):
    """The folder of the newest complete save, or None. last/ is renamed into place only when complete."""
    return next((p for p in (out / 'last', out / 'previous') if (p / 'state.pt').is_file() and (p / 'step.txt').is_file()), None)


def saved_step(out):
    last = newest(out)
    return int((last / 'step.txt').read_text()) if last else 0


def restore(judge, opt, out):
    """The last saved step, with its adapter and optimizer loaded. 0: nothing saved yet."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    last = newest(out)
    if not last:
        return 0
    state = judge.torch.load(last / 'state.pt', map_location=judge.device, weights_only=True)
    result = set_peft_model_state_dict(judge.model, load_file(str(last / 'adapter' / 'adapter_model.safetensors'), device=judge.device))
    if getattr(result, 'unexpected_keys', None):
        raise RuntimeError(f'{last}: the saved adapter does not fit this model')
    opt.load_state_dict(state['optimizer'])
    if state['step'] != saved_step(out):
        raise RuntimeError(f'{last}: the saved step numbers differ')
    print(f'going on after step {state["step"]} from {last}', flush=True)
    return state['step']


def train(judge, data, valid, steps, cfg, log, until):
    """Trains up to step `until`. At a validation point it keeps the adapter for the exam and measures the validation loss."""
    torch, dev, out, due = judge.torch, judge.device, run_dir(cfg), points(cfg, len(steps))
    opt = optimizer(judge, cfg)
    done = restore(judge, opt, out)

    def save(step):
        new = out / 'saving'
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        judge.model.save_pretrained(str(new / 'adapter'))
        torch.save(dict(optimizer=opt.state_dict(), step=step), new / 'state.pt')
        (new / 'step.txt').write_text(str(step))
        if (out / 'last').exists():  # not without a last/: then previous/ is the only save there is
            shutil.rmtree(out / 'previous', ignore_errors=True)
            (out / 'last').rename(out / 'previous')
        new.rename(out / 'last')

    def point(step):
        kept, losses = out / 'adapters' / f'step_{step:04d}', out / 'validation' / f'loss_{step:04d}.json'
        if step and not kept.exists():
            last, new = newest(out), kept.with_name('saving')
            if int((last / 'step.txt').read_text()) != step:
                raise RuntimeError(f'the newest save is not of step {step}')
            shutil.rmtree(new, ignore_errors=True)
            shutil.copytree(last / 'adapter', new)
            new.rename(kept)
        if not losses.exists():
            t, m = time.time(), valid_loss(judge, valid)
            write_json(losses, dict(m, step=step))
            log({'valid/loss_labels': m['loss_labels'], 'valid/loss_text': m['loss_text']}, step)
            print(f'[validation loss] step {step}: labels {m["loss_labels"]:.4f}, text {m["loss_text"]:.4f}, {len(valid)} samples, {time.time() - t:.0f} s', flush=True)

    if done in due:
        point(done)
    for step in range(done + 1, until + 1):
        began, items = time.time(), [data[i] for i in steps[step - 1]]
        for g in opt.param_groups:
            g['lr'] = lr_at(step, len(steps), cfg)
        weight = sum(sum(d['weights']) for d in items)
        ces, flags = [], []
        for d in items:
            b = collate([d], torch, dev)
            loss, ce = judge.loss(b)
            (loss / weight).backward()
            ces.append(ce); flags.append(b['weight'] > 1)
        norm = torch.nn.utils.clip_grad_norm_(judge.params, cfg['max_grad_norm']).item()
        if not math.isfinite(norm):
            raise RuntimeError(f'step {step}: the gradient is not a number; the last good state is saved')
        opt.step()
        opt.zero_grad(set_to_none=True)
        ce, flag = torch.cat(ces), torch.cat(flags)
        seconds, tokens = time.time() - began, sum(d['n'] for d in items)
        row = {'train/loss_labels': ce[flag].mean().item(), 'train/loss_text': ce[~flag].mean().item(), 'train/learning_rate': lr_at(step, len(steps), cfg),
               'train/gradient_norm': norm, 'system/tokens_per_second': tokens / seconds, 'system/seconds_per_step': seconds}
        if dev == 'cuda':
            row['system/gpu_memory_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
        log(row, step)
        print(f'step {step}/{len(steps)} label loss {row["train/loss_labels"]:.3f} text loss {row["train/loss_text"]:.3f} lr {row["train/learning_rate"]:.2e} '
              f'norm {norm:.2f} {tokens} tokens {seconds:.0f} s', flush=True)
        if step % cfg['save_every'] == 0 or step in due:
            save(step)
        if step in due:
            point(step)
    return max(done, until)


def next_job(cfg, total):
    """What this run needs next. A validation that failed for good (its .failed file) is left out, so that training goes on."""
    out = run_dir(cfg)
    done, seen = saved_step(out), out / 'validation'
    for p in points(cfg, total):
        name = f'step_{p:04d}'
        if (seen / f'{name}.json').exists() or (seen / f'{name}.failed').exists():
            continue
        ready = (out / 'adapters' / name).is_dir() and (seen / f'loss_{p:04d}.json').exists()
        if p and not ready:
            if done > p:  # cannot happen in a normal run
                raise RuntimeError(f'step {done} is saved, but the adapter or the loss of step {p} is missing')
            return 'train', p  # when step p is saved already, this only keeps its adapter and measures its loss
        return 'validate', p
    return ('done', total) if done >= total else ('train', total)


def log_results(cfg, log):
    """Finished validations go to the charts once each. best.json: the trained step that agrees best with the paid judge."""
    folder, best = run_dir(cfg) / 'validation', None
    for f in sorted(folder.glob('step_*.json')):
        step, r = int(f.stem.split('_')[1]), json.loads(f.read_text())
        mark = f.with_suffix('.logged')
        if not mark.exists():
            log({f'valid/{k}': v for k, v in r['summary'].items() if v is not None}, step)
            mark.touch()
        corr = r['summary'].get('reward_corr')
        if step and corr is not None and (best is None or corr > best['reward_corr']):
            best = dict(step=step, reward_corr=corr, adapter=str(run_dir(cfg) / 'adapters' / f'step_{step:04d}'))
    if best:
        write_json(run_dir(cfg) / 'best.json', best)
    return best


def logger(cfg):
    """Every number goes to metrics.jsonl in the run folder and to the run's W&B page (one run, resumed by every job). One row is one
    W&B step, so the page itself says how many rows it has: what it missed while W&B was down is sent by the next job."""
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    name, kept, run = out / 'wandb_run_id.txt', out / 'metrics.jsonl', None
    try:
        import wandb
        if not (name.exists() and name.read_text().strip()):
            name.write_text(secrets.token_hex(4))
        run = wandb.init(project=cfg['wandb_project'], name=cfg['run'], id=name.read_text().strip(), resume='allow', config=cfg, dir='/tmp',
                         save_code=False, settings=wandb.Settings(init_timeout=180, finish_timeout=300))  # the default waits forever while W&B is down
        run.define_metric('step')
        for part in ('train/*', 'valid/*', 'system/*'):
            run.define_metric(part, step_metric='step')
        rows, cut_off = [], 0
        for line in kept.read_text(errors='replace').splitlines() if kept.exists() else []:
            try:
                rows.append(json.loads(line))
            except ValueError:  # cut off by a shutdown: an empty row keeps its place, so that the numbering stays the same
                rows.append(dict(step=rows[-1]['step'] if rows else 0))
                cut_off += 1
        if cut_off:
            new = kept.with_name('metrics.new')
            new.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            new.rename(kept)
        missed = rows[run.starting_step:]  # the rows W&B has. run.step is 0 until the first log, also in a resumed run
        for row in missed:
            run.log(row)
        print(f'[W&B] connected: {run.url}' + (f'; {len(missed)} earlier rows sent' if missed else ''), flush=True)
    except Exception as exc:
        run = None
        why = str(exc).replace(os.getenv('WANDB_API_KEY') or '\0', '***').replace('\n', ' ')[:160]
        print(f'[W&B] NOT connected ({type(exc).__name__}: {why}): the numbers are kept in {kept} and sent later', flush=True)

    def log(values, step):
        row = dict(values, step=step)
        with open(kept, 'a') as f:
            f.write(json.dumps(row) + '\n')
        if run is not None:
            run.log(row)
    return log


def describe(cfg, data, valid, steps):
    tokens = [sum(data[i]['n'] for i in s) for s in steps]
    print(json.dumps(cfg, ensure_ascii=False))
    print(f'{len(data)} training samples {dict(Counter(d["task"] for d in data))}, {len(valid)} for the validation loss; validation after steps {points(cfg, len(steps))}')
    print(f'{len(steps)} steps; tokens per step min {min(tokens)}, mean {sum(tokens)/len(tokens):.0f}, max {max(tokens)}')
    mix = [sum(data[i]['task'] == 'claims' for i in s) for s in steps[:-1]]
    print(f'claims samples per step {min(mix)}-{max(mix)}; answer tokens {sum(len(d["answer"]) for d in data)/1e6:.2f} M, '
          f'label decisions {sum(len(d["labels"]) for d in data)}; share of the loss weight on label decisions '
          f'{sum(len(d["labels"]) for d in data)*cfg["label_weight"]/sum(sum(d["weights"]) for d in data):.1%}')
    print('learning rate at steps ' + ', '.join(f'{s}: {lr_at(s, len(steps), cfg):.1e}' for s in (1, cfg['warmup_steps'], len(steps) // 2, len(steps))))


def settings(cfg):
    """The run keeps the settings it was started with: other settings need another run name."""
    saved = run_dir(cfg) / 'config.json'
    if not saved.exists():
        write_json(saved, cfg)
        return
    old = json.loads(saved.read_text())
    changed = [k for k in set(cfg) | set(old) if old.get(k) != cfg.get(k)]
    if changed:
        sys.exit(f'this run was started with other settings ({", ".join(sorted(changed))}): nothing done')


def load(cfg, tokenizer):
    """(training samples, the validation samples of the loss: the first summary of every meeting, both tasks)"""
    encode, folder, seen, some = Encoder(tokenizer, cfg['label_weight']), Path(cfg['data']), set(), []
    for s in read(folder / 'validation.jsonl.gz'):
        if (s['group'], s['task']) not in seen:
            seen.add((s['group'], s['task']))
            some.append(s)
    train_rows = read(folder / 'train.jsonl.gz')
    assert not {s['meeting'] for s in train_rows} & {s['meeting'] for s in some}, 'a validation meeting is in the training file'
    return encode(train_rows), encode(some)


def test(folder, tokenizer):
    """Training, a shutdown, going on, validation points and the merge into the base model, all with a random toy model."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    import exam_judge
    cfg = dict(CFG, base=tokenizer, out=folder, run='tiny', valid_every=3, save_every=2, warmup_steps=2, batch_size=8, lr=1e-2, final_lr=1e-3)
    data, valid = load(cfg, tokenizer)
    data, valid = [d for d in data if d['n'] < 1500][:56], [d for d in valid if d['n'] < 2500][:24]
    steps, seen, out = plan(data, cfg), [], run_dir(cfg)
    describe(cfg, data, valid, steps)
    settings(cfg)
    log = lambda values, step: seen.append((step, values))
    result = lambda p, corr: write_json(out / 'validation' / f'step_{p:04d}.json', dict(step=p, summary=dict(reward_corr=corr)))
    assert points(cfg, len(steps)) == [0, 3, 6, 7] and next_job(cfg, len(steps)) == ('validate', 0)
    result(0, 0.9)
    assert next_job(cfg, len(steps)) == ('train', 3)
    judge = Judge(cfg, tiny=True)
    fresh = [p.detach().clone() for p in judge.params]
    train(judge, data, valid, steps, cfg, log, 3)
    assert next_job(cfg, len(steps)) == ('validate', 3) and saved_step(out) == 3

    # the adapter of step 3, merged into the base model the way the exam does it: the same losses?
    base = Path(folder) / 'toy_base'
    base.mkdir(exist_ok=True)
    again = Judge(cfg, tiny=True)
    plain = valid_loss(again, valid)
    tensors = {re.sub(r'\.base_layer\.', '.', k): v.detach().cpu().contiguous() for k, v in again.inner.state_dict().items() if '.lora_' not in k}
    tensors = {('model.language_model.' + k[len('model.'):] if k.startswith('model.') else k): v for k, v in tensors.items()}
    names = sorted(tensors)
    shards = {'a.safetensors': names[::2], 'b.safetensors': names[1::2]}
    for f, part in shards.items():
        save_file({k: tensors[k] for k in part}, str(base / f), metadata={'format': 'pt'})
    write_json(base / 'model.safetensors.index.json', dict(weight_map={k: f for f, part in shards.items() for k in part}))
    exam_judge.merge(out / 'adapters' / 'step_0003', base, Path(folder) / 'toy_merged')
    from safetensors.torch import load_file
    merged = {k: v for f in shards for k, v in load_file(str(Path(folder) / 'toy_merged' / f)).items()}
    with torch.no_grad():
        for k, p in again.inner.state_dict().items():
            if '.lora_' not in k:
                k = re.sub(r'\.base_layer\.', '.', k)
                p.copy_(merged['model.language_model.' + k[len('model.'):] if k.startswith('model.') else k])
    whole = valid_loss(again, valid)['per_sample']
    trained = json.loads((out / 'validation' / 'loss_0003.json').read_text())['per_sample']
    off, apart = (sum(abs(whole[k] - x[k]) for k in whole) / len(whole) for x in (trained, plain['per_sample']))
    print(f'merged model: loss differs by {off:.5f} from the model with the adapter, by {apart:.5f} from the one without')
    assert off < 0.1 * apart

    # a shutdown: a new process with the same random base and a fresh adapter goes on from the saved step
    result(3, 0.4)
    assert next_job(cfg, len(steps)) == ('train', 6)
    again = Judge(cfg, tiny=True)
    assert all(torch.equal(a, b) for a, b in zip(fresh, again.params)), 'the toy base is not the same'
    step = restore(again, optimizer(again, cfg), out)
    same = sum(torch.equal(a, b) for a, b in zip(judge.params, again.params))
    print(f'after a restart: step {step}; adapter parts equal to the saved ones {same} of {len(judge.params)}')
    assert step == 3 and same == len(judge.params)
    train(Judge(cfg, tiny=True), data, valid, steps, cfg, log, 5)  # stopped at 5, the last save is of step 4
    assert saved_step(out) == 4 and next_job(cfg, len(steps)) == ('train', 6)
    train(Judge(cfg, tiny=True), data, valid, steps, cfg, log, 6)
    result(6, 0.6)
    assert next_job(cfg, len(steps)) == ('train', 7)
    split = Judge(cfg, tiny=True)
    train(split, data, valid, steps, cfg, log, 7)
    (out / 'validation' / 'step_0007.failed').touch()
    assert next_job(cfg, len(steps)) == ('done', 7)
    assert log_results(cfg, log)['step'] == 6 and log_results(cfg, log)['step'] == 6
    order = [s for s, v in seen if 'train/loss_labels' in v]
    assert order == [1, 2, 3, 4, 5, 5, 6, 7], order
    assert [s for s, v in seen if 'valid/loss_labels' in v] == [0, 3, 6, 7] and [s for s, v in seen if 'valid/reward_corr' in v] == [0, 3, 6]

    # Training with interruptions against training without. The GPU kernels are not exact to the last bit, and Adam turns the sign of
    # a gradient near zero into a full step, so two uninterrupted runs differ as well: that is the measure.
    straight = []
    for name in ('whole_1', 'whole_2'):
        other = dict(cfg, run=name)
        straight.append(Judge(other, tiny=True))
        train(straight[-1], data, valid, steps, other, lambda values, step: None, 7)

    def gap(a, b):
        size = lambda xs, ys: math.sqrt(sum(((x - y) ** 2).sum().item() for x, y in zip(xs, ys)))
        return size(a.params, b.params) / size(fresh, b.params)
    noise, cut_up = gap(straight[0], straight[1]), min(gap(split, x) for x in straight)
    print(f'difference, relative to what the training changed: two uninterrupted runs {noise:.4f}, interrupted against uninterrupted {cut_up:.4f}')
    assert cut_up < 2 * noise + 0.01
    fresh_opt = optimizer(split, cfg)
    assert restore(split, fresh_opt, out) == 7
    saved = torch.load(newest(out) / 'state.pt', map_location='cpu', weights_only=True)['optimizer']
    loaded = fresh_opt.state_dict()
    assert saved['param_groups'] == loaded['param_groups'] and all(torch.equal(x.cpu(), loaded['state'][i][k].cpu()) for i, part in saved['state'].items() for k, x in part.items())
    print('all tests passed')


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ('check', 'kernels', 'probe', 'next', 'log'):
        mode.add_argument(f'--{name}', action='store_true')
    mode.add_argument('--train', type=int, metavar='STEP')
    mode.add_argument('--tiny', metavar='FOLDER')
    mode.add_argument('--rehearse', metavar='FOLDER')
    args = ap.parse_args()
    cfg, tokenizer = dict(CFG), '/storage/judge_data/qwen38_tokenizer'
    if args.tiny:
        return test(args.tiny, tokenizer)
    if args.next:
        settings(cfg)
        with gzip.open(Path(cfg['data']) / 'train.jsonl.gz', 'rb') as f:
            total = math.ceil(sum(1 for _ in f) / cfg['batch_size']) * cfg['epochs']
        print(*next_job(cfg, total))
        return
    if args.log:
        settings(cfg)
        print('best so far:', log_results(cfg, logger(cfg)))
        return
    if args.kernels or args.probe or args.rehearse or args.train is not None:
        from transformers import AutoConfig
        kernel_check(AutoConfig.from_pretrained(cfg['base']))
        if args.kernels:
            return
    data, valid = load(cfg, tokenizer)
    steps = plan(data, cfg)
    describe(cfg, data, valid, steps)
    if args.check:
        return
    if args.probe:
        return probe(Judge(cfg), data, valid, steps, cfg)
    if args.rehearse:
        return rehearse(Judge(cfg), valid, args.rehearse)
    if not 0 < args.train <= len(steps):
        sys.exit(f'--train needs a step from 1 to {len(steps)}')
    settings(cfg)
    log = logger(cfg)
    log_results(cfg, log)
    train(Judge(cfg), data, valid, steps, cfg, log, args.train)


if __name__ == '__main__':
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('USE_HUB_KERNELS', 'NO')  # as in the GRPO runs: the installed flash-linear-attention and causal-conv1d
    os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('TRITON_CACHE_DIR', '/storage/judge_sft/triton_cache')  # compiled kernels survive a shutdown: minutes saved
    main()
