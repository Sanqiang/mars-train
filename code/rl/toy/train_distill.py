#!/usr/bin/env python3
"""Trains the small base model by distillation and prints how many exam questions it solves.
  python toy/train_distill.py sdpo                 python toy/train_distill.py --list
Every step takes 256 answers and one update, as the supervised baseline does: train_data.py sft."""
import copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.distill import OPD, SDFT, SDPO, feedback, follow, jsd, reverse_kl, shorten
from rl_algos.online import Sample
from toy import world
from toy.train_data import main, with_solution


def distill(run, method, teacher, next_batch, rate=0.0, top=None):
    """next_batch() returns the questions, the answers, what the teacher reads in place of the question, and a remark. rate: how fast the teacher
    follows the student. top: compare only so many tokens and the rest, as for a large vocabulary."""
    student = run.model
    opt = torch.optim.AdamW(student.parameters(), lr=run.lr, weight_decay=0.0)
    for step in range(1, run.steps + 1):
        qs, texts, reads, remark = next_batch()
        with torch.no_grad():
            taught = world.distributions(teacher, reads, texts)
        now = world.distributions(student, qs, texts)
        if top:
            tokens = [d.topk(top).indices for d in now]
            now, taught = [[shorten(d, t) for d, t in zip(side, tokens)] for side in (now, taught)]
        batch = method.prepare([Sample(question=i, reward=0.0, old_logp=torch.zeros(len(a)), extra=dict(teacher=d))
                                for i, (a, d) in enumerate(zip(texts, taught))])  # of old_logp only the length counts
        loss = torch.stack([method.loss(s, d) for s, d in zip(batch, now)]).sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if rate:
            follow(teacher.parameters(), student.parameters(), rate)
        if step % run.every == 0:
            run.exam(step, f'distance to the teacher {loss.item():.3f}{remark}')


def opd(run, method=OPD(), own=1.0):
    """OPD: the student writes, the teacher comments every position (forward KL)"""
    teacher = world.load('teacher')

    def next_batch():
        qs = world.fresh_questions(run.rng, 256)
        return qs, run.write(qs, None if run.rng.random() <= own else teacher), qs, ''
    distill(run, method, teacher, next_batch)


def opd_reverse(run):
    """OPD with the reverse KL"""
    opd(run, OPD(divergence=reverse_kl))


def opd_jsd(run):
    """OPD with the JSD, beta 0.5"""
    opd(run, OPD(divergence=jsd))


def opd_half(run):
    """OPD, half of the batches written by the teacher (lambda 0.5)"""
    opd(run, own=0.5)


def kd(run):
    """the usual supervised distillation: all answers written by the teacher (lambda 0)"""
    opd(run, own=0.0)


def sdpo(run, method=SDPO(divergence=jsd), top=None):
    """SDPO as in the paper's experiments without written feedback: JSD, the teacher reads a right answer of the same group"""
    def next_batch():
        qs = [q for q in world.fresh_questions(run.rng, 32) for _ in range(8)]
        texts = run.write(qs)
        rows, reads = [], []
        for i in range(0, 256, 8):
            for j, shown in enumerate(feedback([world.correct(q, a) for q, a in zip(qs[i:i + 8], texts[i:i + 8])])):
                if shown is not None:
                    rows.append(i + j), reads.append(f'[{texts[i + shown]}]{qs[i]}')
        return [qs[i] for i in rows], [texts[i] for i in rows], reads, f', {32 - len(rows) // 8} of 32 questions without a right answer'
    distill(run, method, copy.deepcopy(run.model), next_batch, rate=0.05, top=top)


def sdpo_reverse(run):
    """SDPO with the reverse KL of its eq. 1"""
    sdpo(run, SDPO())


def sdpo_top4(run):
    """SDPO, comparing only the student's 4 likeliest characters and the rest (sec. A.3)"""
    sdpo(run, top=4)


def sdft(run, method=SDFT()):
    """SDFT: the student writes, its own slow copy comments with the correct solution in front (forward KL)"""
    def next_batch():
        qs = world.fresh_questions(run.rng, 256)
        return qs, run.write(qs), [with_solution(q) for q in qs], ''
    distill(run, method, copy.deepcopy(run.model), next_batch, rate=0.05)


def sdft_reverse(run):
    """SDFT with the reverse KL of its eq. 1"""
    sdft(run, SDFT(divergence=reverse_kl))


if __name__ == '__main__':
    main({f.__name__: f for f in (opd, opd_reverse, opd_jsd, opd_half, kd, sdpo, sdpo_reverse, sdpo_top4, sdft, sdft_reverse)}, __doc__)
