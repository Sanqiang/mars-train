#!/usr/bin/env python3
"""A rehearsal of the variants of OPD in meeting/train_distill.py: the small world, the stand-ins and the checks are those of rehearse_distill.py. Every
variant runs from its first to its last step; those that keep something between two steps are also killed in the middle and started again.
  python tests/rehearse_opd.py                          everything, about 25 minutes
  python tests/rehearse_opd.py --work FOLDER --only skd,gad"""
import json, os, re, shutil
from statistics import fmean

import rehearse_distill as r
import torch
from rehearse_distill import FACT, SPOKEN, STEPS, WRITTEN, check, compare, good, named, records, requests, start, steps, validations

# Settings for this world: summaries of at most 8 tokens. lr as in rehearse_distill.start, 0.002, where nothing else stands.
SETTINGS = dict(prefixopd=dict(longest=8), tropd=dict(longest=4), kdrl=dict(first=0.5, fall=0), veto=dict(first=0.8), distillm=dict(buffer=96), crisp=dict(every=5), rlsd=dict(every=3), skd=dict(top=4), gad=dict(companion=dict(lr=0.01, alone=4, warmup=4)))
CUT = ('distillm', 'crisp', 'gad', 'reopold', 'srpo')  # an old batch, a teacher that is renewed now and then, a second model, a schedule, a judge
FALLS = ('crisp',)  # it learns to write less, and the judge pays for what is there
MAY_FAIL = ('gad', 'purified', 'rlsd', 'rlcsd', 'reopold', 'taopd', 'lightning', 'scope', 'uniopd')  # 16 steps are few for them: only no worse


def arrange(algo):
    """What a method needs beside the usual teacher."""
    models = r.WORK / 'models'
    if algo in ('gold', 'alm'):
        return dict(OPD_TEACHER=str(models / 'other'))
    if algo == 'sdzero':  # the student of this world has learned to read a verdict, so it is a checkpoint of the first phase
        folder = models / 'reviser' / 'step_20'
        if not folder.exists():
            shutil.copytree(models / 'student', folder)
            (folder.parent / 'settings.json').write_text(json.dumps(dict(algo='reviser')))
        return dict(STUDENT_MODEL_PATH=str(folder))
    if algo == 'mopd':
        second = models / 'teacher2'
        if not second.exists():
            shutil.copytree(models / 'teacher', second)
            model = r.Model.from_pretrained(second)
            model.lm_head.weight.data += 0.01 * torch.randn_like(model.lm_head.weight)
            model.save_pretrained(second)
        return dict(OPD_TEACHERS=json.dumps({'AISHELL4': str(second), 'other': str(models / 'teacher')}), OPD_TEACHER='')
    return {}


def one(algo):
    before, extra = requests(), arrange(algo)
    log, code = start(algo, algo, settings=SETTINGS.get(algo), **extra)
    made = requests() - before
    if code or f'finished at step {STEPS}' not in log:
        return check(f'{algo}: runs to its end', False, log[-3500:])
    scores, rows = validations(algo), [x for rec in records(algo) for x in rec['rollouts']]
    check(f'{algo}: runs to its end, every step is in the charts', set(steps(algo)) == set(range(1, STEPS + 1)))
    first, last = scores[0], scores[STEPS]
    wanted = last < first if algo in FALLS else last > first - 0.05 if algo in MAY_FAIL else last > first + 0.15
    check(f'{algo}: validation {first:.3f} before, {last:.3f} after', wanted)
    judged = any(x['judgement'] for x in rows)
    kind = r_method(algo)
    check(f'{algo}: the judge is {"asked about the training summaries" if kind.judged else "only asked for the validations"}, {made} requests',
          judged == bool(kind.judged) and (made < 700 or judged))
    trouble = [line for line in log.splitlines() if re.search(r'metrics\] (?!logged)|Traceback|Error|out of memory', line) and 'embeddings' not in line]
    check(f'{algo}: no complaint in the log', not trouble, trouble)
    if algo in CUT:
        cut = algo + 'cut'
        start(cut, algo, until=r'Step 7\]', settings=SETTINGS.get(algo), **extra)
        start(cut, algo, until=r'Step 13\]', settings=SETTINGS.get(algo), **extra)
        start(cut, algo, settings=SETTINGS.get(algo), **extra)
        compare(algo, cut)


def r_method(algo):
    from rl_algos.opd import OPD_VARIANTS
    from rl_algos.opd_scores import OPD_SCORED
    from rl_algos.opd_words import OPD_WORDS
    return {**OPD_VARIANTS, **OPD_SCORED, **OPD_WORDS}[algo]


def details(ran):
    """Whether the special things have really happened."""
    import distill_teacher as D
    log = lambda name: (r.WORK / f'{name}.log').read_text(encoding='utf-8')
    if 'distillm' in ran:
        old = log('distillm').count('old summaries')
        check(f'distillm: {old} of {STEPS} steps learned from old summaries, and only the others are in the rollout file',
              0 < old < STEPS and len({x['global_step'] for x in records('distillm')}) == STEPS - old, old)
    if 'crisp' in ran:
        length = lambda n: fmean(len(named(x['summary'], WRITTEN)) for rec in records('crisp') if n(rec['global_step']) for x in rec['rollouts'])
        check(f'crisp: {length(lambda n: n < 4):.1f} sentences per summary at first, {length(lambda n: n > 13):.1f} at the end',
              length(lambda n: n > 13) < length(lambda n: n < 4) - 0.5)
        check('crisp: the teacher was told to be brief', all(x['teacher_reads'] == D.BRIEF for rec in records('crisp') for x in rec['rollouts']))
    if 'prefixopd' in ran:
        longest = {n: max(x['response_tokens'] for rec in records('prefixopd') if rec['global_step'] == n for x in rec['rollouts']) for n in (1, 6, 16)}
        check(f'prefixopd: at most {longest} tokens written at steps 1, 6 and 16', longest[1] == 1 and longest[6] == 3 and longest[16] > 4, longest)
    if 'skd' in ran and 'tml' in ran:
        wrong = lambda run: fmean(any(k not in named(rec['transcript'], SPOKEN) for k in named(x['summary'], WRITTEN)) for rec in records(run)
                                  if rec['global_step'] < 3 for x in rec['rollouts'])
        check(f'skd: {wrong("skd"):.0%} of the first summaries invent something, {wrong("tml"):.0%} where the student writes alone', wrong('skd') < wrong('tml') - 0.1)
    if 'distillm2' in ran:
        halves = [[fmean(x['summary'] == good(named(rec['transcript'], SPOKEN)) for x in some) for some in (rec['rollouts'][:2], rec['rollouts'][2:])]
                  for rec in records('distillm2') if rec['global_step'] < 4]
        mine, theirs = map(fmean, zip(*halves))
        check(f'distillm2: the second half of the summaries is the teacher\'s: {theirs:.0%} without a mistake, {mine:.0%} of the student\'s', theirs > mine + 0.3)
    if 'opsd' in ran:
        check('opsd: the teacher read the key facts', all(x['teacher_reads'].startswith(D.FACTS.split('{')[0]) for rec in records('opsd') for x in rec['rollouts']))
    if 'sdzero' in ran:
        def said(rec):
            some = [x for x in rec['rollouts'] if x['teacher_reads']]
            scores = [x['reward'] for x in some]
            limit = sorted(scores)[(len(scores) - 1) // 2]
            limit = min((x for x in scores if x > limit + 1e-6), default=max(scores) if min(scores) < max(scores) - 1e-6 else 2)  # many share the best score
            return [D.VERDICT[x['reward'] > limit - 1e-6].format(x['summary']) == x['teacher_reads'] for x in some]
        parts = [x for rec in records('sdzero') for x in said(rec)]
        check(f'sdzero: each of {len(parts)} teachers read its own summary and whether it is one of the better half', parts and all(parts))
    if 'rlcsd' in ran:
        shown = [(x, y) for rec in records('rlcsd') for x in rec['rollouts'] if x['teacher_reads'] for y in rec['rollouts'] if D.SIBLING.format(y['summary']) + '\n\n' in x['teacher_reads']]
        check('rlcsd: the teacher read a summary that is at least as good, never the one in question by its place', shown and all(y['reward'] >= min(x['reward'], y['reward']) for x, y in shown))
    if 'gad' in ran:
        rates = [float(x) for x in re.findall(r'discriminator is right in (\d+)%', log('gad'))]
        check(f'gad: the discriminator is right in {rates[0]:.0f}% of the pairs at first, in up to {max(rates):.0f}% later', rates[0] <= 50 < max(rates))


def beyond():
    """Teachers that are made of several models: how good they are, and a run with one."""
    models = r.WORK / 'models'
    mix = lambda **w: json.dumps({('base' if k == 'base' else str(models / k)): v for k, v in w.items()})
    reward = lambda log: float(re.search(r'validation/reward=(\S+)', log)[1])
    alone, _ = start('score', 'opd', '--score')
    log, code = start('score', 'opd', '--score', OPD_TEACHERS=mix(teacher=1, base=0), OPD_TEACHER='')
    check(f'--score: 1 of the teacher and 0 of the base get what the teacher gets alone, {reward(log):.3f}', code == 0 and reward(log) == reward(alone), log[-1500:])
    log, code = start('score', 'opd', '--score', OPD_TEACHERS=mix(teacher=0, base=1), OPD_TEACHER='')
    check(f'--score: 0 and 1 get what the student gets, {reward(log):.3f}', code == 0 and abs(reward(log) - validations('tml' if 'tml' in RAN else RAN[0])[0]) < 1e-3, log[-1500:])
    log, code = start('mix', 'opd', settings=dict(divergence='reverse_kl'), OPD_TEACHERS=mix(teacher=1.25, base=-0.25), OPD_TEACHER='')
    scores = validations('mix')
    check(f'opd with 1.25 of the teacher and -0.25 of the base: {scores[0]:.3f} before, {scores[STEPS]:.3f} after', code == 0 and scores[STEPS] > scores[0] + 0.15, log[-1500:])
    log, code = start('mix', 'opd', settings=dict(divergence='reverse_kl'), OPD_TEACHERS=mix(teacher=1.5, base=-0.5), OPD_TEACHER='')
    check('with other weights the run is not continued', code != 0 and 'was started with' in log, log[-800:])


def refusals():
    def refused(name, reason, *args, **kw):
        log, code = start(*args, **kw)
        check(name, code != 0 and reason in log and 'Step' not in log, (code, log[-900:]))
    models = r.WORK / 'models'
    refused('a setting that the method does not have', 'has no setting', 'none', 'tip', settings=dict(shre=0.2))
    refused('a setting that the course of the run would overwrite', 'cannot be set', 'none', 'veto', settings=dict(beta=0.8))
    refused('also one that is the last value of that course', 'cannot be set', 'none', 'kdrl', settings=dict(beta=0.002))
    refused('a number of answers that nobody looks at', 'no effect', 'none', 'kdrl', settings=dict(answers=4))
    refused('a following teacher where it stands still', 'no effect', 'none', 'gopd', settings=dict(follow=0.5))
    refused('a setting without effect here', 'no effect', 'none', 'tml', settings=dict(passes=4))
    refused('another divergence for a method that has its own', 'no effect', 'none', 'lsm', settings=dict(divergence='reverse_kl'))
    refused('a teacher that writes cannot also know more', 'show_facts is for teachers that only read', 'none', 'skd', settings=dict(show_facts=True))
    refused('a companion setting that does not exist', 'has no setting', 'none', 'gad', settings=dict(companion=dict(rate=1)))
    refused('mopd with one teacher', 'two teachers', 'none', 'mopd')
    refused('mopd without a teacher for some meetings', 'Name one for "other"', 'none', 'mopd', OPD_TEACHER='',
            OPD_TEACHERS=json.dumps(dict(AISHELL4=str(models / 'teacher'), AliMeeting=str(models / 'other'))))
    refused('sdzero without its first phase', 'run_offline.sh reviser', 'none', 'sdzero')
    refused('a teacher with other words for a method that compares tables', 'not the same vocabulary', 'none', 'tml', OPD_TEACHER=str(models / 'other'))
    refused('several teachers for a method that teaches itself', 'takes one teacher', 'none', 'opsd', OPD_TEACHERS=json.dumps({str(models / 'teacher'): 1.0}))
    refused('old summaries of a run that does not exist', 'There are no summaries', 'none', 'lightning', settings=dict(rollouts='baseline-mixed-nothing'))
    log, code = start('none', 'tml', REHEARSAL_STEPS='2')
    check('after all these refusals the name is still free', code == 0 and 'finished at step 2' in log, log[-1500:])
    if 'reopold' in RAN:
        refused('a method with a schedule cannot be made longer', 'was started with', 'reopold', 'reopold', REHEARSAL_STEPS='20')


def main(options):
    global RAN
    from rl_algos.opd import OPD_VARIANTS
    from rl_algos.opd_scores import OPD_SCORED
    from rl_algos.opd_words import OPD_WORDS
    RAN = options.only.split(',') if options.only else [*OPD_VARIANTS, *OPD_SCORED, *OPD_WORDS]
    for algo in RAN:
        one(algo)
    details(RAN)
    if not options.only:
        beyond()
        log, code = start('old', 'lightning', settings=dict(rollouts='tml'))
        check('lightning from the summaries of another run: nothing is written, every step learns from old ones', code == 0 and log.count('old summaries') == STEPS
              and not (r.WORK / 'rollouts' / 'old.jsonl').read_text(), log[-1500:])
        refusals()


if __name__ == '__main__':
    r.rehearse(main, __doc__)
