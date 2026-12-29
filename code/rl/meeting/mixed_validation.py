"""Validation telemetry. Only aggregate scores are stored, outside model snapshots."""
import json
import math
import mixed_metrics as diag
import mixed_archive as archive
import mixed_coverage as coverage
import mixed_keyfacts as keyfacts
import mixed_luna_metrics as luna_metrics
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from mixed_split import VALIDATION_COUNT as TOTAL
PREFIX = 'validation/'
DIVERSITY_EVERY = 5

def metrics(step, scores, session=None, parts=None):
    if not scores:
        return {}
    if not set(scores) <= set(map(str, range(TOTAL))):
        raise ValueError('Invalid validation indices')
    values = list(scores.values())
    if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        raise ValueError('Invalid validation rewards')
    n = len(values)
    mean = sum(values) / n
    row = {'checkpoint_step': int(step), 'progress': 100.0*n/TOTAL,
           'running_reward': mean, 'zero_reward_rate': values.count(0)/n}
    if n == TOTAL:
        row['reward'] = mean
        row.update(diag.reward_stats(values))
        try:
            cohorts=json.loads(os.getenv('MIXED_VALIDATION_COHORTS','{}'))
            row.update(diag.cohort_rewards(scores,cohorts))
        except (TypeError,ValueError,KeyError):pass
        del row['reward_mean'],row['zero_rate']
        row['reward_sem']=row['reward_std']/math.sqrt(n-1)
        row.update(coverage.validation_parts(parts,TOTAL))
        if session:
            details,claims,failed,calls,gen_s,wall=session
            obs=list(details.values())
            row.update(detail_coverage=len(obs)/n, session_parse_failures=failed,session_requests=calls,
                       session_generation_s=gen_s, session_wall_s=wall,session_rated=len(claims))
            if calls:row['session_parse_success_rate']=1-failed/calls
            if wall>0:row['session_examples_per_hour']=3600*len(obs)/wall
            if len(obs)==n:
                row.update(diag.output_stats(obs))
                row.update(diag.claim_stats(list(claims.values())))
                # Lengths of the finished summaries; a cut-off or empty one has none (it shows in the two rates).
                row.update(diag.dist('answer_chars',[x['answer_chars'] for x in obs if x['answer_chars']>0],False))
                row['empty_answer_rate']=sum(x['answer_chars']==0 for x in obs)/n
                # Every output, also one that was cut off. Details kept on the disk by older code have no length.
                sized=[x for x in obs if x.get('budget') and x.get('length') is not None]
                if len(sized)==n:
                    row['length_to_budget_mean']=sum(x['length']/x['budget'] for x in sized)/n
                    row['over_budget_rate']=sum(bool(x['truncated'] or x['length']>x['budget']) for x in sized)/n
                    finished=[x for x in sized if not x['truncated'] and x['answer_chars']>0]
                    if finished:row['length_to_budget_finished_mean']=sum(x['length']/x['budget'] for x in finished)/len(finished)
                try:
                    row.update(coverage.validation(details,claims,scores,json.loads(os.getenv('MIXED_VALIDATION_COHORTS','{}')),parts))
                except Exception as exc:
                    print('[coverage metrics]',type(exc).__name__,flush=True)
    row.update(completed=n,remaining=TOTAL-n)
    return {PREFIX+k:v for k,v in row.items()}

def event_dir(root, run_id):
    return Path(root) / '.validation-metrics' / run_id

def save_text(temp, path, text):
    """On the disk before the rename: a machine that dies leaves the old file or the new one, not an empty one."""
    with open(temp, 'w') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)

def record(root, run_id, step, scores, session=None, luna_rows=None, samples=None, parts=None):
    if not run_id or not scores:
        return
    row = metrics(step, scores, session, parts)
    if luna_rows and len(scores) == TOTAL:
        try:
            row.update(luna_metrics.aggregate(luna_rows, 'val_luna'))
        except Exception as exc:
            print('[Luna validation metrics]', type(exc).__name__, flush=True)
    archive.metrics(row)
    if len(scores) == TOTAL:  # the trainer turns these into a comparison and a table
        row = dict(row, _scores=[scores[str(i)] for i in range(TOTAL)], _samples=samples or [])
    folder = event_dir(root, run_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{int(step):012d}-{len(scores):03d}.json'
    if not path.exists() and not path.with_suffix('.sent').exists():
        save_text(path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp'), path, json.dumps(row, allow_nan=False))
    return row

def safe_record(*args, **kwargs):
    try:
        return record(*args, **kwargs)
    except Exception as exc:
        print('[Validation metrics] local snapshot failed:',type(exc).__name__,flush=True)


def checkpoint_event(root,run_id,step,phase,data):
    if not run_id:return
    try:
        folder=event_dir(root,run_id)
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{int(step):012d}-ckpt-{phase}.json'
        if path.with_suffix('.sent').exists():return
        save_text(path.with_suffix('.tmp'),path,json.dumps({'checkpoint/step':int(step), **diag.prefixed('checkpoint',data)},allow_nan=False))
    except Exception as exc:
        print('[checkpoint metrics]',type(exc).__name__,flush=True)

class ValidationLogger:
    """Use one W&B writer and its monotone history index, including after resume."""
    def __init__(self, run, root, store=None, resume_step=0):
        self.run = run
        self.folder = event_dir(root, run.id)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, name='validation-metrics', daemon=True)
        # Every chart W&B shows is a line of mixed_metrics.LAYOUT, drawn against the step of its section.
        for shown,_,_ in diag.LAYOUT:
            step=diag.axis(shown)
            if shown.startswith('samples/'):continue  # tables
            if step:run.define_metric(shown,step_metric=step,step_sync=False)
            else:
                try:run.define_metric(shown,hidden=True)  # a step is an axis, not a chart of its own
                except TypeError:run.define_metric(shown)
        self.keyfacts_usd=0.
        try:self.keyfacts_usd=keyfacts.cost()
        except Exception as exc:print('[metrics] key-fact cost unavailable:',type(exc).__name__,flush=True)
        self.previous={}
        self.scores={}  # step: the 32 rewards
        self.samples={}  # step: rows of the fixed meetings
        self.meetings=None  # set by the trainer, one dict per training meeting
        self.started=None
        self.totals=coverage.Totals(self.folder/'totals.state')
        self.idle_hours=(time.time()-self.totals.data['time'])/3600 if 'time' in self.totals.data else None
        self.totals.add(sessions=1)
        self.batches=self.updates=self.examples=self.used=0
        self.diversity_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='diversity')
        self.diversity_job=None
        if store is not None:
            try:
                for step in store.steps():
                    if step<=resume_step:
                        value=store.reward(step)
                        if value is not None:self.previous[step]=value
            except Exception as exc:
                print('[metrics] previous rewards unavailable:',type(exc).__name__,flush=True)
        for prior in self.folder.glob(f'*-{TOTAL:03d}.sent'):
            try:
                row=json.loads(prior.read_text())
                self.previous[row['validation/checkpoint_step']]=row['validation/reward']
                self.remember(row)
            except (OSError,KeyError,ValueError):pass
        self.drain()
        self.thread.start()

    def _watch(self):
        while not self.stop.wait(10):
            self.drain()

    def remember(self,row):
        step=row['validation/checkpoint_step']
        if row.get('_scores'):self.scores[step]=row['_scores']
        if row.get('_samples'):self.samples[step]=row['_samples']

    def compare(self,step):
        """The same 32 meetings against step 0, and the fixed summaries of every step in one table."""
        row={}
        now,first=self.scores.get(step),self.scores.get(0)
        if step>0 and now and first:
            gain=coverage.paired(now,first)
            row.update({'validation/gain_vs_step0':gain['mean'],'validation/gain_vs_step0_sem':gain['sem'],
                        'validation/better_than_step0_rate':gain['better_rate'],
                        'validation/worse_than_step0_rate':gain['worse_rate']})
        if self.samples.get(step):
            try:
                import wandb
                width=len(coverage.SAMPLE_COLUMNS)  # rows of another width were written by older code
                row['samples/validation']=wandb.Table(columns=coverage.SAMPLE_COLUMNS,
                    data=[r for s in sorted(self.samples) for r in self.samples[s] if len(r)==width])
            except Exception as exc:
                print('[Validation samples]',type(exc).__name__,flush=True)
        return row

    def drain(self):
        try:
            with self.lock:
                for path in sorted(self.folder.glob('*.json')):
                    try:
                        row=json.loads(path.read_text())
                        if not isinstance(row,dict):raise ValueError('not a row')
                    except ValueError:
                        # Cut short by a machine that died. Set aside: it must not hold back every later validation.
                        path.rename(path.with_suffix('.bad'))
                        print('[Validation metrics] unreadable, set aside:',path.name,flush=True)
                        continue
                    if 'validation/reward' in row:
                        step=row['validation/checkpoint_step'];value=row['validation/reward']
                        try:
                            self.remember(row)
                            row.update(self.compare(step))
                        except Exception as exc:
                            print('[Validation comparison]',type(exc).__name__,flush=True)
                        older={k:v for k,v in self.previous.items() if k<step}
                        if older:row['validation/reward_delta']=value-older[max(older)]
                        # Step 0 is a reference, not a saved optimizer checkpoint.
                        if step > 0:
                            older.pop(0, None)
                            older[step]=value
                            best=max(older,key=lambda k:(older[k],k))  # a tie goes to the later step, as in B2
                            row.update({'validation/best_reward':older[best],'validation/best_step':best})
                        self.previous[step]=value
                    cost=row.get('val_luna/cost_usd')
                    shown=diag.sections({k:v for k,v in row.items() if not k.startswith('_')})
                    if len(shown)>1:self.run.log(shown,commit=True)  # more than the step it belongs to
                    path.rename(path.with_suffix('.sent'))
                    if cost:
                        self.totals.add(validation_usd=cost)
                        self.totals.save()  # the file is marked sent: counted now or never
                    print('[Validation metrics] logged',path.stem,flush=True)
        except Exception as exc:
            print('[Validation metrics] pending retry:',type(exc).__name__,flush=True)

    def start_diversity(self,batches,judged,examples,step):
        """Hand the texts to a separate CPU process. Training never waits for the result."""
        if self.batches%DIVERSITY_EVERY!=1 or (self.diversity_job and not self.diversity_job.done()):
            return
        # An unfinished output (cut off, empty) is no summary: not compared with the others.
        data=json.dumps({'texts':[[str(t) for t in texts] for _,texts in batches],
            'judged':[dict(parse_ok=r.parse_ok and not getattr(r,'unfinished',None),reward=r.reward,claims=r.claims)
                      for r in judged]})
        self.diversity_job=self.diversity_pool.submit(self._diversity,data,examples,int(step))

    def _diversity(self,data,examples,step):
        try:
            env={k:v for k,v in os.environ.items() if 'KEY' not in k and 'TOKEN' not in k}
            env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
            start=time.perf_counter()
            out=subprocess.run(['nice','-n','10',sys.executable,str(Path(__file__).with_name('mixed_diversity.py')),'--report'],
                input=data,env=env,capture_output=True,text=True,timeout=300,check=True).stdout.splitlines()
            for line in out[:-1]:print(line,flush=True)
            row=json.loads(out[-1])
            row.update({'timing/diversity_s':time.perf_counter()-start,'progress/examples_seen':examples,
                        'train/global_step':step})  # the step it was measured at: the result arrives later
            archive.metrics(row)
            with self.lock:self.run.log(diag.sections(row),commit=True)
        except Exception as exc:
            print('[diversity] skipped',type(exc).__name__,flush=True)

    def _coverage(self,attempt,batches,judged,row):
        if not self.meetings or not judged:return {}
        return coverage.training(batches,judged,[self.meetings[i] for i in attempt.indices])

    def _totals(self,attempt,batches,judged,row):
        total=self.totals
        with self.lock:
            total.add(train_usd=row.get('luna/cost_usd',0),generated_tokens=row.get('rollout/output_tokens_total',0))
            total.data['time']=time.time()
            data=dict(total.data)
            total.save()
        out={'cost/train_usd_total':data['train_usd'],'cost/validation_usd_total':data.get('validation_usd',0.),
             'cost/keyfacts_usd':self.keyfacts_usd,
             'cost/usd_total':data['train_usd']+data.get('validation_usd',0.)+self.keyfacts_usd,
             'session/number':data['sessions'],'cost/generated_tokens_total':data['generated_tokens']}
        if self.started is not None:  # only with the first batch after a start
            out['session/startup_s']=attempt.start-self.started
            if self.idle_hours is not None:out['session/stopped_hours']=self.idle_hours
            self.started=None
        return out

    def _time_shares(self,attempt,batches,judged,row):
        whole=row['timing/attempt_s']
        share={k:attempt.stage.get(v,0.)/whole for k,v in (('reference','reference_wall_s'),('update','update_wall_s'))}
        out={f'timing/{k}_fraction':v for k,v in share.items()}
        out['timing/other_fraction']=max(0.,1-sum(share.values())-row['timing/generation_fraction']-row.get('timing/judge_wait_fraction',0.))
        tokens=row.get('grpo/num_valid_tokens')
        if tokens and attempt.stage.get('backward_wall_s'):out['timing/trained_tokens_per_s']=tokens/attempt.stage['backward_wall_s']
        return out

    def _efficiency(self,attempt,batches,judged,row):
        """Where a step loses time: the slowest judge call, the judge's reasoning, prompts computed again per candidate."""
        out={}
        if 'early_update_s' in attempt.stage:out['timing/early_update_fraction']=attempt.stage['early_update_s']/row['timing/attempt_s']
        spent=row.get('luna/output_tokens')
        if spent:
            out['luna/reasoning_share']=row.get('luna/reasoning_tokens',0)/spent
            out['luna/output_tokens_per_summary']=spent/row['luna/summaries']
        slow=[item['score_s'] for item in luna_metrics.collect(judged)]
        if slow:out['luna/summary_latency_max_s']=max(slow)
        answers=[seq.size(1)-n for n,(seqs,_) in zip(attempt.lengths,batches) for seq in seqs]
        if answers:
            prompts=sum(n*len(seqs) for n,(seqs,_) in zip(attempt.lengths,batches))
            out['rollout/prompt_token_share']=prompts/(prompts+sum(answers))
            out['rollout/decode_idle_fraction']=1-sum(answers)/(len(answers)*max(answers))
        return out

    def log_attempt(self,attempt,batches,judged,groups,gen_s,step,payload=None):
        row={} if payload is None else dict(payload)
        try:
            row.update(attempt.report(batches,judged,groups,gen_s))
            row['progress/examples_seen']=row.pop('attempt/examples_seen')
            if not self.batches:self.first_start=attempt.start
            self.batches+=1;self.updates+=int(bool(groups));self.examples+=len(batches);self.used+=row['grpo/used_candidates']
            hours=max(1e-9,(time.perf_counter()-self.first_start)/3600)
            row.update({'attempt/session_update_rate':self.updates/self.batches,
                        'timing/session_updates_per_hour':self.updates/hours,
                        'timing/session_prompts_per_hour':self.examples/hours,
                        'timing/session_used_candidates_per_hour':self.used/hours})
        except Exception as exc:
            print('[attempt metrics]',type(exc).__name__,flush=True)
        finally:
            diag.active.set(None)
        # Flat groups and skipped attempts are logged too. They have no step of their own: the row is drawn at
        # the last finished update, so a skipped batch shows as a second point at that step.
        try:
            self.start_diversity(batches, judged, attempt.seen, step)
        except Exception as exc:
            print('[diversity] skipped', type(exc).__name__, flush=True)
        try:
            row.update(luna_metrics.aggregate(luna_metrics.collect(judged), 'luna', getattr(attempt, 'prewarms', ())))
        except Exception as exc:
            print('[Luna training metrics]', type(exc).__name__, flush=True)
        for part in (self._coverage,self._totals,self._time_shares,self._efficiency):
            try:
                row.update(part(attempt,batches,judged,row))
            except Exception as exc:  # a failed diagnostic must not stop the training
                print('[extra metrics]',part.__name__,type(exc).__name__,flush=True)
        row['train/global_step']=int(step)
        archive.metrics(row)  # everything that was measured, under its own name
        with self.lock:self.run.log(diag.sections(row),commit=True)  # W&B: the listed charts only

    def close(self):
        self.stop.set()
        self.thread.join()
        self.diversity_pool.shutdown(wait=True)
        self.drain()
