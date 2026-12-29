"""Scalar training diagnostics. Never retain meeting text, responses or CUDA tensors."""
from collections import Counter
from contextvars import ContextVar
from math import sqrt, isfinite
from statistics import fmean, pstdev
from time import perf_counter

active = ContextVar('current_attempt', default=None)

def dist(name, xs, full=True):
    a = sorted(float(x) for x in xs if isfinite(x))
    if not a: return {}
    def q(p):
        i = (len(a)-1)*p
        j = int(i)
        return a[j] + (a[min(j+1,len(a)-1)]-a[j])*(i-j)
    out = {'mean': fmean(a), 'p50': q(.5), 'p90': q(.9)}
    if full: out.update(min=a[0], max=a[-1], std=pstdev(a), p10=q(.1))
    return {name+'_'+k:v for k,v in out.items()}

def output_counts(tokens, end, think_end, cap):
    n = len(tokens) if end is None else end
    content = n-int(end is not None)
    if think_end is None:  # Direct answers contain no generated thinking prefix.
        return dict(output_tokens=n, truncated=int(end is None), think_tokens=0,
                    answer_tokens=content, thinking_unclosed=0, think_cap_hit=0)
    at = tokens.index(think_end) if think_end in tokens else -1
    closed = 0 <= at < n
    return dict(output_tokens=n, truncated=int(end is None),
                think_tokens=at if closed else content,
                answer_tokens=max(0,content-at-1) if closed else 0,
                thinking_unclosed=int(not closed), think_cap_hit=int(bool(cap) and closed and at==cap))

def generated(tokens, end, think_end, cap):
    m = active.get()
    if m is not None: m.outputs.append(output_counts(tokens,end,think_end,cap))

def prompt_length(n):
    m = active.get()
    if m is not None: m.inputs.append(n)

def count(name):
    m = active.get()
    if m is not None: m.counts[name]+=1

def claim_counts(r):
    return dict(claims=r.num_claims, unsupported=r.num_unsupported,
                contradicted=r.num_contradicted, faithful=r.faithfulness_rate)

def part_means(results):
    """Mean precision and mean recall of the summaries the judge scored (an unfinished output has none). Recall
    only where the meeting has key facts. quality: the reward before the length check."""
    out={}
    for name,key in (('precision','precision_mean'),('recall','recall_mean'),('copied','copied_share_mean'),
                     ('quality','quality_mean')):
        values=[v for v in (getattr(r,name,None) for r in results) if v is not None]
        if values: out[key]=fmean(values)
    return out

def length_stats(results):
    """The length check over every output that has a budget, the unfinished ones too: one that was cut off
    counts as over the budget. factor_mean: the summaries the judge scored."""
    sized=[r for r in results if getattr(r,'budget',None)]
    if not sized: return {}
    cut=[getattr(r,'unfinished',None)=='truncated' for r in sized]
    out={'to_budget_mean':fmean(r.length/r.budget for r in sized),
         'over_budget_rate':fmean(c or r.length>r.budget for c,r in zip(cut,sized)),
         'truncated_rate':fmean(cut),'budget_mean':fmean(r.budget for r in sized)}
    # The finished summaries alone: a cut-off output is many times its budget and would swamp the mean.
    finished=[r for r in sized if not getattr(r,'unfinished',None)]
    if finished: out['to_budget_finished_mean']=fmean(r.length/r.budget for r in finished)
    factors=[r.length_factor for r in sized if getattr(r,'length_factor',None) is not None]
    if factors: out['factor_mean']=fmean(factors)
    return out

def claim_stats(rows):
    if not rows: return {}
    n=sum(d['claims'] for d in rows)
    out={'claims_total':n, 'claims_per_answer':n/len(rows),
         'faithfulness_mean':fmean(d['faithful'] for d in rows),
         'fully_supported_rate':fmean(d['faithful']==1 for d in rows)}
    for k in ('unsupported','contradicted'):
        v=sum(d[k] for d in rows)
        out[k+'_claims']=v
        out['answers_with_'+k+'_rate']=fmean(d[k]>0 for d in rows)
        if n: out[k+'_claim_rate']=v/n
    if n: out['supported_claim_rate']=1-(out['unsupported_claims']+out['contradicted_claims'])/n
    return out

def output_stats(rows):
    if not rows:return {}
    out={k+'_rate':fmean(d[k] for d in rows) for k in ('truncated','thinking_unclosed','think_cap_hit')}
    for k in ('output_tokens','think_tokens','answer_tokens'):
        out.update(dist(k,[d[k] for d in rows],False))
    total=sum(d['output_tokens'] for d in rows)
    out['output_tokens_total']=total
    if total:out['thinking_token_fraction']=sum(d['think_tokens'] for d in rows)/total
    return out

def reward_stats(values):
    out=dist('reward',values)
    if values:
        out.update(perfect_rate=fmean(x>=1 for x in values),zero_rate=fmean(x==0 for x in values),
                   below_0_5_rate=fmean(x<.5 for x in values),at_least_0_9_rate=fmean(x>=.9 for x in values))
    return out

def prefixed(prefix, values):return {prefix+'/'+k:v for k,v in values.items()}

class Attempt:
    def __init__(self, seen, lengths, slots, max_input, start, cuda):
        self.inputs=[]; self.outputs=[]; self.counts=Counter(); self.adv=[]; self.ranges=[]
        self.seen=seen; self.lengths=lengths; self.slots=slots; self.max_input=max_input
        self.start=start; self.cuda=cuda; self.stage={}; self.opt={}; self.extra={}; self.behavior={}
        self.before=cuda.memory_stats(); self.effective_limit=None
    def report(self,batches,judged,groups,gen_s):
        n=len(batches); total=n*self.slots
        # An unfinished output (cut off, empty, thinking markup) is kept in its group with reward 0, but it is not
        # a summary: the length and text numbers below are those of the finished ones.
        finished=[[t for t in texts if not getattr(t,'reason',None)] for _,texts in batches]
        full=[t for texts in finished for t in texts]; ready=len(full)
        kept=sum(len(x) for x,_ in batches)
        valid=[r for r in judged if r.parse_ok]; used=sum(len(g[0]) for g in groups)
        sent=[r for r in judged if not getattr(r,'unfinished',None)]  # the ones the judge was asked about
        judged_ok=[r for r in sent if r.parse_ok]
        elapsed=perf_counter()-self.start
        rollout=output_stats(self.outputs)
        rollout.update(expected=total, observed=len(self.outputs),usable=ready, usable_rate=ready/total,
                       unfinished_rate=(kept-ready)/total,
                       blank_or_invalid=sum(not d['truncated'] for d in self.outputs)-ready,
                       prompt_truncated_rate=sum(x>self.max_input for x in self.inputs)/n,
                       prompt_tokens_dropped=sum(max(0,x-self.max_input) for x in self.inputs))
        rollout.update(dist('prompt_tokens',self.lengths,False))
        if full:
            rollout.update(dist('answer_chars',list(map(len,full)),False))
            rollout['short_answer_rate']=fmean(len(t.strip())<40 for t in full)
            rollout['duplicate_rate']=1-sum(len(set(texts)) for texts in finished)/ready
        judge={'requests':len(sent),'parse_failures':len(sent)-len(judged_ok),'valid':len(judged_ok)}
        if sent:
            judge['parse_success_rate']=len(judged_ok)/len(sent)
            judge['response_chars_mean']=fmean(len(r.raw_response or '') for r in sent)
        # The reward of every output with a score, the unfinished ones' 0 too: what the update learns from.
        quality=reward_stats([r.reward for r in valid]);quality.update(claim_stats([claim_counts(r) for r in judged_ok]))
        quality.update(part_means(valid))
        insufficient=sum(len(seq)<2 for seq,_ in batches)
        flat=self.counts['flat']
        dropped=self.counts['dropped']  # scored meetings of a batch that gave no update: its gradient was not finite
        thin=self.counts['thin_groups']  # meetings that could be compared, in a batch with too few of them to update
        grpo={'prompts':n,'too_few_outputs':insufficient,'too_few_scores':n-insufficient-flat-dropped-thin-len(groups),
              'flat_reward_groups':flat,'floored_groups':self.counts['floored'],'dropped_groups':dropped,
              'updated_groups':len(groups),'group_update_rate':len(groups)/n,
              'used_candidates':used,'candidate_update_rate':used/total,
              'usable_candidates':self.counts['usable'],'comparable_groups':self.counts['comparable'],
              'thin_batch':self.counts['thin']}
        if self.adv:
            grpo.update(advantage_abs_mean=fmean(map(abs,self.adv)),advantage_min=min(self.adv),advantage_max=max(self.adv),
                        positive_advantage_rate=fmean(a>0 for a in self.adv))
        if self.ranges:grpo['reward_range_mean']=fmean(self.ranges)
        timing={'attempt_s':elapsed, 'generation_s':gen_s, 'prompts_per_hour':n*3600/elapsed,
                'generated_tokens_per_s':rollout.get('output_tokens_total',0)/max(gen_s,1e-9),
                'generation_fraction':gen_s/elapsed,**self.stage}
        if 'judge_wall_s' in timing:
            timing['judge_requests_per_s']=len(judged)/max(timing['judge_wall_s'],1e-9)
            timing['judge_wait_fraction']=timing['judge_wait_s']/elapsed
            timing['judge_overlap_s']=max(0.,timing['judge_wall_s']-timing['judge_wait_s'])
        now=self.cuda.memory_stats();gib=1024**3
        mem={k:now.get(v,0)/gib for k,v in [('allocated_gib','allocated_bytes.all.current'),('reserved_gib','reserved_bytes.all.current'),
            ('peak_allocated_gib','allocated_bytes.all.peak'),('peak_reserved_gib','reserved_bytes.all.peak'),('inactive_split_gib','inactive_split_bytes.all.current')]}
        for k in ('num_ooms','num_alloc_retries'):mem[k]=now.get(k,0)-self.before.get(k,0)
        free,capacity=self.cuda.mem_get_info()
        mem.update(device_free_gib=free/gib,device_used_gib=(capacity-free)/gib,device_used_pct=100*(1-free/capacity))
        out={'attempt/examples_seen':self.seen,'attempt/skipped':int(not groups),'attempt/updated':int(bool(groups))}
        for name,d in [('rollout',rollout),('judge',judge),('quality',quality),('length',length_stats(valid)),
                       ('grpo',grpo),('timing',timing),('memory',mem)]:
            out.update(prefixed(name,d))
        out.update(self.extra)
        return out

def cohorts(records):
    parts={}
    for i,row in enumerate(records):
        source=row.get('source')
        if source in ('VCSum_segment','VCSum_full','AISHELL4','AliMeeting'):
            parts.setdefault(source.lower(),[]).append(i)
        parts.setdefault('with_reference' if row.get('reference_summary') else 'without_reference',[]).append(i)
    ranked=sorted(range(len(records)),key=lambda i:len(records[i]['transcript']))
    half=len(records)//2
    parts.update(shorter_inputs=ranked[:half],longer_inputs=ranked[half:])
    return parts

def cohort_rewards(scores,parts):
    out={}
    for name,indices in parts.items():
        if not indices:continue
        vals=[scores[str(i)] for i in indices]
        out['reward_'+name]=fmean(vals)
        out['zero_rate_'+name]=vals.count(0)/len(vals)
    return out


# Every number W&B charts, and nothing else: (name in W&B, name inside the program, what it tells).
# W&B makes one section per name before the slash. The other numbers the program computes are still written
# to the private B2 archive, but are not sent to W&B.
LAYOUT = (
    # ---- reward: the scored summaries of one training step
    ('reward/mean', 'quality/reward_mean', '本步所有摘要的平均奖励，截断或空的按 0 分算在内。每份 =（precision + recall）/ 2，照抄原文超过 40% 的再打折，超出字数预算的再乘 预算 ÷ 字数'),
    ('reward/quality', 'quality/quality_mean', '写完的摘要在长度打折之前的平均分：只看写得好不好，不看长短'),
    ('reward/precision', 'quality/precision_mean', '写完的摘要的平均 precision：摘要里说对的比例（就是第一次训练的奖励）'),
    ('reward/recall', 'quality/recall_mean', '写完的摘要的平均 recall：会议要点清单里被摘要写到的比例'),
    ('reward/p10', 'quality/reward_p10', '奖励的第 10 百分位（最差的那一批）'),
    ('reward/std_in_group', 'coverage/reward_spread', '同一场会议的几份摘要之间奖励的标准差（太小就学不到东西）'),
    ('reward/precision_std_in_group', 'coverage/precision_spread', '同一场会议内 precision 的标准差'),
    ('reward/recall_std_in_group', 'coverage/recall_spread', '同一场会议内 recall 的标准差（谁大，谁在主导训练方向）'),
    # ---- summary: what the student wrote in this step
    ('summary/length_to_budget', 'length/to_budget_finished_mean', '写完的摘要：字数 ÷ 字数预算的平均。预算 = 10 × √原文字数，至少 300，只数汉字、字母和数字；超过 1 就按 预算 ÷ 字数 打折'),
    ('summary/over_budget_rate', 'length/over_budget_rate', '超出字数预算的占比，截断的算超出（截断本身看 summary/truncated_rate）'),
    ('summary/length_factor', 'length/factor_mean', '写完的摘要的平均长度系数：不超预算为 1，超了为 预算 ÷ 字数'),
    ('summary/answer_chars_mean', 'rollout/answer_chars_mean', '写完的摘要平均字数（含标点；截断的不在内，看 summary/length_to_budget）'),
    ('summary/answer_chars_p90', 'rollout/answer_chars_p90', '写完的摘要字数的第 90 百分位'),
    ('summary/to_meeting_ratio', 'coverage/summary_to_meeting_ratio', '写完的摘要字数 ÷ 会议原文字数（越来越大说明越写越长）'),
    ('summary/copied_share', 'quality/copied_share_mean', '摘要里逐字照抄原文的比例（超过 0.4 开始扣奖励）'),
    ('summary/truncated_rate', 'rollout/truncated_rate', '写到长度上限被截断的占比（按 0 分留在组里参与更新）'),
    ('summary/usable_rate', 'rollout/usable_rate', '写完、不是空的摘要占比'),
    ('summary/claims_per_answer', 'quality/claims_per_answer', '每份摘要平均包含几条事实'),
    ('summary/unsupported_claim_rate', 'quality/unsupported_claim_rate', '原文没有依据的事实占比'),
    ('summary/contradicted_claim_rate', 'quality/contradicted_claim_rate', '与原文矛盾的事实占比'),
    ('summary/full_recall_rate', 'coverage/full_recall_rate', '把要点全部写到的摘要占比'),
    ('summary/reference_recall', 'coverage/reference_recall_mean', '与人工参考摘要的重合度（不靠裁判的旁证，只有带参考摘要的会议有）'),
    ('summary/quality_vs_length_corr', 'coverage/quality_vs_length_corr', '同一场会议内"长度打折之前的分数"与字数的相关：长期为正，说明裁判本身在奖励写长（打折之后的奖励超预算时必然偏负，所以不看它）'),
    ('summary/self_bleu', 'diversity/self_bleu', '同一场会议的摘要彼此有多像（越高越雷同，每 5 批算一次）'),
    ('summary/unique_claim_ratio', 'diversity/unique_claim_ratio', '不重复的事实占比（每 5 批算一次）'),
    # ---- train: the update itself
    ('train/global_step', 'train/global_step', '训练步数（上面这些图的横轴）'),
    ('train/examples_seen', 'progress/examples_seen', '已经用过多少场会议'),
    ('train/kl', 'train/kl', '离原始模型有多远（KL 散度）。baseline-mixed-v2 平稳时约 0.2，崩溃时冲到 9–24'),
    ('train/max_token_kl', 'train/max_token_kl', '这一步里单个 token 的最大 KL：看有没有个别词被推得特别偏。参考：v2（top-k 截断采样下，数值不能直接比）平稳时约 35–50，第 210 步已到 127（那时平均 KL 才 0.68），之后上千'),
    ('train/entropy', 'sampling/approx_entropy', '更新时估计的每个 token 平均熵：模型用词有多分散，看趋势。参考：v2（top-k 截断采样下，只算得到被保留的那部分，比完整分布偏低，不能直接比）平时约 0.3–0.6，第 200–210 步涨到 0.9–1.3，随后崩溃'),
    ('train/grad_norm', 'train/grad_norm', '梯度大小（裁剪前）'),
    ('train/nll_per_token', 'policy/nll_per_token', '模型对自己写的摘要有多“确定”（每 token 负对数概率）'),
    ('train/candidate_update_rate', 'grpo/candidate_update_rate', '真正参与更新的摘要占比'),
    ('train/usable_summaries', 'grpo/usable_candidates', '参与这一步比较的输出数：分数有差别的会议里拿到分数的输出，截断的按 0 分也算（和 summary/usable_rate 的"可用"不同）。少于这一批输出数的一半（满批 32 份）就不更新'),
    ('train/comparable_meetings', 'grpo/comparable_groups', '分数有差别、能互相比较的会议数。少于这一批会议数的一半（满批 4 场）就不更新'),
    ('train/skipped_thin_batch', 'grpo/thin_batch', '1 = 这一批因为可用摘要或能比较的会议太少，没有更新'),
    ('train/flat_groups', 'grpo/flat_reward_groups', '几份摘要得分完全一样、因此没用上的会议数'),
    ('train/floored_groups', 'grpo/floored_groups', '几份摘要得分差距很小（标准差低于 0.05）、更新幅度被按比例压小的会议数'),
    ('train/too_few_outputs', 'grpo/too_few_outputs', '生成的输出不足 2 份的会议数'),
    ('train/too_few_scores', 'grpo/too_few_scores', '拿到评分的摘要不足 2 份的会议数'),
    ('train/logprob_mismatch', 'sampling/token_mult_prob_error', '采样时与训练时概率的偏差。现在从完整分布采样，正常应很接近 1.00；明显变大说明程序有问题（v2 截掉小概率的词：第 100 步 1.05，第 206 步 1.5，第 241 步 68）'),
    # ---- judge: the judge model, per training step
    ('judge/cost_per_summary_usd', 'luna/cost_per_summary_usd', '每份摘要的评分费用（两个请求合计）'),
    ('judge/latency_mean_s', 'luna/summary_latency_mean_s', '每份摘要评分的平均耗时（两个请求同时发，取较慢的）'),
    ('judge/latency_max_s', 'luna/summary_latency_max_s', '本步最慢的一份摘要评分耗时'),
    ('judge/coverage_latency_mean_s', 'luna/coverage_latency_mean_s', '“查漏写”那个请求的平均耗时'),
    ('judge/output_tokens_per_summary', 'luna/output_tokens_per_summary', '裁判每份摘要输出的 token 数（两个请求合计，费用主要由它决定；耗时看 latency）'),
    ('judge/cache_token_hit_rate', 'luna/cache_token_hit_rate', '会议原文读缓存的比例（越高越省钱）'),
    ('judge/retries_429', 'luna/flex_429_retries', '因限流（429）重试的次数'),
    ('judge/other_failures', 'luna/other_failures', '其他失败的请求数（超时、服务器错误、断线等；限流和格式错误不算在内）'),
    ('judge/invalid_outputs', 'luna/invalid_outputs', '“查对错”请求输出格式不对的次数'),
    ('judge/coverage_invalid_outputs', 'luna/coverage_invalid_outputs', '“查漏写”请求输出格式不对的次数'),
    ('judge/unscored_summaries', 'judge/parse_failures', '最终没拿到评分的摘要数'),
    ('judge/prewarm_fallbacks', 'luna/prewarm_fallbacks', '没能提前写好缓存的会议数'),
    # ---- timing: where a step spends its time
    ('timing/step_s', 'timing/attempt_s', '一步总耗时（秒）'),
    ('timing/generation_fraction', 'timing/generation_fraction', '写摘要占的时间比例'),
    ('timing/judge_wait_fraction', 'timing/judge_wait_fraction', '干等裁判占的时间比例'),
    ('timing/update_fraction', 'timing/update_fraction', '反向传播和更新占的时间比例'),
    ('timing/other_fraction', 'timing/other_fraction', '其余时间比例'),
    ('timing/early_update_fraction', 'timing/early_update_fraction', '提前反向传播用掉的时间比例'),
    ('timing/generated_tokens_per_s', 'timing/generated_tokens_per_s', '生成速度（token/秒）'),
    ('timing/peak_gib', 'memory/peak_allocated_gib', '显存峰值（GiB）'),
    ('timing/num_ooms', 'memory/num_ooms', '显存不足的次数'),
    # ---- run: totals of the whole run
    ('run/usd_total', 'cost/usd_total', '累计评分费用（训练 + 验证 + 要点清单）'),
    ('run/session_number', 'session/number', '第几次开机'),
    ('run/startup_s', 'session/startup_s', '训练程序启动到第一步开始用了多久（不含之前装环境、下载模型、做要点清单）'),
    ('run/stopped_hours', 'session/stopped_hours', '上次停机到这次开机隔了多久'),
    # ---- checkpoint: saving, by checkpoint step
    ('checkpoint/step', 'checkpoint/step', '断点所在的步数（这一栏的横轴）'),
    ('checkpoint/snapshot_s', 'checkpoint/snapshot_s', '拷贝权重时训练停顿了多久'),
    ('checkpoint/upload_s', 'checkpoint/upload_s', '上传到 B2 用时（后台进行）'),
    ('checkpoint/validation_process_s', 'checkpoint/validation_process_s', '验证用时（后台进行）'),
    # ---- validation: the 32 held-out meetings, by checkpoint step
    ('validation/checkpoint_step', 'validation/checkpoint_step', '被验证的断点步数（这两栏的横轴）'),
    ('validation/reward', 'validation/reward', '32 场验证会议的平均奖励（截断的按 0 分）。每份 =（precision + recall）/ 2，照抄原文超过 40% 的再打折，超出字数预算的再乘 预算 ÷ 字数'),
    ('validation/quality', 'validation/quality_mean', '写完的验证摘要在长度打折之前的平均分'),
    ('validation/precision', 'validation/precision_mean', '验证集平均 precision（截断的按 0 算）'),
    ('validation/recall', 'validation/recall_mean', '验证集平均 recall（截断的按 0 算）'),
    ('validation/precision_finished', 'validation/precision_finished_mean', '写完的验证摘要的平均 precision（不把截断的 0 分算进去）'),
    ('validation/recall_finished', 'validation/recall_finished_mean', '写完的验证摘要的平均 recall（不把截断的 0 分算进去）'),
    ('validation/best_step', 'validation/best_step', '到目前为止验证奖励最高的是哪一步'),
    ('validation/gain_vs_step0', 'validation/gain_vs_step0', '同样 32 场会议上比未训练模型高多少'),
    ('validation/gain_vs_step0_sem', 'validation/gain_vs_step0_sem', '上面这个差值的误差范围'),
    ('validation/unscored', 'validation/unscored', '裁判没评出分、按 0 分计的摘要数（应为 0；1 份最多把平均奖励拉低 0.03）'),
    ('validation/progress', 'validation/progress', '这次验证完成了百分之几'),
    # ---- val_detail: the same validation in more detail
    ('val_detail/length_to_budget', 'validation/length_to_budget_finished_mean', '写完的验证摘要：字数 ÷ 字数预算的平均'),
    ('val_detail/over_budget_rate', 'validation/over_budget_rate', '超出字数预算的验证摘要占比（截断的算超出）'),
    ('val_detail/answer_chars_mean', 'validation/answer_chars_mean', '写完的验证摘要平均字数（含标点；第一次训练从 1252 掉到 66）'),
    ('val_detail/to_meeting_ratio', 'validation/coverage_summary_to_meeting_ratio', '摘要字数 ÷ 会议原文字数'),
    ('val_detail/copied_share', 'validation/copied_share_mean', '逐字照抄原文的比例'),
    ('val_detail/truncated_rate', 'validation/truncated_rate', '被长度上限截断的占比（截断的按 0 分计）'),
    ('val_detail/empty_answer_rate', 'validation/empty_answer_rate', '空摘要占比'),
    ('val_detail/claims_per_answer', 'validation/claims_per_answer', '每份摘要平均几条事实'),
    ('val_detail/unsupported_claim_rate', 'validation/unsupported_claim_rate', '没有依据的事实占比'),
    ('val_detail/contradicted_claim_rate', 'validation/contradicted_claim_rate', '与原文矛盾的事实占比'),
    ('val_detail/full_recall_rate', 'validation/full_recall_rate', '把要点全部写到的摘要占比'),
    ('val_detail/reference_recall', 'validation/coverage_reference_recall_mean', '与人工参考摘要的重合度'),
    ('val_detail/reward_p10', 'validation/reward_p10', '奖励的第 10 百分位'),
    ('val_detail/reward_shorter_inputs', 'validation/reward_shorter_inputs', '较短的 16 场会议的平均奖励'),
    ('val_detail/reward_longer_inputs', 'validation/reward_longer_inputs', '较长的 16 场会议的平均奖励'),
    ('val_detail/judge_failed_attempts', 'validation/session_parse_failures', '评分失败后重试的次数'),
    # ---- samples: full texts
    ('samples/rollouts', 'samples/rollouts', '训练中的摘要原文、得分、漏掉的要点（每 20 步一张表）'),
    ('samples/validation', 'samples/validation', '4 场固定验证会议在每个断点的摘要原文'),
)
# Charts of these sections are drawn against the training step.
TRAINING_SECTIONS = ('reward', 'summary', 'train', 'judge', 'timing', 'run')
assert len({shown for shown, _, _ in LAYOUT}) == len({inner for _, inner, _ in LAYOUT}) == len(LAYOUT)


def sections(row):
    """The W&B row: only the listed numbers, under their W&B names."""
    return {shown: row[inner] for shown, inner, _ in LAYOUT if row.get(inner) is not None}


def axis(shown):
    """The number a chart is drawn against, by its W&B name. None: it is such a number itself."""
    section = shown.split('/')[0]
    step = ('train/global_step' if section in TRAINING_SECTIONS else
            'checkpoint/step' if section == 'checkpoint' else
            'validation/checkpoint_step' if section in ('validation', 'val_detail') else None)
    return None if step == shown else step


def attach_sampling(seq,trace,i,tokens,end,cap,think_end):
    tracker=active.get()
    if tracker is None or not trace:return
    # Apply the same loss mask as batched_logprobs. The forced token was not sampled.
    q=trace[0][i,:end]
    if cap and end is not None and end>cap and tokens[cap]==think_end and think_end not in tokens[:cap]:
        import torch
        q=torch.cat((q[:cap],q[cap+1:]))
    tracker.behavior[id(seq)]=q

class PolicyMetrics:
    """Detached reductions over loss tokens. Never keep an autograd graph or vocabulary logits."""
    def __init__(self):
        self.parts=[]
        self.sampled=[]
        self.count=0
        self.covered=0

    def add(self,seq,tracker,new,ref,ratio,kl,adv,eps):
        import torch
        lp=new.detach().reshape(-1).float()
        n=lp.numel()
        if n==0:return
        raw=ratio.detach().reshape(-1).float()
        clipped=raw.clamp(1-eps,1+eps)
        self.count+=n
        self.parts.append(torch.stack((raw.sum(),clipped.sum(),raw.min(),raw.max(),clipped.min(),clipped.max(),
            (raw<1-eps).float().sum(),(raw>1+eps).float().sum(),kl.detach().float().sum(),
            -lp.sum(),-ref.detach().float().sum(),adv.detach().float()*n,(adv.detach().float()**2)*n,
            (adv.detach()>0).float()*n,-lp.sum()*(adv.detach()>0))))
        logq=tracker.behavior.get(id(seq))
        if logq is None or logq.numel()!=n:return
        delta=lp-logq
        weight=delta.exp()
        bounded=delta.clamp(-20,20)  # one extreme token must not give infinity (same limit as NeMo RL)
        self.sampled.append(torch.stack((weight.sum(),delta.abs().exp().sum(),delta.abs().sum(),
            -(weight*lp).sum(),-logq.sum(),weight.square().sum(),weight.max(),weight.min(),
            (bounded.exp()-bounded-1).sum(),((-bounded).exp()+bounded-1).sum(),
            delta.abs().max(),delta.abs().exp().mean())))
        self.covered+=n

    def finish(self,tracker,loss_kl):
        if not self.parts:return
        import torch
        rows=torch.stack(self.parts)
        total=rows.sum(0)
        extrema=torch.stack((rows[:,2].min(),rows[:,3].max(),rows[:,4].min(),rows[:,5].max()))
        reduced=[total[:2],total[6:],extrema]
        if self.sampled:
            qs=torch.stack(self.sampled)
            reduced.extend([qs.sum(0)[:6],qs[:,6].max().view(1),qs[:,7].min().view(1),
                            qs.sum(0)[8:10],qs[:,10:].max(0).values])
        # Copy the scalar reductions to the host once per optimizer update.
        (ratio,clamped,low_count,high_count,token_kl,nll,ref_nll,adv_sum,adv_sq,pos_count,
         pos_nll,rmin,rmax,cmin,cmax,*sample_stats)=torch.cat(reduced).tolist()
        n=self.count
        a=adv_sum/n
        policy=dict(probs_ratio=ratio/n,probs_ratio_clamped=clamped/n,
            probs_ratio_min=rmin,probs_ratio_max=rmax,probs_ratio_clamped_min=cmin,probs_ratio_clamped_max=cmax,
            clip_low_fraction=low_count/n,clip_high_fraction=high_count/n,kl_penalty=loss_kl,kl_per_token=token_kl/n,
            nll_per_token=nll/n,reference_nll_per_token=ref_nll/n)
        if pos_count>0:policy['positive_advantage_token_nll']=pos_nll/pos_count
        grpo=dict(num_valid_samples=len(self.parts),num_valid_tokens=n,advantage_token_mean=a,
                  advantage_token_std=sqrt(max(0,adv_sq/n-a*a)),positive_advantage_token_fraction=pos_count/n)
        sampling=dict(token_coverage=self.covered/n,covered_tokens=self.covered)
        if self.covered==n:
            w,mult,abserr,entropy,qnll,sq,high,low,gen_kl,policy_kl,worst_token,worst_summary=sample_stats
            sampling.update(sampling_importance_ratio=w/n,token_mult_prob_error=mult/n,
                token_abs_logprob_error=abserr/n,approx_entropy=entropy/n,behavior_nll=qnll/n,
                importance_ratio_max=high,importance_ratio_min=low,
                gen_kl_error=gen_kl/n,policy_kl_error=policy_kl/n,
                token_abs_logprob_error_max=worst_token,summary_mult_prob_error_max=worst_summary)
            if sq>0:sampling['effective_sample_fraction']=w*w/(n*sq)
        tracker.extra={**prefixed('policy',policy),**prefixed('grpo',grpo),**prefixed('sampling',sampling)}
