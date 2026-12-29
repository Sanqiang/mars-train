"""Private experiment events. One writer per process, one uploader in the trainer."""
import builtins, contextvars, fcntl, gzip, hashlib, json, math, os, re, threading, time, uuid
from pathlib import Path

ROOT = Path('/storage/rollouts/.b2-queue-v1')
_active = None
_link = contextvars.ContextVar('judgement_link', default=None)
_safe = re.compile(r'^[a-zA-Z0-9_.-]{1,100}$')
_sensitive = re.compile(r'(?i)authorization|cookie|api[_-]?key|password|secret|credential|access[_-]?key|application[_-]?key|bearer|session[_-]?token|^headers$|^token$')
_mask = re.compile(r'(?i)\b(?:sk-|hf_|AKIA|K00)[a-zA-Z0-9_-]{13,}|(?:Bearer\s+|(?:api[_-]?key|secret|password|access[_-]?key|application[_-]?key|authorization)\s*[=:]\s*)\S+')
def clean(x):
    if isinstance(x, str):
        return _mask.sub('[redacted]', x)
    if isinstance(x, dict):
        return {str(k):clean(v) for k,v in x.items() if not _sensitive.search(str(k))}
    if isinstance(x,(list,tuple)):
        return [clean(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    if x is None or isinstance(x,(int,float,bool)):return x
    if hasattr(x,'item') and getattr(x,'ndim',None)==0:return clean(x.item())
    return None

def encode(row):
    return (json.dumps(clean(row),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()

def verified(store,key,blob):
    digest,size,version=store.put(key,blob)
    if not version or digest!=hashlib.sha256(blob).hexdigest() or size!=len(blob):
        raise IOError('archive digest mismatch')
    return version

class Journal:
    def __init__(self,run,phase,store=None):
        if not _safe.fullmatch(run) or run in ('.','..'):raise ValueError('invalid archive id')
        self.run=run
        self.phase=phase
        self.sid=uuid.uuid4().hex
        self.folder=ROOT/run
        self.folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.lock=threading.RLock()
        self.streams={}
        self.step=0
        self.attempt=None
        self.store=store
        self.stop=threading.Event()
        self.wake=threading.Event()
        self.thread=None
        if store is not None:
            self.thread=threading.Thread(target=self._loop,daemon=True,name='experiment-archive')
            self.thread.start()

    def emit(self,kind,fields):
        with self.lock:
            step=int(fields['checkpoint_step']) if kind=='checkpoints' else self.step
            stream_id=(kind,step)
            row=dict(schema=1,run=self.run,session=self.sid,phase=self.phase,
                     step=step,batch_id=None if kind=='checkpoints' else fields.get("source_batch",self.attempt),kind=kind,time_ns=time.time_ns(),data=fields)
            line=encode(row)
            if stream_id not in self.streams:
                path=self.folder/f'{self.phase}-{step:08d}-{kind}-{time.time_ns()}-{self.sid}.open'
                fd=os.open(path,os.O_EXCL|os.O_CREAT|os.O_WRONLY,0o600)
                f=os.fdopen(fd,'wb',buffering=0)
                fcntl.flock(f,fcntl.LOCK_EX)
                self.streams[stream_id]=(f,path,time.monotonic())
            f,path,ts=self.streams[stream_id]
            if f.write(line)!=len(line):raise IOError('short archive write')
            if f.tell()>=8_000_000 or time.monotonic()-ts>=15:
                self._seal(stream_id)

    def _seal(self,kind):
        f,path,_=self.streams[kind]
        os.fsync(f.fileno())
        path.rename(path.with_suffix('.ready'))
        f.close()
        self.streams.pop(kind)
        self.wake.set()

    def flush(self,old=False):
        with self.lock:
            for kind,(_,_,ts) in list(self.streams.items()):
                if not old or time.monotonic()-ts>=12:self._seal(kind)

    def recover(self):
        # This run's folder only (baseline-mixed-v2r1): another run's leftover files are that run's to send.
        for path in self.folder.glob('*.open'):
            try:
                if time.time()-path.stat().st_mtime<2:continue
            except FileNotFoundError:continue
            if path.is_symlink() or path.parent.is_symlink():continue
            try:
                with path.open('rb') as f:
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    raw=f.read()
                    if raw and not raw.endswith(b'\n'):
                        # Preserve the interrupted source separately. Upload only complete events.
                        data=raw[:raw.rfind(b'\n')+1]
                        path.rename(path.with_suffix('.partial'))
                        if data:path.with_suffix('.ready').write_bytes(data)
                        builtins.print('[Archive] interrupted last event retained locally',flush=True)
                    elif raw:path.rename(path.with_suffix('.ready'))
            except (FileNotFoundError,BlockingIOError):pass

    def upload(self):
        failed=0
        for path in sorted(self.folder.glob('*.ready')):  # this run's folder only, as recover()
            if path.is_symlink() or path.parent.is_symlink():continue
            try:
                run=path.parent.name
                if not _safe.fullmatch(run):raise ValueError('invalid run folder')
                phase,step,kind,_=path.stem.split('-',3)
                if phase not in ('train','validation','historical') or not step.isdigit() or not _safe.fullmatch(kind):
                    raise ValueError('unexpected event file')
                data=path.read_bytes()
                for line in data.splitlines():
                    row=json.loads(line)
                    if row['run']!=run or row['kind']!=kind or row['phase']!=phase or int(step)!=row['step']:
                        raise ValueError('unexpected event')
                key=f'experiments/{run}/{phase}/step_{step}/{kind}/{path.stem}.jsonl.gz'
                verified(self.store,key,gzip.compress(data,compresslevel=3,mtime=0))
                path.unlink()
            except Exception as e:
                failed+=1
                builtins.print('[Archive] queued for retry',type(e).__name__,flush=True)
        return failed

    def _loop(self):
        delay=3
        while True:
            self.wake.wait(delay)
            self.wake.clear()
            final=self.stop.is_set()
            try:
                self.flush(old=True)
                self.recover()
                failed=self.upload()
                if final and not failed:return
                delay=min(60,delay*2) if failed else 4
            except Exception as e:
                builtins.print('[Archive] queue retry',type(e).__name__,flush=True)
                failed=True
            if final:
                builtins.print('[Archive] uploads pending, retry on next B2 startup',flush=True)
                return
            if failed:self.stop.wait(delay)

    def close(self):
        self.flush()
        if self.thread:
            self.stop.set()
            self.wake.set()
            self.thread.join(timeout=100)
            if self.thread.is_alive():builtins.print('[Archive] upload pending on disk',flush=True)

def start(run,store,config):
    global _active
    if store is None:return
    run=str(run or uuid.uuid4().hex)
    os.environ['MIXED_ARCHIVE_RUN']=run
    _active=Journal(run,'train',store)
    emit('config',config=config)
    flush()

def validation(progress):
    global _active
    run=os.environ.get('MIXED_ARCHIVE_RUN')
    if run:
        _active=Journal(run,'validation')
        _active.step=int(progress.stem.split('-')[-1])
        emit('config',progress=progress.name)

def emit(kind,**data):
    if _active:_active.emit(kind,data)

def flush():
    if _active:_active.flush()

def close():
    global _active
    if _active:
        _active.close()
        _active=None

def metrics(row):
    if _active:
        emit('metrics',values={k:v for k,v in row.items() if not k.startswith('_') and
            (isinstance(v,(int,float,bool,str,list,dict)) or getattr(v,'ndim',-1)==0)})

def log(*args,**kw):
    builtins.print(*args,**kw)
    if _active and not kw.get('file'):
        text=kw.get('sep',' ').join(map(str,args))
        if not _sensitive.search(text):
            emit('logs',message=text)


class Answer(str):
    """Carry the candidate ID through the existing grouping and concurrent judge tasks."""

def begin(step,epoch,indices,transcripts,prompts,tokenizer):
    if not _active:return
    flush()
    _active.step=int(step)
    _active.attempt=uuid.uuid4().hex
    _active.inputs={}
    for i,x in zip(indices,prompts):
        _active.inputs[id(x)]=int(i)
        prompt(i,transcripts[i],x,tokenizer,epoch)

def prompt(i,text,ids,tok,epoch=None):
    if not _active:return
    seq=ids.reshape(-1).tolist()
    emit('prompts',data_idx=i,transcript=text,epoch=epoch,prompt_ids=seq,
         rendered_prompt=tok.decode(seq,skip_special_tokens=False))

def candidate(tok,prompt_tensor,slot,tokens,end,text,idx=None):
    if not _active:return text
    if idx is None:idx=_active.inputs[id(prompt_tensor)]
    cid=uuid.uuid4().hex
    ids=tokens[:end] if end is not None else tokens
    emit('rollouts',candidate_id=cid,data_idx=idx,slot=slot,output_ids=ids,
         raw_output=tok.decode(ids,skip_special_tokens=False),summary=text,
         truncated=end is None,valid_summary=bool(text))
    ans=Answer(text)
    ans.archive_id=cid
    ans.archive_batch=_active.attempt
    return ans

async def judge(method,transcript,summary,**kw):
    if not _active:return await method(transcript,summary,**kw)
    context=dict(source_batch=getattr(summary,'archive_batch',_active.attempt),candidate_id=getattr(summary,'archive_id',None),judgement_id=uuid.uuid4().hex)
    token=_link.set(context)
    emit('judgements',**context,event='start',transcript=transcript,summary=summary)
    try:
        result=await method(transcript,summary,**kw)
        from dataclasses import asdict
        emit('judgements',**context,event='result',result=asdict(result),
             statistics=getattr(result,'_luna_stats',None))
        return result
    except BaseException as e:
        emit('judgements',**context,event='error',error=type(e).__name__)
        raise
    finally:
        _link.reset(token)

async def request(method,client,payload,attempt):
    if not _active:return await method(client,payload,attempt)
    context=dict(_link.get() or {},request_id=uuid.uuid4().hex,attempt=attempt,
                 requested_tier=payload.get('service_tier'),
                 request_kind='prewarm' if payload.get('prompt_cache_options',{}).get('prewarm') else 'score',
                 cache_key=payload.get('prompt_cache_key'))
    # Record only model input parameters. Never serialize the client, transport or headers.
    body={k:payload[k] for k in ('model','input','text','store','service_tier','reasoning',
          'max_output_tokens','prompt_cache_key','prompt_cache_options','temperature','top_p') if k in payload}
    emit('requests',**context,event='request',body=body)
    from mixed_luna_metrics import _active as billing_context
    item=billing_context.get()
    counts=item['counts'] if item else {}
    def billing_snapshot():
        return (counts.get('priced_calls',0), counts.get('input_usd',0), counts.get('output_usd',0))
    prior=billing_snapshot()
    start=time.monotonic()
    try:
        response=await method(client,payload,attempt)
    except BaseException as e:
        emit('requests',**context,event='error',elapsed_s=time.monotonic()-start,
             error=type(e).__name__,status=getattr(e,'status_code',None),code=getattr(e,'code',None))
        raise
    response_data=response.model_dump(mode='json') if hasattr(response,'model_dump') else {}
    # Keep the provider usage intact. An unreported count is distinct from zero.
    usage=response_data.get('usage') or {}
    details=usage.get('output_tokens_details') or {}
    reasoning_tokens=details.get('reasoning_tokens')
    priced,inp,out=billing_snapshot()
    usd=(inp-prior[1])+(out-prior[2]) if priced>prior[0] else None
    emit('requests',**context,event='response',elapsed_s=time.monotonic()-start,cost_usd=usd,
         cached_tokens=(usage.get('input_tokens_details') or {}).get('cached_tokens'),
         cache_write_tokens=(usage.get('input_tokens_details') or {}).get('cache_write_tokens'),
         reasoning_tokens=reasoning_tokens,reasoning_effort=(payload.get('reasoning') or {}).get('effort'),
         response=response_data,output_text=getattr(response,'output_text',None))
    return response
