"""Private Backblaze B2 store for a single baseline-mixed writer."""
import base64, hashlib, json, math, os, re, shutil, tempfile, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from botocore.exceptions import ClientError

from mixed_split import RUN_TAG, DATA_TAG, MANIFEST_SHA, VALIDATION_COUNT, TRAIN_COUNT

PREFIX='baseline-mixed/v1/'
# Stable across restarts. Keep previous, unscoped checkpoints out of resume and pruning.
CHECKPOINT_PREFIX = PREFIX + f'checkpoints/{RUN_TAG}/'

def _prefix_for(key):
    return CHECKPOINT_PREFIX if key.startswith('step_') else PREFIX
DATA=('manifest.json','train.jsonl','validation.jsonl')
PART=64*1024**2
SETTINGS=('B2_BUCKET','B2_ENDPOINT','B2_KEY_ID','B2_APPLICATION_KEY')

def sha(b): return hashlib.sha256(b).hexdigest()
def pack(x): return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def require(x,msg):
    if not x: raise RuntimeError(msg)

def keep_steps(scores):
    if not scores: return set()
    ranked={s:v for s,v in scores.items() if v is not None}
    require(all(math.isfinite(v) and 0<=v<=1 for v in ranked.values()),'Invalid validation reward')
    keep=set(sorted(scores)[-2:])
    if ranked:keep.add(max(ranked,key=lambda s:(ranked[s],s)))
    return keep

def _settings():
    config={k:os.getenv(k) for k in SETTINGS}
    if all(config.values()):return config
    session=Path('/notebooks/.mixed-private/b2.json')
    if session.exists():
        require(session.resolve()==session and all(p.stat().st_uid==os.getuid() and p.stat().st_mode & 0o077==0 for p in (session,session.parent)), 'Unsafe B2 session file')
        candidate=json.loads(session.read_bytes())
        if all(not config[k] or config[k]==candidate[k] for k in SETTINGS):return candidate
    return config

def configured():return all(_settings().values())

def connect():
    cfg=_settings()
    import boto3
    from botocore.config import Config
    require(configured(),'Missing Paperspace Secrets: '+', '.join(k for k in SETTINGS if not cfg[k]))
    endpoint=cfg['B2_ENDPOINT'].rstrip('/').removeprefix('https://')
    m=re.fullmatch(r's3[.]([a-z0-9-]+)[.]backblazeb2[.]com',endpoint)
    require(m,'Expected the B2 S3 endpoint, without a bucket path')
    client=boto3.client('s3',endpoint_url='https://'+endpoint,region_name=m[1],
        aws_access_key_id=cfg['B2_KEY_ID'],aws_secret_access_key=cfg['B2_APPLICATION_KEY'],
        config=Config(max_pool_connections=24,signature_version='s3v4',s3={'addressing_style':'path'},
            request_checksum_calculation='when_required',response_checksum_validation='when_required',
            connect_timeout=15,read_timeout=120,retries={'mode':'standard','max_attempts':6}))
    return Store(client,cfg['B2_BUCKET'])

STOPPING = threading.Event()

def offline(exc):
    from botocore.exceptions import ConnectionError as NoConnection, HTTPClientError, IncompleteReadError
    if isinstance(exc, ClientError):
        status = exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode', 0)
        return status in (408, 429, 500, 502, 503, 504) or exc.response['Error']['Code'] in TEMPORARY
    return (isinstance(exc, (NoConnection, HTTPClientError, IncompleteReadError))
            and 'CERTIFICATE_VERIFY_FAILED' not in str(exc))

def until_online(fn, *args, **kw):
    """Network trouble may delay a checkpoint, but must not end the training run."""
    delay = 30
    while True:
        try:
            return fn(*args, **kw)
        except Exception as exc:
            if not offline(exc):
                raise
            print(f'[B2] offline ({type(exc).__name__}), local copy kept, next try in {delay}s', flush=True)
            if STOPPING.wait(delay):  # training is ending: the next start uploads the local copy
                raise
            delay = min(600, delay*2)

TEMPORARY=('SlowDown','ServiceUnavailable','RequestTimeout','InternalError','TooManyRequests','408','429','500','502','503','504')

def _network_retry(operation):
    from functools import wraps
    import random
    from botocore.exceptions import SSLError, ConnectionClosedError, ReadTimeoutError, EndpointConnectionError, ResponseStreamingError, ConnectTimeoutError, IncompleteReadError
    @wraps(operation)
    def run(*args,**kwargs):
        limit=16 if operation.__name__=='put' else 6
        for attempt in range(limit):
            try:return operation(*args,**kwargs)
            except ClientError as err:
                if attempt>=5 or err.response['Error']['Code'] not in TEMPORARY:raise
                delay=5*2**attempt+random.random()*3
                print('[B2] backoff',operation.__name__,int(delay),flush=True)
                if STOPPING.wait(delay):raise
            except (SSLError,ConnectionClosedError,ReadTimeoutError,EndpointConnectionError,ResponseStreamingError,ConnectTimeoutError,IncompleteReadError) as error:
                if attempt==limit-1 or 'CERTIFICATE_VERIFY_FAILED' in str(error):raise
                print('[B2] reconnect',operation.__name__,type(error).__name__,attempt+1,flush=True)
                if STOPPING.wait(min(10,2**attempt)+random.random()):raise
    return run

class Store:
    def __init__(self,client,bucket):
        self.c,self.b=client,bucket
        acl=client.get_bucket_acl(Bucket=bucket)
        require(acl.get('Grants') and all(g['Grantee']['Type']=='CanonicalUser' and
            g['Grantee'].get('ID')==acl['Owner']['ID'] for g in acl['Grants']), 'A private, owner-only bucket is required')

    def keys(self,sub=''):
        for page in self.c.get_paginator('list_objects_v2').paginate(Bucket=self.b,Prefix=_prefix_for(sub)+sub):
            for obj in page.get('Contents',[]):yield obj['Key'][len(_prefix_for(sub)):]

    @_network_retry
    def head(self,k):
        try:return self.c.head_object(Bucket=self.b,Key=_prefix_for(k)+k)
        except ClientError as exc:
            if exc.response['Error']['Code'] in ('404','NotFound','NoSuchKey'):return None
            raise

    @_network_retry
    def read(self,k,version=None):
        resp=self.c.get_object(Bucket=self.b,Key=_prefix_for(k)+k,**({'VersionId':version} if version else {}))
        body=resp['Body']
        try:return body.read()
        finally:body.close()

    @_network_retry
    def put(self,k,buf):
        digest=sha(buf);meta={'sha256':digest,'owner':'mixed-v1'};h=self.head(k)
        if h is None:
            self.c.put_object(Bucket=self.b,Key=_prefix_for(k)+k,Body=buf,Metadata=meta,
                ContentMD5=base64.b64encode(hashlib.md5(buf).digest()).decode())
            h=self.head(k)
        require(h and h.get('VersionId') and h['ContentLength']==len(buf) and h['Metadata']==meta,
                'B2 object mismatch, refusing overwrite: '+k)
        etag=h.get('ETag','').strip('"').lower()
        if etag not in (hashlib.md5(buf).hexdigest(),hashlib.sha1(buf).hexdigest()):
            require(sha(self.read(k,h['VersionId']))==digest,'B2 readback mismatch: '+k)
        return [digest,len(buf),h['VersionId']]

    def publish(self,tag,files,validation_skipped=False):
        # Immutable per-step names allow idempotent retries without hidden versions.
        manifest={'tag':tag,'format':1,'files':{}}
        if validation_skipped:manifest['validation_skipped']=True
        def piece(path,i):
            with path.open('rb') as f:
                f.seek(i*PART);buf=f.read(PART)
            return self.put(f'{tag}/files/{path.name}.{i:05d}',buf)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for p in sorted(files):
                require(p.is_file() and not p.is_symlink() and re.fullmatch(r'[A-Za-z0-9_.-]+',p.name),'Invalid file')
                count=max(1,(p.stat().st_size+PART-1)//PART)
                futures=[pool.submit(piece,p,i) for i in range(count)]
                try:
                    manifest['files'][p.name]=[f.result() for f in futures]
                except BaseException:
                    for f in futures:f.cancel()  # do not run the other parts through all their retries
                    raise
        self.put(tag+'/complete.json',pack(manifest))
        require(self.read(tag+'/complete.json')==pack(manifest),'Commit verification failed')
        print('[B2] verified',tag,flush=True)

    def manifest(self,tag):
        doc=json.loads(self.read(tag+'/complete.json'));files=doc['files']
        require(doc['tag']==tag and doc['format']==1 and files and all(
            re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',n) and parts for n,parts in files.items()),'Invalid manifest')
        if tag in ('data',DATA_TAG):require(set(files)==set(DATA),'Unexpected dataset')
        else:require({'trainer_state.pt','config.json'}<=files.keys() and any(n.endswith('.safetensors') for n in files),'Incomplete checkpoint')
        return files

    def download(self,tag,dest=None):
        files=self.manifest(tag);data={}
        for name,parts in files.items():
            from io import BytesIO
            with ((dest/name).open('xb') if dest else BytesIO()) as f:
                for i,(digest,size,version) in enumerate(parts):
                    buf=self.read(f'{tag}/files/{name}.{i:05d}',version)
                    require(len(buf)==size and sha(buf)==digest,'Checksum failed '+name)
                    f.write(buf)
                if dest is None:data[name]=f.getvalue()
        return data

    def dataset(self,root):
        if not self.head(DATA_TAG+'/complete.json'):
            verify_data({n:(root/n).read_bytes() for n in DATA})
            self.publish(DATA_TAG,[root/n for n in DATA])
        data=self.download(DATA_TAG);verify_data(data);return data

    def steps(self):
        return sorted(int(m[1]) for k in self.keys('step_') if (m:=re.fullmatch(r'step_([1-9][0-9]*)/complete.json',k)))

    def reward(self,step):
        k=f'step_{step}/reward.json'
        if not self.head(k):return None
        doc=json.loads(self.read(k))
        require(doc['step']==step and doc['count']==VALIDATION_COUNT and doc['metric']=='validation/reward','Invalid reward record')
        return float(doc['value'])

    def validation_skipped(self,step):
        # Only explicitly marked checkpoints may lack a reward. Legacy ones still require it.
        tag=f'step_{step}'
        doc=json.loads(self.read(tag+'/complete.json'))
        require(doc['tag']==tag and doc['format']==1,'Unexpected checkpoint manifest')
        return doc.get('validation_skipped') is True
    def finalized(self,step):
        return self.reward(step) is not None or self.validation_skipped(step)
    def rank(self,step,value):
        keep_steps({step:value})
        self.put(f'step_{step}/reward.json',pack(dict(step=step,count=VALIDATION_COUNT,metric='validation/reward',value=value)))
        require(self.reward(step)==value,'Score readback failed')
        self.prune()

    def versions(self,step):
        tag=f'step_{step}';files=self.manifest(tag);objs=[]
        for name,parts in files.items():
            for i,(digest,size,v) in enumerate(parts):
                key=f'{tag}/files/{name}.{i:05d}';h=self.head(key)
                require(h and h.get('VersionId')==v and h['ContentLength']==size and
                        h['Metadata']=={'sha256':digest,'owner':'mixed-v1'},'Changed or missing part: '+key)
                objs.append([key,v])
        for name in ('reward.json','complete.json'):
            key=tag+'/'+name;h=self.head(key)
            if not h and name=='reward.json' and self.validation_skipped(step):
                continue
            require(h and h.get('VersionId') and h['Metadata'].get('owner')=='mixed-v1','Unmanaged checkpoint')
            objs.append([key,h['VersionId']])
        return objs

    def prune(self):
        scores={s:self.reward(s) for s in self.steps()}
        if not scores or any(v is None and not self.validation_skipped(s) for s,v in scores.items()):return
        keep=keep_steps(scores);old=set(scores)-keep
        print('[B2] best',max((s for s,v in scores.items() if v is not None),key=lambda s:(scores[s],s),default=None),'keep',sorted(keep),flush=True)
        if not old:return
        def remove(item):
            k,v=item;until_online(self.c.delete_object,Bucket=self.b,Key=_prefix_for(k)+k,VersionId=v)
        # Only delete this job's exact version IDs. Never use prefix-wide deletion.
        for s in keep:
            files=self.manifest(f'step_{s}')
            have=set(self.keys(f'step_{s}/files/'))
            require(all(f'step_{s}/files/{n}.{j:05d}' in have for n,parts in files.items() for j in range(len(parts))), 'Missing retained object')
        for s in sorted(old):
            objects=self.versions(s)
            k,_=objects.pop()
            while h:=self.head(k):remove((k,h['VersionId']))  # a repeated upload may have left an older version
            with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(remove,objects))

    def upload_step(self,path):
        p=Path(path);require(re.fullmatch(r'step_[1-9][0-9]*',p.name),'Incorrect step name')
        paths=list(p.iterdir())
        allowed={'b2-staged.json','trainer_state.pt','config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','vocab.json','merges.txt','chat_template.jinja','model.safetensors.index.json'}
        require(not p.is_symlink() and all(f.name in allowed or re.fullmatch('model(-[0-9]+-of-[0-9]+)?[.]safetensors',f.name) for f in paths),'Unexpected checkpoint files')
        marker=json.loads((p/'b2-staged.json').read_text())
        require(p.name==f"step_{marker['step']}",'Mismatched staging marker')
        self.publish(p.name,paths,validation_skipped=marker.get('validation_skipped') is True)

    def restore(self,root):
        for p in root.glob('.*'):  # left behind when the machine was killed
            if re.fullmatch(r'[.](step_\d+[.]partial-.*|restore-.*|released-step_\d+)',p.name) and p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
        # Retry interrupted uploads before resuming, without guessing a metric.
        for p in sorted(root.glob('step_*')):
            if re.fullmatch(r'step_[1-9][0-9]*',p.name) and (p/'trainer_state.pt').is_file():
                if not p.is_symlink() and (p/'b2-staged.json').is_file():self.upload_step(p)
                else:raise RuntimeError('Unmanaged local checkpoint: '+str(p))
        # What a machine that was lost had sent of a checkpoint it did not finish. This machine will write that step again with other bytes,
        # and put() would refuse them.
        complete=set(self.steps())
        for k in list(self.keys('step_')):
            if int(k[5:k.index('/')]) not in complete:
                while h:=self.head(k):until_online(self.c.delete_object,Bucket=self.b,Key=_prefix_for(k)+k,VersionId=h['VersionId'])
        self.prune();steps=self.steps()
        if not steps:return None
        latest=steps[-1];tag=f'step_{latest}'
        require(all(self.finalized(s) for s in steps[:-1]),'An older validation is incomplete')
        if not (root/tag).exists():
            with tempfile.TemporaryDirectory(prefix='.restore-',dir=root) as d:
                self.download(tag,Path(d));os.rename(d,root/tag)
        return latest

    def release(self,root,step):
        # Local directory is an upload cache created by this job, never the dataset.
        path=root/f'step_{step}'
        if not path.is_symlink() and (path/'b2-staged.json').is_file() and self.finalized(step):
            expected=self.manifest(path.name)
            if set(expected)=={p.name for p in path.iterdir()} and all(p.is_file() and not p.is_symlink() for p in path.iterdir()):
                # Rename first: a delete that is cut short must not leave half a checkpoint under its real name.
                trash=root/f'.released-step_{step}'
                os.rename(path,trash)
                shutil.rmtree(trash)


def verify_data(data):
    require(sha(data['manifest.json'])==MANIFEST_SHA,'Dataset manifest changed')
    doc=json.loads(data['manifest.json'])
    require(doc['files']['train']['rows']==TRAIN_COUNT and doc['files']['validation']['rows']==VALIDATION_COUNT,'Split size mismatch')
    for name in DATA[1:]:require(sha(data[name])==doc['files'][name.split('.')[0]]['sha256'],'Dataset checksum '+name)

