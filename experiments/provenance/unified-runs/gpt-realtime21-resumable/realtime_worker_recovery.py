#!/usr/bin/env python3
"""Recover the failed Realtime worker in a separate run with bounded retries.

Model inputs, generation settings, parser, and base adapter are unchanged.
Every provider attempt is retained. Successful and invalid answers are final.
"""
import argparse
from contextlib import contextmanager
import copy
import fcntl
import getpass
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

MODEL = 'gpt-realtime-2.1'
FAILED_REQUEST = '737083e5a70781538eb463923df193c0d972e56f0a9c3c3b8d61e911e781cf41'
POLICY = {'name':'bounded-transport-retries-v1', 'max_attempts_per_request':3,
          'max_uncertain_retries_per_request':1, 'max_extra_attempts_per_worker':20,
          'stop_after_consecutive_exhausted_requests':3, 'backoff_seconds':[2,5],
          'base_adapter_automatic_retry':False, 'orchestrator_automatic_retry':True,
          'invalid_outputs_are_final':True, 'uncertain_attempts_may_be_billed':True}
TRANSPORT_ERRORS = {'TimeoutError','WebSocketTimeoutException',
                    'WebSocketConnectionClosedException','ConnectionResetError'}
ROOT = Path(__file__).resolve().parent


def sha(value):
    if not isinstance(value,bytes):
        value=json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(fd,'w') as stream:
            json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False)
            stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def classify(response):
    """Return a retry class only for recorded transient transport outcomes."""
    if response.get('http_status',200)==200 or response.get('answer') or response.get('finished'):
        return None
    raw=response.get('raw') or {}
    done=(raw.get('response_done') or {}).get('response')
    if isinstance(done,dict):
        usage=done.get('usage') or {}
        details=done.get('status_details') or {}
        totals=[usage.get(k) for k in ('total_tokens','input_tokens','output_tokens')]
        def zero(value):
            return isinstance(value,dict) and all(zero(v) if isinstance(v,dict)
                         else type(v) is int and v==0 for v in value.values())
        if (done.get('status')=='failed' and not done.get('output')
                and details.get('type')=='failed' and (details.get('error') or {}).get('type')=='server_error'
                and all(type(v) is int and v==0 for v in totals)
                and zero(usage.get('input_token_details')) and zero(usage.get('output_token_details'))):
            return 'terminal_server_error_zero_reported_usage'
        return None
    if (response.get('http_status_origin')!='synthetic stop signal for WebSocket error'
            or response.get('validation_error') is not None or raw.get('error') is not None
            or response.get('error_type') not in TRANSPORT_ERRORS):
        return None
    if response.get('request_outcome')=='not_started' and response.get('error_phase') in ('connect','configure'):
        return 'transport_failed_before_response_create'
    if response.get('request_outcome')=='uncertain' and response.get('error_phase')=='response':
        return 'uncertain_after_response_create'
    return None


class AttemptJournal:
    def __init__(self,full,output,index,prior):
        self.full=full;self.output=output;self.index=index;self.prior=prior
        self.directory=output/'workers'/f'{index:03d}'/MODEL
        self.current=None;self.extra=0;self.exhausted=0;self.fatal=False
        self.summary={'policy':POLICY,'worker':index,'extra_attempts':0,'new_attempts':0,
                      'uncertain_new_attempts':0,'exhausted_requests':[],
                      'prior_failures':prior,'billing_note':'Unknown usage is not zero usage.'}

    def begin(self,path,value,original_save):
        path=Path(path)
        if path.parent==self.directory/'receipts' and value.get('status')=='started':
            if self.exhausted>=POLICY['stop_after_consecutive_exhausted_requests']:
                raise RuntimeError('Transport circuit breaker: consecutive exhausted requests; no next request sent')
            if path.stem!=sha(value['request_identity']):
                raise ValueError('Started request hash changed')
            original_save(path,value)
            self.current=(path.stem,copy.deepcopy(value))
        else:
            original_save(path,value)

    def record_summary(self):
        self.summary.update(extra_attempts=self.extra,fatal_provider_error=self.fatal)
        save(self.directory/'transport-attempts-summary.json',self.summary)

    def wrap(self,provider):
        def call(*args):
            if self.current is None:
                raise RuntimeError('No durable started receipt before provider call')
            key,started=self.current
            prior=self.prior.get(key)
            attempts=1 if prior else 0
            uncertain_retries=1 if prior and prior['reason']=='uncertain_after_response_create' else 0
            if prior:
                if self.extra>=POLICY['max_extra_attempts_per_worker']:
                    raise RuntimeError('Retry budget exhausted before retrying prior failure')
                self.extra+=1
                self.record_summary()
            while True:
                attempts+=1
                path=self.directory/'transport-attempts'/key/f'{attempts:03d}.json'
                journaled=attempts>1
                if journaled and path.exists():
                    raise RuntimeError('Previous transport attempt exists; review before repeating it')
                attempt={'request_identity':started['request_identity'],
                         'prepared_audio_sha256':started.get('prepared_audio_sha256'),
                         'attempt':attempts,'started_at':time.time(),'status':'started'}
                # The qualified core already persisted the first attempt's
                # started receipt. Only retries need another pre-send journal;
                # successful first calls add no extra files or storage writes.
                if journaled:save(path,attempt)
                self.summary['new_attempts']+=1
                try:
                    result=provider(*args)
                except Exception as error:
                    attempt.update(status='execution_error',error_type=type(error).__name__,completed_at=time.time())
                    save(path,attempt)
                    self.fatal=True;self.record_summary()
                    raise
                done=((result.get('raw') or {}).get('response_done') or {}).get('response') or {}
                if result.get('http_status',200)==200 and done.get('status')=='failed':
                    # The base adapter can return compatibility 200 for an
                    # explicitly failed text-only response. Keep that provider
                    # failure distinct from an invalid/truncated model answer.
                    result=copy.deepcopy(result)
                    result.update(original_compatibility_http_status=200,http_status=400,
                                  http_status_origin='synthetic explicit failed provider response')
                reason=classify(result)
                attempt.update(response=result,completed_at=time.time(),status='finished',retry_class=reason)
                if journaled or result.get('http_status',200)!=200:save(path,attempt)
                if reason=='uncertain_after_response_create':
                    self.summary['uncertain_new_attempts']+=1
                if reason is None:
                    self.exhausted=0
                    self.fatal=result.get('http_status',200)!=200
                    if self.fatal:self.record_summary()
                    return result  # Includes completed invalid outputs: never retry them.
                can_retry=(attempts<POLICY['max_attempts_per_request']
                           and self.extra<POLICY['max_extra_attempts_per_worker']
                           and (reason!='uncertain_after_response_create'
                                or uncertain_retries<POLICY['max_uncertain_retries_per_request']))
                if can_retry:
                    self.extra+=1
                    if reason=='uncertain_after_response_create':uncertain_retries+=1
                    self.record_summary()
                    delay=POLICY['backoff_seconds'][min(attempts-1,1)]
                    print(f'Retrying {key}: {reason}; next attempt {attempts+1}; wait {delay}s',flush=True)
                    time.sleep(delay)
                    continue
                self.exhausted+=1;self.summary['exhausted_requests'].append(key);self.record_summary()
                # Preserve the transport failure as api_error while letting the
                # qualified core advance to other requests. 503 is a local
                # compatibility status, not an HTTP response from OpenAI.
                final=copy.deepcopy(result)
                final.update(original_compatibility_http_status=result.get('http_status'),
                             http_status=503,http_status_origin='synthetic exhausted transport retry',
                             transport_retry={'policy':POLICY['name'],'attempts':attempts,
                                              'exhausted':True,'last_class':reason})
                return final
        return call


@contextmanager
def retry_runtime(full,output,index,prior):
    journal=AttemptJournal(full,output,index,prior)
    hosted,original_save=full.b.Hosted,full.b.save
    full.b.Hosted=lambda name:journal.wrap(hosted(name)) if name==MODEL else hosted(name)
    full.b.save=lambda path,value:journal.begin(path,value,original_save)
    try:
        yield journal
    finally:
        full.b.Hosted,full.b.save=hosted,original_save
        journal.record_summary()


def load_full(output):
    control=read(output/'full-run.json')
    frozen=Path(control['frozen_directory']).resolve()
    sys.path.insert(0,str(frozen))
    full=importlib.import_module('realtime_full')
    if full.ROOT!=frozen:raise ValueError('Recovery imported a different source snapshot')
    full.verify_snapshot(output)
    if control['recovery']['policy']!=POLICY:raise ValueError('Recovery policy changed')
    return full,control


def keep(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise ValueError('Recovery destination already exists: '+str(destination))
    try:os.link(source,destination)
    except OSError:
        with source.open('rb') as src,destination.open('xb') as dst:shutil.copyfileobj(src,dst)


@contextmanager
def source_worker_lock(source,index):
    path=source/'workers'/f'{index:03d}'/MODEL/'worker.lock'
    with path.open('r') as stream:
        # Shared read lease permits the original offline checker, and blocks
        # another inference process from modifying this source worker.
        fcntl.flock(stream,fcntl.LOCK_SH|fcntl.LOCK_NB)
        yield


def seed(full,output,index):
    control=read(output/'full-run.json');source=Path(control['recovery']['source'])
    selection,cases=full.selected();manifest=full.full_manifest(selection)
    source_root=source/'workers'/f'{index:03d}'
    root=output/'workers'/f'{index:03d}'
    if read(source_root/MODEL/'manifest.json')!=manifest or read(source_root/'selection.json')!=selection:
        raise ValueError('Source worker manifest or selection changed')
    expected=full.workers.owned_identities(cases,manifest,index,2)
    if len(expected)!=control['worker_request_counts'][str(index)]:raise ValueError('Worker counts changed')
    if (root/'seed.json').exists():raise ValueError('Worker already seeded; do not repeat this recovery job')
    paths=sorted((source_root/MODEL/'receipts').glob('*.json'))
    report=read(source_root/MODEL/'worker-readiness.json')
    if (len(paths)!=report['saved_unique_requests'] or report['expected_unique_requests']!=len(expected)
            or report['worker_index']!=index or report['worker_count']!=2):
        raise ValueError('Source receipt listing does not match its final worker report; no calls made')
    prior={};saved={}
    for number,path in enumerate(paths,1):
        payload=path.read_bytes();receipt=json.loads(payload)
        if path.stem not in expected or receipt.get('request_identity')!=expected[path.stem]:
            raise ValueError('Source receipt identity or ownership changed')
        if index==1 and path.stem==control['recovery']['reviewed_timeout']:
            if sha(payload)!=control['recovery']['reviewed_timeout_sha256']:
                raise ValueError('Reviewed timeout changed after submission')
        if receipt.get('status') in ('ok','invalid_output'):
            keep(path,root/MODEL/'receipts'/path.name)
            saved[path.stem]=sha(payload)
        else:
            reason=classify(receipt)
            if receipt.get('status')!='api_error' or reason is None:
                raise ValueError('Source error requires review before retry: '+str(path))
            keep(path,output/'prior-failures'/f'{index:03d}'/path.name)
            prior[path.stem]={'reason':reason,'sha256':sha(payload),'original_path':str(path)}
        if number%500==0:print(f'Worker {index}: reused/reviewed {number:,} saved requests',flush=True)
    save(root/'selection.json',selection)
    save(root/MODEL/'manifest.json',manifest)
    save(root/MODEL/'worker-plan.json',{'model':MODEL,'index':index,'count':2,'partition_policy':full.PARTITION})
    result={'saved':len(saved),'expected':len(expected),'receipt_sha256':saved,'prior_failures':prior}
    save(root/'seed.json',result)
    print(f'Worker {index}: reused {len(saved):,} answers; {len(expected)-len(saved):,} requests remain.',flush=True)
    return result


def run_worker(full,output,index,seeded):
    if seeded['saved']==seeded['expected']:return 0
    with full.pilot.runtime(),retry_runtime(full,output,index,seeded['prior_failures']):
        return full.worker(output,index,1)


def require_source_idle(control,index):
    if sha(read(Path(control['recovery']['source'])/'full-run.json'))!=control['recovery']['source_control_sha256']:
        raise ValueError('Source campaign submission record changed; no recovery calls made')
    queue=command(['squeue','-h','-r','-u',getpass.getuser(),'-o','%i'],capture_output=True)
    if control['recovery']['source_array']+f'_{index}' in queue.stdout.split():
        raise ValueError(f'Source worker {index} is still active; no recovery calls made')


def worker(output):
    full,control=load_full(output);source=Path(control['recovery']['source'])
    require_source_idle(control,1)
    with source_worker_lock(source,1),full.pilot.runtime():
        seeded=seed(full,output,1)
        return run_worker(full,output,1,seeded)


def collect(output):
    full,control=load_full(output);source=Path(control['recovery']['source'])
    require_source_idle(control,0)
    if not (output/'workers/001/seed.json').is_file():
        raise RuntimeError('Worker 1 preparation did not finish; no worker 0 recovery calls made')
    with source_worker_lock(source,0),full.pilot.runtime():
        seeded=seed(full,output,0)
        if seeded['saved']<seeded['expected']:
            status=output/'workers/001'/MODEL/'transport-attempts-summary.json'
            if status.is_file() and read(status).get('fatal_provider_error'):
                raise RuntimeError('Worker 1 has a provider/configuration error; no worker 0 calls made')
            run_worker(full,output,0,seeded)
        # Retain metadata and logs from all earlier runs. Canonical receipts
        # are already represented by the two seeded workers and prior failures.
        for path in sorted(source.rglob('*')):
            relative=path.relative_to(source)
            if path.is_file() and path.suffix in ('.json','.log','.err') and 'receipts' not in relative.parts:
                keep(path,output/'source-run-evidence'/relative)
        return full.check(output)


def command(argv,**kwargs):
    return subprocess.run(argv,check=True,text=True,**kwargs)


def job_id(result):
    value=result.stdout.strip().split(';')[0]
    if not value.isdigit():raise ValueError('Uncertain Slurm submission; inspect recovery record before retrying')
    return value


def batch(mode):
    return ('#!/bin/bash\n#SBATCH --partition=jag-hi\n#SBATCH --account=nlp\n'
            '#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=2\n#SBATCH --mem=8G\n#SBATCH --time=08:00:00\n#SBATCH --no-requeue\n'
            'set -euo pipefail\ncd "${SLURM_SUBMIT_DIR:?}"\n'
            'source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"\n'
            'conda activate experiment2\nexport PYTHONDONTWRITEBYTECODE=1\n'
            f'python -u realtime_worker_recovery.py {mode} --out "${{BENCH_REALTIME_RECOVERY_OUT:?}}"\n')


def submit(source,output,accept_timeout_retry=False):
    source,output=Path(source).resolve(),Path(output).resolve()
    if not accept_timeout_retry:raise ValueError('Use --retry-timeouts-once: a timeout retry may incur a duplicate charge')
    if os.environ.get('CONDA_DEFAULT_ENV')!='experiment2':raise ValueError('Activate experiment2 first')
    for key in ('HF_TOKEN','OPENAI_API_KEY'):
        if not os.environ.get(key):raise ValueError('Export '+key+' in this shell')
    if output.exists():raise ValueError('Recovery output already exists; inspect its jobs before any retry')
    old=read(source/'full-run.json')
    if old.get('submission_state')!='submitted' or old['models']!=[MODEL] or old['workers_per_model']!=2:
        raise ValueError('Unexpected or unresolved source campaign')
    arrays=[j for j in old['jobs'] if j['kind']=='inference-array'];array=arrays[-1]['id']
    queue=command(['squeue','-h','-r','-u',getpass.getuser(),'-o','%i'],capture_output=True)
    if array+'_1' in queue.stdout.split():raise ValueError('Source worker 1 is still active')
    # One known receipt is inspected on sc; bulk receipt reads happen in CPU jobs.
    failed_path=source/'workers/001'/MODEL/'receipts'/(FAILED_REQUEST+'.json')
    failed_bytes=failed_path.read_bytes();failed=json.loads(failed_bytes)
    if classify(failed)!='uncertain_after_response_create' or failed.get('status')!='api_error':
        raise ValueError('The reviewed timeout receipt changed')
    print('Freezing original inference source and retry orchestration; no receipt scan.',flush=True)
    frozen_parent=Path(old['frozen_directory']).parent
    frozen=Path(tempfile.mkdtemp(prefix='realtime-recovery-v3-',dir=frozen_parent))
    hashes={}
    for name,h in old['source_sha256'].items():
        relative=Path(name)
        original=Path(old['frozen_directory'])/relative
        if relative.is_absolute() or '..' in relative.parts or sha(original.read_bytes())!=h:
            raise ValueError('Frozen inference source changed: '+name)
        target=frozen/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,target)
        hashes[name]=h
    shutil.copy2(Path(__file__),frozen/'realtime_worker_recovery.py')
    for mode in ('worker','collect'):
        (frozen/f'recovery-{mode}.sbatch').write_text(batch(mode))
    for name in ('realtime_worker_recovery.py','recovery-worker.sbatch','recovery-collect.sbatch'):
        hashes[name]=sha((frozen/name).read_bytes())
    output.mkdir(parents=True,exist_ok=False)
    for name in ('selection.json','prepared.json','request-counts.json',MODEL+'/manifest.json'):
        keep(source/name,output/name)
    control=copy.deepcopy(old)
    control.update(output=str(output),frozen_directory=str(frozen),source_sha256=hashes,
                   attempt=1,jobs=[],submission_state='prepared',
                   recovery={'source':str(source),'source_array':array,'policy':POLICY,
                             'source_control_sha256':sha(old),
                             'reviewed_timeout':FAILED_REQUEST,'reviewed_timeout_sha256':sha(failed_bytes),
                             'note':'Source runs unchanged. Unknown usage and possible duplicate billing retained.'})
    save(output/'full-run.json',control)
    save(output/'source-control.json',old)
    save(output/'transport-policy.json',{'policy':POLICY,
        'note':'The unchanged base adapter manifest describes generation, not the outer recovery retry policy.'})
    logs=output/'logs';logs.mkdir()
    env=dict(os.environ,BENCH_REALTIME_RECOVERY_OUT=str(output),PYTHONDONTWRITEBYTECODE='1')
    specs={mode:['--export=ALL','--job-name=ab-recovery-'+mode,
                 '--output='+str(logs/(mode+'_%j.log')),'--error='+str(logs/(mode+'_%j.err')),
                 str(frozen/f'recovery-{mode}.sbatch')] for mode in ('worker','collect')}
    for mode in specs:command(['sbatch','--test-only',*specs[mode]],cwd=frozen,env=env)
    control['submission_state']='submitting_worker';save(output/'full-run.json',control)
    first=job_id(command(['sbatch','--parsable',*specs['worker']],cwd=frozen,env=env,capture_output=True))
    control['jobs'].append({'id':first,'kind':'recovery-worker','worker':1})
    control['submission_state']='submitting_collection';save(output/'full-run.json',control)
    print('Worker 1 recovery:',first,flush=True)
    dependencies=[array,first]+[j['id'] for j in old['jobs'] if j['kind']=='offline-check' and j.get('attempt')==arrays[-1]['attempt']]
    second=job_id(command(['sbatch','--parsable','--dependency=afterany:'+':'.join(dict.fromkeys(dependencies)),
                         *specs['collect']],cwd=frozen,env=env,capture_output=True))
    control['jobs'].append({'id':second,'kind':'collection-and-worker0-if-needed'})
    control['submission_state']='submitted';save(output/'full-run.json',control)
    print('Collection/recovery after existing worker 0 finishes:',second,flush=True)
    print('Output:',output,flush=True)
    return control


def progress(output):
    control=read(output/'full-run.json');source=Path(control['recovery']['source'])
    total=saved=0
    for index in range(2):
        root=output/'workers'/f'{index:03d}'
        seeded=(root/'seed.json').is_file()
        current=root if seeded else source/'workers'/f'{index:03d}'
        n=sum(1 for _ in (current/MODEL/'receipts').glob('*.json'))
        expected=control['worker_request_counts'][str(index)]
        origin='recovery' if seeded else 'original run'
        print(f'Worker {index} ({origin}): {n/expected:.1%} ({n:,}/{expected:,} receipt files)',flush=True)
        saved+=n;total+=expected
    print(f'Overall: {saved/total:.1%} ({saved:,}/{total:,} receipt files)',flush=True)
    print('Read-only counts include failed or in-flight receipts; check Slurm for job state.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['submit','worker','collect','progress'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--retry-timeouts-once',action='store_true')
    args=parser.parse_args()
    if args.mode=='progress':progress(args.out.resolve());return 0
    if args.mode=='submit':
        if args.source is None:parser.error('submit requires --source')
        submit(args.source,args.out,args.retry_timeouts_once);return 0
    return worker(args.out.resolve()) if args.mode=='worker' else collect(args.out.resolve())


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print('Realtime recovery stopped:',type(error).__name__,str(error),file=sys.stderr)
        raise SystemExit(1)
