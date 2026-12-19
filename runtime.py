"""Shared IO, immutable input checks and exclusive timing."""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid


ROOT=Path(__file__).resolve().parent

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def file_hash(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(4*1024*1024), b''):h.update(chunk)
    return h.hexdigest()
def sha(path):
    with Path(path).open('rb') as stream:return file_hash(stream)
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def completed_run(out,key):
    out=Path(out)
    if not (out/'completed.json').exists():return None
    done=read(out/'completed.json')
    if done['request_sha256']!=key or done['video_sha256']!=sha(out/'final.mp4') or done['run_sha256']!=sha(out/'run.json'):raise RuntimeError('Existing output does not match request or checksums: '+str(out))
    return read(out/'run.json')

class GPUContended(RuntimeError):pass

def selected_gpu_uuid(cuda_uuid):
    # PyTorch 2.5 exposes the UUID without NVML's GPU- prefix.
    try:candidate='GPU-'+str(uuid.UUID(str(cuda_uuid).removeprefix('GPU-')))
    except ValueError as error:raise RuntimeError('CUDA GPU UUID unavailable') from error
    available=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=10)
    matches=[line.strip() for line in available.splitlines() if line.strip().lower()==candidate.lower()]
    if len(matches)!=1:raise RuntimeError('Selected CUDA GPU does not match an NVML GPU UUID')
    return matches[0]

class TimingGuard:
    def __init__(self,gpu_uuid):
        self.uuid=gpu_uuid;self.seen=set();self.errors=[];self.stop=threading.Event()
    def sample(self):
        try:
            output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=10)
            for line in output.splitlines():
                fields=[x.strip() for x in line.split(',')]
                if len(fields)==2 and fields[0]==self.uuid and int(fields[1])!=os.getpid():self.seen.add(int(fields[1]))
        except Exception as exc:self.errors.append(type(exc).__name__)
    def verify(self):
        if self.errors:raise RuntimeError('Cannot validate exclusive timing: '+','.join(self.errors))
        if self.seen:raise GPUContended('Other processes overlapped this GPU: '+str(sorted(self.seen)))
    def poll(self):
        while not self.stop.wait(1):self.sample()
    def __enter__(self):
        self.sample();self.verify();self.worker=threading.Thread(target=self.poll,daemon=True);self.worker.start();return self
    def __exit__(self,*args):self.stop.set();self.worker.join();self.sample()


def configuration():
    return read(ROOT/'configs/generation.json')


def pinned_weights():
    verification = read(ROOT/'configs/verification.json')
    files = verification['core'].copy()
    files['restore_fast/wan/reference.py'] = verification['native_adapter']
    for name,expected in files.items():
        if sha(ROOT/name)!=expected:
            raise RuntimeError('Source changed: '+name)
    hashes = {}
    for entry in read(ROOT/'weights/manifest.json')['files']:
        path = ROOT/'weights'/entry['file']
        if not path.is_file() or path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
            raise RuntimeError('Missing or mismatched weights: '+str(path))
        hashes[entry['file']] = entry['sha256']
    cal = read(ROOT/'weights/calibration.json')
    for name in ('restorer','features','subject'):
        digest = hashes[name+'.safetensors']
        if digest!=verification['training'][name]['sha256'] or digest!=cal['model_sha256'][name]:
            raise RuntimeError('Calibration mismatch: '+name)
    if len(cal['calibration_pairs']) != 12 or any(c['split']!='val' for c in cal['calibration_pairs']):
        raise RuntimeError('Only the frozen validation calibration is supported')
    return hashes


def external_check(checkpoint):
    for item in read(ROOT/'tests/external_weights.json')['files']:
        path = Path(checkpoint)/item['file']
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('External Wan checkpoint mismatch: '+str(path))


def doctor():
    from restore_fast.doctor import check
    report = check()
    if not report['ready']:
        raise RuntimeError(report['errors'])
    report['hashes'] = pinned_weights()
    external_check(report['external_wan']['checkpoint'])
    expected = read(ROOT/'tests/environment.json')['versions']
    versions = {key:importlib.metadata.version(key) for key in expected}
    if versions!=expected:
        raise RuntimeError({k:(v,versions[k]) for k,v in expected.items() if v!=versions[k]})
    report['versions'] = versions
    return report


def tensor_hash(x):
    import torch
    data = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def inspect_result(out,run,preset):
    import cv2
    import torch
    from safetensors.torch import load_file
    stream = cv2.VideoCapture(str(out/'final.mp4'))
    try:
        if not stream.isOpened() or abs(stream.get(cv2.CAP_PROP_FPS)-16)>0.01:
            raise RuntimeError('Failed MP4 or fps check')
        count = 0
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            if frame.shape!=(480,832,3):
                raise RuntimeError('Wrong frame dimensions')
            count+=1
        if count!=81:
            raise RuntimeError(f'Expected 81 decoded frames, got {count}')
    finally:
        stream.release()
    data = load_file(str(out/'outputs.safetensors'),device='cpu')
    if data['latent'].shape!=(16,21,60,104) or not all(torch.isfinite(t).all().item() for t in data.values()):
        raise RuntimeError('Non-finite or malformed output')
    run.update(decoded_frames=count,final_latent_sha256=tensor_hash(data['latent']))
    if preset['method']=='native':
        if run['native_steps']!=50:
            raise RuntimeError('Expected 50 native steps')
        return
    events = run['regional_compute_steps']
    if ([s['step'] for s in run['steps']]!=list(range(1,51))
            or [s['step'] for s in events]!=list(range(11,51))
            or not events[-1]['boundary_refresh'] or run['stream_planes']!=2
            or run['refinement_budget']!=preset['beta'] or run['gt_inputs'] or run['extra_tail_steps']
            or run['weight_sum_max_error'] or run['weight_overlap_max']
            or not run['routing']['calibration_enabled'] or not run['force_final_fusion_refresh']
            or data['refresh_events'].shape[0]!=40):
        raise RuntimeError('Unexpected sparse schedule, routing or fusion')
    composite = data['wan']*data['active']+data['restored']*(1-data['active'])
    if not torch.equal(composite,data['latent']):
        raise RuntimeError('Final fusion mismatch')
    run.update(warmup_sha256=tensor_hash(data['x0_step10']),restored_sha256=tensor_hash(data['restored']),
               restored_only_fraction=float(data['restored_weight'].float().mean()),
               mean_refresh_count=float(data['refresh_count'].float().mean()),
               computed_tokens=sum(step['computed_tokens'] for step in events))


class Runner:
    def __init__(self):
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF',
            'expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:8')
        os.environ.setdefault('OMP_NUM_THREADS','8')
        os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        self.doctor = doctor()
        import torch
        if torch.cuda.device_count()!=1:
            raise RuntimeError('Expose exactly one GPU per process through CUDA_VISIBLE_DEVICES')
        torch.set_num_threads(8)
        properties = torch.cuda.get_device_properties(0)
        self.gpu_uuid = selected_gpu_uuid(properties.uuid)
        self.hardware = dict(gpu_uuid=self.gpu_uuid,gpu_name=properties.name,software=self.doctor['versions'],
                             total_memory_bytes=properties.total_memory)
        self.methods = read(ROOT/'configs/methods.json')
        self.identity = dict(placement='balanced', release=read(ROOT/'weights/manifest.json')['tag'],
                             source_sha256=sha(ROOT/'configs/verification.json'),
                             external_weights_sha256=sha(ROOT/'tests/external_weights.json'),
                             hardware=self.hardware)

    def generate(self,prompt,seed,method,out,keep_latents=False):
        import torch
        from types import SimpleNamespace
        from restore_fast.config import GenerationConfig
        from restore_fast.pipeline import RestorationPipeline
        preset = self.methods[method]
        native = preset['method']=='native'
        if native:
            from restore_fast.wan.reference import OfficialWanAdapter
        else:
            from restore_fast.wan.adapter import OfficialWanAdapter
        identity = dict(self.identity)
        if not native:
            identity.update(weights_sha256=self.doctor['hashes'],stream_planes=2,
                            calibration_sha256=self.doctor['hashes']['calibration.json'])
        req = dict(prompt=prompt,seed=seed,method=method,preset=preset,generation=configuration(),identity=identity)
        key, out = fingerprint(req), Path(out).resolve()
        old = completed_run(out,key)
        if old is not None:
            return old
        if out.exists():
            dst = out.parent/'partial_runs'/(out.name+'_'+str(time.time_ns()))
            dst.parent.mkdir(exist_ok=True)
            out.rename(dst)
        guard = TimingGuard(self.gpu_uuid)
        guard.sample()
        guard.verify()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        cfg = GenerationConfig(**configuration(),refinement_budget=preset.get('beta',1.0))
        wan = OfficialWanAdapter(config=cfg)
        if native:
            pipe = SimpleNamespace(wan=wan,config=cfg,controller=SimpleNamespace(reset=lambda:None))
        else:
            pipe = RestorationPipeline(wan=wan,config=cfg,weights=ROOT/'weights')
            wan.single_request = True
            pipe.controller.stream_planes = 2
        torch.cuda.synchronize()
        load_s = time.perf_counter()-start
        load_peak = torch.cuda.max_memory_allocated()/2**30
        load_reserved = torch.cuda.max_memory_reserved()/2**30
        original, noise = wan.initial_latents, []
        def traced():
            x = original()
            noise.append(x.detach())
            return x
        wan.initial_latents = traced
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            with guard:
                if native:
                    run = RestorationPipeline.native_reference(pipe,prompt,seed,out)
                else:
                    run = pipe.generate(prompt,seed,out)['report']
                torch.cuda.synchronize()
                wall = time.perf_counter()-start
                online_peak = torch.cuda.max_memory_allocated()/2**30
                online_reserved = torch.cuda.max_memory_reserved()/2**30
            guard.verify()
            if len(noise)!=1:
                raise RuntimeError('Expected exactly one noise draw')
            run.update(method=method,request=req,request_sha256=key,model_load_seconds=load_s,
                       hardware_gpu_uuid=self.gpu_uuid,hardware=self.hardware,exclusive_gpu_timing_verified=True,
                       placement='balanced',stream_planes=None if native else pipe.controller.stream_planes,
                       load_peak_gib=load_peak,online_peak_gib=online_peak,
                       peak_gpu_allocated_gib=max(load_peak,online_peak),peak_reserved_gib=max(load_reserved,online_reserved),
                       initial_noise_sha=tensor_hash(noise[0]),context_sha=tensor_hash(wan.native_context[0]),
                       negative_sha=tensor_hash(wan.native_negative_context[0]),torch_version=str(torch.__version__),
                       cuda=torch.version.cuda,wall_seconds=wall)
            if not native:
                run['checkpoint_sha256'] = self.doctor['hashes']['restorer.safetensors']
            inspect_result(out,run,preset)
            if not keep_latents:
                (out/'outputs.safetensors').unlink()
            run['job_seconds'] = time.perf_counter()-start
            save(out/'run.json',run)
            save(out/'completed.json',dict(request_sha256=key,run_sha256=sha(out/'run.json'),
                                           video_sha256=sha(out/'final.mp4'),completed=time.time()))
            return run
        finally:
            if not native:
                pipe.close()
            del wan.initial_latents
            del traced,original,noise,wan,pipe
            gc.collect()
            torch.cuda.empty_cache()
