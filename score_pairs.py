"""Paired, all-frame fidelity. Run after generation, separately from timing."""
import argparse
import math
from pathlib import Path
import numpy as np
import cv2
from skimage.metrics import structural_similarity
import torch
from benchmark import matched, METHODS, DEFAULT, checked, folder, jobs, require_full
from runtime import save,read

def load(path):
    video = cv2.VideoCapture(str(path))
    assert video.isOpened() and abs(video.get(cv2.CAP_PROP_FPS)-16) < 0.01
    frames = []
    while True:
        ok, bgr = video.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    video.release()
    assert len(frames) == 81 and all(x.shape == (480,832,3) for x in frames)
    return frames


def lp_input(batch):
    small = np.stack([cv2.resize(f, (416,240), interpolation=cv2.INTER_AREA) for f in batch])
    return torch.from_numpy(small).permute(0,3,1,2).float()/127.5-1


@torch.inference_mode()
def score(a,b,lp):
    values = dict(ssim=[],psnr=[],lpips=[])
    for i in range(0,len(a),4):
        inputs = [lp_input(frames[i:i+4]) for frames in (a,b)]
        values['lpips'].extend(lp(*inputs).flatten().cpu().tolist())
    for x,y in zip(a,b):
        mse = np.square(x.astype(np.float64)-y).mean()
        values['psnr'].append(float(10*np.log10(255**2/max(1e-12,mse))))
        values['ssim'].append(float(structural_similarity(x,y,channel_axis=-1,data_range=255)))
    return values



def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    root = parser.parse_args().output
    require_full(root)
    import lpips
    lp = lpips.LPIPS(net='alex',verbose=False).cpu().eval().requires_grad_(False)
    for method in METHODS:
        if method == 'native':
            continue
        rows = []
        for job in jobs():
            if job['method'] != method:
                continue
            native = dict(job,method='native')
            a,b = checked(root,native),checked(root,job)
            if a is None or b is None:
                raise RuntimeError('Missing pair '+str(job))
            if matched(a[0])!=matched(b[0]):
                raise RuntimeError('GPU mismatch')
            target = folder(root,job)/'pair.json'
            key = dict(reference=a[1]['video_sha256'],prediction=b[1]['video_sha256'])
            if not target.exists():
                scores = score(load(folder(root,native)/'final.mp4'),load(folder(root,job)/'final.mp4'),lp)
                save(target, dict(hashes=key,per_frame=scores))
            data = read(target)
            if data['hashes'] != key or any(len(data['per_frame'][k]) != 81 for k in ('ssim','lpips','psnr')):
                raise ValueError('Stale or incomplete scores '+str(target))
            means = {k:float(np.mean(v)) for k,v in data['per_frame'].items()}
            if not all(math.isfinite(x) for x in means.values()):
                raise ValueError('Non-finite scores')
            rows.append(dict(id=job['id'],seed=job['seed'],**means))
            if len(rows)%50==0:
                print(method,len(rows),flush=True)
        save(root/(method+'_pairs.json'),dict(
            videos=len(rows),rows=rows,
            mean={k:float(np.mean([r[k] for r in rows])) for k in ('ssim','lpips','psnr')}))


if __name__=='__main__':
    main()
