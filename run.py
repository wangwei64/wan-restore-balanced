"""One Wan 81-frame request using the same runtime as benchmark.py."""
import argparse
import json
from pathlib import Path
from runtime import ROOT, Runner, doctor, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompt',nargs='?')
    p.add_argument('--method',choices=list(read(ROOT/'configs/methods.json')),default='mid')
    p.add_argument('--stream-planes',type=int,choices=[2],default=2)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',type=Path)
    p.add_argument('--keep-latents',action='store_true')
    p.add_argument('--doctor',action='store_true')
    a=p.parse_args()
    if a.doctor:
        print(json.dumps(doctor(),indent=2))
        return
    if not a.prompt or not a.out or not 0<=a.seed<2**32:
        p.error('Provide a prompt, --out and an unsigned 32-bit seed')
    result=Runner().generate(a.prompt,a.seed,a.method,a.out,keep_latents=a.keep_latents)
    print(a.out/'final.mp4',result['online_seconds'],result['peak_gpu_allocated_gib'])


if __name__=='__main__':
    main()
