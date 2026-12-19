"""Run the pinned VBench metrics with exactly three real outputs per prompt."""
import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

from benchmark import ROOT, DEFAULT, METHODS, SOURCE, SEEDS, require_full, protocol
from runtime import read, save, sha, fingerprint

DIMS = sorted({d for row in read(SOURCE) for d in row['dimension']})
DESCRIPTION = "VBench full prompt suite, 3 matched seeds, raw temporal flickering, no static prefilter"


def validate(root, repo):
    require_full(root)
    rev = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if rev != read(ROOT/'data/vbench_source.json')['commit'] or sha(repo/'vbench/VBench_full_info.json') != sha(SOURCE):
        raise ValueError('VBench checkout or metadata mismatch')
    subprocess.run(['git','-C',str(repo),'diff','--quiet','HEAD'],check=True)
    receipt = read(root/'videos/receipt.json')
    if receipt['protocol'] != protocol():
        raise ValueError('Export does not match protocol')
    wanted = {m+'/'+row['prompt_en']+f'-{i}.mp4' for m in METHODS for row in read(SOURCE)
              for i in range(len(SEEDS))}
    if set(receipt['files']) != wanted:
        raise ValueError('Incomplete export')
    for m in METHODS:
        for path in (root/'videos'/m).iterdir():
            rel = m+'/'+path.name
            if rel not in wanted or not path.is_file() or sha(path) != receipt['files'][rel]:
                raise ValueError('Unexpected or modified export '+str(path))
            wanted.remove(rel)
    if wanted:
        raise ValueError('Missing exported videos')
    return fingerprint(receipt)


def audit(dest, dim, folder):
    scores = list(dest.glob('*_eval_results.json'))
    inputs = list(dest.glob('*_full_info.json'))
    if len(scores)!=1 or len(inputs)!=1:
        raise ValueError('Expected exactly one evaluation and input manifest in '+str(dest))
    rows = read(inputs[0])
    source = [r for r in read(SOURCE) if dim in r['dimension']]
    if [r['prompt_en'] for r in rows] != [r['prompt_en'] for r in source]:
        raise RuntimeError('Prompt coverage mismatch '+dim)
    expected = set()
    for row in rows:
        names = [str(folder/(row['prompt_en']+f'-{i}.mp4')) for i in range(len(SEEDS))]
        if row['video_list']!=names:
            raise RuntimeError('Wrong seed coverage '+row['prompt_en'])
        expected.update(names)
    value, details = read(scores[0])[dim]
    actual = {r['video_path'] for r in details}
    if not actual or not actual <= expected or not math.isfinite(float(value)):
        raise RuntimeError('Invalid dimension output '+dim)
    # VBench color only scores videos where the detector found the requested object.
    if expected!=actual and dim!='color':
        raise RuntimeError(f'{dim}: {len(expected-actual)} unscored videos')
    return dict(score=float(value), included=len(actual), inputs=len(expected),
                detector_exclusions=sorted(expected-actual), result_sha256=sha(scores[0]),
                metadata_sha256=sha(inputs[0]))


def aggregate(repo, scores):
    sys.path.insert(0,str(repo/'scripts'))
    import cal_final_score as official
    normalized = official.get_nomalized_score({k.replace('_',' '):r['score'] for k,r in scores.items()})
    q = official.get_quality_score(normalized)
    s = official.get_semantic_score(normalized)
    return dict(quality=q, semantic=s, total=official.get_final_score(q,s))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--vbench-repo',type=Path,required=True)
    p.add_argument('--python',required=True,help='Absolute path to the VBench environment Python')
    p.add_argument('--dry-run',action='store_true')
    a = p.parse_args()
    root, repo = a.output.resolve(), a.vbench_repo.resolve()
    if len(DIMS)!=16:
        raise ValueError('Expected sixteen dimensions')
    if not a.dry_run:
        inputs = validate(root,repo)
    table = {}
    for method in METHODS:
        source = root/'videos'/method
        scores = {}
        for dim in DIMS:
            dest = root/'vbench'/method/dim
            cmd = [a.python,str(repo/'evaluate.py'),'--videos_path',str(source),'--dimension',dim,
                   '--output_path',str(dest),'--mode','vbench_standard','--full_json_dir',str(SOURCE)]
            if a.dry_run:
                print(shlex.join(cmd))
                continue
            marker = dest/'checked.json'
            identity = fingerprint([inputs,cmd])
            if marker.exists():
                record = read(marker)
                if record['key'] != identity or record['audit'] != audit(dest,dim,source):
                    raise RuntimeError('Stale VBench results '+str(dest))
            else:
                if dest.exists():
                    dest.rename(dest.with_name(dim+'.partial.'+str(time.time_ns())))
                dest.mkdir(parents=True)
                with (dest/'evaluate.log').open('w') as log:
                    subprocess.run(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
                record = dict(key=identity,audit=audit(dest,dim,source),command=cmd)
                save(marker,record)
            scores[dim] = record['audit']
            print(method,dim,scores[dim]['score'],flush=True)
        if not a.dry_run:
            table[method] = dict(dimensions=scores, **aggregate(repo,scores))
    if not a.dry_run:
        save(root/'vbench_summary.json',dict(protocol=DESCRIPTION,methods=table))
        print(json.dumps({m:v['total'] for m,v in table.items()}))


if __name__=='__main__':
    main()
