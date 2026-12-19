"""Export a comparison table only after all generation and evaluation stages."""
import argparse
import csv
import math
from pathlib import Path
from benchmark import DEFAULT, METHODS, SEEDS, groups, summarize
from runtime import read, save
from evaluate_vbench import DIMS, DESCRIPTION


def build(root):
    timing = summarize(root)
    if not timing['complete']:
        raise RuntimeError('Incomplete timing')
    vbench = read(root/'vbench_summary.json')
    expected = {(g['id'],s) for g in groups() for s in SEEDS}
    table = []
    if vbench['protocol'] != DESCRIPTION:
        raise RuntimeError('Unexpected VBench protocol')
    for m in METHODS:
        stats = timing['methods'][m]
        quality = vbench['methods'][m]
        if stats['videos'] != len(expected) or sorted(quality['dimensions']) != DIMS:
            raise RuntimeError('Incomplete VBench coverage')
        row = dict(method=m, beta=METHODS[m].get('beta'), **stats)
        if m=='native':
            row.update(lpips=None,ssim=None,psnr=None)
        else:
            pairs = read(root/(m+'_pairs.json'))
            if len(pairs['rows'])!=len(expected) or {(r['id'],r['seed']) for r in pairs['rows']} != expected:
                raise RuntimeError('Incomplete paired metrics')
            row.update(pairs['mean'])
        row.update({k:quality[k] for k in ('quality','semantic','total')})
        row.update({d:quality['dimensions'][d]['score'] for d in DIMS})
        if not all(math.isfinite(v) for v in row.values() if isinstance(v,float)):
            raise RuntimeError('Non-finite result')
        table.append(row)
    save(root/'comparison.json',dict(protocol=DESCRIPTION,gpu_models=timing['gpu_models'],methods=table))
    with (root/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    build(p.parse_args().output)
