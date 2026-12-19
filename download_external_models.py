"""Prepare the verified, unconverted Wan2.1 T2V 1.3B weights."""
import argparse
from pathlib import Path
from runtime import ROOT, read, external_check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=ROOT.parent/'models/Wan2.1-T2V-1.3B')
    target=p.parse_args().directory.resolve()
    from huggingface_hub import hf_hub_download
    for item in read(ROOT/'tests/external_weights.json')['files']:
        name=item['file']
        if not (target/name).is_file():
            hf_hub_download(repo_id='Wan-AI/Wan2.1-T2V-1.3B',filename=name,
                           revision='37ec512624d61f7aa208f7ea8140a131f93afc9a',local_dir=str(target))
    external_check(target)
    print('Verified Wan files:',target)


if __name__=='__main__':
    main()
