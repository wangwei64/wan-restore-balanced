"""CPU-only regression tests. No models or downloads are needed."""
import collections
from pathlib import Path
import tempfile
import unittest

from benchmark import METHODS, SEEDS, checked, folder, groups, jobs, protocol
from evaluate_vbench import DIMS, audit
from runtime import configuration, fingerprint, read, save, sha, ROOT


class ProtocolTest(unittest.TestCase):
    def test_source(self):
        rows = groups()
        self.assertEqual(len(rows),944)
        self.assertEqual(len({r['prompt'] for r in rows}),944)
        self.assertEqual(sorted(i for r in rows for i in r['record_indices']),list(range(946)))
        self.assertEqual(len(DIMS),16)
        self.assertEqual(configuration()['num_frames'],81)
        self.assertEqual(configuration()['steps'],50)
        self.assertEqual([m.get('beta') for m in METHODS.values()],[None,0.1,1.,2.])
        self.assertEqual(protocol()['videos'],11328)
        self.assertEqual(SEEDS,(0,42,114514))
        self.assertEqual(len(list(jobs(smoke=True))),4)

    def test_shards(self):
        ids = lambda j:(j['id'],j['seed'],j['method'])
        wanted = {ids(j) for j in jobs()}
        self.assertEqual(len(wanted),11328)
        for n in (1,4,7):
            found = set()
            for shard in range(n):
                part = list(jobs(shard,n))
                counts = collections.Counter((j['id'],j['seed']) for j in part)
                self.assertEqual(set(counts.values()), {4})
                for j in part:
                    self.assertNotIn(ids(j),found)
                    found.add(ids(j))
            self.assertEqual(found,wanted)

    def test_resume_rejects_stale_or_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            j = next(jobs())
            out = folder(root,j)
            self.assertIsNone(checked(root,j))
            req = dict(prompt=j['prompt'],seed=j['seed'],method='native',
                       generation=configuration(),preset=METHODS['native'])
            key = fingerprint(req)
            save(out/'run.json',dict(j,request=req,request_sha256=key,placement='balanced',
                                      exclusive_gpu_timing_verified=True,online_seconds=1.0))
            (out/'final.mp4').write_bytes(b'test')
            save(out/'completed.json',dict(request_sha256=key,run_sha256=sha(out/'run.json'),
                                           video_sha256=sha(out/'final.mp4')))
            self.assertIsNotNone(checked(root,j))
            with self.assertRaises(RuntimeError):
                checked(root,dict(j,prompt='changed'))
            (out/'final.mp4').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):
                checked(root,j)

    def test_evaluation_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dim in DIMS:
                rows = [r for r in read(ROOT/'data/VBench_full_info.json') if dim in r['dimension']]
                details = []
                for r in rows:
                    r['video_list'] = [str(root/(r['prompt_en']+f'-{i}.mp4')) for i in range(3)]
                    details.extend(dict(video_path=v) for v in r['video_list'])
                save(root/'test_full_info.json',rows)
                save(root/'test_eval_results.json',{dim:[0,details]})
                self.assertEqual(audit(root,dim,root)['inputs'],len({v['video_path'] for v in details}))
                rows[0]['video_list'].pop()
                save(root/'test_full_info.json',rows)
                with self.assertRaises(RuntimeError):
                    audit(root,dim,root)


if __name__=='__main__':
    unittest.main()
