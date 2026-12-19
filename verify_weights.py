"""Check trained files and run all three learned modules without the Wan backbone."""
import argparse
from runtime import ROOT, pinned_weights, read


def verify(device='cpu'):
    import torch
    from restore_fast.models.restorer import load_models
    hashes = pinned_weights()
    torch.set_num_threads(6)
    torch.manual_seed(0)
    models = load_models(ROOT/'weights', device)
    counts = {}
    manifest = read(ROOT/'weights/manifest.json')
    for name,model in zip(('restorer','features','subject'),models):
        state = model.state_dict()
        size = next(r['tensors'] for r in manifest['files'] if r['file']==name+'.safetensors')
        if len(state)!=size or not all(torch.isfinite(t).all().item() for t in state.values()):
            raise RuntimeError(name+' tensor check failed')
        counts[name] = size
    with torch.inference_mode():
        z = torch.randn((1,16,21,60,104) if device=='cuda' else (1,16,3,16,32),device=device)
        restore,visual,subject = models
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            features,heat = visual(z)
            restored,conf,aux = restore(z,features,heat)
            semantic = subject(z,features,heat).sigmoid()
        if restored.shape!=z.shape or conf.shape!=z[:,:1].shape or semantic.shape!=conf.shape:
            raise RuntimeError('Shape mismatch')
        if not all(torch.isfinite(t).all().item() for t in (features,heat,restored,conf,semantic,*aux.values())):
            raise RuntimeError('Non-finite predictions')
    print('Verified',counts,device,tuple(restored.shape),hashes['restorer.safetensors'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cuda','cpu'),default='cpu')
    verify(p.parse_args().device)
