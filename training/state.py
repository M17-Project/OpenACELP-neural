"""Atomic rolling snapshots with an independent checksum for each generation."""
import os, json, hashlib, random
from pathlib import Path
import numpy as np
import torch

def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(path,write):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def save(root,engine,settings,step,skipped):
    rng=np.random.get_state()
    obj=dict(version=1,settings=settings,step=step,skipped=skipped,
        state_dict=engine.gen.state_dict(),model_args=(),
        model_kwargs=dict(cond_size=256,gamma=.9,softquant=False),
        disc=engine.disc.state_dict() if engine.adv else None,
        optim={name:[x.state_dict() for x in group] for name,group in engine.opts.items()},
        cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),python=random.getstate(),
        numpy=(rng[0],rng[1].tolist(),*rng[2:]))
    path=root/f'step-{step:012}.pt'
    if path.exists() and path.with_suffix('.sha256').exists():
        if digest(path)==path.with_suffix('.sha256').read_text().strip(): return path
    atomic(path,lambda fp:torch.save(obj,fp))
    checksum=digest(path)
    atomic(path.with_suffix('.sha256'),lambda fp:fp.write((checksum+'\n').encode()))
    # Prune only older checkpoint pairs from this run. Preserve a verified fallback.
    valid=0
    for old in sorted(root.glob('step-????????????.pt'),reverse=True):
        check=old.with_suffix('.sha256')
        if not check.is_file(): continue
        if valid<2:
            valid+=int(old==path or digest(old)==check.read_text().strip())
        else:
            check.unlink()
            old.unlink()
    return path

def restore(root,engine,settings):
    for path in sorted(root.glob('step-????????????.pt'),reverse=True):
        check=path.with_suffix('.sha256')
        if not check.is_file() or digest(path)!=check.read_text().strip():
            print('Skipping incomplete or damaged checkpoint',path)
            continue
        obj=torch.load(path,map_location='cpu',weights_only=True)
        if obj['version']!=1 or obj['settings']!=settings:
            raise ValueError('incompatible training configuration or dataset')
        engine.gen.load_state_dict(obj['state_dict'])
        if engine.adv: engine.disc.load_state_dict(obj['disc'])
        for name,group in engine.opts.items():
            for component,values in zip(group,obj['optim'][name],strict=True):
                component.load_state_dict(values)
        random.setstate(obj['python'])
        np.random.set_state(tuple(obj['numpy']))
        torch.set_rng_state(obj['cpu'])
        torch.cuda.set_rng_state(obj['gpu'])
        print('Resumed',path)
        return obj['step'],obj['skipped']
    raise RuntimeError('No valid training checkpoint found')
