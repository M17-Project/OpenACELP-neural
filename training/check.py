"""Verify output data independently, using only the CPU."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
from prep import lib,alignment
from dataset import FARGANDataset

def check(split):
    d=Path('data/tetra-v1')/split
    stats=json.loads((d/'stats.json').read_text())
    for line in (d/'SHA256SUMS').read_text().splitlines():
        checksum,name=line.split()
        with (d/name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==checksum,name
    print(split,'file hashes OK')
    frames=np.memmap(d/'frames.bin','u1',mode='r').reshape(-1,18)
    items=[json.loads(line) for line in (d/'manifest.jsonl').read_text().splitlines()]
    speakers={item['id'].split('-')[0] for item in items}
    assert len(items)==stats['utterances'] and len(speakers)==stats['speakers']
    assert len(frames)*3==stats['rows']==sum(i['rows'] for i in items)
    assert sum(i['samples'] for i in items)==stats['source_samples']
    for size in (15,60):
        ds=FARGANDataset(d/'features.f32',d/'target.s16',sequence_length=size)
        offsets=np.array([i['start_row'] for i in items])
        ends=offsets+np.array([(i['samples']+80)//160 for i in items])
        assert (ds.starts+2*size+4<=ends[np.searchsorted(offsets,ds.starts,'right')-1]).all()
        for index in np.linspace(0,len(ds)-1,37,dtype=int):
            f,p,t,a=ds[index]
            assert f.shape==(size*2+4,20) and p.shape==(size*2+4,)
            assert t.shape==(size*320,) and a.shape==(size*2,16)
            assert np.array_equal(t*32768,ds.y[ds.starts[index]+3:ds.starts[index]+3+size*2].ravel())
        print('sequence length',size,'valid windows',len(ds))
    pitch=np.zeros(256,dtype=np.int64)
    for k in range(0,len(ds.f),100000):
        rows=ds.f[k:k+100000]
        assert np.isfinite(rows).all() and not np.any(rows[:,20:])
        p=np.rint(256./np.exp2(rows[:,18]+1.5)).astype('int32')
        assert p.min()>=32 and p.max()<=254
        pitch+=np.bincount(p[rows[:,11]>.5],minlength=256)
    print('voiced fraction',round(pitch.sum()/len(ds.f),4),'median voiced pitch Hz',
          round(16000/np.searchsorted(pitch.cumsum(),pitch.sum()/2),1))
    # Sample across every speaker, including the first and last utterance.
    selected={0,len(items)-1}
    selected.update(np.linspace(0,len(items)-1,100,dtype=int))
    selected.update({r['id'].split('-')[0]:j for j,r in enumerate(items)}.values())
    corr=[]
    for idx in sorted(selected):
        item=items[idx]
        start,n=item['start_row'],item['rows']
        b=frames[start//3:(start+n)//3]
        f=np.empty((n,36),'<f4')
        x=np.empty(n*80,'<i2')
        lib.tetra_replay(len(b),b.ctypes.data,f.ctypes.data,x.ctypes.data)
        assert np.array_equal(f,ds.f[start:start+n]),item['id']
        corr.append(alignment(f,ds.y[start:start+n].ravel()))
    r=np.nanmedian(corr,axis=0)
    print('exact replays',len(selected),'median alignment',r.round(4))
    assert np.argmax(r)==3 and r[3]>.7
    return speakers

seen=set()
for name in sys.argv[1:]:
    speakers=check(name)
    if speakers & seen:
        raise ValueError("training/development speaker leakage")
    seen |= speakers
print('PASS',len(seen),'distinct speakers')
