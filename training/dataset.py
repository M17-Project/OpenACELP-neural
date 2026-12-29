"""Drop-in for the Xiph FARGAN trainer. Restrict context and labels to one utterance."""
import json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset

class FARGANDataset(Dataset):
    def __init__(self, feature_file, signal_file, frame_size=160, sequence_length=15,
                 lookahead=1, nb_used_features=20, nb_features=36):
        fpath, spath = Path(feature_file), Path(signal_file)
        if (frame_size,lookahead,nb_used_features,nb_features)!=(160,1,20,36) or sequence_length<1:
            raise ValueError("invalid tetra-v1 geometry")
        if fpath.parent != spath.parent:
            raise ValueError("split mismatch")
        self.sequence_length = sequence_length
        self.f = np.memmap(fpath, '<f4', mode='r').reshape(-1,36)
        self.y = np.memmap(spath, '<i2', mode='r').reshape(-1,160)
        # Match the upstream double-length examples. The target starts at
        # row 3, with one extra row of look-ahead following its last row.
        starts=[]
        offset=0
        with (fpath.parent/'manifest.jsonl').open() as manifest:
            for line in manifest:
                item=json.loads(line)
                if offset!=item['start_row'] or item['rows']!=(item['samples']+80+479)//480*3:
                    raise ValueError('inconsistent manifest')
                end=offset+(item['samples']+80)//160
                last=end-(2*sequence_length+4)
                if last>=offset:
                    starts.append(np.arange(offset,last+1,sequence_length,dtype=np.int64))
                offset+=item['rows']
        if not starts or len(self.f)!=offset or len(self.y)!=offset:
            raise ValueError('empty or misaligned dataset')
        self.starts=np.concatenate(starts)

    def __len__(self): return len(self.starts)

    def __getitem__(self,index):
        start=int(self.starts[index])
        n=2*self.sequence_length
        rows=self.f[start:start+n+4]
        periods=np.rint(256. / np.exp2(rows[:,18]+1.5)).astype(np.int64)
        target=self.y[start+3:start+3+n].reshape(-1).astype(np.float32)/32768.
        return rows[:,:20].copy(),periods,target,rows[3:3+n,20:].copy()
