"""LibriSpeech to FARGAN training inputs, TETRA v1. One reset per utterance."""
import itertools, argparse, ctypes as ct, hashlib, io, json, os, re, subprocess, tarfile, tempfile, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import signal
import soundfile as sf

lib = ct.CDLL(str(Path('build/libtetra.so').resolve()))
for fun, n in [(lib.tetra_batch,4),(lib.tetra_replay,3)]:
    fun.argtypes = [ct.c_size_t] + [ct.c_void_p]*n
    fun.restype = None
hp = signal.butter(2, 55, 'highpass', fs=16000, output='sos')
def encode(x, check=False):
    # All processing common to the target and codec input precedes downsampling.
    x = signal.sosfilt(hp,x.astype(np.float64))
    peak = max(np.max(abs(x)), np.max(abs(x[1:]-.85*x[:-1])), 1)
    x = np.rint(x * min(1.,30000./peak))
    count = (len(x)+80+479)//480
    x = np.pad(x,(0,480*count-len(x)))
    x8 = np.clip(np.rint(signal.resample_poly(x,1,2)), -32768,32767).astype('<i2')
    target = np.zeros_like(x)
    target[80:] = x[:-80] # 40 samples of encoder look-ahead at 8 kHz
    target[1:] -= .85 * target[:-1]
    y = np.rint(target).astype('<i2')
    bits = np.empty((count,18),np.uint8)
    f = np.empty((count*3,36),'<f4')
    dec = np.empty(count*240,'<i2')
    lib.tetra_batch(count,x8.ctypes.data,bits.ctypes.data,f.ctypes.data,dec.ctypes.data)
    if not np.isfinite(f).all() or np.any(bits[:,-1]&127):
        raise ValueError('invalid codec output')
    if check:
        r,d = np.empty_like(f),np.empty_like(dec)
        lib.tetra_replay(count,bits.ctypes.data,r.ctypes.data,d.ctypes.data)
        if not (np.array_equal(r,f) and np.array_equal(d,dec)):
            raise ValueError('replay mismatch')
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            x8.tofile(p/'in')
            subprocess.run(['oa_encode','-p',p/'in',p/'bits'],stderr=subprocess.DEVNULL,check=True)
            subprocess.run(['oa_decode','-p',p/'bits',p/'pcm'],stderr=subprocess.DEVNULL,check=True)
            if (p/'bits').read_bytes()!=bits.tobytes() or (p/'pcm').read_bytes()!=dec.tobytes():
                raise ValueError('OpenACELP CLI parity failed')
        c = signal.correlate(dec.astype(float),x8.astype(float),method='fft')
        lag = np.argmax(c[len(x8)-1-160:len(x8)+160])-160
        return f,y,bits,int(lag)
    return f,y,bits,None

class Archive:
    """Follow a resumable download without treating temporary EOF as the end of gzip."""
    def __init__(self,split):
        self.final=Path('corpus')/(split+'.tar.gz')
        self.size={'train-clean-100':6387309499,'dev-clean':337926286}[split]
        try:
            self.src=self.final.open('rb')
        except FileNotFoundError:
            self.src=Path(str(self.final)+'.part').open('rb')
        if self.final.exists():
            self.size=self.final.stat().st_size
    def read(self,n):
        start=time.monotonic()
        while True:
            result=self.src.read(n)
            if result or self.src.tell()>=self.size or self.final.exists():
                return result
            if time.monotonic()-start>600:
                raise TimeoutError("download stopped")
            time.sleep(.25)
    def __enter__(self): return self
    def __exit__(self,*_): self.src.close()

def validate_archive(split):
    path=Path('corpus')/(split+'.tar.gz')
    for _ in range(600):
        if path.exists(): break
        time.sleep(1)
    expected={'train-clean-100':'2a93770f6d5c6c964bc36631d331a522','dev-clean':'42e2234ba48799c1f50f24a7926300a1'}
    with path.open('rb') as src:
        if hashlib.file_digest(src,'md5').hexdigest()!=expected[split]:
            raise ValueError('bad source archive')

def read_items(split,limit):
    with Archive(split) as src, tarfile.open(fileobj=src,mode='r|gz',bufsize=1024*1024) as tar:
        seen=set()
        for m in tar:
            if not m.isfile() or not m.name.endswith('.flac'):
                continue
            key = Path(m.name).stem
            if (not re.fullmatch(r'[0-9]+-[0-9]+-[0-9]+',key) or key in seen or
                not m.name.startswith('LibriSpeech/'+split+'/') or m.size>10_000_000):
                raise ValueError(m.name)
            seen.add(key)
            yield (key,tar.extractfile(m).read(),len(seen)<=6)
            if limit and len(seen)>=limit: break

def process(item):
    key,buf,check = item
    x,sr = sf.read(io.BytesIO(buf),dtype='int16')
    if sr!=16000 or x.ndim!=1 or len(x)<480:
        raise ValueError(key)
    f,y,b,lag = encode(x,check)
    return key,len(x),len(f),f.tobytes(),y.tobytes(),b.tobytes(),lag

def alignment(f,y):
    # Correlate de-emphasized log RMS with decoded frame loudness.
    audio = signal.lfilter([1],[1,-.85],y.astype(float)).reshape(-1,160)
    energy = 10*np.log10(1+np.mean(audio**2,axis=1))
    v = f[3:-3,0]
    return np.array([np.corrcoef(v,energy[3+k:len(energy)-3+k])[0,1] for k in range(-3,4)])

def process_items(pool, items, jobs):
    # Bound queued audio on Python versions without Executor.map(buffersize).
    for chunk in iter(lambda: list(itertools.islice(items, jobs * 4)), []):
        yield from pool.map(process, chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=['dev-clean','train-clean-100'])
    parser.add_argument('--jobs',type=int,default=16)
    parser.add_argument('--probe',type=int,default=0)
    args=parser.parse_args()
    split=args.split
    out=Path('data/tetra-v1')
    if args.probe:
        out=Path('data/probe')
    out.mkdir(parents=True, exist_ok=True)
    (out/'ATTRIBUTION.txt').write_bytes(Path(__file__).with_name('ATTRIBUTION.txt').read_bytes())
    dest=out/split
    staging=out/(split+'.partial')
    if dest.exists(): raise FileExistsError(dest)
    staging.mkdir(parents=True,exist_ok=False)
    files=['features.f32','target.s16','frames.bin','manifest.jsonl']
    streams=[(staging/p).open('wb') for p in files]
    hashes=[hashlib.sha256() for _ in files]
    start=time.monotonic()
    rows=total=0
    speakers=set()
    lags=[]
    correlations=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,(key,n,sz,f,y,b,lag) in enumerate(process_items(pool,read_items(split,args.probe),args.jobs),1):
            if lag is not None:
                lags.append(lag)
            if i<=12 or i%100==0:
                correlations.append(alignment(np.frombuffer(f,'<f4').reshape(-1,36),np.frombuffer(y,'<i2')))
            speakers.add(key.split('-')[0])
            rec={'id':key,'start_row':rows,'rows':sz,'samples':n}
            line=(json.dumps(rec)+'\n').encode()
            for s,h,blob in zip(streams,hashes,(f,y,b,line)):
                s.write(blob)
                h.update(blob)
            rows+=sz
            total+=n
            if i==12 or i%500==0:
                print(i,'utterances,',round(total/57_600_000,3),'h,',round(total/16000/(time.monotonic()-start),1),'x realtime',lags,flush=True)
    for s in streams:
        s.close()
    r=np.nanmedian(correlations,axis=0)
    stats=dict(split=split,utterances=i,speakers=len(speakers),source_samples=total,
               source_hours=total/57_600_000,rows=rows,output_hours=rows/360000,
               correlation_lags_minus3_to_plus3=r.tolist(),codec_delay_samples_8k=lags,
               seconds=time.monotonic()-start)
    print(json.dumps(stats,indent=2))
    if abs(np.median(lags)-40)>2 or np.argmax(r)!=3 or r[3]<.7:
        raise ValueError('alignment failed')
    if not args.probe and (i != {'dev-clean':2703,'train-clean-100':28539}[split] or
          (split=='train-clean-100' and total/57_600_000<99.9)):
        raise ValueError('unexpected corpus size')
    (staging/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    (staging/'SHA256SUMS').write_text(''.join(f'{h.hexdigest()}  {p}\n' for p,h in zip(files,hashes)))
    if not args.probe: validate_archive(split)
    staging.rename(dest)
if __name__=='__main__': main()
