"""Fresh and resumable training. python3 training/train.py --help"""
import argparse, fcntl, signal, re, time, random
import state
from engine import *

def permutation(ds,seed,epoch):
    return torch.randperm(len(ds),generator=torch.Generator().manual_seed(seed+epoch)).numpy()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',help='dedicated run name under runs/')
    parser.add_argument('--phase',choices=['reg','adv'],required=True)
    parser.add_argument('--precision',choices=['amp','fp32'],required=True)
    parser.add_argument('--batch',type=int,required=True)
    parser.add_argument('--epochs',type=int,required=True,help='total desired epochs, including resumed epochs')
    parser.add_argument('--every',type=int,default=250,help='checkpoint interval in complete batches')
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--deterministic',action='store_true',help='request deterministic kernels and explicit STFT reflection')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--init',type=Path,help='regression checkpoint for a new adversarial run')
    parser.add_argument('--graphs', action='store_true', help='resume a warmed-up AMP run with CUDA graphs')
    parser.add_argument('--stop-at', type=int, help='save and exit at this global step')
    args=parser.parse_args()
    if args.graphs and (not args.resume or args.precision != 'amp' or args.deterministic):
        parser.error('graphs require an AMP resume without deterministic mode')
    if args.stop_at is not None and args.stop_at < 1:
        parser.error('expected a positive stopping step')
    adv=args.phase=='adv'
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]*',args.run): parser.error('invalid run name')
    if min(args.epochs,args.batch,args.every)<1: parser.error('expected positive sizes')
    if bool(args.init)!=(adv and not args.resume): parser.error('use --init only for a new adversarial run')
    root=Path('runs')/args.run
    if not args.resume: root.mkdir(parents=True)
    lock=(root/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.cuda.set_per_process_memory_fraction(.83)
    if args.deterministic: replay_mode()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ds=dataset(adv)
    steps=len(ds)//args.batch
    if steps<1: parser.error('batch too large')
    if args.graphs:
        if adv:
            from graphadv import JointGraphs as GraphEngine, Prefetch
        else:
            from graphreg import GraphEngine, Prefetch
        engine=GraphEngine()
    else:
        engine=Engine(adv,args.precision=='amp')
    settings=dict(phase=args.phase,deterministic=args.deterministic,precision=args.precision,batch=args.batch,seed=args.seed,
                  dataset=state.digest(DATA/'SHA256SUMS'),steps=steps,torch=str(torch.__version__))
    pos=skipped=0
    if args.resume:
        pos,skipped=state.restore(root,engine,settings)
    elif args.init:
        if args.init.with_suffix('.sha256').exists():
            if args.init.with_suffix('.sha256').read_text().strip()!=state.digest(args.init):
                raise ValueError('initial checkpoint checksum mismatch')
        weights=torch.load(args.init,map_location='cpu',weights_only=True)
        engine.gen.load_state_dict(weights.get('state_dict',weights))
        del weights
    stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,request_stop)
    if pos>=steps*args.epochs or (args.stop_at and pos>=args.stop_at): return
    if args.graphs:
        if pos<1 or (adv and pos<400):
            raise ValueError('finish the optimizer warmup before graph capture')
        engine.prepare(ds,permutation(ds,args.seed,pos//steps)[:args.batch])
        feeder=Prefetch(ds,args.batch)
    epoch=-1
    t=time.monotonic()
    while pos<steps*args.epochs:
        e,i=divmod(pos,steps)
        if epoch!=e:
            epoch=e
            order=permutation(ds,args.seed,e)
        long=not adv and np.random.rand()<=.1
        if args.graphs:
            inputs=feeder.inputs(order,i) if adv else feeder.inputs(order,i,long)
            value,ok=engine.step(inputs)
        else:
            ids=order[i*args.batch:(i+1)*args.batch]
            value,ok=engine.step(load(ds,ids,long),adv and pos<400)
        skipped+=int(not ok)
        pos+=1
        if pos==args.stop_at: stop=True
        if not ok or pos%25==0 or i==0:
            print(f'epoch={e+1} batch={i+1}/{steps} total={pos} loss={value:.6f} skipped={skipped} seconds={time.monotonic()-t:.2f}')
        if stop or pos%args.every==0 or pos%steps==0:
            print('Saved',state.save(root,engine,settings,pos,skipped))
        if stop: break
    if args.graphs: feeder.close()

if __name__=='__main__': main()
