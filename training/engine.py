"""Optimized, state-dict-compatible execution for pinned Xiph FARGAN."""
import sys, math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import os
OPUS = Path(os.environ.get("OPUS", "../opus")).resolve()
sys.path.extend(str(OPUS/"dnn"/"torch"/name) for name in ("fargan", "osce"))
import fargan
from dataset import FARGANDataset
from stft_loss import MultiResolutionSTFTLoss

DATA=Path('data/tetra-v1/train-clean-100')
def dataset(adv):
    return FARGANDataset(DATA/'features.f32',DATA/'target.s16',sequence_length=60 if adv else 15)

def load(ds,indices,long=False):
    # Gather only the region consumed by this step, not the unused LPC tail.
    start=ds.starts[indices[::2] if long else indices]
    n=ds.sequence_length*(2 if long else 1)
    ix=start[:,None]+np.arange(n+4)
    f=ds.f[ix,:20]
    y=ds.y[ix[:,3:-1]].reshape(len(start),n*160)
    p=np.rint(256./np.exp2(f[:,:,18]+1.5)).astype(np.int64)
    f,p,y=(torch.from_numpy(a).to('cuda',non_blocking=True) for a in (f,p,y))
    return f,p,y.float().mul_(1/32768.)

class FastGenerator(fargan.FARGAN):
    def __init__(self):
        super().__init__()
        self.norms=[]
        # Keep original g/v parameters and one differentiable normalization per batch.
        for layer in self.sig_net.modules():
            for key,hook in list(layer._forward_pre_hooks.items()):
                if type(hook).__name__=='WeightNorm':
                    self.norms.append((layer,hook))
                    del layer._forward_pre_hooks[key]
        assert len(self.norms)==6
        self.register_buffer('offset',torch.arange(44)+254,persistent=False)

    def forward(self,f,p,pre):
        for layer,hook in self.norms:
            w=hook.compute_weight(layer)
            if torch.is_autocast_enabled('cuda'):
                w=w.to(torch.get_autocast_dtype('cuda'))
            layer.weight=w
        # The first context frame seeds excitation. Frame 1 warms the recurrent state.
        b=f.size(0)
        s=self.sig_net
        cond=self.cond_net(f,p)[:,1:].reshape(b,-1,80).transpose(0,1).contiguous()
        noise=fargan.n
        cond=noise(cond)
        gains=torch.exp(s.cond_gain_dense(cond).float()).unbind()
        period=p[:,4:-1,None]
        index=self.offset-period
        index=torch.where(index>=256,index-period,index).transpose(0,1).contiguous().unbind()
        exc=F.pad(pre[:,:160],(96,0))
        h1,h2,h3,hc=[f.new_zeros(b,d) for d in (160,128,128,164)]
        audio=[pre]
        for j,c in enumerate(cond.unbind()):
            gain=gains[j]
            past=torch.cat((exc.gather(1,index[j//4]),exc[:,-40:]),1)
            pred,prev=noise(past/(1.e-5+gain)).split((44,40),1)
            pitch=pred[:,2:-2]
            z,hc=s.fwc0(torch.cat((c,pred,prev),1),hc)
            z=noise(z)
            g=torch.sigmoid(s.gain_dense_out(z)).split(1,1)
            h1=s.gru1(torch.cat((z,g[0]*pitch,prev),1),h1)
            a=noise(s.gru1_glu(noise(h1)))
            h2=s.gru2(torch.cat((a,g[1]*pitch,prev),1),h2)
            v=noise(s.gru2_glu(noise(h2)))
            h3=s.gru3(torch.cat((v,g[2]*pitch,prev),1),h3)
            u=noise(s.gru3_glu(noise(h3)))
            if j<4:
                sample=pre[:,160+40*j:200+40*j]
            else:
                x=torch.cat((a,v,u,z,g[3]*pitch,prev),1)
                x=s.skip_glu(noise(torch.tanh(s.skip_dense(x))))
                sample=torch.tanh(s.sig_dense_out(x)).float()*gain
                audio.append(sample)
            exc=torch.cat((exc[:,40:],sample),1)
        return torch.cat(audio,1)

def discriminator():
    import models
    return models.model_dict['fdmresdisc'](architecture='free',design='f_down',
        fft_sizes_16k=[2**n for n in range(6,12)],freq_roi=[0,7400],max_channels=256,noise_gain=0.)

def optimizer(net,adv):
    opt=torch.optim.AdamW(net.parameters(),lr=2e-6 if adv else .002,
              betas=(.8,.99 if adv else .95),eps=1e-8,fused=True)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:1. if adv else 1/(1+1e-4*k))
    return opt,sch

def replay_mode():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True

def spectrum(x,n,h,w,window):
    # Avoid atomic reflection_pad1d backward during strict recovery checks.
    strict=torch.are_deterministic_algorithms_enabled()
    if strict:
        k=n//2
        x=torch.cat((x[:,1:k+1].flip(1),x,x[:,-k-1:-1].flip(1)),1)
    return torch.stft(x,n,h,w,window,center=not strict,return_complex=True).abs()

class SpectralLoss(MultiResolutionSTFTLoss):
    def forward(self,x,y):
        if not torch.are_deterministic_algorithms_enabled():
            return super().forward(x,y)
        total=0.
        for loss in self.stft_losses:
            args=(loss.fft_size,loss.shift_size,loss.win_length,loss.window)
            a,b=(spectrum(v,*args).clamp_min(1e-7) for v in (x,y))
            total=total+loss.spectral_convergenge_loss(a,b)
        return total/len(self.stft_losses)

class Engine:
    def __init__(self,adv,amp):
        self.adv,self.amp=adv,amp
        self.gen=FastGenerator().cuda()
        self.disc=discriminator().cuda() if adv else None
        if adv:
            # Drop gradients from the OSCE receptive-field probe.
            self.disc.zero_grad(set_to_none=True)
        self.spec=SpectralLoss('cuda').cuda()
        self.opts={}
        for name,net in [('g',self.gen),('d',self.disc)]:
            if net is not None:
                self.opts[name]=(*optimizer(net,adv),torch.amp.GradScaler('cuda',enabled=amp,init_scale=32.))
        if adv:
            self.gen.cond_net.requires_grad_(False)
            self.gen.sig_net.cond_gain_dense.requires_grad_(False)
        self.windows={}

    def scale_loss(self,name,loss):
        return self.opts[name][2].scale(loss)

    def update(self,name):
        opt,sch,scaler=self.opts[name]
        scale=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        ok=scaler.get_scale()>=scale
        if ok: sch.step()
        opt.zero_grad(set_to_none=True)
        return ok

    def scores(self,disc,x):
        # Equivalent to the pinned discriminator's spectrogram with cached windows.
        import torchaudio
        n,h,w=disc.resolution
        if w not in self.windows:
            self.windows[w]=torch.hann_window(w).to(x.device)
        z=spectrum(x.float(),n,h,w,self.windows[w])
        z=z[:,disc.start_bin:disc.stop_bin+1]
        z=torchaudio.functional.amplitude_to_DB(z,20,1e-5,0.,80)
        with torch.autocast('cuda',enabled=self.amp):
            return disc.run_layer_stack(z)[disc.fmap_start_index:]

    def disc_term(self,disc,out,y,num,frozen):
        fake=self.scores(disc,out.detach())[-1].float()
        real=self.scores(disc,y)
        loss=(fake.square().mean()+(real[-1].float()-1).square().mean())*(.5/num)
        self.scale_loss('d',loss).backward()
        return loss.detach(),([] if frozen else [a.detach() for a in real[:-1]])

    def gen_term(self,disc,proxy,ref,num):
        disc.requires_grad_(False)
        try:
            pred=self.scores(disc,proxy)
            fmap=sum(F.l1_loss(a.float(),b.float()) for a,b in zip(pred[:-1],ref))
            loss=((pred[-1].float()-1).square().mean()+fmap*(4/len(ref)))/num
            self.scale_loss('g',loss).backward()
            return loss.detach()
        finally:
            disc.requires_grad_(True)
            ref.clear()

    def adversarial(self,out,y,frozen):
        scales=self.disc.discriminators
        num=len(scales)
        proxy=out.detach().requires_grad_()
        total=gen_loss=0.
        # For large FP32 batches interleave D and G for each independent scale.
        # AdamW ignores grad=None, including for weight decay. D scales have no
        # shared parameters. Each parameter gets one update, and the scheduler
        # advances once per batch. AMP retains a single overflow decision for D.
        stream=not self.amp and y.shape[0]>=128 and not frozen
        if stream:
            opt,sch,_=self.opts['d']
            for disc in scales:
                _,ref=self.disc_term(disc,out,y,num,False)
                opt.step()
                opt.zero_grad(set_to_none=True)
                gen_loss=gen_loss+self.gen_term(disc,proxy,ref,num)
            sch.step()
            disc_ok=True
        else:
            refs=[]
            for disc in scales:
                loss,ref=self.disc_term(disc,out,y,num,frozen)
                refs.append(ref)
                total=total+loss
            disc_ok=self.update('d')
            if frozen: return total,disc_ok
            for disc,ref in zip(scales,refs):
                gen_loss=gen_loss+self.gen_term(disc,proxy,ref,num)
        # One recurrent backward for all six scales, plus the spectral term.
        reg=5*self.spec(proxy,y)
        self.scale_loss('g',reg).backward()
        out.backward(proxy.grad)
        return gen_loss+reg.detach(),self.update('g') and disc_ok

    def step(self,inputs,frozen=False):
        f,p,y=inputs
        with torch.set_grad_enabled(not frozen),torch.autocast('cuda',enabled=self.amp):
            out=self.gen(f,p,y[:,:320])
        if self.adv:
            loss,ok=self.adversarial(out,y,frozen)
        else:
            loss=.03*fargan.sig_loss(y[:,320:480],out[:,320:480])+self.spec(out,y)
            self.scale_loss('g',loss).backward()
            ok=self.update('g')
        value=loss.item()
        if not math.isfinite(value): raise FloatingPointError(value)
        return value,ok
