"""Small independent checks of the streamed AdamW update and explicit padding."""
from engine import *

torch.manual_seed(2026)
x=torch.randn(2,2400,requires_grad=True)
y=torch.randn_like(x)
original=MultiResolutionSTFTLoss('cpu')(x,y)
grad=torch.autograd.grad(original,x)[0]
replay_mode()
strict=SpectralLoss('cpu')(x,y)
torch.testing.assert_close(original,strict)
torch.testing.assert_close(grad,torch.autograd.grad(strict,x)[0])
print('Explicit STFT padding matches reference loss and gradient')

# Compare the two update schedules with six disjoint networks and identical
# inputs. Use only a few channels for this test so it runs on CPU.
class TestDisc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators=torch.nn.ModuleList(torch.nn.Sequential(
            torch.nn.Linear(8,4),torch.nn.Linear(4,1)) for _ in range(6))
class Example(Engine):
    def __init__(self):
        self.amp=False
        self.gen=torch.nn.Linear(8,8)
        self.disc=TestDisc()
        self.spec=F.mse_loss
        self.opts={}
        for name,net in [('g',self.gen),('d',self.disc)]:
            opt=torch.optim.AdamW(net.parameters(),lr=2e-6,betas=(.8,.99))
            sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
            self.opts[name]=(opt,sch,torch.amp.GradScaler('cuda',enabled=False))
    def scores(self,disc,x):
        z=disc[0](x).tanh()
        return [z,disc[1](z)]

a=Example()
b=Example()
b.gen.load_state_dict(a.gen.state_dict())
b.disc.load_state_dict(a.disc.state_dict())
for _ in range(3):
    x=torch.randn(80,8)
    y=torch.randn_like(x)
    la,_=a.adversarial(a.gen(x),y,False)
    lb,_=b.adversarial(b.gen(x.repeat(2,1)),y.repeat(2,1),False)
    torch.testing.assert_close(la,lb)
    for k in ['d','g']:
        assert a.opts[k][1].last_epoch==b.opts[k][1].last_epoch
        for opt in (a.opts[k][0],b.opts[k][0]):
            assert all(int(s['step'])==a.opts[k][1].last_epoch for s in opt.state.values())
    for module in ['gen','disc']:
        torch.testing.assert_close(getattr(a,module).state_dict(),getattr(b,module).state_dict(),rtol=1e-6,atol=1e-7)
print('Streaming and batched updates matched for 3 steps')
