"""Joint adversarial training with two sequential graphs and eager AMP updates."""
import math
from concurrent.futures import ThreadPoolExecutor

import torch
from engine import Engine, load, replay_mode
from graphreg import GatherMode, gather


class Prefetch:
    def __init__(self, ds, batch):
        self.ds = ds
        self.b = batch
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=1)

    def inputs(self, order, index):
        b = self.b
        if self.future is None:
            data = gather(self.ds, order[index*b:(index+1)*b], False)
        else:
            prev, expected, task = self.future
            if prev is not order or index != expected:
                raise RuntimeError('Unexpected batch order')
            self.future = None
            data = task.result()
        if index+1 < len(order)//b:
            ids = order[(index+1)*b:(index+2)*b]
            self.future = (order, index+1, self.pool.submit(gather, self.ds, ids, False))
        f, p, y = (t.to('cuda', non_blocking=True) for t in data)
        return f, p, y.float().mul_(1/32768.)

    def close(self):
        self.pool.shutdown(wait=True)


class JointGraphs(Engine):
    def __init__(self):
        super().__init__(True, True)
        self.ready = False

    def before_disc_update(self):
        f, p, y = self.inputs
        with torch.autocast('cuda'), GatherMode():
            out = self.gen(f, p, y[:, :320])
        scales = self.disc.discriminators
        refs = []
        for disc in scales:
            _, ref = self.disc_term(disc, out, y, len(scales), False)
            refs.append(ref)
        return out, refs

    def after_disc_update(self, out, refs):
        proxy = out.detach().requires_grad_()
        loss = 0.
        scales = self.disc.discriminators
        for disc, ref in zip(scales, refs, strict=True):
            loss = loss + self.gen_term(disc, proxy, ref, len(scales))
        reg = 5*self.spec(proxy, self.inputs[2])
        self.scale_loss('g', reg).backward()
        out.backward(proxy.grad)
        return loss + reg.detach()

    def clear(self):
        for model in (self.gen, self.disc):
            model.zero_grad(set_to_none=True)

    def prepare(self, ds, ids):
        if self.ready or len(ids) != 640:
            raise RuntimeError("Only one joint AMP capture at batch 640 is supported")
        replay_mode()
        rng = torch.cuda.get_rng_state()
        self.inputs = load(ds, ids, False)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # Exercise both forward/backward paths without stepping the optimizers.
        # Save and restore module buffers as well as the dither RNG.
        buffers = [(t, t.clone()) for m in (self.gen,self.disc) for t in m.buffers()]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.clear()
                self.after_disc_update(*self.before_disc_update())
            self.clear()
        stream.synchronize()
        with torch.no_grad():
            for buf, old in buffers:
                buf.copy_(old)
        torch.cuda.set_rng_state(rng)
        torch.cuda.empty_cache()
        # The second graph consumes saved generator activations and the six sets of
        # real features from the first graph. Never replay these graphs out of order.
        self.d_graph = torch.cuda.CUDAGraph()
        self.g_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.d_graph, stream=stream):
            out, refs = self.before_disc_update()
        self.d_grads = tuple(p.grad for p in self.disc.parameters())
        self.disc.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.g_graph, stream=stream, pool=self.d_graph.pool()):
            self.loss = self.after_disc_update(out, refs)
        self.g_grads = tuple(p.grad for p in self.gen.parameters())
        self.clear()
        torch.cuda.set_rng_state(rng)
        self.ready = True
        print('Adversarial CUDA graphs ready, reserved GiB',
              round(torch.cuda.memory_reserved()/2**30, 2), flush=True)

    def step(self, inputs, frozen=False):
        if not self.ready or frozen:
            raise RuntimeError('Joint updates only')
        for buf, x in zip(self.inputs, inputs, strict=True):
            if buf.shape != x.shape or buf.dtype != x.dtype:
                raise ValueError('Unexpected batch size or type')
            buf.copy_(x)
        for p, grad in zip(self.disc.parameters(), self.d_grads, strict=True):
            p.grad = grad
        self.d_graph.replay()
        d_ok = self.update('d')
        for p, grad in zip(self.gen.parameters(), self.g_grads, strict=True):
            p.grad = grad
        self.g_graph.replay()
        g_ok = self.update('g')
        value = self.loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(value)
        return value, g_ok and d_ok
