"""FARGAN regression acceleration. No changes to the optimizer or checkpoint schema."""
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from engine import Engine, fargan, load


def gather(ds, ids, longer):
    # Identical indices and period calculation to engine.load. CPU only.
    starts = ds.starts[ids[::2] if longer else ids]
    length = ds.sequence_length * (2 if longer else 1)
    ix = starts[:, None] + np.arange(length + 4)
    f = ds.f[ix, :20]
    y = ds.y[ix[:, 3:-1]].reshape(len(starts), length * 160)
    p = np.rint(256. / np.exp2(f[:, :, 18] + 1.5)).astype(np.int64)
    return tuple(torch.from_numpy(a) for a in (f, p, y))


class Prefetch:
    """One future, no lookahead on the checkpointed NumPy generator."""
    def __init__(self, ds, batch):
        self.ds = ds
        self.batch = batch
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.preview = np.random.RandomState(0)

    def inputs(self, order, index, longer):
        b = self.batch
        if self.pending is None:
            data = gather(self.ds, order[index*b:(index+1)*b], longer)
        else:
            old_order, expected, size, future = self.pending
            self.pending = None
            if old_order is not order or expected != index or size != longer:
                raise RuntimeError("Prefetch order changed")
            data = future.result()
        if index+1 < len(order)//b:
            self.preview.set_state(np.random.get_state())
            size = self.preview.rand() <= .1
            ids = order[(index+1)*b:(index+2)*b]
            self.pending = (order, index+1, size, self.worker.submit(gather, self.ds, ids, size))
        f, p, y = (t.to('cuda', non_blocking=True) for t in data)
        return f, p, y.float().mul_(1/32768.)

    def close(self):
        self.worker.shutdown(wait=True)


class PitchGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ix):
        ctx.save_for_backward(ix)
        ctx.width = x.shape[1]
        return torch.gather(x, 1, ix)

    @staticmethod
    def backward(ctx, grad):
        ix, = ctx.saved_tensors
        # Period is >=32. The 44 consecutive positions wrap by one period.
        # Each half has distinct destinations. Add the halves in a fixed order.
        flag = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(False)
            parts = [grad.new_zeros((len(grad), ctx.width)).scatter_(1, i, v)
                     for i,v in zip(ix.chunk(2,1), grad.chunk(2,1))]
            return parts[0]+parts[1], None
        finally:
            torch.use_deterministic_algorithms(flag)


class GatherMode(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.gather and len(args)==3 and args[1]==1 and args[2].shape[-1]==44:
            return PitchGather.apply(args[0],args[2])
        return func(*args, **(kwargs or {}))


class GraphEngine(Engine):
    def __init__(self):
        super().__init__(False, True)
        self.captures = {}

    def backward(self, inputs):
        f, p, y = inputs
        with torch.autocast('cuda'), GatherMode():
            out = self.gen(f, p, y[:, :320])
        # Reuse the trainer's explicit STFT reflection to avoid atomic
        # reflection-pad gradients even when the caller uses ordinary AMP.
        flag = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            loss = .03*fargan.sig_loss(y[:, 320:480], out[:, 320:480]) + self.spec(out, y)
        finally:
            torch.use_deterministic_algorithms(flag)
        self.scale_loss('g', loss).backward()
        return loss.detach()

    def prepare(self, ds, ids):
        # Capture the same kernels as the original deterministic verifier.
        from engine import replay_mode
        replay_mode()
        if self.captures:
            raise RuntimeError("Already captured")
        rng = torch.cuda.get_rng_state()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # Warm both paths before reserving a graph pool. No optimizer or scheduler steps.
        with torch.cuda.stream(stream):
            samples = [load(ds, ids, longer) for longer in (True, False)]
            for inputs in samples:
                for _ in range(3):
                    self.gen.zero_grad(set_to_none=True)
                    self.backward(inputs)
            self.gen.zero_grad(set_to_none=True)
        stream.synchronize()
        torch.cuda.set_rng_state(rng)
        torch.cuda.empty_cache()
        # Independent graphs use the same scratch space sequentially. Every weight,
        # optimizer buffer and input outlives the pool. Consume loss and gradients
        # completely before replaying another graph.
        pool = torch.cuda.graph_pool_handle()
        for inputs in samples:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool):
                loss = self.backward(inputs)
            grads = tuple(p.grad for p in self.gen.parameters())
            self.gen.zero_grad(set_to_none=True)
            self.captures[inputs[2].shape] = (graph, inputs, loss, grads)
        torch.cuda.set_rng_state(rng)
        print('CUDA graphs ready, reserved GiB', round(torch.cuda.memory_reserved()/2**30, 2),
              flush=True)

    def step(self, inputs, frozen=False):
        if frozen:
            raise ValueError('Regression only')
        graph, buffers, loss, grads = self.captures[inputs[2].shape]
        for buf, x in zip(buffers, inputs, strict=True):
            if buf.shape != x.shape or buf.dtype != x.dtype:
                raise ValueError("Unexpected graph input")
            buf.copy_(x)
        # Engine.update clears .grad after each step. Replay writes into the
        # same captured gradient addresses, so restore those references first.
        for p, grad in zip(self.gen.parameters(), grads, strict=True):
            p.grad = grad
        graph.replay()
        ok = self.update('g')
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(value)
        return value, ok
