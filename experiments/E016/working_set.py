"""Identical operands in independent device allocations, with a fixed reference."""
from functools import partial
from types import SimpleNamespace

# Target GiB of additional weight copies and activation slots (x, dy, out).
MODES = {'A': (0, 0), 'W2': (2, 0), 'W8': (8, 0), 'W16': (16, 0),
         'X2': (0, 2), 'X8': (0, 8), 'X16': (0, 16), 'M8': (4, 4), 'M16': (8, 8)}


def size(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def clone(t):
    return t.detach().clone().requires_grad_(t.requires_grad)


class WorkingSet:
    def __init__(self, base, tokens, seed, *, path, mode, **kwargs):
        self.block = base.Model(tokens, seed, **kwargs)
        self.mode = mode
        self.weights = self.block.weights
        for key in base.INPUTS:
            setattr(self, key, getattr(self.block, key))
        self.step = 0
        self.ready = False

    def prepare_slots(self, gold):
        import torch
        w, x = MODES[self.mode]
        inputs = (self.x, self.dy)
        self.ws = [self.weights]
        self.xs = [(*inputs, torch.empty_like(gold['out']))]
        for _ in range((w << 30) // size(self.weights)):
            self.ws.append(tuple(clone(t) for t in self.weights))
        for _ in range((x << 30) // size(self.xs[0])):
            self.xs.append((*map(clone, inputs), torch.empty_like(gold['out'])))
        ptrs = [t.data_ptr() for ring in (self.ws, self.xs) for slot in ring for t in slot]
        if len(set(ptrs)) != len(ptrs):
            raise RuntimeError('Overlapping working set')
        if self.xs[0][2].data_ptr() == gold['out'].data_ptr():
            raise RuntimeError('Output aliases reference')
        self.ready = True

    def run(self):
        if not self.ready:  # warmup and arbitration never touch the measurement output slots
            return self.block.run()
        self.block.weights = self.ws[self.step % len(self.ws)]
        self.block.x, self.block.dy, out = self.xs[self.step % len(self.xs)]
        values = self.block.run()
        out.copy_(values['out'].detach())
        values['out'] = out
        self.step += 1
        return values

    def stats(self):
        w, x = len(self.ws), len(self.xs)
        return dict(weight_slots=w, activation_slots=x, weights_visited=min(self.step, w),
                    activations_visited=min(self.step, x), sweeps=self.step // max(w, x),
                    slot_bytes=w * size(self.ws[0]) + x * size(self.xs[0]))


def install(models):
    for base in models.values():
        base.PATHS['residency'] = SimpleNamespace(
            setup=base.setup, LENGTHS=base.LENGTHS, EXTRA_LENGTHS=base.EXTRA_LENGTHS,
            SMOKE_LENGTH=base.SMOKE_LENGTH, Model=partial(WorkingSet, base),
            PARAMETERS=dict(base.PARAMETERS, path=('residency', ('residency',)), mode=('A', tuple(MODES))),
            KEYS=base.KEYS, DW=base.DW, INPUTS=base.INPUTS, FP32=base.FP32)
