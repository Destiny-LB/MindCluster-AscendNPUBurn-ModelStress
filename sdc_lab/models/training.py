"""Fixed-weight language-model workloads. Metadata and plans never require torch."""
from copy import copy
from dataclasses import dataclass

from . import _attention, _mla
from ._common import Checkpoints, init_npu, rms_norm
from ._moe import experts, init_moe


@dataclass(frozen=True)
class Geometry:
    hidden: int = 2048
    vocab: int = 32768
    heads: int = 16
    dim: int = 256
    kv_heads: int = 4
    rotary: int = 64
    q_rank: int = 1536
    kv_rank: int = 512
    value: int = 128
    chunk: int = 64
    keep: int = 2


DENSE = Geometry()
MLA = Geometry(dim=192)
HYBRID = Geometry(dim=64)

# Each tuple describes a sequence of independently parameterized blocks.
LAYOUTS = {'dense': ('gqa',), 'mla_moe': ('mla',), 'hybrid_moe': ('linear', 'sparse')}
SCOPES = ('full', 'core')
DENSE_PARAMS = {'ffn_width': (6144, (4096, 6144, 8192))}
MOE_PARAMS = {'experts': (64, (32, 64)), 'expert_width': (512, (512, 1024)), 'topk': (4, (2, 4, 8))}


def core_seeds(seed):
    return {'x_seed': seed ^ 1, 'dy_seed': seed ^ 2}


def weight_shapes(kind, p, params):
    """Order is shared by initialization, gradient naming and offline digests."""
    h, d = p.hidden, p.heads * p.dim
    if kind == 'gqa':
        width = params['ffn_width']
        kv = p.kv_heads * p.dim
        return dict(qgate=(h, 2*d), k=(h, kv), v=(h, kv), o=(d, h),
                    gateup=(h, 2*width), down=(width, h))
    if kind == 'mla':
        weights = dict(qa=(h, p.q_rank), qb=(p.q_rank, d),
                       kva=(h, p.kv_rank + p.rotary),
                       kvb=(p.kv_rank, p.heads * (p.dim - p.rotary + p.value)),
                       o=(p.heads * p.value, h))
    else:
        weights = dict(qkv=(h, 3*d), o=(d, h))
    e, width = params['experts'], params['expert_width']
    weights.update({'r': (h, e), '1': (e, h, 2*width), '2': (e, width, h),
                    's1': (h, 2*width), 's2': (width, h)})
    return weights


class Block:
    """Names are local to a block until the run result is assembled."""
    def __init__(self, kind, prefix):
        self.kind, self.prefix = kind, prefix
        self.bias_key = 'bias_' + (prefix.rstrip('.') or kind)
        self.forward = 'Q K V proj residual out'.split()
        self.backward = ('d_norm1_input_fp32 d_norm1_input d_norm1 d_Q d_K d_V '
                         'd_norm2_input d_norm2').split()
        self.fp32 = ['d_norm1_input_fp32']
        if kind == 'mla':
            self.forward.extend(['q_latent', 'kv_latent'])
            self.backward.extend(['d_q_latent', 'd_kv_latent'])
        else:
            self.forward.append('attn')
            self.backward.append('d_attn')
        if kind == 'linear':
            self.forward.extend(['state', 'normalizer'])
            self.backward.append('d_state')
            self.fp32.extend(['state', 'normalizer', 'd_state'])
        if kind == 'sparse':
            self.forward.append('selected')
            self.fp32.append('selected')
        if kind == 'gqa':
            self.forward.extend(['gated', 'gateup', 'act'])
            self.backward.append('d_gateup')
        else:
            self.forward.extend('router router_scores ids prob gmm1 swiglu expert combine shared'.split())
            self.backward.extend('d_router d_prob d_gmm1 d_swiglu d_expert d_shared_gate'.split())
            self.fp32.append('router_scores')


class TrainingSpec:
    """Geometry, input parameters and checkpoints for a fixed-weight language model."""
    LENGTHS = (512, 1024, 2048, 4096)
    DEFAULT_LENGTH = 2048
    SMOKE_LENGTH = 512
    SEEDS = (35017, 35041)
    SMOKE_SEED = 35003

    def __init__(self, name, shape, scope='full', layers=None):
        self.name, self.shape = name, shape
        self.PARAMETERS = DENSE_PARAMS if name == 'dense' else MOE_PARAMS
        self.runtime = None
        self._configure(scope, layers)

    def configured(self, scope, layers=None):
        if scope == self.scope and (layers is None or layers == len(self.blocks)):
            return self
        spec = copy(self)
        spec._configure(scope, layers)
        return spec

    def _configure(self, scope, layers):
        self.scope = scope
        name, shape = self.name, self.shape
        if scope not in SCOPES:
            raise ValueError('Unknown training scope')
        params = {key: default for key, (default, _) in self.PARAMETERS.items()}
        layout = LAYOUTS[name]
        if layers is None:
            layers = len(layout)
        if type(layers) is not int or layers < 1 or layers % len(layout):
            raise ValueError('Layer count must be a positive multiple of %d' % len(layout))
        self.blocks = []
        for i in range(layers):
            kind = layout[i % len(layout)]
            prefix = kind + '.' if len(layout) > 1 else ''
            if layers > len(layout):
                prefix = 'layer%d.' % (i + 1) + prefix
            self.blocks.append(Block(kind, prefix))
        full = scope == 'full'
        self.FWD = ['embed'] if full else []
        self.BWD = ['dx', 'dout', 'dlogits'] if full else ['dx']
        self.DW = []
        self.FP32 = ['loss'] if full else []
        self.INPUTS = ['token_ids', 'labels', 'mask'] if full else ['x', 'dy', 'mask']
        if name != 'hybrid_moe':
            self.INPUTS.extend(['cos', 'sin'])
        for block in self.blocks:
            self.FWD.extend(block.prefix + k for k in block.forward)
            self.BWD.extend(block.prefix + k for k in block.backward)
            self.FP32.extend(block.prefix + k for k in block.fp32)
            self.DW.extend('dW' + block.prefix + k for k in weight_shapes(block.kind, shape, params))
            if block.kind != 'gqa':
                self.INPUTS.append(block.bias_key)
        if full:
            self.FWD.extend(['final', 'logits', 'loss'])
            self.DW.extend(['dWemb', 'dWlm', 'dWnorm'])
        self.KEYS = self.FWD + self.BWD + self.DW

    def describe(self):
        dims = ['hidden', 'heads', 'dim']
        if self.scope == 'full':
            dims.append('vocab')
        dims.extend({'dense': ('kv_heads', 'rotary'), 'mla_moe': ('q_rank', 'kv_rank', 'rotary', 'value'),
                     'hybrid_moe': ('chunk', 'keep')}[self.name])
        return dict(attention=['gated_gqa' if b.kind == 'gqa' else b.kind for b in self.blocks],
                    scope=self.scope, layers=len(self.blocks),
                    objective='next_token' if self.scope == 'full' else 'upstream_gradient',
                    precision='bf16', fixed_weights=True,
                    ffn='dense' if self.name == 'dense' else 'routed_and_shared',
                    geometry={k: getattr(self.shape, k) for k in dims},
                    checkpoints=len(self.KEYS), fp32=self.FP32)

    def setup(self, index):
        self.runtime = None
        if self.name == 'dense':
            _, tn, device, dtype, env = init_npu(index, ['npu_fusion_attention'])
            gmm = None
        else:
            _, tn, device, dtype, gmm, env = init_moe(index, fused_attention=self.name == 'mla_moe')
        if not env['missing_ops']:
            self.runtime = Runtime(device, dtype, tn, gmm)
        return env

    def build(self, tokens, seed, *, x=None, dy=None, x_seed=None, dy_seed=None, **params):
        if self.runtime is None:
            raise RuntimeError('Training model requires successful NPU setup')
        return LanguageModel(self, self.runtime, tokens, seed, params,
                             x=x, dy=dy, x_seed=x_seed, dy_seed=dy_seed)


@dataclass(frozen=True)
class Runtime:
    device: str
    dtype: object
    tn: object
    gmm: object = None


def core_input(key, value, seed, shape, runtime):
    """Own a fixed tensor so the caller cannot change the reference between steps."""
    import torch
    if value is None:
        value = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    if not isinstance(value, torch.Tensor) or value.shape != shape or not value.is_floating_point():
        raise ValueError('%s must be a floating-point tensor of shape %s' % (key, shape))
    data = value.detach().to(dtype=runtime.dtype, copy=True).contiguous()
    if not data.is_meta and not data.isfinite().all().item():
        raise ValueError('Non-finite core input after conversion: ' + key)
    return data.to(runtime.device)


class LanguageModel:
    """One reproducible group. Only inputs and weights persist across calls to run()."""
    def __init__(self, spec, runtime, tokens, seed, params, *, x=None, dy=None, x_seed=None, dy_seed=None):
        import torch
        self.spec, self.runtime, self.params = spec, runtime, params
        device, dtype, p = runtime.device, runtime.dtype, spec.shape
        hybrid = spec.name == 'hybrid_moe'
        if hybrid and (tokens % p.chunk or tokens // p.chunk <= p.keep + 1):
            raise ValueError('Hybrid needs whole chunks and a nontrivial history selection')
        gen = torch.Generator().manual_seed(seed)
        # Reserve the same RNG draw in both scopes so all layer weights and biases match.
        sequence = torch.randint(0, p.vocab, (tokens + 1,), generator=gen)
        if spec.scope == 'full':
            if any(v is not None for v in (x, dy, x_seed, dy_seed)):
                raise ValueError('Explicit activations and upstream gradients require core scope')
            sequence[2] = sequence[0]  # exercise accumulation into a repeated embedding row
            self.token_ids = sequence[:-1].to(device)
            self.labels = sequence[1:].to(device)
        else:
            if (x is not None and x_seed is not None) or (dy is not None and dy_seed is not None):
                raise ValueError('Specify either a tensor or a seed for each core input')
            shape = (tokens, p.hidden)
            defaults = core_seeds(seed)
            self.x = core_input('x', x, defaults['x_seed'] if x_seed is None else x_seed, shape, runtime)
            self.x.requires_grad_()
            self.dy = core_input('dy', dy, defaults['dy_seed'] if dy_seed is None else dy_seed, shape, runtime)
        size = p.chunk if hybrid else tokens
        self.mask = torch.ones(size, size, dtype=torch.bool).triu(1).to(device)
        if not hybrid:
            angles = torch.arange(tokens).float()[:, None] * (
                10000. ** (-torch.arange(0, p.rotary, 2).float() / p.rotary))
            if spec.name == 'dense':
                angles = torch.cat((angles, angles), -1)
            self.cos, self.sin = angles.cos().to(device, dtype), angles.sin().to(device, dtype)

        def weight(*shape):
            data = torch.randn(*shape, generator=gen) * .02
            return data.to(dtype).to(device).requires_grad_()

        self.layers = []
        for block in spec.blocks:
            shapes = weight_shapes(block.kind, p, params)
            self.layers.append({k: weight(*shape) for k, shape in shapes.items()})
            if block.kind != 'gqa':
                bias = torch.randn(params['experts'], generator=gen) * .01
                setattr(self, block.bias_key, bias.to(device))
        self.weights = tuple(v for layer in self.layers for v in layer.values())
        if spec.scope == 'full':
            self.emb = weight(p.vocab, p.hidden)
            self.lm = weight(p.vocab, p.hidden)
            self.norm = torch.ones(p.hidden, device=device, dtype=dtype, requires_grad=True)
            self.weights += (self.emb, self.lm, self.norm)

    def _block(self, x, block, w, capture):
        import torch
        rt, p = self.runtime, self.spec.shape
        u = capture.norm1(x, rt.dtype)
        if block.kind == 'gqa':
            proj = _attention.gated_gqa(u, w, capture, p, self.cos, self.sin, self.mask, rt.tn)
        elif block.kind == 'mla':
            proj = _mla.attention(u, w, capture, p.heads, self.cos, self.sin, self.mask, rt.tn)
        else:
            proj = _attention.chunk_attention(block.kind, u, w, capture, p, self.mask)
        h = capture('residual', x + proj)
        u = capture.norm2(h, rt.dtype)
        if block.kind == 'gqa':
            gate, up = capture('gateup', u @ w['gateup']).chunk(2, -1)
            y = capture('act', torch.nn.functional.silu(gate) * up) @ w['down']
        else:
            bias = getattr(self, block.bias_key)
            y = experts(u, w, capture, bias, self.params['topk'], rt.tn, rt.gmm)
        return capture('out', h + y)

    def run(self):
        import torch
        from torch.nn import functional as F
        full = self.spec.scope == 'full'
        x = F.embedding(self.token_ids, self.emb) if full else self.x
        out = x
        captures = []
        for block, weights in zip(self.spec.blocks, self.layers):
            capture = Checkpoints(block.forward, block.backward)
            out = self._block(out, block, weights, capture)
            captures.append((block.prefix, capture))
        if full:
            final = rms_norm(out, self.runtime.dtype) * self.norm
            logits = F.linear(final, self.lm)
            loss = F.cross_entropy(logits.float(), self.labels)
            dx, dout, dlogits, *dw = torch.autograd.grad(loss, (x, out, logits) + self.weights)
            result = dict(embed=x.detach(), final=final.detach(), logits=logits.detach(),
                          loss=loss.detach(), dx=dx, dout=dout, dlogits=dlogits)
        else:
            dx, *dw = torch.autograd.grad(out, (x,) + self.weights, grad_outputs=self.dy)
            result = dict(dx=dx)
        for prefix, capture in captures:
            result.update((prefix + k, v) for k, v in capture.values.items())
        result.update(zip(self.spec.DW, dw))
        if result.keys() != set(self.spec.KEYS):
            raise RuntimeError('Unexpected training checkpoints: %s' % (set(self.spec.KEYS) ^ result.keys()))
        return result
