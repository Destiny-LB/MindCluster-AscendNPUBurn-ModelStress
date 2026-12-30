"""Fixed-weight language-model workloads. Metadata and plans never require torch."""
from dataclasses import dataclass

from . import _attention, _mla
from ._common import Checkpoints, init_npu, rms_norm
from ._moe import init_moe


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
DENSE_PARAMS = {'ffn_width': (6144, (4096, 6144, 8192))}
MOE_PARAMS = {'experts': (64, (32, 64)), 'expert_width': (512, (512, 1024)), 'topk': (4, (2, 4, 8))}
EXPERT_WEIGHTS = ('r', '1', '2', 's1', 's2')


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
    weights.update(zip(EXPERT_WEIGHTS, ((h, e), (e, h, 2*width), (e, width, h),
                                        (h, 2*width), (width, h))))
    return weights


class Block:
    """Names are local to a block until the run result is assembled."""
    def __init__(self, kind, prefix):
        self.kind, self.prefix = kind, prefix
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
    """The same contract as a replay model, with a complete loss and no optimizer."""
    LENGTHS = (2048,)
    EXTRA_LENGTHS = (512, 1024, 4096)
    SMOKE_LENGTH = 512
    SEEDS = (35017, 35041)
    SMOKE_SEED = 35003

    def __init__(self, name, shape):
        self.name, self.shape = name, shape
        self.PARAMETERS = DENSE_PARAMS if name == 'dense' else MOE_PARAMS
        params = {key: default for key, (default, _) in self.PARAMETERS.items()}
        kinds = LAYOUTS[name]
        self.blocks = [Block(k, k + '.' if len(kinds) > 1 else '') for k in kinds]
        self.FWD = ['embed']
        self.BWD = ['dx', 'dout', 'dlogits']
        self.DW = []
        self.FP32 = ['loss']
        self.INPUTS = ['token_ids', 'labels', 'mask']
        if name != 'hybrid_moe':
            self.INPUTS.extend(['cos', 'sin'])
        for block in self.blocks:
            self.FWD.extend(block.prefix + k for k in block.forward)
            self.BWD.extend(block.prefix + k for k in block.backward)
            self.FP32.extend(block.prefix + k for k in block.fp32)
            self.DW.extend('dW' + block.prefix + k for k in weight_shapes(block.kind, shape, params))
            if block.kind != 'gqa':
                self.INPUTS.append('bias_' + block.kind)
        self.FWD.extend(['final', 'logits', 'loss'])
        self.DW.extend(['dWemb', 'dWlm', 'dWnorm'])
        self.KEYS = self.FWD + self.BWD + self.DW
        self.runtime = None

    def describe(self):
        dims = ['hidden', 'vocab', 'heads', 'dim']
        dims.extend({'dense': ('kv_heads', 'rotary'), 'mla_moe': ('q_rank', 'kv_rank', 'rotary', 'value'),
                     'hybrid_moe': ('chunk', 'keep')}[self.name])
        return dict(attention=['gated_gqa' if b.kind == 'gqa' else b.kind for b in self.blocks],
                    objective='next_token', precision='bf16', fixed_weights=True,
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

    def Model(self, tokens, seed, **params):
        if self.runtime is None:
            raise RuntimeError('Training model requires successful NPU setup')
        return LanguageModel(self, self.runtime, tokens, seed, params)


@dataclass(frozen=True)
class Runtime:
    device: str
    dtype: object
    tn: object
    gmm: object = None


class LanguageModel:
    """One reproducible group. Only inputs and weights persist across calls to run()."""
    def __init__(self, spec, runtime, tokens, seed, params):
        import torch
        self.spec, self.runtime, self.params = spec, runtime, params
        device, dtype, p = runtime.device, runtime.dtype, spec.shape
        hybrid = spec.name == 'hybrid_moe'
        if hybrid and (tokens % p.chunk or tokens // p.chunk <= p.keep + 1):
            raise ValueError('Hybrid needs whole chunks and a nontrivial history selection')
        gen = torch.Generator().manual_seed(seed)
        sequence = torch.randint(0, p.vocab, (tokens + 1,), generator=gen)
        sequence[2] = sequence[0]  # exercise accumulation into a repeated embedding row
        self.token_ids = sequence[:-1].to(device)
        self.labels = sequence[1:].to(device)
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
                setattr(self, 'bias_' + block.kind, bias.to(device))
        self.emb = weight(p.vocab, p.hidden)
        self.lm = weight(p.vocab, p.hidden)
        self.norm = torch.ones(p.hidden, device=device, dtype=dtype, requires_grad=True)
        self.weights = tuple(v for layer in self.layers for v in layer.values()) + (self.emb, self.lm, self.norm)

    def _block(self, x, block, w, capture):
        import torch
        rt, p = self.runtime, self.spec.shape
        u = capture.norm1(x, rt.dtype)
        if block.kind == 'gqa':
            proj = _attention.gated_gqa(u, w, capture, p, self.cos, self.sin, self.mask, rt.tn)
        elif block.kind == 'mla':
            proj = _mla.attention(u, [w[k] for k in ('qa', 'qb', 'kva', 'kvb', 'o')],
                                  capture, p.heads, self.cos, self.sin, self.mask, rt.tn)
        else:
            proj = _attention.chunk_attention(block.kind, u, w, capture, p, self.mask)
        h = capture('residual', x + proj)
        u = capture.norm2(h, rt.dtype)
        if block.kind == 'gqa':
            gate, up = capture('gateup', u @ w['gateup']).chunk(2, -1)
            y = capture('act', torch.nn.functional.silu(gate) * up) @ w['down']
        else:
            bias = getattr(self, 'bias_' + block.kind)
            y = _mla.experts(u, [w[k] for k in EXPERT_WEIGHTS], capture, bias,
                             self.params['topk'], rt.tn, rt.gmm)
        return capture('out', h + y)

    def run(self):
        import torch
        from torch.nn import functional as F
        embed = F.embedding(self.token_ids, self.emb)
        out = embed
        captures = []
        for block, weights in zip(self.spec.blocks, self.layers):
            capture = Checkpoints(block.forward, block.backward)
            out = self._block(out, block, weights, capture)
            captures.append((block.prefix, capture))
        final = rms_norm(out, self.runtime.dtype) * self.norm
        logits = F.linear(final, self.lm)
        loss = F.cross_entropy(logits.float(), self.labels)
        dx, dout, dlogits, *dw = torch.autograd.grad(loss, (embed, out, logits) + self.weights)
        result = dict(embed=embed.detach(), final=final.detach(), logits=logits.detach(),
                      loss=loss.detach(), dx=dx, dout=dout, dlogits=dlogits)
        for prefix, capture in captures:
            result.update((prefix + k, v) for k, v in capture.values.items())
        result.update(zip(self.spec.DW, dw))
        if result.keys() != set(self.spec.KEYS):
            raise RuntimeError('Unexpected training checkpoints: %s' % (set(self.spec.KEYS) ^ result.keys()))
        return result
