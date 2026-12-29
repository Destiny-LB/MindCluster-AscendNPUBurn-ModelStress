"""Experiment 8. Replay the same draws on both projection and staged MLA."""
from . import mla_bridge as bridge
from .models._common import rms_norm

MODEL_SCALE = bridge.H ** -.5
GROUPS = 'AF'


def config(x=1., w=1., *, norm=False, variant='gauss', dtype='float16', source='control'):
    # Configs record gains relative to the chosen source, including already scaled model weights.
    return dtype, bridge.H, dict(source=source, variant=variant, norm=norm, x=x, w=w)


CASES = {
    'control': config(),
    'norm': config(norm=True),
    'small_w': config(w=MODEL_SCALE),
    'norm_small_w': config(norm=True, w=MODEL_SCALE),
    'model': config(source='model'),
    'model_unit_w': config(source='model', w=bridge.H ** .5),
    'x_low': config(x=1/16),
    'x4': config(x=4),
    'x16': config(x=16),
    'w_low': config(w=1/16),
    'w4': config(w=4),
    'inv3': config(8, 1/8),
    'inv-3': config(1/8, 8),
    'inv6': config(64, 1/64),
    'inv-6': config(1/64, 64),
    'uniform': config(variant='uniform'),
    'sparse': config(variant='sparse'),
    'tail': config(variant='tail'),
    'positive': config(variant='positive'),
    'alternate': config(variant='alternate'),
    'cast_bf16': config(dtype='bfloat16'),
    'cast_fp32': config(dtype='float32'),
    'model_bf16': config(source='bf16', dtype='bfloat16'),
    'tail_small_w': config(variant='tail', w=MODEL_SCALE),
}


def transform(t, variant, axis):
    import torch
    if variant == 'gauss':
        return t
    if variant == 'positive':
        return t.abs()
    if variant == 'alternate':
        # Alternate on the reduction axis of both operands, so each term is nonnegative.
        signs = t.new_tensor([1., -1.]).repeat(t.shape[axis] // 2)
        return t.abs() * (signs if axis == 1 else signs[:, None])
    v = t.float()
    if variant == 'uniform':
        v = (v / 2**.5).erf() * 3**.5
    elif variant == 'sparse':
        v = v.masked_fill(torch.rand_like(v) < .5, 0.) * 2**.5
    elif variant == 'tail':
        v = v * torch.where(torch.rand_like(v) < .001, 16., 1.) / (1 + .001 * 255)**.5
    else:
        raise ValueError(variant)
    return v.to(t.dtype)


def operands(case, seed, device):
    import torch
    from . import mla_schedule
    precision, _, cfg = CASES[case]
    x, w = mla_schedule.operands(cfg['source'], seed, device)
    if cfg['variant'] in ('sparse', 'tail'):
        torch.npu.manual_seed(60000 + seed)
    x = transform(x, cfg['variant'], 1)
    w = transform(w, cfg['variant'], 0)
    if cfg['norm']:
        x = rms_norm(x, x.dtype)

    def scale(t, gain):
        return (t if gain == 1 else t.float() * gain).to(getattr(torch, precision))

    return scale(x, cfg['x']), scale(w, cfg['w'])


def stats(t):
    v = t.float()
    return dict(rms=v.square().mean().sqrt().item(), peak=v.abs().max().item(),
                zeros=(v == 0).float().mean().item())
