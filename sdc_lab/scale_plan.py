"""Experiment 12 design. FLOPs count the selected product only (multiply + add)."""
from statistics import median

ANCHOR = ('MLA', 8192, 12288)
SHAPES = {
    'MLA': [(8192, 12288), (4096, 12288), (2048, 12288), (8192, 8192), (8192, 4096)],
    'Dense': [(1152, 4096), (1024, 8192), (2048, 4096), (4096, 2048)],
    'FFN': [(1536, 3072), (1024, 8192), (2048, 4096), (4096, 2048)],
    'Attention': [(1024, 4096), (2048, 2048), (4096, 2048)],
    'MoE': [(3456, 2048), (1024, 4096), (2048, 4096), (4096, 2048)],
}
STAGE = dict(MLA='kv', Dense='qkv', FFN='gate_up', Attention='qk', MoE='gmm')


def cases(reverse):
    order = [(m, t, h, profile) for m, shapes in SHAPES.items()
             for t, h in shapes for profile in (('stress', 'model') if (t, h) == shapes[0] else ('stress',))]
    return order[::-1] if reverse else order


def geometry(model, t, h, cpu, available=None):
    if cpu:
        t, h = (8 if t <= 2048 else 16), (32 if h <= 4096 else 64)
    head = 8 if cpu else 128
    # Concatenated token counts for grouped products. Attention has one product per head.
    m, k, n, groups = {
        'MLA': (t, h, 576, 1), 'Dense': (t, h, 3*h, 1),
        'FFN': (t, h, 4*h, 1), 'Attention': (t, head, t, h//head),
        'MoE': (2*t, h, 2*h, 1),
    }[model]
    # Remaining space after the measured working set. MoE retains permuted tokens too.
    size = 2*m*n*groups + (4*t*h if model == 'MoE' else 0)
    cap = 128
    while available is not None and cap * size > available:
        cap //= 2
        if cap < 8:
            break
    if cap < 8:
        raise ValueError('Insufficient burst budget')
    return dict(t=t, h=h, head=head, m=m, k=k, n=n, products=groups, flops=2*m*k*n*groups,
                stage=STAGE[model], cap=cap)


def nearest(ratio, cap):
    return max(4, min(cap, 4*round(ratio/4)))


def plan(geo, samples, target_ms, steps, reverse):
    cap = geo['cap']
    # Align only the variable-width schedules to their nearest whole window.
    jobs = [('A', 1), ('B', min(64, cap))]
    jobs += [('C'+str(w), w) for w in (8, 16, 32, 64) if w <= cap and (w >= 16 or cap < 16)]
    if cap >= 64:
        jobs += [('sync16', 64), ('gap16', 64)]
    anchor = geometry(*ANCHOR, geo['head'] == 8)
    jobs += [('work', nearest(64*anchor['flops']/geo['flops'], cap)),
             ('time', nearest(target_ms*min(16, cap)/median(samples), cap))]
    return [(name, w, max(1, round(steps/w))*w) for name, w in (jobs[::-1] if reverse else jobs)]
