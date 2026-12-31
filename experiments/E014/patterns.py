"""One-time changes to model inputs, never to observations or comparison rules."""
PATTERNS = ('normal', 'sign', 'sparse', 'mixed')


def transform(x, pattern):
    if pattern == 'normal':
        return x
    import torch
    if pattern not in PATTERNS or x.ndim != 2 or x.shape[1] % 16:
        raise ValueError('Unsupported input pattern or width')
    # Construct outside the timed loop. Preserve signs and dtype, including BF16.
    v = x.detach().cpu().float()
    signs = (v >= 0).float().mul_(2).sub_(1)
    if pattern != 'sign':
        # Rotate the high-amplitude lane with the row, so every column is exercised.
        # Each 16-element group retains RMS 1 (before dtype conversion).
        low = 0. if pattern == 'sparse' else .125
        high = (16 - 15 * low**2)**.5
        gains = torch.full((16, 16), low)
        gains.fill_diagonal_(high)
        signs.view(-1, 16, x.shape[1] // 16, 16).mul_(gains[:, None, :])
    return signs.to(x)


def install(models):
    def register(spec, path):
        target = 'dy' if path.startswith('gmm_') else 'x'
        options = PATTERNS[:3] if target == 'dy' else PATTERNS
        spec.PARAMETERS = dict(spec.PARAMETERS, pattern=('normal', options))

        class PatternModel(spec.Model):
            def __init__(self, *args, pattern, **kwargs):
                super().__init__(*args, **kwargs)
                # Qwen's window differentiates with self.dy, not the parent Block's dy.
                setattr(self, target, transform(getattr(self, target), pattern))

        spec.Model = PatternModel

    for model in models.values():
        for path, spec in model.PATHS.items():
            register(spec, path)
