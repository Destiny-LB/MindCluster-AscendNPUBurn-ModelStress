"""Exact comparisons. Use packed int64 only for the model's declared BF16 weight gradients."""


def nonfinite_keys(keys, gold):
    import torch
    finite = torch.stack([gold[k].isfinite().all() for k in keys]).int().cpu().tolist()
    return [k for k, ok in zip(keys, finite) if not ok]


def dtype_name(model, key):
    if getattr(model, 'dtype', ''):
        return model.dtype
    return 'float32' if key in getattr(model, 'FP32', ()) else 'bfloat16'


def differences(model, gold, values):
    import torch
    if gold.keys() != set(model.KEYS) or values.keys() != gold.keys():
        raise RuntimeError('Unexpected checkpoint set')
    diffs = []
    for key in model.KEYS:
        a, b = gold[key], values[key]
        dtype = getattr(torch, dtype_name(model, key))
        if a.shape != b.shape or a.dtype != dtype or b.dtype != dtype:
            raise RuntimeError('Unexpected shape/dtype at ' + key)
        if key in model.DW and dtype == torch.bfloat16:
            # Odd Dense widths can end midway through a four-BF16 pack.
            # Keep original tensors intact for reporting logical coordinates.
            if a.size(-1) % 4:
                a, b = a.contiguous().view(-1), b.contiguous().view(-1)
            packed = torch.int64 if a.numel() % 4 == 0 else torch.int16
            a, b = a.contiguous().view(packed), b.contiguous().view(packed)
        diffs.append((a != b).any())
    flags = torch.stack(diffs).int().cpu().tolist()
    return [key for key, hit in zip(model.KEYS, flags) if hit]


def mismatch_details(model, key, ref, got):
    import torch
    a, b = ref.reshape(-1), got.reshape(-1)
    raw_type, width = (torch.int32, 8) if ref.dtype == torch.float32 else (torch.int16, 4)
    bitmask = (1 << (8 * ref.element_size())) - 1
    packed = key in model.DW and ref.dtype == torch.bfloat16
    first = None
    count = 0
    bad = 0
    # Only transfer bounded chunks after a mismatch. Never dump entire weights.
    for i in range(0, a.numel(), 2**22):
        x, y = a[i:i+2**22].cpu(), b[i:i+2**22].cpu()
        mask = (x.view(torch.int16) != y.view(torch.int16)) if packed else (x != y)
        n = int(mask.sum())
        count += n
        bad += int((~y.isfinite()).sum())
        if n and first is None:
            j = int(mask.int().argmax())
            offset = i + j
            index = []
            for size in reversed(ref.shape):
                offset, r = divmod(offset, size)
                index.insert(0, r)
            g = int(x.view(raw_type)[j]) & bitmask
            v = int(y.view(raw_type)[j]) & bitmask
            first = dict(index=index, expected=str(x[j].item()), actual=str(y[j].item()),
                         expected_hex=f'{g:0{width}x}', actual_hex=f'{v:0{width}x}',
                         xor=f'{g ^ v:0{width}x}')
    return dict(key=key, dtype=str(ref.dtype), count=count, nonfinite=bad, first=first)
