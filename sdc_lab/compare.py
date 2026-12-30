"""Exact comparisons. Use packed int64 only for the model's declared 16-bit weight gradients."""


def nonfinite_keys(keys, gold):
    import torch
    finite = torch.stack([gold[k].isfinite().all() for k in keys]).int().cpu().tolist()
    return [k for k, ok in zip(keys, finite) if not ok]


def _flags(model, gold, values):
    import torch
    if gold.keys() != set(model.KEYS) or values.keys() != gold.keys():
        raise RuntimeError('Unexpected checkpoint set')
    fp32 = getattr(model, 'FP32', ())
    common_dtype = model.output_dtype(gold) if hasattr(model, 'output_dtype') else torch.bfloat16
    diffs = []
    for key in model.KEYS:
        a, b = gold[key], values[key]
        dtype = torch.float32 if key in fp32 else common_dtype
        if a.shape != b.shape or a.dtype != dtype or b.dtype != dtype:
            raise RuntimeError('Unexpected shape/dtype at ' + key)
        if key in model.DW and dtype in (torch.bfloat16, torch.float16):
            # Odd Dense widths can end midway through a four-BF16 pack.
            # Keep original tensors intact for reporting logical coordinates.
            if a.size(-1) % 4:
                a, b = a.contiguous().view(-1), b.contiguous().view(-1)
            packed = torch.int64 if a.numel() % 4 == 0 else torch.int16
            a, b = a.contiguous().view(packed), b.contiguous().view(packed)
        diffs.append((a != b).any())
    return diffs


def differences(model, gold, values):
    import torch
    flags = torch.stack(_flags(model, gold, values)).int().cpu().tolist()
    return [key for key, hit in zip(model.KEYS, flags) if hit]


def window_differences(model, gold, rows):
    """Check every observation and read all flags with one host transfer."""
    import torch
    flags = [flag for row in rows for flag in _flags(model, gold, row)]
    matrix = torch.stack(flags).reshape(len(rows), -1).int().cpu().tolist()
    return [[k for k, hit in zip(model.KEYS, bits) if hit] for bits in matrix]


def mismatch_details(model, key, ref, got):
    import torch
    a, b = ref.reshape(-1), got.reshape(-1)
    raw_type, width = (torch.int32, 8) if ref.dtype == torch.float32 else (torch.int16, 4)
    bitmask = (1 << (8 * ref.element_size())) - 1
    packed = key in model.DW and ref.dtype in (torch.bfloat16, torch.float16)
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
