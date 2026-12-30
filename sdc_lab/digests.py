"""Asynchronous, per-case SHA-256 of immutable inputs and the accepted reference."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time


def _version(path):
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            key, _, value = line.partition('=')
            if key.strip().lower() == 'version' and value.strip():
                return value.strip()
    except (OSError, UnicodeError):
        pass
    return None


def runtime_versions():
    home = Path(os.environ.get('ASCEND_HOME_PATH') or '/usr/local/Ascend/cann')
    driver = Path(os.environ.get('ASCEND_DRIVER_HOME') or '/usr/local/Ascend/driver')
    cann = _version(home / 'aarch64-linux/ascend_toolkit_install.info')
    if not cann:
        cann = _version(home / 'x86_64-linux/ascend_toolkit_install.info')
    if not cann and home.resolve().name.startswith('cann-'):
        cann = home.resolve().name[5:]
    return dict(cann=cann, driver=_version(driver / 'version.info'))


def model_signature():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).with_name('models').glob('*.py')):
        h.update(path.name.encode() + b'\0' + path.read_text(encoding='utf-8').encode())
    return h.hexdigest()


def inputs(spec, model):
    if len(model.weights) != len(spec.DW):
        raise ValueError('Missing model weights')
    data = {key: getattr(model, key) for key in spec.INPUTS}
    data.update({'weight.' + key[1:]: w for key, w in zip(spec.DW, model.weights)})
    return data


def fingerprint(tensor):
    import torch
    # Cross entropy is a scalar. Flatten before reinterpreting element widths.
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    h = hashlib.sha256()
    for chunk in raw.split(16 * 1024**2):
        h.update(chunk.cpu().numpy())
    return dict(dtype=str(tensor.dtype), shape=list(tensor.shape), sha256=h.hexdigest())


_thread = threading.local()


def _bind(device):
    import torch
    torch.npu.set_device(device)
    _thread.stream = torch.npu.Stream()


def _collect(item):
    import torch
    group, key, tensor = item
    with torch.npu.stream(_thread.stream):
        return group, key, fingerprint(tensor)


class DigestWriter:
    """Only one case may be in flight. Never mutate the report from a worker."""

    def __init__(self, report):
        self.report = report
        self.pending = None
        self.pool = ThreadPoolExecutor(4, initializer=_bind, initargs=(report.args.device,))
        self.manager = ThreadPoolExecutor(1)
        self.stats = dict(algorithm='sha256', workers=4, cases=0, collection_s=0., wait_s=0.,
                          models_sha256=model_signature(), **runtime_versions())
        report.info['digests'] = self.stats

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # Drain the submitter before shutting down its workers, including on Ctrl-C.
        try:
            self.manager.shutdown(wait=True)
        finally:
            self.pool.shutdown(wait=True)

    def start(self, spec, model, gold, pair, context):
        import torch
        if self.pending is not None:
            raise RuntimeError('Previous digest still pending')
        if set(gold) != set(spec.KEYS):
            raise ValueError('Incomplete reference')
        # The workers use independent streams. Complete all producers first.
        torch.npu.synchronize()
        row = dict(context, run_id=self.report.info['run_id'], pair=pair, inputs={}, outputs={})
        self.pending = self.manager.submit(self._write, row, inputs(spec, model), gold)

    def _write(self, row, feeds, gold):
        start = time.monotonic()
        items = [('inputs', key, t) for key, t in feeds.items()]
        items.extend(('outputs', key, t) for key, t in gold.items())
        items.sort(key=lambda item: -item[2].numel())
        for group, key, value in self.pool.map(_collect, items):
            row[group][key] = value
        with (self.report.dir / 'digests.jsonl').open('a', encoding='utf-8') as fp:
            print(json.dumps(row, sort_keys=True), file=fp)
        return time.monotonic() - start

    def finish(self):
        if self.pending is not None:
            start = time.monotonic()
            self.stats['collection_s'] += self.pending.result()
            self.stats['wait_s'] += time.monotonic() - start
            self.stats['cases'] += 1
            self.pending = None
