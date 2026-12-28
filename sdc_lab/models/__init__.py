"""Model modules must load without torch so --list-models also works off device."""
from . import projection, simplified_dense, simplified_ds3, simplified_qwen3

MODELS = {
    'simplified_dense': simplified_dense,
    'simplified_qwen3': simplified_qwen3,
    'simplified_ds3': simplified_ds3,
}


def resolve(name, params=None):
    if name in MODELS:
        return MODELS[name]
    spec = projection.SPECS[name]
    return spec if params is None else spec.bind(params)
