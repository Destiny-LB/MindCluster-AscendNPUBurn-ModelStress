"""Model modules must load without torch so --list-models also works off device."""
from . import simplified_dense, simplified_ds, simplified_qwen

MODELS = {
    'simplified_dense': simplified_dense,
    'simplified_qwen': simplified_qwen,
    'simplified_ds': simplified_ds,
}
