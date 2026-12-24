"""Model modules must load without torch so --list-models also works off device."""
from . import simplified_dense, simplified_ds3, simplified_qwen3

MODELS = {
    'simplified_dense': simplified_dense,
    'simplified_qwen3': simplified_qwen3,
    'simplified_ds3': simplified_ds3,
}
