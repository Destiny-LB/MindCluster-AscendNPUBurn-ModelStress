"""Model modules must load without torch so --list-models also works off device."""
from . import simplified_ds3, simplified_qwen3

MODELS = {
    'simplified_qwen3': simplified_qwen3,
    'simplified_ds3': simplified_ds3,
}
