"""Model modules must load without torch so --list-models also works off device."""
from . import simplified_dense, simplified_ds3, simplified_qwen3
from .training import DENSE, HYBRID, MLA, TrainingSpec

TRAINING_MODELS = {
    'dense': TrainingSpec('dense', DENSE),
    'mla_moe': TrainingSpec('mla_moe', MLA),
    'hybrid_moe': TrainingSpec('hybrid_moe', HYBRID),
}
BLOCK_MODELS = {
    'simplified_dense': simplified_dense,
    'simplified_qwen3': simplified_qwen3,
    'simplified_ds3': simplified_ds3,
}
MODELS = {**TRAINING_MODELS, **BLOCK_MODELS}
