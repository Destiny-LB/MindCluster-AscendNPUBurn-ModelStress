"""Training models. Listing plans and comparing reports require only the standard library."""
from .training import DENSE, HYBRID, MLA, SCOPES, TrainingSpec

MODELS = {
    'dense': TrainingSpec('dense', DENSE),
    'mla_moe': TrainingSpec('mla_moe', MLA),
    'hybrid_moe': TrainingSpec('hybrid_moe', HYBRID),
}
