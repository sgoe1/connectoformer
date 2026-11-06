"""Connectoformer: predicting synaptic connectivity from neuron morphology.

Each SWC skeleton is tokenized into a breadth-first sequence of branch
segments, encoded independently by a bidirectional Transformer, and pairs of
neurons are scored by a hybrid of pooled (whole-neuron) and cross-attention
(branch-to-branch) compatibility.
"""

from .config import MorphoEncoderConfig
from .model import MorphologyTransformer

__version__ = "1.0.0"

__all__ = [
    "MorphoEncoderConfig",
    "MorphologyTransformer",
]
