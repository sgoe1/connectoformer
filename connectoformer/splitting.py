"""Neuron super-class assignments for the inductive ``superclass`` split.

Train on optic-lobe neurons, validate on visual projection/centrifugal
neurons, test on central-brain and peripheral neurons.
"""

# Super class assignments for inductive split (superclass mode)
SUPERCLASS_SPLIT = {
    "train": ["optic"],  # Visual processing in optic lobe
    "val": ["visual_projection", "visual_centrifugal"],  # Bridge to central
    "test": ["central", "sensory", "ascending", "descending", "motor", "endocrine"],
}
