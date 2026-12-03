"""Dataset adapters and a tiny bundled multi-speaker sample."""

from .librimix import LibriMixSample, discover_librimix, list_sample_pairs

__all__ = [
    "LibriMixSample",
    "discover_librimix",
    "list_sample_pairs",
    "generate_librimix",     # programmatic API
    "discover_mixtures",     # find generated mixtures
]

from .librimix_generator import generate as generate_librimix
from .librimix_generator import discover as discover_mixtures