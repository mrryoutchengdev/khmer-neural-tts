"""Khmer Neural TTS package (built from scratch)."""

from .text_norm import int_to_khmer, normalize_khmer_text
from .g2p import KhmerG2P, get_base_phoneme_inventory
from .tokenizer import PhonemeTokenizer

__all__ = [
    "int_to_khmer",
    "normalize_khmer_text",
    "KhmerG2P",
    "get_base_phoneme_inventory",
    "PhonemeTokenizer",
]
