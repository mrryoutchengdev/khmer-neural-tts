"""Phoneme tokenizer and vocabulary serialization for Khmer Neural TTS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

from .g2p import get_base_phoneme_inventory


class PhonemeTokenizer:
    def __init__(self, symbols: Iterable[str] | None = None):
        ordered = list(symbols) if symbols is not None else get_base_phoneme_inventory()
        # Preserve order while deduplicating
        seen = set()
        self.symbols: List[str] = []
        for s in ordered:
            if s not in seen:
                self.symbols.append(s)
                seen.add(s)

        self.symbol_to_id: Dict[str, int] = {s: i for i, s in enumerate(self.symbols)}
        self.id_to_symbol: Dict[int, str] = {i: s for i, s in enumerate(self.symbols)}

        self.pad_id = self.symbol_to_id["<pad>"]
        self.bos_id = self.symbol_to_id["<bos>"]
        self.eos_id = self.symbol_to_id["<eos>"]
        self.unk_id = self.symbol_to_id["<unk>"]

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, phonemes: Iterable[str]) -> List[int]:
        return [self.symbol_to_id.get(p, self.unk_id) for p in phonemes]

    def decode(self, ids: Iterable[int], skip_pad: bool = True) -> List[str]:
        out: List[str] = []
        for idx in ids:
            if skip_pad and idx == self.pad_id:
                continue
            out.append(self.id_to_symbol.get(int(idx), "<unk>"))
        return out

    def extend(self, phonemes: Iterable[str]) -> int:
        """Add unseen phoneme symbols to the vocabulary and return count added."""
        added = 0
        for p in phonemes:
            if p not in self.symbol_to_id:
                idx = len(self.symbols)
                self.symbols.append(p)
                self.symbol_to_id[p] = idx
                self.id_to_symbol[idx] = p
                added += 1
        return added

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"symbols": self.symbols}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "PhonemeTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(symbols=data["symbols"])
