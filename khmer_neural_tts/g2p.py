"""Rule-based Khmer Grapheme-to-Phoneme (G2P) engine from scratch.

Models core Khmer phonology:
- 33 consonants with Series 1 (a-series / សំឡេង អ) and Series 2 (o-series / សំឡេង អ៊)
- Subscript consonant clusters (coeng ្) and register propagation rules
- Register shifters: Musakatoan (៉ -> series 1) & Treisap (៊ -> series 2)
- Series-dependent vowel realization for all dependent & independent vowels
- Final codas & diacritics (bantok ់, nikahit ំ, reahmuk ះ, yookaleapintu ៈ,
  samyok sanya ័, robat ៌, toandakhiat ៍ silent-letter killer)
- Optional custom pronunciation lexicon override (JSON)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .text_norm import normalize_khmer_text

COENG = "\u17d2"  # ្
MUSAKATOAN = "\u17c9"  # ៉ -> forces series 1
TREISAP = "\u17ca"  # ៊ -> forces series 2
BANTOK = "\u17cb"  # ់
ROBAT = "\u17cc"  # ៌
TOANDAKHIAT = "\u17cd"  # ៍ (cancels consonant/syllable)
SAMYOK_SANYA = "\u17d0"  # ័
NIKAHIT = "\u17c6"  # ំ
REAHMUK = "\u17c7"  # ះ
YOOKALEAPINTU = "\u17c8"  # ៈ
KAKABAT = "\u17ce"  # ៎
AHSDA = "\u17cf"  # ៏
VIRIAM = "\u17d1"  # ៑

# Consonant -> (onset_ipa, coda_ipa, register: 1=a-series, 2=o-series, sonorant_flag)
CONSONANTS: Dict[str, Tuple[str, str, int, bool]] = {
    "ក": ("k", "k", 1, False),
    "ខ": ("kh", "k", 1, False),
    "គ": ("k", "k", 2, False),
    "ឃ": ("kh", "k", 2, False),
    "ង": ("ng", "ng", 2, True),
    "ច": ("c", "c", 1, False),
    "ឆ": ("ch", "c", 1, False),
    "ជ": ("c", "c", 2, False),
    "ឈ": ("ch", "c", 2, False),
    "ញ": ("ny", "ny", 2, True),
    "ដ": ("d", "t", 1, False),
    "ឋ": ("th", "t", 1, False),
    "ឌ": ("d", "t", 2, False),
    "ឍ": ("th", "t", 2, False),
    "ណ": ("n", "n", 1, True),
    "ត": ("t", "t", 1, False),
    "ថ": ("th", "t", 1, False),
    "ទ": ("t", "t", 2, False),
    "ធ": ("th", "t", 2, False),
    "ន": ("n", "n", 2, True),
    "ប": ("b", "p", 1, False),
    "ផ": ("ph", "p", 1, False),
    "ព": ("p", "p", 2, False),
    "ភ": ("ph", "p", 2, False),
    "ម": ("m", "m", 2, True),
    "យ": ("y", "y", 2, True),
    "រ": ("r", "", 2, True),
    "ល": ("l", "l", 2, True),
    "វ": ("v", "w", 2, True),
    "ស": ("s", "h", 1, False),
    "ហ": ("h", "", 1, False),
    "ឡ": ("l", "l", 1, True),
    "អ": ("q", "", 1, False),  # glottal onset
}

# Dependent vowels -> (series_1_ipa, series_2_ipa)
DEP_VOWELS: Dict[str, Tuple[str, str]] = {
    "ា": ("aa", "ie"),
    "ិ": ("e", "i"),
    "ី": ("ey", "ii"),
    "ឹ": ("ue", "ue"),
    "ឺ": ("uee", "uee"),
    "ុ": ("o", "u"),
    "ូ": ("oo", "uu"),
    "ួ": ("uo", "uo"),
    "ើ": ("ae", "ee"),
    "ឿ": ("uea", "uea"),
    "ៀ": ("ie", "ie"),
    "េ": ("ei", "ee"),
    "ែ": ("ae", "ee"),
    "ៃ": ("ay", "ey"),
    "ោ": ("ao", "oo"),
    "ៅ": ("aw", "ev"),
}

# Inherent vowel when a consonant has no explicit dependent vowel
INHERENT_VOWEL = {1: "aa", 2: "oo"}
SHORT_INHERENT_VOWEL = {1: "a", 2: "o"}

# Independent vowels -> list of phoneme tokens
INDEP_VOWELS: Dict[str, List[str]] = {
    "ឥ": ["q", "e"],
    "ឦ": ["q", "ey"],
    "ឧ": ["q", "o"],
    "ឩ": ["q", "oo"],
    "ឪ": ["q", "ev"],
    "ឫ": ["r", "ue"],
    "ឬ": ["r", "uee"],
    "ឭ": ["l", "ue"],
    "ឮ": ["l", "uee"],
    "ឯ": ["q", "ae"],
    "ឰ": ["q", "ay"],
    "ឱ": ["q", "ao"],
    "ឲ": ["q", "ao"],
    "ឳ": ["q", "aw"],
}

# Compound vowel shortcuts when paired with nikahit (ំ) or reahmuk (ះ)
VOWEL_WITH_NIKAHIT = {
    "": ("am", "um"),
    "ា": ("am", "oam"),
    "ុ": ("om", "um"),
    "ួ": ("uom", "uom"),
    "ោ": ("aom", "oom"),
}

VOWEL_WITH_REAHMUK = {
    "": ("ah", "eah"),
    "ា": ("ah", "eah"),
    "ិ": ("eh", "ih"),
    "ុ": ("oh", "uh"),
    "េ": ("eh", "ih"),
    "ែ": ("aeh", "eh"),
    "ោ": ("aoh", "ooh"),
}

# ASCII fallback mapping for Latin letters/loanwords inside mixed text
LATIN_LETTER_MAP = {
    "a": "aa", "b": "b", "c": "k", "d": "d", "e": "e", "f": "ph",
    "g": "k", "h": "h", "i": "i", "j": "c", "k": "k", "l": "l",
    "m": "m", "n": "n", "o": "o", "p": "p", "q": "k", "r": "r",
    "s": "s", "t": "t", "u": "u", "v": "v", "w": "v", "x": "k s",
    "y": "y", "z": "s",
}

DIACRITICS = {
    MUSAKATOAN, TREISAP, BANTOK, ROBAT, TOANDAKHIAT,
    SAMYOK_SANYA, NIKAHIT, REAHMUK, YOOKALEAPINTU,
    KAKABAT, AHSDA, VIRIAM,
}


def build_default_lexicon() -> Dict[str, List[str]]:
    """Small seed dictionary for high-frequency irregular Khmer words."""
    return {
        "ខ្ញុំ": ["kh", "ny", "o", "m"],
        "សួស្តី": ["s", "uo", "s", "d", "ey"],
        "កម្ពុជា": ["k", "a", "m", "p", "u", "c", "ie"],
        "ភ្នំពេញ": ["ph", "n", "o", "m", "p", "e", "ny"],
        "អរគុណ": ["q", "aa", "k", "u", "n"],
        "សូម": ["s", "oo", "m"],
        "ភាសាខ្មែរ": ["ph", "ie", "s", "aa", "kh", "m", "ae"],
        "បាទ": ["b", "aa", "t"],
        "ចាស": ["c", "aa", "h"],
        "ម៉ោង": ["m", "ao", "ng"],
        "ថ្ងៃ": ["th", "ng", "ay"],
        "នេះ": ["n", "ih"],
        "នោះ": ["n", "uh"],
        "ដែល": ["d", "ae", "l"],
        "និង": ["n", "i", "ng"],
        "ឬ": ["r", "uee"],
        "គឺ": ["k", "uee"],
        "ពី": ["p", "ii"],
        "ទៅ": ["t", "ev"],
        "មក": ["m", "oo", "k"],
        "ប្រាំ": ["b", "r", "a", "m"],
        "ដប់": ["d", "a", "p"],
        "ម្ភៃ": ["m", "ph", "ey"],
        "សាមសិប": ["s", "aa", "m", "s", "e", "p"],
        "រយ": ["r", "oo", "y"],
        "ពាន់": ["p", "ie", "n"],
        "ម៉ឺន": ["m", "uee", "n"],
        "សែន": ["s", "ae", "n"],
        "លាន": ["l", "ie", "n"],
        "ភាគរយ": ["ph", "ie", "k", "r", "oo", "y"],
        "ដុល្លារ": ["d", "o", "l", "aa"],
        "រៀល": ["r", "ie", "l"],
        "អង្សាសេ": ["q", "a", "ng", "s", "aa", "s", "ei"],
        "កុំព្យូទ័រ": ["k", "o", "m", "p", "y", "uu", "t", "ee"],
        "ប្រព័ន្ធ": ["b", "r", "a", "p", "o", "n"],
        "ប្រទេស": ["b", "r", "a", "t", "ei", "h"],
        "ស្ត្រី": ["s", "t", "r", "ey"],
        "បុរស": ["b", "o", "r", "a", "h"],
    }


def _is_khmer_char(ch: str) -> bool:
    return "\u1780" <= ch <= "\u17ff"


class KhmerG2P:
    """Grapheme-to-Phoneme converter for Khmer script."""

    def __init__(self, lexicon_path: Optional[Path] = None):
        self.lexicon: Dict[str, List[str]] = build_default_lexicon()
        if lexicon_path and lexicon_path.exists():
            extra = json.loads(lexicon_path.read_text(encoding="utf-8"))
            if isinstance(extra, dict):
                self.lexicon.update(extra)

    def segment_clusters(self, word: str) -> List[Dict]:
        """Parse a Khmer word into orthographic clusters:
        {base, subscripts, register_shift, vowel, diacritics}
        """
        clusters: List[Dict] = []
        i = 0
        n = len(word)
        while i < n:
            ch = word[i]
            if ch in INDEP_VOWELS:
                cluster = {
                    "kind": "indep",
                    "char": ch,
                    "subscripts": [],
                    "vowel": "",
                    "diacritics": [],
                }
                i += 1
                while i < n and word[i] in DIACRITICS:
                    cluster["diacritics"].append(word[i])
                    i += 1
                clusters.append(cluster)
                continue

            if ch in CONSONANTS:
                cluster = {
                    "kind": "cons",
                    "base": ch,
                    "subscripts": [],
                    "register_shift": None,
                    "vowel": "",
                    "diacritics": [],
                }
                i += 1
                # Collect coeng subscripts
                while i + 1 < n and word[i] == COENG and word[i + 1] in CONSONANTS:
                    cluster["subscripts"].append(word[i + 1])
                    i += 2
                # Register shifters & dependent vowels & diacritics
                while i < n:
                    cur = word[i]
                    if cur == MUSAKATOAN:
                        cluster["register_shift"] = 1
                        i += 1
                    elif cur == TREISAP:
                        cluster["register_shift"] = 2
                        i += 1
                    elif cur in DEP_VOWELS and not cluster["vowel"]:
                        cluster["vowel"] = cur
                        i += 1
                    elif cur in DIACRITICS:
                        cluster["diacritics"].append(cur)
                        i += 1
                    else:
                        break
                clusters.append(cluster)
                continue

            # Standalone vowel or foreign char
            clusters.append({"kind": "other", "char": ch})
            i += 1

        return clusters

    def _effective_register(self, cluster: Dict) -> int:
        if cluster.get("register_shift") in (1, 2):
            return cluster["register_shift"]
        base_reg = CONSONANTS[cluster["base"]][2]
        subs = cluster.get("subscripts", [])
        if not subs:
            return base_reg
        # Dominant register rule: obstruent subscript overrides sonorant base,
        # while sonorant subscript inherits the base consonant's register.
        last_sub = subs[-1]
        sub_reg, sub_sonorant = CONSONANTS[last_sub][2], CONSONANTS[last_sub][3]
        if sub_sonorant:
            return base_reg
        return sub_reg

    def word_to_phonemes(self, word: str) -> List[str]:
        """Convert a single Khmer (or mixed) word into phoneme tokens."""
        if not word:
            return []
        if word == "||":
            return ["<sil>"]
        if word == "|":
            return ["<sp>"]

        if word in self.lexicon:
            return list(self.lexicon[word])

        # Pure Latin fallback
        if word.isascii() and word.isalpha():
            toks: List[str] = []
            for ch in word.lower():
                mapped = LATIN_LETTER_MAP.get(ch)
                if mapped:
                    toks.extend(mapped.split())
            return toks

        clusters = self.segment_clusters(word)
        phonemes: List[str] = []
        total = len(clusters)

        for idx, cl in enumerate(clusters):
            if cl["kind"] == "indep":
                if TOANDAKHIAT in cl["diacritics"]:
                    continue
                phonemes.extend(INDEP_VOWELS[cl["char"]])
                continue

            if cl["kind"] != "cons":
                ch = cl["char"]
                if ch.isascii() and ch.isalpha():
                    mapped = LATIN_LETTER_MAP.get(ch.lower())
                    if mapped:
                        phonemes.extend(mapped.split())
                continue

            diacs = cl["diacritics"]
            # Toandakhiat (៍) cancels the consonant entirely
            if TOANDAKHIAT in diacs:
                continue

            base = cl["base"]
            subs = cl["subscripts"]
            vowel = cl["vowel"]
            reg = self._effective_register(cl)
            reg_idx = reg - 1

            # Decide whether a bare consonant with no vowel/subscripts at the end
            # acts as a syllable coda of the previous cluster.
            is_coda = (
                idx > 0
                and not subs
                and not vowel
                and not (NIKAHIT in diacs or REAHMUK in diacs or YOOKALEAPINTU in diacs)
                and clusters[idx - 1]["kind"] == "cons"
                and (idx == total - 1 or BANTOK in diacs)
                and (
                    clusters[idx - 1]["vowel"] != ""
                    or SAMYOK_SANYA in clusters[idx - 1]["diacritics"]
                    or BANTOK in diacs
                    or (idx == total - 1 and total == 2)
                )
            )
            if is_coda:
                coda = CONSONANTS[base][1]
                if coda:
                    phonemes.append(coda)
                continue

            # Emit onset + subscript cluster
            onset = CONSONANTS[base][0]
            # Special Khmer rule: ប with ា or ៉ shifts toward /p/
            if base == "ប" and (cl.get("register_shift") == 2 or (not subs and vowel == "ា" and reg == 1)):
                pass
            elif base == "ប" and cl.get("register_shift") == 1:
                onset = "p"
            phonemes.append(onset)
            for sc in subs:
                phonemes.append(CONSONANTS[sc][0])

            # Handle nikahit (ំ) & reahmuk (ះ) & yookaleapintu (ៈ)
            if NIKAHIT in diacs:
                pair = VOWEL_WITH_NIKAHIT.get(vowel, ("am", "um"))
                tok = pair[reg_idx]
                phonemes.append(tok[:-1])
                phonemes.append(tok[-1])
                continue
            if REAHMUK in diacs:
                pair = VOWEL_WITH_REAHMUK.get(vowel, ("ah", "eah"))
                tok = pair[reg_idx]
                phonemes.append(tok[:-1])
                phonemes.append("h")
                continue
            if YOOKALEAPINTU in diacs:
                phonemes.append("a" if reg == 1 else "ea")
                phonemes.append("q")
                continue

            # Explicit dependent vowel
            if vowel:
                v_ipa = DEP_VOWELS[vowel][reg_idx]
                # Shorten vowel slightly when followed by bantok (់)
                if BANTOK in diacs and vowel == "ា":
                    v_ipa = "a" if reg == 1 else "ea"
                phonemes.append(v_ipa)
                continue

            # Inherent vowel when cluster has no explicit dependent vowel
            if SAMYOK_SANYA in diacs:
                phonemes.append(SHORT_INHERENT_VOWEL[reg])
            else:
                phonemes.append(INHERENT_VOWEL[reg] if not subs else SHORT_INHERENT_VOWEL[reg])

        return phonemes

    def text_to_phonemes(
        self,
        text: str,
        normalize: bool = True,
        add_boundary_tokens: bool = True,
    ) -> List[str]:
        """Convert full Khmer text into a sequence of phoneme tokens."""
        processed = normalize_khmer_text(text) if normalize else text.strip()
        if not processed:
            return []

        tokens: List[str] = []
        if add_boundary_tokens:
            tokens.append("<bos>")

        words = processed.split()
        for w_idx, word in enumerate(words):
            p = self.word_to_phonemes(word)
            if not p:
                continue
            if (
                tokens
                and tokens[-1] not in ("<bos>", "<sp>", "<sil>")
                and p[0] not in ("<sp>", "<sil>")
            ):
                tokens.append("<sp>")
            tokens.extend(p)

        if add_boundary_tokens:
            tokens.append("<eos>")
        return tokens

    def inspect_text(self, text: str) -> Dict:
        """Return detailed normalization, cluster segmentation, and phoneme output."""
        normalized = normalize_khmer_text(text)
        words_info = []
        for word in normalized.split():
            if word in ("|", "||"):
                words_info.append({
                    "word": word,
                    "source": "pause",
                    "clusters": [],
                    "phonemes": ["<sil>" if word == "||" else "<sp>"],
                })
                continue
            source = "lexicon" if word in self.lexicon else "rules"
            raw_clusters = self.segment_clusters(word) if source == "rules" else []
            cluster_summary = []
            for cl in raw_clusters:
                if cl["kind"] == "cons":
                    cluster_summary.append({
                        "base": cl["base"],
                        "subscripts": cl["subscripts"],
                        "register": self._effective_register(cl),
                        "vowel": cl["vowel"],
                        "diacritics": cl["diacritics"],
                    })
                elif cl["kind"] == "indep":
                    cluster_summary.append({"indep": cl["char"]})
            words_info.append({
                "word": word,
                "source": source,
                "clusters": cluster_summary,
                "phonemes": self.word_to_phonemes(word),
            })
        return {
            "raw": text,
            "normalized": normalized,
            "words": words_info,
            "phonemes": self.text_to_phonemes(normalized, normalize=False),
        }


def get_base_phoneme_inventory() -> List[str]:
    """Return the complete ordered Khmer phoneme inventory."""
    specials = ["<pad>", "<bos>", "<eos>", "<unk>", "<sp>", "<sil>"]
    phonemes = set()
    for onset, coda, _, _ in CONSONANTS.values():
        if onset:
            phonemes.add(onset)
        if coda:
            phonemes.add(coda)
    for v1, v2 in DEP_VOWELS.values():
        phonemes.add(v1)
        phonemes.add(v2)
    for v in INHERENT_VOWEL.values():
        phonemes.add(v)
    for v in SHORT_INHERENT_VOWEL.values():
        phonemes.add(v)
    for seq in INDEP_VOWELS.values():
        phonemes.update(seq)
    for pair in VOWEL_WITH_NIKAHIT.values():
        for tok in pair:
            phonemes.add(tok[:-1])
            phonemes.add(tok[-1])
    for pair in VOWEL_WITH_REAHMUK.values():
        for tok in pair:
            phonemes.add(tok[:-1])
            phonemes.add("h")
    phonemes.update({"ea", "a", "q", "p"})
    return specials + sorted(phonemes)
