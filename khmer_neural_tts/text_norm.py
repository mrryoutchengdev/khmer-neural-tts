"""Khmer text normalization from scratch (zero external dependencies).

Handles:
- Unicode cleanup (zero-width spaces, control chars, repeated whitespace)
- Khmer & Arabic digit conversion into spoken Khmer words
- Decimal numbers, percentages, and basic currency symbols ($, ៛)
- Punctuation normalization for TTS pause tokens (|, ||)
"""

from __future__ import annotations

import re
import unicodedata

KHMER_TO_ARABIC_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

ONES = [
    "សូន្យ",
    "មួយ",
    "ពីរ",
    "បី",
    "បួន",
    "ប្រាំ",
    "ប្រាំមួយ",
    "ប្រាំពីរ",
    "ប្រាំបី",
    "ប្រាំបួន",
]

TENS = {
    1: "ដប់",
    2: "ម្ភៃ",
    3: "សាមសិប",
    4: "សែសិប",
    5: "ហាសិប",
    6: "ហុកសិប",
    7: "ចិតសិប",
    8: "ប៉ែតសិប",
    9: "កៅសិប",
}

ABBREVIATIONS = {
    "ឯ.ឧ.": "ឯកឧត្តម",
    "ឧ.": "ឧទាហរណ៍",
    "ល.": "លេខ",
    "គ.": "គីឡូ",
    "ម.": "ម៉ែត្រ",
    "គ.ម.": "គីឡូម៉ែត្រ",
    "ស.ម.": "សង់ទីម៉ែត្រ",
    "គ.ក្រ.": "គីឡូក្រាម",
    "ដ.": "ដុល្លារ",
    "គ.ស.": "គ្រិស្តសករាជ",
    "ព.ស.": "ពុទ្ធសករាជ",
    "ភ.ព.": "ភ្នំពេញ",
    "ស.អ.": "សហរដ្ឋអាមេរិក",
}

SYMBOLS = {
    "%": " ភាគរយ ",
    "៛": " រៀល ",
    "$": " ដុល្លារ ",
    "+": " បូក ",
    "=": " ស្មើ ",
    "&": " និង ",
    "°C": " អង្សាសេ ",
    "℃": " អង្សាសេ ",
}


def int_to_khmer(n: int) -> str:
    """Convert a non-negative integer into spoken Khmer words."""
    if n < 0:
        return "ដក " + int_to_khmer(-n)
    if n < 10:
        return ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return TENS[t] if r == 0 else f"{TENS[t]} {ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        head = f"{ONES[h]} រយ"
        return head if r == 0 else f"{head} {int_to_khmer(r)}"
    if n < 10_000:
        th, r = divmod(n, 1000)
        head = f"{ONES[th]} ពាន់"
        return head if r == 0 else f"{head} {int_to_khmer(r)}"
    if n < 100_000:
        m, r = divmod(n, 10_000)
        head = f"{ONES[m]} ម៉ឺន"
        return head if r == 0 else f"{head} {int_to_khmer(r)}"
    if n < 1_000_000:
        s, r = divmod(n, 100_000)
        head = f"{ONES[s]} សែន"
        return head if r == 0 else f"{head} {int_to_khmer(r)}"
    if n < 1_000_000_000_000:
        mil, r = divmod(n, 1_000_000)
        head = f"{int_to_khmer(mil)} លាន"
        return head if r == 0 else f"{head} {int_to_khmer(r)}"
    # Fallback digit-by-digit for huge numbers
    return " ".join(ONES[int(ch)] for ch in str(n))


def _number_match_to_khmer(match: re.Match[str]) -> str:
    raw = match.group(0).replace(",", "")
    if "." in raw:
        left, right = raw.split(".", 1)
        left_words = int_to_khmer(int(left)) if left else ONES[0]
        right_words = " ".join(ONES[int(d)] for d in right if d.isdigit())
        return f" {left_words} ចុច {right_words} "
    # Long digit strings like phone numbers are read digit-by-digit
    if len(raw) >= 8 and raw.startswith("0"):
        return " " + " ".join(ONES[int(d)] for d in raw) + " "
    return f" {int_to_khmer(int(raw))} "


def normalize_unicode(text: str) -> str:
    """Apply NFC normalization and strip zero-width / invisible artifacts."""
    text = unicodedata.normalize("NFC", text)
    # Replace zero-width spaces with ordinary space so syllable boundaries remain clean
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", " ", text)
    # Remove stray control chars except newline/tab
    text = "".join(ch for ch in text if ch in "\n\t " or unicodedata.category(ch) != "Cc")
    return text


def normalize_khmer_text(text: str, keep_pauses: bool = True) -> str:
    """Normalize raw Khmer text for grapheme-to-phoneme conversion."""
    text = normalize_unicode(text)

    # Expand common Khmer abbreviations before punctuation normalization
    for abbr, full in sorted(ABBREVIATIONS.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(abbr, f" {full} ")

    # Convert currency/unit symbols
    for sym, word in SYMBOLS.items():
        text = text.replace(sym, word)

    # Convert Khmer digits to Arabic for unified numeric expansion
    text = text.translate(KHMER_TO_ARABIC_DIGITS)

    # Handle currency prefixes like "$100" already turned into "ដុល្លារ 100"
    text = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", _number_match_to_khmer, text)

    # Normalize repetition mark (លេខទោ ៗ): repeat previous space-delimited token
    def _expand_lek_to(s: str) -> str:
        tokens = s.split()
        out: list[str] = []
        for tok in tokens:
            if tok == "ៗ" and out:
                out.append(out[-1])
            elif tok.endswith("ៗ") and len(tok) > 1:
                word = tok[:-1]
                out.append(word)
                out.append(word)
            else:
                out.append(tok)
        return " ".join(out)

    text = text.replace("ៗ", " ៗ ")
    text = _expand_lek_to(text)

    # Normalize punctuation into pause markers
    if keep_pauses:
        text = re.sub(r"[។៕!?;\n]+", " || ", text)
        text = re.sub(r"[,៖:\u2014\u2013\-()\[\]\"“”‘’]+", " | ", text)
    else:
        text = re.sub(r"[។៕!?;,\n៖:\u2014\u2013\-()\[\]\"“”‘’]+", " ", text)

    # Clean repeated spaces and edge pause tokens
    text = re.sub(r"\s+", " ", text).strip()
    if keep_pauses:
        text = re.sub(r"(?:\|\s*)+", "| ", text)
        text = re.sub(r"(\|\s*){2,}", "|| ", text)
        text = text.strip(" |")
        text = re.sub(r"\s+", " ", text).strip()
    return text
