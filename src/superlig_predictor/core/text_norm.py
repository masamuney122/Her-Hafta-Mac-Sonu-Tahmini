"""Türkçe isim normalizasyonu: kaynaklar arası oyuncu/takım eşleştirmesi için."""

import re

_TR_ASCII = str.maketrans({"ı": "i", "ş": "s", "ğ": "g", "ü": "u", "ö": "o", "ç": "c", "â": "a", "î": "i", "û": "u"})


def normalize_name(text: str) -> str:
    """'İrfan Can Kahveci' -> 'irfan can kahveci', 'IŞIK' -> 'isik'."""
    # Python'un lower() fonksiyonu Türkçe 'İ' ve 'I' harflerini yanlış çevirir; önce elle düzelt.
    text = text.replace("İ", "i").replace("I", "ı").lower()
    text = text.translate(_TR_ASCII)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip()
