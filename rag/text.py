"""Portuguese text normalization for lexical retrieval."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = set("""
a o as os um uma uns umas de do da dos das no na nos nas em por para pra com sem sob
e ou que se é ser são foi como mais menos muito ao aos à às pelo pela pelos pelas
eu tu ele ela nós vós eles elas meu minha seu sua isso isto esse essa este esta
qual quais quando onde quem quanto quantos quantas tem têm ter há pode podem posso
não sim já até após entre sobre também cada todo toda todos todas
""".split())

# light suffix stripping: enough to match "cobrança"/"cobrar", "devolução"/"devolver"
SUFFIXES = sorted(["ções", "ção", "mentos", "mento", "idades", "idade", "ências", "ência",
                   "ar", "er", "ir", "ado", "ada", "ados", "adas", "ido", "ida",
                   "es", "s"], key=len, reverse=True)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def stem(token: str) -> str:
    for suf in SUFFIXES:
        if len(token) - len(suf) >= 4 and token.endswith(strip_accents(suf)):
            return token[: -len(suf)]
    return token


def tokenize(text: str) -> list[str]:
    text = text.lower()
    words = re.findall(r"[a-zà-ú0-9]+", text)
    return [stem(strip_accents(w)) for w in words if w not in STOPWORDS and len(w) > 1]
