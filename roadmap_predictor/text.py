"""Text handling: tokenising and a small TF-IDF vectoriser in numpy.

Kept dependency-free on purpose so the whole pipeline is easy to read and
re-run. Vectors are dense float32 and L2-normalised, so a dot product is a
cosine similarity.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

ENGLISH_STOP = set("""
a about above after again against all also am an and any are as at be because been
before being below between both but by can cannot could did do does doing down during
each few for from further had has have having he her here hers him his how i if in into
is it its itself just me more most my no nor not now of off on once only or other our
out over own same she should so some such than that the their them then there these they
this those through to too under until up very was we were what when where which while who
whom why will with would you your yours yourself via etc e g ie eg vs per
get make use using used want need like able way new better possible currently instead
one two also still even already within without thing things something way ways
""".split())

DOMAIN_STOP = set("""
obsidian bitwarden home assistant ha hass homeassistant feature features request requests
fr add adding added option options support supported supporting allow allowing ability
please would suggestion suggest idea improve improvement improvements enhancement enable
enabled let lets user users app apps setting settings issue issues problem
""".split())

STOP = ENGLISH_STOP | DOMAIN_STOP

TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*[a-z0-9+#]|[a-z0-9]")


def stem(tok: str) -> str:
    """Very light stemming: plurals and a few common endings."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") and not tok.endswith("us"):
        return tok[:-1]
    return tok


def tokens(text: str) -> list[str]:
    text = (text or "").lower().replace("’", "'")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[\[\]\(\)\{\}\"'`*_|<>/\\,;:!?=]", " ", text)
    out = []
    for t in TOKEN.findall(text):
        t = t.strip(".-")
        if not t or t in STOP or t.isdigit() or len(t) < 2:
            continue
        t = stem(t)
        if t in STOP:
            continue
        out.append(t)
    return out


def terms(text: str, tags: str = "") -> list[str]:
    """Unigrams + adjacent bigrams, plus tag words."""
    toks = tokens(text)
    grams = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    for tag in (tags or "").split(","):
        tag = tag.strip().lower()
        if tag:
            grams += [stem(p) for p in re.split(r"[-_\s]+", tag) if p and p not in STOP]
    return grams


class Vectorizer:
    """TF-IDF over unigrams and bigrams with a fitted vocabulary."""

    def __init__(self, min_df: int = 2, max_features: int = 8000):
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)

    def fit(self, docs: list[list[str]]) -> "Vectorizer":
        df = Counter()
        for d in docs:
            df.update(set(d))
        n = max(len(docs), 1)
        kept = [(t, c) for t, c in df.items() if c >= self.min_df]
        kept.sort(key=lambda tc: (-tc[1], tc[0]))
        kept = kept[: self.max_features]
        kept.sort(key=lambda tc: tc[0])
        self.vocab = {t: i for i, (t, _) in enumerate(kept)}
        self.idf = np.array([math.log((1 + n) / (1 + c)) + 1.0 for _, c in kept], dtype=np.float32)
        return self

    def transform(self, docs: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                j = self.vocab.get(t)
                if j is not None:
                    X[i, j] = (1.0 + math.log(c)) * self.idf[j]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms

    def terms_of(self) -> list[str]:
        inv = [""] * len(self.vocab)
        for t, i in self.vocab.items():
            inv[i] = t
        return inv
