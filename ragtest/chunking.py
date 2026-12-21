"""Chunking strategies. Each returns (doc, chunk_text) pairs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .text import sentences


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    text: str


def load_corpus(folder: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.md"))}


def fixed_words(corpus: dict[str, str], size: int = 40, overlap: int = 10) -> list[Chunk]:
    out = []
    for doc, text in corpus.items():
        words = text.replace("#", " ").split()
        step = max(1, size - overlap)
        for i in range(0, max(1, len(words) - overlap), step):
            out.append(Chunk(f"{doc}#w{i}", doc, " ".join(words[i:i + size])))
    return out


def paragraphs(corpus: dict[str, str]) -> list[Chunk]:
    out = []
    for doc, text in corpus.items():
        title = text.splitlines()[0].lstrip("# ").strip()
        for i, para in enumerate(p.strip() for p in text.split("\n\n")):
            if para and not para.startswith("#"):
                out.append(Chunk(f"{doc}#p{i}", doc, f"{title}: {para}"))
    return out


def sentence_window(corpus: dict[str, str], window: int = 2) -> list[Chunk]:
    out = []
    for doc, text in corpus.items():
        sents = sentences(text)
        title, body = sents[0], sents[1:]
        for i in range(0, len(body), window):
            out.append(Chunk(f"{doc}#s{i}", doc, f"{title}: " + " ".join(body[i:i + window])))
    return out


STRATEGIES = {
    "fixed-40w": lambda c: fixed_words(c, 40, 10),
    "fixed-80w": lambda c: fixed_words(c, 80, 20),
    "paragraph": paragraphs,
    "sentence-2": lambda c: sentence_window(c, 2),
}
