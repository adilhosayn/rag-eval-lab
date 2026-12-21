"""Answer step. Default: extractive reader that returns the best-matching sentence from the
retrieved chunks, or abstains. Optional: a local Ollama model, checked by `unsupported_numbers`."""
from __future__ import annotations

import json
import re
import urllib.request

from .chunking import Chunk
from .text import sentences, terms

ABSTAIN = "I can't find this in the documents."


def normalised_score(query: str, chunk: Chunk) -> float:
    """Share of the query's terms present in the chunk (0..1). Comparable across retrievers."""
    q = set(terms(query))
    return len(q & set(terms(chunk.text))) / len(q) if q else 0.0


def extractive_answer(query: str, hits: list[tuple[Chunk, float]], min_coverage: float) -> tuple[str, bool]:
    """Return (answer, abstained)."""
    if not hits or normalised_score(query, hits[0][0]) < min_coverage:
        return ABSTAIN, True
    q = set(terms(query))
    best, best_s = None, -1.0
    for rank, (chunk, _) in enumerate(hits[:3]):
        body = chunk.text.split(": ", 1)[-1]
        for s in sentences(body):
            overlap = len(q & set(terms(s))) - 0.1 * rank  # small preference for higher-ranked chunks
            if overlap > best_s:
                best, best_s = s, overlap
    return (best, False) if best else (ABSTAIN, True)


def unsupported_numbers(answer: str, context: str) -> list[str]:
    """Numbers in a generated answer that do not appear in the retrieved context: a cheap hallucination check."""
    ctx = context.replace(",", "")
    return [n for n in re.findall(r"\d+(?:[.,]\d+)*", answer) if n.replace(",", "") not in ctx]


def ollama_answer(query: str, hits: list[tuple[Chunk, float]], model: str = "llama3.2") -> tuple[str, bool]:
    context = "\n".join(c.text for c, _ in hits[:3])
    prompt = (f"Answer using ONLY the context. If the answer is not there, reply exactly: {ABSTAIN}\n\n"
              f"CONTEXT:\n{context}\n\nQUESTION: {query}\nANSWER:")
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=json.dumps({"model": model, "prompt": prompt, "stream": False}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        ans = json.loads(r.read())["response"].strip()
    if unsupported_numbers(ans, context):
        return ABSTAIN, True  # refuse rather than pass on an unsupported number
    return ans, ans.startswith(ABSTAIN)
