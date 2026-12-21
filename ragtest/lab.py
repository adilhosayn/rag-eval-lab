"""Run the experiment grid and write a leaderboard.

python -m ragtest.lab                    # all chunkers x retrievers, writes reports/
python -m ragtest.lab --show q13         # trace one question through the best config
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunking import STRATEGIES, load_corpus
from .reader import extractive_answer
from .retrievers import RETRIEVERS

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75]
DEFAULT_THRESHOLD = 0.5


def load_questions(path: Path = ROOT / "data" / "questions.jsonl") -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def is_relevant(chunk, q: dict) -> bool:
    return q["doc"] is not None and chunk.doc == q["doc"] and q["answer"].lower() in chunk.text.lower()


@dataclass
class Result:
    chunker: str
    retriever: str
    threshold: float
    chunks: int
    hit_at_1: float
    hit_at_3: float
    mrr_at_5: float
    answer_accuracy: float      # answerable questions answered with the gold fact
    false_abstain_rate: float   # answerable questions where the system refused
    correct_abstain_rate: float # unanswerable questions where the system refused
    end_to_end: float           # share of ALL questions handled correctly (answered right, or rightly refused)


def evaluate(chunker: str, retriever: str, threshold: float, questions: list[dict], corpus: dict) -> Result:
    chunks = STRATEGIES[chunker](corpus)
    r = RETRIEVERS[retriever](chunks)
    ans_q = [q for q in questions if q["doc"]]
    un_q = [q for q in questions if not q["doc"]]
    h1 = h3 = rr = acc = fa = ca = 0.0
    for q in questions:
        hits = r.search(q["question"], 5)
        answer, abstained = extractive_answer(q["question"], hits, threshold)
        if q["doc"]:
            ranks = [i for i, (c, _) in enumerate(hits) if is_relevant(c, q)]
            first = ranks[0] if ranks else None
            h1 += first == 0
            h3 += first is not None and first < 3
            rr += 1 / (first + 1) if first is not None else 0
            acc += (not abstained) and q["answer"].lower() in answer.lower()
            fa += abstained
        else:
            ca += abstained
    n, m = len(ans_q), max(1, len(un_q))
    return Result(chunker, retriever, threshold, len(chunks), h1 / n, h3 / n, rr / n, acc / n, fa / n, ca / m,
                  (acc + ca) / len(questions))


def grid(threshold: float = DEFAULT_THRESHOLD) -> list[Result]:
    corpus, qs = load_corpus(ROOT / "data" / "corpus"), load_questions()
    res = [evaluate(c, r, threshold, qs, corpus) for c in STRATEGIES for r in RETRIEVERS]
    return sorted(res, key=lambda x: (-x.end_to_end, -x.mrr_at_5))


def sweep(chunker: str, retriever: str) -> list[Result]:
    corpus, qs = load_corpus(ROOT / "data" / "corpus"), load_questions()
    return [evaluate(chunker, retriever, t, qs, corpus) for t in THRESHOLDS]


def pct(x: float) -> str:
    return f"{x*100:.0f}%"


def markdown(results: list[Result], sw: list[Result]) -> str:
    qs = load_questions()
    lines = [f"# RAG eval lab leaderboard", "",
             f"{len(qs)} questions ({sum(1 for q in qs if q['doc'])} answerable, {sum(1 for q in qs if not q['doc'])} "
             f"unanswerable) over {len(load_corpus(ROOT / 'data' / 'corpus'))} documents. "
             f"Abstention threshold {DEFAULT_THRESHOLD}.", "",
             "| Chunking | Retriever | Chunks | Hit@1 | Hit@3 | MRR@5 | Answer acc. | False abstain | Correct abstain | End-to-end |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.chunker} | {r.retriever} | {r.chunks} | {pct(r.hit_at_1)} | {pct(r.hit_at_3)} | "
                     f"{r.mrr_at_5:.2f} | {pct(r.answer_accuracy)} | {pct(r.false_abstain_rate)} | "
                     f"{pct(r.correct_abstain_rate)} | **{pct(r.end_to_end)}** |")
    b = sw[0]
    lines += ["", f"## Abstention threshold sweep: {b.chunker} + {b.retriever}", "",
              "| Threshold | Answer acc. | False abstain | Correct abstain | End-to-end |", "|---|---|---|---|---|"]
    lines += [f"| {r.threshold} | {pct(r.answer_accuracy)} | {pct(r.false_abstain_rate)} | {pct(r.correct_abstain_rate)} | "
              f"{pct(r.end_to_end)} |" for r in sw]
    return "\n".join(lines) + "\n"


def trace(qid: str, chunker: str, retriever: str) -> None:
    corpus, qs = load_corpus(ROOT / "data" / "corpus"), {q["id"]: q for q in load_questions()}
    q = qs[qid]
    r = RETRIEVERS[retriever](STRATEGIES[chunker](corpus))
    hits = r.search(q["question"], 5)
    print(f"Q: {q['question']}\ngold: {q['doc']} / {q['answer']}\n")
    for i, (c, s) in enumerate(hits):
        print(f"{i+1}. [{s:.3f}] {'REL ' if is_relevant(c, q) else '    '}{c.id}: {c.text[:110]}")
    print("\nanswer:", extractive_answer(q["question"], hits, DEFAULT_THRESHOLD))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show")
    a = ap.parse_args()
    results = grid()
    best = results[0]
    if a.show:
        return trace(a.show, best.chunker, best.retriever)
    sw = sweep(best.chunker, best.retriever)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "leaderboard.json").write_text(json.dumps({"grid": [asdict(r) for r in results],
                                                      "sweep": [asdict(r) for r in sw]}, indent=2))
    md = markdown(results, sw)
    (out / "leaderboard.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
