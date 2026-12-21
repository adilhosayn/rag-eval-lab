from pathlib import Path

import pytest

from ragtest.chunking import STRATEGIES, Chunk, load_corpus
from ragtest.lab import ROOT, evaluate, grid, load_questions, sweep
from ragtest.reader import ABSTAIN, extractive_answer, unsupported_numbers
from ragtest.retrievers import BM25, RETRIEVERS, Hybrid, TfIdf
from ragtest.text import terms

CORPUS = load_corpus(ROOT / "data" / "corpus")
QUESTIONS = load_questions()


def test_dataset_integrity():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))
    for q in QUESTIONS:
        if q["doc"]:
            assert q["answer"].lower() in CORPUS[q["doc"]].lower(), q["id"]
        else:
            assert q["answer"] is None


@pytest.mark.parametrize("name", STRATEGIES)
def test_every_answer_survives_chunking(name):
    # If an answer string were split across chunks, retrieval could never be scored as a hit.
    chunks = STRATEGIES[name](CORPUS)
    for q in QUESTIONS:
        if q["doc"]:
            assert any(c.doc == q["doc"] and q["answer"].lower() in c.text.lower() for c in chunks), (name, q["id"])


@pytest.mark.parametrize("cls", [BM25, TfIdf, Hybrid])
def test_retrievers_rank_the_obvious_chunk_first(cls):
    chunks = [Chunk("a", "a", "Passwords must be 14 characters"), Chunk("b", "b", "Hotels in Lahore cost 18,000 rupees"),
              Chunk("c", "c", "The gym is free")]
    r = cls(chunks)
    assert r.search("hotel cost in Lahore")[0][0].id == "b"
    assert r.search("password length")[0][0].id == "a"


def test_bm25_returns_nothing_for_unknown_terms():
    assert BM25([Chunk("a", "a", "alpha beta")]).search("zeta") == []


def test_stemming_and_stopwords():
    assert terms("The passwords are expiring") == ["password", "expir"]


def test_reader_abstains_below_threshold():
    hits = [(Chunk("x", "d", "Gym: The office gym is free."), 1.0)]
    assert extractive_answer("stock options policy", hits, 0.5) == (ABSTAIN, True)
    ans, abstained = extractive_answer("is the gym free", hits, 0.5)
    assert not abstained and "gym is free" in ans


def test_unsupported_numbers():
    ctx = "The allowance is 4,000 rupees per month."
    assert unsupported_numbers("You get 4,000 rupees", ctx) == []
    assert unsupported_numbers("You get 5,000 rupees", ctx) == ["5,000"]


def test_metrics_are_bounded_and_consistent():
    r = evaluate("paragraph", "bm25", 0.5, QUESTIONS, CORPUS)
    for v in (r.hit_at_1, r.hit_at_3, r.mrr_at_5, r.answer_accuracy, r.false_abstain_rate, r.correct_abstain_rate):
        assert 0 <= v <= 1
    assert r.hit_at_1 <= r.hit_at_3
    assert r.answer_accuracy + r.false_abstain_rate <= 1


def test_threshold_tradeoff_is_monotonic():
    sw = sweep("paragraph", "bm25")
    false_abstain = [r.false_abstain_rate for r in sw]
    correct_abstain = [r.correct_abstain_rate for r in sw]
    assert false_abstain == sorted(false_abstain)
    assert correct_abstain == sorted(correct_abstain)


def test_grid_covers_all_configs_and_is_deterministic():
    a, b = grid(), grid()
    assert len(a) == len(STRATEGIES) * len(RETRIEVERS)
    assert [(r.chunker, r.retriever, r.end_to_end) for r in a] == [(r.chunker, r.retriever, r.end_to_end) for r in b]


def test_regression_floor():
    # Guard against regressions in the lab code; update deliberately if the method changes.
    best = grid()[0]
    assert best.hit_at_3 >= 0.95 and best.end_to_end >= 0.7
