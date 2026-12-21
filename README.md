# rag-eval-lab

A small, fully offline lab for answering one question honestly: **which retrieval setup works for this corpus, and when should the system refuse to answer?** It runs every combination of chunking strategy and retriever over a labelled question set, scores retrieval and end-to-end answers separately, and sweeps the abstention threshold so the trade-off is visible instead of hidden in one number.

Everything (BM25, TF-IDF, rank fusion, the reader and the metrics) is written from scratch in the Python standard library. No vector database, no embedding API, no keys.

## What's in the lab

| Part | Options |
|---|---|
| Chunking | fixed 40 words (10 overlap), fixed 80 words (20 overlap), paragraph, 2-sentence window |
| Retrieval | BM25, TF-IDF cosine, hybrid (reciprocal rank fusion of both) |
| Reader | extractive: best-matching sentence from the top 3 chunks; abstains when query-term coverage of the top chunk is below a threshold |
| Optional reader | local Ollama model with an `unsupported_numbers` check: any number in the answer that is not in the retrieved context turns the answer into a refusal. Off by default, not used in tests |
| Metrics | Hit@1, Hit@3, MRR@5 (retrieval, answerable questions only), answer accuracy, false-abstain rate, correct-abstain rate on unanswerable questions, end-to-end correct |

**Eval set**: 6 short fictional HR policy documents (`data/corpus/`) and 34 questions (`data/questions.jsonl`): 29 answerable with a gold document and answer string, and 5 that the documents do not answer (stock options, bereavement leave, dress code, mileage, phone plans). Questions are phrased differently from the documents on purpose ("Can my kids use the office gym?" vs "Family members are not allowed in the gym"). The questions and labels were written before any retrieval code. A chunk counts as relevant only if it is from the gold document **and** contains the gold answer string.

## Run it

```bash
git clone https://github.com/adilhosayn/rag-eval-lab
cd rag-eval-lab
python -m ragtest.lab              # full grid + threshold sweep, writes reports/leaderboard.{md,json}
python -m ragtest.lab --show q13   # trace one question: retrieved chunks, scores, relevance, answer
pip install pytest && python -m pytest -q    # 16 tests
```

## Results (real run, `reports/leaderboard.md`)

Top of the grid at abstention threshold 0.5:

| Chunking | Retriever | Hit@1 | Hit@3 | MRR@5 | Answer acc. | False abstain | Correct abstain | End-to-end |
|---|---|---|---|---|---|---|---|---|
| fixed-80w | bm25 | 97% | 100% | 0.98 | 76% | 14% | 60% | 74% |
| paragraph | bm25 | 97% | 100% | 0.98 | 72% | 17% | 80% | 74% |
| sentence-2 | bm25 | 97% | 100% | 0.98 | 72% | 17% | 60% | 71% |
| fixed-40w | bm25 | 86% | 100% | 0.93 | 66% | 21% | 60% | 65% |

Threshold sweep for fixed-80w + BM25:

| Threshold | Answer acc. | False abstain | Correct abstain | End-to-end |
|---|---|---|---|---|
| 0.0 | 86% | 0% | 20% | 76% |
| 0.25 | 86% | 0% | 40% | 79% |
| 0.5 | 76% | 14% | 60% | 74% |
| 0.75 | 45% | 52% | 100% | 53% |

What the numbers say, and what they don't:

- **Retrieval is close to saturated on a corpus this small.** Hit@3 is ~100% almost everywhere, so the retriever choice barely matters here. That is a property of 6 short documents, not evidence that BM25 beats embeddings in general.
- **Small fixed chunks hurt.** 40-word chunks cut answers away from the words that identify them, and Hit@1 drops from 97% to 86%.
- **The real problem is the reader and abstention.** Even with the right chunk retrieved, the extractive reader sometimes picks the wrong sentence, and no single threshold gets both high answer accuracy and reliable refusals. Refusing all 5 unanswerable questions costs more than half of the answerable ones.
- The sweep was run on the same 34 questions it reports on, so the "best" threshold is chosen in-sample. With a bigger set it should be picked on a dev split and reported on a held-out one.

## Architecture

```mermaid
flowchart LR
    C[(Corpus .md)] --> CH[Chunker x4]
    CH --> R[Retriever x3: BM25, TF-IDF, RRF hybrid]
    Q[(Labelled questions)] --> R
    R --> RD[Reader: extractive or local Ollama]
    RD --> AB{Coverage below threshold?}
    AB -->|yes| REF[Refuse]
    AB -->|no| ANS[Answer]
    R --> M1[Retrieval metrics: Hit@k, MRR]
    ANS --> M2[Answer + abstention metrics]
    REF --> M2
    M1 --> LB[Leaderboard + threshold sweep]
    M2 --> LB
```

```
ragtest/
  text.py        tokenising, stop words, light stemming, sentence split
  chunking.py    four chunking strategies
  retrievers.py  BM25, TF-IDF cosine, reciprocal rank fusion
  reader.py      extractive reader, abstention, unsupported-number check, optional Ollama reader
  lab.py         grid, metrics, threshold sweep, per-question trace, reports
tests/           dataset integrity, chunking keeps every answer intact, retriever sanity, metric bounds,
                 threshold monotonicity, determinism, regression floor
```

## Honest limits

- 34 questions and 6 documents: big enough to show trade-offs, far too small for confident comparisons. A 1-question change moves answer accuracy by about 3 points.
- Lexical retrieval only. There is no embedding retriever in this repo, so "hybrid" means two lexical methods fused, not lexical plus dense.
- Answer correctness is "the gold answer string appears in the answer sentence". It cannot judge paraphrased answers.
- All documents are fictional; no real company policy or user data is involved.

## How it relates to my other projects

[agentops-platform](https://github.com/adilhosayn/agentops-platform) is an application (a RAG support agent with tool actions, approvals and run logs). This repo is the experiment side: a standalone harness for comparing retrieval and refusal settings before choosing them for an application like that.
