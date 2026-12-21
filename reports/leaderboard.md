# RAG eval lab leaderboard

34 questions (29 answerable, 5 unanswerable) over 6 documents. Abstention threshold 0.5.

| Chunking | Retriever | Chunks | Hit@1 | Hit@3 | MRR@5 | Answer acc. | False abstain | Correct abstain | End-to-end |
|---|---|---|---|---|---|---|---|---|---|
| fixed-80w | bm25 | 11 | 97% | 100% | 0.98 | 76% | 14% | 60% | **74%** |
| fixed-80w | hybrid-rrf | 11 | 97% | 100% | 0.98 | 76% | 14% | 60% | **74%** |
| paragraph | bm25 | 29 | 97% | 100% | 0.98 | 72% | 17% | 80% | **74%** |
| paragraph | tfidf | 29 | 97% | 100% | 0.98 | 72% | 17% | 80% | **74%** |
| paragraph | hybrid-rrf | 29 | 97% | 100% | 0.98 | 72% | 17% | 80% | **74%** |
| fixed-80w | tfidf | 11 | 90% | 100% | 0.95 | 76% | 14% | 60% | **74%** |
| sentence-2 | bm25 | 24 | 97% | 100% | 0.98 | 72% | 17% | 60% | **71%** |
| sentence-2 | hybrid-rrf | 24 | 97% | 100% | 0.98 | 72% | 17% | 60% | **71%** |
| sentence-2 | tfidf | 24 | 97% | 97% | 0.97 | 72% | 17% | 60% | **71%** |
| fixed-40w | bm25 | 19 | 86% | 100% | 0.93 | 66% | 21% | 60% | **65%** |
| fixed-40w | tfidf | 19 | 86% | 100% | 0.93 | 66% | 21% | 60% | **65%** |
| fixed-40w | hybrid-rrf | 19 | 86% | 100% | 0.93 | 66% | 21% | 60% | **65%** |

## Abstention threshold sweep: fixed-80w + bm25

| Threshold | Answer acc. | False abstain | Correct abstain | End-to-end |
|---|---|---|---|---|
| 0.0 | 86% | 0% | 20% | 76% |
| 0.25 | 86% | 0% | 40% | 79% |
| 0.4 | 76% | 10% | 60% | 74% |
| 0.5 | 76% | 14% | 60% | 74% |
| 0.6 | 66% | 28% | 80% | 68% |
| 0.75 | 45% | 52% | 100% | 53% |
