# ragcheck: check a RAG retriever without an LLM

Does your retriever find the right passage, and does it know when the answer is not there? Hit rate, MRR and abstention with 95% intervals, one command, fit for CI.

Notebooks that grade final answers with an LLM are slow, cost quota and are noisy at 20 questions. Most RAG failures are retrieval failures, so `ragcheck` measures that part directly, in about a second, with no LLM and no API key, and can run on every change.

```bash
pip install "git+https://github.com/yogo8347/rag-evaluations"        # add [pdf] for PDFs, [embed] for sentence-transformers
ragcheck run docs/ questions.jsonl                                   # hit@k, MRR, abstention, with 95% intervals
ragcheck run docs/ questions.jsonl --fail-under hit@5=0.85 mrr=0.6   # exit code 1 if quality drops: use it in CI
ragcheck run docs/ questions.jsonl --save base.json                  # later: --baseline base.json fails on a real regression
ragcheck sweep docs/ questions.jsonl --chunk-sizes 400 800 1250      # compare chunking choices
```

`questions.jsonl` has one question per line: `{"question": "...", "evidence": "a short phrase the right passage contains", "source": "file.txt"}`. Because correctness is judged by the evidence phrase, you can change chunk size, overlap or retriever and compare fairly. Add `"answerable": false` (no evidence needed) for questions the documents cannot answer.

What it reports:
* **hit@k and MRR**: is the evidence in the top k chunks, and how high does it rank? Each hit rate comes with a bootstrap 95% interval, so a 16 versus 17 difference is shown to be noise.
* **Abstention**: for questions with no answer in the documents, how well the retriever's match signal separates them from answerable ones (AUROC), and a threshold below which your chatbot should say "I don't know", with what it would keep and refuse. The demo shows the signal is useful but imperfect: refusing 75% of unanswerable questions costs 13% of answerable ones.
* **Warnings** when there are too few questions to trust the numbers.

`examples/` holds a small fictional handbook with 23 answerable and 8 unanswerable questions. It is a smoke test, not a benchmark: 5 chunks is easy to search. Real use needs your own documents and 30+ questions (more is better). CI runs the tool on the demo and enforces a quality bar; 16 tests cover chunking, BM25, the metrics, the command line, and a deliberately broken retriever (the metrics must fall when retrieval is broken).

BM25 is the built-in retriever; `--retriever embed` uses the same all-MiniLM-L6-v2 model as the notebooks, `--retriever hybrid` fuses the two (reciprocal-rank fusion), and `bm25+rerank` or `hybrid+rerank` re-orders the top 20 with a cross-encoder (needs `ragcheck[embed]`). It checks retrieval, not whether the generated answer is faithful.

## Projects that use it

* **[meeting-assistant](https://github.com/yogo8347/meeting-assistant)**: speech to text, speaker ID, summary and chatbot for meetings. Its [retrieval study](https://github.com/yogo8347/meeting-assistant/tree/main/evaluation/retrieval_study) used ragcheck to find that a cross-encoder reranker lifts the right-chunk-first rate on a meeting transcript from 43% to 82% (held-out questions).
* **[physics-rag-eval](https://github.com/yogo8347/physics-rag-eval)**: a physics-paper chatbot. Clean text is easy to search (BM25 hit@5 of 1.00).

The two earlier Colab notebooks (meeting and physics) now live in those repositories.
