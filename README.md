# RAG evaluation notebooks

Two small notebooks that test a retrieval-augmented (RAG) chatbot against the same model answering with no retrieval. Both run in Google Colab with a Gemini API key stored in Colab Secrets as GOOGLE_API_KEY (no key is stored in the notebooks).

## Run it
1. Open a notebook in Google Colab and add your Gemini key as a Colab secret named `GOOGLE_API_KEY`.
2. Run all cells. The first cell installs what it needs: `langchain-community`, `langchain-text-splitters`, `langchain-google-genai`, `chromadb` and `sentence-transformers` (the physics notebook also needs `pypdf`).

## How the test works
1. Auto-generate 20 questions (with reference answers) from random chunks of the documents.
2. Answer each question three ways.
3. Grade each answer with an LLM as CORRECT / WRONG / UNKNOWN ("I don't know").

Setup: chunks of 1250 characters with 250 overlap, all-MiniLM-L6-v2 embeddings, Chroma, gemini-3.5-flash-lite.

## 1. Meeting transcript chatbot (meeting_summarizer_eval.ipynb)
Public AMI meeting transcript from the QMSum dataset (MIT licence).

| Setup | Correct | Wrong | Said "I don't know" |
|---|---|---|---|
| Model alone, no transcript | 0 | 0 | 20 |
| Chatbot, 5 chunks | 16 | 2 | 2 |
| Chatbot, 8 chunks | 17 | 2 | 1 |

## 2. Physics papers chatbot (physics_rag_eval.ipynb)
Four open-access arXiv papers (topological insulators, quantum spin liquids, time-crystalline order, anyons): 126 pages, 607 chunks. Answers show the paper and page.

| Setup | Correct | Wrong or invented | Said "I don't know" |
|---|---|---|---|
| Model alone, forced to answer | 12 | 8 | 0 |
| Chatbot, 5 chunks | 19 | 0 | 1 |
| Chatbot, 8 chunks | 19 | 0 | 1 |

## Limits
- Only 20 questions per notebook; 5 vs 8 chunks differ by at most one question.
- Questions are generated from the same chunks the chatbot searches, and the grader is the same model family, so treat the numbers as a sanity check, not a benchmark.
- In the meeting test the baseline was allowed to say "I don't know", so it does not measure hallucination. The physics baseline was forced to answer.
- Run once with a single random seed.

## `ragcheck`: a daily-use retrieval check (no LLM, no API key)

The notebooks above grade final answers with an LLM, which is slow, costs quota and is noisy at 20 questions. Most RAG failures are retrieval failures, so `ragcheck` measures that part directly, in about a second, and can run on every change.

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

BM25 is the built-in retriever; `--retriever embed` uses the same all-MiniLM-L6-v2 model as the notebooks, `--retriever hybrid` fuses the two (reciprocal-rank fusion), and `bm25+rerank` or `hybrid+rerank` re-orders the top 20 with a cross-encoder (needs `ragcheck[embed]`). This does not replace the LLM-graded notebooks: it checks retrieval, not whether the generated answer is faithful.

### The two corpora are studied separately

* **Meeting transcript** (the focus, and the harder one): [examples/meeting/README.md](examples/meeting/README.md). Retrieval from informal speech is much weaker. Tuning set, a separate held-out set, four retrievers, chunk sizes, and an honest list of what still fails. A reranker lifts the right-chunk-first rate from 43% to 82%.
* **Physics papers**: [examples/physics/README.md](examples/physics/README.md). Retrieval from clean text is easy (BM25 hit@5 of 1.00).

Both read their own question files; neither depends on the other.
