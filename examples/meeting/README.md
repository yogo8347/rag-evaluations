# Meeting transcript: retrieval study

One long, informal AMI product-design meeting (four speakers, 59,600 characters, the same transcript as `meeting_summarizer_eval.ipynb`). Speech is repetitive and full of fragments ("I I think uh ..."), so one fact is spread over many similar chunks. This is the corpus where retrieval is weakest.

```bash
python examples/meeting/fetch.py corpora/meeting          # downloads the public transcript; nothing is stored in this repo
pip install "ragcheck[embed] @ git+https://github.com/yogo8347/rag-evaluations"
ragcheck run corpora/meeting examples/meeting/heldout_questions.jsonl --retriever hybrid
```

## How it was evaluated (and why the numbers can be trusted)
* `dev_questions.jsonl`: 24 answerable and 10 unanswerable questions. Every setup (chunk size, neighbour expansion, turn-based chunking, retriever) was explored on these only.
* `heldout_questions.jsonl`: 28 answerable and 8 unanswerable questions, written afterwards from passages not used for the first set, with no overlap (a test checks this). The retriever, chunk size and settings were fixed in advance and scored **once**.
* Correct means the chunk contains the evidence phrase for the question, so no LLM grader is involved.

## Results (1250-character chunks, 250 overlap; 95% intervals in brackets)

| Retriever | Questions | hit@1 | hit@5 | hit@8 | MRR |
|---|---|---|---|---|---|
| BM25 | tuning (24) | 0.62 | 0.75 | 0.88 | 0.70 |
| Embeddings | tuning (24) | 0.50 | 0.83 | 0.88 | 0.65 |
| Hybrid | tuning (24) | 0.50 | 0.88 | 0.92 | 0.66 |
| BM25 | **held out (28)** | 0.43 | 0.89 [0.75, 1.00] | 0.89 | 0.62 |
| Embeddings | **held out (28)** | 0.36 | 0.68 [0.50, 0.86] | 0.79 | 0.49 |
| Hybrid | **held out (28)** | 0.46 | 0.86 [0.71, 0.96] | 0.89 | 0.63 |
| BM25 | all 52 | 0.52 | 0.83 [0.71, 0.92] | 0.89 | 0.66 |
| Embeddings | all 52 | 0.42 | 0.75 [0.64, 0.86] | 0.83 | 0.57 |
| Hybrid | all 52 | 0.48 | 0.86 [0.77, 0.96] | 0.90 [0.83, 0.98] | 0.64 |
| BM25 + reranker | tuning (24) | 0.83 | 0.92 | 1.00 | 0.86 |
| BM25 + reranker | **held out (28)** | **0.82** [0.68, 0.93] | **0.93** [0.82, 1.00] | 0.96 | **0.87** |
| Hybrid + reranker | **held out (28)** | **0.82** [0.68, 0.93] | **0.93** [0.82, 1.00] | 0.93 | **0.87** |
| **BM25 + reranker** | all 52 | **0.83** [0.71, 0.92] | **0.92** [0.85, 0.98] | **0.98** [0.94, 1.00] | **0.87** |
| Hybrid + reranker | all 52 | 0.83 [0.71, 0.92] | 0.94 [0.86, 1.00] | 0.94 [0.86, 1.00] | 0.86 |

The two reranker rows were run once each, with settings fixed beforehand (first-stage top 20, model `cross-encoder/ms-marco-MiniLM-L-6-v2`, about 90 MB). Nothing was tuned on either question set. The held-out questions had already been used to score the three plain retrievers, so treat the reranker's held-out numbers as strong evidence, not as a fresh test: a third question set would settle it.

## What this shows
0. **A reranker is the first change that clearly helps.** On the held-out questions the right chunk is first for 82% of questions, against 43% for BM25 (intervals 0.68 to 0.93 against 0.25 to 0.61, no overlap), and MRR rises from 0.62 to 0.87. The cross-encoder reads the question and each candidate together, so it handles the paraphrases that keyword matching and small embeddings miss. Use `--retriever bm25+rerank`. Hybrid first-stage added nothing on top of it. Cost: a second model to download and about a second extra per question on a CPU.
1. **Hybrid is the safest choice but not a breakthrough.** On the held-out questions it did not beat plain BM25 (hit@5 0.86 against 0.89; the intervals overlap completely). Pooled over all 52 it is slightly ahead at 5 and 8 chunks (0.86 and 0.90 against 0.83 and 0.89), also within the noise. I would use it because it was never clearly the worst, not because it was proven the best.
2. **Embeddings alone are the weakest here** (held-out hit@5 0.68). The small all-MiniLM-L6-v2 model handles informal, fragmentary speech worse than keyword matching. It is the best at one thing, below.
3. **Tuning numbers were pessimistic and unstable.** BM25 scored 0.75 hit@5 on the tuning set and 0.89 on the held-out one: with 24 to 28 questions, the question set alone moves the result by 10+ points. Do not read a gap smaller than the intervals as a real difference.
4. **Chunk size matters here, unlike for the papers.** BM25 over all 52 questions: 400 characters hit@5 0.69, 800 gives 0.81, 1250 gives 0.83, 2000 gives 0.85. Small chunks lose the surrounding turns that make a fact understandable. Nothing was gained from the options that looked promising: splitting by speaker turns (3, 5, 8 or 12 turns), or adding neighbouring chunks to every hit, were no better than plain character chunks at the same amount of returned text.
5. **Before reranking, about 1 question in 10 was never found.** These questions use different words from the transcript ("power sources" for "kinetic, solar cells, hand dynamo"). With the reranker, 98% of questions have the evidence in the top 8 chunks. The remaining miss is a first-stage miss: the right chunk was not in the top 20 candidates.

## Can it say "I don't know"?
Better with the reranker: its score separates answerable from unanswerable questions with AUROC 0.92 over all 52 (0.875 held out, where BM25's own signal was 0.54). Keeping 88% of answerable questions it refuses 72% of unanswerable ones (50% on the held-out set). Still not safe alone: 1 in 4 unanswerable questions gets through.

Before reranking:
On the 18 unanswerable questions (both sets) the retrievers' match signal separates them from answerable ones only moderately: AUROC 0.71 (BM25), 0.82 (embeddings), 0.81 (hybrid). Keeping 88% of answerable questions, the hybrid refuses 44% of unanswerable ones, BM25 28%. On the held-out set alone BM25's signal is useless (AUROC 0.54: the unanswerable questions mention "remote", "battery", "budget", all words in the transcript). **A similarity cut-off is not enough: the chatbot's prompt must also tell it to refuse when the passages do not contain the answer.** The unanswerable sets are small (10 and 8), so these numbers are rough.

## Limits
One meeting, four speakers; questions written by one author (an AI assistant) near the text; small samples. Treat this as a baseline for one meeting, not as a benchmark. The next steps are a third question set, more meetings, and a stronger reranker.
