# Physics papers: retrieval check

Four open-access arXiv papers (topological insulators, quantum spin liquids, time-crystalline order, anyons), 587 chunks of 1250 characters. This corpus is separate from the meeting study (see `../meeting/`); the two share only the `ragcheck` tool.

```bash
pip install pypdf
python examples/physics/fetch.py corpora/physics          # downloads the papers and extracts text; nothing is stored in this repo
ragcheck run corpora/physics examples/physics/questions.jsonl
```

`questions.jsonl`: 30 answerable questions (an evidence phrase from the text) and 10 unanswerable ones.

| Retriever | hit@1 | hit@3 | hit@5 | hit@8 | MRR | Refuses unanswerable (88% to 90% of answerable kept) |
|---|---|---|---|---|---|---|
| BM25, 1250 characters | 0.70 | 0.97 | 1.00 | 1.00 | 0.83 | 70% (AUROC 0.90) |

* Clean written text is easy to search: the evidence is in the top 3 chunks for 97% of questions. This agrees with the notebook, where 5 and 8 chunks both gave 19 of 20 correct.
* Chunk size from 400 to 2000 characters changes hit@5 only from 0.93 to 1.00, inside the noise.
* A similarity cut-off alone still lets about 30% of unanswerable questions through.
* Limits: questions written by one author after reading sampled passages (wording close to the text, which favours keyword search); embedding and hybrid retrieval were deliberately not run on this corpus; only 4 papers.
