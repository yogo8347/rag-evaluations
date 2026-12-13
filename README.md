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

## License

Released under the [MIT License](LICENSE).
