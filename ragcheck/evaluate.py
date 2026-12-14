from __future__ import annotations

from datetime import datetime, timezone

from . import __version__
from .docs import load_chunks
from .metrics import abstention_report, first_hit_rank, load_questions, retrieval_report
from .retrieval import build

MIN_RELIABLE = 30


def evaluate(docs_dir, questions_path, retriever="bm25", ks=(1, 3, 5, 8), size=1250, overlap=250) -> dict:
    chunks = load_chunks(docs_dir, size, overlap)
    qs = load_questions(questions_path)
    ret = build(retriever, chunks)
    kmax = max(ks)
    ranks, pos, neg, misses = [], [], [], []
    for q in qs:
        ranked, signal = ret.search(q["question"], kmax)
        if q["answerable"]:
            r = first_hit_rank(chunks, ranked, q)
            ranks.append(r)
            pos.append(signal)
            if r is None or r > min(ks):
                misses.append({"question": q["question"], "found_at_rank": r, "top_chunk": f"{chunks[ranked[0]].source}#{chunks[ranked[0]].index}"})
        else:
            neg.append(signal)
    unreliable = []
    if len(ranks) < MIN_RELIABLE:
        unreliable.append(f"only {len(ranks)} answerable questions (under {MIN_RELIABLE}): intervals are wide, treat numbers as a smoke test")
    if neg and len(neg) < 15:
        unreliable.append(f"only {len(neg)} unanswerable questions: the refusal numbers are rough")
    return {"ragcheck_version": __version__, "when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "retriever": ret.name,
            "chunk_size": size, "overlap": overlap, "n_chunks": len(chunks), "n_questions": len(qs),
            "retrieval": retrieval_report(ranks, list(ks)), "abstention": abstention_report(pos, neg), "misses": misses[:10], "warnings": unreliable}
