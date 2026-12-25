"""Retrieval metrics with honest uncertainty, and an abstention (I-don't-know) threshold. No LLM calls."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .docs import Chunk, words

def norm(s: str) -> str:
    return " ".join(words(s))


def load_questions(path) -> list[dict]:
    """JSONL, one question per line: {"question": ..., "evidence": "short phrase that must be in the right chunk", "source": optional file,
    "answerable": optional bool (default true; false = the documents do NOT contain the answer)}"""
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {n}: not valid JSON ({exc.msg})") from exc
        if not r.get("question"):
            raise ValueError(f"{path} line {n}: missing 'question'")
        r.setdefault("answerable", True)
        if r["answerable"] and not r.get("evidence"):
            raise ValueError(f"{path} line {n}: answerable questions need an 'evidence' phrase (use \"answerable\": false for out-of-scope ones)")
        if r["answerable"] and not norm(r["evidence"]):
            raise ValueError(f"{path} line {n}: 'evidence' has no letters or digits, so it would match every chunk")
        rows.append(r)
    if not rows:
        raise ValueError(f"{path} has no questions")
    return rows


def is_hit(chunk: Chunk, q: dict) -> bool:
    if q.get("source") and chunk.source != q["source"]:
        return False
    return norm(q["evidence"]) in norm(chunk.text)


def first_hit_rank(chunks, ranked, q) -> int | None:
    for r, i in enumerate(ranked, 1):
        if is_hit(chunks[i], q):
            return r
    return None


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def retrieval_report(ranks: list[int | None], ks: list[int]) -> dict:
    out = {"n_answerable": len(ranks), "hit_rate": {}, "mrr": None}
    for k in ks:
        hits = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        lo, hi = bootstrap_ci(hits)
        out["hit_rate"][str(k)] = {"value": round(float(np.mean(hits)), 3) if hits else None, "ci95": [round(lo, 3), round(hi, 3)]}
    rr = [1 / r if r else 0.0 for r in ranks]
    out["mrr"] = round(float(np.mean(rr)), 3) if rr else None
    return out


def auroc(pos, neg) -> float | None:
    """P(random answerable question scores higher than a random unanswerable one); 0.5 = no separation."""
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def abstention_report(pos, neg, answerable_keep=0.9) -> dict:
    """Pick the highest threshold that still lets `answerable_keep` of answerable questions through, then report how many
    unanswerable questions it correctly refuses. pos/neg are the retriever signals of answerable/unanswerable questions."""
    out = {"n_unanswerable": len(neg), "auroc": None, "threshold": None, "answerable_kept": None, "unanswerable_refused": None}
    if not len(neg):
        return out
    out["auroc"] = round(auroc(pos, neg), 3) if len(pos) else None
    if len(pos):
        t = float(np.quantile(pos, 1 - answerable_keep))
        out.update(threshold=round(t, 3), answerable_kept=round(float((np.asarray(pos) >= t).mean()), 3),
                   unanswerable_refused=round(float((np.asarray(neg) < t).mean()), 3))
    return out
