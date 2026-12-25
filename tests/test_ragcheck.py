import json

import numpy as np
import pytest

from ragcheck import metrics
from ragcheck.chunking import chunk_text
from ragcheck.cli import main
from ragcheck.docs import Chunk, load_chunks
from ragcheck.evaluate import evaluate
from ragcheck.retrieval import BM25, Hybrid, Rerank, rerank_order, tokenize


# ---- chunking ----
def test_chunks_respect_size_and_cover_all_text():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = chunk_text(text, 300, 60)
    assert all(len(c) <= 300 + 60 for c in chunks) and len(chunks) > 5
    assert {f"word{i}" for i in range(2000)} <= set(" ".join(chunks).split())     # nothing dropped


def test_overlap_repeats_text_between_neighbours():
    chunks = chunk_text(" ".join(f"w{i}" for i in range(600)), 200, 50)
    assert any(set(a.split()[-3:]) & set(b.split()[:8]) for a, b in zip(chunks, chunks[1:]))


def test_chunking_rejects_bad_settings_and_handles_tiny_text():
    with pytest.raises(ValueError):
        chunk_text("x", 100, 100)
    assert chunk_text("short text", 100, 10) == ["short text"] and chunk_text("   ", 100, 10) == []


# ---- documents ----
def test_loader_reads_folder_and_rejects_empty_or_missing(tmp_path, corpus):
    assert len(load_chunks(corpus[0], 500, 50)) > 20
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "nope")
    (tmp_path / "e").mkdir()
    with pytest.raises(ValueError):
        load_chunks(tmp_path / "e")


# ---- BM25 ----
def test_bm25_finds_the_chunk_with_the_rare_word():
    cs = [Chunk("a", 0, "cats and dogs and weather"), Chunk("b", 0, "the zeppelin hangar opens at noon"), Chunk("c", 0, "weather and bread prices")]
    top, signal = BM25(cs).search("when does the zeppelin hangar open", 2)
    assert top[0] == 1 and signal > 0.5


def test_signal_is_low_when_nothing_matches():
    cs = [Chunk("a", 0, "cats and dogs"), Chunk("b", 0, "weather and bread")]
    assert BM25(cs).search("quantum chromodynamics lattice", 1)[1] == 0.0
    assert "the" not in tokenize("the Cat")


# ---- metrics ----
def test_auroc_known_values():
    assert metrics.auroc([3, 4], [1, 2]) == 1.0 and metrics.auroc([1, 2], [3, 4]) == 0.0 and metrics.auroc([1, 1], [1, 1]) == 0.5
    assert metrics.auroc([], [1]) is None


def test_retrieval_report_arithmetic_and_interval():
    r = metrics.retrieval_report([1, 2, None, 5], [1, 3, 5])
    assert r["hit_rate"]["1"]["value"] == 0.25 and r["hit_rate"]["3"]["value"] == 0.5 and r["hit_rate"]["5"]["value"] == 0.75
    assert r["mrr"] == round((1 + 0.5 + 0 + 0.2) / 4, 3)
    lo, hi = r["hit_rate"]["3"]["ci95"]
    assert lo <= 0.5 <= hi


def test_interval_narrows_with_more_questions():
    small = metrics.bootstrap_ci([1, 0] * 5)
    big = metrics.bootstrap_ci([1, 0] * 200)
    assert (big[1] - big[0]) < (small[1] - small[0])


def test_abstention_threshold_keeps_requested_share():
    pos = np.linspace(0.5, 1.0, 100)
    out = metrics.abstention_report(pos, [0.0, 0.1, 0.2, 0.9], answerable_keep=0.9)
    assert out["answerable_kept"] >= 0.89 and out["unanswerable_refused"] == 0.75 and out["auroc"] == 0.8     # 3 of 4 refused; 0.9 outranks 20% of answerable


def test_question_file_validation(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"question": "x"}\n')
    with pytest.raises(ValueError, match="evidence"):
        metrics.load_questions(p)
    p.write_text("not json\n")
    with pytest.raises(ValueError, match="valid JSON"):
        metrics.load_questions(p)
    p.write_text("")
    with pytest.raises(ValueError):
        metrics.load_questions(p)


# ---- end to end on a corpus where the right answer is known ----
def test_end_to_end_finds_evidence_and_refuses_off_topic(corpus):
    r = evaluate(*corpus, retriever="bm25", ks=(1, 3), size=600, overlap=100)
    assert r["retrieval"]["hit_rate"]["1"]["value"] >= 0.9 and r["retrieval"]["mrr"] >= 0.9
    assert r["abstention"]["auroc"] >= 0.9 and r["abstention"]["unanswerable_refused"] >= 0.66


def test_a_broken_retriever_is_caught(corpus, monkeypatch):
    """The point of the tool: if retrieval silently gets worse, the numbers must drop."""
    from ragcheck import retrieval
    monkeypatch.setattr(retrieval.BM25, "search", lambda self, q, k: (list(range(k)), 0.9))     # ignores the query
    r = evaluate(*corpus, retriever="bm25", ks=(1, 3), size=600, overlap=100)
    assert r["retrieval"]["hit_rate"]["3"]["value"] < 0.3 and r["abstention"]["auroc"] == 0.5


# ---- CLI ----
def test_cli_passes_and_fails_with_exit_codes(corpus, capsys, tmp_path):
    docs, q = corpus
    assert main(["run", str(docs), str(q), "--chunk-size", "600", "--fail-under", "hit@3=0.9"]) == 0
    assert main(["run", str(docs), str(q), "--chunk-size", "600", "--fail-under", "hit@3=1.01"]) == 1
    assert "FAIL" in capsys.readouterr().err
    assert main(["run", str(docs), str(q), "--fail-under", "nonsense=1"]) == 1


def test_cli_json_save_and_baseline_regression(corpus, capsys, tmp_path):
    docs, q = corpus
    base = tmp_path / "base.json"
    assert main(["run", str(docs), str(q), "--chunk-size", "600", "--save", str(base), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["problems"] == [] and base.exists()
    assert main(["run", str(docs), str(q), "--chunk-size", "600", "--baseline", str(base)]) == 0
    worse = json.loads(base.read_text())
    for v in worse["retrieval"]["hit_rate"].values():
        v["ci95"][0] = 1.01                                               # pretend the baseline was perfect
    base.write_text(json.dumps(worse))
    assert main(["run", str(docs), str(q), "--chunk-size", "600", "--baseline", str(base)]) == 1


def test_cli_sweep_and_errors(corpus, capsys):
    docs, q = corpus
    assert main(["sweep", str(docs), str(q), "--chunk-sizes", "300", "800", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["chunk_size"] for r in rows] == [300, 800] and rows[0]["n_chunks"] > rows[1]["n_chunks"]
    assert main(["run", "/no/such/dir", str(q)]) == 2


# ---- hybrid retrieval (reciprocal-rank fusion) ----
class _Fixed:
    def __init__(self, order, signal): self.order, self.signal = order, signal
    def search(self, q, k): return self.order[:k], self.signal


def test_hybrid_finds_what_either_retriever_finds():
    h = Hybrid(_Fixed([5, 1, 2, 3], 0.2), _Fixed([9, 8, 7, 6], 0.6))
    assert set(h.search("q", 2)[0]) == {5, 9}                       # each retriever's best choice survives fusion
    assert h.search("q", 2)[1] == pytest.approx(0.4)                # mean of the two signals


def test_hybrid_rewards_agreement():
    h = Hybrid(_Fixed([1, 2, 3], 0), _Fixed([4, 2, 5], 0))
    assert h.search("q", 1)[0] == [2]                               # chunk 2 is ranked by both


def test_hybrid_is_deterministic_on_ties():
    h = Hybrid(_Fixed([1, 2], 0), _Fixed([2, 1], 0))
    assert h.search("q", 2) == h.search("q", 2)


# ---- cross-encoder reranking (model stubbed: no download in CI) ----
class _StubModel:
    def predict(self, pairs, show_progress_bar=False):
        return [1.0 if "right" in text else 0.0 for _, text in pairs]


def _stub_rerank(first, texts, depth=3):
    r = Rerank.__new__(Rerank)
    r.first, r.depth, r.model, r.name = first, depth, _StubModel(), "stub+rerank"
    r.chunks = [Chunk("d", i, t) for i, t in enumerate(texts)]
    return r


def test_rerank_promotes_the_chunk_the_model_prefers():
    r = _stub_rerank(_Fixed([0, 1, 2], 0.0), ["wrong a", "wrong b", "the right one"])
    top, signal = r.search("q", 2)
    assert top[0] == 2 and signal == 1.0


def test_rerank_only_reorders_the_first_stage_candidates():
    r = _stub_rerank(_Fixed([0, 1, 2, 3], 0.0), ["a", "b", "c", "right but outside depth"], depth=3)
    assert 3 not in r.search("q", 3)[0]


def test_rerank_order_is_stable_on_ties():
    assert rerank_order([7, 8, 9], [0.5, 0.5, 0.9]) == [9, 7, 8]


# ---- non-English text ----
def test_non_latin_text_is_searched_and_never_counts_as_a_free_hit(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("दिल्ली भारत की राजधानी है।", encoding="utf-8")
    (docs / "b.txt").write_text("पानी सौ डिग्री पर उबलता है।", encoding="utf-8")
    q = tmp_path / "q.jsonl"
    q.write_text("\n".join(json.dumps({"question": "पानी कितनी डिग्री पर उबलता है?", "evidence": e}) for e in ["सौ डिग्री", "चाँद पर मानव"]), encoding="utf-8")
    report = evaluate(docs, q, ks=(1,))
    assert report["retrieval"]["hit_rate"]["1"]["value"] == 0.5      # the real phrase is found at rank 1, the absent one never
    assert tokenize("Café \ufb01le हिन्दी") == ["café", "file", "हिन्दी"]
    assert metrics.norm("Caf\u00e9") == metrics.norm("Cafe\u0301") != metrics.norm("Caf")


def test_evidence_without_letters_or_digits_is_rejected(tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"question": "what tolerance?", "evidence": "±"}), encoding="utf-8")
    with pytest.raises(ValueError, match="letters or digits"):
        metrics.load_questions(q)
