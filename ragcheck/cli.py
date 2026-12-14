"""ragcheck: measure whether your retriever finds the right passage, and whether it can tell when the answer is not there."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .evaluate import evaluate


def _fmt(r: dict) -> str:
    ret, ab = r["retrieval"], r["abstention"]
    lines = [f"ragcheck {r['retriever']}: {r['n_chunks']} chunks (size {r['chunk_size']}, overlap {r['overlap']}), {r['n_questions']} questions"]
    lines.append("  retrieval (is the evidence in the top k chunks?), 95% interval over questions:")
    for k, v in ret["hit_rate"].items():
        lines.append(f"    hit@{k:<3} {v['value']:.3f}   [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
    lines.append(f"    MRR     {ret['mrr']:.3f}   ({ret['n_answerable']} answerable questions)")
    if ab["n_unanswerable"]:
        if ab["threshold"] is None:
            lines.append("  abstention: no answerable questions to calibrate against")
        else:
            lines.append(f"  abstention ({ab['n_unanswerable']} unanswerable questions): signal AUROC {ab['auroc']} (0.5 = useless, 1.0 = perfect)")
            lines.append(f"    refuse when match signal < {ab['threshold']}: keeps {ab['answerable_kept']:.0%} of answerable, refuses {ab['unanswerable_refused']:.0%} of unanswerable")
    else:
        lines.append("  abstention: not tested (add questions with \"answerable\": false)")
    for m in r["misses"][:5]:
        lines.append(f"  miss: {m['question'][:80]!r} (evidence first seen at rank {m['found_at_rank']}, top chunk {m['top_chunk']})")
    lines += [f"  warning: {w}" for w in r["warnings"]]
    return "\n".join(lines)


def _flat(r: dict) -> dict:
    d = {f"hit@{k}": v["value"] for k, v in r["retrieval"]["hit_rate"].items()}
    d["mrr"] = r["retrieval"]["mrr"]
    d["refused"] = r["abstention"]["unanswerable_refused"]
    d["auroc"] = r["abstention"]["auroc"]
    return d


def _check(r: dict, fail_under: list[str], baseline: dict | None) -> list[str]:
    problems, flat = [], _flat(r)
    for spec in fail_under:
        key, _, val = spec.partition("=")
        if key not in flat or not val:
            problems.append(f"bad --fail-under {spec!r}; use one of {', '.join(flat)} like hit@5=0.8")
        elif flat[key] is None or flat[key] < float(val):
            problems.append(f"{key} = {flat[key]} is under the required {val}")
    if baseline:
        for k, v in baseline["retrieval"]["hit_rate"].items():
            now = r["retrieval"]["hit_rate"].get(k)
            if now and now["value"] < v["ci95"][0]:
                problems.append(f"regression: hit@{k} fell to {now['value']} (baseline {v['value']}, its 95% interval starts at {v['ci95'][0]})")
    return problems


def cmd_run(a) -> int:
    r = evaluate(a.docs, a.questions, a.retriever, tuple(a.k), a.chunk_size, a.overlap)
    baseline = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
    problems = _check(r, a.fail_under or [], baseline)
    if a.save:
        Path(a.save).write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(json.dumps({**r, "problems": problems}, indent=2) if a.json else _fmt(r))
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    return 1 if problems else 0


def cmd_sweep(a) -> int:
    rows = []
    for size in a.chunk_sizes:
        r = evaluate(a.docs, a.questions, a.retriever, tuple(a.k), size, min(a.overlap, size // 4))
        rows.append({"chunk_size": size, "n_chunks": r["n_chunks"], **_flat(r)})
    if a.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'size':>6} {'chunks':>7} " + " ".join(f"{k:>7}" for k in rows[0] if k not in ('chunk_size', 'n_chunks')))
        for row in rows:
            print(f"{row['chunk_size']:>6} {row['n_chunks']:>7} " + " ".join(f"{(row[k] if row[k] is not None else float('nan')):>7.3f}" for k in row if k not in ('chunk_size', 'n_chunks')))
        print("note: differences smaller than the 95% intervals from `ragcheck run` are noise; with few questions, prefer the simpler setting.")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="ragcheck", description="Check a RAG retriever without calling an LLM: does it find the evidence, and does it know when the answer is missing?")
    p.add_argument("--version", action="version", version=f"ragcheck {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("docs", help="folder of .txt / .md / .pdf documents")
        sp.add_argument("questions", help="JSONL: {question, evidence, [source], [answerable]}")
        sp.add_argument("--retriever", choices=["bm25", "embed", "hybrid", "bm25+rerank", "hybrid+rerank"], default="bm25")
        sp.add_argument("-k", type=int, nargs="+", default=[1, 3, 5, 8])
        sp.add_argument("--overlap", type=int, default=250)
        sp.add_argument("--json", action="store_true")

    r = sub.add_parser("run", help="evaluate once")
    common(r)
    r.add_argument("--chunk-size", type=int, default=1250)
    r.add_argument("--fail-under", nargs="+", metavar="METRIC=VALUE", help="exit 1 if a metric is lower, e.g. hit@5=0.8 mrr=0.6 refused=0.7")
    r.add_argument("--save", help="write the full result to this JSON file")
    r.add_argument("--baseline", help="a result saved earlier with --save; exit 1 if hit rates fell below its interval")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("sweep", help="compare chunk sizes")
    common(s)
    s.add_argument("--chunk-sizes", type=int, nargs="+", default=[400, 800, 1250, 2000])
    s.set_defaults(fn=cmd_sweep)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
