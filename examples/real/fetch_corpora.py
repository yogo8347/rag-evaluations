"""Download the two public corpora the notebooks use and write them as text files for ragcheck.
    pip install pypdf
    python examples/real/fetch_corpora.py corpora
    ragcheck run corpora/meeting examples/real/meeting_questions.jsonl
    ragcheck run corpora/physics examples/real/physics_questions.jsonl
Sources: the AMI meeting transcript via QMSum (MIT licence) and four open-access arXiv papers. Nothing is stored in this repository."""
import json
import re
import sys
import urllib.request
from pathlib import Path

QMSUM = "https://raw.githubusercontent.com/Yale-LILY/QMSum/main/data/Product/jsonl/train.jsonl"
PAPERS = {"p0_hasan_kane_topological_insulators": "https://arxiv.org/pdf/1002.3895",
          "p1_savary_balents_quantum_spin_liquids": "https://arxiv.org/pdf/1601.03742",
          "p2_google_time_crystalline": "https://arxiv.org/pdf/2107.13571",
          "p3_kitaev_anyons": "https://arxiv.org/pdf/quant-ph/9707021"}


def meeting(out: Path):
    rows = [json.loads(line) for line in urllib.request.urlopen(QMSUM, timeout=120).read().decode().splitlines() if line.strip()]
    rows.sort(key=lambda d: -sum(len(x["content"]) + len(x["speaker"]) + 3 for x in d["meeting_transcripts"]))
    t = "\n".join(f"{x['speaker']}: {x['content']}" for x in rows[3]["meeting_transcripts"])        # same meeting as the notebook
    t = re.sub(r"\{(vocalsound|disfmarker|gap|pause|nonvocalsound|comment)\}", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(line.strip() for line in t.split("\n") if re.sub(r"^[^:]*:", "", line).strip(" .,"))
    (out / "meeting").mkdir(parents=True, exist_ok=True)
    (out / "meeting" / "transcript.txt").write_text(t, encoding="utf-8")


def physics(out: Path):
    from pypdf import PdfReader
    import io
    (out / "physics").mkdir(parents=True, exist_ok=True)
    for name, url in PAPERS.items():
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read()
        text = "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        (out / "physics" / f"{name}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "corpora")
    meeting(dest)
    physics(dest)
    print("wrote", dest)
