"""Download the four open-access arXiv papers the physics notebook uses and write them as text for ragcheck.
    pip install pypdf
    python examples/physics/fetch.py corpora/physics
    ragcheck run corpora/physics examples/physics/questions.jsonl
Nothing from the papers is stored in this repository."""
import io
import sys
import urllib.request
from pathlib import Path

PAPERS = {"p0_hasan_kane_topological_insulators": "https://arxiv.org/pdf/1002.3895",
          "p1_savary_balents_quantum_spin_liquids": "https://arxiv.org/pdf/1601.03742",
          "p2_google_time_crystalline": "https://arxiv.org/pdf/2107.13571",
          "p3_kitaev_anyons": "https://arxiv.org/pdf/quant-ph/9707021"}



def main(out: Path):
    from pypdf import PdfReader
    out.mkdir(parents=True, exist_ok=True)
    for name, url in PAPERS.items():
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read()
        text = "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        (out / f"{name}.txt").write_text(text, encoding="utf-8")




if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "corpora/physics")
    main(dest)
    print("wrote", dest)
