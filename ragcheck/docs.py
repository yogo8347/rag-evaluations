"""Load a folder of documents into chunks. .txt and .md always; .pdf if pypdf is installed (pip install ragcheck[pdf])."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_text


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support needs pypdf:  pip install 'ragcheck[pdf]'") from exc
        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def load_chunks(folder, size=1250, overlap=250) -> list[Chunk]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"documents folder not found: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"})
    chunks = [Chunk(str(f.relative_to(folder)).replace("\\", "/"), i, c) for f in files for i, c in enumerate(chunk_text(read_file(f), size, overlap))]
    if not chunks:
        raise ValueError(f"no .txt, .md or .pdf text found in {folder}")
    return chunks
