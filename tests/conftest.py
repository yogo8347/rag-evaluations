import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOPICS = ["glacier", "violin", "volcano", "tulip", "submarine", "telescope", "saffron", "monsoon", "origami", "lighthouse",
          "mosaic", "falcon", "compass", "basalt", "marimba", "orchard", "quartz", "cactus", "harpoon", "ferry"]


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    """20 documents, each about one distinctive topic with one unique, checkable fact, plus shared filler."""
    root = tmp_path_factory.mktemp("rag")
    docs = root / "docs"
    docs.mkdir()
    filler = "This general paragraph discusses everyday matters such as weather, travel plans and the price of bread. " * 6
    rows = []
    for i, t in enumerate(TOPICS):
        fact = f"The {t} registry code is {100 + i * 7}-{t[:3].upper()}"
        (docs / f"{t}.txt").write_text(f"{filler}\n\n{fact}.\n\n{filler}\n\nThe {t} is described in detail here. {filler}", encoding="utf-8")
        rows.append({"question": f"What is the registry code of the {t}?", "evidence": f"{t} registry code is {100 + i * 7}", "source": f"{t}.txt"})
    for q in ["Who won the chess championship last year?", "What is the boiling point of mercury?", "Which planet has the most moons?"]:
        rows.append({"question": q, "answerable": False})
    qpath = root / "q.jsonl"
    qpath.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return docs, qpath
