"""Download the meeting transcript the notebook uses (AMI via QMSum, MIT licence) and write it for ragcheck.
    python examples/meeting/fetch.py corpora/meeting
    ragcheck run corpora/meeting examples/meeting/dev_questions.jsonl --retriever hybrid
Nothing from the corpus is stored in this repository."""
import json
import re
import sys
import urllib.request
from pathlib import Path

QMSUM = "https://raw.githubusercontent.com/Yale-LILY/QMSum/main/data/Product/jsonl/train.jsonl"

def main(out: Path):
    rows = [json.loads(line) for line in urllib.request.urlopen(QMSUM, timeout=120).read().decode().splitlines() if line.strip()]
    rows.sort(key=lambda d: -sum(len(x["content"]) + len(x["speaker"]) + 3 for x in d["meeting_transcripts"]))
    t = "\n".join(f"{x['speaker']}: {x['content']}" for x in rows[3]["meeting_transcripts"])        # same meeting as the notebook
    t = re.sub(r"\{(vocalsound|disfmarker|gap|pause|nonvocalsound|comment)\}", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(line.strip() for line in t.split("\n") if re.sub(r"^[^:]*:", "", line).strip(" .,"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.txt").write_text(t, encoding="utf-8")




if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "corpora/meeting")
    main(dest)
    print("wrote", dest)
