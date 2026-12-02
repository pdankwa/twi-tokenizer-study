#!/usr/bin/env python3
"""Download the FLORES+ Twi test sentences (Asante and Akuapem) as plain text.

FLORES+ is gated: make a free Hugging Face account, accept the terms at
https://huggingface.co/datasets/openlanguagedata/flores_plus and log in with
`hf auth login` first.

    python get_flores.py
    python tokenizer_analyzer.py --test-file data/flores_asante.txt data/flores_akuapem.txt

Writes data/flores_asante.txt and data/flores_akuapem.txt (the 1,012 "devtest"
sentences, one per line). The data/ folder is not committed to Git.
"""
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "openlanguagedata/flores_plus"
FILES = {"asante": "devtest/twi_Latn_asan1239.jsonl", "akuapem": "devtest/twi_Latn_akua1239.jsonl"}


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    for dialect, name in FILES.items():
        path = hf_hub_download(REPO, name, repo_type="dataset")
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        out = out_dir / f"flores_{dialect}.txt"
        out.write_text("\n".join(r["text"].strip() for r in rows) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows):,} sentences to {out}")


if __name__ == "__main__":
    main()
