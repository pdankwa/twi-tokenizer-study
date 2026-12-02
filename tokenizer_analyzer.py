#!/usr/bin/env python3
"""How do subword tokenizers treat Akan (Twi)?

Compares pretrained multilingual tokenizers with BPE and Unigram tokenizers
trained on Akan text, using two verse-aligned Bible translations (Asante Twi
and Akuapem Twi) from eBible.org.

    python tokenizer_analyzer.py                 # full run
    python tokenizer_analyzer.py --skip-pretrained   # Akan-trained tokenizers only (offline)
    python tokenizer_analyzer.py --test-file flores.txt  # also test on your own text (one sentence per line)

Outputs go to results/: summary.csv, summary.md, examples.md, two PNG charts.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

# --------------------------------------------------------------------------- data

EDITIONS = {"asante": "twiasante", "akuapem": "twi"}  # dialect -> eBible id
ZIP_URL = "https://eBible.org/Scriptures/{id}_vpl.zip"

# Whole books held out for evaluation: narrative, wisdom, gospel, letters.
# Nothing from these books is seen when the Akan tokenizers are trained.
TEST_BOOKS = {"RUT", "EST", "JON", "PRO", "MRK", "ACT", "JAS"}

WORD_RE = re.compile(r"[^\W\d_]+(?:[’'ʼ\-][^\W\d_]+)*")
OPEN_VOWELS = "ɛɔƐƆ"  # the two Akan letters outside basic Latin


def ensure_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for dialect, eid in EDITIONS.items():
        xml_path = data_dir / f"{dialect}_vpl.xml"
        if xml_path.exists():
            continue
        print(f"Downloading {dialect} Bible from eBible.org ...")
        req = urllib.request.Request(ZIP_URL.format(id=eid), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        xml_path.write_bytes(z.read(f"{eid}_vpl.xml"))


def load_verses(data_dir: Path, dialect: str) -> list[tuple[str, str]]:
    """Return [(book_code, verse_text)] in canonical order."""
    root = ET.parse(data_dir / f"{dialect}_vpl.xml").getroot()
    out = []
    for v in root.iter("v"):
        text = unicodedata.normalize("NFC", (v.text or "").strip())
        if text:
            out.append((v.get("b"), text))
    return out


def load_text_file(path: Path) -> list[str]:
    """One sentence per line; blank lines and lines starting with # are skipped."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = unicodedata.normalize("NFC", line.strip())
        if line and not line.startswith("#"):
            lines.append(line)
    if not lines:
        raise SystemExit(f"{path} has no sentences")
    return lines


def split(verses: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    train = [t for b, t in verses if b not in TEST_BOOKS]
    test = [t for b, t in verses if b in TEST_BOOKS]
    return train, test


# --------------------------------------------------------------------------- tokenizers

@dataclass
class Tok:
    name: str
    kind: str            # "pretrained" or "akan-trained"
    algorithm: str
    vocab_size: int
    backend: object      # a `tokenizers.Tokenizer` or a `sentencepiece.SentencePieceProcessor`
    prefix_space: bool = False   # tokenizer needs " word" to see a word as it appears mid-sentence
    unk: str | None = None

    def _encode(self, texts: list[str]) -> list[list[str]]:
        if isinstance(self.backend, Tokenizer):
            return [e.tokens for e in self.backend.encode_batch(texts, add_special_tokens=False)]
        return self.backend.encode(texts, out_type=str)

    def encode_words(self, words: list[str]) -> list[list[str]]:
        return self._encode([" " + w for w in words] if self.prefix_space else words)

    def count_text(self, texts: list[str]) -> list[int]:
        return [len(t) for t in self._encode(texts)]


# (display name, Hugging Face id, algorithm, needs a leading space)
PRETRAINED = [
    ("GPT-2 (English only)", "openai-community/gpt2", "byte-level BPE", True),
    ("mBERT", "bert-base-multilingual-cased", "WordPiece", False),
    ("XLM-R", "xlm-roberta-base", "Unigram", False),
    ("mT5", "google/mt5-base", "Unigram", False),
    # google/gemma-2-2b is gated; this is an ungated copy with the same tokenizer files.
    ("Gemma 2", "unsloth/gemma-2-2b", "BPE", True),
    ("AfriBERTa", "castorini/afriberta_base", "Unigram", False),
    ("NLLB-200", "facebook/nllb-200-distilled-600M", "BPE", False),
]


def load_pretrained() -> list[Tok]:
    from transformers import AutoTokenizer
    toks = []
    for name, hf_id, algo, prefix in PRETRAINED:
        try:
            t = AutoTokenizer.from_pretrained(hf_id)
        except Exception as e:  # offline, gated, renamed ...
            print(f"  ! skipping {name}: {type(e).__name__}: {str(e)[:100]}")
            continue
        toks.append(Tok(name, "pretrained", algo, len(t), t.backend_tokenizer, prefix, t.unk_token))
    return toks


def train_akan(kind: str, vocab_size: int, texts: list[str], model_dir: Path) -> Tok:
    """BPE is trained with Hugging Face `tokenizers`; Unigram with SentencePiece, its
    reference implementation (the `tokenizers` Unigram trainer gave clearly worse
    vocabularies on this corpus, e.g. it split the very frequent word "Onyankopɔn")."""
    name = f"Akan {kind} {vocab_size // 1000}k"
    if kind == "BPE":
        tk = Tokenizer(models.BPE(unk_token="<unk>"))
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, show_progress=False,
                                      special_tokens=["<unk>", "<s>", "</s>", "<pad>"])
        tk.normalizer = normalizers.NFC()
        tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Metaspace(), pre_tokenizers.Punctuation()])
        tk.decoder = decoders.Metaspace()
        tk.train_from_iterator(texts, trainer)
        tk.save(str(model_dir / f"akan_bpe_{vocab_size}.json"))
        return Tok(name, "akan-trained", kind, tk.get_vocab_size(), tk, False, "<unk>")
    import sentencepiece as spm
    prefix = str(model_dir / f"akan_unigram_{vocab_size}")
    spm.SentencePieceTrainer.train(sentence_iterator=iter(texts), model_prefix=prefix, vocab_size=vocab_size,
                                   model_type="unigram", character_coverage=1.0, hard_vocab_limit=False,
                                   minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    return Tok(name, "akan-trained", kind, sp.get_piece_size(), sp, False, "<unk>")


# --------------------------------------------------------------------------- metrics

MARKERS = ("▁", "##", "Ġ")


def strip_marker(piece: str) -> str:
    for m in MARKERS:
        if piece.startswith(m):
            return piece[len(m):]
    return piece


def evaluate(tok: Tok, word_counts: Counter, verses: list[str]) -> dict:
    words = list(word_counts)
    pieces = tok.encode_words(words)
    n = n_pieces = whole = heavy = unk = 0
    ov_words = ov_pieces = plain_words = plain_pieces = 0
    ov_chars = ov_alone = 0
    for w, ps in zip(words, pieces):
        c = word_counts[w]
        n += c
        n_pieces += c * len(ps)
        whole += c * (len(ps) == 1)
        heavy += c * (len(ps) >= 4)
        unk += c * (tok.unk is not None and tok.unk in ps)
        occ = sum(w.count(ch) for ch in OPEN_VOWELS)
        if occ:
            ov_words += c
            ov_pieces += c * len(ps)
            # an ɛ/ɔ is "stranded" unless it sits in a piece together with another letter
            joined = sum(p.count(ch) for p in map(strip_marker, ps) if len(p) > 1 for ch in OPEN_VOWELS)
            ov_chars += c * occ
            ov_alone += c * (occ - joined)
        else:
            plain_words += c
            plain_pieces += c * len(ps)
    return {
        "pieces_per_word": n_pieces / n,
        "pct_whole": 100 * whole / n,
        "pct_4plus": 100 * heavy / n,
        "pct_unk_words": 100 * unk / n,
        "ppw_open_vowel_words": ov_pieces / ov_words,
        "ppw_other_words": plain_pieces / plain_words,
        "pct_open_vowels_stranded": 100 * ov_alone / ov_chars,
        "tokens_per_verse": sum(tok.count_text(verses)) / len(verses),
    }


def context_agreement(tok: Tok, verses: list[str], sample: int = 300) -> float:
    """Sanity check: do per-word counts match tokenizing the words as running text?"""
    same = 0
    for v in verses[:sample]:
        ws = WORD_RE.findall(v)
        running = (" " if tok.prefix_space else "") + " ".join(ws)
        same += sum(map(len, tok.encode_words(ws))) == tok.count_text([running])[0]
    return same / min(sample, len(verses))


# --------------------------------------------------------------------------- output

EXAMPLE_WORDS = ["Onyankopɔn", "ɔsɔfoɔ", "ɔsɔfo", "wɔbɛba", "yɛrekɔ", "adwuma", "nokware",
                 "ahennie", "ahenni", "nnipa", "ɛberɛ", "bere", "merentumi", "wɔammfa"]

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def write_tables(rows: list[dict], out: Path) -> None:
    cols = list(rows[0])
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    head = ["Tokenizer", "Vocab", "Test set", "Pieces / word", "Whole words %", "4+ pieces %",
            "ɛ/ɔ words", "Other words", "ɛ/ɔ stranded %", "Tokens / verse or sentence"]
    lines = ["| " + " | ".join(head) + " |", "|---|--:|---|--:|--:|--:|--:|--:|--:|--:|"]
    for r in rows:
        lines.append(f"| {r['tokenizer']} | {r['vocab_size']:,} | {r['dialect']} | {r['pieces_per_word']:.2f} | "
                     f"{r['pct_whole']:.1f} | {r['pct_4plus']:.1f} | {r['ppw_open_vowel_words']:.2f} | "
                     f"{r['ppw_other_words']:.2f} | {r['pct_open_vowels_stranded']:.1f} | {r['tokens_per_verse']:.1f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_examples(toks: list[Tok], out: Path) -> None:
    lines = ["| Word | " + " | ".join(t.name for t in toks) + " |", "|---|" + "---|" * len(toks)]
    segs = [t.encode_words(EXAMPLE_WORDS) for t in toks]
    for i, w in enumerate(EXAMPLE_WORDS):
        cells = []
        for t, s in zip(toks, segs):
            if "byte" in t.algorithm:
                cells.append(f"({len(s[i])} byte pieces)")
            else:
                cells.append("`" + " ".join(s[i]) + "`")
        lines.append(f"| {w} | " + " | ".join(cells) + " |")
    (out / "examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_charts(rows: list[dict], shown: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": GRID, "figure.dpi": 160})
    val = {(r["tokenizer"], r["dialect"]): r["pieces_per_word"] for r in rows}

    # 1. pieces per word, by tokenizer and dialect
    names = sorted(shown, key=lambda nm: -val[(nm, "asante")])
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(names) + 1.4))
    h = 0.36
    for j, (dialect, colour) in enumerate((("asante", BLUE), ("akuapem", ORANGE))):
        ys = [i + (0.5 - j) * (h + 0.04) for i in range(len(names))]
        xs = [val[(nm, dialect)] for nm in names]
        ax.barh(ys, xs, height=h, color=colour, label=f"{dialect.capitalize()} Twi")
        for y, x in zip(ys, xs):
            ax.text(x + 0.03, y, f"{x:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.axvline(1, color=MUTED, lw=1, ls=":")
    ax.set_xlabel("Subword pieces per word on held-out books (1.0 = every word kept whole)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2)
    ax.set_title("How many pieces does each tokenizer cut an Akan word into?", loc="left", fontsize=12, pad=30)
    fig.tight_layout()
    fig.savefig(out / "pieces_per_word.png")
    plt.close(fig)

    # 2. effect of vocabulary size for the Akan-trained tokenizers
    fig, ax = plt.subplots(figsize=(8, 4.6))
    mean = lambda nm: (val[(nm, "asante")] + val[(nm, "akuapem")]) / 2
    for kind, colour, marker in (("BPE", BLUE, "o"), ("Unigram", ORANGE, "s")):
        pts = sorted({(r["vocab_size"], mean(r["tokenizer"])) for r in rows
                      if r["kind"] == "akan-trained" and r["algorithm"] == kind})
        if not pts:
            continue
        ax.plot(*zip(*pts), color=colour, lw=2, marker=marker, ms=7, mec="white", mew=1.5, label=f"Akan-trained {kind}")
    refs = sorted(((mean(r["tokenizer"]), r["tokenizer"]) for r in rows
                   if r["kind"] == "pretrained" and r["dialect"] == "asante" and "GPT" not in r["tokenizer"]))
    clusters: list[list[tuple[float, str]]] = []   # reference lines that nearly coincide share one label
    for ref in refs:
        if clusters and ref[0] - clusters[-1][-1][0] < 0.12:
            clusters[-1].append(ref)
        else:
            clusters.append([ref])
    for cl in clusters:
        for y, _ in cl:
            ax.axhline(y, color=MUTED, lw=1, ls="--", alpha=0.6)
        ys = [y for y, _ in cl]
        rng = f"{ys[0]:.2f}" if len(cl) == 1 else f"{ys[0]:.2f}–{ys[-1]:.2f}"
        label = "\n".join(nm for _, nm in reversed(cl)) + f"\n({rng})"
        ax.annotate(label, xy=(1, sum(ys) / len(ys)), xycoords=("axes fraction", "data"), xytext=(8, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=8.5, color=MUTED,
                    annotation_clip=False)
    ax.set_xscale("log", base=2)
    sizes = sorted({r["vocab_size"] for r in rows if r["kind"] == "akan-trained"})
    ax.set_xticks(sizes, [f"{s // 1000}k" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Vocabulary size of the Akan-trained tokenizer")
    ax.set_ylabel("Pieces per word (mean of both dialects)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if refs:
        ax.set_ylim(1.0, max(y for y, _ in refs) + 0.1)
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
    ax.set_title("A small Akan-trained vocabulary beats very large multilingual ones", loc="left", fontsize=12, pad=12)
    fig.tight_layout()
    fig.subplots_adjust(right=0.84)
    fig.savefig(out / "vocab_size_curve.png")
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--model-dir", type=Path, default=Path("models"), help="where trained Akan tokenizers are saved")
    ap.add_argument("--vocab-sizes", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000])
    ap.add_argument("--skip-pretrained", action="store_true")
    ap.add_argument("--test-file", type=Path, nargs="+", default=[], metavar="PATH",
                    help="extra test text, one sentence per line; reported under the file's name "
                         "next to the Bible results")
    args = ap.parse_args()

    ensure_data(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    train_all, test = [], {}
    for dialect in EDITIONS:
        tr, te = split(load_verses(args.data_dir, dialect))
        train_all += tr
        test[dialect] = te
        n_words = sum(len(WORD_RE.findall(v)) for v in te)
        print(f"{dialect}: {len(tr):,} training verses, {len(te):,} held-out verses ({n_words:,} words)")
    for path in args.test_file:
        label = path.stem
        if label in test:
            raise SystemExit(f"test set name '{label}' is already used; rename {path}")
        test[label] = load_text_file(path)
        n_words = sum(len(WORD_RE.findall(v)) for v in test[label])
        print(f"{label}: {len(test[label]):,} sentences ({n_words:,} words) from {path}")

    toks = [] if args.skip_pretrained else load_pretrained()
    for size in args.vocab_sizes:
        for kind in ("BPE", "Unigram"):
            toks.append(train_akan(kind, size, train_all, args.model_dir))
            print(f"  trained {toks[-1].name}")

    rows = []
    for t in toks:
        for dialect, verses in test.items():
            counts = Counter(w for v in verses for w in WORD_RE.findall(v))
            agree = context_agreement(t, verses)
            if agree < 0.98:
                print(f"  ! {t.name}/{dialect}: per-word counts match running text in only {agree:.0%} of verses")
            rows.append({"tokenizer": t.name, "kind": t.kind, "algorithm": t.algorithm,
                         "vocab_size": t.vocab_size, "dialect": dialect, **evaluate(t, counts, verses)})
        mine = rows[-len(test):]
        print(f"{t.name:<22} pieces/word  " + "  ".join(f"{r['dialect']} {r['pieces_per_word']:.2f}" for r in mine))

    write_tables(rows, args.out_dir)
    mid = [t for t in toks if t.kind == "pretrained" or t.vocab_size in (2000, 8000)]
    write_examples(mid, args.out_dir)
    make_charts(rows, [t.name for t in mid], args.out_dir)
    print(f"\nWrote results to {args.out_dir}/")


if __name__ == "__main__":
    main()
