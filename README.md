# Subword Tokenization for a Low-Resource Language: Akan (Twi)

## Overview

Language models process text as tokens rather than as whole words. A tokenizer determines how text is divided into these units, and the resulting segmentation can affect how efficiently a model represents a language.

This project examines how widely used multilingual tokenizers segment Akan (Twi), a comparatively under-resourced language in NLP, and evaluates whether tokenizers trained on Akan text reduce fragmentation.

The study uses two openly licensed, verse-aligned Bible translations—Asante Twi and Akuapem Twi (approximately 690,000 words each)—and a second test set from FLORES+ news text. The Bible corpus is shared with the [Twi Corpus Explorer](https://github.com/pdankwa/twi-corpus-explorer).

Akan is the case study because I can apply my native-speaker knowledge to the language-specific analysis. The broader question—how well multilingual tokenizers represent languages that are less visible in their training data—is relevant beyond Akan.

## Findings

The results below are from the current experiments and should be interpreted in light of the data and limitations described later in this README.

1. **Several multilingual tokenizers fragment Akan words substantially.** On the Bible test data, mBERT, XLM-R, mT5, Gemma 2 and AfriBERTa produce between 2.06 and 2.32 pieces per word and keep 33–43% of words whole. AfriBERTa's training languages do not include Akan.
2. **The letters ɛ and ɔ are associated with greater fragmentation.** In the five tokenizers above, words containing ɛ or ɔ average 3.1–3.6 pieces, compared with 1.5–1.7 for words without them. mBERT, XLM-R and Gemma 2 do not place ɛ or ɔ inside a longer piece in the tested data.
3. **Asante Twi is more fragmented than Akuapem Twi by the tested multilingual tokenizers.** For example, XLM-R averages 2.29 pieces per Asante word and 2.13 per Akuapem word. This is consistent with spelling differences such as word-final ɛ/ɔ in some Asante forms.
4. **NLLB-200 performs substantially better than most tested multilingual tokenizers.** Its training data included Akan; it averages 1.31–1.40 pieces per word and keeps 73–78% of words whole in the reported Bible results.
5. **Small Akan-trained vocabularies perform competitively on Bible text.** A 2,000-piece BPE vocabulary matches NLLB-200's 256,000-piece vocabulary on the Bible test set (1.39 against 1.40 pieces per word). An 8,000-piece BPE vocabulary keeps about 90% of words whole.
6. **The advantage is smaller on FLORES+ news text.** The 2,000-piece Akan tokenizer increases from 1.39 to 1.82 pieces per word and falls behind NLLB-200 (1.45). It still performs better than the other multilingual tokenizers (1.93–2.23). The news set includes names and vocabulary absent from the Bible corpus: here the Akan tokenizer struggles more with words *without* ɛ/ɔ (1.85 pieces, against 1.71 for words with them), such as names like *Halifax* and *Dalhousie*.

![Pieces per word by tokenizer](results/pieces_per_word.png)

![Effect of vocabulary size](results/vocab_size_curve.png)

### Bible held-out books and FLORES+ news comparison

Asante Twi, pieces per word:

| Tokenizer | Bible | FLORES+ | Whole words % (FLORES+) |
|---|---:|---:|---:|
| XLM-R | 2.29 | 2.16 | 40.1 |
| Gemma 2 | 2.21 | 2.11 | 43.2 |
| NLLB-200 | 1.40 | 1.45 | 70.4 |
| Akan BPE 2k | 1.39 | 1.82 | 62.4 |
| Akan BPE 8k | 1.14 | 1.63 | 70.9 |

### Bible results by tokenizer

| Tokenizer | Vocabulary | Pieces / word (Asante) | Pieces / word (Akuapem) | Whole words % (Asante) | ɛ/ɔ stranded % (Asante) |
|---|---:|---:|---:|---:|---:|
| GPT-2 (English only) | 50,257 | 2.97 | 2.66 | 32.0 | 100.0 |
| AfriBERTa | 70,006 | 2.32 | 2.14 | 38.5 | 91.0 |
| mT5 | 250,100 | 2.30 | 2.12 | 33.1 | 64.7 |
| XLM-R | 250,002 | 2.29 | 2.13 | 38.5 | 100.0 |
| Gemma 2 | 256,000 | 2.21 | 2.06 | 38.8 | 100.0 |
| mBERT | 119,547 | 2.20 | 2.07 | 37.2 | 100.0 |
| NLLB-200 | 256,204 | 1.40 | 1.31 | 73.2 | 12.1 |
| Akan BPE 2k | 2,000 | 1.39 | 1.38 | 74.5 | 7.0 |
| Akan Unigram 8k | 8,000 | 1.20 | 1.19 | 85.8 | 5.3 |
| Akan BPE 8k | 8,000 | 1.14 | 1.13 | 89.9 | 1.9 |

The complete results are in [`results/summary.md`](results/summary.md), with example segmentations in [`results/examples.md`](results/examples.md).

## Method

### Data

- **Bible corpus:** Two verse-aligned translations, Asante Twi and Akuapem Twi.
- **Held-out evaluation:** Seven books—Ruth, Esther, Jonah, Proverbs, Mark, Acts and James—comprising 3,007 verses and approximately 61,000 words per dialect.
- **Training data:** The remaining 59 books from both dialects, combined.
- **External test set:** The 1,012 FLORES+ `devtest` sentences in each dialect, covering news, travel and how-to text translated from English.

### Tokenizers

- Multilingual tokenizers: mBERT, XLM-R, mT5, Gemma 2, AfriBERTa and NLLB-200.
- Akan-trained tokenizers: BPE using Hugging Face `tokenizers` and Unigram using SentencePiece, with vocabulary sizes of 1k, 2k, 4k, 8k and 16k pieces.

### Metrics

All Bible metrics are computed on held-out books and weighted by word frequency.

| Metric | Meaning |
|---|---|
| Pieces per word | Mean number of subword pieces per word; 1.0 means every word is kept whole |
| Whole words % | Percentage of words represented as one piece |
| 4+ pieces % | Percentage of words split into four or more pieces |
| ɛ/ɔ words vs. other words | Pieces per word for words containing ɛ or ɔ compared with words without them |
| ɛ/ɔ stranded % | Percentage of ɛ/ɔ occurrences not contained in a piece with another letter |
| Tokens per verse | Mean number of tokens per complete verse, including punctuation |

Words are tokenized individually, as they would appear mid-sentence. The script checks that this produces the same counts as tokenizing running text.

## Limitations and interpretation

- **Domain overlap:** Akan tokenizers are trained and tested on different books from the same Bible corpus. This gives them a domain advantage. The FLORES+ test helps estimate how that advantage changes on a different text type.
- **FLORES+ translation effects:** FLORES+ is translated from English Wikinews, Wikivoyage and Wikibooks articles. Its language may be more formal than everyday Twi and it includes many English names.
- **Narrow genre:** Bible text does not represent all forms of Akan, such as conversation, social media or contemporary news.
- **Fewer pieces does not necessarily mean better linguistic segmentation:** A tokenizer may keep words whole without representing morphology effectively. This study has not yet measured alignment with morpheme boundaries (for example, in forms such as `wɔ-bɛ-ba`).
- **Model artefact:** Gemma 2 tokenizer files were loaded from `unsloth/gemma-2-2b` because Google's repository requires login.

## Run the analysis

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Download both Bible translations and tokenizer files
.venv/bin/python tokenizer_analyzer.py

# Run only the Akan-trained tokenizers
.venv/bin/python tokenizer_analyzer.py --skip-pretrained

# Test on another Twi text file (one sentence per line)
.venv/bin/python tokenizer_analyzer.py --test-file my_twi.txt
```

### FLORES+ evaluation

Accept the terms for [`openlanguagedata/flores_plus`](https://huggingface.co/datasets/openlanguagedata/flores_plus), then authenticate and download the data:

```bash
.venv/bin/hf auth login
.venv/bin/python get_flores.py
.venv/bin/python tokenizer_analyzer.py --test-file data/flores_asante.txt data/flores_akuapem.txt
```

`--test-file` accepts plain-text files with one sentence per line. Blank lines and lines beginning with `#` are skipped. Each file is reported separately alongside the Bible results.

A full run takes approximately one minute. Results are written to `results/` and trained tokenizers to `models/`.

## Next steps

- Compare tokenizer output with a hand-segmented sample of Akan words to assess alignment with morpheme boundaries.
- Train the Akan tokenizer on more varied Twi text.
- Explore extending a multilingual tokenizer's vocabulary with Akan pieces, then evaluate it on FLORES+ and other text types.

## Development and attribution

I designed and directed this project, including the research question, the Akan language decisions and the interpretation of the results. Claude Code was used to write a substantial amount of the code, debug it and set up the environment.

## Data and licences

Code: [MIT](LICENSE).

Bible text: *Biblica® Wɔnhia ɛho kwamma nwoma Asante Twi Nkwa Asɛm* and *Biblica® Wonhia ɛho kwamma nhoma Akuapem Twi Nkwa Asɛm*, © 1996, 2020 Biblica, Inc., licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), from [eBible.org](https://ebible.org/). The text is downloaded at runtime and is not stored in this repository.

FLORES+ (`devtest`, `twi_Latn_asan1239` and `twi_Latn_akua1239`) is available from [openlanguagedata/flores_plus](https://huggingface.co/datasets/openlanguagedata/flores_plus), under CC BY-SA 4.0. It is downloaded by `get_flores.py` after accepting the dataset's terms and is not stored in this repository.
