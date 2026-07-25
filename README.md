# 🔍 Attention Visualizer

> Visualize how transformer models (**BERT**, **GPT-2**, **T5**) distribute attention — built entirely from raw attention tensors, no `bertviz`.

[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face-blue)](https://huggingface.co/spaces/satvik2813/Attention_Visualizer)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-app-F97316)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Live Demo

**▶️ Try it in your browser:** https://huggingface.co/spaces/satvik2813/Attention_Visualizer

Pick a model (BERT or GPT-2), type a sentence, and move the layer/head sliders to watch attention change in real time.

## What it does

This project renders per-layer, per-head attention heatmaps **directly from the raw attention tensors** emitted by 🤗 Transformers (`output_attentions=True`, `attn_implementation="eager"`). No third-party visualization library such as `bertviz` is used — every heatmap is drawn straight from the model's own attention weights with `matplotlib`.

In each heatmap:

- **row = query token** — the token doing the attending
- **column = key token** — the token being attended to
- **brighter = higher attention weight**

Two ways to explore it:

| | Scope | Best for |
|---|---|---|
| **`app.py`** (Gradio) | Interactive BERT / GPT-2 demo | Quickly poking at layers & heads |
| **`Attention_Visualizer.ipynb`** | Full walkthrough: BERT, GPT-2 **and** T5 | Understanding the *why* end to end |

## Notebook walkthrough

The notebook builds up from a single attention head to a full interactive demo:

1. **Load BERT & extract attention** — the `(layers, batch, heads, query, key)` tensor shape
2. **Plot a single head** — one heatmap, query rows vs key columns
3. **All heads in a layer** — a 3×4 grid sharing one color scale
4. **GPT-2 causal attention** — the lower-triangular mask, visualized
5. **T5 encoder / decoder / cross-attention** — the three attention types of an encoder-decoder model
6. **Positional embeddings** — learned absolute (BERT/GPT-2) vs relative bias (T5)
7. **Sequence-length limits** — BERT's hard 512 cap vs T5's unbounded relative positions
8. **Subword tokenization** — how WordPiece splits words and spreads attention across pieces
9. **Gradio demo** — the interactive UI that became `app.py`

## Key findings

| Finding | Detail |
|---|---|
| **Softmax is over keys** | Every query **row sums to 1.0**; columns have no such constraint |
| **Layer-0 attention sinks** | Many early heads attend heavily to `[CLS]` / `[SEP]` |
| **GPT-2 is strictly lower-triangular** | The causal mask forces the entire upper triangle to exactly `0` |
| **T5 uses relative positional bias** | Not learned absolute position embeddings like BERT/GPT-2 |
| **Tokenizer weakness on technical text** | Version strings like `2.1.0` split into **5** subword pieces |

## Run locally

```bash
git clone https://github.com/Satvik2813/Attention_Visualizer.git
cd Attention_Visualizer
pip install -r requirements.txt
```

**Launch the interactive app:**

```bash
python app.py
```

Gradio prints a local URL (e.g. `http://127.0.0.1:7860`) — open it in your browser.

**Or open the notebook** for the full analysis:

```bash
jupyter notebook Attention_Visualizer.ipynb
```

> First run downloads the model weights (`bert-base-uncased`, `gpt2`, `t5-small`) from the Hugging Face Hub, so it needs an internet connection and a little patience.

## Repo structure

```
Attention_Visualizer/
├── app.py                      # Gradio interactive demo (BERT / GPT-2)
├── Attention_Visualizer.ipynb  # Full notebook: BERT, GPT-2, T5
├── requirements.txt            # transformers, torch, matplotlib, gradio
├── LICENSE                     # MIT
└── README.md
```

## Tech stack

`transformers` · `torch` · `matplotlib` · `gradio`

## License

Released under the [MIT License](LICENSE).
