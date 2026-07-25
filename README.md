# 🔍 Attention Visualizer

Visualize how transformer models (**BERT**, **GPT-2**, **T5**) distribute attention — built entirely from raw attention tensors, no `bertviz`.

## Live Demo

**▶️ Try it on Hugging Face Spaces:** https://huggingface.co/spaces/satvik2813/Attention_Visualizer

## What it does

This project renders per-layer, per-head attention heatmaps directly from the raw attention tensors emitted by 🤗 Transformers (`output_attentions=True`). No third-party visualization library such as `bertviz` is used — every heatmap is drawn straight from the model's own attention weights with `matplotlib`.

In each heatmap:
- **row = query token** (the token doing the attending)
- **column = key token** (the token being attended to)

It supports **BERT** (bidirectional), **GPT-2** (causal), and **T5**, letting you compare how different architectures route information.

## Key findings

- **Softmax is over the key dimension** → every query row sums to `1.0`, while columns have no such constraint.
- **Layer 0 attention sinks** → many early heads attend heavily to `[CLS]` / `[SEP]`, classic attention-sink behavior.
- **GPT-2 is strictly lower-triangular** → the causal mask forces the entire upper triangle to exactly `0`.
- **T5 uses relative positional bias** → not learned absolute position embeddings like BERT/GPT-2.
- **Tokenizer weakness on technical text** → version strings like `2.1.0` get split into 5 subword pieces.

## Run locally

```bash
pip install -r requirements.txt
```

Then either launch the Gradio app:

```bash
python app.py
```

or open the notebook `Attention-Visualizer-corrected.ipynb` in Jupyter to explore the full analysis.

## Tech stack

`transformers` · `torch` · `matplotlib` · `gradio`

## License

MIT
