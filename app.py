try:
    import spaces                     # ZeroGPU ki kavali (HF Spaces lo untundi)
except ImportError:                   # local run lo 'spaces' undadu -> no-op shim
    class _LocalSpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _LocalSpaces()

import torch
import matplotlib
matplotlib.use("Agg")               # HF Space lo display ledu -> Agg backend
import matplotlib.pyplot as plt
import gradio as gr
from transformers import AutoTokenizer, AutoModel


MODELS = {}   # loaded models cache -> re-download avoid


def get_model(name):
    """Load a model once and cache it."""
    if name not in MODELS:
        tok = AutoTokenizer.from_pretrained(name)
        mdl = AutoModel.from_pretrained(
            name, output_attentions=True, attn_implementation="eager"
        ).eval()
        MODELS[name] = (tok, mdl)
    return MODELS[name]


@spaces.GPU
def visualize(model_name, text, layer, head):
    tok, mdl = get_model(model_name)

    # Gradio slider float return cheyyochu -> int cast (lekapothe tuple index error)
    layer, head = int(layer), int(head)

    inputs = tok(text, return_tensors="pt")
    toks = tok.convert_ids_to_tokens(inputs["input_ids"][0])

    with torch.no_grad():
        out = mdl(**inputs)

    mat = out.attentions[layer][0][head].detach().numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mat, cmap="viridis", interpolation="nearest", vmin=0, vmax=1)

    ax.set_xticks(range(len(toks)))
    ax.set_xticklabels(toks, rotation=90)
    ax.set_yticks(range(len(toks)))
    ax.set_yticklabels(toks)

    ax.set_xlabel("key")
    ax.set_ylabel("query")
    ax.set_title(f"{model_name} - L{layer} H{head}")
    fig.colorbar(im)
    plt.tight_layout()
    return fig


demo = gr.Interface(
    fn=visualize,
    inputs=[
        gr.Dropdown(["bert-base-uncased", "gpt2"],
                    value="bert-base-uncased", label="model"),
        gr.Textbox(value="The cat that the dog chased ran away", label="text"),
        gr.Slider(0, 11, step=1, value=0, label="layer"),   # bert/gpt2 both 12 layers
        gr.Slider(0, 11, step=1, value=0, label="head"),    # 12 heads
    ],
    outputs=gr.Plot(),
    title="Attention Visualizer",
    description="BERT vs GPT-2 attention patterns. Watch the causal "
                "(lower-triangular) mask in GPT-2.",
)

demo.launch()
