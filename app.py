"""Astronomy Content Generation Assistant (Gradio app)
Student: Shivani Hebbar | Reg. No: 2548330 | ESE Applied GenAI mini project (Space Exploration)

Pipeline: user prompt -> fine-tuned GPT-2 refines it -> Stable Diffusion draws it
          -> CNN predicts the galaxy class -> BERT cosine similarity between the user prompt and the refined prompt.

Two ways to run it
  1. From the Colab notebook: the last cell clones this repo and calls build_demo(models=..., prompts=...) with the models already in memory.
  2. Standalone (a machine with a GPU, e.g. a fresh Colab runtime):  python app.py --models-dir models --prompts prompts.json --share
     needs: models/gpt2_ft_plain (fine-tuned GPT-2 folder) and models/cnn.keras (both saved by the notebook).

Tokens: the Hugging Face token is read only from the HF_TOKEN environment variable or Colab Secrets. Never write a token in this file.
"""
import os
import json
import argparse
import numpy as np

SEED, TOPK, RES = 8330, 40, 64
SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"      # check the current id on Hugging Face if loading fails
CLASS_NAMES = ["Disturbed", "Merging", "Round Smooth", "In-between Round Smooth", "Cigar Shaped Smooth",
               "Barred Spiral", "Unbarred Tight Spiral", "Unbarred Loose Spiral",
               "Edge-on without Bulge", "Edge-on with Bulge"]


def hf_token():
    # token only from the environment or Colab Secrets (never hard-coded)
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def sample_next_token(logits, temperature, k, rng):
    # my own temperature + top-k sampler over the next-token logits
    z = np.asarray(logits, dtype=np.float64) / temperature   # 1. temperature scaling
    idx = np.argpartition(z, -k)[-k:]                        # 2. keep the k highest-scoring token ids
    zk = z[idx] - z[idx].max()                               # 3. subtract the max for numerical stability
    p = np.exp(zk)
    p /= p.sum()                                             # 4. softmax over the k survivors
    return int(rng.choice(idx, p=p))                         # 5. draw one token


def lm_generate(model, tok, prompt, device, max_new=40, temperature=0.8, k=TOPK, seed=SEED):
    import torch
    rng = np.random.default_rng(seed)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(ids).logits[0, -1, :].float().cpu().numpy()
            nxt = sample_next_token(logits, temperature, k, rng)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
            if nxt == tok.eos_token_id:
                break
    return tok.decode(ids[0], skip_special_tokens=True)


def bert_embed(models, sentences):
    import torch
    btok, bert, device = models["btok"], models["bert"], models["device"]
    enc = btok(sentences, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        h = bert(**enc).last_hidden_state                       # (batch, tokens, 768)
    m = enc["attention_mask"].unsqueeze(-1).float()             # 1 for real tokens, 0 for padding
    return ((h * m).sum(1) / m.sum(1)).cpu().numpy()            # mean over real tokens only


def predict_probs(cnn, x):
    # test-time augmentation: average over the 8 flips/rotations of the image
    x = np.asarray(x, dtype="float32")
    views = [np.rot90(x, k, axes=(1, 2)) for k in range(4)] + [np.rot90(x[:, :, ::-1], k, axes=(1, 2)) for k in range(4)]
    return np.mean([cnn.predict(np.ascontiguousarray(v), verbose=0) for v in views], axis=0)


def load_models(models_dir="models", device=None):
    import torch
    import tensorflow as tf
    from transformers import GPT2TokenizerFast, GPT2LMHeadModel, BertTokenizerFast, BertModel
    from diffusers import StableDiffusionPipeline
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpt2_dir = os.path.join(models_dir, "gpt2_ft_plain")
    tok = GPT2TokenizerFast.from_pretrained(gpt2_dir)
    lm = GPT2LMHeadModel.from_pretrained(gpt2_dir).to(device).eval()
    btok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()
    cnn = tf.keras.models.load_model(os.path.join(models_dir, "cnn.keras"))
    dtype = torch.float16 if device == "cuda" else torch.float32
    sd = StableDiffusionPipeline.from_pretrained(SD_ID, torch_dtype=dtype, token=hf_token()).to(device)
    return dict(lm=lm, tok=tok, bert=bert, btok=btok, cnn=cnn, sd=sd, device=device)


def refine_prompt(models, user_prompt):
    text = lm_generate(models["lm"], models["tok"], user_prompt, models["device"])
    words = text.replace("</w>", " ").split()
    sd_tok = models["sd"].tokenizer
    while words and len(sd_tok(" ".join(words))["input_ids"]) > 77:   # Stable Diffusion reads at most 77 tokens: drop words from the end
        words.pop()
    return " ".join(words)


def classify(models, pil_img):
    from PIL import Image
    x = np.asarray(pil_img.convert("RGB").resize((RES, RES), Image.LANCZOS), dtype="float32") / 255.0
    probs = predict_probs(models["cnn"], x[None])[0]
    top3 = np.argsort(probs)[::-1][:3]
    return {CLASS_NAMES[i]: float(probs[i]) for i in top3}


def similarity(models, a, b):
    ea, eb = bert_embed(models, [a, b])
    return round(float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb))), 3)


THEME_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Share+Tech+Mono&display=swap');
:root, .dark, .gradio-container {
  --body-background-fill:#02040a; --background-fill-primary:#04140a; --background-fill-secondary:#031008;
  --block-background-fill:rgba(3,18,9,.88); --block-border-color:rgba(43,255,75,.45); --border-color-primary:rgba(43,255,75,.45);
  --block-label-background-fill:rgba(3,18,9,.95); --block-label-text-color:#2bff4b; --block-title-text-color:#2bff4b;
  --body-text-color:#d6ffe0; --body-text-color-subdued:#7fd596; --input-background-fill:rgba(0,16,7,.95);
  --input-border-color:rgba(43,255,75,.5); --button-primary-background-fill:#2bff4b; --button-primary-text-color:#02130a;
  --panel-background-fill:rgba(3,18,9,.9); --color-accent:#2bff4b; --shadow-drop:none;
}
.gradio-container {
  max-width: 980px !important; margin: auto !important; font-family: 'Share Tech Mono', monospace !important;
  background-color:#02040a !important;
  background-image:
    radial-gradient(1.2px 1.2px at 12% 18%, #fff 50%, transparent 51%), radial-gradient(1px 1px at 33% 72%, #cfe 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 58% 28%, #fff 50%, transparent 51%), radial-gradient(1px 1px at 81% 64%, #fff 50%, transparent 51%),
    radial-gradient(1.2px 1.2px at 91% 12%, #bfd 50%, transparent 51%), radial-gradient(1px 1px at 47% 90%, #fff 50%, transparent 51%) !important;
  background-size: 340px 340px, 270px 270px, 410px 410px, 300px 300px, 520px 520px, 380px 380px !important;
}
.gradio-container > * { position: relative; z-index: 1; }
.planet { position: fixed; top: 5%; right: 6%; width: 64px; height: 64px; border-radius: 50%; z-index: 0; pointer-events: none;
  background: radial-gradient(circle at 30% 30%, #7dffa0, #0a5a22 60%, #031a0a); box-shadow: 0 0 26px rgba(43,255,75,.35); }
.planet::after { content: ""; position: absolute; left: -32%; top: 38%; width: 164%; height: 24%; border: 2px solid rgba(43,255,75,.6);
  border-radius: 50%; transform: rotate(-15deg); }
.comet { position: fixed; width: 150px; height: 2px; border-radius: 2px; z-index: 0; pointer-events: none; opacity: 0;
  background: linear-gradient(90deg, rgba(255,170,60,.95), rgba(255,120,30,0)); animation: comet 8s linear infinite; }
.comet.c1 { top: 10%; right: 14%; } .comet.c2 { top: 26%; right: 46%; animation-delay: 3.5s; animation-duration: 10s; }
@keyframes comet { 0% { transform: translate(0,0) rotate(-35deg); opacity: 0; } 8% { opacity: 1; } 100% { transform: translate(-65vw, 48vh) rotate(-35deg); opacity: 0; } }
@keyframes blink { 50% { opacity: 0; } }
#panel { border: 2px solid #2bff4b !important; border-radius: 12px !important; margin: 176px 6px 14px !important; padding: 24px 20px !important;
  position: relative !important; overflow: visible !important;
  background: linear-gradient(180deg, rgba(4,28,12,.93), rgba(2,14,7,.96)) !important;
  box-shadow: 0 0 28px rgba(43,255,75,.30), inset 0 0 22px rgba(43,255,75,.12) !important;
  outline: 1px solid rgba(43,255,75,.35); outline-offset: 6px; }
.hero { font-family: 'Orbitron', sans-serif; font-weight: 600; text-align: center; color: #fff; letter-spacing: .14em;
  font-size: clamp(20px, 4vw, 32px); margin: 4px 0 6px; }
.hero b { color: #2bff4b; font-weight: 800; text-shadow: 0 0 12px rgba(43,255,75,.8); }
.hero .cursor { display: inline-block; width: .5em; height: 1em; background: #fff; margin-left: .3em; vertical-align: -0.12em; animation: blink 1s steps(1) infinite; }
.sub { text-align: center; color: #7fd596; font-size: 13px; margin-bottom: 14px; }
#prompt-box textarea, #prompt-box input { background: rgba(0,16,7,.95) !important; color: #7dffa0 !important; border: 1px solid rgba(43,255,75,.55) !important;
  font-family: 'Share Tech Mono', monospace !important; font-size: 15px !important; }
#prompt-box textarea::placeholder { color: rgba(125,255,160,.45) !important; }
#ask-btn { background: #2bff4b !important; color: #02130a !important; border: none !important; font-family: 'Share Tech Mono', monospace !important;
  font-weight: 700 !important; letter-spacing: .16em; box-shadow: 0 0 14px rgba(43,255,75,.6); }
.chip { background: rgba(3,20,9,.92) !important; color: #8dffa8 !important; border: 1px solid rgba(43,255,75,.5) !important; border-radius: 999px !important;
  font-family: 'Share Tech Mono', monospace !important; font-size: 12px !important; min-width: 0 !important; padding: 4px 12px !important; }
.chip:hover { box-shadow: 0 0 10px rgba(43,255,75,.55); }
#results label span, #results .label-wrap span { color: #2bff4b !important; letter-spacing: .08em; }
#results textarea, #results input { color: #d6ffe0 !important; font-family: 'Share Tech Mono', monospace !important; }
.foot { text-align: center; color: #5fb579; font-size: 12px; margin: 8px 0 24px; }
/* alien peeking over the panel, hands gripping the top edge */
#alien { position: absolute !important; left: 50%; bottom: calc(100% + 2px); transform: translateX(-50%); width: 300px !important; min-width: 0 !important;
  padding: 0 !important; margin: 0 !important; border: none !important; background: transparent !important; box-shadow: none !important;
  overflow: visible !important; z-index: 6; pointer-events: none; }
#alien .prose, #alien > div { padding: 0 !important; margin: 0 !important; overflow: visible !important; }
#alien svg { display: block; width: 100%; height: auto; overflow: visible; filter: drop-shadow(0 0 14px rgba(43,255,75,.35)); }
@media (max-width: 520px) { #alien { width: 230px !important; } #panel { margin-top: 138px !important; } }
@media (prefers-reduced-motion: reduce) { .comet, .hero .cursor { animation: none; } }
"""

CHIP_KEYS = [("barred", "Barred spiral"), ("cigar", "Cigar-shaped galaxy"), ("colliding", "Merging galaxies"), ("merging", "Merging galaxies"),
             ("round smooth", "Round smooth galaxy"), ("edge-on", "Edge-on galaxy")]


def chip_label(prompt):
    low = prompt.lower()
    for key, label in CHIP_KEYS:
        if key in low:
            return label
    return " ".join(prompt.split()[:3])


ALIEN_HTML = """
<svg viewBox="0 0 360 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Friendly alien in a space helmet holding the panel">
  <defs>
    <radialGradient id="al-head" cx="40%" cy="30%" r="80%">
      <stop offset="0" stop-color="#b6ffc7"/><stop offset=".45" stop-color="#2bff4b"/><stop offset="1" stop-color="#0b6a28"/>
    </radialGradient>
    <linearGradient id="al-dome" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#c8ffd8" stop-opacity=".28"/><stop offset=".5" stop-color="#7dffa0" stop-opacity=".06"/><stop offset="1" stop-color="#c8ffd8" stop-opacity=".16"/>
    </linearGradient>
    <radialGradient id="al-hand" cx="40%" cy="30%" r="80%">
      <stop offset="0" stop-color="#9bffb4"/><stop offset="1" stop-color="#1fbf45"/>
    </radialGradient>
  </defs>
  <!-- shoulders -->
  <path d="M70 190 C72 168 104 154 150 150 L210 150 C256 154 288 168 290 190 Z" fill="#052612"/>
  <path d="M70 190 C72 168 104 154 150 150 L210 150 C256 154 288 168 290 190" fill="none" stroke="#2bff4b" stroke-width="2"/>
  <circle cx="180" cy="174" r="6" fill="none" stroke="#2bff4b" stroke-width="2"/><circle cx="180" cy="174" r="2.5" fill="#2bff4b"/>
  <!-- arms reaching to the panel edge -->
  <path d="M84 172 C84 192 100 200 124 200" fill="none" stroke="#2bff4b" stroke-width="19" stroke-linecap="round"/>
  <path d="M84 172 C84 192 100 200 124 200" fill="none" stroke="#052612" stroke-width="15" stroke-linecap="round"/>
  <path d="M276 172 C276 192 260 200 236 200" fill="none" stroke="#2bff4b" stroke-width="19" stroke-linecap="round"/>
  <path d="M276 172 C276 192 260 200 236 200" fill="none" stroke="#052612" stroke-width="15" stroke-linecap="round"/>
  <!-- helmet collar -->
  <ellipse cx="180" cy="152" rx="54" ry="11" fill="#0a3a1a" stroke="#2bff4b" stroke-width="2"/>
  <!-- head -->
  <path d="M180 26 C226 26 244 62 236 94 C230 122 206 142 180 144 C154 142 130 122 124 94 C116 62 134 26 180 26 Z" fill="url(#al-head)"/>
  <ellipse cx="152" cy="46" rx="14" ry="6" fill="#fff" opacity=".28" transform="rotate(-30 152 46)"/>
  <ellipse cx="153" cy="94" rx="22" ry="12" fill="#02130a" transform="rotate(-24 153 94)"/>
  <ellipse cx="207" cy="94" rx="22" ry="12" fill="#02130a" transform="rotate(24 207 94)"/>
  <ellipse cx="160" cy="88" rx="5" ry="2.6" fill="#fff" opacity=".9" transform="rotate(-24 160 88)"/>
  <ellipse cx="200" cy="88" rx="5" ry="2.6" fill="#fff" opacity=".9" transform="rotate(24 200 88)"/>
  <circle cx="175" cy="116" r="1.4" fill="#0a5a22"/><circle cx="185" cy="116" r="1.4" fill="#0a5a22"/>
  <path d="M167 127 Q180 135 193 127" fill="none" stroke="#0a5a22" stroke-width="2.2" stroke-linecap="round"/>
  <!-- glass dome -->
  <ellipse cx="180" cy="82" rx="72" ry="72" fill="url(#al-dome)" stroke="#c8ffd8" stroke-opacity=".55" stroke-width="2.5"/>
  <path d="M120 52 Q132 30 158 22" fill="none" stroke="#fff" stroke-opacity=".7" stroke-width="3" stroke-linecap="round"/>
  <circle cx="114" cy="66" r="2.4" fill="#fff" fill-opacity=".7"/>
  <!-- hands gripping the top edge of the panel -->
  <g stroke-linecap="round" fill="none" stroke="#1fbf45" stroke-width="8">
    <path d="M115 198 V210"/><path d="M125 200 V212"/><path d="M135 198 V210"/>
    <path d="M225 198 V210"/><path d="M235 200 V212"/><path d="M245 198 V210"/>
  </g>
  <ellipse cx="125" cy="193" rx="17" ry="11" fill="url(#al-hand)"/>
  <ellipse cx="235" cy="193" rx="17" ry="11" fill="url(#al-hand)"/>
</svg>
"""


def build_demo(models, prompts=()):
    import gradio as gr

    def pipeline(user_prompt):
        import torch
        if not user_prompt or not user_prompt.strip():
            raise gr.Error("Please type a prompt first.")
        user_prompt = user_prompt.strip()
        try:
            refined = refine_prompt(models, user_prompt)
            gen = torch.Generator(models["device"]).manual_seed(SEED)   # same seed for every Stable Diffusion call
            on_gpu = models["device"] == "cuda"
            steps, size = (25, 512) if on_gpu else (12, 384)            # lighter settings on CPU so one image takes minutes, not an hour
            if not on_gpu:
                models["sd"].enable_attention_slicing()                 # less memory on CPU
            img = models["sd"](refined, guidance_scale=7.5, num_inference_steps=steps, height=size, width=size, generator=gen).images[0]
            return refined, img, classify(models, img), similarity(models, user_prompt, refined)
        except gr.Error:
            raise
        except Exception as e:                                          # show the real error in the page instead of a bare "Error"
            import traceback
            traceback.print_exc()
            raise gr.Error(f"{type(e).__name__}: {str(e)[:300]}")

    def make_setter(text):
        return lambda: text

    # Gradio 5 and older take the theme in Blocks(); Gradio 6 moved it to launch(). The look comes from the <style> block below either way.
    if int(gr.__version__.split(".")[0]) < 6:
        blocks = gr.Blocks(title="Astronomy Content Assistant", theme=gr.themes.Base(primary_hue="green", neutral_hue="slate"))
    else:
        blocks = gr.Blocks(title="Astronomy Content Assistant")
    with blocks as demo:
        # styling is injected as a <style> block so it works across Gradio versions
        gr.HTML(f"<style>{THEME_CSS}</style><div class='planet'></div><div class='comet c1'></div><div class='comet c2'></div>")
        with gr.Column(elem_id="panel"):
            gr.HTML(ALIEN_HTML, elem_id="alien")
            gr.HTML("<div class='hero'>WHAT SHALL WE <b>OBSERVE?</b><span class='cursor'></span></div>"
                    "<div class='sub'>GPT-2 refines your idea, Stable Diffusion draws it, a CNN names the galaxy type</div>")
            with gr.Row():
                box = gr.Textbox(show_label=False, container=False, lines=1, max_lines=3, scale=5, elem_id="prompt-box",
                                 placeholder="Describe a galaxy, e.g. a barred spiral galaxy with glowing arms...")
                btn = gr.Button("GENERATE", elem_id="ask-btn", scale=1)
            if prompts:
                with gr.Row():
                    for p in prompts:
                        chip = gr.Button("● " + chip_label(p), elem_classes=["chip"], size="sm")
                        chip.click(make_setter(p), None, box)
        with gr.Row(elem_id="results"):
            with gr.Column(scale=1):
                img_out = gr.Image(label="GENERATED IMAGE", height=380)
            with gr.Column(scale=1):
                refined_out = gr.Textbox(label="REFINED PROMPT (fine-tuned GPT-2)", lines=4)
                cls_out = gr.Label(label="CNN PREDICTED CLASS (top 3)", num_top_classes=3)
                sim_out = gr.Number(label="BERT SIMILARITY (prompt vs refined)")
        cpu_note = "" if models.get("device") == "cuda" else " Running on CPU: each image takes a few minutes (12 steps, 384 px)."
        gr.HTML(f"<div class='foot'>AI-generated image for illustration, not scientific data.{cpu_note}</div>")
        btn.click(pipeline, inputs=box, outputs=[refined_out, img_out, cls_out, sim_out])
        box.submit(pipeline, inputs=box, outputs=[refined_out, img_out, cls_out, sim_out])
    demo.queue()
    return demo


def main():
    ap = argparse.ArgumentParser(description="Astronomy Content Generation Assistant (Gradio)")
    ap.add_argument("--models-dir", default="models", help="folder with gpt2_ft_plain/ and cnn.keras")
    ap.add_argument("--prompts", default="prompts.json", help="the 5 saved prompts (json list of {'prompt': ...})")
    ap.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    args = ap.parse_args()
    prompts = []
    if os.path.exists(args.prompts):
        prompts = [d["prompt"] for d in json.load(open(args.prompts))]
    demo = build_demo(load_models(args.models_dir), prompts)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
