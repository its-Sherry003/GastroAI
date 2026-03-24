"""
ColonAI — Colon Cancer Detection System
Full Dashboard with Grad-CAM Explainability
Deploy: Hugging Face Spaces (Gradio SDK)
Authors: Namembwa Sherry & Kayiwa Rahim
Makerere University 2026
"""

import os
import numpy as np
import gradio as gr
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm_lib
from PIL import Image

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
MODELS_DIR       = "./models"
COLON_MODEL_PATH = os.path.join(MODELS_DIR, "model2_efficientnetb0_colon_best.keras")
GI_MODEL_PATH    = os.path.join(MODELS_DIR, "model6_densenet121_gi_best.keras")

COLON_LABELS     = ["Adenocarcinoma", "Normal"]
GI_LABELS        = ["Normal", "Ulcerative Colitis", "Polyps"]
COLON_COLORS     = ["#E63946", "#16A34A"]
GI_COLORS        = ["#16A34A", "#F59E0B", "#E63946"]
IMG_SIZE         = (224, 224)

# ─────────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────────
print("=" * 55)
print("  ColonAI — Loading models...")
print("=" * 55)

colon_model = None
gi_model    = None

try:
    colon_model = tf.keras.models.load_model(COLON_MODEL_PATH)
    print(f"✅ Colon model loaded: {colon_model.name}")
except Exception as e:
    print(f"⚠️  Colon model not found — demo mode active\n   {e}")

try:
    gi_model = tf.keras.models.load_model(GI_MODEL_PATH)
    print(f"✅ GI model loaded: {gi_model.name}")
except Exception as e:
    print(f"⚠️  GI model not found — demo mode active\n   {e}")

print("=" * 55)


# ─────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess_colon(pil_img):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    pre = tf.keras.applications.efficientnet.preprocess_input(arr.copy())
    return np.expand_dims(pre, axis=0), np.array(img)

def preprocess_gi(pil_img):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    pre = tf.keras.applications.densenet.preprocess_input(arr.copy())
    return np.expand_dims(pre, axis=0), np.array(img)


# ─────────────────────────────────────────────────────────────
# GRAD-CAM
# ─────────────────────────────────────────────────────────────
def make_gradcam(model, img_array, pred_index=None):
    try:
        backbone  = model.layers[1]
        last_conv = None
        for layer in reversed(backbone.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer
                break
        if last_conv is None:
            return None

        grad_model = tf.keras.models.Model(
            inputs=backbone.inputs,
            outputs=[last_conv.output, backbone.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, backbone_out = grad_model(img_array)
            tape.watch(conv_outputs)
            x = backbone_out
            for layer in model.layers[2:]:
                x = layer(x)
            predictions = x
            if pred_index is None:
                pred_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, pred_index]

        grads   = tape.gradient(class_channel, conv_outputs)
        pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_outputs[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        heatmap = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()

    except Exception as e:
        print(f"Grad-CAM error: {e}")
        return None


def overlay_gradcam(original_arr, heatmap, alpha=0.45):
    if heatmap is None:
        return original_arr
    size        = (original_arr.shape[1], original_arr.shape[0])
    heatmap_u8  = np.uint8(255 * heatmap)
    jet_colors  = cm_lib.get_cmap("jet")(np.arange(256))[:, :3]
    jet_heatmap = np.uint8(jet_colors[heatmap_u8] * 255)
    jet_img     = np.array(Image.fromarray(jet_heatmap).resize(size))
    return np.uint8(jet_img * alpha + original_arr * (1 - alpha))


# ─────────────────────────────────────────────────────────────
# CONFIDENCE BAR CHART
# ─────────────────────────────────────────────────────────────
def make_bar_chart(probs, labels, colors):
    n   = len(labels)
    fig, ax = plt.subplots(figsize=(5, max(2.4, n * 0.95)))
    fig.patch.set_facecolor("#0A0F1E")
    ax.set_facecolor("#111827")

    bars = ax.barh(range(n), [p * 100 for p in probs],
                   color=colors, edgecolor="none", height=0.55)

    for bar, prob in zip(bars, probs):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{prob * 100:.1f}%",
            va="center", ha="left",
            fontsize=12, fontweight="bold", color="white",
            fontfamily="monospace"
        )

    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, color="white", fontsize=11, fontweight="600")
    ax.set_xlim(0, 122)
    ax.set_xlabel("Confidence (%)", color="#475569", fontsize=9)
    ax.tick_params(axis="x", colors="#334155", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#1F2937")
    ax.spines["left"].set_visible(False)
    plt.tight_layout(pad=0.6)
    return fig


# ─────────────────────────────────────────────────────────────
# CLINICAL INTERPRETATION
# ─────────────────────────────────────────────────────────────
def get_clinical_note(dataset_type, pred_label, confidence):
    if dataset_type == "Colon Histopathology (Binary)":
        if pred_label == "Adenocarcinoma":
            return (
                f"🔴  POSITIVE — Adenocarcinoma features detected ({confidence:.1f}% confidence)\n\n"
                "The model has identified patterns consistent with malignant glandular tissue, "
                "including irregular glandular architecture and nuclear pleomorphism. "
                "The Grad-CAM heatmap highlights the specific tissue regions driving this prediction — "
                "red and yellow areas indicate highest model attention.\n\n"
                "⚠️  This result requires confirmation by a qualified pathologist "
                "before any clinical decision is made. Do not use this result alone for diagnosis."
            )
        else:
            return (
                f"🟢  NEGATIVE — Normal colon tissue detected ({confidence:.1f}% confidence)\n\n"
                "The model has identified features consistent with healthy colon tissue "
                "including regular glandular organisation and uniform cellular arrangement. "
                "The Grad-CAM heatmap shows distributed attention across normal glandular structures.\n\n"
                "⚠️  This is a preliminary automated result. It does not replace "
                "professional clinical diagnosis by a qualified pathologist."
            )
    else:
        if pred_label == "Polyps":
            return (
                f"🔴  POLYPS detected ({confidence:.1f}% confidence)\n\n"
                "Colorectal polyps are direct precursors to colorectal cancer. The model has identified "
                "raised mucosal protrusions consistent with polyp morphology. The Grad-CAM heatmap shows "
                "attention concentrated on the lesion margins and surface texture.\n\n"
                "⚠️  Early removal via polypectomy significantly reduces colorectal cancer risk. "
                "Clinical follow-up with a gastroenterologist is strongly recommended."
            )
        elif pred_label == "Ulcerative Colitis":
            return (
                f"🟡  ULCERATIVE COLITIS detected ({confidence:.1f}% confidence)\n\n"
                "The model has identified mucosal patterns consistent with ulcerative colitis including "
                "erythema, granularity, and loss of normal vascular pattern. Long-term ulcerative colitis "
                "is associated with increased colorectal cancer risk.\n\n"
                "⚠️  Ongoing monitoring and management by a gastroenterologist is strongly advised."
            )
        else:
            return (
                f"🟢  NORMAL tissue detected ({confidence:.1f}% confidence)\n\n"
                "The endoscopy image shows healthy gastrointestinal mucosa with normal vascular patterns "
                "and smooth mucosal surface. The Grad-CAM heatmap shows distributed attention across "
                "the normal vascular network.\n\n"
                "⚠️  This is a preliminary automated result. It does not replace "
                "professional clinical diagnosis by a qualified gastroenterologist."
            )


# ─────────────────────────────────────────────────────────────
# MAIN INFERENCE FUNCTION
# ─────────────────────────────────────────────────────────────
def run_inference(image, dataset_type):
    # Empty placeholder chart
    def empty_chart(labels, colors):
        return make_bar_chart([1.0 / len(labels)] * len(labels), labels,
                              ["#1F2937"] * len(labels))

    if image is None:
        return (None, None,
                empty_chart(COLON_LABELS, COLON_COLORS),
                "Upload an image and click Analyse to begin", "")

    pil_img = Image.fromarray(image) if isinstance(image, np.ndarray) else image

    is_colon  = (dataset_type == "Colon Histopathology (Binary)")
    model     = colon_model if is_colon else gi_model
    labels    = COLON_LABELS if is_colon else GI_LABELS
    colors    = COLON_COLORS if is_colon else GI_COLORS
    preproc   = preprocess_colon if is_colon else preprocess_gi
    is_binary = is_colon

    if model is None:
        arr = np.array(pil_img.resize(IMG_SIZE))
        return (arr, arr,
                empty_chart(labels, colors),
                "⚠️  Model not loaded — upload .keras files to the /models folder",
                "Add your trained model files to the models/ directory to enable predictions.")

    # Preprocess
    img_array, original_arr = preproc(pil_img)

    # Predict
    preds = model.predict(img_array, verbose=0)
    if is_binary:
        prob_pos = float(preds[0][0])
        probs    = [prob_pos, 1.0 - prob_pos]
        pred_idx = 0 if prob_pos > 0.5 else 1
    else:
        probs    = [float(p) for p in preds[0]]
        pred_idx = int(np.argmax(probs))

    pred_label = labels[pred_idx]
    confidence = probs[pred_idx] * 100

    # Grad-CAM
    heatmap     = make_gradcam(model, img_array, pred_index=pred_idx)
    gradcam_img = overlay_gradcam(original_arr, heatmap)

    # Chart
    chart = make_bar_chart(probs, labels, colors)

    # Result banner
    danger = pred_label in ["Adenocarcinoma", "Polyps", "Ulcerative Colitis"]
    result = f"{'🔴' if danger else '🟢'}  {pred_label}   |   {confidence:.1f}% confidence"

    # Clinical note
    clinical = get_clinical_note(dataset_type, pred_label, confidence)

    return original_arr, gradcam_img, chart, result, clinical


# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,300;9..40,400;9..40,600;9..40,700;9..40,800&display=swap');

*, *::before, *::after { box-sizing: border-box; }

body, .gradio-container {
    background: #0A0F1E !important;
    font-family: 'DM Sans', 'Segoe UI', sans-serif !important;
    color: #E2E8F0 !important;
}
.gradio-container { max-width: 1260px !important; margin: 0 auto !important; }

/* Header */
.app-header {
    background: linear-gradient(135deg, #0D1B3E 0%, #0B3D3A 60%, #0A0F1E 100%);
    border: 1px solid #1E3A5F;
    border-radius: 18px;
    padding: 2.2rem 2.8rem;
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
}
.app-header::after {
    content: '';
    position: absolute;
    top: -60%;
    right: -5%;
    width: 350px;
    height: 350px;
    background: radial-gradient(circle, rgba(13,148,136,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.app-title { font-size: 2rem; font-weight: 800; color: #fff; letter-spacing: -0.03em; }
.app-sub   { color: #94A3B8; font-size: 0.95rem; margin-top: 0.45rem; }
.badge-row { margin-top: 0.9rem; display: flex; flex-wrap: wrap; gap: 0.45rem; }
.badge {
    background: rgba(13,148,136,0.12);
    border: 1px solid rgba(13,148,136,0.35);
    color: #14B8A6;
    border-radius: 20px;
    padding: 3px 13px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}
.badge.amber { background:rgba(245,158,11,0.12); border-color:rgba(245,158,11,0.35); color:#FCD34D; }
.badge.red   { background:rgba(230,57,70,0.12);  border-color:rgba(230,57,70,0.35);  color:#FB7185; }

/* Disclaimer */
.disclaimer {
    background: rgba(245,158,11,0.07);
    border: 1px solid rgba(245,158,11,0.25);
    border-radius: 10px;
    padding: 0.7rem 1.1rem;
    color: #FCD34D;
    font-size: 0.82rem;
    margin-bottom: 1.2rem;
    font-weight: 500;
}

/* Panels */
.panel {
    background: #111827 !important;
    border: 1px solid #1F2937 !important;
    border-radius: 16px !important;
    padding: 1.4rem 1.5rem !important;
}

/* Section labels */
.sec-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #374151;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #1F2937;
    margin-bottom: 0.8rem;
}

/* Labels */
label span, .label-wrap span {
    color: #4B5563 !important;
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}

/* Primary button */
button.lg.primary {
    background: linear-gradient(135deg, #0D9488 0%, #0891B2 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 18px rgba(13,148,136,0.28) !important;
    transition: all 0.2s ease !important;
}
button.lg.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 22px rgba(13,148,136,0.38) !important;
}

/* Result textbox */
#result-label textarea {
    font-size: 1.25rem !important;
    font-weight: 800 !important;
    color: #fff !important;
    background: #0A0F1E !important;
    border: 1px solid #1F2937 !important;
    border-radius: 10px !important;
    padding: 0.7rem 1rem !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* Clinical textbox */
#clinical-note textarea {
    font-size: 0.88rem !important;
    line-height: 1.75 !important;
    color: #CBD5E1 !important;
    background: #0A0F1E !important;
    border: 1px solid #1F2937 !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* Images */
.image-container img { border-radius: 10px !important; }

/* Radio buttons */
input[type=radio] + span {
    background: #0A0F1E !important;
    border: 1px solid #1F2937 !important;
    border-radius: 8px !important;
    padding: 0.45rem 1rem !important;
    color: #94A3B8 !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
}
input[type=radio]:checked + span {
    background: rgba(13,148,136,0.12) !important;
    border-color: #0D9488 !important;
    color: #14B8A6 !important;
}

/* Model info cards */
.mc-row { display: flex; gap: 0.7rem; margin-top: 0.8rem; }
.mc {
    flex: 1;
    background: #0A0F1E;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
}
.mc-title { font-size: 0.8rem; font-weight: 700; color: #14B8A6; margin-bottom: 0.3rem; }
.mc-body  { font-size: 0.73rem; color: #4B5563; line-height: 1.6; }

/* Gradcam legend */
.gcl { display:flex; gap:0.9rem; margin-top:0.4rem; }
.gcl span { font-size:0.75rem; color:#4B5563; display:flex; align-items:center; gap:5px; }
.dot { width:9px; height:9px; border-radius:50%; display:inline-block; }

/* How-to */
.howto {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-top: 1.1rem;
}
.howto-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin-top:0.7rem; }
.howto-step { text-align:center; }
.howto-icon { font-size:1.7rem; margin-bottom:0.3rem; }
.howto-label{ font-size:0.8rem; color:#94A3B8; font-weight:700; }
.howto-desc { font-size:0.72rem; color:#374151; margin-top:0.2rem; }
"""

HEADER = """
<div class="app-header">
  <div class="app-title">🔬 ColonAI Detection System</div>
  <div class="app-sub">Deep learning diagnostic assistance for colon cancer detection using histopathology and GI endoscopy imaging</div>
  <div class="badge-row">
    <span class="badge">EfficientNetB0</span>
    <span class="badge">DenseNet121</span>
    <span class="badge">Grad-CAM XAI</span>
    <span class="badge amber">Transfer Learning</span>
    <span class="badge red">Makerere University 2026</span>
  </div>
</div>
<div class="disclaimer">
  ⚠️ <strong>Medical Disclaimer:</strong>
  This tool is for research and educational purposes only.
  It does not constitute medical advice and must not replace professional clinical diagnosis.
</div>
"""

MODEL_CARDS = """
<div class="mc-row">
  <div class="mc">
    <div class="mc-title">🧬 Colon Histopathology</div>
    <div class="mc-body">Model: EfficientNetB0<br>Task: Binary (ACA vs Normal)<br>Input: H&amp;E slides 224×224</div>
  </div>
  <div class="mc">
    <div class="mc-title">🔍 GI Endoscopy</div>
    <div class="mc-body">Model: DenseNet121<br>Task: 3-class (Normal/Colitis/Polyps)<br>Input: Colonoscopy 224×224</div>
  </div>
</div>
"""

GC_LEGEND = """
<div class="gcl">
  <span><span class="dot" style="background:#FF2000"></span>High attention</span>
  <span><span class="dot" style="background:#FFFF00"></span>Moderate</span>
  <span><span class="dot" style="background:#00FFEE"></span>Low</span>
  <span><span class="dot" style="background:#0000FF"></span>None</span>
</div>
"""

HOW_TO = """
<div class="howto">
  <div class="sec-label">How to use</div>
  <div class="howto-grid">
    <div class="howto-step"><div class="howto-icon">📤</div><div class="howto-label">1. Upload Image</div><div class="howto-desc">Slide or endoscopy photo</div></div>
    <div class="howto-step"><div class="howto-icon">⚙️</div><div class="howto-label">2. Select Type</div><div class="howto-desc">Histopathology or Endoscopy</div></div>
    <div class="howto-step"><div class="howto-icon">🔍</div><div class="howto-label">3. Analyse</div><div class="howto-desc">Click the analyse button</div></div>
    <div class="howto-step"><div class="howto-icon">📊</div><div class="howto-label">4. Review Results</div><div class="howto-desc">Prediction + Grad-CAM + Chart</div></div>
  </div>
</div>
"""

# ─────────────────────────────────────────────────────────────
# BUILD GRADIO APP
# ─────────────────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="ColonAI — Cancer Detection") as demo:

    gr.HTML(HEADER)

    with gr.Row(equal_height=False):

        # ── LEFT: Input ──────────────────────────────────────
        with gr.Column(scale=1, elem_classes="panel"):
            gr.HTML('<div class="sec-label">Input</div>')

            image_input = gr.Image(
                label="Upload Medical Image",
                type="numpy",
                height=265,
                sources=["upload"],
            )

            dataset_choice = gr.Radio(
                choices=["Colon Histopathology (Binary)", "GI Endoscopy (3-Class)"],
                value="Colon Histopathology (Binary)",
                label="Dataset Type",
            )

            gr.HTML(MODEL_CARDS)

            run_btn = gr.Button(
                "🔍  Analyse Image",
                variant="primary",
                size="lg",
            )

        # ── RIGHT: Dashboard ─────────────────────────────────
        with gr.Column(scale=2, elem_classes="panel"):

            gr.HTML('<div class="sec-label">Analysis Results</div>')

            result_label = gr.Textbox(
                label="Prediction",
                interactive=False,
                elem_id="result-label",
                value="Upload an image and click Analyse to begin",
            )

            with gr.Row():
                with gr.Column():
                    gr.HTML('<div class="sec-label">Original Image</div>')
                    original_out = gr.Image(label="", height=235, show_label=False)

                with gr.Column():
                    gr.HTML('<div class="sec-label">Grad-CAM Attention Map</div>')
                    gr.HTML(GC_LEGEND)
                    gradcam_out = gr.Image(label="", height=235, show_label=False)

            gr.HTML('<div class="sec-label" style="margin-top:1rem">Confidence Scores</div>')
            chart_out = gr.Plot(label="", show_label=False)

            gr.HTML('<div class="sec-label" style="margin-top:1rem">Clinical Interpretation</div>')
            clinical_out = gr.Textbox(
                label="", lines=6,
                interactive=False,
                show_label=False,
                elem_id="clinical-note",
            )

    gr.HTML(HOW_TO)

    # ── Wire events ──────────────────────────────────────────
    outs = [original_out, gradcam_out, chart_out, result_label, clinical_out]

    run_btn.click(fn=run_inference, inputs=[image_input, dataset_choice], outputs=outs)
    image_input.change(fn=run_inference, inputs=[image_input, dataset_choice], outputs=outs)
    dataset_choice.change(fn=run_inference, inputs=[image_input, dataset_choice], outputs=outs)

# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)